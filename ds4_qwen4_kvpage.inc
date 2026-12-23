/* qwen_ios E4: lossless SSD paging of the Qwen full-attention K/V cache.
 *
 * Each attention layer keeps its K and V rows in a pool of n_slots slots of
 * four tokens (one indexer block; a slot is [K 4 rows | V 4 rows], 8 KiB
 * contiguous, so a block is one 8 KiB read) plus a GPU block table (logical block ->
 * slot) that the attention kernels translate through.  Blocks that do not
 * fit live in one unlinked file per layer: block b at b * 8 KiB as
 * [K 4 KiB | V 4 KiB], the exact f16 bytes the kernels wrote, so paging never
 * changes a value.  Slots are replaced LRU; a block in use by the current
 * dispatch carries the current epoch and is never a victim.  Dirty slots are
 * written back only on eviction (or before a payload save).
 *
 * Rule: a mapped slot is only replaced while the GPU is idle.  Taking a free
 * slot is safe at any time (no queued dispatch can reference it).
 *
 * Included by ds4.c; plain C with POSIX I/O (GCD for parallel reads on Apple). */

#include <fcntl.h>
#include <sys/uio.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

enum { QKVP_NEW = 0, QKVP_DISK = 1 };   /* block state: never stored / stored in the file */
#define QKVP_TOKENS 4u                  /* tokens per block (the indexer ratio) */
#define QKVP_MAX_RUN 64u                /* blocks per preadv / pwritev */

typedef struct qwen4_kv_pager {
    int fd;
    uint32_t n_slots, n_blocks;     /* pool slots; logical block capacity */
    uint64_t half_bytes;            /* K (or V) bytes of one block = 4 rows */
    uint64_t slot_bytes;            /* 2 * half_bytes: K rows then V rows */
    uint8_t *k_base, *v_base;       /* host view of the pool (shared storage); v_base = k_base + half */
    int32_t *table;                 /* host view of the GPU block table */
    int32_t *blk_slot;              /* [n_blocks] slot or -1 */
    uint8_t *blk_state;             /* [n_blocks] QKVP_* */
    int32_t *slot_blk;              /* [n_slots] block or -1 */
    uint8_t *slot_dirty;
    uint32_t *slot_epoch;
    int32_t *lru_prev, *lru_next;   /* resident slots, head = most recent */
    int32_t lru_head, lru_tail;
    int32_t *free_slots;
    uint32_t n_free;
    uint32_t n_offline;             /* stored blocks that are not resident */
    uint32_t epoch;
    /* I/O scratch */
    uint32_t *io_blocks;            /* [n_slots] */
    struct iovec *iov;              /* [2 * QKVP_MAX_RUN * n_runs] */
    uint32_t *run_start, *run_len;
    /* counters */
    uint64_t reads, writes, read_ios, write_ios, stalls;
    double read_s, write_s;
} qwen4_kv_pager;

/* qwen_ios ephemeral: block write-backs (and restore staging writes) of every
 * pager in the process, for X-Ds4-KV-Writes. */
static _Atomic uint64_t g_qkvp_write_blocks;

static double qkvp_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void qkvp_reset(qwen4_kv_pager *p) {
    for (uint32_t b = 0; b < p->n_blocks; b++) { p->blk_slot[b] = -1; p->blk_state[b] = QKVP_NEW; p->table[b] = 0; }
    for (uint32_t s = 0; s < p->n_slots; s++) {
        p->slot_blk[s] = -1; p->slot_dirty[s] = 0; p->slot_epoch[s] = 0;
        p->lru_prev[s] = p->lru_next[s] = -1;
        p->free_slots[s] = (int32_t)(p->n_slots - 1u - s);   /* pop order 0, 1, 2, ... */
    }
    p->n_free = p->n_slots;
    p->lru_head = p->lru_tail = -1;
    p->n_offline = 0;
    p->epoch = 1;
    (void)ftruncate(p->fd, 0);
}

static void qkvp_free(qwen4_kv_pager *p) {
    if (!p) return;
    if (p->fd >= 0) close(p->fd);
    free(p->blk_slot); free(p->blk_state); free(p->slot_blk); free(p->slot_dirty); free(p->slot_epoch);
    free(p->lru_prev); free(p->lru_next); free(p->free_slots); free(p->io_blocks); free(p->iov);
    free(p->run_start); free(p->run_len);
    free(p);
}

static qwen4_kv_pager *qkvp_new(uint32_t n_slots, uint32_t n_blocks, uint64_t half_bytes,
                                void *pool, int32_t *table, uint32_t layer) {
    qwen4_kv_pager *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->fd = -1;
    const char *dir = getenv("DS4_QWEN4_KV_PAGE_DIR");
    if (!dir || !dir[0]) dir = getenv("TMPDIR");
    if (!dir || !dir[0]) dir = "/tmp";
    char path[1024];
    static unsigned serial;
    snprintf(path, sizeof(path), "%s/ds4-kvpage-%d-%u-L%u.bin", dir, (int)getpid(), serial++, layer);
    p->fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (p->fd < 0) {
        fprintf(stderr, "ds4: KV paging cannot create %s: %s\n", path, strerror(errno));
        qkvp_free(p);
        return NULL;
    }
    unlink(path);   /* the file lives exactly as long as the session */
#ifdef __APPLE__
    (void)fcntl(p->fd, F_NOCACHE, 1);
#endif
    p->n_slots = n_slots; p->n_blocks = n_blocks; p->half_bytes = half_bytes;
    p->slot_bytes = 2u * half_bytes;
    p->k_base = pool; p->v_base = (uint8_t *)pool + half_bytes; p->table = table;
    p->blk_slot = malloc((size_t)n_blocks * sizeof(int32_t));
    p->blk_state = malloc(n_blocks);
    p->slot_blk = malloc((size_t)n_slots * sizeof(int32_t));
    p->slot_dirty = malloc(n_slots);
    p->slot_epoch = malloc((size_t)n_slots * sizeof(uint32_t));
    p->lru_prev = malloc((size_t)n_slots * sizeof(int32_t));
    p->lru_next = malloc((size_t)n_slots * sizeof(int32_t));
    p->free_slots = malloc((size_t)n_slots * sizeof(int32_t));
    p->io_blocks = malloc((size_t)n_slots * sizeof(uint32_t));
    p->iov = malloc((size_t)n_slots * 2u * sizeof(struct iovec));
    p->run_start = malloc((size_t)n_slots * sizeof(uint32_t));
    p->run_len = malloc((size_t)n_slots * sizeof(uint32_t));
    if (!p->blk_slot || !p->blk_state || !p->slot_blk || !p->slot_dirty || !p->slot_epoch || !p->lru_prev ||
        !p->lru_next || !p->free_slots || !p->io_blocks || !p->iov || !p->run_start || !p->run_len) {
        qkvp_free(p);
        return NULL;
    }
    qkvp_reset(p);
    return p;
}

static void qkvp_lru_unlink(qwen4_kv_pager *p, int32_t s) {
    const int32_t a = p->lru_prev[s], b = p->lru_next[s];
    if (a >= 0) p->lru_next[a] = b; else if (p->lru_head == s) p->lru_head = b;
    if (b >= 0) p->lru_prev[b] = a; else if (p->lru_tail == s) p->lru_tail = a;
    p->lru_prev[s] = p->lru_next[s] = -1;
}

static void qkvp_lru_front(qwen4_kv_pager *p, int32_t s) {
    if (p->lru_head == s) return;
    if (p->lru_prev[s] >= 0 || p->lru_next[s] >= 0 || p->lru_tail == s) qkvp_lru_unlink(p, s);
    p->lru_next[s] = p->lru_head;
    p->lru_prev[s] = -1;
    if (p->lru_head >= 0) p->lru_prev[p->lru_head] = s;
    p->lru_head = s;
    if (p->lru_tail < 0) p->lru_tail = s;
}

/* Split a list of blocks (sorted ascending) into runs of consecutive blocks. */
static uint32_t qkvp_runs(qwen4_kv_pager *p, const uint32_t *blocks, uint32_t n) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < n; ) {
        uint32_t j = i + 1;
        while (j < n && blocks[j] == blocks[j - 1] + 1u && j - i < QKVP_MAX_RUN) j++;
        p->run_start[r] = i;
        p->run_len[r] = j - i;
        r++;
        i = j;
    }
    return r;
}

typedef struct {
    qwen4_kv_pager *p;
    const uint32_t *blocks;
    bool write;
    int failed;
} qkvp_io_job;

static void qkvp_io_run(void *ctx, size_t r) {
    qkvp_io_job *job = ctx;
    qwen4_kv_pager *p = job->p;
    const uint32_t i0 = p->run_start[r], n = p->run_len[r];
    struct iovec *iov = p->iov + i0;
    for (uint32_t i = 0; i < n; i++) {
        iov[i].iov_base = p->k_base + (uint64_t)p->blk_slot[job->blocks[i0 + i]] * p->slot_bytes;
        iov[i].iov_len = p->slot_bytes;
    }
    const off_t off = (off_t)job->blocks[i0] * (off_t)p->slot_bytes;
    const ssize_t want = (ssize_t)(p->slot_bytes * n);
    ssize_t got;
    if (n == 1u) got = job->write ? pwrite(p->fd, iov[0].iov_base, p->slot_bytes, off)
                                  : pread(p->fd, iov[0].iov_base, p->slot_bytes, off);
    else got = job->write ? pwritev(p->fd, iov, (int)n, off) : preadv(p->fd, iov, (int)n, off);
    if (got != want) job->failed = 1;
}

/* Read (or write back) the given blocks between the file and their slots. */
static bool qkvp_io(qwen4_kv_pager *p, uint32_t *blocks, uint32_t n, bool write) {
    if (!n) return true;
    /* sort ascending so adjacent blocks merge into one syscall */
    for (uint32_t i = 1; i < n; i++) {
        const uint32_t v = blocks[i];
        uint32_t j = i;
        while (j > 0 && blocks[j - 1] > v) { blocks[j] = blocks[j - 1]; j--; }
        blocks[j] = v;
    }
    const double t0 = qkvp_now();
    const uint32_t runs = qkvp_runs(p, blocks, n);
    qkvp_io_job job = { p, blocks, write, 0 };
#ifdef __APPLE__
    if (runs > 1) dispatch_apply_f(runs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, qkvp_io_run);
    else qkvp_io_run(&job, 0);
#else
    for (uint32_t r = 0; r < runs; r++) qkvp_io_run(&job, r);
#endif
    const double dt = qkvp_now() - t0;
    if (write) { p->writes += n; p->write_ios += runs; p->write_s += dt; g_qkvp_write_blocks += n; }
    else { p->reads += n; p->read_ios += runs; p->read_s += dt; }
    if (job.failed) fprintf(stderr, "ds4: KV paging %s failed: %s\n", write ? "write-back" : "read", strerror(errno));
    return !job.failed;
}

/* Make every listed block resident and pin it for this epoch.  'write'
 * marks them dirty (the caller is about to store rows into them).
 * gpu_idle says whether occupied slots may be replaced.  Returns 1 on
 * success, 0 when a slot must be replaced but the GPU is not idle (nothing
 * was changed except pins; synchronize and call again with the same list),
 * -1 on error.  blocks must be de-duplicated; it is reordered. */
static int qkvp_ensure(qwen4_kv_pager *p, uint32_t *blocks, uint32_t n, bool write, bool gpu_idle) {
    const uint32_t ep = p->epoch;
    uint32_t n_miss = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t b = blocks[i];
        if (b >= p->n_blocks) return -1;
        const int32_t s = p->blk_slot[b];
        if (s >= 0) {
            p->slot_epoch[s] = ep;
            qkvp_lru_front(p, s);
            if (write) p->slot_dirty[s] = 1;
        } else {
            blocks[n_miss++] = b;   /* compact the misses to the front */
        }
    }
    if (!n_miss) return 1;
    if (n_miss > p->n_free && !gpu_idle) return 0;
    /* victims: least recently used, never pinned by this epoch */
    uint32_t n_wb = 0;
    uint32_t *wb = p->io_blocks;
    int32_t cand = p->lru_tail;
    for (uint32_t i = p->n_free; i < n_miss; i++) {
        while (cand >= 0 && p->slot_epoch[cand] == ep) cand = p->lru_prev[cand];
        if (cand < 0) {
            fprintf(stderr, "ds4: KV paging pool too small: %u slots, %u blocks pinned\n", p->n_slots, n);
            return -1;
        }
        const int32_t s = cand;
        cand = p->lru_prev[cand];
        if (p->slot_dirty[s]) wb[n_wb++] = (uint32_t)p->slot_blk[s];
        /* unmap after write-back; mark it by moving it to the free list later */
        p->slot_epoch[s] = ep;   /* reserve it */
        p->free_slots[p->n_free++] = s;
    }
    if (n_wb && !qkvp_io(p, wb, n_wb, true)) return -1;
    /* drop the victims' mappings */
    for (uint32_t i = 0; i < p->n_free; i++) {
        const int32_t s = p->free_slots[i];
        const int32_t vb = p->slot_blk[s];
        if (vb < 0) continue;
        if (p->slot_dirty[s]) p->blk_state[vb] = QKVP_DISK;
        if (p->blk_state[vb] == QKVP_DISK) p->n_offline++;
        p->blk_slot[vb] = -1;
        p->table[vb] = 0;
        p->slot_blk[s] = -1;
        p->slot_dirty[s] = 0;
        qkvp_lru_unlink(p, s);
    }
    /* map the misses; stored blocks are read, new ones start zeroed */
    uint32_t n_rd = 0;
    uint32_t *rd = p->io_blocks;   /* write-back list is done with */
    for (uint32_t i = 0; i < n_miss; i++) {
        const uint32_t b = blocks[i];
        const int32_t s = p->free_slots[--p->n_free];
        p->blk_slot[b] = s;
        p->slot_blk[s] = (int32_t)b;
        p->slot_epoch[s] = ep;
        p->slot_dirty[s] = write ? 1 : 0;
        p->table[b] = s;
        qkvp_lru_front(p, s);
        if (p->blk_state[b] == QKVP_DISK) {
            rd[n_rd++] = b;
            p->n_offline--;
        } else {
            memset(p->k_base + (uint64_t)s * p->slot_bytes, 0, p->slot_bytes);
        }
    }
    return qkvp_io(p, rd, n_rd, false) ? 1 : -1;
}

/* Write every dirty resident block to the file (GPU must be idle). */
static bool qkvp_flush(qwen4_kv_pager *p) {
    uint32_t n = 0;
    for (uint32_t s = 0; s < p->n_slots; s++) {
        if (p->slot_blk[s] >= 0 && p->slot_dirty[s]) p->io_blocks[n++] = (uint32_t)p->slot_blk[s];
    }
    if (!qkvp_io(p, p->io_blocks, n, true)) return false;
    for (uint32_t s = 0; s < p->n_slots; s++) {
        if (p->slot_blk[s] >= 0 && p->slot_dirty[s]) {
            p->slot_dirty[s] = 0;
            p->blk_state[p->slot_blk[s]] = QKVP_DISK;
        }
    }
    return true;
}
