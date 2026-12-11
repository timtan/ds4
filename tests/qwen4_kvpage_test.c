/* qwen_ios E4: randomized check of the KV pager against a flat array.
 * cc -O2 -std=c99 -D_GNU_SOURCE -o /tmp/kvpage_test tests/qwen4_kvpage_test.c && /tmp/kvpage_test
 * Each block's K/V half is stamped with (block, version); random groups of
 * blocks are ensured for read (must match the last version written) or for
 * write (re-stamped), with random "GPU idle" flags. */
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "../ds4_qwen4_kvpage.inc"

#define HALF 64u

/* private PRNG: libc rand() is shared with system threads (GCD), so its
 * sequence is not reproducible here */
static uint64_t rng = 12345u;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 11); }

static void stamp(uint8_t *dst, uint32_t b, uint32_t ver, int part) {
    for (uint32_t i = 0; i < HALF; i++) dst[i] = (uint8_t)(b * 31u + ver * 7u + i + (uint32_t)part * 101u);
}

int main(void) {
    const uint32_t slots = 37, blocks = 400;
    uint8_t *pool = calloc(slots, 2u * HALF);
    int32_t *table = calloc(blocks, sizeof(int32_t));
    uint32_t *ver = calloc(blocks, sizeof(uint32_t));   /* 0 = never written */
    setenv("DS4_QWEN4_KV_PAGE_DIR", "/tmp", 1);
    qwen4_kv_pager *p = qkvp_new(slots, blocks, HALF, pool, table, 0);
    uint8_t *k = pool, *v = pool + HALF;   /* slot s: K at s * 2 * HALF, V right after */
    if (!p) return 1;
    uint32_t list[64];
    uint64_t checks = 0;
    for (int it = 0; it < 200000; it++) {
        if (it % 50000 == 49999) {   /* reset like qwen4_graph_reset */
            qkvp_reset(p);
            memset(ver, 0, blocks * sizeof(uint32_t));
        }
        const uint32_t n = 1u + rnd() % 20u;
        uint32_t m = 0;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t b = rnd() % blocks;
            bool dup = false;
            for (uint32_t j = 0; j < m; j++) dup |= list[j] == b;
            if (!dup) list[m++] = b;
        }
        uint32_t want[64];
        memcpy(want, list, m * sizeof(uint32_t));
        const bool write = rnd() % 3 == 0;
        p->epoch++;
        int rc = qkvp_ensure(p, list, m, write, rnd() % 2 == 0);
        if (rc == 0) {
            memcpy(list, want, m * sizeof(uint32_t));
            rc = qkvp_ensure(p, list, m, write, true);
        }
        if (rc != 1) { fprintf(stderr, "ensure failed at %d\n", it); return 1; }
        for (uint32_t i = 0; i < m; i++) {
            const uint32_t b = want[i];
            const int32_t s = p->blk_slot[b];
            if (s < 0 || p->slot_blk[s] != (int32_t)b || table[b] != s) { fprintf(stderr, "mapping broken\n"); return 1; }
            uint8_t e[HALF];
            if (ver[b]) {
                stamp(e, b, ver[b], 0);
                if (memcmp(e, k + (uint64_t)s * 2u * HALF, HALF)) { fprintf(stderr, "K mismatch block %u it %d\n", b, it); return 1; }
                stamp(e, b, ver[b], 1);
                if (memcmp(e, v + (uint64_t)s * 2u * HALF, HALF)) { fprintf(stderr, "V mismatch block %u it %d\n", b, it); return 1; }
                checks++;
            } else {
                for (uint32_t i2 = 0; i2 < HALF; i2++)
                    if (k[(uint64_t)s * 2u * HALF + i2] || v[(uint64_t)s * 2u * HALF + i2]) { fprintf(stderr, "new block not zero\n"); return 1; }
            }
            if (write) {
                ver[b]++;
                stamp(k + (uint64_t)s * 2u * HALF, b, ver[b], 0);
                stamp(v + (uint64_t)s * 2u * HALF, b, ver[b], 1);
            }
        }
        uint32_t off = 0;
        for (uint32_t b = 0; b < blocks; b++) off += p->blk_slot[b] < 0 && p->blk_state[b] == QKVP_DISK;
        if (off != p->n_offline) { fprintf(stderr, "n_offline %u != %u\n", p->n_offline, off); return 1; }
        if (it % 1000 == 0 && !qkvp_flush(p)) return 1;
    }
    printf("kvpage test ok: %llu verified reads, %llu block reads, %llu write-backs\n",
           (unsigned long long)checks, (unsigned long long)p->reads, (unsigned long long)p->writes);
    qkvp_free(p);
    return 0;
}
