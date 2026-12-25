/* qwen_ios: weight patches laid over the base file at load (--patch), and the
 * full-file sha256 check (--verify-model-sha256).  Linux hosts (CUDA and the
 * CPU reference) only; included by ds4.c.  Plan: qwen_ios/research/ds4_lora_plan.md.
 *
 * Order (fixed): check the bytes on disk (before-sha, optional full-file sha)
 * -> overlay the private mapping -> only then the caller folds the KV identity
 * and registers the mapping with CUDA. */
#include <sys/mman.h>
#if defined(__aarch64__) && defined(__linux__)
#include <arm_neon.h>
#include <sys/auxv.h>
#define QLORA_SHA_ARM 1   /* used only when the CPU reports it */
#endif

typedef struct { uint32_t h[8]; uint64_t n; uint8_t buf[64]; uint32_t used; } qlora_sha;
static const uint32_t qlora_k[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
};

#if defined(QLORA_SHA_ARM)
__attribute__((target("+sha2")))
static void qlora_sha_blocks_arm(uint32_t h[8], const uint8_t *p, size_t blocks) {
    uint32x4_t a = vld1q_u32(h), e = vld1q_u32(h + 4);
    for (; blocks; blocks--, p += 64) {
        const uint32x4_t a0 = a, e0 = e;
        uint32x4_t w[4];
        for (int i = 0; i < 4; i++) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
        for (int i = 0; i < 16; i++) {
            const uint32x4_t wk = vaddq_u32(w[i & 3], vld1q_u32(qlora_k + 4 * i));
            if (i < 12)
                w[i & 3] = vsha256su1q_u32(vsha256su0q_u32(w[i & 3], w[(i + 1) & 3]), w[(i + 2) & 3], w[(i + 3) & 3]);
            const uint32x4_t t = a;
            a = vsha256hq_u32(a, e, wk);
            e = vsha256h2q_u32(e, t, wk);
        }
        a = vaddq_u32(a, a0);
        e = vaddq_u32(e, e0);
    }
    vst1q_u32(h, a);
    vst1q_u32(h + 4, e);
}
#endif

static void qlora_sha_blocks(uint32_t h[8], const uint8_t *p, size_t blocks) {
#if defined(QLORA_SHA_ARM)
    if (getauxval(AT_HWCAP) & (1ul << 6)) {   /* HWCAP_SHA2 */
        qlora_sha_blocks_arm(h, p, blocks);
        return;
    }
#endif
#define QROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
    for (; blocks; blocks--, p += 64) {
        uint32_t w[64], v[8];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i-16] + w[i-7] + (QROR(w[i-15],7) ^ QROR(w[i-15],18) ^ (w[i-15] >> 3)) +
                   (QROR(w[i-2],17) ^ QROR(w[i-2],19) ^ (w[i-2] >> 10));
        memcpy(v, h, sizeof(v));
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = v[7] + (QROR(v[4],6) ^ QROR(v[4],11) ^ QROR(v[4],25)) +
                                ((v[4] & v[5]) ^ (~v[4] & v[6])) + qlora_k[i] + w[i];
            const uint32_t t2 = (QROR(v[0],2) ^ QROR(v[0],13) ^ QROR(v[0],22)) +
                                ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            memmove(v + 1, v, 7 * sizeof(v[0]));
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; i++) h[i] += v[i];
    }
#undef QROR
}

static void qlora_sha_init(qlora_sha *s) {
    static const uint32_t iv[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    memset(s, 0, sizeof(*s));
    memcpy(s->h, iv, sizeof(iv));
}

static void qlora_sha_update(qlora_sha *s, const void *data, uint64_t len) {
    const uint8_t *p = data;
    s->n += len;
    if (s->used) {
        const uint64_t take = len < 64u - s->used ? len : 64u - s->used;
        memcpy(s->buf + s->used, p, (size_t)take);
        s->used += (uint32_t)take;
        p += take;
        len -= take;
        if (s->used < 64u) return;
        qlora_sha_blocks(s->h, s->buf, 1);
        s->used = 0;
    }
    qlora_sha_blocks(s->h, p, (size_t)(len / 64u));
    p += len & ~63ull;
    s->used = (uint32_t)(len & 63u);
    if (s->used) memcpy(s->buf, p, s->used);
}

static void qlora_sha_hex(qlora_sha *s, char out[65]) {
    const uint64_t bits = s->n * 8u;
    uint8_t pad[72] = {0x80};
    const uint32_t zeros = s->used < 56u ? 56u - s->used : 120u - s->used;
    for (int i = 0; i < 8; i++) pad[zeros + i] = (uint8_t)(bits >> (56 - 8 * i));
    qlora_sha_update(s, pad, zeros + 8u);
    for (int i = 0; i < 8; i++) snprintf(out + 8 * i, 9, "%08x", s->h[i]);
}

static void qlora_sha_of(const void *p, uint64_t n, char out[65]) {
    qlora_sha s;
    qlora_sha_init(&s);
    qlora_sha_update(&s, p, n);
    qlora_sha_hex(&s, out);
}

/* The bytes on disk, not the mapping (which may already be overlaid). */
static bool qlora_file_sha(int fd, uint64_t size, char out[65]) {
    const size_t cap = 8u << 20;
    uint8_t *buf = xmalloc(cap);
    qlora_sha s;
    qlora_sha_init(&s);
    uint64_t pos = 0;
    while (pos < size) {
        const size_t want = size - pos < cap ? (size_t)(size - pos) : cap;
        const ssize_t n = pread(fd, buf, want, (off_t)pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        qlora_sha_update(&s, buf, (uint64_t)n);
        pos += (uint64_t)n;
    }
    free(buf);
    qlora_sha_hex(&s, out);
    return pos == size;
}

#define QLORA_FAIL(...) do { fprintf(stderr, "ds4: patch refused: " __VA_ARGS__); fputc('\n', stderr); goto fail; } while (0)

/* Table written by qwen_ios/scripts/ds4_lora/patch_table.py from E1's patch
 * JSON; one record per line:
 *   qwen_ios_patch 1
 *   base <sha256> <size>        after <sha256>
 *   header <sha256> <length>    blob <sha256> <size> <file name beside the table>
 *   tensor <name> <ggml type> <offset> <length> <before sha256> <after sha256>
 *   end <number of tensors>
 * patch_sha receives the sha256 of the patch bytes (verified here). */
static bool qlora_patch_apply(ds4_model *m, const char *path, const char *base_sha, char patch_sha[65]) {
    typedef struct { char name[128], before[65], after[65]; uint32_t type; uint64_t off, len; } rec;
    bool ok = false;
    rec *r = NULL;
    uint32_t n = 0, cap = 0;
    char line[1024], base[65] = "", after[65] = "", hsha[65] = "", bsha[65] = "", bname[256] = "", got[65];
    unsigned long long size = 0, hlen = 0, blen = 0, end = 0;
    uint8_t *blob = NULL;
    FILE *bf = NULL, *f = fopen(path, "r");
    if (!f) QLORA_FAIL("cannot open %s: %s", path, strerror(errno));
    if (!fgets(line, sizeof(line), f) || strcmp(line, "qwen_ios_patch 1\n")) QLORA_FAIL("%s is not a patch table v1", path);
    bool ended = false;
    while (fgets(line, sizeof(line), f)) {
        if (ended) QLORA_FAIL("text after the end line");
        if (sscanf(line, "base %64s %llu", base, &size) == 2) continue;
        if (sscanf(line, "after %64s", after) == 1) continue;
        if (sscanf(line, "header %64s %llu", hsha, &hlen) == 2) continue;
        if (sscanf(line, "blob %64s %llu %255s", bsha, &blen, bname) == 3) continue;
        if (n == cap) r = xrealloc(r, (cap = cap ? 2 * cap : 128) * sizeof(*r));
        rec *t = &r[n];
        unsigned long long off, len;
        if (sscanf(line, "tensor %127s %u %llu %llu %64s %64s", t->name, &t->type, &off, &len, t->before, t->after) == 6) {
            t->off = off;
            t->len = len;
            n++;
        } else if (sscanf(line, "end %llu", &end) == 1) {
            ended = true;
        } else {
            QLORA_FAIL("bad line: %.60s", line);
        }
    }
    if (!ended || !n || end != n) QLORA_FAIL("table is cut short (%u tensors, end says %llu)", n, end);
    if (strlen(base) != 64 || strlen(after) != 64 || strlen(hsha) != 64 || strlen(bsha) != 64 || strchr(bname, '/'))
        QLORA_FAIL("table header is incomplete");
    if (strcasecmp(base, base_sha)) QLORA_FAIL("the patch is for base %.12s, --model-sha256 says %.12s", base, base_sha);
    if (m->fd < 0 || m->file_size != size || m->tensor_data_pos != hlen) QLORA_FAIL("model size or GGUF header length differs");
    qlora_sha_of(m->map, hlen, got);
    if (strcmp(got, hsha)) QLORA_FAIL("GGUF header sha differs");

    char bpath[4096];
    const char *slash = strrchr(path, '/');
    snprintf(bpath, sizeof(bpath), "%.*s%s", slash ? (int)(slash - path + 1) : 0, path, bname);
    bf = fopen(bpath, "rb");
    if (!bf) QLORA_FAIL("cannot open %s: %s", bpath, strerror(errno));
    if (blen > (1ull << 32)) QLORA_FAIL("patch bytes too large");
    blob = xmalloc((size_t)blen + 1u);
    if (fread(blob, 1, (size_t)blen + 1u, bf) != blen) QLORA_FAIL("%s is not %llu bytes", bpath, blen);
    qlora_sha_of(blob, blen, got);
    if (strcmp(got, bsha)) QLORA_FAIL("patch bytes sha differs");

    /* every check before the first write */
    uint64_t pos = 0, prev = hlen;
    for (uint32_t i = 0; i < n; i++) {
        const ds4_tensor *t = model_find_tensor(m, r[i].name);
        if (!t || t->type != r[i].type || t->abs_offset != r[i].off || t->bytes != r[i].len)
            QLORA_FAIL("%s: missing, or its type / offset / length differs", r[i].name);
        if (r[i].off < prev || r[i].off + r[i].len > m->size || r[i].len > blen - pos) QLORA_FAIL("%s: out of order or range", r[i].name);
        qlora_sha_of(m->map + r[i].off, r[i].len, got);
        if (strcmp(got, r[i].before)) QLORA_FAIL("%s: the base bytes are not the expected ones (already patched?)", r[i].name);
        qlora_sha_of(blob + pos, r[i].len, got);
        if (strcmp(got, r[i].after)) QLORA_FAIL("%s: the new bytes' sha differs", r[i].name);
        prev = r[i].off + r[i].len;
        pos += r[i].len;
    }
    if (pos != blen) QLORA_FAIL("patch bytes and tensor list differ in length");

    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    pos = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t p0 = r[i].off / page * page, p1 = align_up(r[i].off + r[i].len, page);
        if (mprotect((void *)(m->map + p0), (size_t)(p1 - p0), PROT_READ | PROT_WRITE)) QLORA_FAIL("mprotect: %s", strerror(errno));
        memcpy((void *)(m->map + r[i].off), blob + pos, (size_t)r[i].len);
        if (mprotect((void *)(m->map + p0), (size_t)(p1 - p0), PROT_READ)) QLORA_FAIL("mprotect: %s", strerror(errno));
        pos += r[i].len;
    }
    memcpy(patch_sha, bsha, 65);
    fprintf(stderr, "ds4: patch %s: %u tensors, %.1f MiB over base %.12s, equals file %.12s\n",
            path, n, (double)blen / 1048576.0, base, after);
    ok = true;
fail:
    if (f) fclose(f);
    if (bf) fclose(bf);
    free(blob);
    free(r);
    return ok;
}
#undef QLORA_FAIL

/* After model_open, before the KV identity fold and any device registration. */
static bool qlora_prepare_model(ds4_engine *e, const ds4_engine_options *opt) {
    const ds4_qwen_ios_lora_options *lo = &opt->qwen_ios_lora;
    const bool patch = lo->patch && lo->patch[0];
    if (!patch && !lo->verify_sha256) return true;
    char hex[65], patch_sha[65];
    if (!e->model_sha256_set) {
        fprintf(stderr, "ds4: --patch and --verify-model-sha256 need --model-sha256\n");
        return false;
    }
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", e->model_sha256[i]);
    if (lo->verify_sha256) {
        char got[65];
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (e->model.fd < 0 || !qlora_file_sha(e->model.fd, e->model.file_size, got) || strcmp(got, hex)) {
            fprintf(stderr, "ds4: model sha256 check failed: the file is not %s\n", hex);
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, "ds4: model sha256 verified %s (%.1f s)\n", hex,
                (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9);
    }
    if (!patch) return true;
    ds4_str arch;
    if (!model_get_string(&e->model, "general.architecture", &arch) || !ds4_streq(arch, "qwen4exp") ||
        e->backend == DS4_BACKEND_METAL) {
        fprintf(stderr, "ds4: --patch supports Qwen on CUDA and the CPU reference only\n");
        return false;
    }
    if (opt->ssd_streaming || opt->load_slice || opt->tp.role != DS4_TP_NONE ||
        opt->distributed.role != DS4_DISTRIBUTED_NONE) {
        fprintf(stderr, "ds4: --patch needs the whole model in memory on one machine\n");
        return false;
    }
    /* Every other way to read weights goes around the mapping (file reads) or
     * could throw the overlaid pages away. */
    setenv("DS4_CUDA_NO_FD_CACHE", "1", 1);
    setenv("DS4_CUDA_KEEP_MODEL_PAGES", "1", 1);
#if defined(MADV_POPULATE_READ)
    /* CUDA copies from the mapping now: fault the pages in first (speed only;
     * a refusal, e.g. over the unmapped n-gram rows, changes nothing). */
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        const ds4_tensor *t = &e->model.tensors[i];
        if (t == e->model.ngram_tensor || t->abs_offset + t->bytes > e->model.size) continue;
        const uint64_t p0 = t->abs_offset & ~65535ull;
        (void)madvise((void *)(e->model.map + p0), (size_t)(t->abs_offset + t->bytes - p0), MADV_POPULATE_READ);
    }
#endif
    e->qwen_ios_patched = qlora_patch_apply(&e->model, lo->patch, hex, patch_sha) &&
                          ds4_model_sha256_parse(patch_sha, e->qwen_ios_patch_sha256);
    return e->qwen_ios_patched;
}

/* After the full-file sha256 fold: a KV checkpoint belongs to base + patch. */
static void qlora_fold_identity(ds4_engine *e) {
    if (!e->qwen_ios_patched) return;
    model_fp_word(e->model_fp_lane, 0x70617463682d6964ull);   /* "patch-id" */
    model_fp_update(e->model_fp_lane, e->qwen_ios_patch_sha256, 32);
    uint8_t fp[DS4_MODEL_FP_BYTES];
    ds4_engine_model_fingerprint(e, fp);
    char hex[2 * DS4_MODEL_FP_BYTES + 1];
    for (int i = 0; i < DS4_MODEL_FP_BYTES; i++) snprintf(hex + 2 * i, 3, "%02x", fp[i]);
    ds4_log(stderr, DS4_LOG_DEFAULT, "ds4: model identity %s after patch\n", hex);
}

int ds4_qwen_ios_lora_arg(ds4_qwen_ios_lora_options *o, const char **model_sha256,
                          const char *arg, const char *value) {
    if (!strcmp(arg, "--verify-model-sha256")) {
        o->verify_sha256 = true;
        return 1;
    }
    const char **dst = !strcmp(arg, "--patch") ? &o->patch :
                       !strcmp(arg, "--model-sha256") ? model_sha256 : NULL;
    if (!dst) return 0;
    if (!value || *dst) {
        fprintf(stderr, "ds4: %s %s\n", arg, value ? "given twice" : "needs a value");
        exit(2);
    }
    *dst = value;
    return 2;
}
