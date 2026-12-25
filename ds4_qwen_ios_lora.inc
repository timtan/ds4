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
 * patch_sha receives a sha256 over what was written where (every tensor's
 * name, type, offset, length and verified new sha).  The "after" file sha is
 * only what the table says; gate P compares against the real patched file. */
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
    qlora_sha id;
    qlora_sha_init(&id);
    for (uint32_t i = 0; i < n; i++) {
        snprintf(line, sizeof(line), "%s %u %" PRIu64 " %" PRIu64 " %s\n", r[i].name, r[i].type, r[i].off, r[i].len, r[i].after);
        qlora_sha_update(&id, line, strlen(line));
    }
    qlora_sha_hex(&id, patch_sha);
    fprintf(stderr, "ds4: patch %s: %u tensors, %.1f MiB over base %.12s; the table says this equals file %.12s\n",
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

/* ds4 is built with -ffast-math, where the compiler may drop isfinite(). */
static bool qlora_finite(const float *v, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        uint32_t b;
        memcpy(&b, v + i, 4);
        if ((b & 0x7f800000u) == 0x7f800000u) return false;
    }
    return true;
}

/* ---- LoRA adapters ----
 * File: llama.cpp's GGUF adapter layout plus qwen_ios.lora.* strings, written
 * by qwen_ios/scripts/ds4_lora/adapter.py (the format is described there). */
static void qlora_free(ds4_model *m) {
    if (!m->lora) return;
    for (uint64_t i = 0; i < m->lora->n_tensors; i++) {
        qlora_entry *e = &m->lora->entry[i];
        free(e->a);
        free(e->b);
#ifndef DS4_NO_GPU
        ds4_gpu_tensor_free(e->gpu_a);
        ds4_gpu_tensor_free(e->gpu_b);
#endif
    }
    free(m->lora->entry);
    free(m->lora);
    m->lora = NULL;
}

#ifndef DS4_NO_GPU
static bool qlora_upload(const ds4_model *m) {
    if (!m->lora) return true;
    for (uint64_t i = 0; i < m->lora->n_tensors; i++) {
        qlora_entry *e = &m->lora->entry[i];
        if (!e->rank || e->gpu_a) continue;
        const uint64_t na = (uint64_t)e->rank * e->in * sizeof(float), nb = (uint64_t)e->rank * e->out * sizeof(float);
        e->gpu_a = ds4_gpu_tensor_alloc(na);
        e->gpu_b = ds4_gpu_tensor_alloc(nb);
        if (!e->gpu_a || !e->gpu_b || !ds4_gpu_tensor_write(e->gpu_a, 0, e->a, na) ||
            !ds4_gpu_tensor_write(e->gpu_b, 0, e->b, nb)) return false;
    }
    return true;
}
#endif

/* The only tensors an adapter may change: every code path that reads them on
 * CUDA goes through qwen4_gemv once an adapter is present. */
static bool qlora_target(const char *name) {
    static const char *kind[] = { "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" };
    char want[128];
    for (uint32_t il = 0; il < 40u; il++)
        for (uint32_t k = 0; k < 3u; k++) {
            snprintf(want, sizeof(want), "blk.%u.%s.weight", il, kind[k]);
            if (!strcmp(name, want)) return true;
        }
    return false;
}

/* The text of a string value, NUL-terminated; NULL = missing. */
static char *qlora_text(const ds4_model *a, const char *key) {
    ds4_str s;
    if (!model_get_string(a, key, &s)) return NULL;
    char *z = xmalloc((size_t)s.len + 1u);
    memcpy(z, s.ptr, (size_t)s.len);
    z[s.len] = 0;
    return z;
}

/* A line of `text` that is exactly `line`? */
static bool qlora_has_line(const char *text, const char *line) {
    const size_t n = strlen(line);
    for (const char *p = text; *p;) {
        const char *q = strchr(p, '\n');
        if (!q) q = p + strlen(p);
        if ((size_t)(q - p) == n && !memcmp(p, line, n)) return true;
        p = *q ? q + 1 : q;
    }
    return false;
}

#define QLORA_FAIL(...) do { fprintf(stderr, "ds4: LoRA %s refused: ", path); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); goto fail; } while (0)

/* One adapter onto set.  *parents: "<content id> <scale f32 hex>\n" of what is
 * attached so far; this adapter's line is appended. */
static bool qlora_load_one(ds4_model *m, qlora_set *set, const char *arg, const char *base_sha,
                           char *parents, size_t parents_cap, bool experiment) {
    bool ok = false;
    char path[4096], line[512], got[65];
    float user = 1.0f, alpha = 0.0f;
    char *str[5] = {0};
    ds4_model a = { .fd = -1, .ngram_fd = -1 };
    snprintf(path, sizeof(path), "%s", arg);
    char *colon = strrchr(path, ':');
    if (colon && colon[1]) {
        char *end;
        const float v = strtof(colon + 1, &end);
        if (!*end) {
            user = v;
            *colon = 0;
        }
    }
    if (!qlora_finite(&user, 1)) QLORA_FAIL("bad scale");
    struct stat st;
    a.fd = open(path, O_RDONLY);
    if (a.fd < 0 || fstat(a.fd, &st) || st.st_size < 32) QLORA_FAIL("cannot open: %s", strerror(errno));
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, a.fd, 0);
    if (map == MAP_FAILED) QLORA_FAIL("cannot map: %s", strerror(errno));
    a.map = map;
    a.size = a.file_size = (uint64_t)st.st_size;
    model_parse_directory(&a);

    static const char *key[5] = { "general.type", "adapter.type", "qwen_ios.lora.content_id",
                                  "qwen_ios.lora.parents", "qwen_ios.lora.bases" };
    for (int i = 0; i < 5; i++)
        if (!(str[i] = qlora_text(&a, key[i]))) QLORA_FAIL("no %s", key[i]);
    const ds4_kv *kv = model_find_kv(&a, "adapter.lora.alpha");
    if (strcmp(str[0], "adapter") || strcmp(str[1], "lora") || !kv || kv->type != GGUF_VALUE_FLOAT32)
        QLORA_FAIL("not a LoRA adapter");
    memcpy(&alpha, a.map + kv->value_pos, 4);
    if (!qlora_finite(&alpha, 1) || alpha <= 0.0f) QLORA_FAIL("bad alpha");

    /* 1. the content is what its id says */
    uint32_t bits;
    memcpy(&bits, &alpha, 4);
    qlora_sha s;
    qlora_sha_init(&s);
    snprintf(line, sizeof(line), "qwen_ios.lora.v1 %08x\n", bits);
    qlora_sha_update(&s, line, strlen(line));
    if (!a.n_tensors || a.n_tensors % 2u) QLORA_FAIL("tensors are not in A, B pairs");
    for (uint64_t i = 0; i < a.n_tensors; i++) {
        const ds4_tensor *t = &a.tensors[i];
        if (t->type != DS4_TENSOR_F32 || t->ndim != 2 || t->name.len > 120) QLORA_FAIL("tensor %u is not a 2-D F32", (unsigned)i);
        snprintf(line, sizeof(line), "%.*s %" PRIu64 " %" PRIu64 "\n", (int)t->name.len, t->name.ptr, t->dim[0], t->dim[1]);
        qlora_sha_update(&s, line, strlen(line));
        qlora_sha_update(&s, a.map + t->abs_offset, t->bytes);
    }
    qlora_sha_hex(&s, got);
    if (strcmp(got, str[2])) QLORA_FAIL("content id differs from the content");

    /* 2. this base, and what is attached below, are what it was made for */
    snprintf(line, sizeof(line), "%s %" PRIu64 " ", base_sha, m->file_size);
    qlora_sha_of(m->map, m->tensor_data_pos, got);
    strcat(line, got);
    if (!qlora_has_line(str[4], line)) QLORA_FAIL("base %.12s is not one it was validated on", base_sha);
    if (strcmp(str[3], parents) || user != 1.0f) {
        if (!experiment) QLORA_FAIL("%s; --lora-experiment allows it", user != 1.0f ? "scale is not 1" :
                                    "the adapters attached below it are not its parents");
        set->experiment = true;
    }
    char *before = qlora_text(&a, "qwen_ios.lora.before");
    str[0] = (free(str[0]), before);
    if (!before) QLORA_FAIL("no qwen_ios.lora.before");

    /* 3. every pair fits its tensor, whose bytes are the expected ones */
    for (uint64_t i = 0; i < a.n_tensors; i += 2) {
        const ds4_tensor *ta = &a.tensors[i], *tb = ta + 1;
        char name[128];
        const uint32_t base_len = (uint32_t)ta->name.len > 7u ? (uint32_t)ta->name.len - 7u : 0u;
        snprintf(name, sizeof(name), "%.*s", (int)base_len, ta->name.ptr);
        if (!base_len || memcmp(ta->name.ptr + base_len, ".lora_a", 7) || tb->name.len != ta->name.len ||
            memcmp(tb->name.ptr, name, base_len) || memcmp(tb->name.ptr + base_len, ".lora_b", 7))
            QLORA_FAIL("tensors are not in A, B pairs");
        const ds4_tensor *w = model_find_tensor(m, name);
        if (!w || !qlora_target(name)) QLORA_FAIL("%s is not a tensor an adapter may change", name);
        const uint64_t R = ta->dim[1];
        if (ta->dim[0] != w->dim[0] || tb->dim[1] != w->dim[1] || tb->dim[0] != R || !R || R > 4096u)
            QLORA_FAIL("%s: shape", name);
        if (!qlora_finite((const float *)(a.map + ta->abs_offset), ta->bytes / 4u) ||
            !qlora_finite((const float *)(a.map + tb->abs_offset), tb->bytes / 4u)) QLORA_FAIL("%s: NaN or infinity", name);
        qlora_sha_of(m->map + w->abs_offset, w->bytes, got);
        snprintf(line, sizeof(line), "%s %s", name, got);
        if (!qlora_has_line(before, line)) QLORA_FAIL("%s: the base bytes are not the expected ones (already merged?)", name);

        qlora_entry *e = &set->entry[w - m->tensors];
        for (uint64_t j = 0; j < i; j += 2)
            if (ds4_str_eq(a.tensors[j].name, ta->name)) QLORA_FAIL("%s appears twice", name);
        const uint32_t r0 = e->rank, r1 = r0 + (uint32_t)R;
        e->in = (uint32_t)w->dim[0];
        e->out = (uint32_t)w->dim[1];
        e->a = xrealloc(e->a, (size_t)r1 * e->in * sizeof(float));
        memcpy(e->a + (size_t)r0 * e->in, a.map + ta->abs_offset, (size_t)ta->bytes);
        float *b = xmalloc((size_t)r1 * e->out * sizeof(float));
        const float *src = (const float *)(a.map + tb->abs_offset);
        const float scale = user * alpha / (float)R;
        for (uint32_t o = 0; o < e->out; o++) {
            if (r0) memcpy(b + (size_t)o * r1, e->b + (size_t)o * r0, r0 * sizeof(float));
            for (uint32_t r = 0; r < R; r++) b[(size_t)o * r1 + r0 + r] = scale * src[(size_t)o * R + r];
        }
        free(e->b);
        e->b = b;
        e->rank = r1;
        if (!qlora_finite(b, (uint64_t)r1 * e->out)) QLORA_FAIL("%s: the scaled B overflows", name);
    }
    memcpy(&bits, &user, 4);
    const size_t used = strlen(parents);
    if (snprintf(parents + used, parents_cap - used, "%s %08x\n", str[2], bits) >= (int)(parents_cap - used)) QLORA_FAIL("chain too long");
    fprintf(stderr, "ds4: LoRA %s: %" PRIu64 " tensors, content %.12s, alpha %g, scale %g\n",
            path, a.n_tensors / 2u, str[2], alpha, user);
    ok = true;
fail:
    for (int i = 0; i < 5; i++) free(str[i]);
    model_close(&a);
    return ok;
}
#undef QLORA_FAIL

static bool qlora_load(ds4_model *m, const ds4_qwen_ios_lora_options *o, const char *base_sha) {
    qlora_set *set = m->lora = xcalloc(1, sizeof(*set));
    set->n_tensors = m->n_tensors;
    set->entry = xcalloc((size_t)m->n_tensors, sizeof(*set->entry));
    char parents[DS4_QWEN_IOS_LORA_MAX * 80] = "", head[128], hex[65];
    for (uint32_t i = 0; i < o->n_lora; i++)
        if (!qlora_load_one(m, set, o->lora[i], base_sha, parents, sizeof(parents), o->lora_experiment)) return false;
    const char *only = getenv("DS4_TEST_QWEN4_LORA_ONLY");
    if (only) {   /* known-bad switch, see qwen4_gemv */
        fprintf(stderr, "ds4: DS4_TEST_QWEN4_LORA_ONLY=%s: the adapters are applied on one side only\n", only);
        set->experiment = true;
    }
    /* the same digest as lora_chain.py */
    qlora_sha s;
    qlora_sha_init(&s);
    snprintf(head, sizeof(head), "qwen_ios.lora_chain.v1\nbase %s\n", base_sha);
    qlora_sha_update(&s, head, strlen(head));
    qlora_sha_update(&s, parents, strlen(parents));
    qlora_sha_hex(&s, hex);
    fprintf(stderr, "ds4: LoRA chain %s%s\n", hex, set->experiment ? " EXPERIMENT (not for gates)" : "");
    return ds4_model_sha256_parse(hex, set->digest);
}

/* After model_open, before the KV identity fold and any device registration. */
static bool qlora_prepare_model(ds4_engine *e, const ds4_engine_options *opt) {
    const ds4_qwen_ios_lora_options *lo = &opt->qwen_ios_lora;
    const bool patch = lo->patch && lo->patch[0];
    if (!patch && !lo->n_lora && !lo->verify_sha256) return true;
    char hex[65], patch_sha[65];
    if (!e->model_sha256_set) {
        fprintf(stderr, "ds4: --patch, --lora and --verify-model-sha256 need --model-sha256\n");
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
    if (!patch && !lo->n_lora) return true;
    if (patch && lo->n_lora) {
        fprintf(stderr, "ds4: --patch and --lora cannot be combined\n");
        return false;
    }
    ds4_str arch;
    if (!model_get_string(&e->model, "general.architecture", &arch) || !ds4_streq(arch, "qwen4exp") ||
        e->backend == DS4_BACKEND_METAL) {
        fprintf(stderr, "ds4: --patch and --lora support Qwen on CUDA and the CPU reference only\n");
        return false;
    }
    if (opt->ssd_streaming || opt->load_slice || opt->tp.role != DS4_TP_NONE ||
        opt->distributed.role != DS4_DISTRIBUTED_NONE) {
        fprintf(stderr, "ds4: --patch and --lora need the whole model in memory on one machine\n");
        return false;
    }
    if (!patch) return qlora_load(&e->model, lo, hex);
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

/* After the full-file sha256 fold: a KV checkpoint belongs to base + patch + adapters. */
static void qlora_fold_identity(ds4_engine *e) {
    const qlora_set *lora = e->model.lora;
    if (e->qwen_ios_patched) {
        model_fp_word(e->model_fp_lane, 0x70617463682d6964ull);   /* "patch-id" */
        model_fp_update(e->model_fp_lane, e->qwen_ios_patch_sha256, 32);
    }
    if (lora) {
        model_fp_word(e->model_fp_lane, lora->experiment ? 0x6c6f72612d657870ull : 0x6c6f72612d696421ull);
        model_fp_update(e->model_fp_lane, lora->digest, 32);
    }
    if (!e->qwen_ios_patched && !lora) return;
    uint8_t fp[DS4_MODEL_FP_BYTES];
    ds4_engine_model_fingerprint(e, fp);
    char hex[2 * DS4_MODEL_FP_BYTES + 1];
    for (int i = 0; i < DS4_MODEL_FP_BYTES; i++) snprintf(hex + 2 * i, 3, "%02x", fp[i]);
    ds4_log(stderr, DS4_LOG_DEFAULT, "ds4: model identity %s after patch / LoRA\n", hex);
}

int ds4_qwen_ios_lora_arg(ds4_qwen_ios_lora_options *o, const char **model_sha256,
                          const char *arg, const char *value) {
    if (!strcmp(arg, "--verify-model-sha256")) {
        o->verify_sha256 = true;
        return 1;
    }
    if (!strcmp(arg, "--lora-experiment")) {
        o->lora_experiment = true;
        return 1;
    }
    if (!strcmp(arg, "--lora")) {
        if (!value || o->n_lora == DS4_QWEN_IOS_LORA_MAX) {
            fprintf(stderr, "ds4: --lora %s\n", value ? "given too many times" : "needs a value");
            exit(2);
        }
        o->lora[o->n_lora++] = value;
        return 2;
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
