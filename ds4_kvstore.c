#include "ds4_kvstore.h"

/* Shared disk KV checkpoint file support.
 *
 * The low-level file layout and payload helpers are intentionally shared.  The
 * ds4-server still owns the automatic byte-prefix cache policy built on top of
 * this file; ds4-agent uses only the same durable format for explicit sessions,
 * with its own policy in ds4_agent.c.  Protocol-specific extras, such as the
 * server's tool-id -> exact DSML trailer, are attached through trailer hooks and
 * still live with the protocol code that owns those mappings. */

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>

#define KV_CACHE_MAGIC0 'K'
#define KV_CACHE_MAGIC1 'V'
#define KV_CACHE_MAGIC2 'C'
/* 2 (qwen_ios): the header carries the model file identity (bytes 48..63). */
#define KV_CACHE_VERSION 2u
#define KV_CACHE_VERSION_LEGACY 1u
/* Header byte 20 carries the graph-payload ABI.  It is separate from the outer
 * file version because the KVC envelope can remain stable while the serialized
 * ds4_session internals become unsafe to restore across runtime changes. */
#define KV_CACHE_PAYLOAD_ABI 2u
#define KV_CACHE_DEFAULT_MIN_TOKENS 512
#define KV_CACHE_DEFAULT_COLD_MAX_TOKENS 30000
/* Tokenizers may merge text across the prompt boundary. Trimming a small tail
 * still improves the cheap token-prefix path, while text-prefix lookup handles
 * cases where canonical prompt tokenization spells the same bytes differently.
 * The 2048 alignment also matches the backend prefill chunk schedule, which
 * keeps compressor row finalization identical to a cold full prompt. */
#define KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS 32
#define KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS 2048
#define KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS 10000
/* qwen_ios prefix KV: the app's chat system block is ~206 tokens. */
#define KV_CACHE_DEFAULT_PREFIX_MIN_TOKENS 128
/* Disk-hit counts are evidence that a checkpoint was useful, but only while
 * the workload still resembles the one that produced those hits. */
#define KV_CACHE_MIN_EFFECTIVE_HITS 0.01
/* A continued checkpoint that is a strict prefix of the incoming store is a
 * routine waypoint on the same path. Keep recent hits meaningful, but make
 * never-hit or stale waypoints cheap victims while pre-evicting for the new
 * store. */
#define KV_CACHE_CONTINUED_PREFIX_MIN_FACTOR 0.05
#define KV_CACHE_CONTINUED_PREFIX_HIT_FACTOR 0.45
/* Cold/evict/shutdown checkpoints are intentional anchors, not just automatic
 * waypoints in a single growing conversation. Give them a soft prior so they
 * survive comparable continued entries, while still allowing pressure and poor
 * density to evict them. */
#define KV_CACHE_ANCHOR_REASON_SCORE_FACTOR 2.0

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} kv_buf;

static void kv_die(const char *msg) {
    fprintf(stderr, "ds4-kvstore: %s\n", msg);
    exit(1);
}

static void *kv_xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) kv_die("out of memory");
    return p;
}

static void *kv_xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) kv_die("out of memory");
    return p;
}

static char *kv_xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = kv_xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static void kv_buf_reserve(kv_buf *b, size_t add) {
    if (add > SIZE_MAX - b->len - 1) kv_die("buffer overflow");
    size_t need = b->len + add + 1;
    if (need <= b->cap) return;
    size_t cap = b->cap ? b->cap * 2 : 256;
    while (cap < need) cap *= 2;
    b->ptr = kv_xrealloc(b->ptr, cap);
    b->cap = cap;
}

static void kv_buf_append(kv_buf *b, const void *p, size_t n) {
    kv_buf_reserve(b, n);
    memcpy(b->ptr + b->len, p, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static void kv_buf_putc(kv_buf *b, char c) {
    kv_buf_append(b, &c, 1);
}

static void kv_buf_puts(kv_buf *b, const char *s) {
    kv_buf_append(b, s, strlen(s));
}

static void kv_buf_printf(kv_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) kv_die("vsnprintf failed");
    kv_buf_reserve(b, (size_t)n);
    vsnprintf(b->ptr + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

static char *kv_buf_take(kv_buf *b) {
    if (!b->ptr) return kv_xstrdup("");
    char *p = b->ptr;
    memset(b, 0, sizeof(*b));
    return p;
}

static double kv_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static const char *kv_log_name(const ds4_kvstore *kc) {
    return kc && kc->log_name ? kc->log_name : "ds4";
}

static void kv_logf(ds4_kvstore *kc, ds4_kvstore_log_type type,
                    const char *fmt, ...) {
    if (!kc || !kc->log) return;
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return;
    }
    char *msg = kv_xmalloc((size_t)n + 1);
    vsnprintf(msg, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    kc->log(kc->log_ud, type, msg);
    free(msg);
}

ds4_kvstore_options ds4_kvstore_default_options(void) {
    return (ds4_kvstore_options){
        .min_tokens = KV_CACHE_DEFAULT_MIN_TOKENS,
        .cold_max_tokens = KV_CACHE_DEFAULT_COLD_MAX_TOKENS,
        .continued_interval_tokens = KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS,
        .boundary_trim_tokens = KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS,
        .boundary_align_tokens = KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS,
        .prefix_min_tokens = KV_CACHE_DEFAULT_PREFIX_MIN_TOKENS,
    };
}

uint8_t ds4_kvstore_reason_code(const char *reason) {
    if (!reason) return DS4_KVSTORE_REASON_UNKNOWN;
    if (!strcmp(reason, "cold")) return DS4_KVSTORE_REASON_COLD;
    if (!strcmp(reason, "continued")) return DS4_KVSTORE_REASON_CONTINUED;
    if (!strcmp(reason, "evict")) return DS4_KVSTORE_REASON_EVICT;
    if (!strcmp(reason, "shutdown")) return DS4_KVSTORE_REASON_SHUTDOWN;
    if (!strcmp(reason, "agent-system")) return DS4_KVSTORE_REASON_AGENT_SYSTEM;
    if (!strcmp(reason, "agent-session")) return DS4_KVSTORE_REASON_AGENT_SESSION;
    if (!strcmp(reason, "prefix")) return DS4_KVSTORE_REASON_PREFIX;
    return DS4_KVSTORE_REASON_UNKNOWN;
}

const char *ds4_kvstore_key_kind(uint8_t ext_flags) {
    if (ext_flags & DS4_KVSTORE_EXT_RESPONSES_VISIBLE) return "responses-visible";
    if (ext_flags & DS4_KVSTORE_EXT_THINKING_VISIBLE) return "thinking-visible";
    return "token-text";
}

void ds4_kvstore_le_put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void kv_le_put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

uint32_t ds4_kvstore_le_get32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t kv_le_get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

typedef struct {
    uint32_t h[5];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} sha1_ctx;

static uint32_t rol32(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}

static void sha1_transform(sha1_ctx *c, const uint8_t block[64]) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 80; i++)
        w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

    uint32_t a = c->h[0], b = c->h[1], d = c->h[3], e = c->h[4];
    uint32_t cc = c->h[2];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) {
            f = (b & cc) | ((~b) & d);
            k = 0x5a827999u;
        } else if (i < 40) {
            f = b ^ cc ^ d;
            k = 0x6ed9eba1u;
        } else if (i < 60) {
            f = (b & cc) | (b & d) | (cc & d);
            k = 0x8f1bbcdcu;
        } else {
            f = b ^ cc ^ d;
            k = 0xca62c1d6u;
        }
        uint32_t tmp = rol32(a, 5) + f + e + k + w[i];
        e = d;
        d = cc;
        cc = rol32(b, 30);
        b = a;
        a = tmp;
    }
    c->h[0] += a;
    c->h[1] += b;
    c->h[2] += cc;
    c->h[3] += d;
    c->h[4] += e;
}

static void sha1_init(sha1_ctx *c) {
    c->h[0] = 0x67452301u;
    c->h[1] = 0xefcdab89u;
    c->h[2] = 0x98badcfeu;
    c->h[3] = 0x10325476u;
    c->h[4] = 0xc3d2e1f0u;
    c->bytes = 0;
    c->used = 0;
}

static void sha1_update(sha1_ctx *c, const void *ptr, size_t len) {
    const uint8_t *p = ptr;
    c->bytes += len;
    while (len != 0) {
        size_t n = 64 - c->used;
        if (n > len) n = len;
        memcpy(c->block + c->used, p, n);
        c->used += n;
        p += n;
        len -= n;
        if (c->used == 64) {
            sha1_transform(c, c->block);
            c->used = 0;
        }
    }
}

static void sha1_final(sha1_ctx *c, uint8_t out[20]) {
    uint64_t bits = c->bytes * 8;
    uint8_t one = 0x80;
    uint8_t zero = 0;
    sha1_update(c, &one, 1);
    while (c->used != 56) sha1_update(c, &zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[7 - i] = (uint8_t)(bits >> (8 * i));
    sha1_update(c, len, sizeof(len));
    for (int i = 0; i < 5; i++) {
        out[i * 4] = (uint8_t)(c->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)c->h[i];
    }
}

static void hex20(const uint8_t in[20], char out[41]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 20; i++) {
        out[i * 2] = hex[in[i] >> 4];
        out[i * 2 + 1] = hex[in[i] & 15];
    }
    out[40] = '\0';
}

void ds4_kvstore_sha1_bytes_hex(const void *ptr, size_t len, char out[41]) {
    sha1_ctx c;
    sha1_init(&c);
    sha1_update(&c, ptr, len);
    uint8_t digest[20];
    sha1_final(&c, digest);
    hex20(digest, out);
}

bool ds4_kvstore_sha_hex_name(const char *name, char sha[41]) {
    if (strlen(name) != 43 || strcmp(name + 40, ".kv")) return false;
    for (int i = 0; i < 40; i++) {
        if (!isxdigit((unsigned char)name[i])) return false;
        sha[i] = (char)tolower((unsigned char)name[i]);
    }
    sha[40] = '\0';
    return true;
}

char *ds4_kvstore_path_join(const char *dir, const char *name) {
    kv_buf b = {0};
    kv_buf_puts(&b, dir);
    if (b.len == 0 || b.ptr[b.len - 1] != '/') kv_buf_putc(&b, '/');
    kv_buf_puts(&b, name);
    return kv_buf_take(&b);
}

char *ds4_kvstore_path_for_sha(ds4_kvstore *kc, const char sha[41]) {
    char name[44];
    memcpy(name, sha, 40);
    memcpy(name + 40, ".kv", 4);
    return ds4_kvstore_path_join(kc->dir, name);
}

static bool kv_mkdir_p(const char *path) {
    if (!path || !path[0]) return false;
    char *tmp = kv_xstrdup(path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
            free(tmp);
            return false;
        }
        *p = '/';
    }
    bool ok = mkdir(tmp, 0700) == 0 || errno == EEXIST;
    free(tmp);
    return ok;
}

void ds4_kvstore_entry_free(ds4_kvstore_entry *e) {
    free(e->path);
    memset(e, 0, sizeof(*e));
}

void ds4_kvstore_clear(ds4_kvstore *kc) {
    for (int i = 0; i < kc->len; i++) ds4_kvstore_entry_free(&kc->entry[i]);
    free(kc->entry);
    kc->entry = NULL;
    kc->len = 0;
    kc->cap = 0;
}

static void kv_cache_push(ds4_kvstore *kc, ds4_kvstore_entry e) {
    if (kc->len == kc->cap) {
        kc->cap = kc->cap ? kc->cap * 2 : 16;
        kc->entry = kv_xrealloc(kc->entry, (size_t)kc->cap * sizeof(kc->entry[0]));
    }
    kc->entry[kc->len++] = e;
}

void ds4_kvstore_fill_header(uint8_t h[DS4_KVSTORE_FIXED_HEADER],
                             uint8_t model_id, uint8_t quant_bits,
                             const uint8_t model_fp[DS4_MODEL_FP_BYTES],
                             uint8_t reason, uint8_t ext_flags,
                             uint32_t tokens, uint32_t hits, uint32_t ctx_size,
                             uint64_t created_at, uint64_t last_used,
                             uint64_t payload_bytes) {
    memset(h, 0, DS4_KVSTORE_FIXED_HEADER);
    h[0] = KV_CACHE_MAGIC0;
    h[1] = KV_CACHE_MAGIC1;
    h[2] = KV_CACHE_MAGIC2;
    h[3] = KV_CACHE_VERSION;
    h[4] = quant_bits;
    h[5] = reason;
    h[6] = ext_flags;
    h[7] = model_id;
    ds4_kvstore_le_put32(h + 8, tokens);
    ds4_kvstore_le_put32(h + 12, hits);
    ds4_kvstore_le_put32(h + 16, ctx_size);
    h[20] = KV_CACHE_PAYLOAD_ABI;
    kv_le_put64(h + 24, created_at);
    kv_le_put64(h + 32, last_used);
    kv_le_put64(h + 40, payload_bytes);
    if (model_fp) memcpy(h + DS4_KVSTORE_MODEL_FP_OFFSET, model_fp, DS4_MODEL_FP_BYTES);
}

static void kv_fold_word(uint8_t fp[DS4_MODEL_FP_BYTES], uint64_t word) {
    /* splitmix64 of a tagged word: any two words give unrelated bytes */
    uint64_t z = 0x6e756d6572696373ull ^ (word * 0x9e3779b97f4a7c15ull);   /* "numerics" */
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const uint64_t w = (z << 29) | (z >> 35);
    for (int i = 0; i < 8; i++) {
        fp[i] ^= (uint8_t)(z >> (8 * i));
        fp[8 + i] ^= (uint8_t)(w >> (8 * i));
    }
}

void ds4_kvstore_fold_numerics_tag(uint8_t fp[DS4_MODEL_FP_BYTES]) {
    uint64_t tag = DS4_KVSTORE_NUMERICS_TAG;
    const char *t = getenv("DS4_TEST_KV_NUMERICS_TAG");
    if (t && t[0]) tag = strtoull(t, NULL, 10);
    kv_fold_word(fp, tag);
}
/* Switches that only size, schedule or print: the results are bit-identical
 * (S1 compares streaming, paging and handshake paths), or, for the image and
 * draft limits, no stored state depends on them. */
static const char *const kv_env_no_effect[] = {
    "DS4_QWEN4_SSD_BUDGET_MIB", "DS4_QWEN4_KV_POOL_BLOCKS", "DS4_QWEN4_EVENT_HANDSHAKE",
    "DS4_QWEN4_MTP_DEPTH", "DS4_QWEN4_IMAGE_MAX_TOKENS", "DS4_QWEN4_SPEC_TRACE",
    "DS4_QWEN4_TRACE", "DS4_QWEN4_TIMING", "DS4_QWEN4_BATCH_TIMING", "DS4_QWEN4_KV_PAGE_STATS",
    "DS4_QWEN4_SEL_STATS", "DS4_QWEN4_HS_DEBUG", "DS4_METAL_STREAMING_EXPERT_SLAB_MB",
    "DS4_METAL_MEMORY_REPORT",
};

uint64_t ds4_kvstore_run_config(char *const *envp, uint32_t prefill_chunk) {
    uint64_t sum = 0;
    ds4_kvstore_xxh64 x;
    for (; envp && *envp; envp++) {
        const char *v = *envp;
        if (strncmp(v, "DS4_QWEN4_", 10) && strncmp(v, "DS4_METAL_", 10)) continue;
        const size_t name = strcspn(v, "=");
        bool skip = false;
        for (size_t i = 0; i < sizeof(kv_env_no_effect) / sizeof(kv_env_no_effect[0]); i++)
            if (strlen(kv_env_no_effect[i]) == name && !strncmp(kv_env_no_effect[i], v, name)) skip = true;
        if (skip) continue;
        ds4_kvstore_xxh64_init(&x, 1);
        ds4_kvstore_xxh64_update(&x, v, strlen(v));
        sum += ds4_kvstore_xxh64_final(&x);   /* a sum: the order in envp does not matter */
    }
    ds4_kvstore_xxh64_init(&x, 2);
    uint8_t b[4];
    ds4_kvstore_le_put32(b, prefill_chunk);
    ds4_kvstore_xxh64_update(&x, b, sizeof(b));
    return sum + (prefill_chunk ? ds4_kvstore_xxh64_final(&x) : 0);
}

/* read once: the engine reads its switches once too, and the app may call
 * setenv on another thread later */
static uint64_t kv_run_env;
extern char **environ;
static void kv_run_config_init(void) {
    kv_run_env = ds4_kvstore_run_config(environ, 0);
}

void ds4_kvstore_bind_model(ds4_kvstore *kc, ds4_engine *engine) {
    if (!kc || !engine) return;
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, kv_run_config_init);
    ds4_engine_model_fingerprint(engine, kc->model_fp);
    ds4_kvstore_fold_numerics_tag(kc->model_fp);
    kv_fold_word(kc->model_fp, kv_run_env + ds4_kvstore_run_config(NULL, ds4_engine_prefill_chunk(engine)));
}

int ds4_kvstore_min_tokens_for_reason(const ds4_kvstore *kc, uint8_t reason) {
    if (reason == DS4_KVSTORE_REASON_PREFIX) {
        const int m = kc->opt.prefix_min_tokens;
        return m > 0 ? m : INT_MAX;
    }
    return kc->opt.min_tokens;
}

static bool kv_ignore_model_identity(void) {
    const char *v = getenv("DS4_TEST_KV_IGNORE_MODEL_ID");
    return v && !strcmp(v, "1");
}

static bool kv_model_fp_equal(const uint8_t *a, const uint8_t *b) {
    return kv_ignore_model_identity() || !memcmp(a, b, DS4_MODEL_FP_BYTES);
}

bool ds4_kvstore_entry_model_ok(const ds4_kvstore *kc, const ds4_kvstore_entry *e) {
    if (!kc || !e || e->legacy) return false;
    return kv_model_fp_equal(e->model_fp, kc->model_fp);
}

static void kv_fp_hex(const uint8_t fp[DS4_MODEL_FP_BYTES], char out[2 * DS4_MODEL_FP_BYTES + 1]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < (int)DS4_MODEL_FP_BYTES; i++) {
        out[2 * i] = hex[fp[i] >> 4];
        out[2 * i + 1] = hex[fp[i] & 15];
    }
    out[2 * DS4_MODEL_FP_BYTES] = '\0';
}

/* routed-expert quantizations whose checkpoints the store keys on */
bool ds4_kvstore_quant_bits_supported(int quant_bits) {
    return quant_bits == 2 || quant_bits == 4 || quant_bits == 5 ||
           quant_bits == 6 || quant_bits == 8 || quant_bits == 16 ||
           quant_bits == 32;
}

bool ds4_kvstore_read_header(FILE *fp, ds4_kvstore_entry *e,
                             uint32_t *text_bytes) {
    uint8_t h[DS4_KVSTORE_FIXED_HEADER];
    if (fread(h, 1, sizeof(h), fp) != sizeof(h)) return false;
    if (h[0] != KV_CACHE_MAGIC0 || h[1] != KV_CACHE_MAGIC1 ||
        h[2] != KV_CACHE_MAGIC2 || h[3] != KV_CACHE_VERSION) return false;
    if (h[20] != KV_CACHE_PAYLOAD_ABI) return false;
    e->quant_bits = h[4];
    e->reason = h[5] <= DS4_KVSTORE_REASON_PREFIX ? h[5] :
                DS4_KVSTORE_REASON_UNKNOWN;
    e->ext_flags = h[6];
    e->model_id = h[7];
    e->tokens = ds4_kvstore_le_get32(h + 8);
    e->hits = ds4_kvstore_le_get32(h + 12);
    e->ctx_size = ds4_kvstore_le_get32(h + 16);
    e->created_at = kv_le_get64(h + 24);
    e->last_used = kv_le_get64(h + 32);
    e->payload_bytes = kv_le_get64(h + 40);
    memcpy(e->model_fp, h + DS4_KVSTORE_MODEL_FP_OFFSET, DS4_MODEL_FP_BYTES);
    e->legacy = false;
    uint8_t tb[4];
    if (fread(tb, 1, sizeof(tb), fp) != sizeof(tb)) return false;
    *text_bytes = ds4_kvstore_le_get32(tb);
    e->text_bytes = *text_bytes;
    return e->tokens != 0 && ds4_kvstore_quant_bits_supported(e->quant_bits);
}

/* qwen_ios: a KVC v1 file (no model identity).  Parsed only so the budget can
 * count and evict it; e->legacy keeps it from ever being loaded. */
static bool kv_read_legacy_entry(const char *path, const struct stat *st,
                                 const char sha[41], ds4_kvstore_entry *out) {
    if (st->st_size < (off_t)(DS4_KVSTORE_V1_FIXED_HEADER + 4)) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    uint8_t h[DS4_KVSTORE_V1_FIXED_HEADER + 4];
    const bool ok = fread(h, 1, sizeof(h), fp) == sizeof(h);
    fclose(fp);
    if (!ok || h[0] != KV_CACHE_MAGIC0 || h[1] != KV_CACHE_MAGIC1 ||
        h[2] != KV_CACHE_MAGIC2 || h[3] != KV_CACHE_VERSION_LEGACY) return false;
    ds4_kvstore_entry e = {0};
    e.legacy = true;
    e.quant_bits = h[4];
    e.reason = h[5] <= DS4_KVSTORE_REASON_PREFIX ? h[5] : DS4_KVSTORE_REASON_UNKNOWN;
    e.ext_flags = h[6];
    e.model_id = h[7];
    e.tokens = ds4_kvstore_le_get32(h + 8);
    e.hits = ds4_kvstore_le_get32(h + 12);
    e.ctx_size = ds4_kvstore_le_get32(h + 16);
    e.created_at = kv_le_get64(h + 24);
    e.last_used = kv_le_get64(h + 32);
    e.payload_bytes = kv_le_get64(h + 40);
    e.text_bytes = ds4_kvstore_le_get32(h + DS4_KVSTORE_V1_FIXED_HEADER);
    memcpy(e.sha, sha, 41);
    e.path = kv_xstrdup(path);
    e.file_size = (uint64_t)st->st_size;
    *out = e;
    return true;
}

bool ds4_kvstore_read_entry_file(const char *path, const char sha[41],
                                 ds4_kvstore_entry *out) {
    struct stat st;
    if (stat(path, &st) != 0 ||
        st.st_size < (off_t)(DS4_KVSTORE_FIXED_HEADER + 4))
        return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    ds4_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &e, &text_bytes);
    fclose(fp);
    if (!ok) return kv_read_legacy_entry(path, &st, sha, out);
    const uint64_t fixed = DS4_KVSTORE_FIXED_HEADER + 4ull;
    if (UINT64_MAX - fixed < (uint64_t)text_bytes ||
        UINT64_MAX - fixed - (uint64_t)text_bytes < e.payload_bytes)
        return false;
    const uint64_t expected = fixed + (uint64_t)text_bytes + e.payload_bytes;
    if ((uint64_t)st.st_size < expected) return false;
    memcpy(e.sha, sha, 41);
    e.path = kv_xstrdup(path);
    e.file_size = (uint64_t)st.st_size;
    *out = e;
    return true;
}

static void kv_cache_refresh(ds4_kvstore *kc) {
    if (!kc->enabled) return;
    ds4_kvstore_clear(kc);
    DIR *d = opendir(kc->dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char sha[41];
        if (!ds4_kvstore_sha_hex_name(de->d_name, sha)) continue;
        char *path = ds4_kvstore_path_join(kc->dir, de->d_name);
        ds4_kvstore_entry e = {0};
        if (ds4_kvstore_read_entry_file(path, sha, &e)) {
            if (e.legacy && !kc->legacy_logged) {
                kc->legacy_logged = true;
                kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                        "%s: kv cache has old-format (KVC v1, no model identity) entries, e.g. %s: never loaded, evicted first",
                        kv_log_name(kc), path);
            }
            kv_cache_push(kc, e);
        }
        free(path);
    }
    closedir(d);
}

bool ds4_kvstore_touch_file(const char *path, uint32_t hits) {
    FILE *fp = fopen(path, "r+b");
    if (!fp) return false;
    ds4_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &e, &text_bytes);
    if (ok) {
        uint8_t h[DS4_KVSTORE_FIXED_HEADER];
        uint64_t now = (uint64_t)time(NULL);
        ds4_kvstore_fill_header(h, e.model_id, e.quant_bits, e.model_fp, e.reason, e.ext_flags,
                                e.tokens, hits, e.ctx_size,
                                e.created_at, now, e.payload_bytes);
        ok = fseek(fp, 0, SEEK_SET) == 0 &&
             fwrite(h, 1, sizeof(h), fp) == sizeof(h);
    }
    fclose(fp);
    return ok;
}

static bool kv_cache_incoming_supersedes_continued(
        const ds4_kvstore_entry *e,
        const ds4_kvstore_eviction_context *incoming) {
    if (!e || !incoming || !incoming->text) return false;
    if (e->reason != DS4_KVSTORE_REASON_CONTINUED) return false;
    if (e->text_bytes == 0 || e->text_bytes > SIZE_MAX) return false;
    if ((size_t)e->text_bytes >= incoming->text_len) return false;
    if (e->model_id != incoming->model_id) return false;
    if (e->legacy) return false;
    if (incoming->model_fp && !kv_model_fp_equal(e->model_fp, incoming->model_fp)) return false;
    if (incoming->reject_different_quant &&
        e->quant_bits != incoming->quant_bits)
        return false;
    /* A smaller-context checkpoint can be loaded by a larger context, but not
     * the reverse.  The incoming checkpoint dominates this one only if it is at
     * least as widely reusable. */
    if (incoming->ctx_size > e->ctx_size) return false;

    char prefix_sha[41];
    ds4_kvstore_sha1_bytes_hex(incoming->text, (size_t)e->text_bytes,
                               prefix_sha);
    return !strcmp(prefix_sha, e->sha);
}

static bool kv_cache_reason_is_anchor(uint8_t reason) {
    return reason == DS4_KVSTORE_REASON_COLD ||
           reason == DS4_KVSTORE_REASON_PREFIX ||
           reason == DS4_KVSTORE_REASON_EVICT ||
           reason == DS4_KVSTORE_REASON_SHUTDOWN;
}

/* Value density (tokens per byte, decayed hits, anchor prior).  Eviction now
 * orders by recency first (kv_cache_victim_cmp); this is only a tie-break and
 * the DS4_KV_EVICT_LEGACY order. */
double ds4_kvstore_entry_eviction_score(
        const ds4_kvstore_entry *e,
        const ds4_tokens *live,
        uint64_t now,
        const ds4_kvstore_eviction_context *incoming) {
    if (!e || e->file_size == 0) return 0.0;
    (void)live;
    double effective_hits = (double)e->hits;
    uint64_t used_at = e->last_used ? e->last_used : e->created_at;
    if (used_at == 0) {
        effective_hits = 0.0;
    } else if (now > used_at) {
        double elapsed = (double)(now - used_at);
        effective_hits *= exp2(-elapsed / (double)DS4_KVSTORE_HIT_HALF_LIFE_SECONDS);
        if (effective_hits < KV_CACHE_MIN_EFFECTIVE_HITS) effective_hits = 0.0;
    }
    double score = (effective_hits + 1.0) *
                   (double)e->tokens / (double)e->file_size;
    if (kv_cache_reason_is_anchor(e->reason))
        score *= KV_CACHE_ANCHOR_REASON_SCORE_FACTOR;
    if (kv_cache_incoming_supersedes_continued(e, incoming)) {
        double h = effective_hits > 0.0 ?
            effective_hits / (effective_hits + 1.0) : 0.0;
        score *= KV_CACHE_CONTINUED_PREFIX_MIN_FACTOR +
                 KV_CACHE_CONTINUED_PREFIX_HIT_FACTOR * h;
    }
    return score;
}

static uint64_t kv_cache_entry_used_at(const ds4_kvstore_entry *e) {
    return e->last_used ? e->last_used : e->created_at;
}

/* Eviction order (first victim first):
 *   1. continued checkpoints that are a strict byte prefix of the incoming
 *      store: the same conversation, now saved further along;
 *   2. least recently used (last_used, else created_at);
 *   3. ties: fewer hits, then the old value-density score (tokens per byte,
 *      anchor reasons x2), then older creation time.
 * Recency decides, not value density: a just-saved conversation (hits=0) must
 * outlive old long saves, or switching back to it re-prefills. */
static int kv_cache_victim_cmp(const ds4_kvstore_entry *a, bool sa,
                               const ds4_kvstore_entry *b, bool sb,
                               const ds4_tokens *live,
                               uint64_t now) {
    if (sa != sb) return sa ? -1 : 1;
    if (a->legacy != b->legacy) return a->legacy ? -1 : 1;   /* can never be loaded */
    const uint64_t ua = kv_cache_entry_used_at(a);
    const uint64_t ub = kv_cache_entry_used_at(b);
    if (ua != ub) return ua < ub ? -1 : 1;
    if (a->hits != b->hits) return a->hits < b->hits ? -1 : 1;
    const double va = ds4_kvstore_entry_eviction_score(a, live, now, NULL);
    const double vb = ds4_kvstore_entry_eviction_score(b, live, now, NULL);
    if (va != vb) return va < vb ? -1 : 1;
    if (a->created_at != b->created_at) return a->created_at < b->created_at ? -1 : 1;
    return 0;
}

/* DS4_KV_EVICT_LEGACY=1: the pre-2026-12 density-score order, kept only as
 * the known-bad control for the switch-back tests. */
static bool kv_cache_evict_legacy(void) {
    const char *v = getenv("DS4_KV_EVICT_LEGACY");
    return v && !strcmp(v, "1");
}

void ds4_kvstore_evict(ds4_kvstore *kc, const ds4_tokens *live,
                       uint64_t extra_bytes,
                       const ds4_kvstore_eviction_context *incoming) {
    if (!kc->enabled || kc->budget_bytes == 0) return;
    if (extra_bytes > kc->budget_bytes) return;
    kv_cache_refresh(kc);
    const uint64_t now = (uint64_t)time(NULL);
    const bool legacy = kv_cache_evict_legacy();
    char incoming_sha[41] = {0};
    if (incoming && incoming->text)
        ds4_kvstore_sha1_bytes_hex(incoming->text, incoming->text_len,
                                   incoming_sha);
    uint64_t total = 0;
    for (int i = 0; i < kc->len; i++) total += kc->entry[i].file_size;
    const uint64_t target = kc->budget_bytes - extra_bytes;
    if (total <= target) return;
    bool *superseded = kv_xmalloc((size_t)(kc->len > 0 ? kc->len : 1) * sizeof(bool));
    for (int i = 0; i < kc->len; i++)
        superseded[i] = kv_cache_incoming_supersedes_continued(&kc->entry[i],
                                                               incoming);
    while (total > target && kc->len > 0) {
        int victim = -1;
        double victim_score = 0.0;
        for (int i = 0; i < kc->len; i++) {
            const ds4_kvstore_entry *e = &kc->entry[i];
            if (!legacy) {
                /* The checkpoint being saved and the one saved last are the
                 * conversations in use: never victims. */
                if (incoming_sha[0] && !strcmp(e->sha, incoming_sha)) continue;
                if (kc->protect_sha[0] && !strcmp(e->sha, kc->protect_sha)) continue;
                if (victim < 0 ||
                    kv_cache_victim_cmp(e, superseded[i],
                                        &kc->entry[victim], superseded[victim],
                                        live, now) < 0)
                    victim = i;
                continue;
            }
            double score =
                ds4_kvstore_entry_eviction_score(e, live, now, incoming);
            if (victim < 0 || score < victim_score ||
                (score == victim_score &&
                 e->last_used < kc->entry[victim].last_used))
            {
                victim = i;
                victim_score = score;
            }
        }
        if (victim < 0) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache over budget by %.2f MiB but only protected entries remain",
                    kv_log_name(kc),
                    (double)(total - target) / (1024.0 * 1024.0));
            break;
        }
        ds4_kvstore_entry e = kc->entry[victim];
        const int unlinked = unlink(e.path) == 0;
        const int gone = unlinked || errno == ENOENT;   /* already deleted elsewhere: same effect */
        if (gone) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache evicted reason=disk-cache-full tokens=%u hits=%u size=%.2f MiB age=%llus file=%s",
                    kv_log_name(kc),
                    e.tokens,
                    e.hits,
                    (double)e.file_size / (1024.0 * 1024.0),
                    (unsigned long long)(now > kv_cache_entry_used_at(&e) ?
                                         now - kv_cache_entry_used_at(&e) : 0),
                    e.path ? e.path : "?");
            if (total >= e.file_size) total -= e.file_size;
            else total = 0;
        } else {
            /* Could not delete: drop it from this pass (it no longer counts
             * against the target, the next refresh sees it again) and keep
             * evicting others instead of abandoning the pass (DeepSeek review). */
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache evict failed (%s) file=%s",
                    kv_log_name(kc), strerror(errno), e.path ? e.path : "?");
            if (total >= e.file_size) total -= e.file_size;
            else total = 0;
        }
        ds4_kvstore_entry_free(&e);
        memmove(kc->entry + victim, kc->entry + victim + 1,
                (size_t)(kc->len - victim - 1) * sizeof(kc->entry[0]));
        memmove(superseded + victim, superseded + victim + 1,
                (size_t)(kc->len - victim - 1) * sizeof(superseded[0]));
        kc->len--;
    }
    free(superseded);
}

/* qwen_ios: a store write goes to "<sha>.kv.tmp.<pid>" (its payload is
 * staged first in "payload.kv.tmp.<pid>.XXXXXX") and is renamed when
 * complete, so a process killed mid-write (iOS terminating a suspended app
 * during a background save) never leaves a partial .kv, only these temp
 * files.  They are not .kv files, so the budget never sees them: remove the
 * ones whose writer is gone, and any older than a few hours (a reused pid). */
#define KV_CACHE_STALE_TMP_SECONDS (6 * 3600)

/* qwen_ios: set by the background save on its own thread (the app may be
 * killed right after): its entry is fsynced before the rename publishes it.
 * Foreground writes (cold anchor, evict, continued) keep fflush + rename. */
static _Thread_local int g_kvstore_durable;
void ds4_kvstore_set_durable_writes(int on) { g_kvstore_durable = on != 0; }
static long kv_cache_tmp_writer_pid(const char *name) {
    const char *t = strstr(name, ".kv.tmp.");
    if (!t) return -1;
    const size_t prefix = (size_t)(t - name);
    if (prefix == 40) {
        for (size_t i = 0; i < 40; i++) if (!isxdigit((unsigned char)name[i])) return -1;
    } else if (prefix != 7 || strncmp(name, "payload", 7)) {
        return -1;
    }
    char *end = NULL;
    const long pid = strtol(t + 8, &end, 10);
    if (!end || end == t + 8 || pid <= 0) return -1;
    if (prefix == 40 ? *end != '\0' : *end != '.') return -1;
    return pid;
}

static void kv_cache_remove_stale_tmp(ds4_kvstore *kc) {
    DIR *d = opendir(kc->dir);
    if (!d) return;
    const time_t now = time(NULL);
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const long pid = kv_cache_tmp_writer_pid(de->d_name);
        if (pid <= 0) continue;
        char *path = ds4_kvstore_path_join(kc->dir, de->d_name);
        struct stat st;
        const bool old = stat(path, &st) == 0 && now - st.st_mtime > KV_CACHE_STALE_TMP_SECONDS;
        /* another process (Mac: several servers may share a dir) still writing */
        const bool alive = pid != (long)getpid() && (kill((pid_t)pid, 0) == 0 || errno != ESRCH);
        if ((!alive || old) && unlink(path) == 0)
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache removed unfinished write %s (%s)", kv_log_name(kc), de->d_name,
                    alive ? "older than 6 h" : "writer gone");
        free(path);
    }
    closedir(d);
}

bool ds4_kvstore_open(ds4_kvstore *kc, const char *dir, uint64_t budget_mb,
                      bool reject_different_quant, ds4_kvstore_options opt,
                      const char *log_name,
                      void (*log)(void *ud, ds4_kvstore_log_type type, const char *msg),
                      void *log_ud) {
    memset(kc, 0, sizeof(*kc));
    if (!dir) return false;
    kc->log_name = log_name;
    kc->log = log;
    kc->log_ud = log_ud;
    if (!kv_mkdir_p(dir)) {
        kv_logf(kc, DS4_KVSTORE_LOG_DEFAULT,
                "%s: failed to create KV cache directory %s: %s",
                kv_log_name(kc), dir, strerror(errno));
        return false;
    }
    kc->enabled = true;
    kc->dir = kv_xstrdup(dir);
    if (budget_mb == 0) budget_mb = DS4_KVSTORE_DEFAULT_MB;
    kc->budget_bytes = budget_mb * 1024ull * 1024ull;
    kc->reject_different_quant = reject_different_quant;
    kc->opt = opt;
    kv_cache_remove_stale_tmp(kc);
    ds4_kvstore_evict(kc, NULL, 0, NULL);
    kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
            "%s: KV disk cache %s (budget=%llu MiB, cross-quant=%s, min=%d, cold_max=%d, continued=%d, trim=%d, align=%d, hit_half_life=%llus)",
            kv_log_name(kc),
            kc->dir,
            (unsigned long long)(kc->budget_bytes / (1024ull * 1024ull)),
            reject_different_quant ? "reject" : "accept",
            kc->opt.min_tokens,
            kc->opt.cold_max_tokens,
            kc->opt.continued_interval_tokens,
            kc->opt.boundary_trim_tokens,
            kc->opt.boundary_align_tokens,
            (unsigned long long)DS4_KVSTORE_HIT_HALF_LIFE_SECONDS);
    return true;
}

void ds4_kvstore_close(ds4_kvstore *kc) {
    ds4_kvstore_clear(kc);
    free(kc->dir);
    memset(kc, 0, sizeof(*kc));
}

char *ds4_kvstore_render_tokens_text(ds4_engine *engine,
                                     const ds4_tokens *tokens,
                                     size_t *out_len) {
    kv_buf b = {0};
    for (int i = 0; i < tokens->len; i++) {
        size_t len = 0;
        char *piece = ds4_token_text(engine, tokens->v[i], &len);
        kv_buf_append(&b, piece, len);
        free(piece);
    }
    if (out_len) *out_len = b.len;
    return kv_buf_take(&b);
}

bool ds4_kvstore_byte_prefix_match(const char *text, size_t text_len,
                                   const char *prefix, size_t prefix_len) {
    return prefix_len <= text_len &&
           (prefix_len == 0 || memcmp(text, prefix, prefix_len) == 0);
}

/* Match the complete visible turn, including its closing delimiter, so an
 * edited answer that just starts the same cannot hit. Decoding stops BEFORE
 * evaluating EOS, however. In that case the next sync must evaluate it.
 * Qwen's visible key may also include the newline following <|im_end|>. */
size_t ds4_kvstore_visible_suffix_offset(ds4_engine *engine, const ds4_tokens *kv,
                                         const char *text, size_t matched) {
    const int eos = ds4_token_eos(engine);
    if (eos < 0 || (kv->len && kv->v[kv->len - 1] == eos)) return matched;
    size_t n = matched, len = 0;
    if (n && text[n-1] == '\n') n--;
    char *end = ds4_token_text(engine, eos, &len);
    if (len && n >= len && !memcmp(text + n - len, end, len)) matched = n - len;
    free(end);
    return matched;
}

void ds4_kvstore_tokens_copy_prefix(ds4_tokens *dst, const ds4_tokens *src, int n) {
    dst->len = 0;
    if (!src) return;
    if (n > src->len) n = src->len;
    for (int i = 0; i < n; i++) ds4_tokens_push(dst, src->v[i]);
}

static void tokens_append(ds4_tokens *dst, const ds4_tokens *src) {
    if (!dst || !src) return;
    for (int i = 0; i < src->len; i++) ds4_tokens_push(dst, src->v[i]);
}

void ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
        ds4_engine *engine,
        const ds4_tokens *exact_prefix,
        const char *suffix_text,
        ds4_tokens *out) {
    ds4_tokens_copy(out, exact_prefix);

    ds4_tokens suffix = {0};
    /* The suffix may start with DS4 chat markers such as <｜User｜> or
     * </think>, so use the rendered-chat tokenizer, not plain text BPE. */
    ds4_tokenize_rendered_chat(engine, suffix_text ? suffix_text : "", &suffix);
    tokens_append(out, &suffix);
    ds4_tokens_free(&suffix);
}

int ds4_kvstore_store_len(const ds4_kvstore *kc, int tokens) {
    const int trim = kc->opt.boundary_trim_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (tokens > kc->opt.min_tokens + trim) {
        int stable = tokens - trim;
        if (align > 0) stable -= stable % align;
        if (stable >= kc->opt.min_tokens) return stable;
    }
    return tokens;
}

int ds4_kvstore_chat_anchor_pos(const ds4_kvstore *kc,
                                const ds4_tokens *prompt,
                                int user_token_id,
                                int assistant_token_id) {
    if (!prompt || user_token_id < 0 || assistant_token_id < 0) return -1;

    /* Cold checkpoints maximize reuse across independent agent sessions.  The
     * stable rendered chat prefix is everything before the user message that
     * asks this specific task.  Some clients put stable user-role scaffolding
     * first, so use the last user marker before the first assistant marker. */
    int last_user = -1;
    for (int i = 0; i < prompt->len; i++) {
        const int token = prompt->v[i];
        if (token == assistant_token_id) break;
        if (token == user_token_id) last_user = i;
    }
    return last_user >= kc->opt.min_tokens ? last_user : -1;
}

static int kv_cache_continued_step(const ds4_kvstore *kc) {
    if (!kc->enabled || kc->opt.continued_interval_tokens <= 0) return 0;
    int step = kc->opt.continued_interval_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (align > 0) {
        step = ((step + align - 1) / align) * align;
        if (step <= 0) step = align;
    }
    return step;
}

int ds4_kvstore_continued_store_target(const ds4_kvstore *kc, int live_tokens) {
    const int step = kv_cache_continued_step(kc);
    if (step <= 0) return 0;
    if (live_tokens < kc->opt.min_tokens) return 0;
    if (live_tokens % step != 0) return 0;
    if (live_tokens <= kc->continued_last_store_tokens) return 0;
    return live_tokens;
}

void ds4_kvstore_note_store(ds4_kvstore *kc, int tokens) {
    if (tokens > kc->continued_last_store_tokens) {
        kc->continued_last_store_tokens = tokens;
    }
}

int ds4_kvstore_suppress_continued_store(ds4_kvstore *kc, int tokens) {
    if (ds4_kvstore_continued_store_target(kc, tokens) != tokens) return -1;
    int old = kc->continued_last_store_tokens;
    ds4_kvstore_note_store(kc, tokens);
    return old;
}

void ds4_kvstore_restore_suppressed_continued(ds4_kvstore *kc,
                                              int old_tokens,
                                              int suppressed_tokens) {
    if (old_tokens >= 0 && kc->continued_last_store_tokens == suppressed_tokens) {
        kc->continued_last_store_tokens = old_tokens;
    }
}

static bool kv_cache_file_size_bytes(uint64_t text_bytes,
                                     uint64_t payload_bytes,
                                     uint64_t trailer_bytes,
                                     uint64_t *file_bytes) {
    const uint64_t fixed = DS4_KVSTORE_FIXED_HEADER + 4ull;
    if (UINT64_MAX - fixed < text_bytes ||
        UINT64_MAX - fixed - text_bytes < payload_bytes ||
        UINT64_MAX - fixed - text_bytes - payload_bytes < trailer_bytes)
        return false;
    if (file_bytes) *file_bytes = fixed + text_bytes + payload_bytes + trailer_bytes;
    return true;
}

static bool kv_cache_budget_required(uint64_t file_bytes,
                                     uint64_t *required_bytes) {
    /* The serialized size is deterministic for one snapshot, including the
     * optional trailer.  Reserve 1% headroom so filesystem/accounting surprises
     * cannot produce a file that is immediately removed by the budget pass. */
    uint64_t slack = file_bytes / 100u;
    if (file_bytes % 100u) slack++;
    if (UINT64_MAX - file_bytes < slack) return false;
    if (required_bytes) *required_bytes = file_bytes + slack;
    return true;
}

uint64_t ds4_kvstore_max_entry_bytes(const ds4_kvstore *kc) {
    if (!kc || kc->budget_bytes == 0) return UINT64_MAX;
    const uint64_t b = kc->budget_bytes;
    return b / 100u * DS4_KVSTORE_MAX_ENTRY_PERCENT +
           b % 100u * DS4_KVSTORE_MAX_ENTRY_PERCENT / 100u;
}

bool ds4_kvstore_file_size_fits(const ds4_kvstore *kc,
                                uint64_t text_bytes,
                                uint64_t payload_bytes,
                                uint64_t trailer_bytes,
                                uint64_t *file_bytes_out,
                                uint64_t *required_bytes_out) {
    uint64_t file_bytes = 0;
    if (!kv_cache_file_size_bytes(text_bytes, payload_bytes, trailer_bytes,
                                  &file_bytes))
        return false;
    if (file_bytes_out) *file_bytes_out = file_bytes;
    if (!kc || kc->budget_bytes == 0) return true;
    uint64_t required = 0;
    if (!kv_cache_budget_required(file_bytes, &required)) return false;
    if (required_bytes_out) *required_bytes_out = required;
    return required <= kc->budget_bytes;
}

static bool kv_cache_file_text_matches(const char *path, const char sha[41],
                                       const char *text, size_t text_len) {
    if (text_len > UINT32_MAX) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;

    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes) &&
              text_bytes == (uint32_t)text_len;
    char *stored = NULL;
    if (ok) {
        stored = kv_xmalloc((size_t)text_bytes + 1);
        ok = fread(stored, 1, text_bytes, fp) == text_bytes;
    }
    fclose(fp);
    if (!ok) {
        free(stored);
        return false;
    }

    char stored_sha[41];
    ds4_kvstore_sha1_bytes_hex(stored, text_bytes, stored_sha);
    ok = !strcmp(stored_sha, sha) &&
         (text_len == 0 || memcmp(stored, text, text_len) == 0);
    free(stored);
    return ok;
}

bool ds4_kvstore_existing_compatible(ds4_kvstore *kc, const char *path,
                                     const char sha[41],
                                     const char *text, size_t text_len,
                                     int model_id, int quant_bits, int ctx_size,
                                     int prefix_tokens) {
    if (access(path, F_OK) != 0) return false;
    ds4_kvstore_entry e = {0};
    if (!ds4_kvstore_read_entry_file(path, sha, &e)) return false;
    const bool model_ok = ds4_kvstore_entry_model_ok(kc, &e);
    bool compatible = e.model_id == (uint8_t)model_id && model_ok &&
                      (!kc->reject_different_quant ||
                       e.quant_bits == (uint8_t)quant_bits) &&
                      e.ctx_size <= (uint32_t)ctx_size &&
                      /* storing a prefix entry (prefix_tokens > 0): a file of
                       * another kind or length here (or a damaged header that
                       * says so) would never be loaded as one */
                      (prefix_tokens == 0 || (e.reason == DS4_KVSTORE_REASON_PREFIX &&
                                              e.tokens == (uint32_t)prefix_tokens)) &&
                      /* a prefix file the lookup skips (too short, or prefix KV
                       * off) is not a stored checkpoint */
                      (e.reason != DS4_KVSTORE_REASON_PREFIX ||
                       (int)e.tokens >= ds4_kvstore_min_tokens_for_reason(kc, e.reason)) &&
                      kv_cache_file_text_matches(path, sha, text, text_len);
    ds4_kvstore_entry_free(&e);
    if (!compatible) {
        if (unlink(path) == 0) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache replaced incompatible file%s %s",
                    kv_log_name(kc), model_ok ? "" : " reason=model-mismatch", path);
        }
        return false;
    }
    return true;
}

static bool kv_trailer_serialized_size(const ds4_kvstore_trailer_hooks *hooks,
                                       const char *text,
                                       uint64_t *bytes_out) {
    if (bytes_out) *bytes_out = 0;
    if (!hooks || !hooks->serialized_size) return true;
    return hooks->serialized_size(hooks->ud, text, bytes_out);
}

static bool kv_trailer_write(const ds4_kvstore_trailer_hooks *hooks,
                             FILE *fp, const char *text,
                             uint64_t *written_bytes) {
    if (written_bytes) *written_bytes = 0;
    if (!hooks || !hooks->write) return true;
    return hooks->write(hooks->ud, fp, text, written_bytes);
}

static void kv_cache_rewrite_trailer(ds4_kvstore *kc, const char *path,
                                     const char *text,
                                     const ds4_kvstore_trailer_hooks *hooks) {
    uint64_t trailer_est = 0;
    if (!hooks || !hooks->write || !hooks->serialized_size ||
        !kv_trailer_serialized_size(hooks, text, &trailer_est) ||
        trailer_est == 0)
    {
        return;
    }
    FILE *fp = fopen(path, "r+b");
    if (!fp) return;
    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes);
    uint64_t end = DS4_KVSTORE_FIXED_HEADER + 4ull +
                   (uint64_t)text_bytes + hdr.payload_bytes;
    if (ok && end <= (uint64_t)INT64_MAX &&
        fseeko(fp, (off_t)end, SEEK_SET) == 0 &&
        ftruncate(fileno(fp), (off_t)end) == 0)
    {
        uint64_t ignored = 0;
        ok = kv_trailer_write(hooks, fp, text, &ignored) && fflush(fp) == 0;
        if (ok && ignored > 0) {
            uint8_t h[DS4_KVSTORE_FIXED_HEADER];
            uint64_t now = (uint64_t)time(NULL);
            ds4_kvstore_fill_header(h, hdr.model_id, hdr.quant_bits, hdr.model_fp, hdr.reason,
                                    (uint8_t)(hdr.ext_flags | hooks->ext_flag),
                                    hdr.tokens, hdr.hits, hdr.ctx_size,
                                    hdr.created_at, now, hdr.payload_bytes);
            ok = fseeko(fp, 0, SEEK_SET) == 0 &&
                 fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
                 fflush(fp) == 0;
        }
    }
    fclose(fp);
    (void)kc;
    (void)ok;
}

/* XXH64 (the published algorithm): four independent lanes, so ~100 MiB takes a
 * few ms; not a defence against someone who edits the file on purpose. */
#define KV_XXH_P1 0x9E3779B185EBCA87ull
#define KV_XXH_P2 0xC2B2AE3D27D4EB4Full
#define KV_XXH_P3 0x165667B19E3779F9ull
#define KV_XXH_P4 0x85EBCA77C2B2AE63ull
#define KV_XXH_P5 0x27D4EB2F165667C5ull

static inline uint64_t kv_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t kv_xxh_round(uint64_t acc, uint64_t in) {
    return kv_rotl64(acc + in * KV_XXH_P2, 31) * KV_XXH_P1;
}

void ds4_kvstore_xxh64_init(ds4_kvstore_xxh64 *x, uint64_t seed) {
    memset(x, 0, sizeof(*x));
    x->seed = seed;
    x->v[0] = seed + KV_XXH_P1 + KV_XXH_P2;
    x->v[1] = seed + KV_XXH_P2;
    x->v[2] = seed;
    x->v[3] = seed - KV_XXH_P1;
}

void ds4_kvstore_xxh64_update(ds4_kvstore_xxh64 *x, const void *data, size_t len) {
    const uint8_t *p = data;
    x->len += len;
    if (x->used) {
        size_t n = sizeof(x->buf) - x->used;
        if (n > len) n = len;
        memcpy(x->buf + x->used, p, n);
        x->used += n;
        p += n;
        len -= n;
        if (x->used < sizeof(x->buf)) return;
        for (int i = 0; i < 4; i++) x->v[i] = kv_xxh_round(x->v[i], kv_le_get64(x->buf + 8 * i));
        x->used = 0;
    }
    uint64_t a = x->v[0], b = x->v[1], c = x->v[2], d = x->v[3];
    for (; len >= 32; p += 32, len -= 32) {
        a = kv_xxh_round(a, kv_le_get64(p));
        b = kv_xxh_round(b, kv_le_get64(p + 8));
        c = kv_xxh_round(c, kv_le_get64(p + 16));
        d = kv_xxh_round(d, kv_le_get64(p + 24));
    }
    x->v[0] = a; x->v[1] = b; x->v[2] = c; x->v[3] = d;
    if (len) memcpy(x->buf, p, len);
    x->used = len;
}

uint64_t ds4_kvstore_xxh64_final(const ds4_kvstore_xxh64 *x) {
    uint64_t h = x->seed + KV_XXH_P5;
    if (x->len >= 32) {
        h = kv_rotl64(x->v[0], 1) + kv_rotl64(x->v[1], 7) +
            kv_rotl64(x->v[2], 12) + kv_rotl64(x->v[3], 18);
        for (int i = 0; i < 4; i++)
            h = (h ^ kv_xxh_round(0, x->v[i])) * KV_XXH_P1 + KV_XXH_P4;
    }
    h += x->len;
    size_t i = 0;
    for (; i + 8 <= x->used; i += 8)
        h = kv_rotl64(h ^ kv_xxh_round(0, kv_le_get64(x->buf + i)), 27) * KV_XXH_P1 + KV_XXH_P4;
    if (i + 4 <= x->used) {
        h = kv_rotl64(h ^ ds4_kvstore_le_get32(x->buf + i) * KV_XXH_P1, 23) * KV_XXH_P2 + KV_XXH_P3;
        i += 4;
    }
    for (; i < x->used; i++) h = kv_rotl64(h ^ x->buf[i] * KV_XXH_P5, 11) * KV_XXH_P1;
    h = (h ^ (h >> 33)) * KV_XXH_P2;
    h = (h ^ (h >> 29)) * KV_XXH_P3;
    return h ^ (h >> 32);
}

bool ds4_kvstore_prefix_hash(FILE *fp, uint64_t bytes,
                             const uint8_t header[DS4_KVSTORE_FIXED_HEADER],
                             const char *text, size_t text_len, uint64_t *out) {
    uint8_t fixed[DS4_KVSTORE_FIXED_HEADER];
    memcpy(fixed, header, sizeof(fixed));
    memset(fixed + 12, 0, 4);   /* hits */
    memset(fixed + 32, 0, 8);   /* last_used */
    ds4_kvstore_xxh64 x;
    ds4_kvstore_xxh64_init(&x, 0);
    ds4_kvstore_xxh64_update(&x, fixed, sizeof(fixed));
    ds4_kvstore_xxh64_update(&x, text, text_len);
    ds4_kvstore_xxh64_init(&x, ds4_kvstore_xxh64_final(&x));
    const size_t cap = 1u << 20;
    uint8_t *buf = kv_xmalloc(cap);
    while (bytes) {
        const size_t n = bytes < cap ? (size_t)bytes : cap;
        if (fread(buf, 1, n, fp) != n) break;
        ds4_kvstore_xxh64_update(&x, buf, n);
        bytes -= n;
    }
    free(buf);
    *out = ds4_kvstore_xxh64_final(&x);
    return bytes == 0;
}

bool ds4_kvstore_prefix_file_ok(FILE *fp, const char *text, size_t text_len) {
    uint8_t header[DS4_KVSTORE_FIXED_HEADER], want[DS4_KVSTORE_PREFIX_HASH_BYTES];
    uint64_t got = 0;
    const off_t at = ftello(fp);
    if (at < 0 || fseeko(fp, 0, SEEK_SET) != 0 ||
        fread(header, 1, sizeof(header), fp) != sizeof(header) ||
        fseeko(fp, at, SEEK_SET) != 0 || fread(want, 1, sizeof(want), fp) != sizeof(want))
        return false;
    const uint64_t payload_bytes = kv_le_get64(header + 40);
    if (payload_bytes <= sizeof(want)) return false;
    /* DS4_TEST_KV_PREFIX_NO_HASH=1 skips the check (known-bad). */
    const char *off = getenv("DS4_TEST_KV_PREFIX_NO_HASH");
    if (off && !strcmp(off, "1")) return true;
    return ds4_kvstore_prefix_hash(fp, payload_bytes - sizeof(want), header, text, text_len, &got) &&
           got == kv_le_get64(want) &&
           fseeko(fp, at + (off_t)sizeof(want), SEEK_SET) == 0;
}

bool ds4_kvstore_store_live_prefix_text(ds4_kvstore *kc,
                                        ds4_engine *engine,
                                        ds4_session *session,
                                        const ds4_tokens *tokens,
                                        int store_len,
                                        const char *reason,
                                        const char *cache_text_override,
                                        uint8_t cache_text_ext,
                                        const char *cache_text_key,
                                        const ds4_kvstore_trailer_hooks *hooks,
                                        char *err,
                                        size_t err_len) {
    if (!kc->enabled) return false;
    if (!tokens ||
        store_len < ds4_kvstore_min_tokens_for_reason(kc, ds4_kvstore_reason_code(reason)))
        return false;
    const int original_len = tokens->len;

    ds4_tokens store_tokens = {0};
    ds4_kvstore_tokens_copy_prefix(&store_tokens, tokens, store_len);

    const int quant_bits = ds4_engine_routed_quant_bits(engine);
    if (!ds4_kvstore_quant_bits_supported(quant_bits)) {
        ds4_tokens_free(&store_tokens);
        return false;
    }
    const int model_id = ds4_engine_model_id(engine);
    ds4_kvstore_bind_model(kc, engine);

    char save_err[160] = {0};
    const ds4_tokens *live_tokens = ds4_session_tokens(session);
    if (!live_tokens ||
        live_tokens->len != store_tokens.len ||
        !ds4_tokens_starts_with(live_tokens, &store_tokens))
    {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because live checkpoint is at %d",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                live_tokens ? live_tokens->len : -1);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    size_t text_len = 0;
    char *text = NULL;
    const bool text_override = cache_text_override && cache_text_override[0];
    if (text_override) {
        text = kv_xstrdup(cache_text_override);
        text_len = strlen(text);
    } else {
        text = ds4_kvstore_render_tokens_text(engine, &store_tokens, &text_len);
    }
    if (text_len > UINT32_MAX) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d because rendered text is too large",
                kv_log_name(kc), store_tokens.len);
        free(text);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    const uint8_t reason_code = ds4_kvstore_reason_code(reason);
    /* fixed text holds no tool calls: no tool map behind it, nothing unhashed */
    if (reason_code == DS4_KVSTORE_REASON_PREFIX) hooks = NULL;
    uint64_t trailer_est_bytes = 0;
    if (!kv_trailer_serialized_size(hooks, text, &trailer_est_bytes)) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because tool map size overflowed",
                kv_log_name(kc), store_tokens.len, reason);
        free(text);
        ds4_tokens_free(&store_tokens);
        return false;
    }
    char sha[41];
    ds4_kvstore_sha1_bytes_hex(text, text_len, sha);
    char *path = ds4_kvstore_path_for_sha(kc, sha);

    if (ds4_kvstore_existing_compatible(kc, path, sha, text, text_len,
                                        model_id,
                                        quant_bits, ds4_session_ctx(session),
                                        reason_code == DS4_KVSTORE_REASON_PREFIX ? store_tokens.len : 0)) {
        kv_cache_rewrite_trailer(kc, path, text, hooks);
        memcpy(kc->protect_sha, sha, sizeof(kc->protect_sha));
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache already stored tokens=%d reason=%s (payload not rewritten)",
                kv_log_name(kc), store_tokens.len, reason);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return true;
    }

    /* qwen_ios: check the size before staging (a 128K checkpoint is ~3.6 GiB
     * of staging I/O that the cap below would then throw away).  Only a
     * checkpoint clearly over the limit (the estimate alone, without the
     * store's 1% slack, beyond the limit plus 1%) is skipped here; inside that
     * margin the checks after staging decide, as before. */
    const uint64_t payload_est = ds4_session_payload_bytes(session);
    if (payload_est > 0) {
        uint64_t pre_file = 0, pre_required = 0;
        (void)ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_est,
                                         trailer_est_bytes, &pre_file, &pre_required);
        const uint64_t cap = ds4_kvstore_max_entry_bytes(kc);
        const uint64_t lim = kc->budget_bytes && kc->budget_bytes < cap ? kc->budget_bytes : cap;
        const bool over = pre_file > 0 && lim != UINT64_MAX && pre_file > lim + lim / 100u;
        if (over) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache skipped tokens=%d reason=%s before staging: checkpoint %.2f MiB (%.2f MiB with safety) exceeds %s %.2f MiB (budget %.2f MiB, per-entry cap %u%%); this conversation will re-prefill",
                    kv_log_name(kc),
                    store_tokens.len,
                    reason,
                    (double)pre_file / (1024.0 * 1024.0),
                    (double)pre_required / (1024.0 * 1024.0),
                    lim == cap ? "the per-entry cap" : "the budget",
                    (double)lim / (1024.0 * 1024.0),
                    (double)kc->budget_bytes / (1024.0 * 1024.0),
                    DS4_KVSTORE_MAX_ENTRY_PERCENT);
            free(text);
            free(path);
            ds4_tokens_free(&store_tokens);
            return false;
        }
    }

    ds4_session_payload_file staged = {0};
    if (ds4_session_stage_payload_in(session, kc->dir, &staged,
                                     save_err, sizeof(save_err)) != 0) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because KV payload staging failed: %s",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                save_err[0] ? save_err : "unknown error");
        if (err && err_len) snprintf(err, err_len, "%s",
                                     save_err[0] ? save_err : "unknown error");
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }
    uint64_t payload_bytes = staged.bytes;
    if (payload_est > 0 && payload_est != payload_bytes)
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache payload estimate %llu != staged %llu bytes (size pre-check is approximate)",
                kv_log_name(kc), (unsigned long long)payload_est, (unsigned long long)payload_bytes);

    uint8_t prefix_hash[DS4_KVSTORE_PREFIX_HASH_BYTES] = {0};
    const size_t prefix_hash_bytes = reason_code == DS4_KVSTORE_REASON_PREFIX ? sizeof(prefix_hash) : 0;
    payload_bytes += prefix_hash_bytes;

    uint64_t est_file_bytes = 0, est_required_bytes = 0;
    if (!ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_bytes,
                                    trailer_est_bytes,
                                    &est_file_bytes, &est_required_bytes)) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because estimated file size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                (double)est_file_bytes / (1024.0 * 1024.0),
                (double)est_required_bytes / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        ds4_session_payload_file_free(&staged);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    /* A checkpoint is the full live state at store_len tokens and its key is
     * the whole rendered prefix, so it cannot keep only the newest part.  One
     * checkpoint above the per-entry cap would flush most of the store (every
     * other conversation), so skip it instead. */
    if (est_required_bytes > ds4_kvstore_max_entry_bytes(kc)) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because file size %.2f MiB exceeds the per-entry cap %.2f MiB (%u%% of budget %.2f MiB); a checkpoint cannot be truncated, so this conversation will re-prefill on switch-back",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                (double)est_required_bytes / (1024.0 * 1024.0),
                (double)ds4_kvstore_max_entry_bytes(kc) / (1024.0 * 1024.0),
                DS4_KVSTORE_MAX_ENTRY_PERCENT,
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        ds4_session_payload_file_free(&staged);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    ds4_kvstore_eviction_context incoming = {
        .text = text,
        .text_len = text_len,
        .model_id = (uint8_t)model_id,
        .quant_bits = (uint8_t)quant_bits,
        .ctx_size = (uint32_t)ds4_session_ctx(session),
        .reject_different_quant = kc->reject_different_quant,
        .model_fp = kc->model_fp,
    };
    ds4_kvstore_evict(kc, live_tokens, est_file_bytes, &incoming);

    kv_buf tmpb = {0};
    kv_buf_printf(&tmpb, "%s.tmp.%ld", path, (long)getpid());
    char *tmp = kv_buf_take(&tmpb);
    const double save_t0 = kv_now_sec();
    FILE *fp = fopen(tmp, "wb");
    if (!fp) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache failed to create %s: %s save=%.1f ms",
                kv_log_name(kc), tmp, strerror(errno),
                (kv_now_sec() - save_t0) * 1000.0);
        ds4_session_payload_file_free(&staged);
        free(tmp);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    const uint64_t now = (uint64_t)time(NULL);
    uint8_t h[DS4_KVSTORE_FIXED_HEADER];
    uint8_t ext_flags = trailer_est_bytes > 0 && hooks ? hooks->ext_flag : 0;
    if (text_override) ext_flags |= cache_text_ext;
    ds4_kvstore_fill_header(h, (uint8_t)model_id, (uint8_t)quant_bits, kc->model_fp,
                            reason_code, ext_flags,
                            (uint32_t)store_tokens.len, 0,
                            (uint32_t)ds4_session_ctx(session),
                            now, now, payload_bytes);
    uint8_t tb[4];
    ds4_kvstore_le_put32(tb, (uint32_t)text_len);
    uint64_t trailer_bytes = 0;
    errno = 0;
    bool ok = true;
    if (prefix_hash_bytes) {
        uint64_t hash = 0;
        FILE *sf = fopen(staged.path, "rb");
        ok = sf && ds4_kvstore_prefix_hash(sf, staged.bytes, h, text, text_len, &hash);
        if (sf) fclose(sf);
        kv_le_put64(prefix_hash, hash);
    }
    ok = ok && fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
              fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
              fwrite(text, 1, text_len, fp) == text_len &&
              fwrite(prefix_hash, 1, prefix_hash_bytes, fp) == prefix_hash_bytes &&
              ds4_session_write_staged_payload(&staged, fp,
                                               save_err, sizeof(save_err)) == 0 &&
              kv_trailer_write(hooks, fp, text, &trailer_bytes) &&
              fflush(fp) == 0 &&
              (!g_kvstore_durable || fsync(fileno(fp)) == 0);   /* background save: on disk before the rename */
    int saved_errno = errno;
    if (fclose(fp) != 0) {
        if (!saved_errno) saved_errno = errno;
        ok = false;
    }
    uint64_t final_file_bytes = 0, final_required_bytes = 0;
    bool final_size_over_budget = false;
    if (ok && !ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_bytes,
                                          trailer_bytes,
                                          &final_file_bytes,
                                          &final_required_bytes))
    {
        final_size_over_budget = true;
        ok = false;
    }
    if (ok && rename(tmp, path) != 0) {
        saved_errno = errno;
        ok = false;
    }
    const double save_ms = (kv_now_sec() - save_t0) * 1000.0;
    if (!ok) {
        if (final_size_over_budget) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache skipped tokens=%d reason=%s because final file size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB save=%.1f ms",
                    kv_log_name(kc),
                    store_tokens.len,
                    reason,
                    (double)final_file_bytes / (1024.0 * 1024.0),
                    (double)final_required_bytes / (1024.0 * 1024.0),
                    (double)kc->budget_bytes / (1024.0 * 1024.0),
                    save_ms);
        } else {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache store failed (%s): %s save=%.1f ms",
                    kv_log_name(kc),
                    reason,
                    saved_errno ? strerror(saved_errno) :
                    (save_err[0] ? save_err : "unknown error"),
                    save_ms);
        }
        if (err && err_len) {
            snprintf(err, err_len, "%s",
                     saved_errno ? strerror(saved_errno) :
                     (save_err[0] ? save_err : "unknown error"));
        }
        unlink(tmp);
    } else {
        memcpy(kc->protect_sha, sha, sizeof(kc->protect_sha));
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache stored tokens=%d trimmed=%d reason=%s key=%s size=%.2f MiB save=%.1f ms",
                kv_log_name(kc),
                store_tokens.len,
                original_len - store_tokens.len,
                reason,
                text_override ? (cache_text_key ? cache_text_key : "visible-transcript") : "token-text",
                (double)(DS4_KVSTORE_FIXED_HEADER + 4ull + text_len + payload_bytes + trailer_bytes) / (1024.0 * 1024.0),
                save_ms);
    }
    ds4_session_payload_file_free(&staged);
    free(tmp);
    free(text);
    free(path);
    ds4_tokens_free(&store_tokens);
    return ok;
}

bool ds4_kvstore_store_live_prefix(ds4_kvstore *kc,
                                   ds4_engine *engine,
                                   ds4_session *session,
                                   const ds4_tokens *tokens,
                                   int store_len,
                                   const char *reason,
                                   const ds4_kvstore_trailer_hooks *hooks,
                                   char *err,
                                   size_t err_len) {
    return ds4_kvstore_store_live_prefix_text(kc, engine, session, tokens,
                                              store_len, reason, NULL, 0, NULL,
                                              hooks, err, err_len);
}

bool ds4_kvstore_maybe_store_continued(ds4_kvstore *kc,
                                       ds4_engine *engine,
                                       ds4_session *session,
                                       const ds4_kvstore_trailer_hooks *hooks,
                                       char *err,
                                       size_t err_len) {
    const ds4_tokens *tokens = ds4_session_tokens(session);
    if (!tokens) return false;
    const int target = ds4_kvstore_continued_store_target(kc, tokens->len);
    if (target == 0) return false;
    if (ds4_kvstore_store_live_prefix(kc, engine, session, tokens, target,
                                      "continued", hooks, err, err_len))
    {
        ds4_kvstore_note_store(kc, target);
        return true;
    }
    return false;
}

int ds4_kvstore_find_text_prefix(ds4_kvstore *kc, const char *prompt_text,
                                 int model_id, int quant_bits, int ctx_size) {
    if (!prompt_text) return -1;
    const size_t prompt_bytes = strlen(prompt_text);
    kv_cache_refresh(kc);
    int best = -1;
    for (int i = 0; i < kc->len; i++) {
        ds4_kvstore_entry *e = &kc->entry[i];
        if (e->text_bytes > prompt_bytes || e->text_bytes > SIZE_MAX) continue;
        if ((int)e->tokens < ds4_kvstore_min_tokens_for_reason(kc, e->reason)) continue;
        if (kc->prefix_only && e->reason != DS4_KVSTORE_REASON_PREFIX) continue;
        /* DS4_TEST_KV_PREFIX_NO_LOAD=1 (tests): prefix entries are stored as
         * usual but never loaded -- the same prefill split without the disk,
         * the reference of the prefix-KV lossless gate. */
        if (e->reason == DS4_KVSTORE_REASON_PREFIX && getenv("DS4_TEST_KV_PREFIX_NO_LOAD") &&
            !strcmp(getenv("DS4_TEST_KV_PREFIX_NO_LOAD"), "1")) continue;
        if (e->model_id != (uint8_t)model_id) continue;
        if (!ds4_kvstore_entry_model_ok(kc, e)) {
            /* qwen_ios: same architecture, another model file (or a v1 file
             * with no identity): a miss.  Log it when it would have matched. */
            char sha[41];
            ds4_kvstore_sha1_bytes_hex(prompt_text, (size_t)e->text_bytes, sha);
            if (!strcmp(sha, e->sha)) {
                char have[2 * DS4_MODEL_FP_BYTES + 1], want[2 * DS4_MODEL_FP_BYTES + 1];
                kv_fp_hex(e->model_fp, have);
                kv_fp_hex(kc->model_fp, want);
                kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                        "%s: kv cache miss reason=%s tokens=%u entry_model=%s this_model=%s file=%s",
                        kv_log_name(kc), e->legacy ? "old-format" : "model-mismatch",
                        e->tokens, e->legacy ? "none" : have, want, e->path ? e->path : "?");
            }
            continue;
        }
        if ((uint32_t)ctx_size < e->ctx_size) continue;
        if (kc->reject_different_quant && e->quant_bits != (uint8_t)quant_bits) continue;
        if (best >= 0) {
            ds4_kvstore_entry *b = &kc->entry[best];
            if (e->text_bytes < b->text_bytes) continue;
            if (e->text_bytes == b->text_bytes && e->tokens <= b->tokens) continue;
        }
        char sha[41];
        ds4_kvstore_sha1_bytes_hex(prompt_text, (size_t)e->text_bytes, sha);
        if (!strcmp(sha, e->sha)) best = i;
    }
    return best;
}

int ds4_kvstore_try_load_text(ds4_kvstore *kc,
                              ds4_engine *engine,
                              ds4_session *session,
                              const char *prompt_text,
                              ds4_tokens *effective_prompt,
                              ds4_kvstore_load_result *result,
                              const ds4_kvstore_trailer_hooks *hooks,
                              bool responses_protocol) {
    if (result) memset(result, 0, sizeof(*result));
    if (effective_prompt) effective_prompt->len = 0;
    if (!kc->enabled || !prompt_text) return 0;
    const int quant_bits = ds4_engine_routed_quant_bits(engine);
    if (!ds4_kvstore_quant_bits_supported(quant_bits)) return 0;
    const int model_id = ds4_engine_model_id(engine);
    ds4_kvstore_bind_model(kc, engine);
    const size_t prompt_bytes = strlen(prompt_text);
    int idx = ds4_kvstore_find_text_prefix(kc, prompt_text, model_id, quant_bits,
                                           ds4_session_ctx(session));
    if (idx < 0) return 0;

    ds4_kvstore_entry e = kc->entry[idx];
    char *path = kv_xstrdup(e.path);
    const double load_t0 = kv_now_sec();
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        free(path);
        return 0;
    }
    uint32_t text_bytes = 0;
    ds4_kvstore_entry hdr = {0};
    const char *fail_reason = "invalid header";
    bool header_ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes);
    char *cached_text = NULL;
    if (header_ok) {
        if (hdr.model_id != (uint8_t)model_id) {
            header_ok = false;
            fail_reason = "cached checkpoint was written for a different model";
        } else if (!ds4_kvstore_entry_model_ok(kc, &hdr)) {
            header_ok = false;
            fail_reason = "reason=model-mismatch (cached checkpoint was written by a different model file)";
        } else if ((uint64_t)text_bytes > prompt_bytes) {
            header_ok = false;
            fail_reason = "cached text is longer than prompt";
        } else {
            cached_text = kv_xmalloc((size_t)text_bytes + 1);
            if (fread(cached_text, 1, text_bytes, fp) != text_bytes) {
                header_ok = false;
                fail_reason = "truncated cached text";
            } else {
                cached_text[text_bytes] = '\0';
                char text_sha[41];
                ds4_kvstore_sha1_bytes_hex(cached_text, text_bytes, text_sha);
                if (strcmp(text_sha, e.sha)) {
                    header_ok = false;
                    fail_reason = "cached text hash mismatch";
                } else if (!ds4_kvstore_byte_prefix_match(prompt_text, prompt_bytes,
                                                          cached_text, text_bytes)) {
                    header_ok = false;
                    fail_reason = "cached text prefix mismatch";
                }
            }
        }
    }
    char err[160] = {0};
    int loaded = 0;
    double hash_ms = 0.0;
    if (header_ok && hdr.reason == DS4_KVSTORE_REASON_PREFIX) {
        const double hash_t0 = kv_now_sec();
        const bool hash_ok = ds4_kvstore_prefix_file_ok(fp, cached_text, text_bytes);
        hash_ms = (kv_now_sec() - hash_t0) * 1000.0;
        if (!hash_ok) {
            /* as if the file were not there; dropped, or the store would see
             * an existing entry and never write a good one */
            const bool gone = unlink(path) == 0;
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache miss reason=prefix-hash-mismatch tokens=%u hash=%.1f ms file=%s (%s)",
                    kv_log_name(kc), hdr.tokens, hash_ms, path, gone ? "dropped" : strerror(errno));
            fclose(fp);
            free(cached_text);
            free(path);
            /* the next longest match, if any; one file fewer each time */
            return gone ? ds4_kvstore_try_load_text(kc, engine, session, prompt_text, effective_prompt,
                                                    result, hooks, responses_protocol) : 0;
        }
        hdr.payload_bytes -= DS4_KVSTORE_PREFIX_HASH_BYTES;
    }
    if (header_ok &&
        ds4_session_load_payload(session, fp, hdr.payload_bytes, err, sizeof(err)) == 0)
    {
        const ds4_tokens *loaded_tokens = ds4_session_tokens(session);
        if (loaded_tokens && loaded_tokens->len == (int)hdr.tokens) {
            loaded = (int)hdr.tokens;
            if (effective_prompt) {
                /* The cache lookup was by bytes, but the graph state is still
                 * the exact token history stored in the payload.  Build the
                 * prompt from that exact history and tokenize only the text
                 * suffix after the byte prefix. */
                size_t offset = text_bytes;
                if (hdr.ext_flags & (DS4_KVSTORE_EXT_RESPONSES_VISIBLE |
                                     DS4_KVSTORE_EXT_THINKING_VISIBLE)) {
                    offset = ds4_kvstore_visible_suffix_offset(
                        engine, loaded_tokens, prompt_text, offset);
                }
                ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
                    engine, loaded_tokens, prompt_text + offset, effective_prompt);
            }
            if (hooks && hooks->load && (hdr.ext_flags & hooks->ext_flag)) {
                hooks->load(hooks->ud, fp, hooks->load_wanted);
            }
        } else {
            ds4_session_invalidate(session);
            unlink(path);
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache discarded corrupt text-prefix payload%s%s %s",
                    kv_log_name(kc),
                    responses_protocol ? " " : "",
                    responses_protocol ? "RESPPROTO" : "",
                    path);
        }
    } else {
        if (header_ok) ds4_session_invalidate(session);
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache load failed%s%s %s: %s load=%.1f ms",
                kv_log_name(kc),
                responses_protocol ? " " : "",
                responses_protocol ? "RESPPROTO" : "",
                path,
                header_ok ? err : fail_reason,
                (kv_now_sec() - load_t0) * 1000.0);
    }
    fclose(fp);

    if (loaded > 0) {
        const double load_ms = (kv_now_sec() - load_t0) * 1000.0;
        kc->continued_last_store_tokens = loaded;
        const char *key_kind = ds4_kvstore_key_kind(hdr.ext_flags);
        ds4_kvstore_touch_file(path, hdr.hits + 1);
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache hit text%s%s tokens=%d text=%u quant=%u key=%s load=%.1f ms file=%s",
                kv_log_name(kc),
                responses_protocol ? " " : "",
                responses_protocol ? "RESPPROTO" : "",
                loaded, text_bytes, hdr.quant_bits, key_kind, load_ms, path);
        if (result) {
            result->tokens = loaded;
            result->text_bytes = text_bytes;
            result->quant_bits = hdr.quant_bits;
            result->ext_flags = hdr.ext_flags;
            result->reason = hdr.reason;
            result->load_ms = load_ms;
            result->hash_ms = hash_ms;
            result->path = kv_xstrdup(path);
        }
    }
    free(cached_text);
    free(path);
    return loaded;
}

void ds4_kvstore_load_result_free(ds4_kvstore_load_result *result) {
    if (!result) return;
    free(result->path);
    memset(result, 0, sizeof(*result));
}
