#ifndef DS4_KVSTORE_H
#define DS4_KVSTORE_H

#include "ds4.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* qwen_ios KVC v2: the v1 48-byte header + the 16-byte model identity
 * (ds4_engine_model_fingerprint; with DS4_MODEL_IDENTITY_SHA256 /
 * --model-sha256 it also covers the file's full sha256) at bytes 48..63.
 * v1 files carry no identity
 * and are never loaded (any model); they still count against the budget and
 * are the first eviction victims. */
#define DS4_KVSTORE_FIXED_HEADER 64u
#define DS4_KVSTORE_MODEL_FP_OFFSET 48u
#define DS4_KVSTORE_V1_FIXED_HEADER 48u
#define DS4_KVSTORE_DEFAULT_MB 4096
#define DS4_KVSTORE_HIT_HALF_LIFE_SECONDS (6ull * 60ull * 60ull)
/* One checkpoint may use at most this share of the disk budget.  A checkpoint
 * is the whole live session at one token position, so it cannot be cut down to
 * its newest part; a bigger one is skipped instead of flushing the store. */
#define DS4_KVSTORE_MAX_ENTRY_PERCENT 25u

#define DS4_KVSTORE_EXT_TOOL_MAP          (1u << 0)
#define DS4_KVSTORE_EXT_RESPONSES_VISIBLE (1u << 1)
#define DS4_KVSTORE_EXT_THINKING_VISIBLE  (1u << 2)
#define DS4_KVSTORE_EXT_SESSION_TITLE     (1u << 3)
#define DS4_KVSTORE_EXT_SESSION_IMAGES    (1u << 4)

typedef enum {
    DS4_KVSTORE_REASON_UNKNOWN   = 0,
    DS4_KVSTORE_REASON_COLD      = 1,
    DS4_KVSTORE_REASON_CONTINUED = 2,
    DS4_KVSTORE_REASON_EVICT     = 3,
    DS4_KVSTORE_REASON_SHUTDOWN  = 4,
    DS4_KVSTORE_REASON_AGENT_SYSTEM  = 5,
    DS4_KVSTORE_REASON_AGENT_SESSION = 6,
    /* qwen_ios prefix KV: a recurring fixed prompt prefix (system block, task
     * frame, agent base prompt) stored at an automatic boundary; loaded only
     * when its tokens equal the request's own tokenization (server side). */
    DS4_KVSTORE_REASON_PREFIX        = 7,
} ds4_kvstore_reason;

/* qwen_ios: KV numerics version, folded into the store's model identity
 * (ds4_kvstore_bind_model).  A checkpoint holds KV and recurrent state as the
 * kernels of the writing build computed them; a build whose prefill / decode
 * numerics differ must not resume from it (the result would no longer equal
 * a fresh prefill of the same build).  BUMP THIS by one in any qwen_ios patch
 * that changes the bits the engine writes into session state for the same
 * model file and the same prompt: a kernel change that is not bit-identical
 * (e.g. an exact-prefill / tile / accumulation-order change), a default flip
 * of a numerics switch (DS4_QWEN4_*), or a session payload layout change that
 * keeps KV_CACHE_PAYLOAD_ABI.  Bit-identical speedups do not bump it.  Old
 * entries then miss with reason=model-mismatch and age out by LRU.
 * DS4_TEST_KV_NUMERICS_TAG=<n> overrides it (tests: known-bad control).
 * tests/qwen_ios_kv_numerics.py fails when a kernel or graph source changed
 * and neither this tag nor its recorded "bit-identical" note did.
 * What the process sets at run time is folded in too (ds4_kvstore_run_config):
 * --prefill-chunk and the DS4_QWEN4_* / DS4_METAL_* environment.
 * ds4-agent's own session files (ds4_agent.c) use neither. */
#define DS4_KVSTORE_NUMERICS_TAG 1u

/* qwen_ios: a reason=prefix file is read again by every new conversation, so a
 * damaged one would give silently wrong answers each time.  Its payload starts
 * with 8 bytes (counted in payload_bytes): XXH64 of the rest of the payload
 * (token list + KV rows), seeded with XXH64 of the header (without the two
 * fields a hit updates: hits, last_used) and the rendered text.  Checked
 * before the session is touched; a mismatch drops the file and the next
 * shorter match is tried.  Such a file has no trailer.  A prefix file from before this has other bytes there: dropped the same way. */
#define DS4_KVSTORE_PREFIX_HASH_BYTES 8u
typedef struct {
    uint64_t v[4], len, seed;
    uint8_t buf[32];
    size_t used;
} ds4_kvstore_xxh64;
void ds4_kvstore_xxh64_init(ds4_kvstore_xxh64 *x, uint64_t seed);
void ds4_kvstore_xxh64_update(ds4_kvstore_xxh64 *x, const void *data, size_t len);
uint64_t ds4_kvstore_xxh64_final(const ds4_kvstore_xxh64 *x);
/* the hash of the next `bytes` bytes of fp; false = could not read them all */
bool ds4_kvstore_prefix_hash(FILE *fp, uint64_t bytes,
                             const uint8_t header[DS4_KVSTORE_FIXED_HEADER],
                             const char *text, size_t text_len, uint64_t *out);
/* the whole check, fp just behind the text; true leaves fp at the payload */
bool ds4_kvstore_prefix_file_ok(FILE *fp, const char *text, size_t text_len);

typedef enum {
    DS4_KVSTORE_LOG_DEFAULT,
    DS4_KVSTORE_LOG_KVCACHE,
    DS4_KVSTORE_LOG_WARNING,
} ds4_kvstore_log_type;

typedef struct {
    /* The file name is the rendered byte prefix, not the token sequence. The
     * payload still carries the exact tokens and graph state; the hash only
     * answers "does this checkpoint represent the bytes at the front of the
     * incoming prompt?" */
    char sha[41];
    char *path;
    uint8_t quant_bits;
    /* Stored in header byte 7.  Flash is 0 for backward compatibility with
     * older cache files where this reserved byte was always written as zero. */
    uint8_t model_id;
    /* qwen_ios: the model file identity it was written with (v2 header). */
    uint8_t model_fp[DS4_MODEL_FP_BYTES];
    /* qwen_ios: a v1 (pre-identity) file: listed for the budget and eviction
     * only, never loaded. */
    bool legacy;
    uint8_t reason;
    uint32_t tokens;
    uint32_t hits;
    uint32_t ctx_size;
    uint8_t ext_flags;
    uint64_t created_at;
    uint64_t last_used;
    uint64_t payload_bytes;
    uint64_t text_bytes;
    uint64_t file_size;
} ds4_kvstore_entry;

typedef struct {
    int min_tokens;
    int cold_max_tokens;
    int continued_interval_tokens;
    int boundary_trim_tokens;
    int boundary_align_tokens;
    /* qwen_ios prefix KV: minimum length of a reason=prefix entry (store and
     * load); 0 turns prefix entries off. */
    int prefix_min_tokens;
} ds4_kvstore_options;

typedef struct {
    bool enabled;
    char *dir;
    uint64_t budget_bytes;
    bool reject_different_quant;
    /* qwen_ios: identity of the model this store reads and writes for
     * (ds4_kvstore_bind_model); entries with another identity are misses. */
    uint8_t model_fp[DS4_MODEL_FP_BYTES];
    bool legacy_logged;
    ds4_kvstore_options opt;
    /* qwen_ios: find only reason=prefix entries (set around a helper session's
     * load: every other kind is matched by text alone, without the token check). */
    bool prefix_only;
    int continued_last_store_tokens;
    /* sha of the checkpoint this store wrote last: never an eviction victim
     * (it is the conversation the user is in, or just left). */
    char protect_sha[41];
    ds4_kvstore_entry *entry;
    int len;
    int cap;
    const char *log_name;
    void *log_ud;
    void (*log)(void *ud, ds4_kvstore_log_type type, const char *msg);
} ds4_kvstore;

typedef struct {
    const char *text;
    size_t text_len;
    uint8_t model_id;
    uint8_t quant_bits;
    uint32_t ctx_size;
    bool reject_different_quant;
    const uint8_t *model_fp;   /* qwen_ios: NULL = the store's */
} ds4_kvstore_eviction_context;

typedef struct {
    void *ud;
    uint8_t ext_flag;
    bool (*serialized_size)(void *ud, const char *text, uint64_t *bytes_out);
    bool (*write)(void *ud, FILE *fp, const char *text, uint64_t *written_bytes);
    int (*load)(void *ud, FILE *fp, const void *wanted);
    const void *load_wanted;
} ds4_kvstore_trailer_hooks;

typedef struct {
    int tokens;
    uint32_t text_bytes;
    uint8_t quant_bits;
    uint8_t ext_flags;
    double load_ms;
    double hash_ms;      /* reason=prefix: the part of load_ms spent on the hash */
    char *path;
    uint8_t reason;   /* qwen_ios: header reason of the loaded entry */
} ds4_kvstore_load_result;

ds4_kvstore_options ds4_kvstore_default_options(void);
uint8_t ds4_kvstore_reason_code(const char *reason);
const char *ds4_kvstore_key_kind(uint8_t ext_flags);

bool ds4_kvstore_open(ds4_kvstore *kc, const char *dir, uint64_t budget_mb,
                      bool reject_different_quant, ds4_kvstore_options opt,
                      const char *log_name,
                      void (*log)(void *ud, ds4_kvstore_log_type type, const char *msg),
                      void *log_ud);
void ds4_kvstore_close(ds4_kvstore *kc);
/* qwen_ios: key the store to this engine's model file identity.  The load and
 * store entry points also bind from their engine argument. */
void ds4_kvstore_bind_model(ds4_kvstore *kc, ds4_engine *engine);
/* qwen_ios: does this entry belong to the store's model?  (false for v1
 * files; DS4_TEST_KV_IGNORE_MODEL_ID=1 skips the identity compare: the
 * known-bad control of the model-mismatch tests.) */
bool ds4_kvstore_entry_model_ok(const ds4_kvstore *kc, const ds4_kvstore_entry *e);
/* qwen_ios: fold the numerics tag (DS4_KVSTORE_NUMERICS_TAG, or the test
 * override) into a model fingerprint. */
void ds4_kvstore_fold_numerics_tag(uint8_t fp[DS4_MODEL_FP_BYTES]);
/* qwen_ios: hash of the prefill chunk and of every DS4_QWEN4_* / DS4_METAL_*
 * variable in envp, in any order.  All count unless listed in ds4_kvstore.c as
 * unable to change what is computed, so a new switch is safe by default. */
uint64_t ds4_kvstore_run_config(char *const *envp, uint32_t prefill_chunk);
/* qwen_ios prefix KV: the smallest token count an entry of this reason may
 * have to be stored or loaded. */
int ds4_kvstore_min_tokens_for_reason(const ds4_kvstore *kc, uint8_t reason);
void ds4_kvstore_clear(ds4_kvstore *kc);
void ds4_kvstore_entry_free(ds4_kvstore_entry *e);

char *ds4_kvstore_render_tokens_text(ds4_engine *engine,
                                     const ds4_tokens *tokens,
                                     size_t *out_len);
bool ds4_kvstore_byte_prefix_match(const char *text, size_t text_len,
                                   const char *prefix, size_t prefix_len);
size_t ds4_kvstore_visible_suffix_offset(ds4_engine *engine, const ds4_tokens *kv,
                                         const char *text, size_t matched);
void ds4_kvstore_tokens_copy_prefix(ds4_tokens *dst, const ds4_tokens *src, int n);
void ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
        ds4_engine *engine,
        const ds4_tokens *exact_prefix,
        const char *suffix_text,
        ds4_tokens *out);

int ds4_kvstore_store_len(const ds4_kvstore *kc, int tokens);
int ds4_kvstore_chat_anchor_pos(const ds4_kvstore *kc,
                                const ds4_tokens *prompt,
                                int user_token_id,
                                int assistant_token_id);
int ds4_kvstore_continued_store_target(const ds4_kvstore *kc, int live_tokens);
void ds4_kvstore_note_store(ds4_kvstore *kc, int tokens);
int ds4_kvstore_suppress_continued_store(ds4_kvstore *kc, int tokens);
void ds4_kvstore_restore_suppressed_continued(ds4_kvstore *kc,
                                              int old_tokens,
                                              int suppressed_tokens);

uint64_t ds4_kvstore_max_entry_bytes(const ds4_kvstore *kc);
/* qwen_ios: on this thread, fsync each stored entry before its rename (background save). */
void ds4_kvstore_set_durable_writes(int on);
bool ds4_kvstore_file_size_fits(const ds4_kvstore *kc,
                                uint64_t text_bytes,
                                uint64_t payload_bytes,
                                uint64_t trailer_bytes,
                                uint64_t *file_bytes_out,
                                uint64_t *required_bytes_out);
double ds4_kvstore_entry_eviction_score(const ds4_kvstore_entry *e,
                                        const ds4_tokens *live,
                                        uint64_t now,
                                        const ds4_kvstore_eviction_context *incoming);
void ds4_kvstore_evict(ds4_kvstore *kc, const ds4_tokens *live,
                       uint64_t extra_bytes,
                       const ds4_kvstore_eviction_context *incoming);
/* Is the checkpoint for this text already on disk and loadable?  A file that is
 * not is removed.  prefix_tokens > 0: a reason=prefix entry of that length. */
bool ds4_kvstore_existing_compatible(ds4_kvstore *kc, const char *path,
                                     const char sha[41],
                                     const char *text, size_t text_len,
                                     int model_id, int quant_bits, int ctx_size,
                                     int prefix_tokens);
int ds4_kvstore_find_text_prefix(ds4_kvstore *kc, const char *prompt_text,
                                 int model_id, int quant_bits, int ctx_size);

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
                                        size_t err_len);
bool ds4_kvstore_store_live_prefix(ds4_kvstore *kc,
                                   ds4_engine *engine,
                                   ds4_session *session,
                                   const ds4_tokens *tokens,
                                   int store_len,
                                   const char *reason,
                                   const ds4_kvstore_trailer_hooks *hooks,
                                   char *err,
                                   size_t err_len);
bool ds4_kvstore_maybe_store_continued(ds4_kvstore *kc,
                                       ds4_engine *engine,
                                       ds4_session *session,
                                       const ds4_kvstore_trailer_hooks *hooks,
                                       char *err,
                                       size_t err_len);
int ds4_kvstore_try_load_text(ds4_kvstore *kc,
                              ds4_engine *engine,
                              ds4_session *session,
                              const char *prompt_text,
                              ds4_tokens *effective_prompt,
                              ds4_kvstore_load_result *result,
                              const ds4_kvstore_trailer_hooks *hooks,
                              bool responses_protocol);
void ds4_kvstore_load_result_free(ds4_kvstore_load_result *result);

bool ds4_kvstore_read_header(FILE *fp, ds4_kvstore_entry *e,
                             uint32_t *text_bytes);
bool ds4_kvstore_read_entry_file(const char *path, const char sha[41],
                                 ds4_kvstore_entry *out);
void ds4_kvstore_fill_header(uint8_t h[DS4_KVSTORE_FIXED_HEADER],
                             uint8_t model_id, uint8_t quant_bits,
                             const uint8_t model_fp[DS4_MODEL_FP_BYTES],
                             uint8_t reason, uint8_t ext_flags,
                             uint32_t tokens, uint32_t hits, uint32_t ctx_size,
                             uint64_t created_at, uint64_t last_used,
                             uint64_t payload_bytes);
bool ds4_kvstore_touch_file(const char *path, uint32_t hits);
bool ds4_kvstore_sha_hex_name(const char *name, char sha[41]);
void ds4_kvstore_sha1_bytes_hex(const void *ptr, size_t len, char out[41]);
char *ds4_kvstore_path_join(const char *dir, const char *name);
char *ds4_kvstore_path_for_sha(ds4_kvstore *kc, const char sha[41]);
void ds4_kvstore_le_put32(uint8_t *p, uint32_t v);
uint32_t ds4_kvstore_le_get32(const uint8_t *p);

bool ds4_kvstore_quant_bits_supported(int quant_bits);

#endif
