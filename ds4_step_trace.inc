/* qwen_ios EODD: per-step sampling record, off unless DS4_STEP_TRACE=<file>.
 * Observation only: it reads logits and router outputs after the fact and
 * never feeds anything back.  <file> must not exist yet (one file per process).
 * The file holds the whole prompt and answer: public questions on test
 * machines only.  iOS builds (device and simulator) do not contain it.
 *
 * <file>: one JSON object per line, format version 2.  64-bit numbers (seed,
 * rng) are strings; floats have at least 9 significant digits.
 *   {"type":"open", version, backend, mtp (0/1), mtp_draft, vocab, layers,
 *     experts, k, top_router, eos, routes_record, meta}
 *     meta = DS4_STEP_TRACE_META, a JSON object given by whoever runs it
 *     (sha256 of model, vocabulary, chat template, rules; ds4 commit), or null
 *   {"type":"begin","sid","req","prompt_len","prompt":[ids],"seed","rng","s","max_tokens"}
 *     req is unique in the file.  seed = as requested ("0": none), rng = the
 *     generator the request really starts from; seed, rng, s are null when the
 *     caller did not say (only ds4-server does).  s = [temperature, top_k,
 *     top_p, min_p, presence]
 *   {"type":"step", ...}  one token that was drawn, or an MTP draft refused
 *     seq     step number in the file
 *     pos     0-based position in the whole context, prompt included
 *     gen_idx pos - prompt_len: 0 for the first token of the answer.  Tokens
 *             the server forces (thinking budget) have no step.
 *     attempt 0, 1, ...: how many earlier steps this request had at this pos
 *     status  "used", or "draft_rejected": the draft did not match the draw
 *     src     "draw", "draft" (MTP), "residual" (drawn in place of a draft)
 *     id, p   the token and its probability in the distribution it was drawn
 *             from (after penalty, temperature and truncation); hex its bytes
 *     n       candidates left after truncation;  h_cut their entropy (nats)
 *     lp, h, lse  log-probability of id, entropy and logsumexp of the raw
 *             full-vocabulary logits (temperature 1, no penalty)
 *     rank, rank_adj  1-based rank before / after the presence penalty
 *     raw, adj  top 20 [id, logit] before / after the penalty (adj is null
 *             when the penalty is zero: same as raw)
 *     eos     raw logit of the eos token
 *     s       [temperature, top_k, top_p, min_p];  rng  state before the draw,
 *             null at temperature 0 (nothing is drawn; drafts then have s = 0s)
 *     routes  whether <file>.routes has this step's experts
 *     p, n and h_cut are null for top_k <= 0 (full-vocabulary sampling).
 *   {"type":"drop","req","seq","pos","attempt","status":"rewound","why"}
 *     that earlier "used" step did not stay in the answer after all: the
 *     server cut the block there ("rewind") or the answer had ended ("stop")
 *   {"type":"end","req","finish","detail","tokens"}  finish: stop, length,
 *     tool_calls, cancelled, shutdown, background, error; detail tells the
 *     stop token from a client stop string, and the limit that was reached
 * <file>.routes: little-endian records, one per trunk layer and step; the MTP
 * layer is not recorded.  DS4_STEP_TRACE_ROUTES=0 leaves the file out.
 *   u32 seq, u32 req, i32 pos, i32 attempt, i32 layer   (the step's own)
 *   i32 ids[k], f32 w[k]   the experts used, most probable first (ties: lower
 *                          index); w = softmax over all experts, renormalised
 *                          over these k, so it sums to 1
 *   f32 gap                router logit of the k-th minus the next expert
 *   i32 top[12], f32 logit[12]   the first 12 experts by router logit
 *   They come from the forward pass that produced the step's logits, i.e.
 *   the row of the previous token (input position pos - 1).
 * Known-bad builds: -DDS4_KNOWN_BAD_STEP_TRACE=1 writes although the flag is
 * off, =2 also burns one RNG draw; -DDS4_KNOWN_BAD_STEP_TRACE_IOS compiles it
 * into an iOS build. */
#ifndef DS4_STEP_TRACE_INC_1
#define DS4_STEP_TRACE_INC_1
#define STEP_TRACE_TOP 20
#define STEP_TRACE_ROUTER_TOP 12u
#if defined(__APPLE__) && TARGET_OS_IPHONE && !defined(DS4_KNOWN_BAD_STEP_TRACE_IOS)
#define DS4_STEP_TRACE_OFF 1   /* the app: not compiled in, whatever the environment says */
#endif
#define STEP_TRACE_ROWS 3u   /* up to a three-row verify; longer batches keep the last row */

static struct {
    int on;                  /* 0 not looked up, 1 on, -1 off or failed */
    bool routes;
    FILE *f, *fr;
    bool head;               /* the "open" line is written */
    uint32_t seq, sid, req;
    pthread_mutex_t mu;
} g_step_trace = { .mu = PTHREAD_MUTEX_INITIALIZER };

#ifdef DS4_STEP_TRACE_OFF
static inline bool step_trace_on(void) { return false; }
static void step_trace_fail(const char *what) { (void)what; }
#else
static void step_trace_fail(const char *what) {
    fprintf(stderr, "ds4: DS4_STEP_TRACE: %s: %s; step trace is off\n", what, strerror(errno));
    __atomic_store_n(&g_step_trace.on, -1, __ATOMIC_RELEASE);
}

static bool step_trace_open(void) {
    pthread_mutex_lock(&g_step_trace.mu);
    if (g_step_trace.on == 0) {
        const char *path = getenv("DS4_STEP_TRACE"), *r = getenv("DS4_STEP_TRACE_ROUTES");
#if defined(DS4_KNOWN_BAD_STEP_TRACE)
        if (!path || !path[0]) path = "ds4-step-trace-leak.jsonl";
#endif
        if (!path || !path[0]) {
            __atomic_store_n(&g_step_trace.on, -1, __ATOMIC_RELEASE);
        } else {
            char rp[1024];
            const int len = snprintf(rp, sizeof(rp), "%s.routes", path);
            g_step_trace.routes = !(r && !strcmp(r, "0"));
            if (len < 0 || (size_t)len >= sizeof(rp)) { errno = ENAMETOOLONG; step_trace_fail(path); }
            else if (!(g_step_trace.f = fopen(path, "wx"))) step_trace_fail(path);
            else if (g_step_trace.routes && !(g_step_trace.fr = fopen(rp, "wbx"))) step_trace_fail(rp);
            else __atomic_store_n(&g_step_trace.on, 1, __ATOMIC_RELEASE);
        }
    }
    const bool on = g_step_trace.on > 0;
    pthread_mutex_unlock(&g_step_trace.mu);
    return on;
}

static inline bool step_trace_on(void) {
    const int on = __atomic_load_n(&g_step_trace.on, __ATOMIC_ACQUIRE);
    return on > 0 || (on == 0 && step_trace_open());
}
#endif

#ifdef DS4_HAS_QWEN4_GPU
/* One slot per (row, layer): ids[K], weights[K], router[NE]. */
static uint64_t step_trace_slot(void) { return (2ull * DS4_N_EXPERT_USED + DS4_N_EXPERT) * 4ull; }

/* Before the forward's commands are encoded. */
static void step_trace_forward_begin(ds4_qwen4_gpu_graph *g, uint32_t T) {
    g->st_on = false;
    if (!step_trace_on() || !g_step_trace.routes) return;
    const uint64_t bytes = STEP_TRACE_ROWS * (uint64_t)(DS4_N_LAYER - DS4_N_NEXTN_PREDICT) * step_trace_slot();
    g->st_rows = 0;
    if (!g->st_route) g->st_route = ds4_gpu_tensor_alloc(bytes);
    if (!g->st_host) g->st_host = xmalloc((size_t)bytes);
    if (!g->st_route) return;
    g->st_n = T <= STEP_TRACE_ROWS ? T : 1u;
    g->st_pos0 = g->pos + T - g->st_n;
    g->st_on = true;
}

/* Right after the router, inside the same command batch: a copy, no sync. */
static bool step_trace_route_copy(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    if (!g->st_on || il >= DS4_N_LAYER - DS4_N_NEXTN_PREDICT) return true;
    const uint64_t kb = DS4_N_EXPERT_USED * 4ull, nb = DS4_N_EXPERT * 4ull, slot = step_trace_slot();
    for (uint32_t r = 0; r < g->st_n; r++) {
        const uint64_t row = T - g->st_n + r;
        const uint64_t at = (r * (uint64_t)(DS4_N_LAYER - DS4_N_NEXTN_PREDICT) + il) * slot;
        if (!ds4_gpu_tensor_copy(g->st_route, at, g->selected, row * kb, kb) ||
            !ds4_gpu_tensor_copy(g->st_route, at + kb, g->weights, row * kb, kb) ||
            !ds4_gpu_tensor_copy(g->st_route, at + 2u * kb, g->router, row * nb, nb)) {
            g->st_on = false;   /* lose the record, not the token */
            break;
        }
    }
    return true;
}

/* After the forward's commands completed. */
static void step_trace_forward_end(ds4_qwen4_gpu_graph *g, bool ok) {
    if (!g->st_on) return;
    g->st_on = false;
    const uint64_t bytes = g->st_n * (uint64_t)(DS4_N_LAYER - DS4_N_NEXTN_PREDICT) * step_trace_slot();
    if (ok && ds4_gpu_tensor_read(g->st_route, 0, g->st_host, bytes)) g->st_rows = g->st_n;
}

static void step_trace_graph_free(ds4_qwen4_gpu_graph *g) {
    ds4_gpu_tensor_free(g->st_route);
    free(g->st_host);
    g->st_route = NULL;
    g->st_host = NULL;
    g->st_rows = 0;
}

/* The experts of the row before step_pos; false when the last forward did not have it. */
static bool step_trace_write_routes(const ds4_qwen4_gpu_graph *g, uint32_t seq, uint32_t req, int32_t step_pos, int32_t attempt) {
    const int64_t pos = (int64_t)step_pos - 1;
    if (!g_step_trace.routes || !g->st_rows || pos < (int64_t)g->st_pos0 || pos >= (int64_t)g->st_pos0 + g->st_rows) return false;
    const uint32_t K = DS4_N_EXPERT_USED, NE = DS4_N_EXPERT, L = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    for (uint32_t il = 0; il < L; il++) {
        const uint8_t *at = g->st_host + ((uint64_t)(pos - g->st_pos0) * L + il) * step_trace_slot();
        const float *lg = (const float *)(at + 2ull * K * 4ull);
        enum { CAP = DS4_MAX_EXPERT_USED + 1 + STEP_TRACE_ROUTER_TOP };
        float top[CAP] = {0};
        int32_t id[CAP] = {0};
        const uint32_t cap = K + 1u > STEP_TRACE_ROUTER_TOP ? K + 1u : STEP_TRACE_ROUTER_TOP;
        uint32_t n = 0;
        for (uint32_t e = 0; e < NE; e++) {
            if (n == cap && lg[e] <= top[cap - 1u]) continue;
            uint32_t j = n < cap ? n++ : cap - 1u;
            for (; j > 0 && top[j - 1] < lg[e]; j--) { top[j] = top[j - 1]; id[j] = id[j - 1]; }
            top[j] = lg[e];
            id[j] = (int32_t)e;
        }
        const int32_t hdr[5] = { (int32_t)seq, (int32_t)req, step_pos, attempt, (int32_t)il };
        const float gap = top[K - 1u] - top[K];
        FILE *f = g_step_trace.fr;
        if (fwrite(hdr, sizeof(hdr), 1, f) != 1 || fwrite(at, 4, 2u * K, f) != 2u * K || fwrite(&gap, sizeof(gap), 1, f) != 1 ||
            fwrite(id, 4, STEP_TRACE_ROUTER_TOP, f) != STEP_TRACE_ROUTER_TOP ||
            fwrite(top, 4, STEP_TRACE_ROUTER_TOP, f) != STEP_TRACE_ROUTER_TOP) return false;
    }
    return true;
}
#endif

#else /* second include: after ds4_session and the samplers */

/* With the lock held, before the first line. */
static void step_trace_head(ds4_session *s) {
    if (g_step_trace.head) return;
    g_step_trace.head = true;
#ifndef DS4_STEP_TRACE_OFF
    const char *meta = getenv("DS4_STEP_TRACE_META");
#else
    const char *meta = NULL;
#endif
    const size_t len = meta ? strlen(meta) : 0;
    if (len < 2 || meta[0] != '{' || meta[len - 1] != '}' || strpbrk(meta, "\r\n")) meta = "null";
    const int draft = ds4_engine_mtp_draft_tokens(s->engine);
    fprintf(g_step_trace.f, "{\"type\":\"open\",\"version\":2,\"backend\":\"%s\",\"mtp\":%d,\"mtp_draft\":%d,\"vocab\":%u,\"layers\":%u,\"experts\":%u,\"k\":%u,"
            "\"top_router\":%u,\"eos\":%d,\"routes_record\":%u,\"meta\":%s}\n",
            ds4_backend_name(ds4_engine_backend(s->engine)), draft > 1, draft, (unsigned)DS4_N_VOCAB,
            (unsigned)(DS4_N_LAYER - DS4_N_NEXTN_PREDICT), (unsigned)DS4_N_EXPERT, (unsigned)DS4_N_EXPERT_USED, STEP_TRACE_ROUTER_TOP,
            ds4_token_eos(s->engine), (unsigned)(4u * (6u + 2u * DS4_N_EXPERT_USED + 2u * STEP_TRACE_ROUTER_TOP)), meta);
}

/* Said before ds4_session_begin_sampling; printed with its line. */
void ds4_session_step_trace_request(ds4_session *s, uint64_t seed, uint64_t rng, const ds4_sampling_options *o, int max_tokens) {
    if (!s || !step_trace_on()) return;
    s->st_said = true;
    s->st_seed = seed;
    s->st_rng = rng;
    s->st_opt = *o;
    s->st_max = max_tokens;
}

static void step_trace_begin(ds4_session *s) {
    if (!step_trace_on()) return;
    pthread_mutex_lock(&g_step_trace.mu);
    if (g_step_trace.on > 0) {
        FILE *f = g_step_trace.f;
        step_trace_head(s);
        if (!s->st_sid) s->st_sid = ++g_step_trace.sid;
        s->st_req = ++g_step_trace.req;
        s->st_n = 0;
        s->st_prompt = s->checkpoint.len;
        fprintf(f, "{\"type\":\"begin\",\"sid\":%u,\"req\":%u,\"prompt_len\":%d,\"prompt\":[", s->st_sid, s->st_req, s->st_prompt);
        for (int i = 0; i < s->st_prompt; i++) fprintf(f, "%s%d", i ? "," : "", s->checkpoint.v[i]);
        if (s->st_said)
            fprintf(f, "],\"seed\":\"%llu\",\"rng\":\"%016llx\",\"s\":[%.9g,%d,%.9g,%.9g,%.9g],\"max_tokens\":%d}\n", (unsigned long long)s->st_seed,
                    (unsigned long long)s->st_rng, (double)s->st_opt.temperature, s->st_opt.top_k, (double)s->st_opt.top_p,
                    (double)s->st_opt.min_p, (double)s->presence_penalty, s->st_max);
        else fputs("],\"seed\":null,\"rng\":null,\"s\":null,\"max_tokens\":null}\n", f);
        s->st_said = false;
        if (fflush(f) != 0 || ferror(f)) step_trace_fail("write");
    }
    pthread_mutex_unlock(&g_step_trace.mu);
}

static void step_trace_drop_from(ds4_session *s, int pos, const char *why) {
    const uint32_t have = s->st_n < STEP_TRACE_RECENT ? s->st_n : STEP_TRACE_RECENT;
    for (uint32_t i = s->st_n - have; i < s->st_n; i++) {
        ds4_step_trace_ref *r = &s->st_recent[i % STEP_TRACE_RECENT];
        if (!r->used || r->pos < pos) continue;
        r->used = false;
        fprintf(g_step_trace.f, "{\"type\":\"drop\",\"req\":%u,\"seq\":%u,\"pos\":%d,\"attempt\":%d,\"status\":\"rewound\",\"why\":\"%s\"}\n",
                s->st_req, r->seq, r->pos, r->attempt, why);
    }
}

/* The caller keeps only the tokens before `pos`. */
void ds4_session_step_trace_rewind(ds4_session *s, int pos) {
    if (!s || !step_trace_on()) return;
    pthread_mutex_lock(&g_step_trace.mu);
    if (g_step_trace.on > 0 && s->st_req) step_trace_drop_from(s, pos, "rewind");
    pthread_mutex_unlock(&g_step_trace.mu);
}

/* The answer has `tokens` tokens; stop_token was drawn after them, or is -1. */
void ds4_session_step_trace_end(ds4_session *s, const char *finish, const char *detail, int tokens, int stop_token) {
    if (!s || !step_trace_on()) return;
    pthread_mutex_lock(&g_step_trace.mu);
    if (g_step_trace.on > 0 && s->st_req) {
        FILE *f = g_step_trace.f;
        step_trace_drop_from(s, s->st_prompt + tokens + (stop_token >= 0), "stop");
        fprintf(f, "{\"type\":\"end\",\"req\":%u,\"finish\":\"%s\",\"detail\":", s->st_req, finish);
        if (detail) fprintf(f, "\"%s\"", detail);
        else fputs("null", f);
        fprintf(f, ",\"tokens\":%d}\n", tokens);
        s->st_req = 0;
        if (fflush(f) != 0 || ferror(f)) step_trace_fail("write");
    }
    pthread_mutex_unlock(&g_step_trace.mu);
}

static int step_trace_insert(sample_candidate *c, int n, int cap, int id, float v) {
    if (n == cap && v <= c[n - 1].logit) return n;
    int j = n < cap ? n++ : n - 1;
    for (; j > 0 && c[j - 1].logit < v; j--) c[j] = c[j - 1];
    c[j].id = id;
    c[j].logit = v;
    return n;
}

static void step_trace_print_top(const char *name, const sample_candidate *c, int n) {
    fprintf(g_step_trace.f, ",\"%s\":[", name);
    for (int i = 0; i < n; i++) fprintf(g_step_trace.f, "%s[%d,%.9g]", i ? "," : "", c[i].id, (double)c[i].logit);
    fputc(']', g_step_trace.f);
}

/* `token` was selected for position `pos` from `raw` (minus the penalty, with
 * `pending` tokens counted as already written), or is a draft refused there. */
static void step_trace_step(ds4_session *s, const float *raw, const int *pending, int n_pending, int token, int pos,
                            float temperature, int top_k, float top_p, float min_p, uint64_t rng, int kind) {
    if (!step_trace_on() || !raw || token < 0 || (uint32_t)token >= DS4_N_VOCAB) return;
    const uint32_t V = DS4_N_VOCAB;
    const bool pen = s->presence_penalty != 0.0f;
    const bool full = temperature > 0.0f && top_k <= 0;
    if (top_k > 1024) top_k = 1024;
    if ((uint32_t)(top_k > 0 ? top_k : 0) > V) top_k = (int)V;
    const int cap = temperature > 0.0f && top_k > STEP_TRACE_TOP ? top_k : STEP_TRACE_TOP;
    sample_candidate rc[STEP_TRACE_TOP], ac[1024];
    int nr = 0, na = 0;
#define STEP_TRACE_ADJ(i_, v_) float v_ = raw[i_]; \
    if (pen) { v_ -= s->presence_bias[i_]; \
        for (int q_ = 0; q_ < n_pending; q_++) if (pending[q_] == (int)(i_)) v_ = raw[i_] - s->presence_penalty; }
    STEP_TRACE_ADJ(token, tok_adj)
    const float tok_raw = raw[token];
    uint32_t rank = 1, rank_adj = 1;
    for (uint32_t i = 0; i < V; i++) {
        if (!isfinite(raw[i])) continue;
        STEP_TRACE_ADJ(i, a)
        rank += raw[i] > tok_raw;
        rank_adj += a > tok_adj;
        nr = step_trace_insert(rc, nr, STEP_TRACE_TOP, (int)i, raw[i]);
        na = step_trace_insert(ac, na, cap, (int)i, a);
    }
#undef STEP_TRACE_ADJ
    if (!nr || !na) return;
    double z = 0.0, e = 0.0;
    const double mx = rc[0].logit;
    for (uint32_t i = 0; i < V; i++) {
        if (!isfinite(raw[i])) continue;
        const double d = (double)raw[i] - mx, x = exp(d);
        z += x;
        e += x * d;
    }
    /* the truncation of sample_top_p_min_p, on the same float arithmetic */
    int n = 1;
    double p = ac[0].id == token, hc = 0.0;   /* temperature 0: all on the best one */
    if (temperature > 0.0f && !full) {
        if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
        if (min_p < 0.0f) min_p = 0.0f;
        const int m = na < top_k ? na : top_k;
        float sum = 0.0f, kept = 0.0f;
        for (int i = 0; i < m; i++) sum += ac[i].prob = expf((ac[i].logit - ac[0].logit) / temperature);
        const float min_prob = (ac[0].prob / sum) * min_p;
        n = 0;
        for (int i = 0; i < m; i++) {
            if (i > 0 && ac[i].prob / sum < min_prob) break;
            kept += ac[i].prob;
            n++;
            if (kept / sum >= top_p) break;
        }
        p = 0.0;
        for (int i = 0; i < n; i++) {
            const double q = (double)ac[i].prob / (double)kept;
            if (q > 0.0) hc -= q * log(q);
            if (ac[i].id == token) p = q;
        }
    }
    pthread_mutex_lock(&g_step_trace.mu);
    if (g_step_trace.on > 0) {
        FILE *f = g_step_trace.f;
        static const char *const src[] = { "draw", "draft", "draft", "residual" };
        const uint32_t seq = ++g_step_trace.seq;
        const uint32_t have = s->st_n < STEP_TRACE_RECENT ? s->st_n : STEP_TRACE_RECENT;
        int attempt = 0;
        for (uint32_t i = s->st_n - have; i < s->st_n; i++) attempt += s->st_recent[i % STEP_TRACE_RECENT].pos == pos;
        s->st_recent[s->st_n++ % STEP_TRACE_RECENT] = (ds4_step_trace_ref){ seq, pos, attempt, kind != STEP_TRACE_REJECTED };
        bool routes = false;
#ifdef DS4_HAS_QWEN4_GPU
        if (g_step_trace.routes && ds4_session_is_qwen4(s)) routes = step_trace_write_routes(&s->qwen4_graph, seq, s->st_req, pos, attempt);
#endif
        step_trace_head(s);
        if (!s->st_sid) s->st_sid = ++g_step_trace.sid;
        fprintf(f, "{\"type\":\"step\",\"sid\":%u,\"req\":%u,\"seq\":%u,\"pos\":%d,\"gen_idx\":%d,\"attempt\":%d,\"status\":\"%s\",\"src\":\"%s\",\"id\":%d,\"hex\":\"",
                s->st_sid, s->st_req, seq, pos, pos - s->st_prompt, attempt, kind == STEP_TRACE_REJECTED ? "draft_rejected" : "used", src[kind], token);
        size_t len = 0;
        char *piece = ds4_token_text(s->engine, token, &len);
        for (size_t i = 0; piece && i < len; i++) fprintf(f, "%02x", (unsigned)(uint8_t)piece[i]);
        free(piece);
        fputc('"', f);
        if (full) fputs(",\"p\":null,\"n\":null,\"h_cut\":null", f);
        else fprintf(f, ",\"p\":%.9g,\"n\":%d,\"h_cut\":%.9g", p, n, hc);
        fprintf(f, ",\"lp\":%.9g,\"h\":%.9g,\"lse\":%.12g,\"rank\":%u,\"rank_adj\":%u", (double)tok_raw - mx - log(z), log(z) - e / z, mx + log(z), rank, rank_adj);
        step_trace_print_top("raw", rc, nr);
        if (pen) step_trace_print_top("adj", ac, na < STEP_TRACE_TOP ? na : STEP_TRACE_TOP);
        else fputs(",\"adj\":null", f);
        const int eos = ds4_token_eos(s->engine);
        if (eos >= 0 && (uint32_t)eos < V && isfinite(raw[eos])) fprintf(f, ",\"eos\":%.9g", (double)raw[eos]);
        else fputs(",\"eos\":null", f);
        fprintf(f, ",\"s\":[%.9g,%d,%.9g,%.9g],\"rng\":", (double)temperature, top_k, (double)top_p, (double)min_p);
        if (temperature > 0.0f) fprintf(f, "\"%016llx\"", (unsigned long long)rng);
        else fputs("null", f);
        fprintf(f, ",\"routes\":%s}\n", routes ? "true" : "false");
        if (fflush(f) != 0 || ferror(f) || (g_step_trace.fr && (fflush(g_step_trace.fr) != 0 || ferror(g_step_trace.fr))))
            step_trace_fail("write");
    }
    pthread_mutex_unlock(&g_step_trace.mu);
}
#endif
