/* qwen_ios probe (evaluation only): two live sessions, one shared expert cache.
 * usage: dual_probe MODEL CTX CHUNK HELPER(0/1) N MODE[,MODE...]
 * modes: main, help (one session alone, MTP), mainp (alone, no MTP), mains (alone, t0.7),
 *        ilv / ilvs / ilvp (turns, MTP greedy / t0.7 / no MTP), bat (one forward, 2 rows),
 *        batm (one forward, MTP, 4 rows), mixC (main decodes, helper reads C tokens per turn),
 *        priK (main takes K MTP steps per helper step), mixCkK (K main steps between reads of C)
 * PROBE_READ=<n>: mix reads only the first n tokens. One "RESULT {json}" line per mode; the memory
 * numbers in it are the worst 50 ms sample inside the timed part, load_* since process start. */
#include "ds4.h"
#include "ds4_gpu.h"
#include <mach/mach.h>
#include <pthread.h>
#include <TargetConditionals.h>
#include <unistd.h>
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
#include <os/proc.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double fp_mib(int peak) {
    task_vm_info_data_t v; mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &c) != KERN_SUCCESS) return -1;
    return (double)(peak ? (uint64_t)v.ledger_phys_footprint_peak : v.phys_footprint) / 1048576.0;
}
static double avail_mib(void) {
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
    return os_proc_available_memory() / 1048576.0;
#else
    return -1;   /* macOS has no such limit */
#endif
}
static double sysfree_mib(void) {
    vm_statistics64_data_t v; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &c) != KERN_SUCCESS) return -1;
    return ((double)v.free_count + v.inactive_count + v.purgeable_count) * vm_page_size / 1048576.0;
}
static int thermal(void) {
#ifdef __OBJC__
    return (int)[NSProcessInfo processInfo].thermalState;
#else
    return -1;
#endif
}
static pthread_mutex_t mem_mu = PTHREAD_MUTEX_INITIALIZER;
typedef struct { double fp, avail, sys; int therm; unsigned slots; long n; } mem_t;
static mem_t W, G;   /* this window, whole process */
static void mem_put(mem_t *m, double f, double a, double s, int t, unsigned c) {
    if (!m->n || f > m->fp) m->fp = f;
    if (!m->n || a < m->avail) m->avail = a;
    if (!m->n || s < m->sys) m->sys = s;
    if (!m->n || t > m->therm) m->therm = t;
    if (!m->n || c < m->slots) m->slots = c;
    m->n++;
}
static void mem_sample(void) {
    const double f = fp_mib(0), a = avail_mib(), s = sysfree_mib(); const int t = thermal();
    const unsigned c = ds4_gpu_qwen_ios_cache_slots();
    pthread_mutex_lock(&mem_mu); mem_put(&W, f, a, s, t, c); mem_put(&G, f, a, s, t, c); pthread_mutex_unlock(&mem_mu);
}
static void *mem_loop(void *x) { (void)x; for (;;) { mem_sample(); usleep(50000); } return NULL; }
static void mem_window(void) { pthread_mutex_lock(&mem_mu); memset(&W, 0, sizeof W); pthread_mutex_unlock(&mem_mu); mem_sample(); }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
typedef struct { ds4_session *s; int out[8192]; int n; int next; uint64_t rng; } side;
static ds4_engine *E;
static char err[256];
static void die(const char *w) { printf("PROBE_FAIL %s: %s\n", w, err); fflush(stdout); usleep(300000); exit(1); }

static void take(side *d, const int *t, int n) { for (int i = 0; i < n && d->n < 8192; i++) d->out[d->n++] = t[i]; }
static void step1(side *d, int kind) { /* 0 plain 1 mtp greedy 2 mtp t0.7 */
    int a[4], n = 1;
    if (kind == 0) { a[0] = ds4_session_argmax(d->s); if (ds4_session_eval(d->s, a[0], err, sizeof err)) die("eval"); }
    else if (kind == 1) n = ds4_session_eval_speculative_argmax(d->s, ds4_session_argmax(d->s), 16, -1, a, 2, err, sizeof err);
    else n = ds4_session_eval_speculative(d->s, ds4_session_sample(d->s, .7f, 20, .8f, .05f, &d->rng), 16, -1, .7f, 20, .8f, .05f, &d->rng, a, 2, err, sizeof err);
    if (n <= 0) die("spec");
    take(d, a, n);
}
static void step2(side *d, int mtp) {
    ds4_decode_item it[2]; memset(it, 0, sizeof it);
    int acc[2][2], n[2] = {1, 1};
    for (int i = 0; i < 2; i++) { it[i].session = d[i].s; it[i].token = ds4_session_argmax(d[i].s); acc[i][0] = it[i].token; }
    if (mtp ? ds4_sessions_eval_batch_speculative_argmax(it, 2, acc, n, err, sizeof err) : ds4_sessions_eval_batch(it, 2, err, sizeof err)) die("batch");
    for (int i = 0; i < 2; i++) take(&d[i], acc[i], n[i]);
}
int main(int ac, char **av) {
    if (ac < 7) return 2;
    const int ctx = atoi(av[2]), helper = atoi(av[4]), N = atoi(av[5]);
    ds4_engine_options o; memset(&o, 0, sizeof o);
    o.model_path = av[1]; o.backend = DS4_BACKEND_METAL; o.context_size = ctx; o.prefill_chunk = (uint32_t)atoi(av[3]);
    o.glm_mtp = true; o.mtp_draft_tokens = 1; o.mtp_margin = 3.0f; o.ssd_streaming = true; o.ssd_streaming_cache_experts = 10240;
    o.qwen_ios_helper_ctx = helper ? 8192 : 0;
    pthread_t th; pthread_create(&th, NULL, mem_loop, NULL);
    if (ds4_engine_open(&E, &o)) return 1;
    const char *q[2] = {
        "請用繁體中文寫一篇介紹台灣夜市文化的長文，至少八百字，分成歷史、代表小吃、逛夜市的習慣、對觀光的影響四段。",
        "Write a complete Python program that parses a bank statement in CSV form, groups the rows by month and category, prints totals, and handles bad rows. Include comments and a small self test." };
    ds4_tokens p[2] = {{0}}, lng = {0};
    for (int i = 0; i < 2; i++) ds4_encode_chat_prompt(E, "You are a helpful assistant.", q[i], DS4_THINK_NONE, &p[i]);
    { char *b = calloc(1, 60000); strcpy(b, "Sum the amounts below by category.\n");
      for (int i = 0; i < 160; i++) sprintf(b + strlen(b), "2026-%02d-%02d,shop %d,%s,%d.%02d\n", 1 + i % 12, 1 + i * 7 % 28, i * 37 % 91, i % 3 ? "food" : i % 2 ? "travel" : "rent", 10 + i * 131 % 900, i * 17 % 100);
      ds4_encode_chat_prompt(E, "You write Python.", b, DS4_THINK_NONE, &lng); free(b); }
    if (getenv("PROBE_READ") && atoi(getenv("PROBE_READ")) < lng.len) lng.len = atoi(getenv("PROBE_READ"));
    fprintf(stderr, "probe: prompts %d / %d / long %d tokens\n", p[0].len, p[1].len, lng.len);
    static int ref[2][8192]; static int refn[2];
    static side d[2];
    char *modes = strdup(av[6]);
    for (char *m = strtok(modes, ","); m; m = strtok(NULL, ",")) {
        memset(d, 0, sizeof d);
        const int mix = !strncmp(m, "mix", 3) ? atoi(m + 3) : 0;
        const int pri = !strncmp(m, "pri", 3) ? atoi(m + 3) : mix && strchr(m, 'k') ? atoi(strchr(m, 'k') + 1) : 1;
        const int solo = !strncmp(m, "main", 4) ? 0 : !strcmp(m, "help") ? 1 : -1;
        for (int i = 0; i < 1 + helper; i++) {
            if (ds4_session_create(&d[i].s, E, i ? 8192 : ctx)) die("create");
            d[i].rng = 7 + i;
            if (!(mix && i) && ds4_session_sync(d[i].s, &p[i], err, sizeof err)) die("sync");
        }
        const int kind = m[strlen(m) - 1] == 's' ? 2 : (!strcmp(m, "mainp") || !strcmp(m, "ilvp")) ? 0 : 1;
        uint64_t h0 = 0, m0 = 0, h1, m1; double t0 = 0, worst = 0; int n0[2] = {0}, steps = 0, fed = 0;
        static double lat[16384]; uint64_t nb = 0;
        for (int phase = 0; phase < 2; phase++) {   /* 48-token warm-up, then N */
            const int want = phase ? 48 + N : 48;
            if (phase) { n0[0] = d[0].n; n0[1] = d[1].n; ds4_gpu_qwen_ios_cache_counters(&h0, &m0); steps = 0; nb = ds4_qwen_ios_native_batches(); mem_window(); t0 = now(); }
            for (;;) {
                if (solo >= 0 ? d[solo].n >= want : mix ? (phase ? fed >= lng.len : d[0].n >= want) : (d[0].n >= want && (d[1].n >= want || !strncmp(m, "pri", 3)))) break;
                const double a = now();
                if (solo >= 0) step1(&d[solo], kind);
                else if (mix) {
                    for (int k = 0; k < pri; k++) step1(&d[0], 1);
                    if (phase) { fed = fed + mix < lng.len ? fed + mix : lng.len; ds4_tokens t = lng; t.len = fed;
                                 if (ds4_session_sync(d[1].s, &t, err, sizeof err)) die("mix sync"); }
                } else if (!strncmp(m, "pri", 3)) { for (int k = 0; k < pri; k++) step1(&d[0], 1); step1(&d[1], 1); }
                else if (!strncmp(m, "ilv", 3)) { step1(&d[0], kind); step1(&d[1], kind); }
                else step2(d, !strcmp(m, "batm"));
                steps++;
                const double el = now() - a;
                if (phase && steps <= 16384) lat[steps - 1] = el;
                if (phase && el > worst) worst = el;
            }
        }
        const double dt = now() - t0;
        ds4_gpu_qwen_ios_cache_counters(&h1, &m1);
        const int a = d[0].n - n0[0], b = d[1].n - n0[1];
        int same[2] = {-1, -1};
        for (int i = 0; i < 2; i++) {
            if (solo == i && kind == 1) { memcpy(ref[i], d[i].out, sizeof ref[i]); refn[i] = d[i].n; }
            else if (kind != 2 && refn[i] && d[i].n) { int k = 0; while (k < d[i].n && k < refn[i] && ref[i][k] == d[i].out[k]) k++; same[i] = k; }
        }
        nb = ds4_qwen_ios_native_batches() - nb;
        mem_sample();
        pthread_mutex_lock(&mem_mu); const mem_t w = W, g = G; pthread_mutex_unlock(&mem_mu);
        const int nl = steps < 16384 ? steps : 16384;
        qsort(lat, (size_t)nl, sizeof lat[0], cmpd);
        int eos[2] = {-1, -1};
        for (int i = 0; i < 2; i++) for (int k = d[i].n - 1; k >= 0; k--) if (d[i].out[k] == ds4_token_eos(E)) eos[i] = k;
        printf("RESULT {\"mode\":\"%s\",\"helper\":%d,\"ctx\":%d,\"main_n\":%d,\"help_n\":%d,\"sec\":%.3f,\"main\":%.2f,\"help\":%.2f,\"total\":%.2f,"
               "\"steps\":%d,\"native\":%llu,\"step_med_ms\":%.1f,\"step_p95_ms\":%.1f,\"step_max_ms\":%.1f,\"read\":%d,"
               "\"miss_tok\":%.1f,\"hit\":%.4f,\"same\":[%d,%d],\"len\":[%d,%d],\"eos\":[%d,%d],"
               "\"fp_max\":%.0f,\"avail_min\":%.0f,\"sysfree_min\":%.0f,\"thermal_max\":%d,\"slots_min\":%u,\"samples\":%ld,"
               "\"proc_fp_max\":%.0f,\"proc_avail_min\":%.0f,\"proc_sysfree_min\":%.0f}\n",
               m, helper, ctx, a, b, dt, a / dt, b / dt, (a + b) / dt, steps, (unsigned long long)nb,
               nl ? lat[nl / 2] * 1e3 : 0, nl ? lat[(int)(nl * .95)] * 1e3 : 0, worst * 1e3, fed,
               a + b ? (double)(m1 - m0) / (a + b) : 0, (double)(h1 - h0) / (double)(h1 - h0 + m1 - m0 + 1), same[0], same[1], d[0].n, d[1].n, eos[0], eos[1],
               w.fp, w.avail, w.sys, w.therm, w.slots, w.n, fp_mib(1), g.avail, g.sys);
        if (getenv("PROBE_TEXT")) for (int i = 0; i < 2; i++) { printf("TEXT %s %d: ", m, i); for (int k = 0; k < d[i].n && k < 300; k++) { size_t l; char *t = ds4_token_text(E, d[i].out[k], &l); if (t) { fwrite(t, 1, l, stdout); free(t); } } printf("\n"); }
        fflush(stdout);
        for (int i = 1; i >= 0; i--) if (d[i].s) ds4_session_free(d[i].s);
    }
    ds4_engine_close(E);
    return 0;
}
