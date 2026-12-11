/* qwen_ios E7: thinking-budget state machine against a scripted token stream.
 *
 *   cc -O2 -std=c99 -o /tmp/tb tests/qwen4_think_budget_test.c && /tmp/tb
 *   cc -O2 -std=c99 -DDS4_THINK_BUDGET_TEST_DISABLE ... (known-bad: must fail)
 *
 * The driver below mirrors ds4_server.c's decode loop: before sampling, a
 * pending forced sequence wins; after each accepted token the budget is
 * noted, and a drafted block stops at the first token that uses it up. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ds4_think_budget.inc"

enum { T_THINK = 1, T_CLOSE = 2, T_ANSWER = 3, T_NUDGE = 4, T_EOS = 5 };

typedef struct {
    int out[4096];
    int n;
    int think_before_close; /* reasoning tokens emitted before the close */
    int forced;             /* 1 when the guard injected the close */
    int force_at;           /* reasoning tokens when forcing started */
} run_result;

/* Model script: `close_at` reasoning tokens then a close (or never when < 0),
 * then 5 answer tokens and EOS.  After a forced close it answers too. */
typedef struct {
    int close_at;
    int emitted_think;
    int closed;
    int answered;
} fake_model;

static int fake_next(fake_model *m, int inside) {
    if (inside) {
        if (m->close_at >= 0 && m->emitted_think >= m->close_at) return T_CLOSE;
        m->emitted_think++;
        return T_THINK;
    }
    if (m->answered < 5) { m->answered++; return T_ANSWER; }
    return T_EOS;
}

static run_result run(int budget, int close_at, int draft) {
    run_result r;
    memset(&r, 0, sizeof(r));
    r.force_at = -1;
    fake_model m = {close_at, 0, 0, 0};
    think_budget tb;
    think_budget_init(&tb, budget);
    int inside = 1; /* prompt ends with <think> */
    int forced_seq[4] = {T_NUDGE, T_NUDGE, T_NUDGE, T_CLOSE};
    int forced_len = 0, forced_pos = 0;
    while (r.n < 3000) {
        int block[8];
        int nb = 0;
        int from_model = 0;
        if (think_budget_should_force(&tb, inside)) {
            tb.forced = true;
            forced_len = 4;
            forced_pos = 0;
            r.forced = 1;
            r.force_at = tb.think_tokens;
        }
        if (forced_pos < forced_len) {
            block[nb++] = forced_seq[forced_pos++]; /* forced tokens never draft */
        } else {
            /* A drafted block: the model proposes `draft` tokens at once. */
            from_model = 1;
            fake_model peek = m;
            int pin = inside;
            for (int k = 0; k < draft; k++) {
                int t = fake_next(&peek, pin);
                block[nb++] = t;
                if (t == T_CLOSE) pin = 0;
                if (t == T_EOS) break;
            }
        }
        int stop = 0;
        for (int k = 0; k < nb; k++) {
            int t = block[k];
            if (t == T_EOS) { stop = 1; break; }
            int was = inside;
            if (from_model) (void)fake_next(&m, was); /* accept: the model state advances */
            if (t == T_CLOSE) inside = 0;
            r.out[r.n++] = t;
            if (was && t == T_CLOSE) r.think_before_close = tb.think_tokens;
            if (think_budget_note(&tb, was, inside)) break; /* drop the rest of the draft */
        }
        if (stop) break;
    }
    if (!r.think_before_close && inside) r.think_before_close = tb.think_tokens;
    return r;
}

static int count(const run_result *r, int tok) {
    int c = 0;
    for (int i = 0; i < r->n; i++) c += r->out[i] == tok;
    return c;
}

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    for (int draft = 1; draft <= 3; draft++) {
        /* 1. never closes -> forced close after exactly `budget` reasoning tokens */
        run_result a = run(100, -1, draft);
        CHECK(a.forced, "draft %d: never-closing stream was not forced", draft);
        CHECK(a.force_at == 100, "draft %d: forced at %d, want 100", draft, a.force_at);
        CHECK(count(&a, T_THINK) == 100, "draft %d: %d reasoning tokens, want 100", draft, count(&a, T_THINK));
        CHECK(count(&a, T_CLOSE) == 1 && count(&a, T_NUDGE) == 3, "draft %d: close/nudge not injected once", draft);
        CHECK(count(&a, T_ANSWER) == 5, "draft %d: no answer after forced close", draft);

        /* 2. closes before the budget -> untouched */
        run_result b = run(100, 40, draft);
        run_result b0 = run(0, 40, draft);
        CHECK(!b.forced, "draft %d: stream that closed at 40 was forced", draft);
        CHECK(b.n == b0.n && !memcmp(b.out, b0.out, sizeof(int) * (size_t)b.n),
              "draft %d: guarded output differs from unguarded", draft);
        CHECK(count(&b, T_NUDGE) == 0 && count(&b, T_CLOSE) == 1, "draft %d: closed stream changed", draft);

        /* 3. budget 0 = off */
        run_result c = run(0, -1, draft);
        CHECK(!c.forced && count(&c, T_CLOSE) == 0, "draft %d: budget 0 forced a close", draft);

        /* 4. boundary: 99 reasoning tokens + close fits; 100 uses the budget up -> forced */
        run_result d = run(100, 99, draft);
        CHECK(!d.forced && count(&d, T_THINK) == 99, "draft %d: close inside the budget was forced", draft);
        run_result e = run(100, 100, draft);
        CHECK(e.forced && count(&e, T_THINK) == 100 && count(&e, T_CLOSE) == 1,
              "draft %d: reasoning that used the whole budget was not closed by the guard", draft);
    }
    if (fails) {
        printf("think budget test FAILED (%d)\n", fails);
        return 1;
    }
    printf("think budget test ok\n");
    return 0;
}
