/* qwen_ios E7: thinking budget ("budget forcing").
 *
 * A 2-bit reasoning model can keep re-deriving inside <think> without ever
 * closing it (not a loop: the text stays unique).  When the reasoning reaches
 * `budget` tokens without the end-of-thinking marker, the server injects a
 * short nudge followed by the close marker and lets the model answer.
 *
 * Pure state machine, shared by ds4_server.c and
 * tests/qwen4_think_budget_test.c (no engine dependency). */
#ifndef DS4_THINK_BUDGET_INC
#define DS4_THINK_BUDGET_INC

#include <stdbool.h>

/* Text injected inside the reasoning right before the close marker.  It reads
 * as the model's own decision to stop, so the answer that follows stays in
 * the normal format. */
#define DS4_THINK_BUDGET_DEFAULT_MESSAGE \
    "\n\nI have thought about this long enough. I will stop here and give my best final answer now.\n"

typedef struct {
    int budget;       /* reasoning tokens allowed; <= 0 disables the guard */
    int think_tokens; /* generated tokens that stayed inside the reasoning */
    bool forced;      /* close marker already injected (or being injected) */
} think_budget;

static inline void think_budget_init(think_budget *b, int budget) {
    b->budget = budget;
    b->think_tokens = 0;
    b->forced = false;
}

/* Account one accepted generated token.  `was_inside` / `now_inside` are the
 * reasoning state before and after the token, so the closing marker itself is
 * not counted.  Returns true when the budget has just been used up while the
 * reasoning is still open: the caller must stop accepting drafted tokens and
 * force the close on the next step. */
static inline bool think_budget_note(think_budget *b, bool was_inside, bool now_inside) {
    if (!b || b->budget <= 0 || b->forced) return false;
    if (was_inside && now_inside) b->think_tokens++;
    return now_inside && b->think_tokens >= b->budget;
}

/* True when the next token must come from the injected close sequence. */
static inline bool think_budget_should_force(const think_budget *b, bool inside) {
#ifdef DS4_THINK_BUDGET_TEST_DISABLE
    /* Known-bad build for the safety net: the guard never fires. */
    (void)b;
    (void)inside;
    return false;
#else
    return b && b->budget > 0 && !b->forced && inside && b->think_tokens >= b->budget;
#endif
}

#endif
