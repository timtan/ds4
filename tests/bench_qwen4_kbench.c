/* qwen_ios R10: standalone runner for ds4_gpu_qwen4_kernel_bench (the
 * DS4_QWEN4_KBENCH engine-open hook) without a model file.  Run from the
 * checkout root (Metal sources load from ./metal).  Same env knobs:
 * DS4_QWEN4_KBENCH_EXPERTS / _REPS / _CBS / _TYPES, plus the dispatch flags
 * the app sets (DS4_QWEN4_IQ2_MID, DS4_QWEN4_IQ3XXS_DOWN_TG, ...). */
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

int main(void) {
    setenv("DS4_QWEN4_KBENCH", "1", 1);
    if (!ds4_gpu_init()) { fprintf(stderr, "Metal init failed\n"); return 1; }
    return ds4_gpu_qwen4_kernel_bench() ? 0 : 1;
}
