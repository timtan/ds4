#include "../ds4.c"

/* qwen_ios: which tensor types the GPU graph accepts at load, per backend.  No
 * model and no GPU call.  Built with the GPU code (not DS4_NO_GPU, which drops
 * these functions). */
int main(void) {
    /* Only the CUDA kernels read Q4_K hc inject rows (MTP layer of the Unsloth
     * UD files); Metal and ROCm must refuse them at load. */
#if defined(__APPLE__) || defined(DS4_ROCM_BUILD)
    const bool q4k_inject = false;
#else
    const bool q4k_inject = true;
#endif
    if (qwen4_hc_inject_type_ok(DS4_TENSOR_Q4_K) != q4k_inject) {
        fprintf(stderr, "FAIL: Q4_K hc inject must be %s here\n", q4k_inject ? "accepted" : "refused");
        return 1;
    }
    if (!qwen4_hc_inject_type_ok(DS4_TENSOR_Q8_0) || !qwen4_hc_inject_type_ok(DS4_TENSOR_BF16) ||
        qwen4_hc_inject_type_ok(DS4_TENSOR_IQ4_NL)) {
        fprintf(stderr, "FAIL: hc inject types\n");
        return 1;
    }
    puts("Qwen load types: Q4_K hc inject only on CUDA OK");
    return 0;
}
