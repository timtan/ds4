/* Optional independent check against llama.cpp's libggml-base. From ds4:
 * ggml=$HOME/src/llama.cpp
 * cc -O3 -ffast-math -mcpu=native -DDS4_NO_GPU -Wl,-dead_strip -I"$ggml/ggml/include" \
 *    tests/test_qwen4_iq_ggml.c -L"$ggml/build/bin" -Wl,-rpath,"$ggml/build/bin" \
 *    -lggml-base -o /tmp/test_qwen4_iq_ggml
 * /tmp/test_qwen4_iq_ggml model.gguf
 */
#include "../ds4.c"
#include <ggml.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    ds4_model model;
    model_open(&model, argv[1], false, false);
    const enum ggml_type types[] = {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S};
    for (unsigned i = 0; i < 3; i++) {
        const struct ggml_type_traits *traits = ggml_get_type_traits(types[i]);
        uint64_t values = 0;
        for (uint64_t j = 0; j < model.n_tensors; j++) {
            const ds4_tensor *t = &model.tensors[j];
            if (t->type != (uint32_t)types[i] || t->ndim != 3) continue;
            const uint64_t n = t->dim[0], stride = ggml_row_size(types[i], n);
            float *ref = xmalloc(n * sizeof(float)), *got = xmalloc(n * sizeof(float));
            const uint8_t *data = tensor_data(&model, t);
            for (uint64_t row = 0; row < t->elements / n; row++) {
                traits->to_float(data + row * stride, ref, n);
                qwen4_ref_row(&model, t, row, got);
                if (memcmp(got, ref, n * sizeof(float))) {
                    fprintf(stderr, "%.*s row %llu differs from ggml\n",
                            (int)t->name.len, t->name.ptr, (unsigned long long)row);
                    return 1;
                }
                values += n;
            }
            free(got);
            free(ref);
        }
        printf("%s: %llu bit-exact f32 values\n", traits->type_name, (unsigned long long)values);
        if (!values) return 1;
    }
    model_close(&model);
    return 0;
}
