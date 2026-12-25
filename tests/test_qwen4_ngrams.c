#define DS4_NO_GPU
#ifndef __APPLE__
#include <pthread.h>
static int test_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
#define pthread_create test_pthread_create
#endif
#include "../ds4.c"
#ifndef __APPLE__
#undef pthread_create
static int thread_budget = -1;
static int test_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                               void *(*start)(void *), void *arg) {
    if (!thread_budget) return EAGAIN;
    if (thread_budget > 0) thread_budget--;
    return pthread_create(thread,attr,start,arg);
}
#endif
#include <assert.h>
#include <sys/wait.h>

static void u32(FILE *f, uint32_t n) { assert(fwrite(&n, 4, 1, f) == 1); }
static void u64(FILE *f, uint64_t n) { assert(fwrite(&n, 8, 1, f) == 1); }
static void str(FILE *f, const char *s) { u64(f, strlen(s)); assert(fwrite(s, strlen(s), 1, f) == 1); }

static uint16_t value(size_t row, size_t col) {
    const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f};
    return col < sizeof(edge)/sizeof(*edge) ? edge[col] : (uint16_t)(0x3000 + (row*17+col) % 4096);
}

static void fixture(const char *path, bool bad_alignment, uint32_t type, uint32_t rows) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 2); u64(f, 1);
    str(f, "general.architecture"); u32(f, 8); str(f, "qwen4exp");
    str(f, "token_embd.weight"); u32(f, 2); u64(f, 1); u64(f, 1); u32(f, 0); u64(f, 0);
    str(f, "per_layer_token_embd.weight"); u32(f, 2); u64(f, 160); u64(f, rows); u32(f, type);
    uint64_t start = ((uint64_t)ftell(f) + 8 + 31) / 32 * 32;
    u64(f, 65536 - start + (bad_alignment ? 1 : 0));
    assert(!fseek(f, (long)start, SEEK_SET));
    u32(f, 0x3f800000);
    assert(!fseek(f, 65536, SEEK_SET));
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < 160; c++) {
            uint16_t v = value(r, c);
            uint8_t bytes[2] = {v & 255, v >> 8};
            assert(fwrite(bytes, 2, 1, f) == 1);
        }
    }
    if (bad_alignment) fputc(0, f);
    assert(!fclose(f));
}

static void embedded_vision(const char *path) {
    /* End the n-grams at a 16 KiB boundary, as in the released GGUFs. */
    fixture(path, false, DS4_TENSOR_BF16, 1024);
    FILE *f = fopen(path, "ab");
    assert(f && fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 1); u64(f, 1);
    str(f, "general.architecture"); u32(f, 8); str(f, "clip");
    str(f, "mm.0.weight"); u32(f, 2); u64(f, 2); u64(f, 1);
    u32(f, DS4_TENSOR_BF16); u64(f, 0);
    while (ftell(f) % 32) fputc(0, f);
    u32(f, 0x3f804000);
    assert(!fclose(f));

    ds4_model m, vision;
    model_open(&m, path, true, false);
    assert(m.size == 65536 && m.ngram_tensor->bytes == 1024 * 320);
    assert(model_open_qwen_vision(&vision, &m));
    assert(vision.size == m.file_size - m.size - m.ngram_tensor->bytes);
    assert(model_preload_ngrams(&m));
    model_close(&m);
    /* The vision view has its own offsets and lifetime. */
    const ds4_tensor *t = model_find_tensor(&vision, "mm.0.weight");
    assert(t && t->type == DS4_TENSOR_BF16 && t->bytes == 4);
    assert(*(const uint32_t *)tensor_data(&vision, t) == 0x3f804000);
    model_close(&vision);
}

/* qwen_ios: IQ4_NL table (width 160 = 5 blocks) and IQ4_NL token_embd (2 rows of 64).
 * Expected values are written out here, not taken from ds4.c. */
static const int nl_grid[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
static uint16_t nl_scale(size_t row, size_t block) {
    const uint16_t s[] = {0x3c00, 0xbc00, 0x0001, 0x0000, 0x2e66, 0x7bff, 0x1234};
    return s[(row * 5 + block) % 7];
}
static float nl_scale_value(uint16_t h) {   /* 1, -1, 2^-24, 0, exact decimals of the rest */
    const int e = (h >> 10) & 31, f = h & 1023;
    const float v = e ? ldexpf((float)(1024 + f), e - 25) : ldexpf((float)f, -24);
    return h & 0x8000 ? -v : v;
}
static unsigned nl_code(size_t row, size_t col) { return (unsigned)(row * 7 + col * 3 + col / 16) & 15; }
static void nl_rows(FILE *f, size_t rows, size_t width) {
    for (size_t r = 0; r < rows; r++) for (size_t b = 0; b < width / 32; b++) {
        const uint16_t h = nl_scale(r, b);
        fputc(h & 255, f); fputc(h >> 8, f);
        for (size_t j = 0; j < 16; j++)
            fputc((int)(nl_code(r, b*32+j) | nl_code(r, b*32+16+j) << 4), f);
    }
}
static void nl_check(const float *got, size_t row, size_t width) {
    for (size_t c = 0; c < width; c++) {
        const float want = nl_scale_value(nl_scale(row, c / 32)) * (float)nl_grid[nl_code(row, c)];
        assert(got[c] == want);
    }
}
static void iq4nl_table(const char *path) {
    enum { ROWS = 1000, W = 160, EW = 64 };
    FILE *f = fopen(path, "wb");
    assert(f && fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 2); u64(f, 1);
    str(f, "general.architecture"); u32(f, 8); str(f, "qwen4exp");
    str(f, "token_embd.weight"); u32(f, 2); u64(f, EW); u64(f, 2); u32(f, 20); u64(f, 0);
    str(f, "per_layer_token_embd.weight"); u32(f, 2); u64(f, W); u64(f, ROWS); u32(f, 20);
    const uint64_t start = ((uint64_t)ftell(f) + 8 + 31) / 32 * 32;
    u64(f, 65536 - start);
    assert(!fseek(f, (long)start, SEEK_SET));
    nl_rows(f, 2, EW);
    assert(!fseek(f, 65536, SEEK_SET));
    nl_rows(f, ROWS, W);
    assert(!fclose(f));

    ds4_model m;
    model_open(&m, path, false, false);
    assert(m.ngram_tensor && m.ngram_tensor->type == 20 && m.ngram_tensor->bytes == ROWS * 90);
    const ds4_tensor *te = model_find_tensor(&m, "token_embd.weight");
    assert(te && te->bytes == 2 * 36);
    float out[W];
    for (uint64_t r = 0; r < 2; r++) { qwen4_ref_row(&m, te, r, out); nl_check(out, r, EW); }
    for (int ram = 0; ram < 2; ram++) {
        if (ram) assert(model_preload_ngrams(&m));
        for (uint32_t r = 0; r < ROWS; r++) { assert(qwen4_ngram_row(&m, r, out)); nl_check(out, r, W); }
    }
    free(m.ngram_memory);
    m.ngram_memory = NULL;
    int fd = open(path, O_WRONLY);
    const uint8_t inf[2] = {0x00, 0x7c};
    assert(fd >= 0 && pwrite(fd, inf, 2, 65536 + 90 + 36) == 2);
    close(fd);
    errno = 0;
    assert(qwen4_ngram_row(&m, 0, out) && !qwen4_ngram_row(&m, 1, out) && errno == EDOM);
    model_close(&m);
    /* 32-value blocks: a row that is not whole blocks is refused. */
    assert(qwen4_ngram_type_ok(20, 128) && !qwen4_ngram_type_ok(20, 144) && !qwen4_ngram_type_ok(20, 0));
    puts("Qwen IQ4_NL n-grams and token_embd rows: exact, disk and RAM, bad scale refused OK");
    fflush(stdout);   /* main() forks later */
}

int main(void) {
    char path[] = "/tmp/ds4-qwen-ngrams-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    embedded_vision(path);
    iq4nl_table(path);
    fixture(path, false, 30, 1000);
    ds4_model m, vision;
    model_open(&m, path, false, false);
    assert(!model_open_qwen_vision(&vision, &m));
    assert(m.size == 65536 && m.file_size == 65536 + 320000);
    assert(m.ngram_fd >= 0 && m.ngram_tensor && m.max_tensor_bytes == 4);
    assert(*(const float *)tensor_data(&m, model_find_tensor(&m, "token_embd.weight")) == 1.0f);
    enum { N = 9001 };
    uint32_t *rows = malloc(N * sizeof(*rows));
    float *out = malloc((size_t)N * 160 * sizeof(*out));
    assert(rows && out);
    for (size_t i = 0; i < N; i++) rows[i] = (i * 173u) % 1000;
    rows[1] = rows[0]; rows[N-1] = 999;
    const size_t sizes[] = {0,16,255,256,257,4095,4096,4097,N};
    for (size_t ni = 0; ni < sizeof(sizes)/sizeof(*sizes); ni++) {
        size_t n = sizes[ni];
        assert(qwen4_ngram_read(&m, rows, n, out));
        for (size_t i = 0; i < n; i++) {
            for (size_t c = 0; c < 160; c++) {
                uint32_t bits, expected = (uint32_t)value(rows[i], c) << 16;
                memcpy(&bits, out + i*160+c, 4);
                assert(bits == expected);
            }
        }
    }
#ifndef __APPLE__
    const int budgets[] = {0,1,7};
    for (size_t bi = 0; bi < sizeof(budgets)/sizeof(*budgets); bi++) {
        thread_budget = budgets[bi];
        memset(out,0xff,(size_t)N*160*sizeof(*out));
        assert(qwen4_ngram_read(&m,rows,N,out));
        for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 160; c++) {
            uint32_t bits;
            memcpy(&bits,out+i*160+c,4);
            assert(bits == (uint32_t)value(rows[i],c)<<16);
        }
    }
    thread_budget = -1;
#endif
    uint32_t invalid = 1000;
    assert(!qwen4_ngram_read(&m, &invalid, 1, out) && errno == EINVAL);
    assert(!qwen4_ngram_read(&m, rows, SIZE_MAX, out) && errno == EINVAL);
    assert(!qwen4_ngram_read(&m, NULL, 1, out) && errno == EINVAL);
    fd = open(path, O_WRONLY);
    assert(fd >= 0);
    uint8_t nan[2] = {0xc0, 0x7f};
    assert(pwrite(fd, nan, 2, 65536) == 2);
    uint32_t first = 0;
    assert(!qwen4_ngram_read(&m, &first, 1, out) && errno == EDOM);
    assert(!qwen4_ngram_read(&m, rows, N, out) && errno == EDOM);
    uint16_t zero = 0;
    assert(pwrite(fd,&zero,2,65536) == 2);
    assert(qwen4_ngram_read(&m,rows,N,out));
    float *resident = malloc((size_t)N * 160 * sizeof(*resident));
    assert(resident && model_preload_ngrams(&m));
    assert(qwen4_ngram_read(&m, rows, N, resident));
    assert(memcmp(out, resident, (size_t)N * 160 * sizeof(*out)) == 0);
    free(resident);
    free(m.ngram_memory);
    m.ngram_memory = NULL;
    assert(!ftruncate(fd, 65536 + 320000 - 1));
    uint32_t last = 999;
    assert(!qwen4_ngram_read(&m, &last, 1, out) && errno == EIO);
    assert(!qwen4_ngram_read(&m,rows,N,out) && errno == EIO);
    close(fd);
    model_close(&m);
    assert(m.ngram_fd == -1 && !m.ngram_tensor);
    for (int bad = 0; bad < 4; bad++) {
        fixture(path, bad == 0, bad == 1 ? 1 : bad == 2 ? 3 : 30, 1000);
        if (bad == 3) assert(!truncate(path, 65536 + 320000 - 1));
        pid_t pid = fork();
        assert(pid >= 0);
        if (!pid) { model_open(&m, path, false, false); _exit(0); }
        int status;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) != 0);
    }
    free(rows); free(out); unlink(path);
    puts("Qwen BF16 n-grams: disk-only mapping, exact reads, batches and errors OK");
    return 0;
}
