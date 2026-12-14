// The loader is scoped to this test executable. No GPU or driver is used.
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef NDEBUG
#error Assertions required
#endif
static void *mock_open(const char *name, int flags) {
    assert(!strcmp(name, "libcuda.so.1"));
    return dlopen(NULL, flags);
}
#define dlopen mock_open
#include "../cuda/driver.h"
#undef dlopen
#include "../cuda/projection.cu"

static int active, current, fault, allocs, releases;
static uint64_t base = 1ULL << 40;
static size_t capacity;
static unsigned char *slab;
static void *device(uint64_t ptr, size_t n) {
    assert(active && current && slab && ptr >= base && n <= capacity && ptr-base <= capacity-n);
    return slab + (ptr-base);
}

int cuInit(unsigned f) { assert(!f); return 0; }
int cuDeviceGet(int *d, int i) { assert(!i); *d = 12; return 0; }
int cuCtxCreate_v2(void **ctx, unsigned f, int d) {
    assert(!active && !current && !f && d == 12);
    active = current = 1;
    *ctx = &active;
    return 0;
}
int cuCtxDestroy_v2(void *ctx) {
    assert(active && ctx == &active);
    free(slab); slab = NULL;
    ++releases;
    current = active = 0;
    return 0;
}
int cuCtxPushCurrent_v2(void *ctx) {
    assert(active && !current && ctx == &active);
    current = 1;
    return 0;
}
int cuCtxPopCurrent_v2(void **ctx) {
    assert(active && current);
    current = 0;
    *ctx = &active;
    return 0;
}
int cuModuleLoadData(void **module, const void *data) {
    assert(current && strstr(data, ".entry linfer_projection("));
    *module = &current;
    return fault == 1 ? 218 : 0;
}
int cuModuleGetFunction(void **kernel, void *module, const char *name) {
    assert(current && module == &current);
    if (!strcmp(name, "linfer_grouped_projection")) *kernel = &allocs;
    else { assert(!strcmp(name, "linfer_projection")); *kernel = &fault; }
    return 0;
}
int cuMemAlloc_v2(uint64_t *p, size_t n) {
    assert(current && !slab);
    if (fault == 2) return 2;
    slab = malloc(n);
    assert(slab);
    capacity = n;
    *p = base;
    ++allocs;
    return 0;
}
int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t n) {
    if (fault == 3) return 1;
    memcpy(device(dst, n), src, n);
    return 0;
}
int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t n) {
    if (fault == 6) return 700;
    memcpy(dst, device(src, n), n);
    return 0;
}
int cuCtxSynchronize(void) { assert(current); return fault == 5 ? 700 : 0; }
int cuLaunchKernel(void *kernel, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                   unsigned by, unsigned bz, unsigned shared, void *stream, void **args, void **extra) {
    if (fault == 4) return 701;
    if (kernel == &allocs) {
        unsigned bits = *(unsigned *)args[6], rows = *(unsigned *)args[7];
        unsigned groups = *(unsigned *)args[8], inputs = *(unsigned *)args[9];
        unsigned experts = *(unsigned *)args[10], hits = *(unsigned *)args[11];
        uint64_t pitch = *(uint64_t *)args[12], bytes = *(uint64_t *)args[13];
        size_t n = groups * inputs;
        assert(current && gx == (rows + 3)/4 && gy == hits && gz == 1);
        assert(bx == 128 && by == 1 && bz == 1 && !shared && !stream && !extra);
        assert(pitch == ((rows+63)/64) * groups * (512*bits+128) && bytes == experts*pitch);
        for (unsigned t = 0; t < hits; ++t)
            for (unsigned r = 0; r < rows; ++r)
                assert(grouped_projection_row(device(*(uint64_t *)args[0], bytes),
                    device(*(uint64_t *)args[1], n*64), device(*(uint64_t *)args[2], n*4),
                    device(*(uint64_t *)args[3], n*4), device(*(uint64_t *)args[4], (size_t)hits*rows*4),
                    device(*(uint64_t *)args[5], hits*8), bits, rows, groups, inputs, experts,
                    hits, pitch, bytes, r, t, 0));
        return 0;
    }
    unsigned bits = *(unsigned *)args[5], rows = *(unsigned *)args[6];
    unsigned groups = *(unsigned *)args[7], tokens = *(unsigned *)args[8];
    assert(current && kernel == &fault && gx == (rows + 3)/4 && gy == tokens && gz == 1);
    assert(bx == 128 && by == 1 && bz == 1 && !shared && !stream && !extra);
    size_t n = groups * tokens, bytes = ((rows+63)/64) * groups * (512*bits+128);
    for (unsigned t = 0; t < tokens; ++t)
        for (unsigned r = 0; r < rows; ++r)
            projection_row(device(*(uint64_t *)args[0], bytes), device(*(uint64_t *)args[1], n*64),
                device(*(uint64_t *)args[2], n*4), device(*(uint64_t *)args[3], n*4),
                device(*(uint64_t *)args[4], tokens*rows*4), bits, rows, groups, r, t, 0);
    return 0;
}

int main(int argc, char **argv) {
    assert(argc == 5);
    unsigned bits = atoi(argv[1]), rows = atoi(argv[2]), cols = atoi(argv[3]), tokens = atoi(argv[4]);
    assert((bits == 2 || bits == 3 || bits == 4 || bits == 8) &&
           rows && rows <= 256 && cols && cols <= 2048 && tokens && tokens <= 18);
    unsigned groups = (cols+63)/64;
    size_t n = groups*tokens, bytes = ((rows+63)/64)*groups*(512*bits+128);
    size_t out = rows*tokens*4, scratch = 72*n + out, budget = 2*bytes + scratch;
    uint8_t *input = malloc(bytes + scratch);
    float *output = malloc(out);
    assert(input && output && fread(input, 1, bytes+scratch, stdin) == bytes+scratch && getchar() == EOF);
    const int8_t *xq = (int8_t *)(input + bytes);
    const float *xs = (float *)(input + bytes + 64*n);
    const float *bias = xs + n;
    LinferCuda c = {0};
    uint64_t a = 0x10001, b = 0x20001, offset = 1ULL << 33;
#define RUN(id,off,w) linfer_cuda_project(&c,id,off,w,bytes,xq,xs,bias,output,bits,rows,groups,tokens)
#define CACHED(id,off) linfer_cuda_cached(&c,id,off,bytes,rows,groups,tokens)
    assert(linfer_cuda_open(&c, 0) == EINVAL && linfer_cuda_open(&c, 1229) == EINVAL);
    assert(!linfer_cuda_open(&c, budget));
    assert(linfer_cuda_open(&c, budget) == EBUSY && capacity == budget && !current);
    assert(RUN(a, UINT64_MAX, input) == EINVAL && RUN(a, offset, NULL) == ENOENT);
    assert(!RUN(a, offset, input) && !memcmp(output, input+bytes+scratch-out, out));
    assert(CACHED(a, offset) && !CACHED(b, offset) && !CACHED(a, 0));
    memset(output, 0xff, out);
    assert(!RUN(a, offset, NULL) && !memcmp(output, input+bytes+scratch-out, out));
    assert(!RUN(b, offset, input) && CACHED(a, offset) && CACHED(b, offset));
    assert(!linfer_cuda_cached(&c, b, offset, bytes, rows, groups, tokens+1));
    assert(!RUN(a, 0, input) && CACHED(a, 0) && !CACHED(b, offset));
    assert(c.stats.launches == 4 && c.stats.completed == 4 && c.stats.uploads == 3 && c.stats.hits == 1);
    assert(c.stats.output_bytes == 4*out && c.stats.activation_bytes == 4*72*n &&
           c.stats.weight_bytes == 3*bytes && allocs == 1 && !current);
    linfer_cuda_invalidate(&c, a);
    assert(!CACHED(a, 0) && !CACHED(a, offset) && RUN(a, offset, NULL) == ENOENT);
    assert(!linfer_cuda_close(&c) && !linfer_cuda_close(&c) && !active && !slab);
    assert(!linfer_cuda_open(&c, bytes + scratch));
    assert(!RUN(a, offset, input) && !memcmp(output, input+bytes+scratch-out, out));
    assert(!RUN(b, offset, input) && !CACHED(a, offset) && CACHED(b, offset));
    assert(!linfer_cuda_close(&c));
    if (bytes + scratch > 1228) {
        assert(!linfer_cuda_open(&c, bytes + scratch - 4));
        assert(RUN(a, 0, input) == ENOSPC && !c.stats.launches && !c.stats.uploads);
        assert(!linfer_cuda_close(&c));
    }
    for (fault = 1; fault <= 6; ++fault) {
        int prior = releases;
        int rc = linfer_cuda_open(&c, bytes + scratch);
        if (fault <= 2) {
            assert(rc == EIO && !active);
        } else {
            assert(!rc && RUN(a, 0, input) == EIO && !current);
            assert(c.stats.launches == (fault >= 5) && !c.stats.completed && !CACHED(a, 0));
            assert(RUN(a, 0, input) == EIO);
        }
        assert(c.error_op && c.error_code && !linfer_cuda_close(&c));
        assert(!active && !slab && releases == prior+1);
    }
    fault = 0;
    uint8_t *pair = calloc(2, bytes);
    float *result = malloc(3 * rows * 4);
    assert(pair && result);
    memcpy(pair+bytes, input, bytes);
    uint32_t routes[] = {1, tokens-1, 0, 0, 1, 0};
    size_t grouped = 2*bytes + 72*n + 3*(8 + rows*4);
#define GROUP(w) linfer_cuda_apply(&c,a,offset,w,2*bytes,xq,xs,bias,result,bits,rows,groups,tokens,routes,2,3)
    assert(!linfer_cuda_open(&c, grouped-4));
    assert(GROUP(pair) == ENOSPC && !c.stats.launches);
    assert(!linfer_cuda_close(&c) && !linfer_cuda_open(&c, grouped));
    routes[0] = 2;
    assert(GROUP(pair) == EINVAL && !c.stats.uploads);
    routes[0] = 1; routes[1] = tokens;
    assert(GROUP(pair) == EINVAL && !c.stats.launches);
    routes[1] = tokens-1;
    assert(!GROUP(pair) && !GROUP(NULL));
    const uint8_t *ref = input+bytes+scratch-out;
    assert(!memcmp(result, ref+(tokens-1)*rows*4, rows*4));
    for (unsigned i=0; i<rows; ++i) assert(result[rows+i] == 0.f);
    assert(!memcmp(result+2*rows, ref, rows*4));
    assert(c.stats.grouped_completed == 2 && c.stats.grouped_launches == 2 &&
           c.stats.routed_rows == 6 && c.stats.hits == 1 && c.stats.uploads == 1);
    fault = 5;
    assert(GROUP(NULL) == EIO && c.stats.grouped_launches == 3 && c.stats.grouped_completed == 2);
    assert(!linfer_cuda_close(&c) && !active && !slab);
    free(pair); free(result);
    free(input); free(output);
    return 0;
}
