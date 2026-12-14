#ifndef LINFER_CUDA_DRIVER_H
#define LINFER_CUDA_DRIVER_H
#ifdef LINFER_ENABLE_CUDA
// Optional LP64 Linux driver ABI. One zero-initialized session per model.
// Serialize all calls including cache lookup, invalidation and close externally.
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <linfer_cuda_ptx.h>

_Static_assert(sizeof(void *) == 8 && sizeof(float) == 4, "requires 64-bit pointers and float32");

typedef struct {
    uint64_t bank, offset, bytes, start;
} LinferCudaEntry;

typedef struct {
    void *lib, *ctx, *module, *kernel, *grouped;
    int (*cuInit)(unsigned);
    int (*cuDeviceGet)(int *, int);
    int (*cuCtxCreate_v2)(void **, unsigned, int);
    int (*cuCtxDestroy_v2)(void *);
    int (*cuCtxPushCurrent_v2)(void *);
    int (*cuCtxPopCurrent_v2)(void **);
    int (*cuModuleLoadData)(void **, const void *);
    int (*cuModuleGetFunction)(void **, void *, const char *);
    int (*cuMemAlloc_v2)(uint64_t *, size_t);
    int (*cuMemcpyHtoD_v2)(uint64_t, const void *, size_t);
    int (*cuMemcpyDtoH_v2)(void *, uint64_t, size_t);
    int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                          unsigned, unsigned, void *, void **, void **);
    int (*cuCtxSynchronize)(void);
    const char *error_op;
    int error_code;
    uint64_t base, capacity;
    unsigned count;
    LinferCudaEntry weights[2048];
    struct {
        uint64_t launches, completed, hits, uploads, weight_bytes, activation_bytes, output_bytes;
        uint64_t grouped_launches, grouped_completed, routed_rows;
    } stats;
} LinferCuda;

// A driver fault invalidates this session. Keep the first cause through cleanup.
static inline int linfer_cuda_error(LinferCuda *c, const char *op, int code) {
    if (!c->error_op) { c->error_op = op; c->error_code = code; }
    return EIO;
}

static inline int linfer_cuda_close(LinferCuda *c) {
    if (!c) return EINVAL;
    if (!c->lib) return 0;
    // Destroy the private context and all its resources, including the slab
    // and module, even after a failed launch or a partial initialization.
    if (c->ctx) {
        int rc = c->cuCtxDestroy_v2(c->ctx);
        if (rc) return linfer_cuda_error(c, "cuCtxDestroy_v2", rc);
    }
    c->ctx = c->module = c->kernel = c->grouped = NULL;
    c->count = 0;
    c->capacity = c->base = 0;
    int rc = dlclose(c->lib);
    c->lib = NULL;
    return rc ? linfer_cuda_error(c, "dlclose", rc) : 0;
}

static inline int linfer_cuda_open(LinferCuda *c, uint64_t budget) {
    if (!c || budget < 1228 || budget % 4) return EINVAL;
    if (c->lib) return EBUSY;
    memset(c, 0, sizeof(*c));
    c->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!c->lib) { c->error_op = "dlopen libcuda.so.1"; return ENODEV; }
#define LINFER_CU_LOAD(name) do { \
    c->name = dlsym(c->lib, #name); \
    if (!c->name) { c->error_op = #name; linfer_cuda_close(c); return ENOSYS; } \
} while (0)
    LINFER_CU_LOAD(cuInit);
    LINFER_CU_LOAD(cuDeviceGet);
    LINFER_CU_LOAD(cuCtxCreate_v2);
    LINFER_CU_LOAD(cuCtxDestroy_v2);
    LINFER_CU_LOAD(cuCtxPushCurrent_v2);
    LINFER_CU_LOAD(cuCtxPopCurrent_v2);
    LINFER_CU_LOAD(cuModuleLoadData);
    LINFER_CU_LOAD(cuModuleGetFunction);
    LINFER_CU_LOAD(cuMemAlloc_v2);
    LINFER_CU_LOAD(cuMemcpyHtoD_v2);
    LINFER_CU_LOAD(cuMemcpyDtoH_v2);
    LINFER_CU_LOAD(cuLaunchKernel);
    LINFER_CU_LOAD(cuCtxSynchronize);
#undef LINFER_CU_LOAD
    int device;
    void *popped;
#define LINFER_CU_INIT(name, ...) do { \
    int rc = c->name(__VA_ARGS__); \
    if (rc) { linfer_cuda_error(c, #name, rc); linfer_cuda_close(c); return EIO; } \
} while (0)
    LINFER_CU_INIT(cuInit, 0);
    LINFER_CU_INIT(cuDeviceGet, &device, 0);
    LINFER_CU_INIT(cuCtxCreate_v2, &c->ctx, 0, device);
    LINFER_CU_INIT(cuModuleLoadData, &c->module, linfer_cuda_ptx);
    LINFER_CU_INIT(cuModuleGetFunction, &c->kernel, c->module, "linfer_projection");
    LINFER_CU_INIT(cuMemAlloc_v2, &c->base, budget);
    LINFER_CU_INIT(cuCtxPopCurrent_v2, &popped);
#undef LINFER_CU_INIT
    c->capacity = budget;
    return 0;
}

// A larger batch reserves more scratch at the high end of the slab. Only
// weight entries wholly below the scratch boundary can be reused.
static inline uint64_t linfer_cuda_limit(const LinferCuda *c, unsigned rows,
                                          unsigned groups, unsigned tokens) {
    if (!c || c->error_op || !rows || rows > 300000 || !groups || groups > 1024 ||
        !tokens || tokens > 4096) return 0;
    uint64_t scratch = (uint64_t)tokens * (72 * groups + 4 * rows);
    return scratch < c->capacity ? c->capacity - scratch : 0;
}

static inline int linfer_cuda_find(const LinferCuda *c, uint64_t bank, uint64_t off,
                                  uint64_t bytes, uint64_t limit) {
    if (!bank || !bytes || bytes > limit) return 0;
    for (unsigned i = 0; i < c->count; ++i) {
        const LinferCudaEntry *e = c->weights + i;
        if (e->bank == bank && e->offset == off && e->bytes == bytes && e->start <= limit - bytes)
            return (int)i + 1;
    }
    return 0;
}

static inline int linfer_cuda_cached(const LinferCuda *c, uint64_t bank, uint64_t off,
                                    uint64_t bytes, unsigned rows, unsigned groups, unsigned tokens) {
    return linfer_cuda_find(c, bank, off, bytes, linfer_cuda_limit(c, rows, groups, tokens));
}

static inline void linfer_cuda_invalidate(LinferCuda *c, uint64_t bank) {
    for (unsigned i = 0; i < c->count; ++i)
        if (c->weights[i].bank == bank) c->weights[i].bank = 0;
    while (c->count && !c->weights[c->count-1].bank) --c->count;
}

static inline int linfer_cuda_apply(LinferCuda *c, uint64_t bank, uint64_t off,
        const uint8_t *w, uint64_t bytes, const int8_t *xq, const float *xs,
        const float *bias, float *y, unsigned bits, unsigned rows, unsigned groups, unsigned tokens,
        const uint32_t *routes, unsigned experts, unsigned hits) {
    if (!c || !bank || !xq || !xs || !bias || !y || !rows || rows > 300000 ||
        !groups || groups > 1024 || !tokens || tokens > 4096 ||
        !hits || hits > 4096 || !experts || experts > 1024 ||
        (routes ? rows > 65536 : (hits != tokens || experts != 1)) ||
        (bits != 2 && bits != 3 && bits != 4 && bits != 8) ||
        off > UINT64_MAX - bytes) return EINVAL;
    uint64_t pitch = (uint64_t)((rows + 63) / 64) * groups * (512 * bits + 128);
    if (bytes != pitch * experts) return EINVAL;
    if (routes) {
        for (unsigned i = 0; i < hits; ++i)
            if (routes[2*i] >= experts || routes[2*i+1] >= tokens) return EINVAL;
    }
    if (!c->ctx || c->error_op) return EIO;
    uint64_t route_bytes = routes ? 8ull * hits : 0;
    uint64_t out_bytes = (uint64_t)hits * rows * 4;
    uint64_t scratch = 72ull * groups * tokens + route_bytes + out_bytes;
    if (scratch >= c->capacity || bytes > c->capacity - scratch) return ENOSPC;
    uint64_t limit = c->capacity - scratch;
    int hit = linfer_cuda_find(c, bank, off, bytes, limit);
    if (!hit && !w) return ENOENT;
    int rc = c->cuCtxPushCurrent_v2(c->ctx);
    if (rc) return linfer_cuda_error(c, "cuCtxPushCurrent_v2", rc);
    // Evict the tail before scratch grows or another weight is admitted.
    uint64_t end = hit ? limit : limit - bytes;
    while (c->count) {
        LinferCudaEntry *last = c->weights + c->count - 1;
        if ((hit || c->count < sizeof(c->weights)/sizeof(*last)) &&
            last->bank && last->start + last->bytes <= end) break;
        --c->count;
    }
    uint64_t dw, dx = c->base + limit, n = (uint64_t)groups * tokens;
    uint64_t ds = dx + 64*n, db = ds + 4*n, dy = db + 4*n;
    uint64_t dr = dy + out_bytes;
    void *params[] = {&dw, &dx, &ds, &db, &dy, &bits, &rows, &groups, &tokens};
    void *popped;
#define LINFER_CU_CALL(name, ...) do { \
    rc = c->name(__VA_ARGS__); \
    if (rc) { linfer_cuda_error(c, #name, rc); goto finish; } \
} while (0)
    if (hit) {
        dw = c->base + c->weights[hit-1].start;
        ++c->stats.hits;
    } else {
        const LinferCudaEntry *last = c->count ? c->weights + c->count - 1 : NULL;
        uint64_t start = last ? last->start + last->bytes : 0;
        dw = c->base + start;
        LINFER_CU_CALL(cuMemcpyHtoD_v2, dw, w, bytes);
        c->weights[c->count++] = (LinferCudaEntry){bank, off, bytes, start};
        ++c->stats.uploads;
        c->stats.weight_bytes += bytes;
    }
    LINFER_CU_CALL(cuMemcpyHtoD_v2, dx, xq, 64*n);
    c->stats.activation_bytes += 64*n;
    LINFER_CU_CALL(cuMemcpyHtoD_v2, ds, xs, 4*n);
    c->stats.activation_bytes += 4*n;
    LINFER_CU_CALL(cuMemcpyHtoD_v2, db, bias, 4*n);
    c->stats.activation_bytes += 4*n;
    if (routes) {
        if (!c->grouped)
            LINFER_CU_CALL(cuModuleGetFunction, &c->grouped, c->module, "linfer_grouped_projection");
        LINFER_CU_CALL(cuMemcpyHtoD_v2, dr, routes, route_bytes);
        c->stats.activation_bytes += route_bytes;
        void *batch[] = {&dw, &dx, &ds, &db, &dy, &dr, &bits, &rows, &groups, &tokens,
                         &experts, &hits, &pitch, &bytes};
        LINFER_CU_CALL(cuLaunchKernel, c->grouped, (rows + 3)/4, hits, 1, 128, 1, 1, 0, NULL, batch, NULL);
        ++c->stats.grouped_launches;
    } else {
        LINFER_CU_CALL(cuLaunchKernel, c->kernel, (rows + 3)/4, tokens, 1, 128, 1, 1, 0, NULL, params, NULL);
    }
    ++c->stats.launches;
    LINFER_CU_CALL(cuCtxSynchronize);
    LINFER_CU_CALL(cuMemcpyDtoH_v2, y, dy, out_bytes);
    c->stats.output_bytes += out_bytes;
    if (routes) {
        ++c->stats.grouped_completed;
        c->stats.routed_rows += hits;
    }
    ++c->stats.completed;
#undef LINFER_CU_CALL
finish:
    rc = c->cuCtxPopCurrent_v2(&popped);
    if (rc) linfer_cuda_error(c, "cuCtxPopCurrent_v2", rc);
    return c->error_op ? EIO : 0;
}

static inline int linfer_cuda_project(LinferCuda *c, uint64_t bank, uint64_t off,
        const uint8_t *w, uint64_t bytes, const int8_t *xq, const float *xs,
        const float *bias, float *y, unsigned bits, unsigned rows, unsigned groups, unsigned tokens) {
    return linfer_cuda_apply(c, bank, off, w, bytes, xq, xs, bias, y, bits, rows, groups, tokens,
                             NULL, 1, tokens);
}
#endif
#endif
