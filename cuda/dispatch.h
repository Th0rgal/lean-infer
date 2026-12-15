#ifndef LINFER_CUDA_DISPATCH_H
#define LINFER_CUDA_DISPATCH_H
#include "driver.h"

/* Process-local session for all open banks. Lock order: the bank table may
   acquire this mutex at close, but a GPU operation only holds a bank lease
   and drops this mutex before releasing that lease. */
static pthread_mutex_t cuda_mu = PTHREAD_MUTEX_INITIALIZER;
static LinferCuda gpu;

static int cuda_budget(const char *text, uint64_t *bytes) {
    uint64_t mib = 0;
    if (!text || !*text) return EINVAL;
    for (; *text; ++text) {
        if (*text < '0' || *text > '9') return EINVAL;
        unsigned digit = (unsigned)(*text - '0');
        if (mib > ((UINT64_MAX >> 20) - digit) / 10) return EOVERFLOW;
        mib = mib * 10 + digit;
    }
    if (!mib) return EINVAL;
    *bytes = mib << 20;
    return 0;
}

static int cuda_projection(const char *budget, LinferBank *bank, uint64_t id,
                           uint64_t off, uint64_t bytes, const int8_t *x,
                           const float *scales, const float *bias, float *y,
                           unsigned bits, unsigned rows, unsigned groups, unsigned tokens) {
    uint64_t cap;
    int rc = cuda_budget(budget, &cap);
    if (rc) return rc;
    uint8_t *tmp = NULL;
    const uint8_t *weights = NULL;
    pthread_mutex_lock(&cuda_mu);
    if (!gpu.lib) rc = linfer_cuda_open(&gpu, cap);
    if (!rc && (gpu.capacity != cap || gpu.error_op)) rc = EIO;
    if (!rc && bytes > linfer_cuda_limit(&gpu, rows, groups, tokens)) rc = ENOSPC;
    if (!rc && !linfer_cuda_cached(&gpu, id, off, bytes, rows, groups, tokens)) {
        if (bank->paged) {
            tmp = malloc((size_t)bytes);
            rc = tmp ? odirect_read_span(bank->fd, bank->file_off + off, bank->file_size, tmp, bytes) : ENOMEM;
            weights = tmp;
        } else weights = bank->ptr + off;
    }
    if (!rc) rc = linfer_cuda_project(&gpu, id, off, weights, bytes, x, scales, bias, y,
                                      bits, rows, groups, tokens);
    if (rc && gpu.error_op)
        fprintf(stderr, "[linfer-cuda] %s failed (%d)\n", gpu.error_op, gpu.error_code);
    pthread_mutex_unlock(&cuda_mu);
    free(tmp);
    return rc;
}

/* Called with g_bank_mu held after all users of this bank have drained. */
static int cuda_drop_bank(uint64_t id, const LinferBank *bank) {
    int last = 1, rc = 0;
    for (unsigned i = 0; i < LINFER_MAX_BANKS; ++i)
        if (&g_banks[i] != bank && g_banks[i].in_use) last = 0;
    pthread_mutex_lock(&cuda_mu);
    linfer_cuda_invalidate(&gpu, id);
    if (last && gpu.lib) {
        rc = linfer_cuda_close(&gpu);
        fprintf(stderr, "[linfer-cuda] launches=%llu completed=%llu hits=%llu uploads=%llu "
                        "weight_bytes=%llu activation_bytes=%llu output_bytes=%llu "
                        "grouped_launches=%llu grouped_completed=%llu routed_rows=%llu close_rc=%d\n",
                (unsigned long long)gpu.stats.launches, (unsigned long long)gpu.stats.completed,
                (unsigned long long)gpu.stats.hits, (unsigned long long)gpu.stats.uploads,
                (unsigned long long)gpu.stats.weight_bytes, (unsigned long long)gpu.stats.activation_bytes,
                (unsigned long long)gpu.stats.output_bytes, (unsigned long long)gpu.stats.grouped_launches,
                (unsigned long long)gpu.stats.grouped_completed, (unsigned long long)gpu.stats.routed_rows, rc);
    }
    pthread_mutex_unlock(&cuda_mu);
    return rc;
}
#endif
