/* Exercise the actual paged worker with O_DIRECT and a forced concurrent miss. */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#ifdef NDEBUG
#error This fixture requires assertions
#endif
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static unsigned reads, fail_at, pause_at;
static pthread_barrier_t barrier;

static ssize_t test_pread(int fd, void *dst, size_t count, off_t off) {
    unsigned i = __atomic_add_fetch(&reads, 1, __ATOMIC_RELAXED);
    if (i == pause_at) {
        pthread_barrier_wait(&barrier);
        pthread_barrier_wait(&barrier);
    }
    if (i == fail_at) { errno = EIO; return -1; }
    return pread(fd, dst, count, off);
}

#define pread test_pread
#include "../c/linfer_host_shim.c"
#undef pread

enum { GU = 851968, DN = 425984, PAIRS = 4, BYTES = (GU + DN) * PAIRS };
static LinferBank *owner = &g_banks[0], *other = &g_banks[1];
static uint64_t id = 65537;
static uint8_t *weights;

static int configure(uint64_t budget, uint64_t gu, uint64_t dn, uint64_t *used) {
    assert(bank_acquire(id) == owner);
    pthread_mutex_lock(&g_bank_mu);
    int rc = cache_set_locked(owner, budget, gu, dn, used);
    pthread_mutex_unlock(&g_bank_mu);
    bank_release(owner);
    return rc;
}

/* Compare every successful run with the corresponding fully resident projection. */
static void run(const LinferBank *down, unsigned gu, unsigned dn, int error) {
    uint32_t ids[] = {0}, offsets[] = {0, 1}, hits[] = {0};
    int8_t x[2048];
    float scale[32], bias[32], expected[2048], actual[2048];
    memset(x, 1, sizeof x);
    for (int i = 0; i < 32; ++i) { scale[i] = 1.f / 64; bias[i] = -4.f; }
    LinferBank resident = { .ptr = weights, .byte_len = BYTES };
    MoeRoutedCtx c = {
        .b_gu = &resident, .b_dn = &resident, .gu_off = GU * gu, .dn_off = PAIRS * GU + DN * dn,
        .gu_one = GU, .dn_one = DN, .fmt_tag = 1, .cdsp_fmt = 2, .bits = 3, .gb = 24, .pb = 1536,
        .tst = 1664, .do_fwht = 1, .h_dim = 2048, .ei = 512, .num_active = 1, .offset = -4.f,
        .active_eids = ids, .hit_off = offsets, .hit_m = hits,
        .xq_in = x, .xs_in = scale, .bias_in = bias, .hit_dn_out = expected
    };
    moe_routed_par(&c, 0, 1);
    assert(!c.err_rc && isfinite(expected[0]) && expected[0] != 0.f);
    c.b_gu = bank_acquire(id);
    assert(c.b_gu == owner);
    c.b_dn = down == other ? bank_acquire(((uint64_t)other->gen << 16) | 2) : down;
    assert(c.b_dn == down);
    c.hit_dn_out = actual;
    moe_routed_par(&c, 0, 1);
    assert(c.err_rc == error);
    if (!error) assert(!memcmp(expected, actual, sizeof actual));
    if (down == other) bank_release(other);
    bank_release(owner);
}

static void *concurrent_run(void *arg) {
    run(arg, 0, 0, 0);
    return NULL;
}

static void check_cache(void) {
    uint64_t used, page = (uint64_t)sysconf(_SC_PAGESIZE);
    uint64_t budget = (2 * (GU + DN) + LINFER_PAGE + page - 1) / page * page;
    assert(configure(UINT64_MAX, GU, DN, &used) == EINVAL);
    assert(configure(budget, 0, DN, &used) == EINVAL);
    assert(!configure(budget, GU, UINT64_MAX, &used) && !used && !owner->cache);
    assert(!configure(GU + DN, GU, DN, &used) && !used && !owner->cache);
    assert(!configure(budget + page - 1, GU, DN, &used) && used == budget);
    assert(configure(budget, GU, DN, &used) == EBUSY);
    ExpertCache *a = owner->cache;
    assert(a && a->stats[0] == 2 && a->stats[6] == budget);
    assert(a->payload >= sizeof *a + 2 * sizeof(ExpertSlot));
    assert(a->payload + 2 * a->stride <= budget && a->dn_start == GU);

    /* Freeze the first fill before its first read. Concurrent work must
       bypass without waiting, consuming stale bytes or replacing its slot. */
    pthread_t thread;
    assert(!pthread_barrier_init(&barrier, NULL, 2));
    pause_at = 1;
    assert(!pthread_create(&thread, NULL, concurrent_run, owner));
    pthread_barrier_wait(&barrier);
    assert(configure(0, 0, 0, &used) == EBUSY);
    run(owner, 0, 0, 0);
    assert(reads == 3 && a->stats[4] == 1);
    pthread_barrier_wait(&barrier);
    assert(!pthread_join(thread, NULL) && !pthread_barrier_destroy(&barrier));
    assert(reads == 4 && a->stats[2] == 1);
    run(owner, 1, 1, 0);
    run(owner, 0, 0, 0);
    assert(reads == 6 && a->stats[1] == 1);
    run(owner, 2, 2, 0); /* evicts 1 */
    run(owner, 0, 0, 0);
    assert(reads == 8 && a->stats[5] == 2 * (GU + DN));
    run(owner, 1, 1, 0);
    assert(reads == 10 && a->stats[3] == 2);
    fail_at = reads + 2;
    run(owner, 1, 2, EIO);
    run(owner, 1, 2, 0);
    assert(reads == 14 && a->stats[2] == 6 && a->stats[3] == 3);
    run(other, 1, 2, 0); /* same offsets, distinct down bank */
    other->gen++;
    run(other, 1, 2, 0);
    assert(reads == 18);
    pthread_mutex_lock(&g_bank_mu);
    assert(!cache_close_locked(other));
    pthread_mutex_unlock(&g_bank_mu);
    run(other, 1, 2, 0);
    assert(reads == 20 && a->stats[3] == 5);
    LinferBank resident = { .ptr = weights, .byte_len = BYTES };
    run(&resident, 1, 2, 0);
    assert(reads == 21 && a->stats[4] == 2);
    /* Wide batch (num_active * 2 > pairs) fills cold slots, serves hits, and bypasses occupied eviction. */
    MoeRoutedCtx wide = { .b_gu = owner, .b_dn = owner, .gu_one = GU, .dn_one = DN, .num_active = 2 };
    int hit = 1;
    ExpertSlot *ws = moe_cache_claim(&wide, 3 * GU, PAIRS * GU + 3 * DN, &hit);
    assert(ws && !hit);
    moe_cache_release(ws, 1);
    ws = moe_cache_claim(&wide, 3 * GU, PAIRS * GU + 3 * DN, &hit);
    assert(ws && hit == 1);
    moe_cache_release(ws, 1);
    assert(!moe_cache_claim(&wide, 2 * GU, PAIRS * GU + 2 * DN, &hit) && !hit);
    assert(a->stats[1] == 3 && a->stats[3] == 5 && a->stats[4] == 3);
    assert(!configure(0, 0, 0, &used) && !used && !owner->cache);
    assert(!configure(budget, GU - 1, DN, &used));
    run(owner, 0, 0, 0);
    assert(reads == 23 && owner->cache->stats[4] == 1);
    pthread_mutex_lock(&g_bank_mu);
    assert(!cache_close_locked(owner) && !owner->cache);
    pthread_mutex_unlock(&g_bank_mu);
    run(owner, 0, 0, 0);
    assert(reads == 25);
    printf("expert cache PASS page=%llu budget=%llu reads=%u\n",
           (unsigned long long)page, (unsigned long long)budget, reads);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    weights = moe_weight_scratch(BYTES);
    assert(weights);
    for (unsigned tile = 0; tile < BYTES; tile += 1664) {
        for (unsigned j = 0; j < 1536; ++j) weights[tile + j] = (uint8_t)(tile / 1664 + 13 * (tile / DN) + 19 * j);
        for (unsigned j = 1536; j < 1664; j += 2) {
            weights[tile + j] = 0;
            weights[tile + j + 1] = 0x24;
        }
    }
    int out = open(argv[1], O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(out >= 0 && pwrite(out, weights, BYTES, 0) == BYTES);
    assert(!fsync(out) && !close(out));
    int fd = open_uncached(argv[1], O_RDONLY);
    assert(fd >= 0 && (fcntl(fd, F_GETFL) & O_DIRECT));
    *owner = *other = (LinferBank){ .in_use = 1, .gen = 1, .paged = 1, .fd = fd,
                                    .byte_len = BYTES, .file_size = BYTES };
    pthread_once(&g_gemm_once, gemm_init_once);
    check_cache();
    assert(!close(fd));
    free(weights);
}
