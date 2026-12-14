/* Test-only Linux harness. Intercept reads at the shim boundary to check the
   actual destination and inject one short read, EOF or error at a time. */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#ifdef NDEBUG
#error This fixture requires assertions
#endif
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static unsigned reads, aligned_allocations;
static uintptr_t first_dst;
static enum { NORMAL, INTERRUPT, SHORT_PAGE, SHORT_BYTE, EARLY_EOF, ERROR } fault;

static ssize_t test_pread(int fd, void *dst, size_t count, off_t off) {
    if (++reads == 1) first_dst = (uintptr_t)dst;
    int mode = fault;
    fault = NORMAL;
    if (mode == INTERRUPT) { errno = EINTR; return -1; }
    if (mode == ERROR) { errno = EIO; return -1; }
    if (mode == EARLY_EOF) return 0;
    if (mode == SHORT_PAGE) count = 4096;
    ssize_t n = pread(fd, dst, count, off);
    if (mode == SHORT_BYTE && n > 0) {
        memset((char *)dst + 1, 0x5a, (size_t)n - 1);
        return 1;
    }
    return n;
}

static int test_memalign(void **ptr, size_t alignment, size_t size) {
    ++aligned_allocations;
    return posix_memalign(ptr, alignment, size);
}

#define pread test_pread
#define posix_memalign test_memalign
#include "../c/linfer_host_shim.c"
#undef posix_memalign
#undef pread

enum { GU = 851968, DN = 425984, PAIRS = 4, BYTES = (GU + DN) * PAIRS };

static void check_reads(LinferBank bank) {
    uint8_t *dst = moe_weight_scratch(BYTES);
    assert(dst && (uintptr_t)dst % LINFER_PAGE == 0);
    for (int mode = NORMAL; mode <= ERROR; ++mode) {
        reads = aligned_allocations = 0;
        fault = mode;
        int rc = moe_read_expert(&bank, GU, dst, GU);
        assert(first_dst == (uintptr_t)dst);
        assert(aligned_allocations == (mode == SHORT_BYTE));
        if (mode == EARLY_EOF || mode == ERROR) {
            assert(rc == EIO && reads == 1);
        } else {
            assert(!rc && reads == (mode == NORMAL ? 1u : 2u));
            assert(!memcmp(dst, bank.ptr + GU, GU));
        }
    }
    reads = aligned_allocations = 0;
    assert(!moe_read_expert(&bank, 0, dst, BYTES));
    assert(!memcmp(dst, bank.ptr, BYTES) && !aligned_allocations && reads == 2);
    for (unsigned i = 0; i < 3; ++i) {
        unsigned off = (i == 0), shift = (i == 1), len = GU - (i == 2);
        memset(dst, 0x5a, BYTES);
        reads = aligned_allocations = 0;
        assert(!moe_read_expert(&bank, off, dst + shift, len));
        assert(aligned_allocations == 1 && first_dst != (uintptr_t)(dst + shift));
        assert(!memcmp(dst + shift, bank.ptr + off, len));
        assert((!shift || dst[0] == 0x5a) && dst[shift + len] == 0x5a);
    }
    reads = 0;
    assert(moe_read_expert(&bank, BYTES - GU + 1, dst, GU) == EIO);
    assert(moe_read_expert(&bank, UINT64_MAX, dst, GU) == EIO);
    bank.file_size--;
    assert(moe_read_expert(&bank, 0, dst, GU) == EIO);
    bank.file_size = UINT64_MAX;
    assert(moe_read_expert(&bank, 0, dst, GU) == EOVERFLOW);
    assert(reads == 0);
    free(dst);
}

static void check_worker(LinferBank bank) {
    uint32_t ids[] = {1, 0}, offsets[] = {0, 1, 2}, hits[] = {0, 0};
    int8_t x[2048];
    float scale[32], bias[32], expected[4096], actual[4096];
    memset(x, 1, sizeof x);
    for (int i = 0; i < 32; ++i) { scale[i] = 1.f / 64; bias[i] = -4.f; }
    MoeRoutedCtx c = {
        .b_gu = &bank, .b_dn = &bank, .dn_off = PAIRS * GU, .gu_one = GU, .dn_one = DN,
        .fmt_tag = 1, .cdsp_fmt = 2, .bits = 3, .gb = 24, .pb = 1536, .tst = 1664,
        .do_fwht = 1, .h_dim = 2048, .ei = 512, .num_active = 2, .offset = -4.f,
        .active_eids = ids, .hit_off = offsets, .hit_m = hits,
        .xq_in = x, .xs_in = scale, .bias_in = bias, .hit_dn_out = expected
    };
    pthread_once(&g_gemm_once, gemm_init_once);
    bank.paged = 0;
    moe_routed_par(&c, 0, 1);
    assert(!c.err_rc && isfinite(expected[0]) && expected[0] != 0.f);
    bank.paged = 1;
    bank.ptr = NULL;
    c.hit_dn_out = actual;
    reads = aligned_allocations = 0;
    moe_routed_par(&c, 0, 1);
    assert(!c.err_rc && reads == 4 && aligned_allocations == 2);
    assert(!memcmp(expected, actual, sizeof actual));
    fault = EARLY_EOF;
    reads = 0;
    moe_routed_par(&c, 0, 1);
    assert(c.err_rc == EIO && reads == 1);
}

static uint64_t nanos(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void bench(const LinferBank *bank) {
    /* Same four experts, per-worker allocation and read order. No GEMM. */
    for (unsigned round = 0; round < 12; ++round) {
        for (unsigned i = 0; i < 2; ++i) {
            unsigned fast = i ^ (round & 1);
            reads = aligned_allocations = 0;
            uint64_t start = nanos();
            uint8_t *gu = fast ? moe_weight_scratch(GU) : malloc(GU);
            uint8_t *dn = fast ? moe_weight_scratch(DN) : malloc(DN);
            assert(gu && dn);
            for (unsigned e = 0; e < PAIRS; ++e) {
                unsigned a = e * GU, b = PAIRS * GU + e * DN;
                if (fast) {
                    assert(!moe_read_expert(bank, a, gu, GU));
                    assert(!moe_read_expert(bank, b, dn, DN));
                } else {
                    assert(!odirect_read_span(bank->fd, bank->file_off + a, bank->file_size, gu, GU));
                    assert(!odirect_read_span(bank->fd, bank->file_off + b, bank->file_size, dn, DN));
                }
            }
            uint64_t ns = nanos() - start;
            assert(!memcmp(gu, bank->ptr + (PAIRS - 1) * GU, GU));
            assert(!memcmp(dn, bank->ptr + BYTES - DN, DN));
            free(gu);
            free(dn);
            printf("round=%u mode=%s bytes=%u reads=%u aligned_allocs=%u ns=%llu\n",
                   round, fast ? "direct" : "bounce", BYTES, reads, aligned_allocations,
                   (unsigned long long)ns);
        }
    }
}

int main(int argc, char **argv) {
    assert(argc == 2 || (argc == 3 && !strcmp(argv[2], "--bench")));
    uint8_t *data = moe_weight_scratch(BYTES);
    assert(data && (uintptr_t)data % LINFER_PAGE == 0);
    for (unsigned tile = 0; tile < BYTES; tile += 1664) {
        for (unsigned j = 0; j < 1536; ++j) data[tile + j] = (uint8_t)(tile / 1664 + 19 * j);
        for (unsigned j = 1536; j < 1664; j += 2) {
            data[tile + j] = 0;
            data[tile + j + 1] = 0x24;
        }
    }
    int out = open(argv[1], O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(out >= 0);
    assert(pwrite(out, data, BYTES, LINFER_PAGE) == BYTES);
    assert(!fsync(out) && !close(out));
    int fd = open_uncached(argv[1], O_RDONLY);
    if (fd < 0) { perror("open O_DIRECT"); return 1; }
    int flags = fcntl(fd, F_GETFL);
    assert(flags >= 0 && (flags & O_DIRECT));
    LinferBank bank = { .fd = fd, .ptr = data, .file_off = LINFER_PAGE,
                        .byte_len = BYTES, .file_size = BYTES + LINFER_PAGE, .paged = 1 };
    check_reads(bank);
    check_worker(bank);
    if (argc == 3) bench(&bank);
    assert(!truncate(argv[1], LINFER_PAGE));
    reads = aligned_allocations = 0;
    assert(moe_read_expert(&bank, 0, data, GU) == EIO);
    assert(reads == 1 && first_dst == (uintptr_t)data && aligned_allocations == 0);
    free(data);
    assert(!close(fd));
    puts("paged expert read PASS");
}
