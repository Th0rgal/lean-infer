/* Exercise both paths of the exported MoE operation with real Lean arrays,
   O_DIRECT bank reads and the scalar skeleton behind a fake FastRPC provider. */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#ifdef NDEBUG
#error Assertions required
#endif
#include <assert.h>
#include <unistd.h>
static unsigned reads;
static ssize_t counted_read(int fd, void *p, size_t n, off_t off) {
    __atomic_fetch_add(&reads, 1u, __ATOMIC_RELAXED);
    return pread(fd, p, n, off);
}
#define pread counted_read
#include "../c/linfer_host_shim.c"
#undef pread

extern void lean_initialize_runtime_module(void);
extern int linfer_cdsp_skel_handle_invoke(uint64_t, uint32_t, cdsp_arg *);
int32_t linfer_cdsp_moe_pingpong(void *a, void *b, void *c, void *d) {
    (void)a; (void)b; (void)c; (void)d; abort();
}
int32_t linfer_cdsp_deltanet_chunk(void *a, void *b, void *c) {
    (void)a; (void)b; (void)c; abort();
}
int32_t linfer_cdsp_qsa_block4_flash(void *a, void *b, void *c, void *d, void *e) {
    (void)a; (void)b; (void)c; (void)d; (void)e; abort();
}

enum { H = 512, E = 256, M = 10, GU = 106496, DN = 53248, PREFIX = 4096,
       SIZE = PREFIX + 2 * (GU + DN), HANDLE = 42 };
static unsigned live, calls, widths[9], fail_at;
static int fail_alloc;

static void *fake_rpc_alloc(int heap, uint32_t flags, int bytes) {
    assert(heap == 25 && flags == 1 && bytes > BR_EXTRA);
    if (fail_alloc) return NULL;
    void *p;
    assert(!posix_memalign(&p, LINFER_PAGE, bytes));
    ++live;
    return p;
}
static void fake_rpc_free(void *p) {
    assert(live && p);
    live--;
    free(p);
}
static int fake_close(uint64_t h) {
    assert(h == HANDLE && !live);
    return 0;
}
static int fake_invoke(uint64_t h, uint32_t sc, cdsp_arg *a) {
    assert(h == HANDLE && sc == 0x02020200);
    DoorbellState *db = a[0].buf.pv;
    unsigned np = db->pad[0], ty = db->pad[1];
    assert(db->cmd == 3u && db->had_block == 64 && np >= 1 && np <= 8 && ty >= 1 && ty <= 8);
    if (db->fmt == 2) {
        assert(db->rows == H && db->cols == E);
    } else {
        assert(db->fmt == 3 && np == 2 && ty == 2);
        assert(db->rows == 2048 && db->cols == 512);
    }
    widths[ty]++;
    if (++calls == fail_at) return 0; /* transport success with missing completion */
    return linfer_cdsp_skel_handle_invoke(h, sc, a);
}

static uint64_t number(lean_obj_arg result) {
    assert(lean_io_result_is_ok(result));
    uint64_t n = lean_unbox_uint64(lean_io_result_get_value(result));
    lean_dec(result);
    return n;
}
static void status(lean_obj_arg result, int ok) {
    assert(lean_io_result_is_ok(result) == ok);
    lean_dec(result);
}

static lean_object *args[4];
static lean_obj_res route(uint64_t bank, uint64_t h) {
    return linfer_moe_routed(bank, PREFIX, bank, PREFIX + 2 * GU, 1, 64, M, H, 2, 1, E,
                             args[0], args[1], args[2], args[3], h);
}

static void compare(uint64_t bank, const float *expected) {
    unsigned start = calls;
    memset(widths, 0, sizeof widths);
    lean_object *result = route(bank, HANDLE);
    assert(lean_io_result_is_ok(result));
    lean_object *out = lean_io_result_get_value(result);
    assert(lean_sarray_size(out) == M * H * sizeof(float));
    const float *got = (const float *)lean_sarray_cptr(out);
    for (unsigned i = 0; i < M * H; ++i) {
        assert(isfinite(got[i]));
        assert(fabsf(got[i] - expected[i]) <= 1e-5f * (1.f + fabsf(expected[i])));
    }
    assert(calls - start == 2 && widths[8] == 1 && widths[2] == 1);
    lean_dec(result);
}

/* Full-width HQ2 singleton decode with two selected experts and a weighted
   combine in a single fused cmd=3 invoke, exercising parallel O_DIRECT prefetch. */
static void check_decode(lean_object *path, const char *name) {
    enum { gu = 589824, dn = 294912, bytes = 2 * (gu + dn) };
    uint8_t *w = calloc(1, bytes);
    assert(w);
    for (unsigned t = 0; t < bytes; t += 1152) {
        for (unsigned j = 0; j < 1024; ++j) w[t + j] = (uint8_t)(t / 1152 * 13 + j * 7 + j / 3);
        for (unsigned j = 1024; j < 1152; j += 2) w[t + j + 1] = 0x24;
    }
    int fd = open(name, O_WRONLY | O_TRUNC);
    assert(fd >= 0 && write(fd, w, bytes) == bytes && !fsync(fd) && !close(fd));
    free(w);
    uint64_t bank = number(linfer_bank_open(path, 0, bytes, 0, 1));
    size_t sizes[] = {2048, 2, 2048, 1};
    lean_object *a[4], *result[2];
    for (unsigned i = 0; i < 4; ++i) {
        size_t n = sizes[i] * sizeof(float);
        a[i] = lean_alloc_sarray(1, n, n);
        memset(lean_sarray_cptr(a[i]), 0, n);
    }
    float *x = (float *)lean_sarray_cptr(a[0]);
    for (unsigned i = 0; i < 2048; ++i) x[i] = ((int)(i % 7) - 3) / 8.f;
    ((float *)lean_sarray_cptr(a[1]))[1] = 0.5f;
    g_par_init = 0; /* enable real multi-threaded worker pool for parallel O_DIRECT prefetch */
    unsigned start = calls;
    for (unsigned i = 0; i < 2; ++i) {
        result[i] = linfer_moe_routed(bank, 0, bank, 2 * gu, 0, 64, 1, 2048, 2, 2, 512,
                                      a[0], a[1], a[2], a[3], i ? HANDLE : 0);
        assert(lean_io_result_is_ok(result[i]) && calls == start + i);
    }
    const float *ref = (const float *)lean_sarray_cptr(lean_io_result_get_value(result[0]));
    const float *got = (const float *)lean_sarray_cptr(lean_io_result_get_value(result[1]));
    assert(ref[0] != 0 && isfinite(ref[0]));
    for (int i = 0; i < 2048; ++i)
        assert(fabsf(got[i] - ref[i]) <= 1e-5f * (1.f + fabsf(ref[i])));
    for (int i = 0; i < 2; ++i) lean_dec(result[i]);
    for (int i = 0; i < 4; ++i) lean_dec(a[i]);
    status(linfer_bank_close(bank), 1);
    status(linfer_cdsp_close(HANDLE), 1);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    lean_initialize_runtime_module();
    g_par_init = 1; /* keep the comparison in one thread */
    g_cdsp = &live;
    g_rpcmem_alloc = fake_rpc_alloc;
    g_rpcmem_free = fake_rpc_free;
    g_invoke = fake_invoke;
    g_close = fake_close;
    uint8_t *weights = calloc(1, SIZE);
    assert(weights);
    for (size_t t = PREFIX; t < SIZE; t += 1664) {
        for (size_t i = 0; i < 1536; ++i)
            weights[t + i] = (uint8_t)(t / 1664 * 19 + i * 7 + i / 31);
        for (size_t i = 1536; i < 1664; i += 2)
            weights[t + i + 1] = 0x24; /* 1/64 */
    }
    int fd = open(argv[1], O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0 && write(fd, weights, SIZE) == SIZE && !fsync(fd) && !close(fd));
    free(weights);
    size_t lengths[] = {M * H, 2 * M, M * H, M};
    for (unsigned i = 0; i < 4; ++i) {
        size_t bytes = lengths[i] * sizeof(float);
        args[i] = lean_alloc_sarray(1, bytes, bytes);
        memset(lean_sarray_cptr(args[i]), 0, bytes);
    }
    float *x = (float *)lean_sarray_cptr(args[0]);
    float *logits = (float *)lean_sarray_cptr(args[1]);
    for (unsigned m = 0; m < M; ++m) {
        logits[2 * m + (m == 3)] = 1; /* noncontiguous 9+1 split */
        for (unsigned i = 0; i < H; ++i) x[m * H + i] = ((int)((i * 19 + m * 11) % 31) - 15) / 32.f;
    }
    lean_object *path = lean_mk_string(argv[1]);
    uint64_t bank = number(linfer_bank_open(path, 0, SIZE, 0, 0));
    lean_object *baseline = route(bank, 0);
    assert(!calls && lean_io_result_is_ok(baseline));
    const float *expected = (const float *)lean_sarray_cptr(lean_io_result_get_value(baseline));
    assert(isfinite(expected[0]) && expected[0] != 0 && expected[3 * H] != expected[0]);
    MoeRoutedCtx oversized = {.ei = MOE_RPC_DIM + 1};
    assert(moe_routed_cdsp(HANDLE, &oversized, x) == EINVAL && !moe_rpc.handle);
    compare(bank, expected);
    status(route(bank, HANDLE+1), 0);
    assert(!moe_rpc.failed && calls == 2);
    assert(live == 1 && moe_rpc.staged_bytes == 2 * (GU + DN));
    status(linfer_bank_close(bank), 1);

    bank = number(linfer_bank_open(path, 0, SIZE, HANDLE, 0));
    compare(bank, expected);
    assert(live == 2 && moe_rpc.staged_bytes == 2 * (GU + DN)); /* direct rpcmem */
    status(linfer_bank_close(bank), 1);

    bank = number(linfer_bank_open(path, 0, SIZE, 0, 1));
    reads = 0;
    compare(bank, expected);
    assert(reads == 4);
    assert(number(linfer_bank_cache_set(bank, 1 << 20, GU, DN)) > 0);
    compare(bank, expected);
    assert(reads == 8);
    compare(bank, expected);
    assert(reads == 8 && number(linfer_bank_cache_get(bank, 1)) == 2);
    assert(moe_rpc.pairs == 10 && moe_rpc.hits == 50 && live == 1);
    assert(moe_rpc.completed[0] == 15 && moe_rpc.completed[1] == 15);
    fail_at = calls + 2;
    status(route(bank, HANDLE), 0);
    assert(calls == fail_at && moe_rpc.failed == -EIO && moe_rpc.completed[1] == 16);
    status(route(bank, HANDLE), 0);
    assert(calls == fail_at); /* sticky failure, no hidden host retry */
#if defined(__GLIBC__) && defined(__linux__)
    g_close = bridge_close;
    maps[0] = (uint8_t *)x; /* simulate a caller-owned mapping */
    status(linfer_cdsp_close(HANDLE), 0);
    maps[0] = NULL;
    g_close = fake_close;
    assert(moe_rpc.failed == -EIO && moe_rpc.completed[1] == 16 && live == 1);
    status(route(bank, HANDLE), 0);
    assert(calls == fail_at);
#endif
    status(linfer_bank_close(bank), 1);
    status(linfer_cdsp_close(HANDLE), 1);

    bank = number(linfer_bank_open(path, 0, SIZE, 0, 1));
    fail_alloc = 1;
    status(route(bank, HANDLE), 0);
    assert(moe_rpc.failed == ENOMEM && calls == fail_at);
    status(linfer_cdsp_close(HANDLE), 1);
    fail_alloc = 0;
    compare(bank, expected);
    assert(!truncate(argv[1], PREFIX));
    unsigned count = calls;
    status(route(bank, HANDLE), 0);
    assert(calls == count && moe_rpc.failed == EIO);
    status(linfer_bank_close(bank), 1);
    status(linfer_cdsp_close(HANDLE), 1);
    check_decode(path, argv[1]);
    lean_dec(baseline);
    lean_dec(path);
    for (unsigned i = 0; i < 4; ++i) lean_dec(args[i]);
    puts("routed CDSP parity PASS mock=scalar HQ3_prefill_commands=2 warm_reads=0 HQ2_decode_commands=1");
}
