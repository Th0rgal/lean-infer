/* Offline replay through the real scalar skeleton. No FastRPC or QuRT. */
#ifdef NDEBUG
#error Assertions required
#endif
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../c/linfer_cdsp_skel.c"

#ifdef __HEXAGON_ARCH__
#error Host fixture only
#endif

/* Method 0 invokes the Lean-emitted graphs. It is outside this host test. */
int32_t linfer_cdsp_moe_pingpong(void *a, void *b, void *c, void *d) {
    (void)a; (void)b; (void)c; (void)d; abort();
}
int32_t linfer_cdsp_deltanet_chunk(void *a, void *b, void *c) {
    (void)a; (void)b; (void)c; abort();
}
int32_t linfer_cdsp_qsa_block4_flash(void *a, void *b, void *c, void *d, void *e) {
    (void)a; (void)b; (void)c; (void)d; (void)e; abort();
}

static int enable_scratch, leased, acquisitions;
static _Alignas(128) unsigned char scratch[8 << 20];
void *HAP_request_VTCM(unsigned size, unsigned single) {
    assert(!leased && size == sizeof scratch && single == 1);
    if (!enable_scratch) return NULL;
    acquisitions++;
    leased = 1;
    return scratch;
}
int HAP_release_VTCM(void *p) {
    assert(leased && p == scratch);
    leased = 0;
    return 0;
}

enum { M = 9, N = 128, K = 128, W = 128, X = 17408,
       Y = X + M * K * 4 + 128, LEN = Y + M * N * 4 + 128 };
static unsigned char *arena, before[LEN];
static float expected[M * N];
static const unsigned bits[] = {8, 4, 3, 2};

/* Integer-valued transformed blocks with exact activation scales 1 and 2.
   The final zero token also exercises the tail after an eight-token tile. */
static int quant(int m, int k) {
    if (m == M - 1) return 0;
    if (!(k % 64)) return m % 2 ? -127 : 127;
    return (73 * k + m * 89 + k * k) % 253 - 126;
}

static unsigned code(int r, int k, int fmt) {
    return (17 * r + 31 * k + r * k + k / 7 + r / 5) & ((1u << bits[fmt]) - 1u);
}

static size_t prepare(int fmt, int had) {
    int width = bits[fmt], tile = 512 * width + 128;
    float zero = fmt == 3 ? 1.5f : (float)(1 << (width - 1));
    float *x = (float *)(arena + X);
    memset(arena, 0x5a, LEN);
    memset(arena + W, 0, 4 * tile);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            /* Explicit Walsh matrix, independent of the butterfly implementation. */
            float v = quant(m, k);
            if (had) {
                int sum = 0;
                for (int j = 0; j < 64; ++j)
                    sum += (__builtin_parity(k & j) ? -1 : 1) * quant(m, (k / 64) * 64 + j);
                v = sum / 8.f;
            }
            x[m * K + k] = v * (1 + k / 64);
        }
    }
    for (int r = 0; r < N; ++r) {
        for (int k = 0; k < K; ++k) {
            unsigned char *t = arena + W + (r / 64 * 2 + k / 64) * tile;
            unsigned char *g = t + r % 64 * width * 8;
            unsigned value = code(r, k, fmt);
            if (width == 4) g[(k % 64) / 2] |= value << (4 * (k % 2));
            else for (int bit = 0; bit < width; ++bit)
                g[8 * bit + (k % 64) / 8] |= ((value >> bit) & 1u) << (k % 8);
            /* Binary16 1/2 or 1/4. */
            t[tile - 128 + r % 64 * 2 + 1] = r % 2 ? 0x38 : 0x34;
        }
        for (int m = 0; m < M; ++m) {
            double dot = 0;
            for (int k = 0; k < K; ++k)
                dot += (code(r, k, fmt) - zero) * quant(m, k) * (1 + k / 64);
            expected[m * N + r] = (float)(dot * (r % 2 ? .5 : .25));
        }
    }
    return 4 * tile;
}

static void check_output(int tokens, int multiplier) {
    const float *out = (const float *)(arena + Y);
    for (int i = 0; i < tokens * N; ++i) assert(out[i] == expected[i] * multiplier);
    size_t end = Y + tokens * N * sizeof(float);
    assert(!memcmp(arena, before, Y) && !memcmp(arena + end, before + end, LEN - end));
}

static int invoke(DoorbellState *db, size_t control_len) {
    remote_arg a[4] = {{.buf = {db, control_len}}, {.buf = {arena, LEN}},
                       {.buf = {db, control_len}}, {.buf = {arena + Y, M * N * 4}}};
    int rc = linfer_cdsp_skel_handle_invoke(0, 0x02020200, a);
    assert(!leased);
    return rc;
}

static void post(DoorbellState *db, int status, int tokens, int multiplier) {
    memcpy(before, arena, LEN);
    uint32_t seq = db->done_seq + 1;
    db->rc = 42;
    __atomic_store_n(&db->seq, seq, __ATOMIC_RELEASE);
    assert(!invoke(db, sizeof *db));
    assert(__atomic_load_n(&db->done_seq, __ATOMIC_ACQUIRE) == seq);
    assert(db->seq == seq && db->rc == (uint32_t)status);
    if (tokens) check_output(tokens, multiplier);
    else assert(!memcmp(before, arena, LEN));
}

static DoorbellState control(int fmt, int had) {
    return (DoorbellState){.magic = 0x4c494e46, .cmd = 2, .fmt = fmt, .rows = N,
                           .cols = K, .had_block = had, .w_off = W, .x_off = X,
                           .y_off = Y, .pad = {M, 0}};
}

static void check_methods(int fmt, int had) {
    size_t weight_bytes = prepare(fmt, had);
    uint32_t meta[] = {fmt, N, K, had};
    uint64_t ticks = 1;
    remote_arg a[5] = {{.buf = {meta, sizeof meta}}, {.buf = {arena + W, weight_bytes}},
                       {.buf = {arena + X, K * 4}}, {.buf = {arena + Y, N * 4}},
                       {.buf = {&ticks, sizeof ticks}}};
    memcpy(before, arena, LEN);
    assert(!linfer_cdsp_skel_invoke(0x01030200, a) && !ticks && !leased);
    check_output(1, 1);
    memset(arena + Y, 0x5a, N * 4);
    memcpy(before, arena, LEN);
    for (int i = 0; i < 5; ++i) {
        a[i].buf.nLen--;
        assert(linfer_cdsp_skel_invoke(0x01030200, a) == (i == 0 || i == 4 ? -5 : -3));
        assert(!leased && !memcmp(before, arena, LEN));
        a[i].buf.nLen++;
    }
    DoorbellState db = control(fmt, had);
    memset(arena + Y, 0, M * N * 4);
    post(&db, 0, M, 1);
    db.pad[1] = 1;
    post(&db, 0, M, 2);
    db.cmd = 1;
    post(&db, 0, 1, 1);
    db.cmd = UINT32_MAX;
    post(&db, 0, 0, 0);
}

static void check_recovery(void) {
    prepare(2, 64);
    DoorbellState db = control(2, 64);
    db.seq = 1;
    memcpy(before, arena, LEN);
    assert(invoke(&db, sizeof db - 1) == -8 && !db.done_seq);
    db.magic = 0;
    assert(invoke(&db, sizeof db) == -9 && !db.done_seq);
    assert(!memcmp(before, arena, LEN));
    db = control(2, 64);
    struct { uint32_t *field, value; int rc; } cases[] = {
        {&db.cmd, 9, -11}, {&db.pad[0], 0, -7}, {&db.pad[0], 4097, -7},
        {&db.rows, UINT32_MAX, -7}, {&db.cols, 63, -1}, {&db.fmt, 4, -1},
        {&db.had_block, 32, -6}, {&db.w_off, W + 1, -7}, {&db.x_off, X + 2, -7},
        {&db.y_off, LEN - M * N * 4 + 4, -7}, {&db.x_off, UINT32_MAX - 3, -7},
        {&db.w_off, LEN - 4, -3}
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
        uint32_t saved = *cases[i].field;
        *cases[i].field = cases[i].value;
        post(&db, cases[i].rc, 0, 0);
        *cases[i].field = saved;
    }
    post(&db, 0, M, 1);
    db.pad[1] = 1;
    memcpy(before, arena, LEN);
    uint32_t completed = db.done_seq;
    assert(!invoke(&db, sizeof db)); /* unchanged sequence polls to idle exit */
    assert(db.done_seq == completed && !memcmp(before, arena, LEN));
}

static void check_cmd3_moe(void) {
    /* H=64, E=64: gu is 128x64 (2 HQ4 tiles = 4352 B), dn is 64x64 (1 HQ4 tile = 2176 B). */
    enum { H3 = 64, E3 = 64, ST4 = 2176, GU0 = 128, DN0 = GU0 + 2 * ST4,
           GU1 = DN0 + ST4, DN1 = GU1 + 2 * ST4, DESC = 16384, X3 = DESC + 128 };
    memset(arena, 0x5a, LEN);
    for (unsigned off = GU0; off < DN1 + ST4; off += ST4) {
        memset(arena + off, off < GU1 ? 0x99 : 0xaa, 2048); /* +1 or +2 after -8 offset */
        for (int r = 0; r < 64; ++r) {
            arena[off + 2048 + 2 * r] = 0;
            arena[off + 2048 + 2 * r + 1] = 0x3c; /* scale = 1.0 */
        }
    }
    float *xin = (float *)(arena + X3);
    for (int i = 0; i < H3; ++i) xin[i] = 1.f;
    MoePairDesc *ds = (MoePairDesc *)(arena + DESC);
    ds[0] = (MoePairDesc){ GU0, DN0, 0, 0, 1, 0 };
    ds[1] = (MoePairDesc){ GU1, DN1, 0, 1, 1, 0 };
    DoorbellState db = { .magic = 0x4c494e46, .cmd = 3, .fmt = 1, .rows = H3, .cols = E3,
                         .had_block = 0, .w_off = DESC, .x_off = X3, .y_off = Y, .pad = {2, 2} };
    memcpy(before, arena, LEN);
    __atomic_store_n(&db.seq, 1u, __ATOMIC_RELEASE);
    assert(!invoke(&db, sizeof db) && db.done_seq == 1u && db.rc == 0u);
    size_t end = Y + 2 * H3 * sizeof(float);
    assert(!memcmp(arena, before, Y) && !memcmp(arena + end, before + end, LEN - end));
    const float *out = (const float *)(arena + Y);
    float g0 = 64.f, mid0 = (g0 / (1.f + expf(-g0))) * g0;
    float g1 = 128.f, mid1 = (g1 / (1.f + expf(-g1))) * g1;
    for (int i = 0; i < H3; ++i) {
        assert(fabsf(out[i] - 64.f * mid0) <= 1e-2f * 64.f * mid0);
        assert(fabsf(out[H3 + i] - 128.f * mid1) <= 1e-2f * 128.f * mid1);
    }
    /* Reject invalid cmd=3 descriptors with zero partial writes to arena. */
    memset(arena + Y, 0x5a, 2 * H3 * sizeof(float));
    db.pad[0] = 9; post(&db, -7, 0, 0); db.pad[0] = 2;
    db.y_off = X3; post(&db, -7, 0, 0); db.y_off = Y;
    ds[1].y_row = 2; post(&db, -7, 0, 0); ds[1].y_row = 1;
    ds[1].dn_off = LEN - 128; post(&db, -3, 0, 0); ds[1].dn_off = DN1;
}

static void check_router(void) {
    enum { B = 2, E = 256, R = 8 };
    float logits[B][E], weights[B][R];
    int32_t ids[B][R];
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < E; ++i) logits[b][i] = -9.f;
        logits[b][0] = NAN;
        for (int i = 0; i < R; ++i)
            logits[b][1 + b + i * 36] = 3.f - (float)(i / 2);
    }
    for (int flags = 0; flags < 4; ++flags) {
        assert(!linfer_hvx_moe_route_topk(logits, ids, weights, B, E, R, flags));
        for (int b = 0; b < B; ++b) {
            double total = 0, selected = 0, values[E];
            for (int i = 0; i < E; ++i) {
                double x = logits[b][i];
                values[i] = isnan(x) ? 0 : (flags & 2) ? 1 / (1 + exp(-x)) : exp(x);
                total += values[i];
            }
            for (int k = 0; k < R; ++k) {
                assert(ids[b][k] == 1 + b + k * 36);
                selected += values[ids[b][k]];
            }
            double divisor = flags & 1 ? selected : (flags & 2) ? 1 : total;
            for (int k = 0; k < R; ++k)
                assert(fabs(weights[b][k] - values[ids[b][k]] / divisor) < 1e-5);
        }
    }
    assert(linfer_hvx_moe_route_topk(logits, ids, weights, B, E, 0, 0) == -1);
    assert(linfer_hvx_moe_route_topk(logits, ids, weights, B, 7, R, 0) == -1);
}

/* Exact BF16 examples. One nonzero activation and a uniform HQ4 row allow
   every output and both accumulation passes to be checked without unpacking. */
static void check_leaves(void) {
    uint16_t x[64], w[64] = {0}, y[64], z[64], out[68] = {0};
    for (int i = 0; i < 64; ++i) x[i] = 0x3f80;
    linfer_hvx_rmsnorm_fwht(x, y, w, NULL, 1, 64, 1, 3);
    for (int i = 0; i < 64; ++i)
        assert(x[i] == 0x3f80 && y[i] == (i ? 0 : 0x4100)); /* 8, 0, ... */
    unsigned char tile[2176], bank[2176 + 16];
    memset(bank, 0x5a, sizeof bank);
    memset(bank + 8, 0x99, 2048);
    for (int i = 0; i < 64; ++i) {
        bank[2056 + i * 2] = 0;
        bank[2056 + i * 2 + 1] = 0x3c;
    }
    linfer_vtcm_dma_transfer(tile, bank, 8, sizeof tile, 0, 0, 0);
    assert(!memcmp(tile, bank + 8, sizeof tile));
    for (int pass = 0; pass < 2; ++pass) {
        linfer_hmx_gemm_qtile(y, tile, out, 1, 64, 64, 68, 1, pass);
        for (int i = 0; i < 64; ++i) assert(out[i] == (pass ? 0x4180 : 0x4100));
        for (int i = 64; i < 68; ++i) assert(!out[i]);
    }
    memset(bank + 8, 0, sizeof tile);
    linfer_vtcm_dma_transfer(tile, bank, 8, sizeof tile, 1, 0, 0);
    assert(!memcmp(tile, bank + 8, sizeof tile));
    for (int i = 0; i < 8; ++i) assert(bank[i] == 0x5a && bank[sizeof tile + 8 + i] == 0x5a);
    linfer_hvx_swiglu_fwht(x, x, z, NULL, 1, 64, 1);
    assert(z[0] == 0x40bb); /* nearest BF16 to 8 / (1 + exp(-1)) */
    for (int i = 1; i < 64; ++i) assert(!z[i]);
    float coeff[] = {0, 1, -1, .5f};
    uint16_t res[4][64] = {{0}};
    linfer_hvx_hc_weighted_accum(res, x, coeff, 1, 64, 4);
    for (int i = 0; i < 64; ++i)
        assert(res[0][i] == 0 && res[1][i] == 0x3f80 && res[2][i] == 0xbf80 && res[3][i] == 0x3f00);
}

static void check_recurrence(void) {
    /* D=1, q=k=decay=1, beta=1/2. Branch from state 1 instead of state 3. */
    uint16_t in[3][6] = {{0x3f80, 0x3f80, 0x4000, 0, 0x3f80, 0x3f00},
                         {0x3f80, 0x3f80, 0x40a0, 0, 0x3f80, 0x3f00},
                         {0x3f80, 0x3f80, 0x40e0, 0, 0x3f80, 0x3f00}};
    int32_t parents[] = {0, 0, 0};
    uint16_t state = 0, out[3] = {0};
    linfer_hmx_deltanet_chunk(&state, NULL, in, NULL, out, parents, 3, 1, 1, 1);
    assert(out[0] == 0x3f80 && out[1] == 0x4040 && out[2] == 0x4080 && state == 0x4080);
    parents[1] = 2;
    linfer_hmx_deltanet_chunk(&state, NULL, in, NULL, out, parents, 3, 1, 1, 1);
    assert(state == 0x4080 && out[0] == 0x3f80);
}

static void check_attention(void) {
    /* Zero queries give uniform probabilities, zero gate halves the output.
       Values are 2,4,6,8,10 across the first KV head, doubled for the second. */
    static uint16_t q[5][8192], kv[5][1024], cache[5][1024], out[5][4096];
    uint16_t values[] = {0x4000, 0x4080, 0x40c0, 0x4100, 0x4120};
    uint16_t means[] = {0x3f80, 0x3fc0, 0x4000, 0x4020, 0x4040};
    uint8_t mask[5][5] = {{0}};
    int32_t blocks[] = {0, 1};
    for (int b = 0; b < 5; ++b) {
        mask[b][b] = 1;
        for (int i = 0; i < 512; ++i)
            kv[b][512 + i] = values[b] + (i / 256) * 128;
    }
    for (int tree = 0; tree < 2; ++tree) {
        linfer_hvx_qsa_block4_flash(q, kv, cache, NULL, blocks, tree ? mask : NULL,
                                    NULL, out, 5, 0, 2);
        assert(!memcmp(kv, cache, sizeof kv));
        for (int b = 0; b < 5; ++b)
            for (int i = 0; i < 4096; ++i)
                assert(out[b][i] == (tree ? values[b] - 128 : means[b]) + (i / 2048) * 128);
    }
}

int main(void) {
    arena = malloc(LEN);
    assert(arena);
    for (enable_scratch = 0; enable_scratch <= 1; ++enable_scratch) {
        for (int fmt = 0; fmt < 4; ++fmt) {
            check_methods(fmt, 0);
            if (fmt) check_methods(fmt, 64);
        }
        check_recovery();
        check_cmd3_moe();
        assert(!leased && (!!acquisitions) == enable_scratch);
    }
    check_router();
    check_leaves();
    check_recurrence();
    check_attention();
    free(arena);
    puts("CDSP scalar replay PASS formats=4 GEMM_cases=14 tokens=9 direct_leaves=8");
}
