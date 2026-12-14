/* Single-threaded instrumentation for the real routed worker, resident weights. */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#ifdef NDEBUG
#error Assertions required
#endif
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <lean/lean.h>

enum { H = 2048, E = 576, M = 19, T = H / 64 };
struct Input {
    int8_t q[M * H];
    float scale[M * T], bias[M * T];
};
static struct Input input, snapshot;
static size_t allocs, releases, requested, gathered;
static int fail_alloc;

static void *tracked_malloc(size_t size) {
    allocs++;
    requested += size;
    return fail_alloc ? NULL : malloc(size);
}
static void tracked_free(void *ptr) {
    if (ptr) releases++;
    free(ptr);
}
static void *tracked_copy(void *dst, const void *src, size_t n) {
    if ((uintptr_t)src - (uintptr_t)&input < sizeof input) gathered += n;
    return memcpy(dst, src, n);
}

#define malloc(n) tracked_malloc(n)
#define free tracked_free
#define memcpy tracked_copy
#include "../c/linfer_host_shim.c"
#undef malloc
#undef free
#undef memcpy

/* Independent one-hit execution with copies and distinct work arrays. Use
   the same GEMMs so the comparison isolates gathering and buffer lifetimes. */
static void reference(const MoeRoutedCtx *c, uint32_t eid, uint32_t m, float *out) {
    int8_t q[H], mid_q[E];
    float scale[T], bias[T], gu[2 * E], mid[E], work[E], ms[E / 64], mb[E / 64];
    uint32_t h = c->h_dim, e = c->ei, t = h / 64;
    memcpy(q, input.q + m * h, h);
    memcpy(scale, input.scale + m * t, t * sizeof(float));
    memcpy(bias, input.bias + m * t, t * sizeof(float));
    HostGemmCtx up = {c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, 1, 2 * e, h, t,
                      c->b_gu->ptr + c->gu_off + eid * c->gu_one, NULL, scale, bias, q, gu};
    host_gemm_par(&up, 0, 1);
    for (uint32_t i = 0; i < e; ++i) mid[i] = (gu[i] / (1.f + expf(-gu[i]))) * gu[i + e];
    quant_act_tiles(mid, 1, e, c->do_fwht, c->offset, mid_q, ms, mb, work);
    HostGemmCtx down = {c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, 1, h, e, e / 64,
                        c->b_dn->ptr + c->dn_off + eid * c->dn_one, NULL, ms, mb, mid_q, out};
    host_gemm_par(&down, 0, 1);
}

static void check(uint32_t bits, uint32_t h, uint32_t e, uint32_t hits, uint32_t had) {
    static float raw[M * H], actual[M * H + 2], expected[M * H];
    float work[H];
    uint32_t fmt = bits == 8 ? 0 : 5 - bits;
    float offset = bits == 2 ? -1.5f : -(float)(1u << (bits - 1));
    uint32_t tile = bits * 512 + 128;
    size_t dn = (h / 64) * (e / 64) * tile;
    uint8_t *weights = malloc(6 * dn);
    assert(weights);
    for (size_t t = 0; t < 6 * dn; t += tile) {
        for (size_t i = 0; i < tile - 128; ++i)
            weights[t + i] = (uint8_t)(t / tile * 73 + i * 19 + i / 7);
        for (size_t i = tile - 128; i < tile; i += 2) {
            weights[t + i] = (uint8_t)i;
            weights[t + i + 1] = 0x1c;
        }
    }
    for (unsigned i = 0; i < M * h; ++i)
        raw[i] = ((int)((i * 13 + i / 91) % 151) - 70) / 64.f;
    quant_act_tiles(raw, M, h, had, offset, input.q, input.scale, input.bias, work);
    snapshot = input;

    /* Visit the singleton first, then an expert with a noncontiguous selection. */
    uint32_t active[] = {1, 0}, offsets[] = {0, hits, hits + 1}, tokens[M];
    for (uint32_t k = 0; k < hits; ++k) tokens[k] = (k * 7 + 4) % M;
    tokens[hits] = M - 1;
    LinferBank bank = {.ptr = weights, .byte_len = 6 * dn};
    MoeRoutedCtx ctx = {
        .b_gu = &bank, .b_dn = &bank, .dn_off = 4 * dn, .gu_one = 2 * dn, .dn_one = dn,
        .fmt_tag = 3 - fmt, .cdsp_fmt = fmt, .bits = bits, .gb = 8 * bits, .pb = 512 * bits,
        .tst = tile, .do_fwht = had, .h_dim = h, .ei = e, .num_active = 2, .offset = offset,
        .active_eids = active, .hit_off = offsets, .hit_m = tokens, .xq_in = input.q,
        .xs_in = input.scale, .bias_in = input.bias, .hit_dn_out = actual + 1
    };
    for (uint32_t k = 0; k <= hits; ++k)
        reference(&ctx, k == hits, tokens[k], expected + k * h);
    size_t n = (hits + 1) * h;
    for (size_t i = 0; i < n; ++i) assert(isfinite(expected[i]));
    assert(expected[0] != 0 && memcmp(expected, expected + hits * h, h * sizeof(float)));
    for (size_t i = 0; i < n + 2; ++i) actual[i] = -999;
    size_t heap = hits > 1 || e > 512;
    size_t copies = hits > 1 ? hits * (h + 2 * h / 64 * sizeof(float)) : 0;
    size_t bytes = heap ? hits * (e + (3 * e + 2 * e / 64) * sizeof(float)) + copies : 0;
    if (heap) {
        fail_alloc = 1;
        allocs = releases = requested = gathered = 0;
        moe_routed_par(&ctx, 0, 1);
        assert(ctx.err_rc == ENOMEM && allocs == 1 && requested == bytes && !releases && !gathered);
        for (size_t i = 0; i < n + 2; ++i) assert(actual[i] == -999);
        ctx.err_rc = fail_alloc = 0;
    }
    allocs = releases = requested = gathered = 0;
    moe_routed_par(&ctx, 0, 1);
    assert(!ctx.err_rc && allocs == heap && releases == heap && requested == bytes && gathered == copies);
    assert(!memcmp(&snapshot, &input, sizeof input));
    assert(actual[0] == -999 && actual[n + 1] == -999);
    assert(!memcmp(expected, actual + 1, n * sizeof(float)));
    printf("bits=%u h=%u ei=%u hits=1+%u mallocs=%zu bytes=%zu gathered=%zu\n",
           bits, h, e, hits, allocs, requested, gathered);
    free(weights);
}

int main(void) {
    pthread_once(&g_gemm_once, gemm_init_once);
    check(3, 2048, 512, 1, 1);
    check(2, 2048, 512, 1, 1);
    check(3, 2048, 512, 3, 1);
    check(4, 128, 576, 1, 0);
    check(8, 64, 64, 17, 0);
    check(2, 128, 64, 17, 1);
    printf("MoE scratch PASS local_bytes=%zu\n", sizeof(MoeLocalScratch));
}
