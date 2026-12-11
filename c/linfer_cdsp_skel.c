/*
 * linfer_cdsp_skel.c — Freestanding Hexagon v79 FastRPC unsigned-PD skeleton.
 * Links Lean-emitted moe.o / deltanet.o / qsa.o via c/hexagon_skel.lds
 * (--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b).
 * Zero Qualcomm Hexagon SDK headers or libraries. Line + FNV-1a-64 locked in TRUSTED.md.
 */
#include <stdint.h>
#include <stddef.h>

typedef int HVX_Vector __attribute__((__vector_size__(128), __aligned__(128), __may_alias__));
#define HVX(op) __builtin_HEXAGON_V6_##op##_128B

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; uint64_t h64; } remote_arg;

/* Shared rpcmem doorbell. 56 B payload, padded to 64 B, 8 B aligned. cmd 0xFFFFFFFF = shutdown. */
typedef struct {
    uint32_t magic, cmd, seq, done_seq, fmt, rows, cols, had_block;
    uint32_t w_off, x_off, y_off, rc;
    uint64_t ticks;
    uint32_t pad[2];
} DoorbellState;

extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag) __attribute__((weak));
extern int HAP_release_VTCM(void *pVA) __attribute__((weak));
extern int qurt_hvx_get_units(void) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

extern int32_t linfer_cdsp_moe_pingpong(void *vtcm, void *bank, void *norm_w, void *router_w);
extern int32_t linfer_cdsp_deltanet_chunk(void *vtcm, void *w, void *parents);
extern int32_t linfer_cdsp_qsa_block4_flash(void *vtcm, void *kv, void *cs, void *ab, void *mask);

static volatile uint32_t g_dma_calls, g_hmx_calls, g_hvx_calls;
static float g_x_fallback[4096];
/* Static .bss fallback for col_tiles <= 64 (cols <= 4096): 128 B xb (64 int8 + 64 zero pad) + scale + sum. */
static int8_t g_xb_fallback[64 * 128] __attribute__((aligned(128)));
static float g_xs_fallback[64];
static int32_t g_sum_fallback[64];

void linfer_vtcm_dma_transfer(void *a, void *b, int32_t c, int32_t d, int32_t e, int32_t f, int32_t g) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g; g_dma_calls++; }
void linfer_hvx_rmsnorm_fwht(void *a, void *b, void *c, void *d, int32_t e, int32_t f, int32_t g, int32_t h) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; g_hvx_calls++; }
void linfer_hmx_gemm_qtile(void *a, void *b, void *c, int32_t d, int32_t e, int32_t f, int32_t g, int32_t h, int32_t i) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i; g_hmx_calls++; }
void linfer_hvx_swiglu_fwht(void *a, void *b, void *c, void *d, int32_t e, int32_t f, int32_t g) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g; g_hvx_calls++; }
void linfer_hvx_hc_weighted_accum(void *a, void *b, void *c, int32_t d, int32_t e, int32_t f) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f; g_hvx_calls++; }
void linfer_hmx_deltanet_chunk(void *a, void *b, void *c, void *d, void *e, void *f, int32_t g, int32_t h, int32_t i, int32_t j) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j; g_hmx_calls++; }
void linfer_hvx_qsa_block4_flash(void *a, void *b, void *c, void *d, void *e, void *f, void *g, void *h, int32_t i, int32_t j, int32_t k) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k; g_hvx_calls++; }

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t e = 113u;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            bits = sign | (e << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    union { uint32_t u; float f; } cvt; cvt.u = bits; return cvt.f;
}

static void fwht64_inplace(float *x) {
    for (uint32_t len = 1; len < 64u; len <<= 1)
        for (uint32_t i = 0; i < 64u; i += (len << 1))
            for (uint32_t j = 0; j < len; j++) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b; x[i + j + len] = a - b;
            }
    for (uint32_t i = 0; i < 64u; i++) x[i] *= 0.125f;
}

/* x_scale so every |x| fits in int8. codes stay uint8; offset is applied after the dot.
 * Layout of the 128 B xb (little-endian words):
 *   bytes  0..31  xb_even = xq[0,2,...,62]
 *   bytes 32..63  xb_odd  = xq[1,3,...,63]
 *   bytes 64..127 zero
 * HQ4 then dots low nibbles against even lanes and high nibbles against odd lanes
 * with two vrmpybusv, so the nibble codes never have to be interleaved. */
static float quant_x64_into(const float *xg, int8_t *xb, int32_t *sum_x) {
    float amax = 0.f;
    for (uint32_t i = 0; i < 64u; i++) {
        float x = xg[i];
        if (!(x == x)) x = 0.f;
        float a = x < 0.f ? -x : x;
        if (a > amax) amax = a;
    }
    if (!(amax <= 3.4e38f)) amax = 3.4e38f;
    float xs = amax / 127.f; if (xs == 0.f) xs = 1.f;
    int32_t sum = 0;
    int8_t qv[64];
    for (uint32_t i = 0; i < 64u; i++) {
        float x = xg[i];
        if (!(x == x)) x = 0.f;
        float q = x / xs;
        if (q > 127.f) q = 127.f; if (q < -128.f) q = -128.f;
        int8_t v = (int8_t)(q >= 0.f ? (int)(q + 0.5f) : (int)(q - 0.5f));
        qv[i] = v;
        sum += v;
    }
    /* Volatile so LLVM cannot fold the stores into memset. */
    {
        volatile uint8_t *dst = (volatile uint8_t *)xb;
        for (uint32_t i = 0; i < 32u; i++) {
            dst[i] = (uint8_t)qv[2u * i];
            dst[32u + i] = (uint8_t)qv[2u * i + 1u];
        }
        for (uint32_t i = 64u; i < 128u; i++) dst[i] = 0u;
    }
    *sum_x = sum;
    return xs;
}

/* Horizontal sum of words 0..15. Words 16..31 are 0 (bytes 64..127 stay zero), so a
 * 4-step word tree (vror + vaddw by 32, 16, 8, 4 bytes) leaves the total in word 0.
 * One V6_extractw_128B; the byte offset ignores bits [1:0]. */
static int32_t hvx_sum_words(HVX_Vector v) {
    /* Immediate rotates of 4 bytes fold to valign; a register keeps vror. */
    uint32_t k = 32u;
    v = HVX(vaddw)(v, HVX(vror)(v, k)); k = 16u;
    v = HVX(vaddw)(v, HVX(vror)(v, k)); k = 8u;
    v = HVX(vaddw)(v, HVX(vror)(v, k)); k = 4u;
    v = HVX(vaddw)(v, HVX(vror)(v, k));
    return HVX(extractw)(v, 0);
}

/* HQ4. gp[i] holds codes (xq[2i], xq[2i+1]) as (lo nibble, hi nibble). A word
 * logical shift by 4 followed by 0x0F0F0F0F isolates every high nibble: byte k
 * occupies bits [8k+7:8k], so >> 4 lands [8k+7:8k+4] in [8k+3:8k] and the mask
 * drops the bits borrowed from byte k+1. xb is the even/odd split from quant_x64_into. */
static int32_t hvx_dot_hq4(const uint8_t *gp, const int8_t *xb) {
    uint8_t raw[128] __attribute__((aligned(128)));
    *(HVX_Vector *)raw = HVX(vd0)();
    {
        volatile uint8_t *dst = (volatile uint8_t *)raw;
        for (uint32_t i = 0; i < 32u; i++) dst[i] = gp[i];
    }
    HVX_Vector vgp = *(const HVX_Vector *)raw;
    HVX_Vector nib = HVX(lvsplatb)(0x0F);
    HVX_Vector vlo = HVX(vand)(vgp, nib);
    HVX_Vector vhi = HVX(vand)(HVX(vlsrw)(vgp, 4), nib);
    HVX_Vector vxb = *(const HVX_Vector *)xb;
    HVX_Vector vodd = HVX(vror)(vxb, 32); /* right-rotate 32 B: bytes 32..63 (xb_odd) -> 0..31 */
    HVX_Vector dot = HVX(vaddw)(HVX(vrmpybusv)(vlo, vxb), HVX(vrmpybusv)(vhi, vodd));
    return hvx_sum_words(dot);
}

/* Bit-planes: {0,1} codes placed in the same even/odd layout as xb (bytes 64..127 stay zero via vd0).
 * Weight by 2^p with a logical shift so a negative part never sign-extends into the high bits. */
static int32_t hvx_dot_planes(const uint8_t *gp, uint32_t bits, const int8_t *xb) {
    uint8_t idx[128] __attribute__((aligned(128)));
    int32_t acc = 0;
    for (uint32_t p = 0; p < bits; p++) {
        *(HVX_Vector *)idx = HVX(vd0)();
        for (uint32_t b = 0; b < 8u; b++)
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t k = 8u * b + j;
                idx[(k & 1u) ? (32u + (k >> 1)) : (k >> 1)] = (uint8_t)((gp[8u * p + b] >> j) & 1u);
            }
        int32_t part = hvx_sum_words(HVX(vrmpybusv)(*(const HVX_Vector *)idx, *(const HVX_Vector *)xb));
        acc += (int32_t)((uint32_t)part << p);
    }
    return acc;
}

static int gemv_supertiles(uint32_t fmt, uint32_t rows, uint32_t cols, uint32_t had_block,
                           const uint8_t *w_bytes, size_t w_len,
                           const float *x_in, size_t x_len,
                           float *y_out, size_t y_len, void *vtcm, size_t vtcm_bytes) {
    if (fmt > 3u || rows == 0 || cols == 0 || (rows & 63u) || (cols & 63u)) return -1;
    if (rows > 65536u || cols > 65536u) return -2;
    if ((fmt <= 1u && had_block != 0u) || (fmt >= 2u && had_block != 0u && had_block != 64u)) return -6;
    uint32_t bits = (fmt == 0u) ? 8u : (fmt == 1u) ? 4u : (fmt == 2u) ? 3u : 2u;
    float offset = (fmt == 0u) ? -128.f : (fmt == 1u) ? -8.f : (fmt == 2u) ? -4.f : -1.5f;
    uint32_t group_bytes = 8u * bits, plane_bytes = 64u * group_bytes, total_st = plane_bytes + 128u;
    uint32_t col_tiles = cols >> 6, row_tiles = rows >> 6;
    uint64_t need_w = (uint64_t)row_tiles * col_tiles * total_st;
    if ((uint64_t)w_len < need_w || (uint64_t)x_len < (uint64_t)cols * 4u ||
        (uint64_t)y_len < (uint64_t)rows * 4u) return -3;
    /* x staging, then one 128 B xb + one float scale + one int32 sum per col tile. */
    uint64_t x_bytes = (uint64_t)cols * 4u;
    uint64_t q_bytes = (uint64_t)col_tiles * 128u + (uint64_t)col_tiles * 4u + (uint64_t)col_tiles * 4u;
    int8_t *xb_all;
    float *xs_all;
    int32_t *sum_all;
    float *x_work;
    if (vtcm && ((uintptr_t)vtcm & 127u) == 0u &&
        (uint64_t)vtcm_bytes >= x_bytes + q_bytes && col_tiles <= 1024u) {
        uint8_t *base = (uint8_t *)vtcm;
        x_work = (float *)base;
        xb_all = (int8_t *)(base + x_bytes);
        xs_all = (float *)(base + x_bytes + (uint64_t)col_tiles * 128u);
        sum_all = (int32_t *)(xs_all + col_tiles);
    } else if (col_tiles <= 64u && cols <= 4096u) {
        x_work = g_x_fallback;
        xb_all = g_xb_fallback;
        xs_all = g_xs_fallback;
        sum_all = g_sum_fallback;
    } else {
        return -4;
    }
    /* Volatile element copies: a plain loop becomes memmove, which this skel must not import. */
    {
        volatile float *dst = x_work;
        volatile const float *src = x_in;
        for (uint32_t c = 0; c < cols; c++) dst[c] = src[c];
    }
    if (had_block == 64u && fmt >= 2u)
        for (uint32_t cg = 0; cg < col_tiles; cg++) fwht64_inplace(x_work + (cg << 6));
    /* Quantize each col tile once. QURT_HVX_MODE_128B == 1. Refuse unless lock and unlock
     * are both present and the 128 B lock is held, so a missing unlock can never leak it. */
    if (!qurt_hvx_lock || !qurt_hvx_unlock || qurt_hvx_lock(1) != 0) return -10;
    for (uint32_t cg = 0; cg < col_tiles; cg++)
        xs_all[cg] = quant_x64_into(x_work + (cg << 6), xb_all + (size_t)cg * 128u, &sum_all[cg]);
    for (uint32_t rt = 0; rt < row_tiles; rt++)
        for (uint32_t lr = 0; lr < 64u; lr++) {
            float acc = 0.f;
            for (uint32_t cg = 0; cg < col_tiles; cg++) {
                const uint8_t *st = w_bytes + (size_t)(rt * col_tiles + cg) * total_st;
                const uint8_t *gp = st + lr * group_bytes;
                uint16_t sb = (uint16_t)st[plane_bytes + lr * 2u] | ((uint16_t)st[plane_bytes + lr * 2u + 1u] << 8);
                const int8_t *xb = xb_all + (size_t)cg * 128u;
                int32_t dot = (fmt == 1u) ? hvx_dot_hq4(gp, xb) : hvx_dot_planes(gp, bits, xb);
                acc += fp16_to_f32(sb) * ((float)dot + offset * (float)sum_all[cg]) * xs_all[cg];
            }
            y_out[(rt << 6) + lr] = acc;
        }
    qurt_hvx_unlock();
    return 0;
}

static void doorbell_done(DoorbellState *db, uint32_t seq, uint32_t rc) {
    db->rc = rc;
    __atomic_store_n(&db->done_seq, seq, __ATOMIC_RELEASE);
}

/* Method 2 host↔CDSP coherency expects the shared rpcmem mapping to be uncached
 * (RPCMEM_FLAG_UNCACHED). A cached mapping can hide seq/done_seq stores from the other side. */
static int doorbell_loop(DoorbellState *db, uint8_t *arena, size_t arena_len) {
    void *vtcm = (HAP_request_VTCM && HAP_release_VTCM) ? HAP_request_VTCM(8u << 20, 1u) : NULL;
    size_t vtcm_bytes = vtcm ? (8u << 20) : 0u;
    uint32_t seen = __atomic_load_n(&db->seq, __ATOMIC_ACQUIRE), idle = 0;
    int rc_loop = 0;
    for (;;) {
        uint32_t seq = __atomic_load_n(&db->seq, __ATOMIC_ACQUIRE);
        if (seq == seen) {
            if (++idle > 1000000u) { rc_loop = 0; break; }
            (void)__builtin_HEXAGON_Y6_dmpause();
            continue;
        }
        idle = 0; seen = seq;
        uint32_t cmd = db->cmd;
        uint32_t fmt = db->fmt, rows = db->rows, cols = db->cols, had_block = db->had_block;
        uint32_t w_off = db->w_off, x_off = db->x_off, y_off = db->y_off;
        if (cmd == 0xFFFFFFFFu) { doorbell_done(db, seq, 0u); rc_loop = 0; break; }
        if (cmd != 1u) { doorbell_done(db, seq, (uint32_t)-11); continue; }
        uint64_t w64 = w_off, x64 = x_off, y64 = y_off;
        uint64_t rows64 = rows, cols64 = cols, alen = arena_len;
        int bad = ((w64 | x64 | y64) & 3u) || rows64 > 65536u || cols64 > 65536u ||
                  w64 >= alen || x64 > alen || y64 > alen ||
                  cols64 > (alen - x64) / 4u || rows64 > (alen - y64) / 4u;
        if (bad) { doorbell_done(db, seq, (uint32_t)-7); continue; }
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        int rc = gemv_supertiles(fmt, rows, cols, had_block,
                                 arena + w64, arena_len - (size_t)w64,
                                 (float *)(arena + x64), (size_t)cols64 * 4u,
                                 (float *)(arena + y64), (size_t)rows64 * 4u, vtcm, vtcm_bytes);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        db->ticks = t1 - t0;
        doorbell_done(db, seq, (uint32_t)rc);
    }
    if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
    return rc_loop;
}

int linfer_cdsp_skel_handle_invoke(uint64_t _h, uint32_t sc, remote_arg *pra) {
    (void)_h;
    uint32_t method = (sc >> 24) & 0xffu, n_in = (sc >> 16) & 0xffu, n_out = (sc >> 8) & 0xffu;
    if (method == 0u && n_out >= 1u && pra && pra[n_in].buf.pv &&
        pra[n_in].buf.nLen >= 8u * sizeof(uint32_t) && (((uintptr_t)pra[n_in].buf.pv & 3u) == 0u)) {
        uint32_t *out = (uint32_t *)pra[n_in].buf.pv;
        uint32_t hvx_units = qurt_hvx_get_units ? (uint32_t)qurt_hvx_get_units() : 0u, vtcm_ok = 0u;
        void *vtcm = (HAP_request_VTCM && HAP_release_VTCM) ? HAP_request_VTCM(8u * 1024u * 1024u, 1u) : NULL;
        if (vtcm) vtcm_ok = 1u;
        g_dma_calls = g_hmx_calls = g_hvx_calls = 0u;
        int32_t rc_sum = linfer_cdsp_moe_pingpong(vtcm, NULL, NULL, NULL);
        rc_sum += linfer_cdsp_deltanet_chunk(vtcm, NULL, NULL);
        rc_sum += linfer_cdsp_qsa_block4_flash(vtcm, NULL, NULL, NULL, NULL);
        if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
        out[0] = 0x4C494E46u; out[1] = 0x79u; out[2] = hvx_units; out[3] = vtcm_ok;
        out[4] = g_dma_calls; out[5] = g_hmx_calls; out[6] = g_hvx_calls; out[7] = (uint32_t)rc_sum;
        return 0;
    }
    if (method == 1u) {
        if (n_in != 3u || n_out != 2u || !pra || !pra[0].buf.pv || pra[0].buf.nLen < 16u ||
            !pra[1].buf.pv || !pra[2].buf.pv || !pra[3].buf.pv || !pra[4].buf.pv ||
            pra[4].buf.nLen < 8u || ((uintptr_t)pra[0].buf.pv & 3u) || ((uintptr_t)pra[2].buf.pv & 3u) ||
            ((uintptr_t)pra[3].buf.pv & 3u) || ((uintptr_t)pra[4].buf.pv & 7u)) return -5;
        const uint32_t *meta = (const uint32_t *)pra[0].buf.pv;
        void *vtcm = (HAP_request_VTCM && HAP_release_VTCM) ? HAP_request_VTCM(8u * 1024u * 1024u, 1u) : NULL;
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        int rc = gemv_supertiles(meta[0], meta[1], meta[2], meta[3],
                                 (const uint8_t *)pra[1].buf.pv, pra[1].buf.nLen,
                                 (const float *)pra[2].buf.pv, pra[2].buf.nLen,
                                 (float *)pra[3].buf.pv, pra[3].buf.nLen, vtcm, vtcm ? 8u * 1024u * 1024u : 0u);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
        ((uint64_t *)pra[4].buf.pv)[0] = t1 - t0;
        return rc;
    }
    /* Method 2: in/out[0] = DoorbellState, in/out[1] = rpcmem arena. Polls seq until shutdown. */
    if (method == 2u) {
        if (n_in != 2u || n_out < 1u || !pra || !pra[0].buf.pv || !pra[1].buf.pv ||
            pra[0].buf.nLen < sizeof(DoorbellState) || ((uintptr_t)pra[0].buf.pv & 7u) ||
            ((uintptr_t)pra[1].buf.pv & 7u)) return -8;
        DoorbellState *db = (DoorbellState *)pra[0].buf.pv;
        if (db->magic != 0x4C494E46u) return -9;
        return doorbell_loop(db, (uint8_t *)pra[1].buf.pv, pra[1].buf.nLen);
    }
    return 0;
}

int linfer_cdsp_skel_invoke(uint32_t sc, remote_arg *pra) {
    return linfer_cdsp_skel_handle_invoke(0u, sc, pra);
}
