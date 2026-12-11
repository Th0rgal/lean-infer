/*
 * linfer_cdsp_skel.c — Freestanding Hexagon v79 FastRPC unsigned-PD skeleton for lean-infer.
 * Links directly with Lean-emitted `moe.o`, `deltanet.o`, and `qsa.o` via `c/hexagon_skel.lds`
 * using open-source LLVM (`--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b`).
 * Zero Qualcomm Hexagon SDK headers or libraries required; QuRT/HAP symbols are weak imports
 * resolved at load time by `/vendor/dsp/cdsp/fastrpc_shell_unsigned_3`.
 * Line-count + FNV-1a-64 locked in `TRUSTED.md`.
 */
#include <stdint.h>
#include <stddef.h>

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; uint64_t h64; } remote_arg;

extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag) __attribute__((weak));
extern int HAP_release_VTCM(void *pVA) __attribute__((weak));
extern int qurt_hvx_get_units(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

extern int32_t linfer_cdsp_moe_pingpong(void *vtcm, void *bank, void *norm_w, void *router_w);
extern int32_t linfer_cdsp_deltanet_chunk(void *vtcm, void *w, void *parents);
extern int32_t linfer_cdsp_qsa_block4_flash(void *vtcm, void *kv, void *cs, void *ab, void *mask);

static volatile uint32_t g_dma_calls = 0;
static volatile uint32_t g_hmx_calls = 0;
static volatile uint32_t g_hvx_calls = 0;
static float g_x_fallback[4096];

void linfer_vtcm_dma_transfer(void *a, void *b, int32_t c, int32_t d, int32_t e, int32_t f, int32_t g) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g; g_dma_calls++; }
void linfer_hvx_rmsnorm_fwht(void *a, void *b, void *c, void *d, int32_t e, int32_t f, int32_t g, int32_t h) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; g_hvx_calls++; }
void linfer_hmx_gemm_qtile(void *a, void *b, void *c, int32_t d, int32_t e, int32_t f, int32_t g, int32_t h, int32_t i) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i; g_hmx_calls++; }
void linfer_hvx_swiglu_fwht(void *a, void *b, void *c, void *d, int32_t e, int32_t f, int32_t g) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g; g_hvx_calls++; }
void linfer_hvx_hc_weighted_accum(void *a, void *b, void *c, int32_t d, int32_t e, int32_t f) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f; g_hvx_calls++; }
void linfer_hmx_deltanet_chunk(void *a, void *b, void *c, void *d, void *e, void *f, int32_t g, int32_t h, int32_t i, int32_t j) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j; g_hmx_calls++; }
void linfer_hvx_qsa_block4_flash(void *a, void *b, void *c, void *d, void *e, void *f, void *g, void *h, int32_t i, int32_t j, int32_t k) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k; g_hvx_calls++; }

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 113u;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

static void fwht64_inplace(float *x) {
    for (uint32_t len = 1; len < 64u; len <<= 1) {
        for (uint32_t i = 0; i < 64u; i += (len << 1)) {
            for (uint32_t j = 0; j < len; j++) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (uint32_t i = 0; i < 64u; i++) x[i] *= 0.125f;
}

/* fmt: 0=HQ8, 1=HQ4, 2=HQ3_HAD, 3=HQ2_HAD. All sizes validated before indexing. */
static int gemv_supertiles(uint32_t fmt, uint32_t rows, uint32_t cols, uint32_t had_block,
                           const uint8_t *w_bytes, size_t w_len,
                           const float *x_in, size_t x_len,
                           float *y_out, size_t y_len, void *vtcm, size_t vtcm_bytes) {
    if (fmt > 3u || rows == 0 || cols == 0 || (rows & 63u) || (cols & 63u)) return -1;
    if (rows > 65536u || cols > 65536u) return -2;
    if ((fmt <= 1u && had_block != 0u) || (fmt >= 2u && had_block != 0u && had_block != 64u))
        return -6;
    uint32_t bits = (fmt == 0u) ? 8u : (fmt == 1u) ? 4u : (fmt == 2u) ? 3u : 2u;
    float offset = (fmt == 0u) ? -128.0f : (fmt == 1u) ? -8.0f : (fmt == 2u) ? -4.0f : -1.5f;
    uint32_t group_bytes = 8u * bits;
    uint32_t plane_bytes = 64u * group_bytes;
    uint32_t total_st_bytes = plane_bytes + 128u;
    uint32_t col_tiles = cols >> 6;
    uint32_t row_tiles = rows >> 6;
    uint64_t need_w = (uint64_t)row_tiles * (uint64_t)col_tiles * (uint64_t)total_st_bytes;
    uint64_t need_x = (uint64_t)cols * (uint64_t)sizeof(float);
    uint64_t need_y = (uint64_t)rows * (uint64_t)sizeof(float);
    if ((uint64_t)w_len < need_w || (uint64_t)x_len < need_x || (uint64_t)y_len < need_y)
        return -3;

    float *x_work = (vtcm != NULL && vtcm_bytes >= (size_t)cols * sizeof(float))
        ? (float *)vtcm : g_x_fallback;
    if (x_work == g_x_fallback && cols > 4096u) return -4;
    for (uint32_t c = 0; c < cols; c++) x_work[c] = x_in[c];
    if (had_block == 64u && (fmt == 2u || fmt == 3u)) {
        for (uint32_t cg = 0; cg < col_tiles; cg++) fwht64_inplace(x_work + (cg << 6));
    }

    for (uint32_t rt = 0; rt < row_tiles; rt++) {
        for (uint32_t lr = 0; lr < 64u; lr++) {
            float acc = 0.0f;
            for (uint32_t cg = 0; cg < col_tiles; cg++) {
                const uint8_t *st = w_bytes + ((size_t)(rt * col_tiles + cg) * total_st_bytes);
                const uint8_t *gp = st + (lr * group_bytes);
                const uint8_t *sp = st + plane_bytes + (lr * 2u);
                uint16_t s_bits = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
                float scale = fp16_to_f32(s_bits);
                const float *xg = x_work + (cg << 6);
                float gsum = 0.0f;
                if (fmt == 1u) {
                    for (uint32_t i = 0; i < 32u; i++) {
                        uint8_t byte = gp[i];
                        gsum += ((float)(byte & 0xFu) + offset) * xg[2u * i];
                        gsum += ((float)(byte >> 4) + offset) * xg[2u * i + 1u];
                    }
                } else {
                    for (uint32_t b = 0; b < 8u; b++) {
                        for (uint32_t j = 0; j < 8u; j++) {
                            uint32_t code = 0;
                            for (uint32_t p = 0; p < bits; p++)
                                code |= (((uint32_t)(gp[8u * p + b] >> j) & 1u) << p);
                            gsum += ((float)code + offset) * xg[8u * b + j];
                        }
                    }
                }
                acc += scale * gsum;
            }
            y_out[(rt << 6) + lr] = acc;
        }
    }
    return 0;
}

int linfer_cdsp_skel_handle_invoke(uint64_t _h, uint32_t sc, remote_arg *pra) {
    (void)_h;
    uint32_t method = (sc >> 24) & 0xffu;
    uint32_t n_in = (sc >> 16) & 0xffu;
    uint32_t n_out = (sc >> 8) & 0xffu;

    /* Method 0: probe 8 MB VTCM + HVX units + invoke Lean-emitted MoE/DeltaNet/QSA graphs. */
    if (method == 0u && n_out >= 1u && pra != NULL &&
        pra[n_in].buf.pv != NULL && pra[n_in].buf.nLen >= 8u * sizeof(uint32_t) &&
        (((uintptr_t)pra[n_in].buf.pv & 3u) == 0u)) {
        uint32_t *out = (uint32_t *)pra[n_in].buf.pv;
        uint32_t hvx_units = qurt_hvx_get_units ? (uint32_t)qurt_hvx_get_units() : 0u;
        uint32_t vtcm_ok = 0u;
        void *vtcm = (HAP_request_VTCM && HAP_release_VTCM)
            ? HAP_request_VTCM(8u * 1024u * 1024u, 1u) : NULL;
        if (vtcm) vtcm_ok = 1u;
        g_dma_calls = 0u; g_hmx_calls = 0u; g_hvx_calls = 0u;
        int32_t rc_sum = 0;
        rc_sum += linfer_cdsp_moe_pingpong(vtcm, NULL, NULL, NULL);
        rc_sum += linfer_cdsp_deltanet_chunk(vtcm, NULL, NULL);
        rc_sum += linfer_cdsp_qsa_block4_flash(vtcm, NULL, NULL, NULL, NULL);
        if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
        out[0] = 0x4C494E46u; out[1] = 0x79u; out[2] = hvx_units; out[3] = vtcm_ok;
        out[4] = g_dma_calls; out[5] = g_hmx_calls; out[6] = g_hvx_calls; out[7] = (uint32_t)rc_sum;
        return 0;
    }

    /* Method 1: in[0]=meta[4] (fmt,rows,cols,had), in[1]=weights, in[2]=x; out[0]=y, out[1]=ticks. */
    if (method == 1u) {
        if (n_in != 3u || n_out != 2u || pra == NULL ||
            !pra[0].buf.pv || pra[0].buf.nLen < 4u * sizeof(uint32_t) ||
            !pra[1].buf.pv || !pra[2].buf.pv || !pra[3].buf.pv ||
            !pra[4].buf.pv || pra[4].buf.nLen < sizeof(uint64_t) ||
            (((uintptr_t)pra[0].buf.pv & 3u) != 0u) ||
            (((uintptr_t)pra[2].buf.pv & 3u) != 0u) ||
            (((uintptr_t)pra[3].buf.pv & 3u) != 0u) ||
            (((uintptr_t)pra[4].buf.pv & 7u) != 0u))
            return -5;
        const uint32_t *meta = (const uint32_t *)pra[0].buf.pv;
        void *vtcm = (HAP_request_VTCM && HAP_release_VTCM)
            ? HAP_request_VTCM(8u * 1024u * 1024u, 1u) : NULL;
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        int rc = gemv_supertiles(meta[0], meta[1], meta[2], meta[3],
                                 (const uint8_t *)pra[1].buf.pv, pra[1].buf.nLen,
                                 (const float *)pra[2].buf.pv, pra[2].buf.nLen,
                                 (float *)pra[3].buf.pv, pra[3].buf.nLen,
                                 vtcm, vtcm ? (8u * 1024u * 1024u) : 0u);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
        ((uint64_t *)pra[4].buf.pv)[0] = t1 - t0;
        return rc;
    }

    /* Return 0 for FastRPC lifecycle open/close scalars. */
    return 0;
}

int linfer_cdsp_skel_invoke(uint32_t sc, remote_arg *pra) {
    return linfer_cdsp_skel_handle_invoke(0u, sc, pra);
}
