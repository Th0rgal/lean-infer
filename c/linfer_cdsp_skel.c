/*
 * linfer_cdsp_skel.c — Freestanding Hexagon v79 FastRPC unsigned-PD skeleton & CDSP leaves.
 * Links Lean-emitted moe.o / deltanet.o / qsa.o via c/hexagon_skel.lds
 * (--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b).
 * Zero Qualcomm Hexagon SDK headers or libraries. Line + FNV-1a-64 locked in TRUSTED.md.
 */
#include <stdint.h>
#include <stddef.h>
#include "linfer_abi.h"

#ifdef __HEXAGON_ARCH__
typedef int HVX_Vector __attribute__((__vector_size__(128), __aligned__(128), __may_alias__));
typedef int HVX_UVector __attribute__((__vector_size__(128), __aligned__(1), __may_alias__));
#define HVX(op) __builtin_HEXAGON_V6_##op##_128B
#define DMPAUSE() ((void)__builtin_HEXAGON_Y6_dmpause())
#else
typedef struct { uint8_t b[128]; } __attribute__((aligned(128))) HVX_Vector;
#define DMPAUSE() ((void)0)
#endif

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; uint64_t h64; } remote_arg;

#include "linfer_bridge.h"

typedef struct {
    char name[16]; uint8_t tcb_part, asid; uint16_t priority;
    uint8_t affinity, bus_priority; uint16_t timetest_id;
    uint32_t stack_size; void *stack_addr; uint32_t flags;
} linfer_qurt_attr_t;

extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag) __attribute__((weak));
extern int HAP_release_VTCM(void *pVA) __attribute__((weak));
extern int HAP_power_set(void *ctx, void *req) __attribute__((weak));
extern void sysmon_set_dcvs_v3_protected_bus_corners(void *req, int en) __attribute__((weak));
extern void sysmon_set_ddr_perf_mode(void *req, int en) __attribute__((weak));
extern int qurt_hvx_get_units(void) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));
extern int qurt_thread_create(unsigned int *tid, void *attr, void (*entry)(void *), void *arg) __attribute__((weak));
extern int qurt_futex_wait(void *addr, int val) __attribute__((weak));
extern int qurt_futex_wake(void *addr, int n) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));
extern void *memcpy(void *dst, const void *src, size_t n) __attribute__((weak));
extern float sqrtf(float x) __attribute__((weak));

extern int32_t linfer_cdsp_moe_pingpong(void *vtcm, void *bank, void *norm_w, void *router_w);
extern int32_t linfer_cdsp_deltanet_chunk(void *vtcm, void *w, void *parents);
extern int32_t linfer_cdsp_qsa_block4_flash(void *vtcm, void *kv, void *cs, void *ab, void *mask);

static volatile uint32_t g_dma_calls, g_hmx_calls, g_hvx_calls, g_probe_dry_run;
static int g_power_init, g_pool_mu, g_leaf_mu;
static uint64_t g_pwr_ctx;
static float g_x_fallback[4096], g_xs_fallback[64], g_bias_fallback[64];
static HVX_Vector g_veven_fb[64], g_vodd_fb[64], g_vseq_fb[64];
static float g_leaf_x[8 * 4096], g_leaf_y[8 * 4096], g_leaf_tmp[4096];
static float g_moe_gu[8 * 8192], g_moe_mid[8 * 4096];
static uint16_t g_dn_tree[8][128 * 128];

static void byte_zero(void *dst, size_t n) {
    volatile uint8_t *d = (volatile uint8_t *)dst;
    for (size_t i = 0; i < n; i++) d[i] = 0u;
}
static void byte_copy(void *dst, const void *src, size_t n) {
    void *(* volatile cp)(void *, const void *, size_t) = memcpy;
    if (cp) { cp(dst, src, n); return; }
    volatile uint8_t *d = (volatile uint8_t *)dst;
    volatile const uint8_t *s = (volatile const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}
static uint32_t u32_div(uint32_t a, uint32_t b) {
    if (!b) return 0u;
    uint32_t q = 0u, r = 0u;
    for (int i = 31; i >= 0; i--) {
        r = (r << 1) | ((a >> (uint32_t)i) & 1u);
        if (r >= b) { r -= b; q |= (1u << (uint32_t)i); }
    }
    return q;
}
static inline uint16_t read_u16_le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t __attribute__((unused)) read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline float bf16_to_f32(uint16_t b) { union { uint32_t u; float f; } c = { (uint32_t)b << 16 }; return c.f; }
static inline uint16_t f32_to_bf16(float f) {
    union { uint32_t u; float f; } c; c.f = f;
    if ((c.u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return (uint16_t)((c.u + 0x7FFFu + ((c.u >> 16) & 1u)) >> 16);
}
static float linfer_sqrtf(float x) {
    if (!(x > 0.f)) return 0.f;
    if (sqrtf) return sqrtf(x);
    union { float f; uint32_t u; } u = { x }; u.u = (u.u >> 1) + 0x1FBB4000u;
    float y = u.f;
    y = 0.5f * (y + x / y); y = 0.5f * (y + x / y); return 0.5f * (y + x / y);
}
static float linfer_expf(float x) {
    if (!(x == x)) return 0.f;
    if (x > 88.f) x = 88.f; else if (x < -88.f) return 0.f;
    float kf = x * 1.44269504089f;
    int32_t k = (int32_t)(kf >= 0.f ? (kf + 0.5f) : (kf - 0.5f)), ek = k + 127;
    if (ek <= 0) return 0.f; else if (ek >= 255) ek = 254;
    float r = (x - (float)k * 0.693115234375f) - (float)k * 3.19461832987e-5f;
    float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * (0.041666668f +
              r * (0.0083333338f + r * (0.0013888889f + r * 0.0001984127f))))));
    union { uint32_t u; float f; } s = { (uint32_t)ek << 23 };
    return p * s.f;
}
static inline float linfer_siluf(float x) { return (x < -88.f) ? 0.f : (x / (1.0f + linfer_expf(-x))); }
static inline float linfer_sigmoidf(float x) { return 1.0f / (1.0f + linfer_expf(-x)); }

static void spin_lock(int *mu) {
    while (__atomic_exchange_n(mu, 1, __ATOMIC_ACQUIRE) != 0)
        if (qurt_futex_wait) qurt_futex_wait(mu, 1); else DMPAUSE();
}
static void spin_unlock(int *mu) {
    __atomic_store_n(mu, 0, __ATOMIC_RELEASE);
    if (qurt_futex_wake) qurt_futex_wake(mu, 1);
}

static void cdsp_vote_burst(void) {
    int exp0 = 0;
    if (!HAP_power_set || !__atomic_compare_exchange_n(&g_power_init, &exp0, 1, 0,
                                                       __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return;
    uint8_t req[0x78];
    byte_zero(req, sizeof req); req[0] = 3u; req[8] = 4u; (void)HAP_power_set(&g_pwr_ctx, req);
    byte_zero(req, sizeof req); req[0] = 0x0Cu; req[0x08] = 1u; req[0x10] = 1u;
    req[0x14] = req[0x15] = req[0x16] = 0xFFu; req[0x24] = 1u;
    req[0x28] = req[0x29] = req[0x2A] = 0xFFu; req[0x54] = req[0x55] = 1u;
    if (sysmon_set_dcvs_v3_protected_bus_corners) sysmon_set_dcvs_v3_protected_bus_corners(req, 1);
    if (sysmon_set_ddr_perf_mode) sysmon_set_ddr_perf_mode(req, 1);
    (void)HAP_power_set(&g_pwr_ctx, req);
    byte_zero(req, sizeof req); req[0] = 2u; req[0x08] = 1u; (void)HAP_power_set(&g_pwr_ctx, req);
}

static inline float fp16_fast(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, em = h & 0x7FFFu;
    union { uint32_t u; float f; } cvt, magic;
    if (__builtin_expect(em >= 0x0400u && em < 0x7C00u, 1)) { cvt.u = sign | ((em + 0x1C000u) << 13); return cvt.f; }
    if (em == 0u) { cvt.u = sign; return cvt.f; }
    if (em >= 0x7C00u) { cvt.u = sign | 0x7F800000u | ((em & 0x3FFu) << 13); return cvt.f; }
    magic.u = 113u << 23; cvt.u = (126u << 23) | (em << 13);
    cvt.f = (cvt.f - 0.5f) * magic.f; cvt.u |= sign; return cvt.f;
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

static float quant_x64_rep(const float *xg, int8_t *xb_e, int8_t *xb_o, int8_t *xb_s, int32_t *sum_x) {
    float amax = 0.f;
    for (uint32_t i = 0; i < 64u; i++) {
        float x = xg[i]; if (!(x == x)) x = 0.f;
        float a = x < 0.f ? -x : x; if (a > amax) amax = a;
    }
    if (!(amax <= 3.4e38f)) amax = 3.4e38f;
    float xs = amax / 127.f, inv_xs = (xs > 0.f) ? (1.f / xs) : 0.f;
    if (xs == 0.f) xs = 1.f;
    int32_t sum = 0;
    volatile int8_t *ve = xb_e, *vo = xb_o, *vs = xb_s;
    for (uint32_t i = 0; i < 64u; i++) {
        float x = xg[i]; if (!(x == x)) x = 0.f;
        float q = x * inv_xs;
        if (q > 127.f) q = 127.f; else if (q < -128.f) q = -128.f;
        int8_t v = (int8_t)(q >= 0.f ? (int)(q + 0.5f) : (int)(q - 0.5f));
        uint32_t b = i >> 3, j = i & 7u, k = i >> 1;
        vs[8u * j + b] = vs[64u + 8u * j + b] = v;
        if (i & 1u) vo[k] = vo[32u + k] = vo[64u + k] = vo[96u + k] = v;
        else        ve[k] = ve[32u + k] = ve[64u + k] = ve[96u + k] = v;
        sum += v;
    }
    *sum_x = sum; return xs;
}

typedef struct {
    uint32_t fmt, bits, group_bytes, plane_bytes, total_st, m_blk, rows, col_tiles, out_stride, accum;
    const uint8_t *w_bytes;
    const HVX_Vector *v_even4, *v_odd4, *v_seq4;
    const float *xs_all, *bias_all;
    float *y_out;
    uint32_t r_begin, r_end;
} GemmJob;

#ifdef __HEXAGON_ARCH__
#define BM_ROW(a, b) \
    (a),(a),(a),(a), (b),(b),(b),(b), (a)*2,(a)*2,(a)*2,(a)*2, (b)*2,(b)*2,(b)*2,(b)*2, \
    (a)*4,(a)*4,(a)*4,(a)*4, (b)*4,(b)*4,(b)*4,(b)*4, (a)*8,(a)*8,(a)*8,(a)*8, (b)*8,(b)*8,(b)*8,(b)*8, \
    (a)*16,(a)*16,(a)*16,(a)*16, (b)*16,(b)*16,(b)*16,(b)*16, (a)*32,(a)*32,(a)*32,(a)*32, (b)*32,(b)*32,(b)*32,(b)*32, \
    (a)*64,(a)*64,(a)*64,(a)*64, (b)*64,(b)*64,(b)*64,(b)*64, (a)*128,(a)*128,(a)*128,(a)*128, (b)*128,(b)*128,(b)*128,(b)*128
static const uint8_t g_hvx_bmask[4][128] __attribute__((aligned(128))) = {
    { BM_ROW(1, 0), BM_ROW(0, 0) },
    { BM_ROW(0, 1), BM_ROW(0, 0) },
    { BM_ROW(0, 0), BM_ROW(1, 0) },
    { BM_ROW(0, 0), BM_ROW(0, 1) }
};
#undef BM_ROW
#endif

static void gemm_run_slice(GemmJob *j) {
    if (j->r_begin >= j->r_end || j->m_blk == 0u) return;
    uint32_t col_tiles = j->col_tiles, total_st = j->total_st, m_blk = j->m_blk;
#ifdef __HEXAGON_ARCH__
    if (j->fmt == 1u) {
        HVX_Vector nib = HVX(lvsplatb)(0x0F);
        for (uint32_t r = j->r_begin; r < j->r_end; r += 4u) {
            uint32_t rt = r >> 6, lr = r & 63u;
            float a0[8], a1[8], a2[8], a3[8];
            for (uint32_t m = 0; m < m_blk; m++) a0[m] = a1[m] = a2[m] = a3[m] = 0.f;
            for (uint32_t cg = 0; cg < col_tiles; cg++) {
                const uint8_t *st = j->w_bytes + (size_t)(rt * col_tiles + cg) * total_st;
                HVX_Vector vgp = *(const HVX_UVector *)(st + lr * 32u);
                HVX_Vector vlo = HVX(vand)(vgp, nib), vhi = HVX(vand)(HVX(vlsrw)(vgp, 4), nib);
                const uint8_t *sp = st + 2048u + lr * 2u;
                float s0 = fp16_fast(read_u16_le(sp)), s1 = fp16_fast(read_u16_le(sp + 2u));
                float s2 = fp16_fast(read_u16_le(sp + 4u)), s3 = fp16_fast(read_u16_le(sp + 6u));
                for (uint32_t m = 0; m < m_blk; m++) {
                    size_t idx = (size_t)m * col_tiles + cg;
                    HVX_Vector d = HVX(vaddw)(HVX(vrmpybusv)(vlo, j->v_even4[idx]),
                                              HVX(vrmpybusv)(vhi, j->v_odd4[idx]));
                    uint32_t k = 16u;
                    d = HVX(vaddw)(d, HVX(vror)(d, k)); k = 8u;
                    d = HVX(vaddw)(d, HVX(vror)(d, k)); k = 4u;
                    d = HVX(vaddw)(d, HVX(vror)(d, k));
                    float xs = j->xs_all[idx], bs = j->bias_all[idx];
                    a0[m] += s0 * ((float)HVX(extractw)(d, 0)  * xs + bs);
                    a1[m] += s1 * ((float)HVX(extractw)(d, 32) * xs + bs);
                    a2[m] += s2 * ((float)HVX(extractw)(d, 64) * xs + bs);
                    a3[m] += s3 * ((float)HVX(extractw)(d, 96) * xs + bs);
                }
            }
            for (uint32_t m = 0; m < m_blk; m++) {
                float *ym = j->y_out + (size_t)m * j->out_stride;
                if (j->accum) { ym[r] += a0[m]; ym[r+1u] += a1[m]; ym[r+2u] += a2[m]; ym[r+3u] += a3[m]; }
                else          { ym[r]  = a0[m]; ym[r+1u]  = a1[m]; ym[r+2u]  = a2[m]; ym[r+3u]  = a3[m]; }
            }
        }
    } else {
        HVX_Vector vone = HVX(lvsplatb)(0x01);
        HVX_Vector m0_lo = *(const HVX_Vector *)g_hvx_bmask[0], m0_hi = *(const HVX_Vector *)g_hvx_bmask[1];
        HVX_Vector m1_lo = *(const HVX_Vector *)g_hvx_bmask[2], m1_hi = *(const HVX_Vector *)g_hvx_bmask[3];
        uint32_t bits = j->bits, group_bytes = j->group_bytes, plane_bytes = j->plane_bytes;
        int aligned8 = (((uintptr_t)j->w_bytes & 7u) == 0u);
        for (uint32_t r = j->r_begin; r < j->r_end; r += 2u) {
            uint32_t rt = r >> 6, lr = r & 63u;
            float a0[8], a1[8];
            for (uint32_t m = 0; m < m_blk; m++) a0[m] = a1[m] = 0.f;
            for (uint32_t cg = 0; cg < col_tiles; cg++) {
                const uint8_t *st = j->w_bytes + (size_t)(rt * col_tiles + cg) * total_st;
                const uint8_t *gp0 = st + lr * group_bytes, *gp1 = gp0 + group_bytes;
                const uint8_t *sp = st + plane_bytes + lr * 2u;
                float s0 = fp16_fast(read_u16_le(sp)), s1 = fp16_fast(read_u16_le(sp + 2u));
                HVX_Vector vlevel = HVX(lvsplatb)(0);
                for (uint32_t p = bits; p-- > 0u; ) {
                    uint32_t r0_lo, r0_hi, r1_lo, r1_hi;
                    if (__builtin_expect(aligned8, 1)) {
                        uint64_t d0 = *(const uint64_t *)(const void *)(gp0 + 8u * p);
                        uint64_t d1 = *(const uint64_t *)(const void *)(gp1 + 8u * p);
                        r0_lo = (uint32_t)d0; r0_hi = (uint32_t)(d0 >> 32);
                        r1_lo = (uint32_t)d1; r1_hi = (uint32_t)(d1 >> 32);
                    } else {
                        __builtin_memcpy(&r0_lo, gp0 + 8u * p, 4u);
                        __builtin_memcpy(&r0_hi, gp0 + 8u * p + 4u, 4u);
                        __builtin_memcpy(&r1_lo, gp1 + 8u * p, 4u);
                        __builtin_memcpy(&r1_hi, gp1 + 8u * p + 4u, 4u);
                    }
                    HVX_Vector v0 = HVX(vor)(HVX(vand)(HVX(lvsplatw)((int)r0_lo), m0_lo),
                                             HVX(vand)(HVX(lvsplatw)((int)r0_hi), m0_hi));
                    HVX_Vector v1 = HVX(vor)(HVX(vand)(HVX(lvsplatw)((int)r1_lo), m1_lo),
                                             HVX(vand)(HVX(lvsplatw)((int)r1_hi), m1_hi));
                    vlevel = HVX(vaddb)(HVX(vaddb)(vlevel, vlevel), HVX(vminub)(HVX(vor)(v0, v1), vone));
                }
                for (uint32_t m = 0; m < m_blk; m++) {
                    size_t idx = (size_t)m * col_tiles + cg;
                    HVX_Vector d = HVX(vrmpybusv)(vlevel, j->v_seq4[idx]);
                    uint32_t rk = 32u;
                    d = HVX(vaddw)(d, HVX(vror)(d, rk)); rk = 16u;
                    d = HVX(vaddw)(d, HVX(vror)(d, rk)); rk = 8u;
                    d = HVX(vaddw)(d, HVX(vror)(d, rk)); rk = 4u;
                    d = HVX(vaddw)(d, HVX(vror)(d, rk));
                    float xs = j->xs_all[idx], bs = j->bias_all[idx];
                    a0[m] += s0 * ((float)HVX(extractw)(d, 0)  * xs + bs);
                    a1[m] += s1 * ((float)HVX(extractw)(d, 64) * xs + bs);
                }
            }
            for (uint32_t m = 0; m < m_blk; m++) {
                float *ym = j->y_out + (size_t)m * j->out_stride;
                if (j->accum) { ym[r] += a0[m]; ym[r+1u] += a1[m]; }
                else          { ym[r]  = a0[m]; ym[r+1u]  = a1[m]; }
            }
        }
    }
#else
    uint32_t bits = j->bits, group_bytes = j->group_bytes, plane_bytes = j->plane_bytes;
    for (uint32_t r = j->r_begin; r < j->r_end; r++) {
        uint32_t rt = r >> 6, lr = r & 63u;
        float a[8]; for (uint32_t m = 0; m < m_blk; m++) a[m] = 0.f;
        for (uint32_t cg = 0; cg < col_tiles; cg++) {
            const uint8_t *st = j->w_bytes + (size_t)(rt * col_tiles + cg) * total_st;
            const uint8_t *gp = st + lr * group_bytes;
            float sc = fp16_fast(read_u16_le(st + plane_bytes + lr * 2u));
            for (uint32_t m = 0; m < m_blk; m++) {
                size_t idx = (size_t)m * col_tiles + cg;
                const int8_t *ve = (const int8_t *)&j->v_even4[idx], *vo = (const int8_t *)&j->v_odd4[idx];
                int32_t dot = 0;
                if (j->fmt == 1u) {
                    for (uint32_t i = 0; i < 32u; i++)
                        dot += (int32_t)(gp[i] & 0x0Fu) * ve[i] + (int32_t)(gp[i] >> 4) * vo[i];
                } else {
                    for (uint32_t p = 0; p < bits; p++) {
                        int32_t part = 0;
                        for (uint32_t b = 0; b < 8u; b++)
                            for (uint32_t bit = 0; bit < 8u; bit++) {
                                uint32_t k = 8u * b + bit;
                                part += (int32_t)((gp[8u * p + b] >> bit) & 1u) * ((k & 1u) ? vo[k >> 1] : ve[k >> 1]);
                            }
                        dot += (int32_t)((uint32_t)part << p);
                    }
                }
                a[m] += sc * ((float)dot * j->xs_all[idx] + j->bias_all[idx]);
            }
        }
        for (uint32_t m = 0; m < m_blk; m++) {
            float *ym = j->y_out + (size_t)m * j->out_stride;
            if (j->accum) ym[r] += a[m]; else ym[r] = a[m];
        }
    }
#endif
}

static uint8_t g_stacks[5][16384] __attribute__((aligned(128)));
static GemmJob g_jobs[6];
static int g_pool_init, g_pool_gen, g_pool_done, g_pool_n_workers, g_worker_state[6];

static void pool_worker_main(void *arg) {
    uint32_t idx = (uint32_t)(uintptr_t)arg;
    if (!(qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0)) {
        __atomic_store_n(&g_worker_state[idx], -1, __ATOMIC_RELEASE);
        return;
    }
    int seen = __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE);
    __atomic_store_n(&g_worker_state[idx], 1, __ATOMIC_RELEASE);
    for (;;) {
        int gen; uint32_t spins = 0;
        while ((gen = __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE)) == seen) {
            if (spins < 4096u) { spins++; DMPAUSE(); }
            else if (qurt_futex_wait) qurt_futex_wait(&g_pool_gen, seen);
            else DMPAUSE();
        }
        seen = gen;
        gemm_run_slice(&g_jobs[idx]);
        __atomic_add_fetch(&g_pool_done, 1, __ATOMIC_RELEASE);
    }
}

static void ensure_pool_locked(void) {
    if (g_pool_init || !qurt_thread_create) { g_pool_init = 1; return; }
    int prio = (qurt_thread_get_id && qurt_thread_get_priority)
               ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
    if (prio < 1) prio = 1; else if (prio > 254) prio = 254;
    int spawned = 0;
    for (uint32_t t = 1; t <= 5u; t++) {
        uint32_t slot = (uint32_t)spawned + 1u;
        linfer_qurt_attr_t attr; byte_zero(&attr, sizeof attr);
        attr.name[0] = 'l'; attr.name[1] = 'w'; attr.name[2] = (char)('0' + slot);
        attr.priority = (uint16_t)prio; attr.bus_priority = 0xFFu; attr.timetest_id = 0xFFFEu;
        attr.stack_size = 16384u; attr.stack_addr = g_stacks[t - 1u];
        __atomic_store_n(&g_worker_state[slot], 0, __ATOMIC_RELAXED);
        unsigned int tid = 0;
        if (qurt_thread_create(&tid, &attr, pool_worker_main, (void *)(uintptr_t)slot) != 0) break;
        int st = 0;
        while ((st = __atomic_load_n(&g_worker_state[slot], __ATOMIC_ACQUIRE)) == 0) DMPAUSE();
        if (st == 1) spawned++; else break;
    }
    g_pool_n_workers = spawned; g_pool_init = 1;
}

static int gemm_supertiles(uint32_t fmt, uint32_t m_tokens, uint32_t rows, uint32_t cols,
                           uint32_t out_stride, uint32_t had_block, uint32_t accum,
                           const uint8_t *w_bytes, size_t w_len, const float *x_in, size_t x_len,
                           float *y_out, size_t y_len, void *vtcm, size_t vtcm_bytes) {
    if (fmt > 3u || !m_tokens || !rows || !cols || (rows & 63u) || (cols & 63u)) return -1;
    if (rows > 65536u || cols > 65536u || m_tokens > 4096u || out_stride < rows) return -2;
    if ((fmt == 0u && had_block != 0u) || (fmt >= 1u && had_block != 0u && had_block != 64u)) return -6;
    uint32_t bits = (fmt == 0u) ? 8u : (fmt == 1u) ? 4u : (fmt == 2u) ? 3u : 2u;
    float offset = (fmt == 0u) ? -128.f : (fmt == 1u) ? -8.f : (fmt == 2u) ? -4.f : -1.5f;
    uint32_t group_bytes = 8u * bits, plane_bytes = 64u * group_bytes, total_st = plane_bytes + 128u;
    uint32_t col_tiles = cols >> 6, row_tiles = rows >> 6;
    uint64_t need_w = (uint64_t)row_tiles * col_tiles * total_st, need_x = (uint64_t)m_tokens * cols * 4u;
    uint64_t need_y = ((uint64_t)(m_tokens - 1u) * out_stride + rows) * 4u;
    if ((uint64_t)w_len < need_w || (uint64_t)x_len < need_x || (uint64_t)y_len < need_y) return -3;
#ifdef __HEXAGON_ARCH__
    if (!qurt_hvx_lock || !qurt_hvx_unlock || qurt_hvx_lock(1) != 0) return -10;
#endif
    spin_lock(&g_pool_mu);
    ensure_pool_locked();
    uint32_t max_mb = (m_tokens < 8u) ? m_tokens : 8u, step_m;
    uint64_t x_cap = ((uint64_t)max_mb * cols * 4u + 127u) & ~127ULL;
    uint64_t vec_cap = (uint64_t)max_mb * col_tiles * 128u;
    uint64_t sc_cap = ((uint64_t)max_mb * col_tiles * 4u + 127u) & ~127ULL;
    float *x_work, *xs_all, *bias_all;
    HVX_Vector *v_even4, *v_odd4, *v_seq4;
    if (vtcm && ((uintptr_t)vtcm & 127u) == 0u &&
        (uint64_t)vtcm_bytes >= x_cap + 3u * vec_cap + 2u * sc_cap && col_tiles <= 1024u) {
        uint8_t *base = (uint8_t *)vtcm;
        x_work = (float *)base; v_even4 = (HVX_Vector *)(base + x_cap);
        v_odd4 = (HVX_Vector *)(base + x_cap + vec_cap); v_seq4 = (HVX_Vector *)(base + x_cap + 2u * vec_cap);
        xs_all = (float *)(base + x_cap + 3u * vec_cap); bias_all = (float *)((uint8_t *)xs_all + sc_cap);
        step_m = max_mb;
    } else if (col_tiles <= 64u && cols <= 4096u) {
        x_work = g_x_fallback; v_even4 = g_veven_fb; v_odd4 = g_vodd_fb; v_seq4 = g_vseq_fb;
        xs_all = g_xs_fallback; bias_all = g_bias_fallback; step_m = 1u;
    } else {
        spin_unlock(&g_pool_mu);
#ifdef __HEXAGON_ARCH__
        qurt_hvx_unlock();
#endif
        return -4;
    }
    uint32_t nw = (uint32_t)g_pool_n_workers, n_threads = 1u + nw, groups4 = rows >> 2;
    uint32_t per = u32_div(groups4 + n_threads - 1u, n_threads);
    for (uint32_t m0 = 0; m0 < m_tokens; m0 += step_m) {
        uint32_t mb = (m_tokens - m0 < step_m) ? (m_tokens - m0) : step_m;
        byte_copy(x_work, x_in + (size_t)m0 * cols, (size_t)mb * cols * 4u);
        for (uint32_t m = 0; m < mb; m++) {
            float *xm = x_work + (size_t)m * cols;
            if (had_block == 64u && fmt >= 1u)
                for (uint32_t cg = 0; cg < col_tiles; cg++) fwht64_inplace(xm + (cg << 6));
            for (uint32_t cg = 0; cg < col_tiles; cg++) {
                int32_t sx = 0; size_t idx = (size_t)m * col_tiles + cg;
                float xs = quant_x64_rep(xm + (cg << 6), (int8_t *)&v_even4[idx],
                                         (int8_t *)&v_odd4[idx], (int8_t *)&v_seq4[idx], &sx);
                xs_all[idx] = xs; bias_all[idx] = offset * (float)sx * xs;
            }
        }
        for (uint32_t t = 0; t < n_threads; t++) {
            uint32_t g0 = t * per, g1 = g0 + per;
            if (g0 > groups4) g0 = groups4;
            if (g1 > groups4) g1 = groups4;
            g_jobs[t] = (GemmJob){ fmt, bits, group_bytes, plane_bytes, total_st, mb, rows, col_tiles,
                                   out_stride, accum, w_bytes, v_even4, v_odd4, v_seq4, xs_all, bias_all,
                                   y_out + (size_t)m0 * out_stride, g0 << 2, g1 << 2 };
        }
        if (nw > 0u) {
            __atomic_store_n(&g_pool_done, 0, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_pool_gen, 1, __ATOMIC_RELEASE);
            if (qurt_futex_wake) qurt_futex_wake(&g_pool_gen, (int)nw);
        }
        gemm_run_slice(&g_jobs[0]);
        if (nw > 0u) while ((uint32_t)__atomic_load_n(&g_pool_done, __ATOMIC_ACQUIRE) < nw) DMPAUSE();
    }
    spin_unlock(&g_pool_mu);
#ifdef __HEXAGON_ARCH__
    qurt_hvx_unlock();
#endif
    return 0;
}

/* === Closed 8-Micro-Kernel CDSP Leaf ABI (linfer_abi.h; BF16 VTCM activation layout) === */

void linfer_vtcm_dma_transfer(void *vtcm_ptr, void *ddr_bank_base, int32_t bank_byte_offset,
                              int32_t byte_len, int32_t direction, int32_t submit_channel, int32_t wait_channel) {
    (void)submit_channel; (void)wait_channel;
    __atomic_add_fetch(&g_dma_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run || !vtcm_ptr || !ddr_bank_base || bank_byte_offset < 0 || byte_len <= 0) return;
    uint8_t *ddr = (uint8_t *)ddr_bank_base + (size_t)(uint32_t)bank_byte_offset;
    if (direction == 0) byte_copy(vtcm_ptr, ddr, (size_t)(uint32_t)byte_len);
    else if (direction == 1) byte_copy(ddr, vtcm_ptr, (size_t)(uint32_t)byte_len);
}

void linfer_hvx_rmsnorm_fwht(const void *vtcm_act_in, void *vtcm_act_out, const void *norm_weight_ptr,
                             void *vtcm_scratch, int32_t batch_tokens, int32_t hidden_dim,
                             int32_t eps_micro, int32_t mode_flags) {
    (void)vtcm_scratch;
    __atomic_add_fetch(&g_hvx_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run || !vtcm_act_in || !vtcm_act_out || !norm_weight_ptr ||
        batch_tokens <= 0 || hidden_dim <= 0 || hidden_dim > 4096) return;
    uint32_t B = (uint32_t)batch_tokens, D = (uint32_t)hidden_dim;
    float eps = (eps_micro > 0 ? (float)eps_micro : 1.0f) * 1e-6f, w_bias = (mode_flags & 1) ? 1.0f : 0.0f;
    const uint16_t *w = (const uint16_t *)norm_weight_ptr;
    spin_lock(&g_leaf_mu);
    for (uint32_t b = 0; b < B; b++) {
        const uint16_t *x = (const uint16_t *)vtcm_act_in + (size_t)b * D;
        uint16_t *y = (uint16_t *)vtcm_act_out + (size_t)b * D;
        float ss = 0.f;
        for (uint32_t i = 0; i < D; i++) { float v = bf16_to_f32(x[i]); g_leaf_tmp[i] = v; ss += v * v; }
        float inv = 1.0f / linfer_sqrtf(ss / (float)D + eps);
        for (uint32_t i = 0; i < D; i++) g_leaf_tmp[i] = g_leaf_tmp[i] * inv * (w_bias + bf16_to_f32(w[i]));
        if ((mode_flags & 2) && (D & 63u) == 0u)
            for (uint32_t cg = 0; cg < (D >> 6); cg++) fwht64_inplace(g_leaf_tmp + (cg << 6));
        for (uint32_t i = 0; i < D; i++) y[i] = f32_to_bf16(g_leaf_tmp[i]);
    }
    spin_unlock(&g_leaf_mu);
}

void linfer_hmx_gemm_qtile(const void *vtcm_act_in, const void *vtcm_super_tiles, void *vtcm_out,
                           int32_t m_tokens, int32_t n_cols, int32_t k_cols,
                           int32_t out_stride, int32_t quant_fmt, int32_t accumulate) {
    __atomic_add_fetch(&g_hmx_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run || !vtcm_act_in || !vtcm_super_tiles || !vtcm_out ||
        m_tokens <= 0 || n_cols <= 0 || k_cols <= 0 || out_stride < n_cols ||
        n_cols > 4096 || k_cols > 4096) return;
    uint32_t fmt = (uint32_t)quant_fmt & 0xFu, had = ((uint32_t)quant_fmt & 0x10u) ? 64u : 0u;
    uint32_t M = (uint32_t)m_tokens, N = (uint32_t)n_cols, K = (uint32_t)k_cols, S = (uint32_t)out_stride;
    if (fmt > 3u || (N & 63u) || (K & 63u)) return;
    uint32_t bits = (fmt == 0u) ? 8u : (fmt == 1u) ? 4u : (fmt == 2u) ? 3u : 2u;
    uint64_t w_len = (uint64_t)(N >> 6) * (K >> 6) * (64u * 8u * bits + 128u);
    if (w_len > 0x7FFFFFFFULL) return;
    spin_lock(&g_leaf_mu);
    for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
        uint32_t mb = (M - m0 < 8u) ? (M - m0) : 8u;
        const uint16_t *xin = (const uint16_t *)vtcm_act_in + (size_t)m0 * K;
        for (uint32_t i = 0; i < mb * K; i++) g_leaf_x[i] = bf16_to_f32(xin[i]);
        if (gemm_supertiles(fmt, mb, N, K, N, had, 0u, (const uint8_t *)vtcm_super_tiles, (size_t)w_len,
                            g_leaf_x, (size_t)mb * K * 4u, g_leaf_y, (size_t)mb * N * 4u, NULL, 0u) == 0) {
            for (uint32_t m = 0; m < mb; m++) {
                uint16_t *ym = (uint16_t *)vtcm_out + (size_t)(m0 + m) * S;
                const float *src = g_leaf_y + (size_t)m * N;
                for (uint32_t c = 0; c < N; c++)
                    ym[c] = f32_to_bf16(accumulate ? (bf16_to_f32(ym[c]) + src[c]) : src[c]);
            }
        }
    }
    spin_unlock(&g_leaf_mu);
}

int32_t linfer_hvx_moe_route_topk(const void *vtcm_router_logits, void *vtcm_out_exp_ids,
                                  void *vtcm_out_exp_weights, int32_t batch_tokens,
                                  int32_t num_experts, int32_t top_k, int32_t norm_topk_probs) {
    __atomic_add_fetch(&g_hvx_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run) return 0;
    if (!vtcm_router_logits || !vtcm_out_exp_ids || !vtcm_out_exp_weights ||
        batch_tokens <= 0 || num_experts <= 0 || num_experts > 1024 ||
        top_k <= 0 || top_k > num_experts || top_k > 64) return -1;
    uint32_t B = (uint32_t)batch_tokens, E = (uint32_t)num_experts, K = (uint32_t)top_k;
    int use_sig = (norm_topk_probs & 2) != 0, renorm = (norm_topk_probs & 1) != 0;
    spin_lock(&g_leaf_mu);
    float *probs = g_leaf_tmp;
    for (uint32_t b = 0; b < B; b++) {
        const float *logits = (const float *)vtcm_router_logits + (size_t)b * E;
        int32_t *out_ids = (int32_t *)vtcm_out_exp_ids + (size_t)b * K;
        float *out_w = (float *)vtcm_out_exp_weights + (size_t)b * K;
        if (use_sig) {
            for (uint32_t e = 0; e < E; e++) { float v = logits[e]; probs[e] = linfer_sigmoidf((v == v) ? v : -1e30f); }
        } else {
            float mx = -3.4e38f, s = 0.f;
            for (uint32_t e = 0; e < E; e++) { float v = logits[e]; if (v == v && v > mx) mx = v; }
            for (uint32_t e = 0; e < E; e++) { float v = logits[e]; probs[e] = linfer_expf(((v == v) ? v : -1e30f) - mx); s += probs[e]; }
            float inv_s = (s > 0.f) ? (1.0f / s) : 0.f;
            for (uint32_t e = 0; e < E; e++) probs[e] *= inv_s;
        }
        float top_sum = 0.f;
        for (uint32_t k = 0; k < K; k++) {
            uint32_t best_e = 0u; float best_p = -1.0f;
            for (uint32_t e = 0; e < E; e++) if (probs[e] > best_p) { best_p = probs[e]; best_e = e; }
            out_ids[k] = (int32_t)best_e; out_w[k] = best_p; top_sum += best_p; probs[best_e] = -2.0f;
        }
        if (renorm && top_sum > 0.f) {
            float inv_t = 1.0f / top_sum;
            for (uint32_t k = 0; k < K; k++) out_w[k] *= inv_t;
        }
    }
    spin_unlock(&g_leaf_mu);
    return 0;
}

void linfer_hvx_swiglu_fwht(const void *vtcm_gate_in, const void *vtcm_up_in, void *vtcm_interm_out,
                            void *vtcm_scratch, int32_t num_rows, int32_t interm_dim, int32_t fwht_mode) {
    (void)vtcm_scratch;
    __atomic_add_fetch(&g_hvx_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run || !vtcm_gate_in || !vtcm_up_in || !vtcm_interm_out ||
        num_rows <= 0 || interm_dim <= 0 || interm_dim > 4096) return;
    uint32_t R = (uint32_t)num_rows, D = (uint32_t)interm_dim;
    spin_lock(&g_leaf_mu);
    for (uint32_t r = 0; r < R; r++) {
        const uint16_t *g = (const uint16_t *)vtcm_gate_in + (size_t)r * D;
        const uint16_t *u = (const uint16_t *)vtcm_up_in + (size_t)r * D;
        uint16_t *o = (uint16_t *)vtcm_interm_out + (size_t)r * D;
        for (uint32_t i = 0; i < D; i++) g_leaf_tmp[i] = linfer_siluf(bf16_to_f32(g[i])) * bf16_to_f32(u[i]);
        if (fwht_mode != 0 && (D & 63u) == 0u)
            for (uint32_t cg = 0; cg < (D >> 6); cg++) fwht64_inplace(g_leaf_tmp + (cg << 6));
        for (uint32_t i = 0; i < D; i++) o[i] = f32_to_bf16(g_leaf_tmp[i]);
    }
    spin_unlock(&g_leaf_mu);
}

void linfer_hvx_hc_weighted_accum(void *vtcm_residual_inout, const void *vtcm_branch_in,
                                  const void *weights_or_inject, int32_t batch_tokens,
                                  int32_t dim, int32_t mode_flags) {
    __atomic_add_fetch(&g_hvx_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run || !vtcm_residual_inout || !vtcm_branch_in || batch_tokens <= 0 || dim <= 0) return;
    uint32_t B = (uint32_t)batch_tokens, D = (uint32_t)dim, S = (mode_flags == 4 && weights_or_inject) ? 4u : 1u;
    uint16_t *res = (uint16_t *)vtcm_residual_inout;
    const uint16_t *br = (const uint16_t *)vtcm_branch_in;
    const float *w = (const float *)weights_or_inject;
    for (uint32_t b = 0; b < B; b++)
        for (uint32_t s = 0; s < S; s++) {
            float ws = w ? w[b * S + s] : 1.0f;
            uint16_t *dst = res + ((size_t)b * S + s) * D;
            const uint16_t *src = br + (size_t)b * D;
            for (uint32_t i = 0; i < D; i++) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + ws * bf16_to_f32(src[i]));
        }
}

void linfer_hmx_deltanet_chunk(void *vtcm_state_1mb, void *vtcm_conv_state, const void *vtcm_qkv_z_ab,
                               const void *conv_a_dt_norm_w, void *vtcm_attn_out, const void *tree_parent_idx,
                               int32_t chunk_tokens, int32_t num_val_heads, int32_t num_qk_heads, int32_t head_dim) {
    (void)vtcm_conv_state; (void)conv_a_dt_norm_w;
    __atomic_add_fetch(&g_hmx_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run || !vtcm_state_1mb || !vtcm_qkv_z_ab || !vtcm_attn_out ||
        chunk_tokens <= 0 || num_val_heads <= 0 || num_qk_heads <= 0 || head_dim <= 0 || head_dim > 128) return;
    uint32_t T = (uint32_t)chunk_tokens, NV = (uint32_t)num_val_heads, NQK = (uint32_t)num_qk_heads;
    uint32_t D = (uint32_t)head_dim, DD = D * D;
    const int32_t *parents = (const int32_t *)tree_parent_idx;
    if (parents) for (uint32_t t = 0; t < T; t++) if (parents[t] < 0 || (uint32_t)parents[t] > t) return;
    int use_tree = (parents != NULL && T <= 8u);
    size_t tok_stride = (size_t)((2u * NQK + 2u * NV) * D + 2u * NV);
    spin_lock(&g_leaf_mu);
    float *qf = g_leaf_tmp, *kf = qf + 128, *vf = kf + 128, *sk = vf + 128;
    for (uint32_t hv = 0; hv < NV; hv++) {
        uint32_t hqk = u32_div(hv * NQK, NV);
        uint16_t *S = (uint16_t *)vtcm_state_1mb + (size_t)hv * DD;
        for (uint32_t t = 0; t < T; t++) {
            if (use_tree && (uint32_t)parents[t] < t) byte_copy(S, g_dn_tree[(uint32_t)parents[t]], (size_t)DD * 2u);
            const uint16_t *in_t = (const uint16_t *)vtcm_qkv_z_ab + (size_t)t * tok_stride;
            const uint16_t *qb = in_t + (size_t)hqk * D, *kb = in_t + (size_t)(NQK + hqk) * D;
            const uint16_t *vb = in_t + (size_t)(2u * NQK + hv) * D, *zb = in_t + (size_t)(2u * NQK + NV + hv) * D;
            const uint16_t *dec_b = in_t + (size_t)(2u * NQK + 2u * NV) * D;
            float decay = bf16_to_f32(dec_b[hv]), beta = bf16_to_f32(dec_b[NV + hv]);
            uint16_t *out_h = (uint16_t *)vtcm_attn_out + ((size_t)t * NV + hv) * D;
            for (uint32_t i = 0; i < D; i++) { qf[i] = bf16_to_f32(qb[i]); kf[i] = bf16_to_f32(kb[i]); vf[i] = bf16_to_f32(vb[i]); }
            for (uint32_t i = 0; i < D; i++) {
                float acc = 0.f; const uint16_t *Si = S + (size_t)i * D;
                for (uint32_t j = 0; j < D; j++) acc += bf16_to_f32(Si[j]) * kf[j];
                sk[i] = acc;
            }
            for (uint32_t i = 0; i < D; i++) {
                float ui = beta * (vf[i] - decay * sk[i]), o_acc = 0.f;
                uint16_t *Si = S + (size_t)i * D;
                for (uint32_t j = 0; j < D; j++) {
                    uint16_t sb = f32_to_bf16(decay * bf16_to_f32(Si[j]) + ui * kf[j]);
                    Si[j] = sb; o_acc += bf16_to_f32(sb) * qf[j];
                }
                float z = bf16_to_f32(zb[i]);
                out_h[i] = f32_to_bf16((z == 0.f) ? o_acc : (o_acc * linfer_siluf(z)));
            }
            if (use_tree) byte_copy(g_dn_tree[t], S, (size_t)DD * 2u);
        }
    }
    spin_unlock(&g_leaf_mu);
}

static void rope64_rmsnorm256(float *v, const uint16_t *src, const float *cs_b) {
    for (uint32_t i = 0; i < 256u; i++) v[i] = bf16_to_f32(src[i]);
    if (cs_b) {
        const float *sin_b = cs_b + 32u;
        for (uint32_t p = 0; p < 32u; p++) {
            float x0 = v[2u * p], x1 = v[2u * p + 1u];
            v[2u * p] = x0 * cs_b[p] - x1 * sin_b[p]; v[2u * p + 1u] = x0 * sin_b[p] + x1 * cs_b[p];
        }
    }
    float ss = 0.f;
    for (uint32_t i = 0; i < 256u; i++) ss += v[i] * v[i];
    float inv = 1.0f / linfer_sqrtf(ss * (1.0f / 256.0f) + 1e-6f);
    for (uint32_t i = 0; i < 256u; i++) v[i] *= inv;
}

void linfer_hvx_qsa_block4_flash(const void *vtcm_q_and_gate, const void *vtcm_kv_new, void *ddr_kv_cache,
                                 const void *cos_sin_qk_norm, const void *active_blocks, const void *tree_mask,
                                 void *vtcm_scratch, void *vtcm_attn_out,
                                 int32_t batch_tokens, int32_t kv_seq_len, int32_t max_active_blocks) {
    (void)vtcm_scratch;
    __atomic_add_fetch(&g_hvx_calls, 1u, __ATOMIC_RELAXED);
    if (g_probe_dry_run || !vtcm_q_and_gate || !vtcm_kv_new || !ddr_kv_cache || !vtcm_attn_out ||
        batch_tokens <= 0 || kv_seq_len < 0 || max_active_blocks < 0) return;
    const uint32_t NQ = 16u, NKV = 2u, D = 256u, KV_STRIDE = 4u * 256u;
    uint32_t B = (uint32_t)batch_tokens, L0 = (uint32_t)kv_seq_len, NB = (uint32_t)max_active_blocks, total_kv = L0 + B;
    const float *cs = (const float *)cos_sin_qk_norm;
    const int32_t *blks = (const int32_t *)active_blocks;
    const uint8_t *mask = (const uint8_t *)tree_mask;
    uint16_t *kv_base = (uint16_t *)ddr_kv_cache;
    spin_lock(&g_leaf_mu);
    float *kf = g_leaf_tmp, *q_rot = kf + 256, *acc = q_rot + 256;
    for (uint32_t b = 0; b < B; b++) {
        const uint16_t *kn_in = (const uint16_t *)vtcm_kv_new + (size_t)b * KV_STRIDE, *vn_in = kn_in + NKV * D;
        uint16_t *slot = kv_base + (size_t)(L0 + b) * KV_STRIDE;
        for (uint32_t hkv = 0; hkv < NKV; hkv++) {
            rope64_rmsnorm256(kf, kn_in + (size_t)hkv * D, cs ? (cs + (size_t)b * 64u) : NULL);
            uint16_t *kd = slot + (size_t)hkv * D, *vd = slot + (size_t)(NKV + hkv) * D;
            for (uint32_t i = 0; i < D; i++) { kd[i] = f32_to_bf16(kf[i]); vd[i] = vn_in[hkv * D + i]; }
        }
    }
    for (uint32_t b = 0; b < B; b++) {
        const uint16_t *qg_b = (const uint16_t *)vtcm_q_and_gate + (size_t)b * (2u * NQ * D), *g_b = qg_b + NQ * D;
        uint16_t *out_b = (uint16_t *)vtcm_attn_out + (size_t)b * (NQ * D);
        for (uint32_t hq = 0; hq < NQ; hq++) {
            uint32_t hkv = hq >> 3;
            rope64_rmsnorm256(q_rot, qg_b + (size_t)hq * D, cs ? (cs + (size_t)b * 64u) : NULL);
            for (uint32_t i = 0; i < D; i++) acc[i] = 0.f;
            float m_run = -1e30f, l_run = 0.f;
            uint32_t n_iter = blks ? NB : ((total_kv + 3u) >> 2);
            for (uint32_t bi = 0; bi < n_iter; bi++) {
                int32_t blk_id = blks ? blks[bi] : (int32_t)bi;
                if (blk_id < 0) continue;
                for (uint32_t t = 0; t < 4u; t++) {
                    uint32_t pos = (uint32_t)blk_id * 4u + t;
                    if (pos >= total_kv) continue;
                    if (pos >= L0 && !(mask ? (mask[b * B + (pos - L0)] != 0u) : ((pos - L0) <= b))) continue;
                    const uint16_t *slot = kv_base + (size_t)pos * KV_STRIDE;
                    const uint16_t *kp = slot + (size_t)hkv * D, *vp = slot + (size_t)(NKV + hkv) * D;
                    float dot = 0.f;
                    for (uint32_t i = 0; i < D; i++) dot += q_rot[i] * bf16_to_f32(kp[i]);
                    float score = dot * 0.0625f, m_new = (score > m_run) ? score : m_run;
                    float alpha = linfer_expf(m_run - m_new), p = linfer_expf(score - m_new);
                    m_run = m_new; l_run = l_run * alpha + p;
                    for (uint32_t i = 0; i < D; i++) acc[i] = acc[i] * alpha + p * bf16_to_f32(vp[i]);
                }
            }
            float inv_l = (l_run > 0.f) ? (1.0f / l_run) : 0.f;
            const uint16_t *gs = g_b + (size_t)hq * D;
            uint16_t *od = out_b + (size_t)hq * D;
            for (uint32_t i = 0; i < D; i++) od[i] = f32_to_bf16(acc[i] * inv_l * linfer_sigmoidf(bf16_to_f32(gs[i])));
        }
    }
    spin_unlock(&g_leaf_mu);
}

static void doorbell_done(DoorbellState *db, uint32_t seq, uint32_t rc) {
    db->rc = rc; __atomic_store_n(&db->done_seq, seq, __ATOMIC_RELEASE);
}

static int doorbell_moe_pairs(DoorbellState *db, uint8_t *arena, size_t arena_len, void *vtcm, size_t vtcm_bytes) {
    uint32_t fmt = db->fmt, H = db->rows, E = db->cols, had = db->had_block;
    uint32_t n_pairs = db->pad[0], tot_y = db->pad[1];
    uint64_t w64 = db->w_off, x64 = db->x_off, y64 = db->y_off, alen = arena_len;
    if (fmt > 3u || !H || !E || (H & 63u) || (E & 63u)) return -1;
    if (H > 4096u || E > 4096u) return -2;
    if ((fmt == 0u && had != 0u) || (fmt >= 1u && had != 0u && had != 64u)) return -6;
    if (!n_pairs || n_pairs > 8u || !tot_y || tot_y > 8u || ((w64 | x64 | y64) & 3u) ||
        w64 > alen || x64 > alen || y64 > alen ||
        (uint64_t)n_pairs * sizeof(MoePairDesc) > alen - w64 ||
        (uint64_t)tot_y * H > (alen - y64) / 4u) return -7;
    uint64_t y_end = y64 + (uint64_t)tot_y * H * 4u, w_end = w64 + (uint64_t)n_pairs * sizeof(MoePairDesc);
    if (y64 < w_end && w64 < y_end) return -7;
    MoePairDesc descs[8];
    byte_copy(descs, arena + w64, (size_t)n_pairs * sizeof(MoePairDesc));
    uint32_t bits = (fmt == 0u) ? 8u : (fmt == 1u) ? 4u : (fmt == 2u) ? 3u : 2u;
    uint32_t tst = 64u * 8u * bits + 128u, gu_rows = 2u * E;
    uint64_t need_gu = (uint64_t)(gu_rows >> 6) * (H >> 6) * tst;
    uint64_t need_dn = (uint64_t)(H >> 6) * (E >> 6) * tst;
    for (uint32_t k = 0; k < n_pairs; k++) {
        uint32_t mb = descs[k].mb, xr = descs[k].x_row, yr = descs[k].y_row;
        uint64_t gu64 = descs[k].gu_off, dn64 = descs[k].dn_off;
        if (!mb || mb > 8u || yr + mb > tot_y || ((gu64 | dn64) & 3u) ||
            gu64 >= alen || dn64 >= alen ||
            (uint64_t)(xr + mb) * H > (alen - x64) / 4u) return -7;
        uint64_t x0 = x64 + (uint64_t)xr * H * 4u, x1 = x0 + (uint64_t)mb * H * 4u;
        if (y64 < x1 && x0 < y_end) return -7;
        if (need_gu > alen - gu64 || need_dn > alen - dn64) return -3;
        if ((y64 < gu64 + need_gu && gu64 < y_end) || (y64 < dn64 + need_dn && dn64 < y_end)) return -7;
    }
    float *gu_buf, *mid_buf;
    size_t sub_vtcm = 0u;
    int locked = 0, rc = 0;
    if (vtcm && ((uintptr_t)vtcm & 127u) == 0u && vtcm_bytes >= (2u << 20)) {
        gu_buf = (float *)((uint8_t *)vtcm + (1u << 20));
        mid_buf = gu_buf + 8u * 8192u;
        sub_vtcm = 1u << 20;
    } else {
        spin_lock(&g_leaf_mu);
        locked = 1;
        gu_buf = g_moe_gu;
        mid_buf = g_moe_mid;
    }
    uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
    for (uint32_t k = 0; k < n_pairs; k++) {
        uint32_t mb = descs[k].mb;
        const float *xk = (const float *)(arena + x64) + (size_t)descs[k].x_row * H;
        float *yk = (float *)(arena + y64) + (size_t)descs[k].y_row * H;
        rc = gemm_supertiles(fmt, mb, gu_rows, H, gu_rows, had, 0u,
                             arena + descs[k].gu_off, arena_len - (size_t)descs[k].gu_off,
                             xk, (size_t)mb * H * 4u, gu_buf, (size_t)mb * gu_rows * 4u, vtcm, sub_vtcm);
        if (rc != 0) break;
        for (uint32_t m = 0; m < mb; m++) {
            const float *g = gu_buf + (size_t)m * gu_rows;
            float *mid = mid_buf + (size_t)m * E;
            for (uint32_t i = 0; i < E; i++) mid[i] = linfer_siluf(g[i]) * g[E + i];
        }
        rc = gemm_supertiles(fmt, mb, H, E, H, had, 0u,
                             arena + descs[k].dn_off, arena_len - (size_t)descs[k].dn_off,
                             mid_buf, (size_t)mb * E * 4u, yk, (size_t)mb * H * 4u, vtcm, sub_vtcm);
        if (rc != 0) break;
    }
    uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
    if (locked) spin_unlock(&g_leaf_mu);
    db->ticks = t1 - t0;
    return rc;
}

static int doorbell_loop(DoorbellState *db, uint8_t *arena, size_t arena_len) {
    cdsp_vote_burst();
    void *vtcm = (HAP_request_VTCM && HAP_release_VTCM) ? HAP_request_VTCM(8u << 20, 1u) : NULL;
    size_t vtcm_bytes = vtcm ? (8u << 20) : 0u;
    uint32_t seen = __atomic_load_n(&db->done_seq, __ATOMIC_ACQUIRE), idle = 0;
    /* A preposted command is synchronous. Empty slots retain persistent polling. */
    int single = seen != __atomic_load_n(&db->seq, __ATOMIC_ACQUIRE);
    for (;;) {
        uint32_t seq = __atomic_load_n(&db->seq, __ATOMIC_ACQUIRE);
        if (seq == seen) { if (++idle > 1000000u) break; DMPAUSE(); continue; }
        idle = 0; seen = seq;
        uint32_t cmd = db->cmd;
        if (cmd == 0xFFFFFFFFu) { doorbell_done(db, seq, 0u); break; }
        if (cmd == 3u) {
            int rc = doorbell_moe_pairs(db, arena, arena_len, vtcm, vtcm_bytes);
            doorbell_done(db, seq, (uint32_t)rc);
            if (single) break;
            continue;
        }
        if (cmd != 1u && cmd != 2u) { doorbell_done(db, seq, (uint32_t)-11); if (single) break; continue; }
        uint32_t fmt = db->fmt, rows = db->rows, cols = db->cols, had_block = db->had_block;
        uint32_t m_tok = (cmd == 2u) ? db->pad[0] : 1u, accum = (cmd == 2u) ? (db->pad[1] & 1u) : 0u;
        uint64_t w64 = db->w_off, x64 = db->x_off, y64 = db->y_off;
        uint64_t rows64 = rows, cols64 = cols, m64 = m_tok, alen = arena_len;
        int bad = (m64 == 0u || m64 > 4096u) || ((w64 | x64 | y64) & 3u) || rows64 > 65536u || cols64 > 65536u ||
                  w64 >= alen || x64 > alen || y64 > alen ||
                  cols64 * m64 > (alen - x64) / 4u || rows64 * m64 > (alen - y64) / 4u;
        if (bad) { doorbell_done(db, seq, (uint32_t)-7); if (single) break; continue; }
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        int rc = gemm_supertiles(fmt, m_tok, rows, cols, rows, had_block, accum,
                                 arena + w64, arena_len - (size_t)w64,
                                 (const float *)(arena + x64), (size_t)(cols64 * m64 * 4u),
                                 (float *)(arena + y64), (size_t)(rows64 * m64 * 4u), vtcm, vtcm_bytes);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        db->ticks = t1 - t0;
        doorbell_done(db, seq, (uint32_t)rc);
        if (single) break;
    }
    if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
    return 0;
}

int linfer_cdsp_skel_handle_invoke(uint64_t _h, uint32_t sc, remote_arg *pra) {
    (void)_h;
    uint32_t method = (sc >> 24) & 0xffu, n_in = (sc >> 16) & 0xffu, n_out = (sc >> 8) & 0xffu;
    if (method == 0u && n_out >= 1u && pra && pra[n_in].buf.pv &&
        pra[n_in].buf.nLen >= 8u * sizeof(uint32_t) && (((uintptr_t)pra[n_in].buf.pv & 3u) == 0u)) {
        cdsp_vote_burst();
        spin_lock(&g_pool_mu); ensure_pool_locked(); spin_unlock(&g_pool_mu);
        uint32_t *out = (uint32_t *)pra[n_in].buf.pv;
        uint32_t hvx_units = qurt_hvx_get_units ? (uint32_t)qurt_hvx_get_units() : 0u, vtcm_ok = 0u;
        void *vtcm = (HAP_request_VTCM && HAP_release_VTCM) ? HAP_request_VTCM(8u << 20, 1u) : NULL;
        if (vtcm) vtcm_ok = 1u;
        int32_t rc_sum = 0;
        g_dma_calls = g_hmx_calls = g_hvx_calls = 0u;
        if (vtcm) {
            g_probe_dry_run = 1u;
            rc_sum = linfer_cdsp_moe_pingpong(vtcm, NULL, NULL, NULL);
            rc_sum += linfer_cdsp_deltanet_chunk(vtcm, NULL, NULL);
            rc_sum += linfer_cdsp_qsa_block4_flash(vtcm, NULL, NULL, NULL, NULL);
            g_probe_dry_run = 0u;
            if (HAP_release_VTCM) HAP_release_VTCM(vtcm);
        }
        out[0] = 0x4C494E46u; out[1] = 0x79u; out[2] = hvx_units; out[3] = vtcm_ok;
        out[4] = g_dma_calls; out[5] = g_hmx_calls; out[6] = g_hvx_calls; out[7] = (uint32_t)rc_sum;
        return 0;
    }
    if (method == 1u) {
        if (n_in != 3u || n_out != 2u || !pra || !pra[0].buf.pv || pra[0].buf.nLen < 16u ||
            !pra[1].buf.pv || !pra[2].buf.pv || !pra[3].buf.pv || !pra[4].buf.pv ||
            pra[4].buf.nLen < 8u || ((uintptr_t)pra[0].buf.pv & 3u) || ((uintptr_t)pra[2].buf.pv & 3u) ||
            ((uintptr_t)pra[3].buf.pv & 3u) || ((uintptr_t)pra[4].buf.pv & 7u)) return -5;
        cdsp_vote_burst();
        const uint32_t *meta = (const uint32_t *)pra[0].buf.pv;
        void *vtcm = (HAP_request_VTCM && HAP_release_VTCM) ? HAP_request_VTCM(8u << 20, 1u) : NULL;
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        int rc = gemm_supertiles(meta[0], 1u, meta[1], meta[2], meta[1], meta[3], 0u,
                                 (const uint8_t *)pra[1].buf.pv, pra[1].buf.nLen,
                                 (const float *)pra[2].buf.pv, pra[2].buf.nLen,
                                 (float *)pra[3].buf.pv, pra[3].buf.nLen, vtcm, vtcm ? (8u << 20) : 0u);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0u;
        if (vtcm && HAP_release_VTCM) HAP_release_VTCM(vtcm);
        ((uint64_t *)pra[4].buf.pv)[0] = t1 - t0;
        return rc;
    }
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
