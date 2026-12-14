// One warp per (token, output row). Inputs are quant_act_tiles outputs.
#ifdef __CUDA_ARCH__
#define INLINE static __attribute__((device, always_inline)) inline
#else
#define INLINE static inline
#endif

INLINE int lane_dot(const unsigned char *p, const signed char *x, unsigned bits, unsigned lane) {
    int a, b;
    if (bits == 4) {
        a = p[lane] & 15;
        b = p[lane] >> 4;
    } else {
        unsigned pair = p[lane >> 2] >> ((lane & 3) * 2);
        a = pair & 1;
        b = (pair >> 1) & 1;
        for (unsigned plane = 1; plane < bits; ++plane) {
            pair = p[plane * 8 + (lane >> 2)] >> ((lane & 3) * 2);
            a |= (pair & 1) << plane;
            b |= ((pair >> 1) & 1) << plane;
        }
    }
    return a * x[2 * lane] + b * x[2 * lane + 1];
}

INLINE float half_scale(const unsigned char *p) {
    unsigned short h = p[0] | (p[1] << 8);
#ifdef __CUDA_ARCH__
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#else
    _Float16 f;
    __builtin_memcpy(&f, &h, sizeof(h));
    return (float)f;
#endif
}

INLINE void projection_row(const unsigned char *w, const signed char *x,
                           const float *xs, const float *bias, float *y,
                           unsigned bits, unsigned rows, unsigned groups,
                           unsigned row, unsigned token, unsigned lane) {
    unsigned payload = 512 * bits, local = row & 63;
    float sum = 0;
    for (unsigned g = 0; g < groups; ++g) {
        unsigned i = token * groups + g;
        unsigned long long tile = (row / 64) * groups + g;
        const unsigned char *base = w + tile * (payload + 128);
        const unsigned char *p = base + local * (8 * bits);
#ifdef __CUDA_ARCH__
        int dot = lane_dot(p, x + 64 * i, bits, lane);
        for (unsigned step = 16; step; step >>= 1) {
            int other;
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                : "=r"(other) : "r"(dot), "r"(step));
            dot += other;
        }
#else
        int dot = 0;
        for (unsigned j = 0; j < 32; ++j) dot += lane_dot(p, x + 64 * i, bits, j);
#endif
        if (!lane) sum += half_scale(base + payload + 2 * local) * (dot * xs[i] + bias[i]);
    }
    if (!lane) y[token * rows + row] = sum;
}

#ifdef __CUDA_ARCH__
extern "C" __attribute__((global)) void linfer_projection(
        const unsigned char *w, const signed char *x, const float *xs,
        const float *bias, float *y, unsigned bits, unsigned rows,
        unsigned groups, unsigned tokens) {
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    unsigned row = 4 * __nvvm_read_ptx_sreg_ctaid_x() + tid / 32;
    unsigned token = __nvvm_read_ptx_sreg_ctaid_y();
    if (__nvvm_read_ptx_sreg_ntid_x() != 128 || row >= rows || token >= tokens ||
        rows > 300000 || tokens > 4096 || groups > 1024 || !groups ||
        (bits != 2 && bits != 3 && bits != 4 && bits != 8)) return;
    projection_row(w, x, xs, bias, y, bits, rows, groups, row, token, tid & 31);
}
#endif
#undef INLINE
