// Fixed offline fixtures. Decode one code at a time independently of lane_dot.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../cuda/projection.cu"
#ifdef NDEBUG
#error "This test requires assertions"
#endif

static unsigned seed = 42;
static unsigned char sample(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 24;
}

static float reference(const unsigned char *matrix, const signed char *x,
        const float *xs, const float *bias, unsigned bits, unsigned groups, unsigned row) {
    float result = 0;
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned char *tile = matrix + (row / 64 * groups + g) * (512 * bits + 128);
        const unsigned char *p = tile + (row % 64) * 8 * bits;
        _Float16 scale;
        memcpy(&scale, tile + 512 * bits + row % 64 * 2, 2);
        int dot = 0;
        for (unsigned j = 0; j < 64; ++j) {
            unsigned code = 0;
            if (bits == 4) code = (p[j / 2] >> (j % 2 * 4)) & 15;
            else for (unsigned b = 0; b < bits; ++b)
                code |= ((p[b * 8 + j / 8] >> (j % 8)) & 1u) << b;
            dot += (int)code * x[g * 64 + j];
        }
        result += (float)scale * (dot * xs[g] + bias[g]);
    }
    return result;
}

static void fixture(unsigned bits, unsigned rows, unsigned cols, unsigned gap) {
    enum { experts = 3, inputs = 4, hits = 7 };
    const unsigned routes[2 * hits] = {2,3, 0,1, 1,0, 0,3, 2,3, 2,2, 1,1};
    unsigned groups = (cols + 63) / 64, payload = 512 * bits;
    unsigned size = ((rows + 63) / 64) * groups * (payload + 128);
    unsigned pitch = size + gap, bytes = pitch * (experts - 1) + size;
    unsigned char *w = malloc(bytes);
    signed char *x = malloc(inputs * groups * 64);
    float *xs = malloc(inputs * groups * sizeof(float)), *bias = malloc(inputs * groups * sizeof(float));
    float *out = malloc((rows * hits + 2) * sizeof(float));
    assert(w && x && xs && bias && out);
    memset(w, 0xff, bytes);
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned i = 0; i < size; i += payload + 128) {
            unsigned char *tile = w + e * pitch + i;
            for (unsigned j = 0; j < payload; ++j) tile[j] = sample();
            for (unsigned j = 0; j < 128; j += 2) {
                tile[payload+j] = sample();
                tile[payload+j+1] = j == 2 ? 0 : 0x20 | (sample() & 0x9f);
            }
        }
    float offset = bits == 2 ? -1.5f : -(float)(1u << (bits - 1));
    for (unsigned i = 0; i < inputs * groups; ++i) {
        int sum = 0;
        for (unsigned j = 0; j < 64; ++j) {
            int active = i >= groups && i % groups * 64 + j < cols;
            signed char v = active ? (int)sample() - 128 : 0;
            x[i * 64 + j] = v;
            sum += v;
        }
        xs[i] = (1.f + sample()) / 8192.f;
        bias[i] = offset * sum * xs[i];
    }
    memset(out, 0xff, (rows * hits + 2) * sizeof(float));
    out[0] = out[rows * hits + 1] = 123.f;
    for (unsigned h = 0; h < hits; ++h) {
        unsigned e = routes[2*h], i = routes[2*h+1] * groups;
        for (unsigned r = 0; r < rows; ++r) {
            assert(grouped_projection_row(w, x, xs, bias, out + 1, routes, bits, rows, groups,
                                          inputs, experts, hits, pitch, bytes, r, h, 0));
            float want = reference(w + e * pitch, x + 64 * i, xs + i, bias + i, bits, groups, r);
            assert(!memcmp(&want, out + 1 + h * rows + r, sizeof(float)));
        }
    }
    assert(out[0] == 123.f && out[rows * hits + 1] == 123.f);
    unsigned meta[] = {bits, rows, cols, inputs, experts, hits, pitch, bytes};
    assert(fwrite(meta, sizeof(meta), 1, stdout) == 1);
    assert(fwrite(out + 1, sizeof(float), rows * hits, stdout) == rows * hits);
    free(out); free(bias); free(xs); free(x); free(w);
}

static void invalid(void) {
    unsigned char w[1152] = {0};
    signed char x[64] = {0};
    float xs = 1, bias = 0, y = 123;
    unsigned routes[2] = {0, 0};
    // Arguments after routes are bits, rows, groups, inputs, experts, hits,
    // pitch, bytes, row, hit and lane. HQ2 takes 1152 bytes per tile.
#define REJECT(...) assert(!grouped_projection_row(w, x, &xs, &bias, &y, routes, __VA_ARGS__))
    REJECT(5, 1, 1, 1, 1, 1, 1152, 1152, 0, 0, 0);
    REJECT(2, 0, 1, 1, 1, 1, 1152, 1152, 0, 0, 0);
    REJECT(2, 1, 0, 1, 1, 1, 1152, 1152, 0, 0, 0);
    REJECT(2, 1, 1, 0, 1, 1, 1152, 1152, 0, 0, 0);
    REJECT(2, 1, 1, 1, 0, 1, 1152, 1152, 0, 0, 0);
    REJECT(2, 1, 1, 1, 1, 0, 1152, 1152, 0, 0, 0);
    REJECT(2, 65537, 1, 1, 1, 1, 2000000, 2000000, 0, 0, 0);
    REJECT(2, 1, 1025, 1, 1, 1, 2000000, 2000000, 0, 0, 0);
    REJECT(2, 1, 1, 65536, 1, 1, 1152, 1152, 0, 0, 0);
    REJECT(2, 1, 1, 1, 1025, 1, 1152, 2000000, 0, 0, 0);
    REJECT(2, 1, 1, 1, 1, 65536, 1152, 1152, 0, 0, 0);
    REJECT(2, 1, 1, 1, 1, 1, 1152, 1152, 1, 0, 0);
    REJECT(2, 1, 1, 1, 1, 1, 1152, 1152, 0, 1, 0);
    REJECT(2, 1, 1, 1, 1, 1, 1152, 1152, 0, 0, 32);
    REJECT(2, 1, 1, 1, 1, 1, 1151, 1152, 0, 0, 0);
    REJECT(2, 1, 1, 1, 1, 1, 1152, 1151, 0, 0, 0);
    REJECT(2, 1, 1, 1, 3, 1, 1280, 3711, 0, 0, 0);
    REJECT(2, 1, 1, 1, 3, 1, 1ULL << 63, ~0ULL, 0, 0, 0);
    REJECT(8, 65536, 1024, 1, 1, 1, 0xffffffffu, 0xffffffffu, 0, 0, 0);
    routes[0] = 1;
    REJECT(2, 1, 1, 1, 1, 1, 1152, 1152, 0, 0, 0);
    routes[0] = 0; routes[1] = 1;
    REJECT(2, 1, 1, 1, 1, 1, 1152, 1152, 0, 0, 0);
#undef REJECT
    assert(!grouped_projection_row(w, x, &xs, &bias, &y, NULL, 2, 1, 1, 1, 1, 1, 1152, 1152, 0, 0, 0));
    assert(y == 123);
}

int main(void) {
    invalid();
    const unsigned bits[] = {2, 3, 4, 8};
    for (unsigned i = 0; i < 4; ++i) {
        fixture(bits[i], 1, 1, 0);
        fixture(bits[i], 64, 64, 128);
        fixture(bits[i], 67, 129, 13);
        fixture(bits[i], 1024, 2048, 0);
        fixture(bits[i], 2048, 512, 4096);
    }
    return fflush(stdout) != 0;
}
