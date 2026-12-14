/* Run the same host dispatcher twice per case, toggling detection in this
   single-threaded test process only. No test hooks in the production ABI. */
#include "../c/linfer_host_shim.c"
#include <time.h>
#include <assert.h>
#ifdef NDEBUG
#error Assertions required
#endif
#if defined(LINFER_ARM_DOT)
static int i8mm;
static uint32_t seed = 42;
static uint8_t sample_byte(void) {
    seed = seed * 1664525u + 1013904223u;
    return (uint8_t)(seed >> 24);
}
static uint64_t nanos(void) {
    struct timespec t;
    assert(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
    return 1000000000ULL * (uint64_t)t.tv_sec + t.tv_nsec;
}
static void compare(uint32_t bits, uint32_t m, uint32_t rows, uint32_t ct, int rounds) {
    uint32_t gb = bits * 8, pb = gb * 64, tile = pb + 128;
    size_t tiles = ((rows + 63) / 64) * ct, n = m * ct;
    uint8_t *w = malloc(tiles * tile);
    int8_t *x = malloc(n * 64);
    float *sc = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float));
    size_t out = m * rows * sizeof(float);
    float *y[2] = {malloc(out), malloc(out)};
    assert(w && x && sc && b && y[0] && y[1]);
    for (size_t t = 0; t < tiles; t++) {
        uint8_t *p = w + t * tile;
        for (size_t i = 0; i < pb; i++) p[i] = sample_byte();
        memset(p, 0xff, gb);
        memset(p + gb, 0, gb);
        for (size_t i = pb; i < tile; i += 2) {
            p[i] = sample_byte(); p[i + 1] = 0x20 + (sample_byte() & 15);
        }
    }
    for (size_t i = 0; i < n; i++) {
        sc[i] = (1.f + sample_byte()) / 251.f;
        b[i] = (sample_byte() - 128.f) / 23.f;
        for (int j = 0; j < 64; j++)
            x[64*i+j] = i == 0 ? -128 : i == 1 ? 127 : (int8_t)sample_byte();
    }
    uint32_t fmt = bits == 8 ? 0 : 5 - bits;
    HostGemmCtx c = {3 - fmt, fmt, bits, gb, pb, tile, m, rows, ct * 64, ct,
                     w, NULL, sc, b, x, NULL};
    for (int r = 0; r <= rounds; ++r) {
        uint64_t times[2];
        for (int trial = 0; trial < 2; ++trial) {
            int fast = trial ^ (r & 1);
            g_use_dot = i8mm || fast;
#ifdef LINFER_ARM_I8MM
            g_use_i8mm = i8mm && fast;
#endif
            c.y_out = y[fast];
            memset(c.y_out, fast ? 0x5a : 0xa5, out);
            uint64_t start = nanos();
            for (unsigned shard = 0; shard < 3; shard++) host_gemm_par(&c, shard, 3);
            times[fast] = nanos() - start;
        }
        assert(!memcmp(y[0], y[1], out));
        if (r) printf("{\"bits\":%u,\"tokens\":%u,\"rows\":%u,\"cols\":%u,"
                     "\"round\":%d,\"%s_ns\":%llu,\"%s_ns\":%llu}\n",
                     bits,m,rows,ct*64,r,i8mm ? "sdot" : "neon",(unsigned long long)times[0],
                     i8mm ? "usdot" : "sdot",(unsigned long long)times[1]);
    }
    free(w); free(x); free(sc); free(b); free(y[0]); free(y[1]);
}
#endif
int main(int argc, char **argv) {
#if defined(LINFER_ARM_DOT)
    pthread_once(&g_gemm_once, gemm_init_once);
    if (!g_use_dot) return 77;
    assert(argc == 1 || (argc == 2 && !strcmp(argv[1], "--bench")));
#ifdef LINFER_ARM_I8MM
    int available = g_use_i8mm;
#endif
    for (unsigned bits = 2; bits <= 8; bits = bits < 4 ? bits+1 : bits*2) {
        for (unsigned m = 1; m <= 18; m++) compare(bits,m,67,3,0);
        if (argc == 2) {
            compare(bits,1,1024,32,21);
            compare(bits,16,1024,32,21);
        }
    }
#ifdef LINFER_ARM_I8MM
    if (available) {
        i8mm = 1;
        for (unsigned m = 1; m <= 18; m++) compare(8,m,67,3,0);
        if (argc == 2) {
            compare(8,1,1024,32,21);
            compare(8,16,1024,32,21);
        }
        fprintf(stderr,"ARM I8MM parity PASS\n");
    }
#endif
    fprintf(stderr,"ARM dot parity PASS\n");
    return 0;
#else
    (void)argc; (void)argv; return 77;
#endif
}
