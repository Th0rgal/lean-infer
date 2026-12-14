// Fixed synthetic fixtures only. Emit packed inputs and the native result
// after a byte-exact check against serial execution of the CUDA lane code.
#include "../c/linfer_host_shim.c"
#include "../cuda/projection.cu"

static unsigned seed = 42;
static unsigned char sample(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 24;
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    unsigned bits = atoi(argv[1]), rows = atoi(argv[2]), cols = atoi(argv[3]), m = atoi(argv[4]);
    if ((bits != 2 && bits != 3 && bits != 4 && bits != 8) ||
        !rows || rows > 256 || !cols || cols > 2048 || !m || m > 18) return 2;
    pthread_once(&g_gemm_once, gemm_init_once);
    unsigned fmt = bits == 8 ? 0 : 5 - bits;
    float offset = bits == 2 ? -1.5f : -(float)(1u << (bits - 1));
    unsigned groups = (cols + 63) / 64, n = m * groups, pb = 512 * bits;
    unsigned bytes = ((rows + 63) / 64) * groups * (pb + 128);
    unsigned char *w = malloc(bytes);
    signed char *xq = malloc(n * 64);
    float *x = malloc(m * cols * 4), *work = malloc(groups * 64 * 4);
    float *xs = malloc(n * 4), *bias = malloc(n * 4);
    float *y = malloc(rows * m * 4), *test = malloc(rows * m * 4);
    if (!w || !xq || !x || !work || !xs || !bias || !y || !test) return 3;
    for (unsigned i = 0; i < bytes; i += pb + 128) {
        for (unsigned j = 0; j < pb; ++j) w[i+j] = sample();
        memset(w+i, 255, bits * 8);
        memset(w+i+bits*8, 0, bits * 8);
        for (unsigned j = pb; j < pb + 128; j += 2) {
            w[i+j] = sample();
            w[i+j+1] = j == pb + 4 ? 0 : 0x20 + (sample() & 31);
        }
    }
    for (unsigned j = 0; j < cols * m; ++j)
        x[j] = m > 1 && j < cols ? 0.f : (sample() - 128.f) / 13.f;
    quant_act_tiles(x, m, cols, bits != 8, offset, xq, xs, bias, work);
    HostGemmCtx ctx = {3 - fmt, fmt, bits, bits * 8, pb, pb + 128, m, rows, cols, groups,
                       w, NULL, xs, bias, xq, y};
    memset(test, 0xff, m * rows * 4);
    host_gemm_par(&ctx, 0, 1);
    for (unsigned t = 0; t < m; ++t)
        for (unsigned r = 0; r < rows; ++r)
            projection_row(w, xq, xs, bias, test, bits, rows, groups, r, t, 0);
    if (memcmp(y, test, rows * m * 4)) return 4;
    int ok = fwrite(w, 1, bytes, stdout) == bytes && fwrite(xq, 64, n, stdout) == n &&
        fwrite(xs, 4, n, stdout) == n && fwrite(bias, 4, n, stdout) == n &&
        fwrite(y, 4, rows*m, stdout) == rows*m && !fflush(stdout);
    free(w); free(xq); free(x); free(work); free(xs); free(bias); free(y); free(test);
    return ok ? 0 : 5;
}
