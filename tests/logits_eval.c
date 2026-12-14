/* Exercise the production worker without modifying the FFI or linking a Lean runtime. */
#include "../c/linfer_host_shim.c"
#include <assert.h>
#include <float.h>
#ifdef NDEBUG
#error Assertions required
#endif

int main(void) {
    float rows[5][2] = {{0, 0}, {FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX}, {0, 1}, {-FLT_MAX, FLT_MAX}};
    uint32_t targets[5] = {0, 1, 0, 1, 0}, ids[5];
    double losses[5];
    LogitsEvalCtx ctx = {5, 2, 1, &rows[0][0], targets, ids, losses};
    for (uint32_t t = 0; t < 3; t++) logits_eval_par(&ctx, t, 3);
    for (int i = 0; i < 3; i++) assert(fabs(losses[i] - log(2.0)) < 1e-14);
    assert(fabs(losses[3] - log1p(exp(-1.0))) < 1e-14);
    assert(losses[4] == 2.0 * (double)FLT_MAX);
    ctx.mode = 0;
    logits_eval_par(&ctx, 0, 1);
    assert(ids[0] == 0 && ids[1] == 0 && ids[2] == 0 && ids[3] == 1 && ids[4] == 1);

    const float bad[] = {NAN, INFINITY, -INFINITY};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 2; j++) {
            rows[3][j] = bad[i];
            ids[3] = 0;
            losses[3] = 0;
            ctx.mode = 0;
            logits_eval_par(&ctx, 1, 3);
            ctx.mode = 1;
            logits_eval_par(&ctx, 1, 3);
            assert(ids[3] == UINT32_MAX && losses[3] < 0);
            assert(ids[2] == 0 && fabs(losses[2] - log(2.0)) < 1e-14);
            rows[3][j] = (float)j;
        }
    }
    targets[3] = 2;
    targets[4] = UINT32_MAX;
    logits_eval_par(&ctx, 0, 1);
    assert(losses[3] < 0 && losses[4] < 0);
    puts("logits evaluation PASS");
    return 0;
}
