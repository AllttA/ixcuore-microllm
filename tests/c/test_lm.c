/* Engine checks on random models: sizes, determinism against the PSP benchmark, int8 against
   float32, batched prompts against token by token, argument checks. */
#include "microllm/lm.h"
#include "check.h"
#include <math.h>
#include <string.h>

static const LmConfig sizes[5] = {
    { 64, 192, 2, 4, 512, 128}, {128, 384, 4, 4, 1024, 128}, {192, 512, 6, 6, 2048, 128},
    {288, 768, 6, 6, 4096, 128}, {384, 1024, 8, 8, 4096, 128},
};

/* Parameter counts of the five shapes (formula of lm_params, also printed by the PSP benchmark). */
static const size_t params[5] = { 139584, 984192, 3049920, 7155360, 15735168 };
/* last= of 64 greedy tokens from random weights, seed 7 + size, logged by the PSP-3000 benchmark
   (IXCuore OS 0.9.8 LM.TXT, VFPU kernels): the desktop scalar path must reach the same token. */
static const int psp_last_f32[3] = { 222, 438, 1243 }, psp_last_q8[3] = { 222, 438, 129 };

static int greedy_last(Lm *m, int n){
    int tok = 1;
    for(int pos = 0; pos < n; pos++) tok = lm_argmax(lm_forward(m, tok, pos), m->c.vocab);
    return tok;
}

int main(void){
    for(int s = 0; s < 5; s++) CHECK(lm_params(&sizes[s]) == params[s], "size %d params %zu", s + 1, lm_params(&sizes[s]));

    for(int s = 0; s < 3; s++){
        Lm a, b;
        CHECK(lm_init_random(&a, &sizes[s], 7u + (unsigned)s) == 0, "alloc f32 %d", s + 1);
        int last = greedy_last(&a, 64);
        CHECK(last == psp_last_f32[s], "size %d f32 last %d, PSP %d", s + 1, last, psp_last_f32[s]);
        lm_free(&a);
        CHECK(lm_init_random_q8(&b, &sizes[s], 0, 7u + (unsigned)s) == 0, "alloc q8 %d", s + 1);
        last = greedy_last(&b, 64);
        CHECK(last == psp_last_q8[s], "size %d q8 last %d, PSP %d", s + 1, last, psp_last_q8[s]);
        lm_free(&b);
    }

    /* int8 against float32 on the same random weights: logits close relative to their range */
    {
        Lm f, q;
        CHECK(lm_init_random(&f, &sizes[1], 11u) == 0 && lm_init_random_q8(&q, &sizes[1], 0, 11u) == 0, "alloc");
        float worst = 0.0f;
        for(int pos = 0, tok = 3; pos < 16; pos++){
            const float *lf = lm_forward(&f, tok, pos), *lq = lm_forward(&q, tok, pos);
            float top = 0.0f, err = 0.0f;
            for(int i = 0; i < f.c.vocab; i++){ top = fmaxf(top, fabsf(lf[i])); err = fmaxf(err, fabsf(lf[i] - lq[i])); }
            worst = fmaxf(worst, err / top);
            tok = (tok * 7 + 1) % f.c.vocab;
        }
        printf("int8 vs f32 relative logit error %.5f\n", (double)worst);
        CHECK(worst < 0.05f, "int8 vs f32 %g", (double)worst);
        lm_free(&f); lm_free(&q);
    }

    /* lm_forward_batch equals lm_forward for every batch remainder, including the last position */
    for(int g = 0; g < 2; g++){
        int group = g ? 32 : 0;
        for(int n = 1; n <= 9; n++){
            Lm a, b;
            CHECK(lm_init_random_q8(&a, &sizes[0], group, 5u) == 0 && lm_init_random_q8(&b, &sizes[0], group, 5u) == 0, "alloc");
            int t[9];
            for(int i = 0; i < n; i++) t[i] = (37 * i + 11) % 512;
            const float *one = 0;
            for(int i = 0; i < n; i++) one = lm_forward(&a, t[i], i);
            const float *bat = lm_forward_batch(&b, t, n, 0, 1);
            CHECK(bat != 0, "batch returned 0");
            float err = 0.0f;
            for(int i = 0; bat && i < 512; i++) err = fmaxf(err, fabsf(one[i] - bat[i]));
            CHECK(err < 1e-4f, "group %d n %d batch err %g", group, n, (double)err);
            lm_free(&a); lm_free(&b);
        }
    }
    {
        Lm a, b;
        CHECK(lm_init_random_q8(&a, &sizes[0], 0, 9u) == 0 && lm_init_random_q8(&b, &sizes[0], 0, 9u) == 0, "alloc");
        int t[127];
        for(int i = 0; i < 127; i++) t[i] = (13 * i + 5) % 512;
        const float *one = 0;
        for(int i = 0; i < 127; i++) one = lm_forward(&a, t[i], i);
        const float *bat = lm_forward_batch(&b, t, 127, 0, 1);
        float err = 0.0f;
        for(int i = 0; bat && i < 512; i++) err = fmaxf(err, fabsf(one[i] - bat[i]));
        CHECK(bat && err < 1e-4f, "full context batch err %g", (double)err);
        /* argument checks: nothing is written outside the cache */
        CHECK(lm_forward(&a, 0, 128) == 0, "pos == seq accepted");
        CHECK(lm_forward(&a, 0, -1) == 0, "pos < 0 accepted");
        CHECK(lm_forward(&a, 512, 0) == 0, "token == vocab accepted");
        CHECK(lm_forward(&a, -1, 0) == 0, "token < 0 accepted");
        int bad[2] = { 3, 9999 };
        CHECK(lm_forward_batch(&b, bad, 2, 0, 1) == 0, "bad token in batch accepted");
        CHECK(lm_forward_batch(&b, t, 2, 127, 1) == 0, "batch past seq accepted");
        CHECK(lm_forward_batch(&b, t, 2147483647, 2147483647, 1) == 0, "pos + n overflow accepted");
        CHECK(lm_forward_batch(&b, t, 2, 2147483647, 1) == 0, "pos near INT_MAX accepted");
        lm_free(&a); lm_free(&b);
    }

    /* bad shapes are refused */
    {
        Lm m;
        LmConfig c = sizes[0];
        c.heads = 3;
        CHECK(lm_alloc(&m, &c) == -2, "dim %% heads accepted");
        c = sizes[0]; c.dim = 60;                          /* not a multiple of 8: int8 kernels need it */
        CHECK(lm_alloc_q8(&m, &c, 0) == -2, "q8 dim 60 accepted");
        c = sizes[0];
        CHECK(lm_alloc_q8(&m, &c, 12) == -2, "group 12 accepted");
    }
    return test_done("test_lm");
}
