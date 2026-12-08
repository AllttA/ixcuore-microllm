/* Sampler and prompt cache. */
#include "microllm/generate.h"
#include "check.h"
#include <math.h>
#include <string.h>

int main(void){
    float lg[100];
    for(int i = 0; i < 100; i++) lg[i] = (float)((i * 37) % 100) / 10.0f;   /* max at i = 73 (9.9) */
    unsigned s = 1u;
    CHECK(lm_sample(lg, 100, 0.0f, 20, &s) == lm_argmax(lg, 100), "temperature 0 is greedy");
    CHECK(lm_sample(lg, 100, 1.0f, 1, &s) == lm_argmax(lg, 100), "top-k 1 is greedy");
    int hist[100] = {0};
    unsigned a = 42u, b = 42u;
    for(int i = 0; i < 2000; i++){
        int x = lm_sample(lg, 100, 0.8f, 5, &a), y = lm_sample(lg, 100, 0.8f, 5, &b);
        CHECK(x == y, "same seed, different token");
        hist[x]++;
    }
    int outside = 0, used = 0;
    for(int i = 0; i < 100; i++){ if(hist[i] && lg[i] < 9.5f) outside++; if(hist[i]) used++; }
    CHECK(outside == 0 && used == 5, "top-5 sampled %d tokens, %d outside the top 5", used, outside);

    /* prompt cache: a prompt that extends the cached one reuses it and gives the same logits as
       computing everything again */
    static const LmConfig c = { 64, 192, 2, 4, 512, 128 };
    for(int q = 0; q < 2; q++){
        Lm m1, m2;
        CHECK((q ? lm_init_random_q8(&m1, &c, 0, 3u) : lm_init_random(&m1, &c, 3u)) == 0, "alloc");
        CHECK((q ? lm_init_random_q8(&m2, &c, 0, 3u) : lm_init_random(&m2, &c, 3u)) == 0, "alloc");
        LmSession s1, s2;
        CHECK(lm_session_init(&s1, &m1) == 0 && lm_session_init(&s2, &m2) == 0, "session");
        int t[40], reused;
        for(int i = 0; i < 40; i++) t[i] = (i * 29 + 3) % 512;
        CHECK(lm_session_prefill(&s1, t, 25, &reused) && reused == 0, "first prefill reused %d", reused);
        const float *a1 = lm_session_prefill(&s1, t, 40, &reused);
        CHECK(reused == 25, "second prefill reused %d", reused);
        const float *a2 = lm_session_prefill(&s2, t, 40, 0);
        float err = 0.0f;
        for(int i = 0; a1 && a2 && i < 512; i++) err = fmaxf(err, fabsf(a1[i] - a2[i]));
        CHECK(a1 && a2 && err < 1e-4f, "q8=%d cached vs fresh err %g", q, (double)err);
        t[10] = (t[10] + 1) % 512;                      /* a change in the middle: recompute from there */
        lm_session_prefill(&s1, t, 40, &reused);
        CHECK(reused == 10, "changed prompt reused %d", reused);
        CHECK(lm_session_prefill(&s1, t, 40, &reused) && reused == 39, "same prompt reused %d", reused);
        CHECK(lm_session_push(&s1, 5) != 0 && s1.n == 41, "push");
        CHECK(lm_session_prefill(&s1, t, 129, 0) == 0, "prompt longer than seq accepted");
        int bad = 600;
        CHECK(lm_session_push(&s1, bad) == 0 && s1.n == 41, "bad token pushed");
        lm_session_free(&s1); lm_session_free(&s2);
        lm_free(&m1); lm_free(&m2);
    }
    return test_done("test_generate");
}
