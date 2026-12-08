/* Weight formats of gemv.h: packing layouts and quantisation error against float32 (reference C).
   The PSP VFPU kernels are compared with these references on the console (platforms/psp/main.c). */
#include "microllm/gemv.h"
#include "check.h"
#include <math.h>
#include <string.h>

static unsigned rng = 5u;
static float frand(void){ rng = rng * 1664525u + 1013904223u; return (float)(rng >> 8) / 8388608.0f - 1.0f; }

static float rel_err(const float *a, const float *b, int n){
    float m = 0.0f, e = 0.0f;
    for(int i = 0; i < n; i++){ m = fmaxf(m, fabsf(b[i])); e = fmaxf(e, fabsf(a[i] - b[i])); }
    return e / m;
}

int main(void){
    enum { COLS = 288, ROWS = 64 };
    float *w = malloc(sizeof(float) * COLS * ROWS), x[COLS * 4], ref[ROWS * 4], o[ROWS * 4];
    uint16_t *h = malloc(gemv_f16_bytes(COLS, ROWS));
    int8_t *q8 = malloc(gemv_i8_bytes(COLS, ROWS));
    uint8_t *q4 = malloc(gemv_i4_bytes(COLS, ROWS));
    float *sc = malloc(sizeof(float) * gemv_scale_floats(COLS, ROWS, 8));
    if(!w || !h || !q8 || !q4 || !sc) return 2;
    for(int i = 0; i < COLS * ROWS; i++) w[i] = frand() * 0.06f;
    for(int i = 0; i < COLS * 4; i++) x[i] = frand();
    gemv_f32_ref(ref, x, w, COLS, ROWS);

    gemv_f16_pack(h, w, COLS, ROWS);
    gemv_f16_ref(o, x, h, COLS, ROWS);
    float e16 = rel_err(o, ref, ROWS);
    CHECK(e16 < 2e-3f, "f16 err %g", (double)e16);

    static const int groups[] = { COLS, 96, 32, 16 };
    float row8 = 0.0f, row4 = 0.0f;
    for(int g = 0; g < 4; g++){
        gemv_i8_pack(q8, sc, w, COLS, ROWS, groups[g]);
        gemv_i8_ref(o, x, q8, sc, COLS, ROWS, groups[g]);
        float e8 = rel_err(o, ref, ROWS);
        CHECK(e8 < 0.02f, "i8 group %d err %g", groups[g], (double)e8);
        /* gemm4 = four gemv against the same packed matrix */
        float ref4[ROWS * 4];
        for(int v = 0; v < 4; v++) gemv_i8_ref(ref4 + v * ROWS, x + v * COLS, q8, sc, COLS, ROWS, groups[g]);
        gemm4_i8_ref(o, x, q8, sc, COLS, ROWS, groups[g]);
        CHECK(!memcmp(o, ref4, sizeof(ref4)), "gemm4 group %d differs from 4 x gemv", groups[g]);
        gemv_i4_pack(q4, sc, w, COLS, ROWS, groups[g]);
        gemv_i4_ref(o, x, q4, sc, COLS, ROWS, groups[g]);
        float e4 = rel_err(o, ref, ROWS);
        CHECK(e4 < 0.25f, "i4 group %d err %g", groups[g], (double)e4);
        if(g == 0){ row8 = e8; row4 = e4; }
        if(g == 3){
            CHECK(e8 <= row8 * 1.5f, "i8 group 16 much worse than per row: %g vs %g", (double)e8, (double)row8);
            CHECK(e4 <= row4 * 1.5f, "i4 group 16 much worse than per row: %g vs %g", (double)e4, (double)row4);
        }
        printf("group %3d  i8 err %.5f  i4 err %.5f\n", groups[g], (double)e8, (double)e4);
    }
    /* exact layout: one weight at (r, k) lands at block (r/4, k/4), row r%4, column k%4 */
    memset(w, 0, sizeof(float) * COLS * ROWS);
    w[5 * COLS + 9] = 1.0f;
    gemv_i8_pack(q8, sc, w, COLS, ROWS, COLS);
    size_t at = ((size_t)(5 / 4) * (COLS / 4) + 9 / 4) * 16 + (5 % 4) * 4 + 9 % 4;
    CHECK(q8[at] == 127, "i8 layout: got %d at %zu", q8[at], at);
    printf("f16 err %.6f\n", (double)e16);
    free(w); free(h); free(q8); free(q4); free(sc);
    return test_done("test_gemv");
}
