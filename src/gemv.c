#include "microllm/gemv.h"
#include <math.h>
#include <string.h>

void gemv_f32_ref(float *o, const float *x, const float *w, int cols, int rows){
    for(int r = 0; r < rows; r++){
        const float *wr = w + (size_t)r * (size_t)cols;
        float s = 0.0f;
        for(int k = 0; k < cols; k++) s += wr[k] * x[k];
        o[r] = s;
    }
}

/* ---- half precision, VFPU vh2f semantics: no denormals (they become zero) ---- */
static uint16_t to_half(float f){
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int e = (int)((v.u >> 23) & 0xff) - 127 + 15;
    uint32_t m = v.u & 0x7fffffu;
    if(e <= 0) return (uint16_t)sign;                       /* too small: zero */
    if(e >= 31) return (uint16_t)(sign | 0x7bffu);          /* clamp to the largest finite half */
    uint32_t h = sign | (uint32_t)e << 10 | m >> 13;
    uint32_t rest = m & 0x1fffu;
    if(rest > 0x1000u || (rest == 0x1000u && (h & 1u))) h++; /* round to nearest even; may carry into e */
    if(((h >> 10) & 0x1f) == 31) h = sign | 0x7bffu;
    return (uint16_t)h;
}

static float from_half(uint16_t h){
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    union { uint32_t u; float f; } v;
    v.u = e == 0 ? sign : sign | (e + 112u) << 23 | m << 13;
    return v.f;
}

size_t gemv_f16_bytes(int cols, int rows){ return (size_t)cols * (size_t)rows * 2; }

static size_t blk4(int R, int k, int cols){ return ((size_t)R * (size_t)(cols / 4) + (size_t)(k / 4)) * 16; }

void gemv_f16_pack(uint16_t *dst, const float *w, int cols, int rows){
    for(int r = 0; r < rows; r++)
        for(int k = 0; k < cols; k++)
            dst[blk4(r / 4, k, cols) + (size_t)(r % 4) * 4 + (size_t)(k % 4)] = to_half(w[(size_t)r * (size_t)cols + (size_t)k]);
}

void gemv_f16_ref(float *o, const float *x, const uint16_t *p, int cols, int rows){
    for(int r = 0; r < rows; r++){
        float s = 0.0f;
        for(int k = 0; k < cols; k++) s += from_half(p[blk4(r / 4, k, cols) + (size_t)(r % 4) * 4 + (size_t)(k % 4)]) * x[k];
        o[r] = s;
    }
}

/* ---- int8 / int4, symmetric absmax per (row, group) ---- */
size_t gemv_i8_bytes(int cols, int rows){ return (size_t)cols * (size_t)rows; }
size_t gemv_i4_bytes(int cols, int rows){ return (size_t)cols * (size_t)rows / 2; }
size_t gemv_scale_floats(int cols, int rows, int group){ return (size_t)rows * (size_t)(cols / group); }

static size_t sc_at(int r, int g, int groups){ return ((size_t)(r / 4) * (size_t)groups + (size_t)g) * 4 + (size_t)(r % 4); }

static float group_scale(const float *w, int n, float qmax){
    float a = 0.0f;
    for(int i = 0; i < n; i++) a = fmaxf(a, fabsf(w[i]));
    return a > 0.0f ? a / qmax : 1.0f;
}

static int quant(float v, float s, int qmax){
    int q = (int)lrintf(v / s);
    return q > qmax ? qmax : q < -qmax ? -qmax : q;
}

void gemv_i8_pack(int8_t *dst, float *sc, const float *w, int cols, int rows, int group){
    int groups = cols / group;
    for(int r = 0; r < rows; r++)
        for(int g = 0; g < groups; g++){
            const float *wg = w + (size_t)r * (size_t)cols + (size_t)g * (size_t)group;
            float s = group_scale(wg, group, 127.0f);
            sc[sc_at(r, g, groups)] = s;
            for(int i = 0; i < group; i++){
                int k = g * group + i;
                dst[blk4(r / 4, k, cols) + (size_t)(r % 4) * 4 + (size_t)(k % 4)] = (int8_t)quant(wg[i], s, 127);
            }
        }
}

void gemv_i8_ref(float *o, const float *x, const int8_t *p, const float *sc, int cols, int rows, int group){
    int groups = cols / group;
    for(int r = 0; r < rows; r++){
        float s = 0.0f;
        for(int g = 0; g < groups; g++){
            float a = 0.0f;
            for(int k = g * group; k < (g + 1) * group; k++)
                a += (float)p[blk4(r / 4, k, cols) + (size_t)(r % 4) * 4 + (size_t)(k % 4)] * x[k];
            s += a * sc[sc_at(r, g, groups)];
        }
        o[r] = s;
    }
}

void gemm4_i8_ref(float *o, const float *x4, const int8_t *p, const float *sc, int cols, int rows, int group){
    for(int v = 0; v < 4; v++) gemv_i8_ref(o + (size_t)v * (size_t)rows, x4 + (size_t)v * (size_t)cols, p, sc, cols, rows, group);
}

static size_t i4_at(int r, int k, int cols, int *hi){
    *hi = (k % 8) >= 4;
    return ((size_t)(r / 4) * (size_t)(cols / 8) + (size_t)(k / 8)) * 16 + (size_t)(r % 4) * 4 + (size_t)(k % 4);
}

void gemv_i4_pack(uint8_t *dst, float *sc, const float *w, int cols, int rows, int group){
    int groups = cols / group, hi;
    memset(dst, 0, gemv_i4_bytes(cols, rows));
    for(int r = 0; r < rows; r++)
        for(int g = 0; g < groups; g++){
            const float *wg = w + (size_t)r * (size_t)cols + (size_t)g * (size_t)group;
            float s = group_scale(wg, group, 7.0f);
            sc[sc_at(r, g, groups)] = s;
            for(int i = 0; i < group; i++){
                int k = g * group + i;
                size_t at = i4_at(r, k, cols, &hi);
                dst[at] = (uint8_t)(dst[at] | (unsigned)(quant(wg[i], s, 7) + 8) << (hi ? 4 : 0));
            }
        }
}

void gemv_i4_ref(float *o, const float *x, const uint8_t *p, const float *sc, int cols, int rows, int group){
    int groups = cols / group, hi;
    for(int r = 0; r < rows; r++){
        float s = 0.0f;
        for(int g = 0; g < groups; g++){
            float a = 0.0f;
            for(int k = g * group; k < (g + 1) * group; k++){
                unsigned b = p[i4_at(r, k, cols, &hi)];
                a += (float)((int)((hi ? b >> 4 : b) & 15u) - 8) * x[k];
            }
            s += a * sc[sc_at(r, g, groups)];
        }
        o[r] = s;
    }
}

#ifdef __psp__
/* vc2i.s is missing from the pspdev assembler: it is emitted as .word. Its encoding is vuc2ifs.s
   (assembled by psp-as for the same operands) with the rt field 0111000 -> 0111001 (+0x10000),
   per the VFPU instruction table (pspdev/vfpu-docs, inst-vfpu-desc.yaml).
   Register map (VFPU matrices 0-7, S<matrix><column><row>):
   M100/E100 weight block, C000 x, C010 product, C020 group sum, C300 row total,
   matrix 4 raw integers from vc2i, matrix 5 extra x / offsets, matrix 2 packed words. */

void gemv_f32_vfpu4(float *o, const float *x, const float *w, int cols, int rows){
    size_t n = (size_t)cols;
    for(int r = 0; r < rows; r += 4){
        const float *w0 = w + (size_t)r * n;
        __asm__ volatile("vzero.q C020\n");
        for(int k = 0; k < cols; k += 4){
            __asm__ volatile(
                "lv.q C000, 0(%0)\n"
                "lv.q R100, 0(%1)\n"
                "lv.q R101, 0(%2)\n"
                "lv.q R102, 0(%3)\n"
                "lv.q R103, 0(%4)\n"
                "vtfm4.q C010, E100, C000\n"
                "vadd.q C020, C020, C010\n"
                :: "r"(x + k), "r"(w0 + k), "r"(w0 + n + k), "r"(w0 + 2 * n + k), "r"(w0 + 3 * n + k) : "memory");
        }
        __asm__ volatile("sv.q C020, 0(%0)\n" :: "r"(o + r) : "memory");
    }
}

void gemv_f32_vfpu8(float *o, const float *x, const float *w, int cols, int rows){
    size_t n = (size_t)cols;
    for(int r = 0; r < rows; r += 8){
        const float *w0 = w + (size_t)r * n, *w4 = w0 + 4 * n;
        __asm__ volatile("vzero.q C020\n vzero.q C300\n");
        for(int k = 0; k < cols; k += 4){
            __asm__ volatile(
                "lv.q C000, 0(%0)\n"
                "lv.q R100, 0(%1)\n"
                "lv.q R101, 0(%2)\n"
                "lv.q R102, 0(%3)\n"
                "lv.q R103, 0(%4)\n"
                "vtfm4.q C010, E100, C000\n"
                "lv.q R200, 0(%5)\n"
                "lv.q R201, 0(%6)\n"
                "lv.q R202, 0(%7)\n"
                "lv.q R203, 0(%8)\n"
                "vadd.q C020, C020, C010\n"
                "vtfm4.q C030, E200, C000\n"
                "vadd.q C300, C300, C030\n"
                :: "r"(x + k), "r"(w0 + k), "r"(w0 + n + k), "r"(w0 + 2 * n + k), "r"(w0 + 3 * n + k),
                   "r"(w4 + k), "r"(w4 + n + k), "r"(w4 + 2 * n + k), "r"(w4 + 3 * n + k) : "memory");
        }
        __asm__ volatile("sv.q C020, 0(%0)\n sv.q C300, 16(%0)\n" :: "r"(o + r) : "memory");
    }
}

void gemm4_f32_vfpu(float *o, const float *x4, const float *w, int cols, int rows){
    size_t n = (size_t)cols;
    for(int r = 0; r < rows; r += 4){
        const float *w0 = w + (size_t)r * n;
        __asm__ volatile("vzero.q C600\n vzero.q C610\n vzero.q C620\n vzero.q C630\n");
        for(int k = 0; k < cols; k += 4){
            __asm__ volatile(
                "lv.q R100, 0(%0)\n"
                "lv.q R101, 0(%1)\n"
                "lv.q R102, 0(%2)\n"
                "lv.q R103, 0(%3)\n"
                "lv.q C500, 0(%4)\n"
                "lv.q C510, 0(%5)\n"
                "lv.q C520, 0(%6)\n"
                "lv.q C530, 0(%7)\n"
                "vtfm4.q C000, E100, C500\n"
                "vtfm4.q C010, E100, C510\n"
                "vtfm4.q C020, E100, C520\n"
                "vtfm4.q C030, E100, C530\n"
                "vadd.q C600, C600, C000\n"
                "vadd.q C610, C610, C010\n"
                "vadd.q C620, C620, C020\n"
                "vadd.q C630, C630, C030\n"
                :: "r"(w0 + k), "r"(w0 + n + k), "r"(w0 + 2 * n + k), "r"(w0 + 3 * n + k),
                   "r"(x4 + k), "r"(x4 + n + k), "r"(x4 + 2 * n + k), "r"(x4 + 3 * n + k) : "memory");
        }
        size_t R = (size_t)rows;
        __asm__ volatile("sv.q C600, 0(%0)\n sv.q C610, 0(%1)\n sv.q C620, 0(%2)\n sv.q C630, 0(%3)\n"
                         :: "r"(o + r), "r"(o + R + r), "r"(o + 2 * R + r), "r"(o + 3 * R + r) : "memory");
    }
}

void gemv_f16_vfpu(float *o, const float *x, const uint16_t *p, int cols, int rows){
    for(int r = 0; r < rows; r += 4){
        const uint16_t *b = p + (size_t)(r / 4) * (size_t)cols * 4;
        __asm__ volatile("vzero.q C020\n");
        for(int k = 0; k < cols; k += 4, b += 16){
            __asm__ volatile(
                "lv.q C000, 0(%0)\n"
                "lv.q C200, 0(%1)\n"
                "lv.q C210, 16(%1)\n"
                "vh2f.p R100, C200\n"
                "vh2f.p R101, C202\n"
                "vh2f.p R102, C210\n"
                "vh2f.p R103, C212\n"
                "vtfm4.q C010, E100, C000\n"
                "vadd.q C020, C020, C010\n"
                :: "r"(x + k), "r"(b) : "memory");
        }
        __asm__ volatile("sv.q C020, 0(%0)\n" :: "r"(o + r) : "memory");
    }
}

void gemv_i8_vfpu(float *o, const float *x, const int8_t *p, const float *sc, int cols, int rows, int group){
    int groups = cols / group;
    for(int r = 0; r < rows; r += 4){
        const int8_t *b = p + (size_t)(r / 4) * (size_t)cols * 4;
        const float *s = sc + (size_t)(r / 4) * (size_t)groups * 4;
        __asm__ volatile("vzero.q C300\n");
        for(int g = 0; g < groups; g++){
            __asm__ volatile("vzero.q C020\n");
            for(int k = g * group; k < (g + 1) * group; k += 4, b += 16){
                __asm__ volatile(
                    "lv.q C000, 0(%0)\n"
                    "lv.q C200, 0(%1)\n"
                    ".word 0xD0390830\n"   /* vc2i.s R400, S200 */
                    ".word 0xD0392831\n"   /* vc2i.s R401, S201 */
                    ".word 0xD0394832\n"   /* vc2i.s R402, S202 */
                    ".word 0xD0396833\n"   /* vc2i.s R403, S203 */
                    "vi2f.q R100, R400, 24\n"
                    "vi2f.q R101, R401, 24\n"
                    "vi2f.q R102, R402, 24\n"
                    "vi2f.q R103, R403, 24\n"
                    "vtfm4.q C010, E100, C000\n"
                    "vadd.q C020, C020, C010\n"
                    :: "r"(x + k), "r"(b) : "memory");
            }
            __asm__ volatile(
                "lv.q C030, 0(%0)\n"
                "vmul.q C010, C020, C030\n"
                "vadd.q C300, C300, C010\n"
                :: "r"(s + g * 4) : "memory");
        }
        __asm__ volatile("sv.q C300, 0(%0)\n" :: "r"(o + r) : "memory");
    }
}

/* int8, two 4x4 blocks per iteration (8 columns) with separate registers for each block:
   the second block's loads and conversions overlap the first block's vtfm4, and the two
   partial sums go to two accumulators (C020, C320) instead of one dependent chain.
   Matrix 4/6 raw integers, 1/7 floats, C000/C500 x, C010/C030 products. group % 8 == 0. */
void gemv_i8x2_vfpu(float *o, const float *x, const int8_t *p, const float *sc, int cols, int rows, int group){
    int groups = cols / group;
    for(int r = 0; r < rows; r += 4){
        const int8_t *b = p + (size_t)(r / 4) * (size_t)cols * 4;
        const float *s = sc + (size_t)(r / 4) * (size_t)groups * 4;
        __asm__ volatile("vzero.q C300\n");
        for(int g = 0; g < groups; g++){
            __asm__ volatile("vzero.q C020\n vzero.q C320\n");
            for(int k = g * group; k < (g + 1) * group; k += 8, b += 32){
                __asm__ volatile(
                    "lv.q C200, 0(%1)\n"
                    "lv.q C210, 16(%1)\n"
                    ".word 0xD0390830\n"   /* vc2i.s R400, S200 */
                    ".word 0xD0392831\n"   /* vc2i.s R401, S201 */
                    ".word 0xD0394832\n"   /* vc2i.s R402, S202 */
                    ".word 0xD0396833\n"   /* vc2i.s R403, S203 */
                    ".word 0xD0390938\n"   /* vc2i.s R600, S210 */
                    ".word 0xD0392939\n"   /* vc2i.s R601, S211 */
                    ".word 0xD039493A\n"   /* vc2i.s R602, S212 */
                    ".word 0xD039693B\n"   /* vc2i.s R603, S213 */
                    "lv.q C000, 0(%0)\n"
                    "lv.q C500, 16(%0)\n"
                    "vi2f.q R100, R400, 24\n"
                    "vi2f.q R101, R401, 24\n"
                    "vi2f.q R102, R402, 24\n"
                    "vi2f.q R103, R403, 24\n"
                    "vi2f.q R700, R600, 24\n"
                    "vi2f.q R701, R601, 24\n"
                    "vi2f.q R702, R602, 24\n"
                    "vi2f.q R703, R603, 24\n"
                    "vtfm4.q C010, E100, C000\n"
                    "vtfm4.q C030, E700, C500\n"
                    "vadd.q C020, C020, C010\n"
                    "vadd.q C320, C320, C030\n"
                    :: "r"(x + k), "r"(b) : "memory");
            }
            __asm__ volatile(
                "lv.q C310, 0(%0)\n"
                "vadd.q C020, C020, C320\n"
                "vmul.q C010, C020, C310\n"
                "vadd.q C300, C300, C010\n"
                :: "r"(s + g * 4) : "memory");
        }
        __asm__ volatile("sv.q C300, 0(%0)\n" :: "r"(o + r) : "memory");
    }
}

/* Register map: E100/E700 the 4x8 weight block as floats (from matrices 4/6, raw words in matrix 2),
   C000-C030 group sums of vectors 0-3, C300-C330 row totals, matrix 5 x and products. */
void gemm4_i8_vfpu(float *o, const float *x4, const int8_t *p, const float *sc, int cols, int rows, int group){
    int groups = cols / group;
    size_t C = (size_t)cols, R = (size_t)rows;
    for(int r = 0; r < rows; r += 4){
        const int8_t *b = p + (size_t)(r / 4) * C * 4;
        const float *s = sc + (size_t)(r / 4) * (size_t)groups * 4;
        __asm__ volatile("vzero.q C300\n vzero.q C310\n vzero.q C320\n vzero.q C330\n");
        for(int g = 0; g < groups; g++){
            __asm__ volatile("vzero.q C000\n vzero.q C010\n vzero.q C020\n vzero.q C030\n");
            for(int k = g * group; k < (g + 1) * group; k += 8, b += 32){
                __asm__ volatile(
                    "lv.q C200, 0(%0)\n"
                    "lv.q C210, 16(%0)\n"
                    ".word 0xD0390830\n"   /* vc2i.s R400, S200 */
                    ".word 0xD0392831\n"   /* vc2i.s R401, S201 */
                    ".word 0xD0394832\n"   /* vc2i.s R402, S202 */
                    ".word 0xD0396833\n"   /* vc2i.s R403, S203 */
                    ".word 0xD0390938\n"   /* vc2i.s R600, S210 */
                    ".word 0xD0392939\n"   /* vc2i.s R601, S211 */
                    ".word 0xD039493A\n"   /* vc2i.s R602, S212 */
                    ".word 0xD039693B\n"   /* vc2i.s R603, S213 */
                    "vi2f.q R100, R400, 24\n"
                    "vi2f.q R101, R401, 24\n"
                    "vi2f.q R102, R402, 24\n"
                    "vi2f.q R103, R403, 24\n"
                    "vi2f.q R700, R600, 24\n"
                    "vi2f.q R701, R601, 24\n"
                    "vi2f.q R702, R602, 24\n"
                    "vi2f.q R703, R603, 24\n"
                    :: "r"(b) : "memory");
                __asm__ volatile(
                    "lv.q C500, 0(%0)\n"
                    "lv.q C510, 16(%0)\n"
                    "vtfm4.q C520, E100, C500\n"
                    "vtfm4.q C530, E700, C510\n"
                    "vadd.q C000, C000, C520\n"
                    "vadd.q C000, C000, C530\n"
                    "lv.q C500, 0(%1)\n"
                    "lv.q C510, 16(%1)\n"
                    "vtfm4.q C520, E100, C500\n"
                    "vtfm4.q C530, E700, C510\n"
                    "vadd.q C010, C010, C520\n"
                    "vadd.q C010, C010, C530\n"
                    "lv.q C500, 0(%2)\n"
                    "lv.q C510, 16(%2)\n"
                    "vtfm4.q C520, E100, C500\n"
                    "vtfm4.q C530, E700, C510\n"
                    "vadd.q C020, C020, C520\n"
                    "vadd.q C020, C020, C530\n"
                    "lv.q C500, 0(%3)\n"
                    "lv.q C510, 16(%3)\n"
                    "vtfm4.q C520, E100, C500\n"
                    "vtfm4.q C530, E700, C510\n"
                    "vadd.q C030, C030, C520\n"
                    "vadd.q C030, C030, C530\n"
                    :: "r"(x4 + k), "r"(x4 + C + k), "r"(x4 + 2 * C + k), "r"(x4 + 3 * C + k) : "memory");
            }
            __asm__ volatile(
                "lv.q C200, 0(%0)\n"
                "vmul.q C000, C000, C200\n"
                "vmul.q C010, C010, C200\n"
                "vmul.q C020, C020, C200\n"
                "vmul.q C030, C030, C200\n"
                "vadd.q C300, C300, C000\n"
                "vadd.q C310, C310, C010\n"
                "vadd.q C320, C320, C020\n"
                "vadd.q C330, C330, C030\n"
                :: "r"(s + g * 4) : "memory");
        }
        __asm__ volatile("sv.q C300, 0(%0)\n sv.q C310, 0(%1)\n sv.q C320, 0(%2)\n sv.q C330, 0(%3)\n"
                         :: "r"(o + r), "r"(o + R + r), "r"(o + 2 * R + r), "r"(o + 3 * R + r) : "memory");
    }
}

void gemv_i4_vfpu(float *o, const float *x, const uint8_t *p, const float *sc, int cols, int rows, int group, float *tmp){
    int groups = cols / group;
    for(int g = 0; g < groups; g++){
        float sum = 0.0f;
        for(int k = g * group; k < (g + 1) * group; k++) sum += x[k];
        for(int i = 0; i < 4; i++) tmp[g * 4 + i] = 8.0f * sum;
    }
    static uint32_t un[8] __attribute__((aligned(16)));
    for(int r = 0; r < rows; r += 4){
        const uint32_t *b = (const uint32_t *)(const void *)(p + (size_t)(r / 4) * (size_t)cols * 2);
        const float *s = sc + (size_t)(r / 4) * (size_t)groups * 4;
        __asm__ volatile("vzero.q C300\n");
        for(int g = 0; g < groups; g++){
            __asm__ volatile("vzero.q C020\n");
            for(int k = g * group; k < (g + 1) * group; k += 8, b += 4){
                for(int j = 0; j < 4; j++){ un[j] = b[j] & 0x0f0f0f0fu; un[4 + j] = (b[j] >> 4) & 0x0f0f0f0fu; }
                __asm__ volatile(
                    "lv.q C000, 0(%0)\n"
                    "lv.q C500, 16(%0)\n"
                    "lv.q C200, 0(%1)\n"
                    "lv.q C210, 16(%1)\n"
                    ".word 0xD0390830\n"   /* vc2i.s R400, S200 */
                    ".word 0xD0392831\n"   /* vc2i.s R401, S201 */
                    ".word 0xD0394832\n"   /* vc2i.s R402, S202 */
                    ".word 0xD0396833\n"   /* vc2i.s R403, S203 */
                    "vi2f.q R100, R400, 24\n"
                    "vi2f.q R101, R401, 24\n"
                    "vi2f.q R102, R402, 24\n"
                    "vi2f.q R103, R403, 24\n"
                    "vtfm4.q C010, E100, C000\n"
                    "vadd.q C020, C020, C010\n"
                    ".word 0xD0390930\n"   /* vc2i.s R400, S210 */
                    ".word 0xD0392931\n"   /* vc2i.s R401, S211 */
                    ".word 0xD0394932\n"   /* vc2i.s R402, S212 */
                    ".word 0xD0396933\n"   /* vc2i.s R403, S213 */
                    "vi2f.q R100, R400, 24\n"
                    "vi2f.q R101, R401, 24\n"
                    "vi2f.q R102, R402, 24\n"
                    "vi2f.q R103, R403, 24\n"
                    "vtfm4.q C010, E100, C500\n"
                    "vadd.q C020, C020, C010\n"
                    :: "r"(x + k), "r"(un) : "memory");
            }
            __asm__ volatile(
                "lv.q C030, 0(%0)\n"
                "lv.q C510, 0(%1)\n"
                "vsub.q C010, C020, C510\n"
                "vmul.q C010, C010, C030\n"
                "vadd.q C300, C300, C010\n"
                :: "r"(s + g * 4), "r"(tmp + g * 4) : "memory");
        }
        __asm__ volatile("sv.q C300, 0(%0)\n" :: "r"(o + r) : "memory");
    }
}

float mem_read_cpu(const void *buf, size_t bytes){
    const uint32_t *p = buf;
    uint32_t a = 0, b = 0, c = 0, d = 0;
    for(size_t i = 0; i + 4 <= bytes / 4; i += 4){ a += p[i]; b += p[i + 1]; c += p[i + 2]; d += p[i + 3]; }
    return (float)(a ^ b ^ c ^ d);
}

float mem_read_vfpu(const void *buf, size_t bytes){
    const char *p = buf;
    float out[4] __attribute__((aligned(16)));
    __asm__ volatile("vzero.q C000\n vzero.q C010\n");
    for(size_t i = 0; i + 64 <= bytes; i += 64)
        __asm__ volatile(
            "lv.q C100, 0(%0)\n"
            "lv.q C110, 16(%0)\n"
            "lv.q C120, 32(%0)\n"
            "lv.q C130, 48(%0)\n"
            "vadd.q C000, C000, C100\n"
            "vadd.q C010, C010, C110\n"
            "vadd.q C000, C000, C120\n"
            "vadd.q C010, C010, C130\n"
            :: "r"(p + i) : "memory");
    __asm__ volatile("vadd.q C000, C000, C010\n sv.q C000, 0(%0)\n" :: "r"(out) : "memory");
    return out[0];
}
#endif
