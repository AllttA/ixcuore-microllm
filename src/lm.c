/* IXCuore MicroLLM engine. Derived from IXCuore OS 0.13.6 psp/lm.c (same hot loops); changes for the
   standalone release: argument checks in lm_forward/lm_forward_batch, one validated loader for files
   in memory and streams, lm_batch_bytes. */
#include "microllm/lm.h"
#include "microllm/gemv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef __psp__
#include <malloc.h>
#endif

int lm_use_vfpu = 1;
int lm_use_gemm4 = 1;
unsigned (*lm_clock)(void);
void (*lm_yield)(void);
unsigned lm_prof_us[LM_OPS];
const char *const lm_op_names[LM_OPS] = {
    "emb", "rmsnorm", "qkv", "rope", "scores", "softmax", "attv", "wo", "ffn_up", "silu", "ffn_down", "resid", "out",
};

/* Profiler: TICK(op) charges the time since the previous tick to op. */
#define TICK_START unsigned prof_t = lm_clock ? lm_clock() : 0u
#define TICK(op) do{ if(lm_clock){ unsigned prof_n = lm_clock(); lm_prof_us[op] += prof_n - prof_t; prof_t = prof_n; } }while(0)

/* Weight layout per layer: att_norm[d], wq wk wv wo [d*d], ffn_norm[d], w1 w3 [h*d], w2 [d*h]. */
size_t lm_params(const LmConfig *c){
    size_t d = (size_t)c->dim, h = (size_t)c->hidden, L = (size_t)c->layers;
    return (size_t)c->vocab * d + L * (2 * d + 4 * d * d + 3 * d * h) + d;
}

static size_t state_floats(const LmConfig *c){
    size_t d = (size_t)c->dim, h = (size_t)c->hidden;
    return 4 * d + 2 * h + (size_t)(c->dim / c->heads) + (size_t)c->heads * (size_t)c->seq + (size_t)c->vocab + 2 * (size_t)c->layers * (size_t)c->seq * d;
}

size_t lm_bytes(const LmConfig *c){ return (lm_params(c) + state_floats(c)) * sizeof(float); }

static int scale_cols(int cols, int group){ return group ? cols / group : 1; }

/* int8 blob: per matrix kind, the int8 blocks of all layers, then their scales (psp/gemv.c order). */
static size_t q8_weight_bytes(const LmConfig *c, int group){
    size_t d = (size_t)c->dim, h = (size_t)c->hidden, L = (size_t)c->layers, V = (size_t)c->vocab;
    size_t gd = (size_t)scale_cols(c->dim, group), gh = (size_t)scale_cols(c->hidden, group);
    return V * d + V * gd * 4 + L * d * 4                       /* emb, its scales, att_norm */
         + 4 * L * (d * d + d * gd * 4) + L * d * 4             /* wq wk wv wo, ffn_norm */
         + 2 * L * (h * d + h * gd * 4) + L * (d * h + d * gh * 4)   /* w1 w3 (h x d), w2 (d x h) */
         + d * 4;                                               /* out_norm */
}

size_t lm_bytes_q8(const LmConfig *c, int group){ return q8_weight_bytes(c, group) + state_floats(c) * sizeof(float); }

size_t lm_batch_bytes(const LmConfig *c){ return (6 * (size_t)c->dim + 2 * (size_t)c->hidden) * LM_BATCH * sizeof(float); }

static int bad_config(const LmConfig *c){
    return c->dim <= 0 || c->heads <= 0 || c->dim % c->heads || (c->dim / c->heads) % 2 || c->hidden <= 0 ||
           c->layers <= 0 || c->vocab <= 0 || c->seq <= 0 || c->vocab > LM_MAX_VOCAB || c->dim > LM_MAX_DIM ||
           c->hidden > LM_MAX_HIDDEN || c->layers > LM_MAX_LAYERS || c->seq > LM_MAX_SEQ;
}

#ifndef LM_SIZE_LIMIT
#define LM_SIZE_LIMIT (SIZE_MAX / 2)   /* tests build with a 32-bit value to check the PSP case on a PC */
#endif

/* The whole block in 64-bit arithmetic (no overflow within the LM_MAX limits). The size_t formulas
   above are only used when this fits in size_t: on a 32-bit machine such as the PSP a large header
   would otherwise wrap them and give a block smaller than the pointers set up in it. */
static int too_big(const LmConfig *c, int q8, int group){
    uint64_t d = (uint64_t)c->dim, h = (uint64_t)c->hidden, L = (uint64_t)c->layers, V = (uint64_t)c->vocab;
    uint64_t S = (uint64_t)c->seq, H = (uint64_t)c->heads;
    uint64_t gd = group ? d / (uint64_t)group : 1, gh = group ? h / (uint64_t)group : 1;
    uint64_t state = 4 * d + 2 * h + d / H + H * S + V + 2 * L * S * d;
    uint64_t weights = q8 ? V * d + V * gd * 4 + L * d * 4 + 4 * L * (d * d + d * gd * 4) + L * d * 4 +
                            2 * L * (h * d + h * gd * 4) + L * (d * h + d * gh * 4) + d * 4
                          : 4 * (V * d + L * (2 * d + 4 * d * d + 3 * d * h) + d);
    return weights + 4 * state > (uint64_t)LM_SIZE_LIMIT;
}

static void *block_alloc(size_t bytes){
#ifdef __psp__
    return memalign(16, bytes);   /* lv.q needs 16-byte rows */
#else
    return malloc(bytes);
#endif
}

static void setup_state(Lm *m, float *p){
    const LmConfig *c = &m->c;
    size_t d = (size_t)c->dim, h = (size_t)c->hidden, L = (size_t)c->layers;
    m->x = p; p += d;
    m->xb = p; p += d;
    m->xb2 = p; p += d;
    m->q = p; p += d;
    m->hb = p; p += h;
    m->hb2 = p; p += h;
    m->rope = p; p += (size_t)(c->dim / c->heads);
    m->att = p; p += (size_t)c->heads * (size_t)c->seq;
    m->logits = p; p += (size_t)c->vocab;
    m->kcache = p; p += L * (size_t)c->seq * d;
    m->vcache = p;
    memset(m->x, 0, m->state_floats * sizeof(float));
}

int lm_alloc_q8(Lm *m, const LmConfig *c, int group){
    memset(m, 0, sizeof(*m));
    if(bad_config(c) || group < 0 || (group && (group % 8 || c->dim % group || c->hidden % group)) ||
       c->dim % 8 || c->hidden % 8 || c->vocab % 4) return -2;
    if(too_big(c, 1, group)) return -1;
    m->c = *c;
    m->q8 = 1;
    m->group = group;
    m->weight_bytes = q8_weight_bytes(c, group);
    m->state_floats = state_floats(c);
    m->mem = block_alloc(m->weight_bytes + m->state_floats * sizeof(float));
    if(!m->mem) return -1;
    size_t d = (size_t)c->dim, h = (size_t)c->hidden, L = (size_t)c->layers, V = (size_t)c->vocab;
    size_t gd = (size_t)scale_cols(c->dim, group), gh = (size_t)scale_cols(c->hidden, group);
    char *p = (char *)m->mem;
#define TAKE(ptr, type, n) do{ ptr = (type *)(void *)p; p += (n); }while(0)
    TAKE(m->qemb, int8_t, V * d); TAKE(m->semb, float, V * gd * 4);
    TAKE(m->att_norm, float, L * d * 4);
    TAKE(m->qwq, int8_t, L * d * d); TAKE(m->swq, float, L * d * gd * 4);
    TAKE(m->qwk, int8_t, L * d * d); TAKE(m->swk, float, L * d * gd * 4);
    TAKE(m->qwv, int8_t, L * d * d); TAKE(m->swv, float, L * d * gd * 4);
    TAKE(m->qwo, int8_t, L * d * d); TAKE(m->swo, float, L * d * gd * 4);
    TAKE(m->ffn_norm, float, L * d * 4);
    TAKE(m->qw1, int8_t, L * h * d); TAKE(m->sw1, float, L * h * gd * 4);
    TAKE(m->qw2, int8_t, L * d * h); TAKE(m->sw2, float, L * d * gh * 4);
    TAKE(m->qw3, int8_t, L * h * d); TAKE(m->sw3, float, L * h * gd * 4);
    TAKE(m->out_norm, float, d * 4);
#undef TAKE
    setup_state(m, (float *)(void *)p);
    return 0;
}

static unsigned rng_next(unsigned *s){ *s = *s * 1664525u + 1013904223u; return *s; }

int lm_alloc(Lm *m, const LmConfig *c){
    memset(m, 0, sizeof(*m));
    if(bad_config(c)) return -2;
    if(too_big(c, 0, 0)) return -1;
    m->c = *c;
    m->weight_floats = lm_params(c);
    m->weight_bytes = m->weight_floats * sizeof(float);
    m->state_floats = state_floats(c);
    m->mem = block_alloc((m->weight_floats + m->state_floats) * sizeof(float));
    if(!m->mem) return -1;
    size_t d = (size_t)c->dim, h = (size_t)c->hidden, L = (size_t)c->layers;
    float *p = m->mem;
    m->emb = p; p += (size_t)c->vocab * d;
    m->att_norm = p; p += L * d;
    m->wq = p; p += L * d * d;
    m->wk = p; p += L * d * d;
    m->wv = p; p += L * d * d;
    m->wo = p; p += L * d * d;
    m->ffn_norm = p; p += L * d;
    m->w1 = p; p += L * h * d;
    m->w2 = p; p += L * d * h;
    m->w3 = p; p += L * h * d;
    m->out_norm = p; p += d;
    setup_state(m, p);
    return 0;
}

int lm_init_random(Lm *m, const LmConfig *c, unsigned seed){
    int r = lm_alloc(m, c);
    if(r < 0) return r;
    size_t d = (size_t)c->dim, L = (size_t)c->layers;
    float scale = 1.0f / sqrtf((float)d);
    for(size_t i = 0; i < m->weight_floats; i++)
        m->mem[i] = ((float)(rng_next(&seed) >> 8) / 16777216.0f - 0.5f) * 2.0f * scale;
    for(size_t i = 0; i < L * d; i++){ m->att_norm[i] = 1.0f; m->ffn_norm[i] = 1.0f; }
    for(size_t i = 0; i < d; i++) m->out_norm[i] = 1.0f;
    return 0;
}

/* Same random float32 weights as lm_init_random (same seed), quantized matrix by matrix. */
int lm_init_random_q8(Lm *m, const LmConfig *c, int group, unsigned seed){
    int r = lm_alloc_q8(m, c, group);
    if(r < 0) return r;
    size_t d = (size_t)c->dim, h = (size_t)c->hidden, L = (size_t)c->layers, V = (size_t)c->vocab;
    size_t big = V * d > h * d ? V * d : h * d;
    float *tmp = malloc(big * sizeof(float));
    if(!tmp){ lm_free(m); return -1; }
    float scale = 1.0f / sqrtf((float)d);
    int gd = group ? group : c->dim, gh = group ? group : c->hidden;
#define RANDOM(n) for(size_t i = 0; i < (n); i++) tmp[i] = ((float)(rng_next(&seed) >> 8) / 16777216.0f - 0.5f) * 2.0f * scale
#define SKIP(n) for(size_t i = 0; i < (n); i++) (void)rng_next(&seed)
    RANDOM(V * d); gemv_i8_pack(m->qemb, m->semb, tmp, c->dim, c->vocab, gd);
    SKIP(L * d);
    struct { int8_t *q; float *s; int rows, cols, g; } mats[7] = {
        {m->qwq, m->swq, c->dim, c->dim, gd}, {m->qwk, m->swk, c->dim, c->dim, gd},
        {m->qwv, m->swv, c->dim, c->dim, gd}, {m->qwo, m->swo, c->dim, c->dim, gd},
        {m->qw1, m->sw1, c->hidden, c->dim, gd}, {m->qw2, m->sw2, c->dim, c->hidden, gh},
        {m->qw3, m->sw3, c->hidden, c->dim, gd},
    };
    for(int t = 0; t < 7; t++){
        if(t == 4) SKIP(L * d);                                 /* ffn_norm sits between wo and w1 */
        size_t n = (size_t)mats[t].rows * (size_t)mats[t].cols, ns = (size_t)mats[t].rows * (size_t)(mats[t].cols / mats[t].g);
        for(size_t l = 0; l < L; l++){
            RANDOM(n);
            gemv_i8_pack(mats[t].q + l * n, mats[t].s + l * ns, tmp, mats[t].cols, mats[t].rows, mats[t].g);
        }
    }
#undef RANDOM
#undef SKIP
    free(tmp);
    for(size_t i = 0; i < L * d; i++){ m->att_norm[i] = 1.0f; m->ffn_norm[i] = 1.0f; }
    for(size_t i = 0; i < d; i++) m->out_norm[i] = 1.0f;
    return 0;
}

static int rd32(const unsigned char *p){ return (int)((unsigned)p[0] | (unsigned)p[1] << 8 | (unsigned)p[2] << 16 | (unsigned)p[3] << 24); }

void lm_free_vocab(char **vocab, int n){
    if(!vocab) return;
    for(int i = 0; i < n; i++) free(vocab[i]);
    free(vocab);
}

/* Header check shared by the loaders: the config is in range and the shapes fit the kernels. */
static int read_header(lm_read_fn read, void *ctx, LmConfig *c, int *q8, int *group, int *flags){
    unsigned char h[LM_HEADER_Q8];
    if(read(ctx, h, LM_HEADER)) return -2;
    *q8 = !memcmp(h, LM_MAGIC_Q8, 8);
    if(!*q8 && memcmp(h, LM_MAGIC, 8)) return -2;
    if(*q8 && read(ctx, h + LM_HEADER, LM_HEADER_Q8 - LM_HEADER)) return -2;
    LmConfig k = { rd32(h + 8), rd32(h + 12), rd32(h + 16), rd32(h + 20), rd32(h + 24), rd32(h + 28) };
    if(bad_config(&k)) return -2;
    *c = k;
    *group = *q8 ? rd32(h + 32) : 0;
    *flags = *q8 ? rd32(h + 36) : 0;
    return 0;
}

int lm_load_stream(Lm *m, lm_read_fn read, void *ctx, char ***vocab, int *flags){
    LmConfig c;
    int q8, group, fl;
    *vocab = 0;
    memset(m, 0, sizeof(*m));
    if(flags) *flags = 0;
    if(read_header(read, ctx, &c, &q8, &group, &fl)) return -2;
    int r = q8 ? lm_alloc_q8(m, &c, group) : lm_alloc(m, &c);
    if(r < 0) return r;
    if(read(ctx, m->mem, m->weight_bytes)){ lm_free(m); return -2; }   /* little-endian, as on the PSP and x86 */
    char **v = calloc((size_t)c.vocab, sizeof(char *));
    if(!v){ lm_free(m); return -1; }
    for(int i = 0; i < c.vocab; i++){
        unsigned char n;
        if(read(ctx, &n, 1)){ lm_free_vocab(v, c.vocab); lm_free(m); return -2; }
        v[i] = malloc((size_t)n + 1);
        if(!v[i]){ lm_free_vocab(v, c.vocab); lm_free(m); return -1; }
        if(n && read(ctx, v[i], n)){ lm_free_vocab(v, c.vocab); lm_free(m); return -2; }
        v[i][n] = 0;
    }
    *vocab = v;
    if(flags) *flags = fl;
    return 0;
}

typedef struct { const unsigned char *p; size_t left; } MemReader;

static int mem_read(void *ctx, void *dst, size_t n){
    MemReader *r = ctx;
    if(n > r->left) return -1;
    memcpy(dst, r->p, n);
    r->p += n; r->left -= n;
    return 0;
}

int lm_load(Lm *m, const unsigned char *file, size_t size, char ***vocab){
    MemReader r = { file, size };
    return lm_load_stream(m, mem_read, &r, vocab, 0);
}

void lm_free(Lm *m){ free(m->mem); free(m->bmem); memset(m, 0, sizeof(*m)); }

static void rmsnorm(float *o, const float *x, const float *w, int n){
    float ss = 0.0f;
    for(int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for(int i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

/* o[r] = W[r,:] . x, W is rows x cols row-major */
static void matmul_scalar(float *o, const float *x, const float *w, int cols, int rows){
    for(int r = 0; r < rows; r++){
        const float *wr = w + (size_t)r * (size_t)cols;
        float s0 = 0.0f, s1 = 0.0f;
        int k = 0;
        for(; k + 1 < cols; k += 2){ s0 += wr[k] * x[k]; s1 += wr[k + 1] * x[k + 1]; }
        if(k < cols) s0 += wr[k] * x[k];
        o[r] = s0 + s1;
    }
}

#ifdef __psp__
/* Four rows at a time: W[r..r+3][k..k+3] is loaded as rows R100..R103 and x[k..k+3] as C000;
   vtfm4 with the transposed view E100 gives the four partial dot products, summed in C020
   (E100, not M100: checked on PPSSPP against the scalar loop, see lmbench.c check()).
   Needs cols, rows % 4 == 0 and 16-byte aligned pointers; lm_alloc and the model sizes guarantee that. */
static void matmul_vfpu(float *o, const float *x, const float *w, int cols, int rows){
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
#endif

static void matmul_rows(float *o, const float *x, const float *w, int cols, int rows){
#ifdef __psp__
    if(lm_use_vfpu && !(cols & 3) && !(rows & 3) && !(((uintptr_t)o | (uintptr_t)x | (uintptr_t)w) & 15)){
        matmul_vfpu(o, x, w, cols, rows);
        return;
    }
#endif
    matmul_scalar(o, x, w, cols, rows);
}

#define YIELD_ROWS 64

static void matmul(float *o, const float *x, const float *w, int cols, int rows){
    for(int r = 0; r < rows; r += YIELD_ROWS){
        int n = rows - r < YIELD_ROWS ? rows - r : YIELD_ROWS;
        matmul_rows(o + r, x, w + (size_t)r * (size_t)cols, cols, n);
        if(lm_yield) lm_yield();
    }
}

/* int8 matrix (rows x cols, block order) with scales; g = columns per scale. */
static void matmul_q8(float *o, const float *x, const int8_t *w, const float *s, int cols, int rows, int g){
    size_t gc = (size_t)(cols / g);
    for(int r = 0; r < rows; r += YIELD_ROWS){
        int n = rows - r < YIELD_ROWS ? rows - r : YIELD_ROWS;
        const int8_t *wr = w + (size_t)r * (size_t)cols;
        const float *sr = s + (size_t)r * gc;
#ifdef __psp__
        if(lm_use_vfpu){
            if(g % 8 == 0) gemv_i8x2_vfpu(o + r, x, wr, sr, cols, n, g);
            else gemv_i8_vfpu(o + r, x, wr, sr, cols, n, g);
        }else
#endif
        gemv_i8_ref(o + r, x, wr, sr, cols, n, g);
        if(lm_yield) lm_yield();
    }
}

/* Layer l of one weight kind: float32 pointer or int8 pointer + scales, whichever the model has. */
static void mat(const Lm *m, float *o, const float *x, const float *wf, const int8_t *wq, const float *ws, int l, int cols, int rows){
    size_t n = (size_t)rows * (size_t)cols;
    if(m->q8){
        int g = m->group ? m->group : cols;
        matmul_q8(o, x, wq + (size_t)l * n, ws + (size_t)l * (size_t)rows * (size_t)(cols / g), cols, rows, g);
    }else matmul(o, x, wf + (size_t)l * n, cols, rows);
}

static void softmax(float *x, int n){
    float mx = x[0];
    for(int i = 1; i < n; i++) if(x[i] > mx) mx = x[i];
    float s = 0.0f;
    for(int i = 0; i < n; i++){ x[i] = expf(x[i] - mx); s += x[i]; }
    for(int i = 0; i < n; i++) x[i] /= s;
}

const float *lm_forward(Lm *m, int token, int pos){
    const LmConfig *c = &m->c;
    if(token < 0 || token >= c->vocab || pos < 0 || pos >= c->seq) return 0;
    int d = c->dim, h = c->hidden, hs = d / c->heads;
    TICK_START;
    if(m->q8){                                   /* row `token` of the int8 embedding */
        int g = m->group ? m->group : d, groups = d / g;
        const int8_t *b = m->qemb + (size_t)(token / 4) * (size_t)d * 4 + (size_t)(token % 4) * 4;
        const float *sc = m->semb + (size_t)(token / 4) * (size_t)groups * 4 + (size_t)(token % 4);
        for(int k = 0; k < d; k++) m->x[k] = (float)b[(size_t)(k / 4) * 16 + (size_t)(k % 4)] * sc[(size_t)(k / g) * 4];
    }else memcpy(m->x, m->emb + (size_t)token * (size_t)d, (size_t)d * sizeof(float));
    float *rc = m->rope, *rs = m->rope + hs / 2;   /* RoPE angles depend only on pos and i % hs: once per token */
    for(int j = 0; j < hs / 2; j++){
        float f = 1.0f / powf(10000.0f, (float)(2 * j) / (float)hs), a = (float)pos * f;
        rc[j] = cosf(a); rs[j] = sinf(a);
    }
    TICK(LM_OP_EMB);
    for(int l = 0; l < c->layers; l++){
        float *kc = m->kcache + (size_t)l * (size_t)c->seq * (size_t)d, *vc = m->vcache + (size_t)l * (size_t)c->seq * (size_t)d;
        float *k = kc + (size_t)pos * (size_t)d, *v = vc + (size_t)pos * (size_t)d;
        rmsnorm(m->xb, m->x, m->att_norm + (size_t)l * (size_t)d, d);
        TICK(LM_OP_RMSNORM);
        mat(m, m->q, m->xb, m->wq, m->qwq, m->swq, l, d, d);
        mat(m, k, m->xb, m->wk, m->qwk, m->swk, l, d, d);
        mat(m, v, m->xb, m->wv, m->qwv, m->swv, l, d, d);
        TICK(LM_OP_QKV);
        for(int i = 0; i < d; i += 2){      /* RoPE */
            float co = rc[(i % hs) / 2], si = rs[(i % hs) / 2];
            float q0 = m->q[i], q1 = m->q[i + 1], k0 = k[i], k1 = k[i + 1];
            m->q[i] = q0 * co - q1 * si; m->q[i + 1] = q0 * si + q1 * co;
            k[i] = k0 * co - k1 * si; k[i + 1] = k0 * si + k1 * co;
        }
        TICK(LM_OP_ROPE);
        for(int hh = 0; hh < c->heads; hh++){
            const float *q = m->q + hh * hs;
            float *att = m->att + hh * c->seq;
            for(int t = 0; t <= pos; t++){
                const float *kt = kc + (size_t)t * (size_t)d + hh * hs;
                float s = 0.0f;
                for(int i = 0; i < hs; i++) s += q[i] * kt[i];
                att[t] = s / sqrtf((float)hs);
            }
            TICK(LM_OP_SCORES);
            softmax(att, pos + 1);
            TICK(LM_OP_SOFTMAX);
            float *o = m->xb + hh * hs;
            memset(o, 0, (size_t)hs * sizeof(float));
            for(int t = 0; t <= pos; t++){
                const float *vt = vc + (size_t)t * (size_t)d + hh * hs;
                for(int i = 0; i < hs; i++) o[i] += att[t] * vt[i];
            }
            TICK(LM_OP_ATTV);
        }
        mat(m, m->xb2, m->xb, m->wo, m->qwo, m->swo, l, d, d);
        TICK(LM_OP_WO);
        for(int i = 0; i < d; i++) m->x[i] += m->xb2[i];
        TICK(LM_OP_RESID);
        rmsnorm(m->xb, m->x, m->ffn_norm + (size_t)l * (size_t)d, d);
        TICK(LM_OP_RMSNORM);
        mat(m, m->hb, m->xb, m->w1, m->qw1, m->sw1, l, d, h);
        mat(m, m->hb2, m->xb, m->w3, m->qw3, m->sw3, l, d, h);
        TICK(LM_OP_FFN_UP);
        for(int i = 0; i < h; i++){ float a = m->hb[i]; m->hb[i] = a / (1.0f + expf(-a)) * m->hb2[i]; }
        TICK(LM_OP_SILU);
        mat(m, m->xb, m->hb, m->w2, m->qw2, m->sw2, l, h, d);
        TICK(LM_OP_FFN_DOWN);
        for(int i = 0; i < d; i++) m->x[i] += m->xb[i];
        TICK(LM_OP_RESID);
    }
    rmsnorm(m->x, m->x, m->out_norm, d);
    TICK(LM_OP_RMSNORM);
    mat(m, m->logits, m->x, m->emb, m->qemb, m->semb, 0, d, c->vocab);   /* tied output */
    TICK(LM_OP_OUT);
    return m->logits;
}

int lm_argmax(const float *v, int n){
    int b = 0;
    for(int i = 1; i < n; i++) if(v[i] > v[b]) b = i;
    return b;
}

/* ---- prompt processing in batches ---- */

int lm_batch_ready(Lm *m){
    if(m->bmem) return 0;
    size_t d = (size_t)m->c.dim, h = (size_t)m->c.hidden, B = LM_BATCH, n = lm_batch_bytes(&m->c) / sizeof(float);
    float *p = m->bmem = block_alloc(n * sizeof(float));
    if(!p) return -1;
    memset(p, 0, n * sizeof(float));
    m->bx = p; p += B * d;
    m->bxb = p; p += B * d;
    m->bxb2 = p; p += B * d;
    m->bq = p; p += B * d;
    m->bk = p; p += B * d;
    m->bv = p; p += B * d;
    m->bhb = p; p += B * h;
    m->bhb2 = p;
    return 0;
}

/* o[v * rows + r] for the LM_BATCH vectors x[v * cols + k]. The slots past nb get copies of the last
   real vector (the kernel always takes four); their results are not used. */
static void mat_batch(const Lm *m, float *o, float *x, const int8_t *wq, const float *ws, int l, int cols, int rows, int nb){
    for(int v = nb; v < LM_BATCH; v++) memcpy(x + (size_t)v * (size_t)cols, x + (size_t)(nb - 1) * (size_t)cols, (size_t)cols * sizeof(float));
    int g = m->group ? m->group : cols;
    size_t gc = (size_t)(cols / g);
    const int8_t *w = wq + (size_t)l * (size_t)rows * (size_t)cols;
    const float *s = ws + (size_t)l * (size_t)rows * gc;
    for(int r = 0; r < rows; r += YIELD_ROWS){
        int n = rows - r < YIELD_ROWS ? rows - r : YIELD_ROWS;
        const int8_t *wr = w + (size_t)r * (size_t)cols;
        const float *sr = s + (size_t)r * gc;
#ifdef __psp__
        if(lm_use_vfpu && lm_use_gemm4 && g % 8 == 0){
            static float tmp[LM_BATCH * YIELD_ROWS] __attribute__((aligned(16)));
            gemm4_i8_vfpu(tmp, x, wr, sr, cols, n, g);          /* tmp[v * n + i] */
            for(int v = 0; v < LM_BATCH; v++)
                memcpy(o + (size_t)v * (size_t)rows + (size_t)r, tmp + (size_t)v * (size_t)n, (size_t)n * sizeof(float));
        }else
#endif
        for(int v = 0; v < LM_BATCH; v++)
            gemv_i8_ref(o + (size_t)v * (size_t)rows + (size_t)r, x + (size_t)v * (size_t)cols, wr, sr, cols, n, g);
        if(lm_yield) lm_yield();
    }
}

static void rope_one(float *q, float *k, int d, int hs, int pos){
    for(int j = 0; j < hs / 2; j++){
        float f = 1.0f / powf(10000.0f, (float)(2 * j) / (float)hs), a = (float)pos * f, co = cosf(a), si = sinf(a);
        for(int i = 2 * j; i < d; i += hs){
            float q0 = q[i], q1 = q[i + 1], k0 = k[i], k1 = k[i + 1];
            q[i] = q0 * co - q1 * si; q[i + 1] = q0 * si + q1 * co;
            k[i] = k0 * co - k1 * si; k[i + 1] = k0 * si + k1 * co;
        }
    }
}

const float *lm_forward_batch(Lm *m, const int *tok, int n, int pos, int want_logits){
    const LmConfig *c = &m->c;
    if(n <= 0 || pos < 0 || n > c->seq || pos > c->seq - n) return 0;   /* no int overflow in pos + n */
    for(int i = 0; i < n; i++) if(tok[i] < 0 || tok[i] >= c->vocab) return 0;
    if(!m->q8 || lm_batch_ready(m)){                       /* float32 models, or no memory: one by one */
        const float *lg = 0;
        for(int i = 0; i < n; i++) lg = lm_forward(m, tok[i], pos + i);
        return want_logits ? lg : 0;
    }
    int d = c->dim, h = c->hidden, hs = d / c->heads;
    size_t D = (size_t)d, H = (size_t)h;
    int g = m->group ? m->group : d, groups = d / g;
    for(int at = 0; at < n; at += LM_BATCH){
        int nb = n - at < LM_BATCH ? n - at : LM_BATCH, p0 = pos + at;
        for(int i = 0; i < nb; i++){                       /* rows of the int8 embedding */
            int t = tok[at + i];
            const int8_t *b = m->qemb + (size_t)(t / 4) * D * 4 + (size_t)(t % 4) * 4;
            const float *sc = m->semb + (size_t)(t / 4) * (size_t)groups * 4 + (size_t)(t % 4);
            for(int k = 0; k < d; k++) m->bx[(size_t)i * D + (size_t)k] = (float)b[(size_t)(k / 4) * 16 + (size_t)(k % 4)] * sc[(size_t)(k / g) * 4];
        }
        for(int l = 0; l < c->layers; l++){
            float *kc = m->kcache + (size_t)l * (size_t)c->seq * D, *vc = m->vcache + (size_t)l * (size_t)c->seq * D;
            for(int i = 0; i < nb; i++) rmsnorm(m->bxb + (size_t)i * D, m->bx + (size_t)i * D, m->att_norm + (size_t)l * D, d);
            mat_batch(m, m->bq, m->bxb, m->qwq, m->swq, l, d, d, nb);
            mat_batch(m, m->bk, m->bxb, m->qwk, m->swk, l, d, d, nb);
            mat_batch(m, m->bv, m->bxb, m->qwv, m->swv, l, d, d, nb);
            for(int i = 0; i < nb; i++){
                rope_one(m->bq + (size_t)i * D, m->bk + (size_t)i * D, d, hs, p0 + i);
                memcpy(kc + (size_t)(p0 + i) * D, m->bk + (size_t)i * D, D * sizeof(float));
                memcpy(vc + (size_t)(p0 + i) * D, m->bv + (size_t)i * D, D * sizeof(float));
            }
            for(int i = 0; i < nb; i++){                   /* causal: token i sees positions up to p0 + i */
                int last = p0 + i;
                for(int hh = 0; hh < c->heads; hh++){
                    const float *q = m->bq + (size_t)i * D + hh * hs;
                    float *att = m->att + hh * c->seq;
                    for(int t = 0; t <= last; t++){
                        const float *kt = kc + (size_t)t * D + hh * hs;
                        float s = 0.0f;
                        for(int j = 0; j < hs; j++) s += q[j] * kt[j];
                        att[t] = s / sqrtf((float)hs);
                    }
                    softmax(att, last + 1);
                    float *o = m->bxb + (size_t)i * D + hh * hs;
                    memset(o, 0, (size_t)hs * sizeof(float));
                    for(int t = 0; t <= last; t++){
                        const float *vt = vc + (size_t)t * D + hh * hs;
                        for(int j = 0; j < hs; j++) o[j] += att[t] * vt[j];
                    }
                }
            }
            mat_batch(m, m->bxb2, m->bxb, m->qwo, m->swo, l, d, d, nb);
            for(int i = 0; i < nb; i++){
                float *x = m->bx + (size_t)i * D, *xo = m->bxb2 + (size_t)i * D;
                for(int k = 0; k < d; k++) x[k] += xo[k];
                rmsnorm(m->bxb + (size_t)i * D, x, m->ffn_norm + (size_t)l * D, d);
            }
            mat_batch(m, m->bhb, m->bxb, m->qw1, m->sw1, l, d, h, nb);
            mat_batch(m, m->bhb2, m->bxb, m->qw3, m->sw3, l, d, h, nb);
            for(size_t i = 0; i < (size_t)nb * H; i++){ float a = m->bhb[i]; m->bhb[i] = a / (1.0f + expf(-a)) * m->bhb2[i]; }
            mat_batch(m, m->bxb, m->bhb, m->qw2, m->sw2, l, h, d, nb);
            for(int i = 0; i < nb; i++){
                float *x = m->bx + (size_t)i * D, *xo = m->bxb + (size_t)i * D;
                for(int k = 0; k < d; k++) x[k] += xo[k];
            }
        }
        if(at + nb == n && want_logits){                   /* only the last token's logits are needed */
            rmsnorm(m->x, m->bx + (size_t)(nb - 1) * D, m->out_norm, d);
            mat(m, m->logits, m->x, m->emb, m->qemb, m->semb, 0, d, c->vocab);
            return m->logits;
        }
    }
    return 0;
}
