/* IXCuore MicroLLM: a tiny decoder-only transformer for very small machines.
   llama-style: RMSNorm, RoPE, SwiGLU, KV cache, tied input/output embedding, no biases.
   Portable C11, no OS calls: the same file runs on a desktop and on the Sony PSP (VFPU kernels).
   Weights are float32 (LYRALM01) or int8 with float32 scales (LYRALM02, training/export.py);
   activations and the KV cache are float32 in both.
   Threading: an Lm is used by one thread at a time. The globals below (lm_use_vfpu, lm_yield,
   lm_clock, lm_prof_us) are process-wide. */
#ifndef MICROLLM_LM_H
#define MICROLLM_LM_H
#include <stddef.h>
#include <stdint.h>

#define MICROLLM_VERSION "0.1.0"

typedef struct {
    int dim, hidden, layers, heads, vocab, seq;
} LmConfig;

typedef struct {
    LmConfig c;
    int q8, group;              /* q8: int8 matrices; group: columns per scale, 0 = one scale per row */
    float *mem;                 /* one 16-byte aligned block: weights, then run state */
    size_t weight_floats;       /* float32 models: number of weights */
    size_t weight_bytes, state_floats;
    /* float32 weights (q8: only the norms are set) */
    float *emb, *att_norm, *wq, *wk, *wv, *wo, *ffn_norm, *w1, *w2, *w3, *out_norm;
    /* int8 weights in gemv.h block order, all layers in a row, and their scales */
    int8_t *qemb, *qwq, *qwk, *qwv, *qwo, *qw1, *qw2, *qw3;
    float *semb, *swq, *swk, *swv, *swo, *sw1, *sw2, *sw3;
    /* state */
    float *x, *xb, *xb2, *hb, *hb2, *q, *rope, *att, *logits, *kcache, *vcache;
    /* lm_forward_batch: LM_BATCH tokens side by side, allocated on first use */
    float *bmem, *bx, *bxb, *bxb2, *bq, *bk, *bv, *bhb, *bhb2;
} Lm;
#define LM_BATCH 4

size_t lm_params(const LmConfig *c);
size_t lm_bytes(const LmConfig *c);            /* weights + state, float32: the whole allocation */
size_t lm_bytes_q8(const LmConfig *c, int group);
size_t lm_batch_bytes(const LmConfig *c);      /* extra block of lm_forward_batch (int8 models) */
/* 0; -1 no memory (also when the block would not fit in this machine's address space); -2 bad config
   (outside the LM_MAX limits below, or a shape the kernels cannot take). Weights are uninitialised. */
int lm_alloc(Lm *m, const LmConfig *c);
int lm_alloc_q8(Lm *m, const LmConfig *c, int group);
int lm_init_random(Lm *m, const LmConfig *c, unsigned seed);   /* same results as lm_alloc */
/* Random float32 weights quantized to int8 (benchmarks): same results as lm_alloc_q8. */
int lm_init_random_q8(Lm *m, const LmConfig *c, int group, unsigned seed);

/* Model file, little-endian:
   "LYRALM01", int32 dim hidden layers heads vocab seq, float32 weights in the order of lm_alloc,
   then per token: uint8 length + UTF-8 text.
   "LYRALM02" adds int32 group and int32 flags to the header (40 bytes); the weights are the int8
   blob of lm_alloc_q8. Piece 1 is the end-of-text token ("\n"), piece 0 the unknown token (""). */
#define LM_MAGIC "LYRALM01"
#define LM_MAGIC_Q8 "LYRALM02"
#define LM_HEADER 32
#define LM_HEADER_Q8 40
#define LM_FLAG_TURN_CONTEXT 1   /* application flag (IXCuore OS dialogue models); the engine ignores it */
/* Limits accepted by lm_alloc, lm_alloc_q8 and the loaders (outside them: -2). */
#define LM_MAX_VOCAB 65536
#define LM_MAX_DIM 4096
#define LM_MAX_HIDDEN 16384
#define LM_MAX_LAYERS 64
#define LM_MAX_SEQ 4096

/* From a file in memory (weights are copied; the buffer can be freed afterwards).
   0, -1 memory, -2 format. *vocab gets vocab strings (lm_free_vocab). */
int lm_load(Lm *m, const unsigned char *file, size_t size, char ***vocab);
/* From a stream: weights are read straight into the model block, so no second copy of the file is
   needed (the PSP has 24 MiB for everything). read() fills exactly n bytes and returns 0, or nonzero
   on error; give it a buffered reader, the vocabulary is read in small pieces. flags may be 0. */
typedef int (*lm_read_fn)(void *ctx, void *dst, size_t n);
int lm_load_stream(Lm *m, lm_read_fn read, void *ctx, char ***vocab, int *flags);
void lm_free_vocab(char **vocab, int n);
void lm_free(Lm *m);

/* Logits[vocab] after token at position pos (0 <= pos < seq, positions in order), or 0 when token or
   pos is out of range. The returned buffer belongs to the model and changes on the next call. */
const float *lm_forward(Lm *m, int token, int pos);
/* The tokens tok[0..n-1] at positions pos..pos+n-1, LM_BATCH at a time (int8 models: each weight block
   is read and converted once per batch). Logits only for the last token, and only when want_logits;
   returns them, or 0 (also on a bad argument). Float32 models go token by token.
   lm_batch_ready: 0, or -1 no memory. */
const float *lm_forward_batch(Lm *m, const int *tok, int n, int pos, int want_logits);
int lm_batch_ready(Lm *m);
/* PSP only: 1 (default) uses gemm4_i8_vfpu in lm_forward_batch, 0 the reference loop. */
extern int lm_use_gemm4;
int lm_argmax(const float *v, int n);
/* PSP only: 1 (default) multiplies on the VFPU, 0 uses the portable scalar loop (reference/check).
   The calling thread needs PSP_THREAD_ATTR_VFPU. Ignored elsewhere. */
extern int lm_use_vfpu;
/* Called between blocks of 64 output rows of every matrix product when set (default: not set).
   On the PSP, sleeping there to let the graphics engine draw halved the model's speed without raising
   the frame rate (measured, docs/BENCHMARKS.md), so it is off by default. */
extern void (*lm_yield)(void);

/* Per-operation profiler. When lm_clock is set (microseconds), lm_forward adds the time of each
   stage to lm_prof_us; when it is null (default) nothing is measured. */
enum { LM_OP_EMB, LM_OP_RMSNORM, LM_OP_QKV, LM_OP_ROPE, LM_OP_SCORES, LM_OP_SOFTMAX, LM_OP_ATTV,
       LM_OP_WO, LM_OP_FFN_UP, LM_OP_SILU, LM_OP_FFN_DOWN, LM_OP_RESID, LM_OP_OUT, LM_OPS };
extern unsigned (*lm_clock)(void);
extern unsigned lm_prof_us[LM_OPS];
extern const char *const lm_op_names[LM_OPS];

#endif
