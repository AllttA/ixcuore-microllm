/* Sampling and a prompt cache on top of lm.h. Portable C, no OS calls. */
#ifndef MICROLLM_GENERATE_H
#define MICROLLM_GENERATE_H
#include "microllm/lm.h"

/* Next token from logits[n]: temperature <= 0 is greedy (lm_argmax); otherwise softmax(logits /
   temperature) over the top_k largest logits (1 <= top_k <= LM_TOP_K_MAX; 0 or more means
   LM_TOP_K_MAX). rng is the sampler state (any nonzero seed); the same seed gives the same tokens. */
#define LM_TOP_K_MAX 64
int lm_sample(const float *logits, int n, float temperature, int top_k, unsigned *rng);

/* The model's KV cache as a prompt cache: lm_session_prefill() keeps the longest prefix the new
   prompt shares with what is already cached and computes only the rest, LM_BATCH tokens at a time.
   A chat whose prompt only grows at its end (history + new question) then costs only the new
   tokens. IXCuore OS 0.13.4 measured this on a PSP-3000 (docs/BENCHMARKS.md). */
typedef struct {
    Lm *m;
    int *tok;            /* tok[0..n): the tokens whose keys and values are in the cache, by position */
    int n;
    int use_batch;       /* 1 (default): lm_forward_batch for int8 models; 0: token by token */
} LmSession;

int lm_session_init(LmSession *s, Lm *m);   /* 0, or -1 no memory */
void lm_session_free(LmSession *s);
void lm_session_reset(LmSession *s);       /* forget the cache (it is overwritten, not cleared) */
/* Brings the cache to exactly toks[0..n) and returns the logits after the last token, or 0
   (n < 1, n > seq, bad token, no memory). *reused (may be 0) gets the number of tokens kept. */
const float *lm_session_prefill(LmSession *s, const int *toks, int n, int *reused);
/* Appends one token (generation); 0 when the context is full or the token is out of range. */
const float *lm_session_push(LmSession *s, int tok);

#endif
