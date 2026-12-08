/* Sampling and the prompt cache. The cache logic is the one of IXCuore OS 0.13.4-0.13.6 psp/lmtalk.c
   (compute, shared_start), made independent of the application. */
#include "microllm/generate.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static unsigned xorshift(unsigned *s){
    unsigned x = *s ? *s : 2463534242u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *s = x;
}

int lm_sample(const float *logits, int n, float temperature, int top_k, unsigned *rng){
    if(temperature <= 0.0f || n < 2) return lm_argmax(logits, n);
    if(top_k <= 0 || top_k > LM_TOP_K_MAX) top_k = LM_TOP_K_MAX;
    if(top_k > n) top_k = n;
    int id[LM_TOP_K_MAX], k = 0;
    for(int i = 0; i < n; i++){                         /* the top_k largest, kept sorted (k is small) */
        if(k == top_k && logits[i] <= logits[id[k - 1]]) continue;
        int j = k < top_k ? k++ : k - 1;
        while(j > 0 && logits[id[j - 1]] < logits[i]){ id[j] = id[j - 1]; j--; }
        id[j] = i;
    }
    float p[LM_TOP_K_MAX], sum = 0.0f, top = logits[id[0]];
    for(int i = 0; i < k; i++){ p[i] = expf((logits[id[i]] - top) / temperature); sum += p[i]; }
    float r = (float)(xorshift(rng) >> 8) / 16777216.0f * sum;
    for(int i = 0; i < k; i++){ r -= p[i]; if(r < 0.0f) return id[i]; }
    return id[k - 1];
}

int lm_session_init(LmSession *s, Lm *m){
    s->m = m;
    s->n = 0;
    s->use_batch = 1;
    s->tok = malloc(sizeof(int) * (size_t)m->c.seq);
    return s->tok ? 0 : -1;
}

void lm_session_free(LmSession *s){ free(s->tok); memset(s, 0, sizeof(*s)); }

void lm_session_reset(LmSession *s){ s->n = 0; }

const float *lm_session_prefill(LmSession *s, const int *toks, int n, int *reused){
    Lm *m = s->m;
    if(reused) *reused = 0;
    if(n < 1 || n > m->c.seq) return 0;
    for(int i = 0; i < n; i++) if(toks[i] < 0 || toks[i] >= m->c.vocab) return 0;
    int pos = 0;                                        /* the last token is always computed: its logits */
    while(pos < n - 1 && pos < s->n && s->tok[pos] == toks[pos]) pos++;
    if(reused) *reused = pos;
    s->n = pos;
    const float *logits = 0;
    for(int at = pos; at < n; at += LM_BATCH){
        int nb = n - at < LM_BATCH ? n - at : LM_BATCH;
        if(s->use_batch && m->q8) logits = lm_forward_batch(m, toks + at, nb, at, at + nb == n);
        else for(int i = 0; i < nb; i++) logits = lm_forward(m, toks[at + i], at + i);
        if(!logits && at + nb == n) return 0;
        memcpy(s->tok + at, toks + at, sizeof(int) * (size_t)nb);
        s->n = at + nb;
    }
    return logits;
}

const float *lm_session_push(LmSession *s, int tok){
    if(s->n >= s->m->c.seq) return 0;
    const float *logits = lm_forward(s->m, tok, s->n);
    if(logits) s->tok[s->n++] = tok;
    return logits;
}
