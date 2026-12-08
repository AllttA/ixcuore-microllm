/* The smallest complete program on the MicroLLM API: load a model file, encode a prompt, generate.
   Documented in docs/API.md; `make test` builds it and runs it on a random model.

     cc -std=c11 -O2 -Iinclude examples/minimal.c src/lm.c src/gemv.c src/tokenizer.c src/generate.c -lm
     ./a.out model.bin "Once upon a time" */
#include "microllm/lm.h"
#include "microllm/tokenizer.h"
#include "microllm/generate.h"
#include <stdio.h>
#include <stdlib.h>

/* lm_load_stream reads through this callback: exactly n bytes, 0 on success. */
static int read_file(void *ctx, void *dst, size_t n){ return fread(dst, 1, n, (FILE *)ctx) == n ? 0 : -1; }

int main(int argc, char **argv){
    if(argc < 3){ fprintf(stderr, "usage: %s MODEL PROMPT\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if(!f){ perror(argv[1]); return 3; }
    Lm m;
    char **vocab;
    int e = lm_load_stream(&m, read_file, f, &vocab, 0);   /* weights go straight into one block */
    fclose(f);
    if(e){ fprintf(stderr, e == -1 ? "out of memory\n" : "not a model file\n"); return 5; }

    LmTok tok;
    LmSession s;
    int *ids = malloc(sizeof(int) * (size_t)m.c.seq);
    int ok = ids && !lm_tok_init(&tok, vocab, m.c.vocab);
    if(ok && lm_session_init(&s, &m)){ lm_tok_free(&tok); ok = 0; }
    if(!ok){ free(ids); lm_free_vocab(vocab, m.c.vocab); lm_free(&m); return 6; }

    int n = lm_tok_encode(&tok, argv[2], ids, m.c.seq - 1);   /* leave room for at least one new token */
    if(n == 0){ ids[0] = 1; n = 1; }                          /* empty prompt: start after end-of-text */
    const float *logits = n > 0 ? lm_session_prefill(&s, ids, n, 0) : 0;
    unsigned rng = 42u;                                       /* sampler state: same seed, same text */
    printf("%s", argv[2]);
    for(int i = 0; logits && i < 100; i++){
        int t = lm_sample(logits, m.c.vocab, 0.8f, 40, &rng);  /* temperature 0.8, top-k 40 */
        if(t == 1) break;                                     /* id 1: end of text */
        fputs(lm_tok_piece(&tok, t), stdout);
        logits = lm_session_push(&s, t);                      /* 0 when the context is full */
    }
    printf("\n");

    lm_session_free(&s);
    lm_tok_free(&tok);
    free(ids);
    lm_free_vocab(vocab, m.c.vocab);
    lm_free(&m);
    return n > 0 ? 0 : 7;
}
