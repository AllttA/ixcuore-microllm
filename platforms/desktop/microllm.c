/* microllm: desktop command line for IXCuore MicroLLM (reference platform, scalar C kernels).

  microllm info MODEL
  microllm generate MODEL "prompt" [-n TOKENS] [-t TEMPERATURE] [-k TOP_K] [-s SEED]
  microllm logits MODEL N t0 t1 ...      logits after the prompt ids (line 1), N greedy ids (line 2)
  microllm tokenize MODEL < text         ids of every input line (UTF-8), one line of ids per line
  microllm bench [-n TOKENS] [--sizes 1,2,3,4,5]
  microllm random OUT --size N [--q8] [--group G] [--seed S]   write a model with random weights

Timings are wall-clock (CLOCK_MONOTONIC); peak RSS from getrusage. Exit codes: 0 ok, 2 usage,
3 cannot open, 5 bad model file, 6 out of memory, 7 generation failed. */
#define _POSIX_C_SOURCE 200809L
#include "microllm/lm.h"
#include "microllm/tokenizer.h"
#include "microllm/generate.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }

static long peak_rss_kib(void){
    struct rusage u;
    if(getrusage(RUSAGE_SELF, &u)) return -1;
#ifdef __APPLE__
    return u.ru_maxrss / 1024;
#else
    return u.ru_maxrss;
#endif
}

/* Same five shapes as the PSP benchmark (platforms/psp/main.c) and IXCuore OS psp/lmbench.c. */
static const LmConfig sizes[5] = {
    { 64, 192, 2, 4, 512, 128},
    {128, 384, 4, 4, 1024, 128},
    {192, 512, 6, 6, 2048, 128},
    {288, 768, 6, 6, 4096, 128},
    {384, 1024, 8, 8, 4096, 128},
};

typedef struct { FILE *f; char buf[65536]; size_t at, end; } Reader;

static int file_read(void *ctx, void *dst, size_t n){
    Reader *r = ctx;
    char *d = dst;
    while(n){
        if(r->at == r->end){
            if(n >= sizeof(r->buf)) return fread(d, 1, n, r->f) == n ? 0 : -1;   /* big blocks straight in */
            r->end = fread(r->buf, 1, sizeof(r->buf), r->f); r->at = 0;
            if(!r->end) return -1;
        }
        size_t k = r->end - r->at < n ? r->end - r->at : n;
        memcpy(d, r->buf + r->at, k);
        r->at += k; d += k; n -= k;
    }
    return 0;
}

static int load(const char *path, Lm *m, char ***vocab, int *flags, double *ms){
    static Reader r;
    r.f = fopen(path, "rb");
    if(!r.f){ fprintf(stderr, "cannot open %s\n", path); return 3; }
    r.at = r.end = 0;
    double t0 = now_ms();
    int e = lm_load_stream(m, file_read, &r, vocab, flags);
    if(ms) *ms = now_ms() - t0;
    fclose(r.f);
    if(e == -1){ fprintf(stderr, "%s: out of memory\n", path); return 6; }
    if(e){ fprintf(stderr, "%s: not a valid LYRALM01/LYRALM02 model\n", path); return 5; }
    return 0;
}

static long file_size(const char *path){
    FILE *f = fopen(path, "rb");
    if(!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

static void print_info(const Lm *m, const char *path){
    const LmConfig *c = &m->c;
    size_t total = m->q8 ? lm_bytes_q8(c, m->group) : lm_bytes(c);
    printf("file %s (%ld bytes)\n", path, file_size(path));
    printf("format %s group=%d\n", m->q8 ? "LYRALM02 int8" : "LYRALM01 float32", m->group);
    printf("dim=%d hidden=%d layers=%d heads=%d vocab=%d seq=%d\n", c->dim, c->hidden, c->layers, c->heads, c->vocab, c->seq);
    printf("params=%zu weight_bytes=%zu state_bytes=%zu model_block_bytes=%zu batch_bytes=%zu\n",
           lm_params(c), m->weight_bytes, m->state_floats * sizeof(float), total, m->q8 ? lm_batch_bytes(c) : (size_t)0);
}

static int cmd_info(int argc, char **argv){
    if(argc < 3) return 2;
    Lm m; char **vocab; int flags; double ms;
    int e = load(argv[2], &m, &vocab, &flags, &ms);
    if(e) return e;
    print_info(&m, argv[2]);
    printf("flags=%d load_ms=%.1f\n", flags, ms);
    lm_free_vocab(vocab, m.c.vocab);
    lm_free(&m);
    return 0;
}

static int cmd_generate(int argc, char **argv){
    if(argc < 4) return 2;
    int n_new = 64, top_k = 20;
    float temp = 0.0f;
    unsigned seed = 1u;
    for(int i = 4; i + 1 < argc; i += 2){
        if(!strcmp(argv[i], "-n")) n_new = atoi(argv[i + 1]);
        else if(!strcmp(argv[i], "-t")) temp = (float)atof(argv[i + 1]);
        else if(!strcmp(argv[i], "-k")) top_k = atoi(argv[i + 1]);
        else if(!strcmp(argv[i], "-s")) seed = (unsigned)strtoul(argv[i + 1], 0, 10);
        else return 2;
    }
    Lm m; char **vocab; int flags; double load_ms;
    int e = load(argv[2], &m, &vocab, &flags, &load_ms);
    if(e) return e;
    LmTok tok;
    LmSession s;
    int *ids = malloc(sizeof(int) * (size_t)m.c.seq);
    if(!ids || lm_tok_init(&tok, vocab, m.c.vocab) || lm_session_init(&s, &m)){ fprintf(stderr, "out of memory\n"); return 6; }
    double t0 = now_ms();
    int n = lm_tok_encode(&tok, argv[3], ids, m.c.seq - 1);
    if(n < 0){ fprintf(stderr, "prompt longer than %d characters\n", LM_TOK_MAX_CHARS); return 2; }
    if(n == 0){ ids[0] = 1; n = 1; }                    /* empty prompt: start after an end-of-text */
    const float *logits = lm_session_prefill(&s, ids, n, 0);
    if(!logits){ fprintf(stderr, "prompt failed\n"); return 7; }
    double t_prompt = now_ms(), t_first = -1.0;
    int made = 0;
    printf("%s", argv[3]);
    while(made < n_new && logits){
        int t = lm_sample(logits, m.c.vocab, temp, top_k, &seed);
        if(t_first < 0) t_first = now_ms();
        if(t == 1) break;                              /* end of text */
        fputs(lm_tok_piece(&tok, t), stdout);
        fflush(stdout);
        made++;
        logits = lm_session_push(&s, t);
    }
    double t_end = now_ms();
    printf("\n");
    double decode_s = (t_end - t_first) / 1e3;
    fprintf(stderr, "platform=desktop-scalar format=%s params=%zu load_ms=%.1f prompt_tokens=%d prompt_ms=%.2f "
            "ttft_ms=%.2f new_tokens=%d decode_tok_s=%.1f peak_rss_kib=%ld\n",
            m.q8 ? "int8" : "f32", lm_params(&m.c), load_ms, n, t_prompt - t0, t_first - t0, made,
            made > 1 && decode_s > 0 ? (double)(made - 1) / decode_s : 0.0, peak_rss_kib());
    lm_session_free(&s);
    lm_tok_free(&tok);
    free(ids);
    lm_free_vocab(vocab, m.c.vocab);
    lm_free(&m);
    return 0;
}

static int cmd_logits(int argc, char **argv){
    if(argc < 5) return 2;
    Lm m; char **vocab; int flags;
    int e = load(argv[2], &m, &vocab, &flags, 0);
    if(e) return e;
    int n = atoi(argv[3]), np = argc - 4, pos = 0;
    int *t = malloc(sizeof(int) * (size_t)np);
    if(!t) return 6;
    for(int i = 0; i < np; i++) t[i] = atoi(argv[4 + i]);
    const float *logits = 0;
    if(getenv("MICROLLM_BATCH")){ logits = lm_forward_batch(&m, t, np, 0, 1); pos = np; }
    else for(int i = 0; i < np; i++) logits = lm_forward(&m, t[i], pos++);
    free(t);
    if(!logits) return 7;
    for(int i = 0; i < m.c.vocab; i++) printf("%.6f%c", (double)logits[i], i + 1 < m.c.vocab ? ' ' : '\n');
    for(int i = 0; i < n && pos < m.c.seq; i++){
        int k = lm_argmax(logits, m.c.vocab);
        printf("%d%c", k, i + 1 < n && pos + 1 < m.c.seq ? ' ' : '\n');
        logits = lm_forward(&m, k, pos++);
    }
    lm_free_vocab(vocab, m.c.vocab);
    lm_free(&m);
    return 0;
}

static int cmd_tokenize(int argc, char **argv){
    if(argc < 3) return 2;
    Lm m; char **vocab; int flags;
    int e = load(argv[2], &m, &vocab, &flags, 0);
    if(e) return e;
    LmTok tok;
    static char line[1 << 16];
    static int ids[LM_TOK_MAX_CHARS];
    if(lm_tok_init(&tok, vocab, m.c.vocab)) return 6;
    int r = 0;
    while(fgets(line, sizeof(line), stdin)){
        size_t len = strlen(line);
        while(len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        int n = lm_tok_encode(&tok, line, ids, LM_TOK_MAX_CHARS);
        if(n < 0){ printf("too-long\n"); r = 7; continue; }
        for(int i = 0; i < n; i++) printf("%d%c", ids[i], i + 1 < n ? ' ' : '\n');
        if(!n) printf("\n");
    }
    lm_tok_free(&tok);
    lm_free_vocab(vocab, m.c.vocab);
    lm_free(&m);
    return r;
}

/* Greedy decode of `tokens` tokens from position 0: microseconds per token, and the last token (the
   same number as the PSP benchmark's last=, so the two can be compared). */
static double decode_us(Lm *m, int tokens, int *last){
    int tok = 1;
    double t0 = now_ms();
    for(int pos = 0; pos < tokens; pos++) tok = lm_argmax(lm_forward(m, tok, pos), m->c.vocab);
    *last = tok;
    return (now_ms() - t0) * 1e3 / tokens;
}

static int cmd_bench(int argc, char **argv){
    int tokens = 64, want[5] = {1, 1, 1, 1, 1};
    for(int i = 2; i + 1 < argc; i += 2){
        if(!strcmp(argv[i], "-n")) tokens = atoi(argv[i + 1]);
        else if(!strcmp(argv[i], "--sizes")){
            memset(want, 0, sizeof(want));
            for(const char *p = argv[i + 1]; *p; p++) if(*p >= '1' && *p <= '5') want[*p - '1'] = 1;
        }else return 2;
    }
    if(tokens < 1 || tokens > 128) return 2;
    printf("platform=desktop-scalar engine=" MICROLLM_VERSION " tokens=%d (random weights; speed does not depend on values)\n", tokens);
    printf("size format params model_kib us_per_token tok_s prompt64_batch_us_per_token last\n");
    for(int s = 0; s < 5; s++){
        if(!want[s]) continue;
        for(int q = 0; q < 2; q++){
            Lm m;
            int e = q ? lm_init_random_q8(&m, &sizes[s], 0, 7u + (unsigned)s) : lm_init_random(&m, &sizes[s], 7u + (unsigned)s);
            if(e){ printf("%d %s no-memory\n", s + 1, q ? "int8" : "f32"); continue; }
            int last;
            double us = decode_us(&m, tokens, &last);
            double batch = -1.0;
            if(q){                                     /* prompt of 64 tokens through lm_forward_batch */
                int t[64];
                for(int i = 0; i < 64; i++) t[i] = (37 * i + 11) % sizes[s].vocab;
                double t0 = now_ms();
                if(lm_forward_batch(&m, t, 64, 0, 1)) batch = (now_ms() - t0) * 1e3 / 64;
            }
            size_t bytes = q ? lm_bytes_q8(&sizes[s], 0) : lm_bytes(&sizes[s]);
            printf("%d %s %zu %zu %.0f %.1f %.0f %d\n", s + 1, q ? "int8" : "f32", lm_params(&sizes[s]), bytes / 1024,
                   us, 1e6 / us, batch, last);
            fflush(stdout);
            lm_free(&m);
        }
    }
    printf("peak_rss_kib=%ld\n", peak_rss_kib());
    return 0;
}

static int cmd_random(int argc, char **argv){
    if(argc < 5) return 2;
    int size = 0, q8 = 0, group = 0;
    unsigned seed = 7u;
    for(int i = 3; i < argc; i++){
        if(!strcmp(argv[i], "--size") && i + 1 < argc) size = atoi(argv[++i]);
        else if(!strcmp(argv[i], "--q8")) q8 = 1;
        else if(!strcmp(argv[i], "--group") && i + 1 < argc) group = atoi(argv[++i]);
        else if(!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)strtoul(argv[++i], 0, 10);
        else return 2;
    }
    if(size < 1 || size > 5) return 2;
    const LmConfig *c = &sizes[size - 1];
    Lm m;
    int e = q8 ? lm_init_random_q8(&m, c, group, seed) : lm_init_random(&m, c, seed);
    if(e) return e == -1 ? 6 : 2;
    FILE *f = fopen(argv[2], "wb");
    if(!f) return 3;
    int32_t h[8] = { c->dim, c->hidden, c->layers, c->heads, c->vocab, c->seq, group, 0 };
    fwrite(q8 ? LM_MAGIC_Q8 : LM_MAGIC, 1, 8, f);
    fwrite(h, 4, q8 ? 8 : 6, f);                       /* little-endian hosts only, like the loader */
    fwrite(m.mem, 1, m.weight_bytes, f);
    for(int i = 0; i < c->vocab; i++){                 /* synthetic pieces: unknown, end of text, then "t<i>" */
        char p[16];
        int n = i == 0 ? 0 : i == 1 ? 1 : snprintf(p, sizeof(p), " t%d", i);
        if(i == 1) p[0] = '\n';
        unsigned char len = (unsigned char)n;
        fwrite(&len, 1, 1, f);
        fwrite(p, 1, (size_t)n, f);
    }
    int bad = ferror(f);
    fclose(f);
    lm_free(&m);
    return bad ? 3 : 0;
}

int main(int argc, char **argv){
    int r = 2;
    if(argc >= 2){
        if(!strcmp(argv[1], "info")) r = cmd_info(argc, argv);
        else if(!strcmp(argv[1], "generate")) r = cmd_generate(argc, argv);
        else if(!strcmp(argv[1], "logits")) r = cmd_logits(argc, argv);
        else if(!strcmp(argv[1], "tokenize")) r = cmd_tokenize(argc, argv);
        else if(!strcmp(argv[1], "bench")) r = cmd_bench(argc, argv);
        else if(!strcmp(argv[1], "random")) r = cmd_random(argc, argv);
        else if(!strcmp(argv[1], "--version")){ puts(MICROLLM_VERSION); r = 0; }
    }
    if(r == 2) fprintf(stderr, "usage: microllm info|generate|logits|tokenize|bench|random ... (see the top of platforms/desktop/microllm.c)\n");
    return r;
}
