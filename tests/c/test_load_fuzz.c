/* Model files: a valid file loads back to the same model; truncated and corrupted files are refused
   or load without reading or writing out of bounds (run under ASan/UBSan). */
#include "microllm/lm.h"
#include "check.h"
#include <string.h>

static unsigned char *make_file(int q8, size_t *size){
    static const LmConfig c = { 64, 192, 2, 4, 512, 128 };
    Lm m;
    if(q8 ? lm_init_random_q8(&m, &c, 32, 4u) : lm_init_random(&m, &c, 4u)) return 0;
    size_t header = q8 ? LM_HEADER_Q8 : LM_HEADER, vocab = 0;
    for(int i = 0; i < c.vocab; i++) vocab += 1 + (size_t)(i ? 4 : 0);
    *size = header + m.weight_bytes + vocab;
    unsigned char *f = malloc(*size), *p = f;
    if(!f){ lm_free(&m); return 0; }
    int32_t h[8] = { c.dim, c.hidden, c.layers, c.heads, c.vocab, c.seq, 32, 0 };
    memcpy(p, q8 ? LM_MAGIC_Q8 : LM_MAGIC, 8); p += 8;
    memcpy(p, h, header - 8); p += header - 8;
    memcpy(p, m.mem, m.weight_bytes); p += m.weight_bytes;
    for(int i = 0; i < c.vocab; i++){
        if(!i){ *p++ = 0; continue; }
        *p++ = 4; memcpy(p, "tok_", 4); p += 4;
    }
    lm_free(&m);
    return f;
}

int main(void){
    for(int q8 = 0; q8 < 2; q8++){
        size_t size;
        unsigned char *f = make_file(q8, &size);
        CHECK(f != 0, "make file");
        if(!f) continue;
        Lm m; char **v;
        CHECK(lm_load(&m, f, size, &v) == 0, "valid file q8=%d refused", q8);
        CHECK(m.q8 == q8 && m.c.vocab == 512 && !strcmp(v[5], "tok_"), "loaded fields");
        const float *a = lm_forward(&m, 7, 0);
        Lm r;
        if(q8) lm_init_random_q8(&r, &m.c, 32, 4u); else lm_init_random(&r, &m.c, 4u);
        const float *b = lm_forward(&r, 7, 0);
        CHECK(a && b && !memcmp(a, b, 512 * sizeof(float)), "loaded model differs from the one written");
        lm_free(&r);
        lm_free_vocab(v, m.c.vocab); lm_free(&m);

        /* every truncation in the header and vocabulary, a sample of them in the weights */
        int refused = 0, tried = 0;
        for(size_t n = 0; n < size; n += (n < 64 || n > size - 2600) ? 1 : 997){
            tried++;
            if(lm_load(&m, f, n, &v) != 0){ refused++; CHECK(v == 0, "vocab left after failure"); continue; }
            lm_free_vocab(v, m.c.vocab); lm_free(&m);
        }
        CHECK(refused == tried, "q8=%d: %d of %d truncated files loaded", q8, tried - refused, tried);

        /* corrupted header fields: refused or loaded, never a crash; absurd sizes are refused */
        unsigned char *g = malloc(size);
        unsigned rng = 9u;
        for(int k = 0; k < 400; k++){
            memcpy(g, f, size);
            rng = rng * 1664525u + 1013904223u;
            size_t at = 8 + (rng >> 8) % (q8 ? 32 : 24);
            g[at] = (unsigned char)(rng >> 3);
            if(lm_load(&m, g, size, &v) == 0){ lm_forward(&m, 0, 0); lm_free_vocab(v, m.c.vocab); lm_free(&m); }
        }
        memcpy(g, f, size);
        int32_t huge = 1 << 30;
        memcpy(g + 8, &huge, 4);
        CHECK(lm_load(&m, g, size, &v) == -2, "dim 2^30 accepted");
        memcpy(g, f, size);
        memcpy(g + 8 + 5 * 4, &huge, 4);
        CHECK(lm_load(&m, g, size, &v) == -2, "seq 2^30 accepted");
        /* the largest header within the limits: about 50 GiB of weights. Refused as -1 (no memory, or
           more than a 32-bit address space such as the PSP's), never a wrapped, too small block */
        memcpy(g, f, size);
        int32_t big[6] = { LM_MAX_DIM, LM_MAX_HIDDEN, LM_MAX_LAYERS, 8, 4096, LM_MAX_SEQ };
        memcpy(g + 8, big, sizeof(big));
        CHECK(lm_load(&m, g, size, &v) == -1 && v == 0, "q8=%d: largest header not refused as no memory", q8);
        memcpy(g, f, size);
        g[0] = 'X';
        CHECK(lm_load(&m, g, size, &v) == -2, "bad magic accepted");
        free(g);
        free(f);
    }
#ifdef LM_SIZE_LIMIT
    {   /* 1.6 GB of float32 weights: over the test's LM_SIZE_LIMIT, so refused before any allocation */
        static const LmConfig c = { 1024, 4096, 24, 8, 4096, 128 };
        Lm m;
        CHECK(lm_alloc(&m, &c) == -1 && m.mem == 0, "block over LM_SIZE_LIMIT allocated");
    }
#endif
    return test_done("test_load_fuzz");
}
