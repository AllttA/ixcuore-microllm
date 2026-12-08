/* Derived from the encoder in IXCuore OS 0.13.6 psp/lmtalk.c (checked there against SentencePiece on
   3000 dialogue lines); here without static buffers or language-specific normalisation. */
#include "microllm/tokenizer.h"
#include <stdlib.h>
#include <string.h>

static unsigned hash_str(const char *s, size_t n){
    unsigned h = 2166136261u;                       /* FNV-1a */
    for(size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 16777619u;
    return h;
}

int lm_tok_init(LmTok *t, char *const *piece, int n){
    memset(t, 0, sizeof(*t));
    unsigned size = 16;
    while(size < 2u * (unsigned)(n > 0 ? n : 1)) size <<= 1;   /* at most half full: a miss always ends */
    t->slot = calloc(size, sizeof(int));
    if(!t->slot) return -1;
    t->piece = piece; t->n = n; t->mask = size - 1;
    for(int i = 0; i < n; i++){
        size_t len = strlen(piece[i]);
        if(!len || piece[i][0] == '\n') continue;          /* unknown and end-of-text are never merged */
        unsigned h = hash_str(piece[i], len) & t->mask;
        while(t->slot[h]){
            int j = t->slot[h] - 1;
            if(strlen(piece[j]) == len && !memcmp(piece[j], piece[i], len)) break;   /* keep the smaller id */
            h = (h + 1) & t->mask;
        }
        if(!t->slot[h]) t->slot[h] = i + 1;
    }
    return 0;
}

void lm_tok_free(LmTok *t){ free(t->slot); memset(t, 0, sizeof(*t)); }

int lm_tok_id(const LmTok *t, const char *s, size_t n){
    unsigned h = hash_str(s, n) & t->mask;
    while(t->slot[h]){
        int j = t->slot[h] - 1;
        if(strlen(t->piece[j]) == n && !memcmp(t->piece[j], s, n)) return j;
        h = (h + 1) & t->mask;
    }
    return -1;
}

const char *lm_tok_piece(const LmTok *t, int id){ return id >= 0 && id < t->n ? t->piece[id] : ""; }

static int utf8_len(unsigned char c){ return (c & 0xe0) == 0xc0 ? 2 : (c & 0xf0) == 0xe0 ? 3 : (c & 0xf8) == 0xf0 ? 4 : 1; }

int lm_tok_encode(const LmTok *t, const char *text, int *out, int cap){
    size_t len = strlen(text);
    char *s = malloc(len + 2);
    int *start = malloc(sizeof(int) * (LM_TOK_MAX_CHARS + 1)), *size = malloc(sizeof(int) * (LM_TOK_MAX_CHARS + 1));
    int k = 0, n = 0;
    if(!s || !start || !size){ n = -1; goto done; }
    {   /* as SentencePiece: one space in front, runs of whitespace become one space, none at the end */
        size_t o = 0;
        int space = 1;
        s[o++] = ' ';
        for(const char *p = text; *p; p++){
            int ws = *p == ' ' || *p == '\t' || *p == '\n' || *p == '\r';
            if(ws){ if(!space) s[o++] = ' '; space = 1; }
            else{ s[o++] = *p; space = 0; }
        }
        if(o > 1 && s[o - 1] == ' ') o--;
        s[o] = 0;
    }
    if(!s[1]) goto done;                                   /* empty or only whitespace: no tokens */
    for(size_t i = 0; s[i];){                              /* UTF-8 characters */
        if(k == LM_TOK_MAX_CHARS + 1){ n = -1; goto done; }
        int l = utf8_len((unsigned char)s[i]);
        for(int j = 1; j < l; j++) if(!s[i + (size_t)j]){ l = j; break; }   /* cut sequence at the end */
        start[k] = (int)i; size[k++] = l; i += (size_t)l;
    }
    for(;;){
        int best = -1, at = -1;
        for(int i = 0; i + 1 < k; i++){
            int id = lm_tok_id(t, s + start[i], (size_t)(size[i] + size[i + 1]));
            if(id >= 0 && (best < 0 || id < best)){ best = id; at = i; }
        }
        if(best < 0) break;
        size[at] += size[at + 1];
        memmove(start + at + 1, start + at + 2, (size_t)(k - at - 2) * sizeof(int));
        memmove(size + at + 1, size + at + 2, (size_t)(k - at - 2) * sizeof(int));
        k--;
    }
    for(int i = 0, prev_unknown = 0; i < k && n < cap; i++){
        int id = lm_tok_id(t, s + start[i], (size_t)size[i]);
        if(id < 0){                                        /* as SentencePiece: a run of unknown symbols is one id 0 */
            if(!prev_unknown) out[n++] = 0;
            prev_unknown = 1;
            continue;
        }
        out[n++] = id;
        prev_unknown = 0;
    }
done:
    free(s); free(start); free(size);
    return n;
}
