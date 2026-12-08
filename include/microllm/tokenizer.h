/* Byte-pair encoding over the model's own vocabulary, equal to SentencePiece BPE as trained by
   training/prepare.py: start from UTF-8 characters, repeatedly merge the adjacent pair whose
   concatenation is the vocabulary piece with the smallest id (SentencePiece gives merges ids in
   priority order). SentencePiece's "\xE2\x96\x81" word marker is stored as a plain space in model files,
   and the encoder puts one space before the text and collapses runs of whitespace, as SentencePiece
   does by default. Unicode normalisation (NFKC) is not done: normalise text the way the training
   corpus was cleaned.
   Characters that are not in the vocabulary become id 0 (unknown), a run of them one id 0, as in
   SentencePiece; there is no byte fallback.
   Checked against SentencePiece by tests/python/test_tokenizer.py. Portable C, no OS calls. */
#ifndef MICROLLM_TOKENIZER_H
#define MICROLLM_TOKENIZER_H
#include <stddef.h>

typedef struct {
    char *const *piece;   /* the model's vocabulary (lm_load); not copied, must outlive the tokenizer */
    int n;
    int *slot;            /* open-addressing table: piece id + 1, 0 = empty */
    unsigned mask;
} LmTok;

int lm_tok_init(LmTok *t, char *const *piece, int n);   /* 0, or -1 no memory */
void lm_tok_free(LmTok *t);
int lm_tok_id(const LmTok *t, const char *s, size_t n); /* the id of the piece s[0..n), or -1 */
/* Encodes text (UTF-8) to at most cap ids; returns the count, or -1 when the text has more than
   LM_TOK_MAX_CHARS characters (encode it in parts, for example line by line). */
#define LM_TOK_MAX_CHARS 1024
int lm_tok_encode(const LmTok *t, const char *text, int *out, int cap);
/* Text of an id for printing: "" for out-of-range ids. */
const char *lm_tok_piece(const LmTok *t, int id);

#endif
