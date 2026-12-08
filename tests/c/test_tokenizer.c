/* BPE encoder on a hand-made vocabulary: merge priority by id, unknown characters, whitespace. */
#include "microllm/tokenizer.h"
#include "check.h"
#include <string.h>

int main(void){
    /* ids: 0 unk, 1 end of text, then characters and merges; a lower id merges first */
    char *v[] = { "", "\n", " ", "a", "b", "c", " a", "ab", " ab", "bc", "\xd0\xbb", " \xd0\xbb" };
    int n = (int)(sizeof(v) / sizeof(v[0]));
    LmTok t;
    CHECK(lm_tok_init(&t, v, n) == 0, "init");
    int out[32], k;

    k = lm_tok_encode(&t, "ab", out, 32);          /* " a" (6) beats "ab" (7), then " ab" (8) */
    CHECK(k == 1 && out[0] == 8, "ab -> %d tokens, first %d", k, out[0]);

    k = lm_tok_encode(&t, "abc", out, 32);         /* " ab" + "c": "bc" (9) loses to " a"/" ab" */
    CHECK(k == 2 && out[0] == 8 && out[1] == 5, "abc -> %d [%d %d]", k, out[0], out[1]);

    k = lm_tok_encode(&t, "  a \n\t b  ", out, 32); /* whitespace collapsed: " a b" */
    CHECK(k == 3 && out[0] == 6 && out[1] == 2 && out[2] == 4, "spaces -> %d [%d %d %d]", k, out[0], out[1], out[2]);

    k = lm_tok_encode(&t, "x", out, 32);           /* unknown character */
    CHECK(k == 2 && out[0] == 2 && out[1] == 0, "unknown -> %d [%d %d]", k, out[0], out[1]);

    k = lm_tok_encode(&t, "xqz", out, 32);         /* a run of unknown characters is one id 0, as SentencePiece */
    CHECK(k == 2 && out[0] == 2 && out[1] == 0, "unknown run -> %d [%d %d]", k, out[0], out[1]);
    k = lm_tok_encode(&t, "xaq", out, 32);         /* known characters split the runs */
    CHECK(k == 4 && out[0] == 2 && out[1] == 0 && out[2] == 3 && out[3] == 0, "split runs -> %d", k);

    k = lm_tok_encode(&t, "\xd0\xbb", out, 32);    /* two-byte UTF-8 character merges with the space */
    CHECK(k == 1 && out[0] == 11, "utf8 -> %d [%d]", k, out[0]);

    k = lm_tok_encode(&t, "", out, 32);
    CHECK(k == 0, "empty -> %d", k);
    k = lm_tok_encode(&t, "   ", out, 32);
    CHECK(k == 0, "blank -> %d", k);

    k = lm_tok_encode(&t, "ab ab ab", out, 2);     /* cap respected */
    CHECK(k == 2, "cap -> %d", k);

    k = lm_tok_encode(&t, "\xd0", out, 32);        /* a cut UTF-8 sequence does not read past the end */
    CHECK(k == 2, "cut utf8 -> %d", k);

    static char big[LM_TOK_MAX_CHARS + 10];
    memset(big, 'a', sizeof(big) - 1);
    CHECK(lm_tok_encode(&t, big, out, 32) == -1, "too long text not refused");

    CHECK(lm_tok_id(&t, " ab", 3) == 8 && lm_tok_id(&t, "zz", 2) == -1, "lookup");
    CHECK(!strcmp(lm_tok_piece(&t, 8), " ab") && !strcmp(lm_tok_piece(&t, 99), ""), "piece");
    lm_tok_free(&t);
    return test_done("test_tokenizer");
}
