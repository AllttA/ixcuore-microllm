# C API

Three headers in `include/microllm/`, four source files in `src/`. Plain C11, no OS calls, no global
state apart from the switches listed at the end. Copy `src/` and `include/` into your project; there
is nothing to configure.

| header | what it gives you |
|---|---|
| `lm.h` | the network: model files, memory block, `lm_forward`, batched prompts |
| `tokenizer.h` | text to token ids, equal to SentencePiece BPE as trained by `training/prepare.py` |
| `generate.h` | sampling, and `LmSession`, which reuses the KV cache as a prompt cache |
| `gemv.h` | the matrix–vector kernels, if you want them on their own |

The headers are the reference: every function has its contract next to its declaration. This page is
the overview.

## A complete program

[`examples/minimal.c`](../examples/minimal.c), 51 lines, built and run by `make test`:

```c
FILE *f = fopen(path, "rb");
Lm m; char **vocab;
if(lm_load_stream(&m, read_file, f, &vocab, 0)) ...     /* -1 no memory, -2 not a valid file */

LmTok tok; LmSession s;
lm_tok_init(&tok, vocab, m.c.vocab);
lm_session_init(&s, &m);

int n = lm_tok_encode(&tok, prompt, ids, m.c.seq - 1);  /* -1: prompt over LM_TOK_MAX_CHARS */
const float *logits = lm_session_prefill(&s, ids, n, 0);
while(logits){
    int t = lm_sample(logits, m.c.vocab, 0.8f, 40, &rng);
    if(t == 1) break;                                    /* end of text */
    fputs(lm_tok_piece(&tok, t), stdout);
    logits = lm_session_push(&s, t);                     /* 0 when the context is full */
}
```

## Memory

A model is **one allocation**: weights, then the run state (activations and a float32 KV cache).
Its size is known before loading:

```c
size_t bytes = lm_bytes(&cfg);            /* float32 model */
size_t bytes = lm_bytes_q8(&cfg, group);  /* int8 model, group = columns per scale (0 = per row) */
```

The streaming loader reads the weights straight into that block, so a file never sits in memory
next to the model. Batched prompts on int8 models add one more block of `lm_batch_bytes(&cfg)`
(12 KiB for the smallest benchmark shape, 68 KiB for the largest), allocated on first use; if that
fails, they fall back to one token at a time. The tokenizer allocates a hash table of
ints, the smallest power of two that is at least `2 * vocab`; a session allocates `seq` ints.

`lm_free`, `lm_free_vocab`, `lm_tok_free` and `lm_session_free` release everything; every failure
path of the loader frees what it allocated (checked under AddressSanitizer by
`tests/c/test_load_fuzz.c`).

## Return values

| call | success | failure |
|---|---|---|
| `lm_load`, `lm_load_stream`, `lm_alloc*`, `lm_init_random*` | 0 | -1 no memory (also: block larger than the address space), -2 bad file or config |
| `lm_forward`, `lm_forward_batch`, `lm_session_prefill`, `lm_session_push` | logits (owned by the model, valid until the next call) | `NULL`: token or position out of range, context full, no memory |
| `lm_tok_init`, `lm_session_init`, `lm_batch_ready` | 0 | -1 no memory |
| `lm_tok_encode` | number of ids written (at most `cap`) | -1: more than `LM_TOK_MAX_CHARS` (1024) characters |
| `lm_sample`, `lm_argmax` | a token id in `[0, vocab)` | — |

## Model files

`LYRALM01` (float32) and `LYRALM02` (int8 with float32 scales), little-endian. The layout is in a
comment in `lm.h`; `training/model.py` writes both. The loader checks the magic, every header field
against `LM_MAX_*`, the shapes the kernels need, the block size against the address space, and that
the file is long enough. A file that fails any of these is refused before anything is read into the
model. Truncated and corrupted files are part of the test suite.

Token ids: 0 is the unknown token, 1 the end of text. There is no BOS token; an empty prompt starts
after an end-of-text token (id 1), as in training.

## Prompt cache

`lm_session_prefill(&s, toks, n, &reused)` keeps the longest prefix that `toks` shares with what is
already in the cache and computes only the rest, four tokens per pass over the weights for int8
models. A chat whose prompt grows only at its end (history plus a new question) pays only for the
new tokens. `reused` tells you how many were kept.

## Threads and globals

An `Lm`, an `LmTok` and an `LmSession` are each used by one thread at a time. Several models can
live side by side. Process-wide switches, all optional:

| global | default | meaning |
|---|---|---|
| `lm_use_vfpu` | 1 | PSP: VFPU kernels; 0 = portable C (reference). Ignored elsewhere |
| `lm_use_gemm4` | 1 | PSP: batched int8 kernel for prompts |
| `lm_yield` | `NULL` | called between blocks of 64 output rows, e.g. to let a UI thread run |
| `lm_clock`, `lm_prof_us` | `NULL` | per-operation profiler: set `lm_clock` to a microsecond clock |

On the PSP, the thread that calls the engine needs `PSP_THREAD_ATTR_VFPU`.

## Limits

`LM_MAX_VOCAB` 65536, `LM_MAX_DIM` 4096, `LM_MAX_HIDDEN` 16384, `LM_MAX_LAYERS` 64,
`LM_MAX_SEQ` 4096. `dim` must divide by `heads`, and the head size must be even. int8 needs `dim`
and `hidden` to be multiples of 8, `vocab` a multiple of 4, and `group` (if not 0) a multiple of 8
that divides `dim` and `hidden`. These are format limits; what fits in memory is the block size above.
