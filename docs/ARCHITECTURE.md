# Architecture

## Layout

```
include/microllm/   public headers: lm.h (network, files), gemv.h (kernels),
                    tokenizer.h, generate.h (sampler, prompt cache)
src/                lm.c, gemv.c, tokenizer.c, generate.c: portable C11, no OS calls
platforms/desktop/  microllm.c: command line (info, generate, logits, tokenize, bench, random)
platforms/psp/      main.c + Makefile: PSP benchmark and generator (EBOOT.PBP)
training/           PyTorch model (model.py), prepare.py, train.py, export.py
tests/c/            unit tests, run under ASan and UBSan by `make test`
tests/python/       C against PyTorch and against SentencePiece
benchmarks/         result logs with their provenance; plot.py
tools/              build_psp.sh, run_ppsspp.py
```

The engine is four C files. Platform code lives only under `platforms/`. `__psp__` switches on
the VFPU kernels and `memalign`. Everywhere else the scalar loops run, and they are the reference.

## The network

A llama-style decoder, written to match `training/model.py` line by line:

```
x = emb[token]
for each layer:
    h = rmsnorm(x) * att_norm                         eps 1e-5
    q, k, v = h·Wq, h·Wk, h·Wv
    rotate q, k: RoPE on consecutive pairs (2i, 2i+1), angle pos · 10000^-((2i mod hs)/hs)
    store k, v at pos in the KV cache (float32)
    attention over positions 0..pos, per head, softmax(q·k / sqrt(hs))
    x += attn · Wo
    h = rmsnorm(x) * ffn_norm
    x += (silu(h·W1) * (h·W3)) · W2
logits = (rmsnorm(x) * out_norm) · embᵀ               tied output embedding
```

There are no biases and no dropout. Attention is full multi-head (keys and values have as many
heads as queries). Context length `seq` is fixed when the model is trained, because the KV cache
is allocated for it.

## Memory: one block

`lm_alloc` / `lm_alloc_q8` make **one** 16-byte-aligned allocation. It holds the weights first,
then the run state: activations, the RoPE table, attention scores, logits and the KV cache
(`2 × layers × seq × dim` floats). `lm_bytes()` / `lm_bytes_q8()` give its exact size before
anything is allocated, so an application can decide what fits. Decoding allocates nothing.
The only other allocation is the int8 batch buffer, made on the first batched call and sized by
`lm_batch_bytes()`.

`lm_load_stream` reads the header, allocates the block, then reads the weights from the stream
**directly into it**. On a 24 MiB machine that is the difference between a 16M model fitting or
not: no second copy of the file is held in RAM.

## File formats

Little-endian throughout.

**LYRALM01** (float32):

```
char[8]  "LYRALM01"
int32    dim, hidden, layers, heads, vocab, seq
float32  emb[vocab][dim]
         att_norm[layers][dim]
         wq[layers][dim][dim], wk, wv, wo        (rows = outputs)
         ffn_norm[layers][dim]
         w1[layers][hidden][dim], w2[layers][dim][hidden], w3[layers][hidden][dim]
         out_norm[dim]
vocab    per token: uint8 length, then that many bytes of UTF-8
```

**LYRALM02** (int8) adds `int32 group, int32 flags` to the header (40 bytes in all). Every
matrix kind (emb, wq, wk, wv, wo, w1, w2, w3) is stored as the int8 blocks of all its layers,
followed by their float32 scales. The norms stay float32, in the same order as LYRALM01.

- `group = 0`: one scale per output row. Otherwise one scale per `group` columns; `group` must
  divide the input width and be a multiple of 8.
- int8 values are symmetric: `round(w / s)` clamped to ±127, with `s = max|w| / 127` over the
  row or group.
- **Block order** (`src/gemv.c`): rows are taken four at a time, columns four at a time. Each
  16 bytes hold a 4×4 tile, row-major within the tile. The VFPU loads that with one `lv.q`.
- Scales of a matrix: `sc[((r / 4) * groups + g) * 4 + r % 4]`.

Vocabulary: id 0 is the unknown piece (stored as an empty string) and id 1 is end of text
(stored as `"\n"`). SentencePiece's word marker `▁` is stored as a plain space.

`flags` bit 0 belongs to IXCuore OS's dialogue models; the engine ignores it.

The loader rejects any header beyond the limits in `lm.h`, shapes the kernels cannot run, and
truncated files. `tests/c/test_load_fuzz.c` checks every truncation point in the header and
vocabulary and 400 corrupted headers under ASan.

## Kernels (`src/gemv.c`)

| code | what it does | used by the engine |
|---|---|---|
| `matmul_vfpu` (in `lm.c`) | float32 matrix × vector on the VFPU, 4×4 tiles with `vtfm4.q` | float32 models on the PSP |
| `gemv_i8x2_vfpu`, `gemv_i8_vfpu` | int8 matrix × float32 vector; int8 → float with `vc2i.s`; two or one accumulators | int8 models on the PSP (`i8x2` when `group % 8 == 0`, also per row) |
| `gemm4_i8_vfpu` | int8 matrix × 4 vectors | batched prompts on the PSP |
| `matmul_scalar`, `gemv_i8_ref`, `gemm4_i8_ref` | the same in plain C | every other platform; on the PSP when `lm_use_vfpu = 0` |
| `gemv_f16_*`, `gemv_i4_*`, `gemv_f32_vfpu4/8`, `gemm4_f32_vfpu` | experimental kernels from IXCuore OS's lab; the portable reference versions are tested in `tests/c/test_gemv.c` | not yet (no float16 or int4 file format) |

The pspdev assembler does not know the `vc2i.s` instruction, so it is emitted as a `.word`. The
encoding was checked against the VFPU documentation and on the console. On the PSP-3000, the
VFPU float32 path is 1.86–1.96× faster than the scalar C path (three runs), with logits equal to within 1e-6.

## Prompt batching

`lm_forward_batch(m, tokens, n, pos, want_logits)` runs `LM_BATCH = 4` tokens through each
layer together. Each int8 weight tile is loaded and expanded once and used for four tokens.
Attention for each of the four is still causal. Only the last token's logits are computed, and
only when asked for. Float32 models fall back to token by token.
`tests/c/test_lm.c` checks that batched and token-by-token give the same logits for every
remainder (n = 1..9) and over a full 127-token context.

## Prompt cache (`generate.c`)

`LmSession` remembers which tokens are in the KV cache. `lm_session_prefill(s, toks, n)` keeps the
longest common prefix with what is cached, recomputes from the first difference (always at least
the last token, to get its logits), and returns the logits. A chat that appends to its prompt
pays only for the new tokens. IXCuore OS also fills the cache with its fixed context while the
user is idle.

## Tokenizer

BPE over the model's own vocabulary, equal to SentencePiece BPE trained as in
`training/prepare.py`. The encoder starts from UTF-8 characters. It repeatedly merges the
adjacent pair whose concatenation has the smallest piece id: SentencePiece numbers merges in
priority order, so the smallest id is the merge it would make first.

As SentencePiece does, it puts one space in front, collapses whitespace runs and drops trailing
spaces. A run of unknown characters becomes a single id 0. Lookups use an FNV-1a hash table that
is never more than half full. `tests/python/test_tokenizer.py` compares 311 lines with
SentencePiece, mixing English and Russian text, unknown characters, emoji and whitespace edge
cases.

## Threading and globals

An `Lm` is used by one thread at a time. A few globals are process-wide:

- `lm_use_vfpu`: VFPU on or off.
- `lm_use_gemm4`: batched kernel on or off.
- `lm_yield`: a hook called between blocks of 64 rows. IXCuore OS used it to let the UI draw, but
  measured that it halved model speed without raising the frame rate, so it is off by default.
- `lm_clock` / `lm_prof_us`: optional per-operation profiler.

On the PSP, the calling thread must have `PSP_THREAD_ATTR_VFPU`.

## Correctness chain

1. PyTorch model == C engine (`tests/python/test_parity.py`): logits within 1e-4 relative
   (measured 7e-7), the same greedy tokens, in float32, int8 per row and int8 per 32 columns,
   both token by token and batched.
2. Scalar C == VFPU, measured on a physical PSP-3000: largest logit difference 1e-6.
3. Desktop == PSP: the same `last=` token after 64 greedy steps for every size on the PSP-3000,
   in PPSSPP and on the desktop (`tests/c/test_lm.c`).
4. The tokenizer equals SentencePiece (`tests/python/test_tokenizer.py`).
