# Changelog

## 0.1.0 (2026-12-07)

The engine of IXCuore OS 0.13.6, released on its own.

**From IXCuore OS** (unchanged hot loops):

- float32 and int8 llama-style decoder (`src/lm.c`), VFPU kernels for the PSP (`src/gemv.c`)
- batched int8 prompts (`lm_forward_batch`, four tokens at a time)
- the LYRALM01 / LYRALM02 file formats

**New or changed for the standalone release:**

- `lm_forward` and `lm_forward_batch` reject token ids and positions out of range. In IXCuore OS,
  a position at or past `seq` wrote past the KV cache.
- One validated loader for files in memory and for streams (`lm_load_stream`). The weights go
  straight into the model block; header limits and shapes are checked first.
- Block sizes are checked in 64-bit arithmetic before allocation. On a 32-bit machine (the PSP), a
  header within the format limits could wrap the `size_t` size and give a block smaller than the
  model. `lm_forward_batch` no longer overflows `int` in `pos + n`. The format limits now apply to
  `lm_alloc` and `lm_alloc_q8` too, not only to the loader.
- The tokenizer (`src/tokenizer.c`) is now a separate module. It merges a run of unknown
  characters into one id 0, as SentencePiece does. IXCuore OS's encoder gave one id per character.
- `src/generate.c`: top-k / temperature sampler, and `LmSession`, a prompt cache over the KV cache.
- Desktop command line `microllm`: info, generate, logits, tokenize, bench, random.
- Standalone PSP app (`platforms/psp`): VFPU check, benchmark, and generation from `MODEL.BIN`.
  Measured on a physical PSP-3000 on 2026-12-07 (`benchmarks/results/`). `make DEV_RETURN=1`
  builds a development variant that starts the calling app again when it is done.
- Training tools (`training/`): prepare (with document separators and a held-out file), train
  (checkpoints every N steps, `--resume`, bf16 on CUDA), export with a quantization report,
  and `compare.py` (fixed prompts through the C engine, float32 against int8).
- Reference models, released as files of the release (not in Git): TinyStories 7.2M (int8 and
  float32) and 15.7M (int8), trained for this release; quality and PSP-3000 figures in
  `docs/BENCHMARKS.md`, licence notes in `models/README.md`.
- `docs/API.md` and `examples/minimal.c`, which `make test` builds and runs.
- `benchmarks/summarize.py`: median and spread over several PSP runs; `tools/release.sh`:
  reproducible source and PSP archives with `SHA256SUMS`.
- Tests:
  - C under ASan/UBSan: kernels, the network, parity with PSP-3000 tokens, batching, the prompt
    cache, the tokenizer, loader fuzzing, the size guard.
  - Python: C against PyTorch, and the tokenizer against SentencePiece.
