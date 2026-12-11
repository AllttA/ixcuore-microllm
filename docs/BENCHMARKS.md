# Benchmarks

Every number here comes from a log in [`benchmarks/results/`](../benchmarks/results/), except the
third-party PSP-1000 report, which is marked. Each log says where it was measured. The kinds are
never mixed:

| Label | Meaning |
|---|---|
| **PSP-3000** | a physical Sony PSP-3000 (motherboard 09g, custom firmware 6.60 PROMOD-C2P), CPU at 333 MHz |
| **PPSSPP** | the PPSSPP 1.20.4 emulator on a PC. Its timings are the PC's, so we use it **only for functional checks** |
| **Third party** | a physical console tested by someone else with the v0.1.0 release, as they reported it |
| **Desktop** | `build/microllm` on an Intel Xeon E5-2680 v4 (WSL2, Ubuntu 22.04, gcc 11.4, `-O2`, one thread), using the portable scalar C kernels |

Nothing on this page is an estimate. Where we have no measurement, the table says so.

![Decode speed on a physical PSP-3000](img/psp3000_tokens_per_second.svg)

## Model shapes

The five shapes the benchmarks use. You can train any other shape too, within the limits in
`include/microllm/lm.h`.

| size | dim | hidden | layers | heads | vocab | context | parameters | float32 block | int8 block |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 192 | 2 | 4 | 512 | 128 | 139,584 | 679 KiB | 279 KiB |
| 2 | 128 | 384 | 4 | 4 | 1024 | 128 | 984,192 | 4,367 KiB | 1,513 KiB |
| 3 | 192 | 512 | 6 | 6 | 2048 | 128 | 3,049,920 | 13,083 KiB | 4,210 KiB |
| 4 | 288 | 768 | 6 | 6 | 4096 | 128 | 7,155,360 | 29,708 KiB | 8,842 KiB |
| 5 | 384 | 1024 | 8 | 8 | 4096 | 128 | 15,735,168 | 64,571 KiB | 18,631 KiB |

The "block" is the engine's entire allocation for a model: weights, KV cache (float32) and
activations. Nothing else gets allocated per token. Batched prompts in int8 add
`lm_batch_bytes()`, which is 12 KiB for size 1 and 68 KiB for size 5.

There are two kinds of measurement below, kept apart:

- **Synthetic** (this section and the next three): random weights, five fixed shapes. Speed does
  not depend on the values of the weights, so these measure the engine.
- **Trained model** ([below](#trained-model-tinystories-72m)): a model trained on real text, with its
  quality, load time and time to first token.

## Decode speed on the PSP-3000 (synthetic)

**PSP-3000**, the standalone app (`platforms/psp`, MicroLLM 0.1.0), 2026-12-07, 333 MHz, VFPU on,
random weights, 64 greedy tokens from position 0. Nothing else was running: IXCuore OS started the
app over its development link, exited, and was started again by the app when it finished. This is
the `make DEV_RETURN=1` build, which differs from the release build only in what it does after
the results are written.

**Four runs**, the median is shown. Every entry varied by less than 0.1 % between runs (largest:
0.06 %), and all four reached the same `last=` tokens. Logs: `psp-3000_microllm-0.1.0_standalone_2026-12-07_run1.txt`
to `_run4.txt` in [`benchmarks/results/`](../benchmarks/results/), summary from
`benchmarks/summarize.py` in
[`…_summary.txt`](../benchmarks/results/psp-3000_microllm-0.1.0_standalone_2026-12-07_summary.txt).

| size | params | float32 ms/token | float32 tok/s | int8 ms/token | int8 tok/s | int8 speed-up |
|---|---|---|---|---|---|---|
| 1 | 0.14 M | 3.45 | 290 | 2.26 | 443 | 1.53× |
| 2 | 0.98 M | 20.20 | 49.5 | 10.64 | 94.0 | 1.90× |
| 3 | 3.0 M | 58.35 | 17.1 | 28.24 | 35.4 | 2.07× |
| 4 | 7.2 M | 132.35 | 7.56 | 56.89 | 17.6 | 2.33× |
| 5 | 15.7 M | did not fit (64.5 MiB) | — | 117.95 | 8.48 | — |

The app had **50,443 KiB** of heap (PPSSPP gives 55,563 KiB), so the 15.7M float32 model does
not fit even in extended memory; int8 at 18.2 MiB does.

### The same code inside IXCuore OS

The two runs below are the OS's built-in benchmark (`psp/lmbench.c`), with the OS shell running.

**PSP-3000**, IXCuore OS 0.9.8 built-in benchmark (`psp/lmbench.c`), 2026-11-28, 333 MHz, VFPU on,
random weights, 64 greedy tokens from position 0. The OS shell was drawing at about 60 fps during
the run. The decode code (`lm_forward` and the gemv kernels) is the same as `src/lm.c` and
`src/gemv.c` in MicroLLM 0.1.0. Log: [`psp-3000_ixcuore-os-0.9.8_2026-11-28.txt`](../benchmarks/results/psp-3000_ixcuore-os-0.9.8_2026-11-28.txt).

| size | params | float32 ms/token | float32 tok/s | int8 ms/token | int8 tok/s | int8 speed-up |
|---|---|---|---|---|---|---|
| 1 | 0.14 M | 3.69 | 271 | 2.43 | 411 | 1.52× |
| 2 | 0.98 M | 20.56 | 48.6 | 11.39 | 87.8 | 1.81× |
| 3 | 3.0 M | 62.95 | 15.9 | 30.27 | 33.0 | 2.08× |
| 4 | 7.2 M | 141.80 | 7.05 | 60.73 | 16.5 | 2.34× |
| 5 | 15.7 M | did not fit (64.5 MiB) | — | 126.17 | 7.93 | — |

Second run, **PSP-3000**, IXCuore OS 0.13.6, 2026-12-06, 333 MHz. This time the assistant's own
models were resident, so only about 3.4 MiB were free and sizes 4 and 5 did not fit. Log:
[`psp-3000_ixcuore-os-0.13.6_2026-12-06.txt`](../benchmarks/results/psp-3000_ixcuore-os-0.13.6_2026-12-06.txt).

| size | float32 ms/token | int8 ms/token | int8 tok/s |
|---|---|---|---|
| 1 | 4.07 | 2.73 | 366 |
| 2 | 23.13 | 12.33 | 81.1 |
| 3 | 67.49 | 32.60 | 30.7 |

The decode code is the same in all three runs. Against the standalone app, the 0.9.8 run is
7–8 % slower (2 % for size 2 float32) and the 0.13.6 run 15–21 % slower. So the gap between the
two OS runs comes from what the OS runs alongside the benchmark, not from the engine. Which of the
OS's threads costs the most has not been measured.

### VFPU against the portable C code (PSP-3000)

Same runs, size 2 in float32, 64 tokens: the scalar C loop against the VFPU kernels.

| run | scalar ms/token | VFPU ms/token | speed-up | largest logit difference |
|---|---|---|---|---|
| standalone, 2026-12-07 | 37.68 | 20.21 | 1.86× | 1e-6 |
| 0.9.8, 2026-11-28 | 40.30 | 20.58 | 1.96× | 1e-6 |
| 0.13.6, 2026-12-06 | 43.36 | 23.17 | 1.87× | 1e-6 |

int8 matrix–vector kernel, 288×768 (one 7M FFN matrix), one accumulator against two:
1.839 → 1.528 ms (0.9.8) and 1.975 → 1.553 ms (0.13.6). Both give identical results.

### Same results on every platform

`last=` is the token reached after 64 greedy steps from the same random weights. Every build
must reach the same one:

| size | float32 | int8 | PSP-3000 | PPSSPP | Desktop |
|---|---|---|---|---|---|
| 1 | 222 | 222 | yes | yes | yes |
| 2 | 438 | 438 | yes | yes | yes |
| 3 | 1243 | 129 | yes | yes | yes |
| 4 | 1454 | 1454 | yes (0.9.8, standalone) | yes | yes |
| 5 | 1565 | 1565 | int8 only (0.9.8, standalone) | int8 only | yes |

`tests/c/test_lm.c` checks the PSP-3000 values of sizes 1–3 on every `make test`.

## Prompt processing and time to first token

- **Engine level, PSP-3000** (standalone run above). The batched int8 prompt path
  (`lm_forward_batch`, four tokens per pass over the weights) on a 64-token prompt, against
  decoding one token at a time:

  | size | int8 prompt, ms/token | int8 decode, ms/token | speed-up |
  |---|---|---|---|
  | 1 | 1.66 | 2.26 | 1.36× |
  | 2 | 7.42 | 10.64 | 1.43× |
  | 3 | 18.71 | 28.24 | 1.51× |
  | 4 | 34.07 | 56.89 | 1.67× |
  | 5 | 75.60 | 117.95 | 1.56× |

  A 64-token prompt on the 7.2M int8 model therefore takes about 2.2 s before the first new
  token. The app also checks the batch path against token-by-token decoding on each start
  (largest logit difference below 1e-6). Desktop figures are in the table below.
- **Application level, PSP-3000.** IXCuore OS 0.13.4 (222 MHz, Wi-Fi on), a 7-question chat:
  replies took 4.1–13.8 s, mean 7.7 s. With 0.13.3 (no batching, no idle prefill) they took
  11.5–24.6 s, mean 17.1 s. That figure measures the whole assistant: its own model, its prompt
  format and its reply length. It is not an engine figure.
- **Trained example model** (size-1 shape, vocab 256, synthetic corpus). Generating from
  "One day Mia" gave TTFT 1.5 ms and 2,277 tok/s on the desktop with int8. On PPSSPP the text was
  identical and TTFT 2 ms (an emulator timing, given only as a functional check). On the
  **PSP-3000**, with an empty prompt, it wrote the same story as PPSSPP word for word ("One day
  Tom went to the beach…", 42 tokens): TTFT 2 ms, 515 tok/s, load 19 ms.

## Trained model: TinyStories 7.2M

A real model, trained for this release on TinyStories V2 (stories written by GPT-4 for small
children, CDLA-Sharing-1.0). How it was made: [TRAINING.md](TRAINING.md#a-reference-model-tinystories).
Full record (commands, log, evaluation, all generations, checksums):
[`tinystories-7m_training_2026-12-07.txt`](../benchmarks/results/tinystories-7m_training_2026-12-07.txt).

| | |
|---|---|
| architecture | llama-style decoder: dim 288, hidden 768, 6 layers, 6 heads, RoPE, SwiGLU, tied embedding |
| parameters | 7,155,360 (1,179,648 of them in the embedding) |
| vocabulary, context | 4,096 SentencePiece BPE pieces (4.02 characters per token), 128 tokens |
| files | int8 (one scale per row) 7,279,918 bytes; float32 28,646,950 bytes |
| engine block (weights + KV cache + activations) | int8 8,842 KiB; float32 29,708 KiB |
| training | 30,000 steps × 128 × 128 = 491.5 M tokens (0.9 epoch), 73.8 min on one RTX 3060 |

### Quality, float32 against int8

Loss on **409,600 tokens of the held-out file** (`TinyStoriesV2-GPT4-valid.txt`, never seen by the
tokenizer or the training), 200 fixed batches:

| weights | loss | perplexity | change |
|---|---|---|---|
| float32 | 1.4629 | 4.32 | — |
| float16 | 1.4629 | 4.32 | +0.0000 |
| **int8, one scale per row** (the released file) | 1.4630 | 4.32 | +0.0001 |
| int8, one scale per 32 columns | 1.4630 | 4.32 | +0.0000 |
| int4, one scale per 32 columns (reference only, no file format) | 1.4997 | 4.48 | +0.0368 |

Ten fixed prompts ([`training/eval_prompts.txt`](../training/eval_prompts.txt)), 100 greedy
tokens each, through the C engine (`training/compare.py`): the int8 text is identical to the
float32 text for **6 of 10 prompts**; where they differ, they part after 209 characters on
average. Read side by side, the differing continuations are of similar quality, with the same kind
of faults in both (the cat-and-mouse contradiction below appears in the float32 text too). Perplexity on this one dataset says nothing about
general language ability: the model knows the simple vocabulary of children's stories and little
else.

**Good** (int8, greedy, prompt in bold):

> **Once upon a time**, there was a little girl named Lily. She had a big, red ball that she loved
> to play with. One day, she went to the park with her mom and dad. At the park, Lily saw a boy
> named Tim. Tim was playing with a ball. Lily wanted to play with Tim, so she asked, "Can I play
> with you?" Tim said, "Yes, let's play together!"

> **Mia had a red ball. She** loved to play with her ball in the park. One day, she saw a big tree
> with a hole in it. Mia was curious and wanted to see what was inside the hole. [...] The bird
> said, "I am hungry, can you help me find some food?" Mia wanted to help the bird, so she gave it
> some food.

**Weak** (same run):

> **The cat and the mouse were not friends. One day** [...] The cat was very fast, but the mouse
> was faster. The cat tried to catch up, but the mouse was too fast. **The cat won the race.**

> **There was a big tree in the garden. Every morning**, the little girl would go to the tree and
> look up at the sky. She loved **the bright colors and the bright colors.**

> **Sara found a shiny box under her bed. When she opened it,** she saw a note inside. [...] Sara
> was so happy. **She opened the box** and found a big, red ball.

Contradictions, repeated phrases and lost track of objects are typical at this size; a 128-token
context also means it cannot write long stories.

### On the PSP-3000

**PSP-3000**, standalone app, 2026-12-07, empty prompt (generation starts after an end-of-text
token), 64 greedy tokens. Logs:
[`…tinystories-7m-q8_2026-12-07.txt`](../benchmarks/results/psp-3000_microllm-0.1.0_tinystories-7m-q8_2026-12-07.txt),
[`…tinystories-7m-f32_2026-12-07.txt`](../benchmarks/results/psp-3000_microllm-0.1.0_tinystories-7m-f32_2026-12-07.txt).

| weights | load from Memory Stick | heap left after load | time to first token | generation |
|---|---|---|---|---|
| int8 | 520 ms | 41,487 KiB of 50,443 | 95 ms | 17.1 tok/s |
| float32 | 1,963 ms | 20,623 KiB of 50,443 | 124 ms | 7.4 tok/s |

- **The text is identical, word for word, to the desktop build's** (`microllm generate MODEL ''
  -n 64 -t 0`) for both files. So the VFPU kernels and the portable C code agree on a trained model,
  not only on the random weights of the synthetic benchmark.
- The time to first token here covers a one-token prompt. For longer prompts use the synthetic
  figure for the same shape (size 4, int8): **34.1 ms per prompt token** in batches of four. A
  64-token prompt therefore costs about 2.2 s before the first new token. These
  runs have no longer prompt, because the development link cannot send `PROMPT.TXT`; the
  [PSP-1000 runs](#psp-1000-third-party) below have 18 and 9 tokens.
- Generation speed matches the synthetic benchmark for the same shape (17.6 and 7.56 tok/s there),
  as it should: speed does not depend on the weights' values. The small gap is sampling and text
  output, which the synthetic loop does not do.

### Is the 15.7M shape worth it?

Trained the same way (same data, tokenizer, 30,000 steps × 128 × 128; dim 384, hidden 1,024,
8 layers, 8 heads; 15,735,168 parameters, 117.5 min on the same GPU). Record:
[`tinystories-16m_training_2026-12-08.txt`](../benchmarks/results/tinystories-16m_training_2026-12-08.txt),
PSP log:
[`…tinystories-16m-q8_2026-12-08.txt`](../benchmarks/results/psp-3000_microllm-0.1.0_tinystories-16m-q8_2026-12-08.txt).

| | 7.2M int8 | 15.7M int8 |
|---|---|---|
| held-out loss (perplexity), same 409,600 tokens | 1.4630 (4.32) | 1.3740 (3.95) |
| int8 cost against float32 | +0.0001 | +0.0001 |
| file | 7.3 MB | 15.9 MB |
| PSP-3000: load, heap left, first token | 520 ms, 41,487 KiB, 95 ms | 1,115 ms, 31,699 KiB, 224 ms |
| PSP-3000: generation | 17.1 tok/s | 8.2 tok/s |

The PSP text is again identical to the desktop's. Float32 15.7M (63 MB) does not fit in the PSP's
heap. The larger model is better by 0.089 nats. On the ten fixed prompts its stories keep track of
objects a little better (no "cat won the race" contradiction), but its logic still slips: the dog
climbs the tree and the mother scolds Tom for climbing it; Max wants "to use the soup to make a
yummy soup". All twenty texts are in the record; the two models part after 69 characters on
average. At half
the speed, the 7.2M model stays the default; the 15.7M int8 file is published as an option for
anyone who prefers quality to speed.

## PSP compatibility

Generation speed of the released v0.1.0 models, and who tested them:

| model file | engine block | PSP-1000 (tested by GameBrew) | PSP-2000 | PSP-3000 (tested by us) |
|---|---|---|---|---|
| `tinystories-7m-q8.bin` (7.2M int8) | 8,842 KiB | 15.9 tok/s | expected, not tested | 17.1 tok/s |
| `tinystories-16m-q8.bin` (15.7M int8) | 18,631 KiB | 8.0 tok/s | expected, not tested | 8.2 tok/s |
| `tinystories-7m-f32.bin` (7.2M float32) | 29,708 KiB | not enough memory | expected, not tested | 7.4 tok/s |

"Expected": the block is smaller than the heap measured on a PSP-3000, which has the same 64 MiB
of RAM, but nobody has run it. "Not enough memory" is about this file only; a smaller float32
model may fit.

### PSP-1000 (third party)

A physical PSP-1000 with firmware 6.61 ARK-4, 333 MHz (bus 166 MHz), public v0.1.0 release,
December 2026. Thanks to [GameBrew](https://www.gamebrew.org/wiki/IXCuore_MicroLLM_PSP) for
independent PSP-1000 hardware testing. The app had 22,795 KiB of heap.

| trained model | load | heap left after load | prompt | time to first token | generation (64 tokens) |
|---|---|---|---|---|---|
| 7.2M int8 | 726 ms | 13,839 KiB | 18 tokens | 553 ms | 15.9 tok/s |
| 15.7M int8 | 1,561 ms | 4,051 KiB | 9 tokens | 718 ms | 8.0 tok/s |
| 7.2M float32 | `refused: no memory` | — | — | — | — |

- The **synthetic** benchmark of the 7.2M int8 shape gave 17.4 tok/s (17.6 on our PSP-3000). That is
  engine speed on random weights, not text generation.
- The int8 batch check passed with a logit difference of 0.
- The times to first token cannot be compared with the PSP-3000 ones above, which are for a
  one-token prompt.

**Synthetic 15.7M int8 says `no-memory`, yet the trained model of that shape runs.** The benchmark
quantizes its own random weights: while it holds the 18,631 KiB block, `lm_init_random_q8` asks for
a temporary float32 buffer of 6,144 KiB (the 4,096 × 384 embedding). Together that is 24,775 KiB,
more than the 22,795 KiB heap. A released model is already int8 and is read straight into the
block, without that buffer. This comes from the source code and the sizes; the log does not show
which allocation failed.

## Desktop reference (scalar C)

**Desktop**: median of three runs, one thread. Log:
[`desktop-xeon-e5-2680v4_microllm-0.1.0.txt`](../benchmarks/results/desktop-xeon-e5-2680v4_microllm-0.1.0.txt).

| size | float32 µs/token | float32 tok/s | int8 µs/token | int8 tok/s | int8 64-token prompt, µs/token |
|---|---|---|---|---|---|
| 1 | 144 | 6,944 | 483 | 2,070 | 372 |
| 2 | 767 | 1,304 | 3,131 | 319 | 2,305 |
| 3 | 1,929 | 518 | 8,853 | 113 | 7,686 |
| 4 | 5,000 | 200 | 21,802 | 46 | 19,289 |
| 5 | 12,036 | 83 | 45,111 | 22 | 41,371 |

On x86, int8 is **slower** than float32. The desktop int8 path is a plain reference loop that
converts every weight to float, and it has no SIMD. On the PSP the VFPU does that conversion
four values at a time, and reading less memory wins. A SIMD desktop int8 kernel is an open task.
Peak RSS for the whole benchmark: 80,004 KiB.

## Quantization cost on the toy example

On the trained example model (synthetic corpus, 0.12 M parameters), validation loss over
40 × 16 × 128 held-out tokens. Log:
[`example-pipeline_2026-12-07.txt`](../benchmarks/results/example-pipeline_2026-12-07.txt).

| weights | loss | change |
|---|---|---|
| float32 | 0.4653 | — |
| float16 | 0.4653 | −0.0000 |
| int8, one scale per row | 0.4654 | +0.0001 |
| int8, one scale per 32 columns | 0.4654 | +0.0001 |
| int4, one scale per 32 columns (reference only, no file format) | 0.4661 | +0.0008 |

A synthetic grammar is easy, so this table **only shows that the pipeline works**. It is not
evidence about quality on real text. The engine's own int8 path was checked against PyTorch with
the same rounded weights (`tests/python/test_parity.py`): largest relative logit error
6.8e-7. With random weights, int8 against float32 differs by at most 1.5 % of the logit range
(`tests/c/test_lm.c`). For real text, see the
[TinyStories model](#trained-model-tinystories-72m) above.

## Binary sizes

The v0.1.0 release build. Most hardware runs above used a slightly older development build; a
run of the release source on the PSP (`psp-3000_microllm-0.1.0_release-source-check_2026-12-07.txt`)
gave the same tokens and text, and speeds within 0.7 % of the four-run median.

| artifact | bytes |
|---|---|
| `platforms/psp/EBOOT.PBP` (whole app: engine, tokenizer, sampler, benchmark, PSPSDK runtime) | 212,694 |
| `build/microllm` (desktop CLI, x86-64, `-O2`, dynamically linked) | 53,024 |

## Reproduce

```sh
make && ./build/microllm bench                                   # desktop table
make psp && python tools/run_ppsspp.py --ppsspp <PPSSPPWindows64.exe>   # PPSSPP functional run
# Physical PSP: copy platforms/psp/EBOOT.PBP to ms0:/PSP/GAME/MICROLLM/, run it from the XMB,
# then read ms0:/PSP/GAME/MICROLLM/RESULTS.TXT. Please send it in a "Benchmark result" issue.
python benchmarks/plot.py                                        # redraw the chart
```
