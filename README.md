<p align="center">
  <img src="assets/banner.png" alt="IXCuore MicroLLM: lightweight language-model inference for resource-constrained hardware" width="100%">
</p>

# IXCuore MicroLLM

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="docs/ARCHITECTURE.md"><img alt="C11" src="https://img.shields.io/badge/language-C11-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="docs/BENCHMARKS.md"><img alt="PSP-3000" src="https://img.shields.io/badge/tested%20on-PSP--3000-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="docs/ARCHITECTURE.md"><img alt="Offline" src="https://img.shields.io/badge/inference-offline-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="models/README.md"><img alt="INT8 / FP32" src="https://img.shields.io/badge/weights-INT8%20%2F%20FP32-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="../../releases/tag/v0.1.0"><img alt="Release v0.1.0" src="https://img.shields.io/badge/release-v0.1.0-A855F7?style=flat-square&labelColor=2E1065"></a>
</p>

<p align="center">
  <a href="../../releases/tag/v0.1.0"><b>Download v0.1.0</b></a> ·
  <a href="docs/">Documentation</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/TRAINING.md">Training guide</a>
</p>

*[Русская версия](README.ru.md)*

A small language-model inference engine in portable C11, built for machines with a few megabytes
of RAM and no GPU. The first target is the **Sony PSP** (MIPS Allegrex at 333 MHz, 32 or 64 MiB
RAM, VFPU vector unit). The same source also builds for desktop computers; it is tested on x86-64
Linux (Ubuntu 22.04 under WSL2, gcc 11.4).

It comes from IXCuore OS, a PSP homebrew shell (not public yet). There the engine
runs an on-console assistant with no network and no cloud. This repository is the engine alone,
with its training and export tools, tests, benchmarks and a small trained model: a 7.2M-parameter
TinyStories model that writes children's stories on a PSP-3000 at 17 tokens per second.

```
$ ./build/microllm generate tinystories-7m-q8.bin "Mia had a red ball. She" -n 60 -t 0
Mia had a red ball. She loved to play with her ball in the park. One day, she saw a big tree
with a hole in it. Mia was curious and wanted to see what was inside the hole. ...
```

## Hardware demo

A physical PSP-3000 runs the v0.1.0 demo EBOOT with the 7.2M int8 model: first the self-test,
then a story from "Once upon a time" at 16.9 tokens per second, word for word the same text as
the desktop build. The self-test is sped up 8×; the story is shown at the speed the PSP measured.

- [Video, 16:9](https://youtu.be/Ynmj_w70c_s)
- [Short, 9:16](https://youtu.be/AqXFnBJ57uo)

![Decode speed on a physical PSP-3000](docs/img/psp3000_tokens_per_second.svg)

## What problem it solves

Running even a tiny transformer on a 2004-era handheld runs into four limits:

1. **No room for two copies of a model.** Homebrew gets about 24 MiB of user RAM by default.
   The PSP-2000/3000 can give it more in extended-memory mode; the app gets 49 MiB of heap
   there on a PSP-3000 (55 MiB in PPSSPP). The loader streams the file straight into the single model block,
   so the file is never held in memory next to the model.
2. **Memory bandwidth limits speed.** Int8 weights with a float32 scale per row (or per group of
   columns) read 4× less memory. The VFPU kernels expand them four at a time, which makes int8
   **1.5–2.3× faster** than float32 on the PSP (table below).
3. **Prompts are slow.** Int8 prompts go through the network four tokens at a time, so each
   weight block is read and expanded once per four tokens. The KV cache doubles as a prompt
   cache: a chat whose prompt grows only at the end pays only for the new tokens.
4. **Hard to test on the device.** The desktop build runs the same C, and the scalar reference
   path matches the VFPU path token for token. You can test on a PC with sanitizers and trust
   the result on the console.

## Measured results

All numbers are measured, and each says where it came from. Details, logs and the method are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Trained model on a physical PSP-3000** (TinyStories, 7.2M parameters, 2026-12-07):

| weights | file | held-out loss | load | generation |
|---|---|---|---|---|
| int8 | 7.3 MB | 1.4630 | 0.52 s | 17.1 tok/s |
| float32 | 28.6 MB | 1.4629 | 1.96 s | 7.4 tok/s |
| int8, 15.7M (optional) | 15.9 MB | 1.3740 | 1.12 s | 8.2 tok/s |

The PSP writes the same text as the desktop build, word for word. int8 costs 0.0001 nats of loss,
and its greedy text equals float32's for 6 of 10 fixed prompts.

**Engine speed on a physical PSP-3000**, 333 MHz, random weights, 64 greedy tokens, median of
four runs that varied by less than 0.1 % (the standalone app `platforms/psp`, nothing else
running, 2026-12-07):

| parameters | float32 | int8 | int8 model block |
|---|---|---|---|
| 0.14 M | 290 tok/s | 443 tok/s | 279 KiB |
| 0.98 M | 49.5 tok/s | 94.0 tok/s | 1.5 MiB |
| 3.0 M | 17.1 tok/s | 35.4 tok/s | 4.1 MiB |
| 7.2 M | 7.56 tok/s | 17.6 tok/s | 8.6 MiB |
| 15.7 M | did not fit | 8.5 tok/s | 18.2 MiB |

- The VFPU kernels run float32 1.86× faster than the portable C code. The largest logit
  difference between the two is 1e-6.
- **The same greedy tokens** come out of the PSP-3000, PPSSPP and the desktop build for every
  size. C matches PyTorch to a relative logit error of 7e-7 in float32 and int8. The tokenizer
  matches SentencePiece on all 311 test lines.
- The PSP app (`EBOOT.PBP`) is 213 KB, including the engine, tokenizer, sampler and benchmark.

**Which PSP runs which model** (generation speed of the trained v0.1.0 models):

| model | PSP-1000 (tested by [GameBrew](https://www.gamebrew.org/wiki/IXCuore_MicroLLM_PSP)) | PSP-2000 | PSP-3000 (tested by us) |
|---|---|---|---|
| 7.2M int8 | 15.9 tok/s | expected to work, not tested | 17.1 tok/s |
| 15.7M int8 | 8.0 tok/s | expected to work, not tested | 8.2 tok/s |
| 7.2M float32 | not enough memory | expected to work, not tested | 7.4 tok/s |

"Not enough memory" is about this model, not every float32 model. Details:
[PSP compatibility](docs/BENCHMARKS.md#psp-compatibility). Thanks to GameBrew for independent
PSP-1000 hardware testing.

**Not measured yet:** PSP-2000 and PSP Go, a long prompt with the trained model on the PSP, and any
machine other than the PSP and an x86 desktop.

## Quick start (desktop)

Needs a C11 compiler and `make`. Tested on x86-64 Ubuntu 22.04 (WSL2) with gcc 11.4; other
systems and compilers should work but are not tested yet.

```sh
make                 # build/microllm
make test            # C unit tests under ASan + UBSan
./build/microllm bench                                     # speed of the five sizes
```

Run the reference model (download `tinystories-7m-q8.bin` from the v0.1.0 release, see
[models/](models/README.md)):

```sh
./build/microllm info tinystories-7m-q8.bin
./build/microllm generate tinystories-7m-q8.bin "Once upon a time" -n 100 -t 0.8 -k 40
```

### Train and run your own model

Needs Python 3.10+ with `pip install -r training/requirements.txt` (PyTorch on the CPU is enough).

```sh
python examples/make_corpus.py                             # synthetic corpus, no download
python training/prepare.py --text build/example/corpus.txt --vocab 256 --out build/example
python training/train.py --data build/example --size 1 --vocab 256 --steps 1500 --out build/example/run
python training/export.py build/example/run/model.pt --data build/example --q8 --out build/example/model.bin
./build/microllm generate build/example/model.bin "One day Mia" -n 60
```

That takes about a minute on a desktop CPU, and the model learns the toy grammar:
`One day Mia went to the beach. Mia saw a green fox near a ball. ...`
[docs/TRAINING.md](docs/TRAINING.md) covers real corpora, model sizes and quantization, and the
exact recipe of the TinyStories model (74 minutes on one RTX 3060).

## PSP

Needs the [pspdev](https://github.com/pspdev/pspdev) toolchain (`psp-config` on `PATH`).

```sh
make psp                        # platforms/psp/EBOOT.PBP
```

Or take the built `EBOOT.PBP` from the release (`ixcuore-microllm-0.1.0-psp.zip`), or install it
straight on the PSP from [PSPStore](https://pspstore.baboonlabs.io/app/ixcuore-microllm) (with the 7.2M int8 model).

1. Copy `EBOOT.PBP` to `ms0:/PSP/GAME/MICROLLM/`.
2. Optionally copy a model as `MODEL.BIN` (for example `tinystories-7m-q8.bin`) and a one-line
   prompt as `PROMPT.TXT` next to it.
3. Run it from the XMB. It needs custom firmware or another way to run homebrew. Extended memory
   (PSP-2000/3000) gives the app about 49 MiB; on a PSP-1000 it has about 22 MiB
   (GameBrew's test), so use an int8 model there.

The app checks the VFPU against the C code and benchmarks the five sizes. If a model is present,
it generates from your prompt. Everything goes to the screen and to `RESULTS.TXT`.

In PPSSPP: `python tools/run_ppsspp.py --ppsspp path/to/PPSSPPWindows64.exe`.

## Using the library

Four files: `src/lm.c` (the network), `src/gemv.c` (kernels), `src/tokenizer.c` and
`src/generate.c` (sampling and prompt cache). They use only the C library, with no OS calls and
no threads. Copy `src/` and `include/` into your project.

```c
Lm m; char **vocab; LmTok tok; LmSession s;
lm_load_stream(&m, read_file, f, &vocab, 0);        /* or lm_load() from memory */
lm_tok_init(&tok, vocab, m.c.vocab);
lm_session_init(&s, &m);
int n = lm_tok_encode(&tok, "Once upon a time", ids, m.c.seq - 1);
const float *logits = lm_session_prefill(&s, ids, n, 0);
while(logits){
    int t = lm_sample(logits, m.c.vocab, 0.8f, 40, &rng);
    if(t == 1) break;                                  /* end of text */
    fputs(lm_tok_piece(&tok, t), stdout);
    logits = lm_session_push(&s, t);
}
```

The complete program is [examples/minimal.c](examples/minimal.c) (built and run by `make test`);
the API is described in [docs/API.md](docs/API.md), the file format and internals in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Models

The v0.1.0 release has one reference model, trained for this project on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0): 7.2M
parameters, int8 and float32, MIT-licensed weights, plus an optional 15.7M int8 model (better
loss, half the speed). It writes simple children's stories and
nothing else. [models/README.md](models/README.md) has its card, checksums and licence notes, and
the conditions a contributed model must meet.

The models inside IXCuore OS are not released. They were trained on Wikipedia text (CC BY-SA)
and on a dialogue dataset scraped from public chats; whether CC BY-SA terms reach the weights is
not settled, and the chat data may contain personal data, so we keep them private.

## Limitations

- **Small models only.** The reference model writes children's stories; models that fit in a
  PSP's memory are far from general assistants.
- **The architecture is fixed.** llama-style decoder: RMSNorm, RoPE, SwiGLU, tied embedding, no
  biases, full multi-head attention (no GQA). Other checkpoints (for example llama2.c's
  TinyStories models) need converting first, and there is no converter yet.
- **Int8 and float32 weights only.** Activations and the KV cache are float32. Int4 is measured in
  the training tools but has no file format or kernel.
- **Desktop speed is not a goal yet.** The desktop int8 path is a scalar reference and is slower
  than float32 on x86.
- **No byte fallback in the tokenizer.** Characters outside the vocabulary become `<unk>`. Text
  is not Unicode-normalised.
- **One sequence at a time, one thread.** Context length is fixed when the model is trained
  (128 in the benchmark shapes, up to 4096).
- **Little-endian hosts only** (x86, ARM, the PSP's MIPS).

## How it compares

| | target | weights | vector unit | streaming loader | prompt batching / prefix cache | cross-platform token check |
|---|---|---|---|---|---|---|
| **IXCuore MicroLLM** | PSP, desktop | float32, int8 | VFPU (PSP) | yes | yes / yes | yes (`make test` on desktop, logged on PSP-3000) |
| [llama2.c](https://github.com/karpathy/llama2.c) | desktop | float32 (int8 in `runq.c`) | compiler auto-vectorisation | memory map | no / no | — |
| [llama2-psp](https://github.com/caiomadeira/llama2-psp) | PSP | float32 (as far as its docs show) | not mentioned | whole file into memory | no / no | — |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | desktop, phones, GPUs | many quantization types | SIMD, GPUs | memory map | yes / yes | — |
| [granda.org PSP runtime](https://granda.org/en/2026/05/16/an-llm-on-a-sony-psp/) | PSP-2000 | int8 (groups of 64) | scalar today, VFPU planned | not stated | not stated | output compared with llama2.c's `runq.c` |
| [LLMPSP](https://github.com/thatblend/LLMPSP) | PSP-2000/3000/Go | 4-bit blocks, int8 KV cache | VFPU | whole model in RAM | not stated | tokenizer and kernel tests, desktop build |

[docs/COMPARISON.md](docs/COMPARISON.md) has the details and sources, including the ESP32 and
retro-PC ports. In short: llama2.c is the reference this engine's structure resembles;
llama2-psp ran a 260K TinyStories model on a PSP before us; a 2026 post on granda.org runs
llama2.c's 15M TinyStories model in int8 on a PSP-2000 at a reported 1–2 tok/s; and LLMPSP runs a
90M instruction-tuned Falcon-H1 model in 4-bit with VFPU kernels at a reported 2 tok/s with an
overclock. These figures are not comparable with ours: the models, vocabularies, contexts,
number formats, PSP models, clocks and measurement methods differ. What this project offers is a
small engine for small models, int8 VFPU speed measured on a PSP-3000 across five sizes with
logs, prompt batching and a prompt cache, the training pipeline, and tests that tie the PSP and
desktop builds together.

## Community coverage

- [PSPStore](https://pspstore.baboonlabs.io/app/ixcuore-microllm): install on the PSP from the store
- [GameBrew](https://www.gamebrew.org/wiki/IXCuore_MicroLLM_PSP): IXCuore MicroLLM in the PSP homebrew catalogue
- [Reddit, r/PSP](https://www.reddit.com/r/PSP/comments/1ygdub2/i_released_an_opensource_language_model_engine/): original release discussion
- [YouTube](https://youtu.be/Ynmj_w70c_s): demonstration on a physical PSP-3000

## Contributing

Ports to other small machines are the most valuable contribution: PS Vita, Nintendo DS/3DS,
Dreamcast, 68k, ESP32, RP2040. Desktop SIMD kernels and benchmark results from real hardware are
next. See [CONTRIBUTING.md](CONTRIBUTING.md), [docs/PORTING.md](docs/PORTING.md) and the
[roadmap](ROADMAP.md).

## Licence

MIT, see [LICENSE](LICENSE). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
To cite this project, see [CITATION.cff](CITATION.cff).

IXCuore MicroLLM is part of IXCuore, maintained by [AllttA](https://github.com/AllttA).
