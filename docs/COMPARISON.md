# Comparison with other projects

This is checked against each project's own pages as of December 2026 (the two PSP projects added
on 2026-12-08). Speeds from different
machines, models and authors are **not comparable**, so this page does not rank them. It shows
what exists and where MicroLLM fits. If anything here is wrong or out of date, please open an
issue.

## Small-device inference engines

| project | target | model / size it is shown with | numeric format | notes |
|---|---|---|---|---|
| [karpathy/llama2.c](https://github.com/karpathy/llama2.c) | desktop (C) | TinyStories 260K–110M; Llama 2 7B | float32; int8 groups in `runq.c` | the reference single-file engine; MIT. MicroLLM's network matches its structure |
| [caiomadeira/llama2-psp](https://github.com/caiomadeira/llama2-psp) | PSP (PSP-2000 per its paper), PPSSPP | TinyStories 260K | float, as far as its docs show | the first llama2.c port to the PSP we know of, via a Commodore 64 port; its pages give no speed figure and no VFPU use |
| [granda.org, "An LLM on a Sony PSP"](https://granda.org/en/2026/05/16/an-llm-on-a-sony-psp/) (May 2026) | PSP-2000 | llama2.c's `stories15M` (15M, vocabulary 32,000, context 256) | int8, groups of 64 | its own C runtime; scalar float32 matrix code, VFPU kernel planned; reports "~1–2 tok/s" on real hardware |
| [thatblend/LLMPSP](https://github.com/thatblend/LLMPSP) | PSP-2000/3000/Go | Falcon-H1-Tiny-90M-Instruct (90M, hybrid attention + Mamba2, context 384–1024) | 4-bit blocks, int8 KV cache | VFPU kernels, tokenizer and kernel tests, a desktop build; reports "about 2 tokens per second" with a CPU overclock, a bit less at 333 MHz; code MIT, weights under the Falcon LLM licence |
| llama2.c on MS-DOS ([Yeo Kheng Meng](https://www.hackster.io/news/yeo-kheng-meng-laughs-at-energy-hungry-llms-gets-llama-2-running-locally-on-an-intel-486-and-ms-dos-e9d58f9cf93d); [vellm](https://github.com/ecliptik/vellm)) | 486 / DOS 6.22 | 260K | float32 | about 2 tok/s on a 486, as reported |
| llama2.c on Windows 98 ([EXO Labs, via Hackaday](https://hackaday.com/2025/01/13/modern-ai-on-vintage-hardware-llama-2-runs-on-windows-98)) | Pentium II | 260K and larger | float32 | demonstration |
| ESP32-S3 ports ([esp32-llm](https://github.com/jstephencorey/esp32-llm), [esp32-ai](https://github.com/slvDev/esp32-ai), NanoMind-S3) | ESP32-S3 | 260K to 28.9M | float32 / int8 | self-reported 2.96–33 tok/s depending on model and SIMD use |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | desktop, phones, GPUs | any model in GGUF format | many quantization types | the general-purpose engine, built for machines with far more memory than a 64 MiB console, of which homebrew gets 24–49 MiB |
| TensorFlow Lite Micro and other TinyML runtimes | microcontrollers | classifiers, keyword spotting | int8 | not built for autoregressive text generation |

## What MicroLLM does differently

These claims are checked in this repository's tests and logs:

- **Int8 on the PSP's vector unit, measured across sizes.** Int8 weights are expanded and
  multiplied on the VFPU. On a PSP-3000 that is 1.5–2.3× faster than float32 at every size from
  0.14M to 15.7M parameters ([BENCHMARKS](BENCHMARKS.md)). LLMPSP also uses the VFPU, with 4-bit
  weights.
- **Small models by design.** The models here (7.2M and 15.7M, vocabulary 4,096, context 128) are
  much smaller than LLMPSP's 90M instruction model and use a smaller vocabulary than the 15M model
  in the granda.org post. They run faster on the same console, and they can do less: they write
  children's stories, while LLMPSP's model follows instructions. The speeds in the table are not
  a ranking: model, vocabulary, context, number format, PSP model, clock and measurement method
  all differ, and the other figures are the authors' own reports.
- **Memory-aware loading.** The loader streams the file into the one model block, and the exact
  size of every block is known before allocation.
- **Prompt batching and a prompt cache.** Prompts go through the network four tokens at a time,
  and the KV cache is reused across turns. We have not checked how the other PSP projects handle
  prompts.
- **Cross-platform proof.** The same greedy tokens on the PSP-3000, PPSSPP and the desktop, and
  the same logits as PyTorch (relative error 7e-7). That makes desktop testing meaningful for the
  console.
- **The whole pipeline in one repository:** tokenizer, training, quantization, export, engine and
  benchmarks.

## What it does not do (and others do)

- It cannot run existing checkpoints. llama2.c's `.bin` files and GGUF files need a converter,
  which does not exist yet.
- It has no int4 format (LLMPSP has one), GPU, multithreading or desktop SIMD. llama.cpp is the
  right tool on a PC.
- It has only one architecture. There is no GQA, Mamba, MoE or sliding window, and no
  instruction-tuned model.

## Sources

- llama2.c: https://github.com/karpathy/llama2.c
- llama2-psp: https://github.com/caiomadeira/llama2-psp and
  https://hackaday.com/2025/08/17/llama-habitat-continues-to-expand-now-includes-the-psp
- granda.org: https://granda.org/en/2026/05/16/an-llm-on-a-sony-psp/
- LLMPSP: https://github.com/thatblend/LLMPSP
- DOS: https://www.hackster.io/news/yeo-kheng-meng-laughs-at-energy-hungry-llms-gets-llama-2-running-locally-on-an-intel-486-and-ms-dos-e9d58f9cf93d, https://github.com/ecliptik/vellm
- Windows 98: https://hackaday.com/2025/01/13/modern-ai-on-vintage-hardware-llama-2-runs-on-windows-98
- ESP32-S3: https://github.com/jstephencorey/esp32-llm, https://github.com/slvDev/esp32-ai,
  https://www.hackster.io/6farsi/nanomind-s3-fully-dense-15-2m-param-llm-on-esp32-s3-73937f
- llama.cpp: https://github.com/ggml-org/llama.cpp
