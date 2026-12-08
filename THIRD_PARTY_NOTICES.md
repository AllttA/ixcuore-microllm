# Third-party notices

IXCuore MicroLLM is MIT-licensed (see [LICENSE](LICENSE)). This file lists the work it builds on,
whether or not that work's code is included. The audit was done on 2026-12-07.

## Included in or linked into what you build

| component | where | licence | notes |
|---|---|---|---|
| PSPSDK (pspdev) | linked into `platforms/psp/EBOOT.PBP` (startup code, kernel imports, debug screen, power, controller) | BSD-3-Clause, text in [licenses/PSPSDK-LICENSE.txt](licenses/PSPSDK-LICENSE.txt) | not in this repository; comes with the toolchain |
| newlib / libm (pspdev toolchain) | linked into `EBOOT.PBP` (C library, `expf`, `sqrtf` ...) | various permissive licences, text in [licenses/NEWLIB-COPYING.txt](licenses/NEWLIB-COPYING.txt) | not in this repository |
| your system's C library | linked into `build/microllm` | that library's licence | — |

If you distribute a built `EBOOT.PBP`, include the PSPSDK and newlib notices with it.

## Design references (no code copied)

| work | licence | relation |
|---|---|---|
| [llama2.c](https://github.com/karpathy/llama2.c), Andrej Karpathy | MIT | `src/lm.c` follows the same structure: a single-file llama-style forward pass with RMSNorm, RoPE, SwiGLU, KV cache and a tied embedding. The code was written for this project and the PSP, but the resemblance is deliberate, so the notice is reproduced below. |
| Llama architecture (Touvron et al., 2023) | paper | network design |
| [SentencePiece](https://github.com/google/sentencepiece) | Apache-2.0 | `src/tokenizer.c` reimplements its BPE encoding rules to give the same ids; no code copied. SentencePiece itself is used only by the training scripts. |
| [pspdev/vfpu-docs](https://github.com/pspdev/vfpu-docs) (`inst-vfpu-desc.yaml`) | see that repository | the VFPU instruction table used to derive the encoding of `vc2i.s`, which `src/gemv.c` emits as a `.word` because the pspdev assembler lacks it. Facts about the instruction set only; nothing copied. |

llama2.c licence notice:

```
MIT License

Copyright (c) 2023 Andrej

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Training tools (installed separately, not distributed)

| package | licence |
|---|---|
| PyTorch | BSD-3-Clause |
| NumPy | BSD-3-Clause |
| SentencePiece | Apache-2.0 |
| matplotlib (`benchmarks/plot.py` only) | matplotlib licence (PSF-based) |

## Test and development tools (not distributed)

| tool | licence |
|---|---|
| PPSSPP (emulator, `tools/run_ppsspp.py`) | GPL-2.0-or-later. Run as a separate program, not linked. |
| pspdev toolchain (gcc, binutils) | GPL with the GCC runtime library exception |

## Models and data

This repository contains **no trained weights and no datasets**.

- `examples/make_corpus.py` generates its text from a grammar written for this project.
- `microllm random` and the benchmarks use pseudo-random weights.

The models of IXCuore OS, which this engine came from, are not included: they were trained on
Wikipedia (CC BY-SA) and on a dialogue corpus scraped from public chats.
