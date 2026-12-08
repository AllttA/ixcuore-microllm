# Roadmap

These are plans, not promises. Each item names the measurement that would show it is done.

## Next 3 months

- **Prompt speed with the trained model on the PSP**: TTFT for 16-, 64- and 128-token prompts
  with `tinystories-7m-q8.bin` (v0.1.0 measures only the empty prompt).
- **A converter for llama2.c checkpoints** (TinyStories 260K / 15M) into LYRALM files. That lets
  people compare speed with other ports on the same model.
- **Batched-prompt speed on the PSP for 16- and 128-token prompts.** The 64-token figure is
  measured (1.4–1.7× faster per token than decoding, [BENCHMARKS](docs/BENCHMARKS.md)).
- **A first green CI run on GitHub.** The workflow (`.github/workflows/ci.yml`) is written and its
  commands pass locally, but it has not run on GitHub yet.

## 3 to 6 months

- **Desktop SIMD int8 kernels** (SSE/AVX2, NEON), so int8 is faster than float32 on PCs too.
- **Int4 weights:** a file format and a VFPU kernel. Measure the speed and the quality cost first;
  the training tools already report int4 loss.
- **At least one port to another machine:** PS Vita (NEON), 3DS or Dreamcast, with benchmark
  output from hardware.
- **Grouped-query attention**, to cut KV-cache memory for longer contexts.

## 6 to 12 months

- **Media-engine offload on the PSP** (the second Allegrex core), to see whether two cores can
  share one forward pass.
- **Microcontroller ports** (ESP32-S3, RP2350), with weights streamed from flash for models
  larger than the RAM.
- **Fixed-point path** for machines without an FPU (Nintendo DS, older ARM).
- **A small benchmark suite** of short tasks for models under 20M parameters, so changes to
  shapes and quantization can be judged on quality, not only loss.
