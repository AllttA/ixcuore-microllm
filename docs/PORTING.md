# Porting to a new machine

The engine is plain C11 with no OS calls. A port has two parts:

1. **The engine as it is**, so the C builds and gives correct results.
2. **Platform code**, to load a file, print, time things and, later, use the machine's own vector
   unit.

## 1. Check that it can work

- **Memory.** Call `lm_bytes_q8(&config, 0)` (or run `microllm bench` on a PC) to get the exact
  model block. Add about 4 KiB per 1,000 vocabulary entries for the vocabulary strings, plus your
  program. The 0.14M int8 shape needs 279 KiB, and the 0.98M shape 1.5 MiB.
- **Floating point.** The engine uses `float`, with `expf`, `sqrtf`, `powf`, `cosf` and `sinf`.
  Without an FPU it still works with soft-float, but slowly.
- **Endianness.** The files are little-endian, and the loader copies weights straight into
  memory. A big-endian port (68k, PowerPC, SH-4 in big-endian mode) needs byte swapping in
  `lm_load_stream`. That is a welcome contribution. Keep it behind a check so little-endian
  machines pay nothing.
- **Alignment.** The model block is 16-byte aligned (`memalign` on the PSP, `malloc` elsewhere).
  If your vector loads need more, change `block_alloc` in `lm.c`.

## 2. Build the engine

Compile `src/*.c` with `-Iinclude`. Then run three checks on the target itself, or under its
emulator:

1. **Same tokens as everywhere else.** For each size that fits, generate 64 greedy tokens from
   `lm_init_random(&m, &size, 7 + s)` starting with token 1. The last token must be 222, 438 and
   1243 for float32 sizes 1–3, and 222, 438 and 129 for int8 (`lm_init_random_q8`, group 0).
   `platforms/psp/main.c` shows how. A wrong token means the arithmetic differs. Often the cause
   is a compiler flag such as `-ffast-math`, or a different `expf`.
2. **Speed.** Microseconds per token for the same loop.
3. **Loading.** A real file through `lm_load_stream` with a buffered reader. See `reader_read` in
   `platforms/psp/main.c`.

Put the platform code in `platforms/<name>/`. Use `platforms/psp/` as the template: it has a
`main.c` and a `Makefile`, and nothing else.

## 3. Make it fast

Profile first. Set `lm_clock` to a microsecond timer, and `lm_prof_us[]` adds up the time of each
stage (`lm_op_names[]` names them). On every machine measured so far, the matrix products
(`qkv`, `wo`, `ffn_up`, `ffn_down`, `out`) take almost all the time.

The scalar loops in `lm.c` are the reference. A fast kernel goes next to them under the
platform's `#ifdef`, as `__psp__` does. Keep the reference reachable at run time (as
`lm_use_vfpu` does), so you can compare the two on the device.

What moved the PSP numbers, in order:

1. **int8 weights.** 1.5–2.3× over float32: the model is limited by memory reads.
2. **A vector multiply–add over 4×4 tiles** (VFPU `vtfm4.q`): 1.86–1.96× over scalar C in float32.
3. **Two accumulators in the int8 kernel:** 17–21 % on the kernel.
4. **Batching prompt tokens four at a time:** each weight tile is expanded once per four tokens.

Things that did *not* help on the PSP:

- Yielding to the GPU inside matrix products. It halved model speed and did not raise the UI frame
  rate.

## 4. Send it in

Open a pull request with:

- `platforms/<name>/`
- build instructions in a short `README.md` there
- the benchmark output from the device, with the machine, clock, compiler and date

If the numbers were measured on an emulator, say so. Emulator timings go in the docs only as
functional checks.

## Wanted ports

Each has its own issue under the `port` label:

| machine | why it is interesting |
|---|---|
| PS Vita | ARM Cortex-A9 with NEON, 512 MiB: much larger models |
| Nintendo 3DS | ARM11 at 268 MHz, 128 MiB (256 MiB on the New 3DS), VFPv2 |
| Nintendo DS | ARM9 at 67 MHz, 4 MiB, no FPU: needs fixed point (a real research task) |
| Dreamcast | SH-4 with a 4×4 matrix unit (`ftrv`), 16 MiB |
| ESP32-S3 | 512 KiB SRAM + PSRAM, PIE SIMD; existing llama2.c ports exist for comparison |
| RP2040 / RP2350 | 264 / 520 KiB RAM: the 0.14M int8 model needs streaming weights from flash |
| PSP (more) | a media-engine (second CPU) port; a PSP-2000 measurement of the standalone app |
