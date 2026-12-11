# Models

Weights are not stored in Git. The benchmarks use random weights (`microllm random`,
`lm_init_random`), so they need no files.

## Reference model: TinyStories 7.2M

Released as files of the GitHub release (v0.1.0), not in this repository:

| file | format | bytes | SHA-256 |
|---|---|---|---|
| `tinystories-7m-q8.bin` | LYRALM02, int8, one scale per row | 7,279,918 | `dc7739bcfe568c0f9f417eea2fb8884454279e65fb79675f202fbe162879f2a6` |
| `tinystories-7m-f32.bin` | LYRALM01, float32 | 28,646,950 | `5e4859db32c1e34743281515604e61469999945ae5e2b1370c4b478bf50630d3` |
| `tinystories-16m-q8.bin` (optional, larger) | LYRALM02, int8, one scale per row | 15,923,630 | `806b24902c40235a04e0d3e2c5f25218af6ad812f4663b76ad61f3aae1b4ff77` |
| `tok4096.model` | SentencePiece tokenizer (only needed to train or fine-tune further) | 304,417 | `4ee3a7762dc8447104e0aa1e56627c1bb2c0a732a46a132677714659c944c8b7` |

```sh
sha256sum -c SHA256SUMS
./build/microllm generate tinystories-7m-q8.bin "Once upon a time" -n 100 -t 0.8 -k 40
```

On a PSP: copy `tinystories-7m-q8.bin` as `MODEL.BIN` (and a one-line `PROMPT.TXT`, optional) next
to `EBOOT.PBP` in `ms0:/PSP/GAME/MICROLLM/`.

- **What it is:** a 7,155,360-parameter llama-style model (dim 288, 6 layers, 6 heads, hidden 768,
  vocabulary 4,096, context 128 tokens), trained for 491.5 M tokens. It writes simple English
  children's stories and nothing else; it contradicts itself and repeats phrases (examples in
  [BENCHMARKS.md](../docs/BENCHMARKS.md#trained-model-tinystories-72m)). It is a demonstration
  and a benchmark subject, not an assistant.
- **Quality:** held-out loss 1.4629 (float32) and 1.4630 (int8), perplexity 4.32, on 409,600
  tokens of `TinyStoriesV2-GPT4-valid.txt`.
- **Speed on a PSP-3000:** 17.1 tok/s (int8), 7.4 tok/s (float32).
- **Speed on a PSP-1000** (tested by GameBrew): 15.9 tok/s (int8), and 8.0 tok/s for the 15.7M
  int8 model below. The float32 file does not fit in its memory.
- **The 15.7M option** (dim 384, 8 layers, 8 heads, hidden 1,024, same data and tokenizer):
  held-out loss 1.3740 in int8 (perplexity 3.95), 8.2 tok/s on a PSP-3000, about half the speed of
  the 7.2M model. Only the int8 file is released: float32 (63 MB) does not fit in a PSP. Comparison
  in [BENCHMARKS.md](../docs/BENCHMARKS.md#is-the-157m-shape-worth-it).
- **How it was made:** [TRAINING.md](../docs/TRAINING.md#a-reference-model-tinystories); full
  record in `benchmarks/results/tinystories-7m_training_2026-12-07.txt`.

### Data and licence

- **Training data:** TinyStories V2 by Ronen Eldan and Yuanzhi Li
  ([dataset](https://huggingface.co/datasets/roneneldan/TinyStories),
  [paper](https://arxiv.org/abs/2305.07759)), licensed CDLA-Sharing-1.0. The stories were generated
  by GPT-4 for the dataset; it contains no personal data that we know of.
- **CDLA-Sharing-1.0 and models:** the agreement's sharing conditions apply to the data itself.
  Section 3.5 says it "imposes no obligations or restrictions" on the use or publication of
  *Results* (outputs of computational use of the data), and a trained model is such an output.
  The dataset's authors publish their own TinyStories models under MIT.
- **Licence of these weights:** MIT, like the code. We credit TinyStories anyway, because it is
  right to.

## Offering a model

We would like to link to openly licensed models. Please don't commit weights here: host them
yourself, for example as a GitHub release or on Hugging Face, and open an issue with:

1. **Training data**: every source with its licence and a link. The data must allow
   redistributing a model trained on it, and must contain no personal or private data (for
   example, no scraped private messages).
2. **Licence of the weights**, and why it fits the licences of the data. That depends on each
   licence: CDLA-Sharing-1.0 places no obligations on trained results (§3.5); for share-alike
   text such as CC BY-SA, using the same licence for the weights is the cautious choice.
3. **How it was made**: the exact `prepare.py`, `train.py` and `export.py` commands, the
   tokenizer model, and the SHA-256 of the file.
4. **Measurements**: validation loss in float32 and int8 (`export.py --eval`), plus `microllm
   bench`-style speed on at least one machine, labelled as hardware, emulator or PC.
