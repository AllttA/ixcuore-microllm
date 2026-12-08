# Training your own model

The engine runs any model in the [file formats](ARCHITECTURE.md#file-formats). `training/` makes
them from your own text with PyTorch, and a CPU is enough for the sizes here.

```sh
pip install -r training/requirements.txt
python training/prepare.py --text my_text.txt --vocab 1024 --out data/
python training/train.py --data data/ --size 2 --minutes 30 --out runs/size2 --sample "Once upon a time"
python training/export.py runs/size2/model.pt --data data/ --eval            # what int8 costs
python training/export.py runs/size2/model.pt --data data/ --q8 --out size2_q8.bin
./build/microllm generate size2_q8.bin "Once upon a time" -n 80 -t 0.8 -k 20
```

## 1. Text

Give one paragraph or document per line, in UTF-8, or documents separated by a marker line
(`--separator`, for example TinyStories' `<|endoftext|>`). Clean it the way you want people to
type, because the engine does not normalise Unicode; with `--keep`, typographic quotes, dashes and
ellipses are folded to ASCII first. `--keep` restricts the text to a character class:
on a device whose font has 96 glyphs, keep only those 96 characters.

**Licences matter.** Whether the terms of a training corpus apply to the trained weights depends
on that licence and on the nature of the result; it is not settled law, and licences differ. For
example, CDLA-Sharing-1.0 (TinyStories) says in §3.5 that it places no obligations on results of
computational use, while for share-alike text such as CC BY-SA many projects choose to release
the weights under the same terms. This is not legal advice. Some text should not be used for a
published model at all (scraped private messages, personal data). Before
you publish a model, write down where every corpus came from and under what licence. Some
openly licensed corpora that suit small models:

- TinyStories (CDLA-Sharing-1.0), English children's stories made for exactly this scale of model.
- Project Gutenberg books that are in the public domain in your country.
- Wikipedia (CC BY-SA 4.0). Whether the share-alike terms reach a model trained on it is not
  settled; crediting Wikipedia and releasing the weights under CC BY-SA is the cautious choice.

The scripts download nothing. You choose and fetch the data.

## 2. Tokenizer

`prepare.py` trains a SentencePiece BPE tokenizer with the settings the engine expects: no byte
fallback, id 0 unknown, id 1 end of text, no BOS or padding. It also writes the whole corpus as
uint16 token ids. The vocabulary size must equal the model's `vocab`. Smaller vocabularies save a
lot of memory on small models, because the embedding is `vocab × dim`: 23 % of the parameters in
the 0.14M shape.

## 3. Shape

| size | params | int8 RAM | PSP-3000 int8 speed |
|---|---|---|---|
| 1 | 0.14 M | 279 KiB | 443 tok/s |
| 2 | 0.98 M | 1.5 MiB | 94.0 tok/s |
| 3 | 3.0 M | 4.1 MiB | 35.4 tok/s |
| 4 | 7.2 M | 8.6 MiB | 17.6 tok/s |
| 5 | 15.7 M | 18.2 MiB | 8.5 tok/s |

`--dim --hidden --layers --heads --vocab --seq` override a size. The constraints:

- `dim` divisible by `heads`, and the head size even.
- For int8, `dim` and `hidden` multiples of 8 (the PSP kernels also want multiples of 4 rows).
- Everything within the limits in `include/microllm/lm.h`.

Use `lm_bytes_q8()` (or `microllm info`) to check that a shape fits your device before you train.

## 4. Training

`train.py` uses AdamW (β 0.9/0.95, weight decay 0.1, gradient clip 1.0), a 200-step warm-up and
cosine decay to 10 %. Validation uses `valid<V>.u16` when `prepare.py --valid` wrote one (a
separate held-out file); otherwise the last 0.5 % of tokens.

- `--steps N` gives a reproducible run: the same seed and flags give the same loss on the same
  machine. The example in the README reproduced its validation loss of 0.4653 exactly on a
  second run.
- `--minutes` trains for a fixed wall-clock time instead.
- `--amp bf16` uses bfloat16 autocast on a CUDA GPU (needs a GPU with bfloat16 support).
- With `--steps`, `checkpoint.pt` is written every `--ckpt-every` steps (weights, optimizer, step
  and random-generator states; written to a temporary file first, so an interruption during the
  save keeps the previous checkpoint). Run the same command with `--resume` to continue; it
  refuses a checkpoint made with other settings.

## 5. Export and quantization

- `export.py --eval` prints validation loss for float32, float16, int8 per row, int8 per 64 and
  per 32 columns, and int4 per 32 (int4 for reference only).
- Export float32 with no flag, or int8 with `--q8 [--group G]`.
- Per-row int8 is the fastest. Per-group int8 is more accurate on larger models, for 1 float of
  scale per G weights.

Measure the cost of int8 on your own validation data. On TinyStories (below) per-row int8 cost
0.0001 nats on 409,600 held-out tokens. `training/compare.py` shows the cost in text: it runs fixed
prompts through the C engine for several model files and reports where their greedy outputs part.

## 6. Check it

```sh
./build/microllm info model.bin
MICROLLM_LAUNCHER="" python -m unittest discover -s tests/python    # engine against PyTorch
```

The parity test uses random models. To check your own trained model, compare `microllm logits`
with PyTorch the same way `tests/python/test_parity.py` does.

## A reference model: TinyStories

The model in [BENCHMARKS.md](BENCHMARKS.md#trained-model-tinystories-72m) was made with exactly these
steps. Record of the run, with every output:
`benchmarks/results/tinystories-7m_training_2026-12-07.txt`.

1. Download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
   [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (revision
   `f54c09fd`, 2.2 GB, CDLA-Sharing-1.0). The record lists their SHA-256.
2. Tokenizer and token files (about 10 minutes, 3.3 GB on disk):
   ```sh
   python training/prepare.py --text TinyStoriesV2-GPT4-train.txt --valid TinyStoriesV2-GPT4-valid.txt \
       --separator "<|endoftext|>" --keep " -~" --vocab 4096 --threads 16 --out data/tinystories
   ```
3. Train the 7.2M shape (74 minutes on an RTX 3060; resumable):
   ```sh
   python training/train.py --data data/tinystories --size 4 --steps 30000 --batch 128 --lr 2e-3 \
       --amp bf16 --ckpt-every 1000 --out runs/ts7m
   ```
4. Evaluate and export:
   ```sh
   python training/export.py runs/ts7m/model.pt --data data/tinystories --eval --eval-batches 200
   python training/export.py runs/ts7m/model.pt --data data/tinystories --out tinystories-7m-f32.bin
   python training/export.py runs/ts7m/model.pt --data data/tinystories --q8 --out tinystories-7m-q8.bin
   python training/compare.py tinystories-7m-f32.bin tinystories-7m-q8.bin
   ```

A GPU run is not bit-for-bit reproducible (floating-point reductions differ between runs), so
expect a validation loss close to 1.462, not exactly it. The optional 15.7M model is the same with `--size 5` (117.5
minutes; validation loss 1.373). We have not timed this run on a CPU;
expect it to be far slower than on a GPU.
