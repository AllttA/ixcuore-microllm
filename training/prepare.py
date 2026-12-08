"""Tokenizer and token file from your own text.

    python training/prepare.py --text corpus.txt [--text more.txt] --vocab 1024 --out data/
    python training/prepare.py --text TinyStoriesV2-GPT4-train.txt --valid TinyStoriesV2-GPT4-valid.txt         --separator "<|endoftext|>" --keep " -~" --vocab 4096 --out data/tinystories

Input: UTF-8 text files. By default every line is one document (an empty line is skipped). With
--separator, documents are separated by lines equal to it, and the lines of one document are
joined with a space.
Output in --out:
  prepared.txt                 the cleaned documents the tokenizer was trained on, one per line
  tok<V>.model, tok<V>.vocab   SentencePiece BPE tokenizer (no byte fallback, id 0 unknown,
                               id 1 end of text "</s>", no BOS or padding: the engine expects this)
  tokens<V>.u16                every document encoded, followed by id 1, as uint16
  valid<V>.u16                 the same for the --valid files: a held-out set the tokenizer and the
                               training never see. train.py and export.py use it when it exists.

The engine's tokenizer (src/tokenizer.c) does not normalise Unicode: clean the text here the way you
want it typed later. --keep restricts the corpus to a character class, for example the glyphs a
small screen font can draw.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import sentencepiece as spm


def raw_docs(paths, separator):
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            if not separator:
                yield from f
                continue
            doc = []
            for line in f:
                if line.strip() == separator:
                    yield " ".join(doc)
                    doc = []
                else:
                    doc.append(line)
            yield " ".join(doc)


# Typographic punctuation folded to ASCII before --keep filters characters, so that "I’ll" stays "I'll"
FOLD = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                      "…": "...", " ": " "})


def lines(paths, keep, min_chars, separator=""):
    allowed = re.compile(f"[^{keep}]") if keep else None
    for line in raw_docs(paths, separator):
        if allowed:
            line = allowed.sub("", line.translate(FOLD))
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) >= min_chars:
            yield line


def encode(sp, docs, path):
    """Encode documents to a uint16 file, each followed by id 1, in batches (the file can be large)."""
    n = 0
    with open(path, "wb") as out:
        batch = []
        for d in docs:
            batch.append(d)
            if len(batch) == 20000:
                n += write(sp, batch, out)
                batch = []
        n += write(sp, batch, out)
    return n


def write(sp, batch, out):
    ids = []
    for e in sp.encode(batch):
        ids.extend(e)
        ids.append(1)
    np.array(ids, dtype=np.uint16).tofile(out)
    return len(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", action="append", required=True, help="UTF-8 text file (repeatable)")
    ap.add_argument("--vocab", type=int, default=1024, help="vocabulary size; the model's vocab must equal it")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--keep", default="", help="regex character class to keep, e.g. ' -~' for printable ASCII (curly quotes, dashes and '…' are folded to ASCII first)")
    ap.add_argument("--min-chars", type=int, default=1)
    ap.add_argument("--separator", default="", help="a line equal to this ends a document (TinyStories: '<|endoftext|>')")
    ap.add_argument("--valid", action="append", default=[], help="held-out UTF-8 text file (repeatable)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.vocab > 65535:
        raise SystemExit("token files are uint16: vocab must be below 65536")
    a.out.mkdir(parents=True, exist_ok=True)
    corpus = a.out / "prepared.txt"
    if any(Path(t).resolve() == corpus.resolve() for t in a.text + a.valid):
        raise SystemExit(f"{corpus} is an input file: choose another --out")
    chars = 0
    with open(corpus, "w", encoding="utf-8", newline="\n") as f:
        for line in lines(a.text, a.keep, a.min_chars, a.separator):
            f.write(line + "\n")
            chars += len(line)
    print(f"corpus {chars / 1e6:.2f} M characters")
    prefix = a.out / f"tok{a.vocab}"
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(prefix), vocab_size=a.vocab, model_type="bpe",
                                   character_coverage=1.0, input_sentence_size=2_000_000, shuffle_input_sentence=True,
                                   byte_fallback=False, bos_id=-1, eos_id=1, unk_id=0, pad_id=-1,
                                   num_threads=a.threads, minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    with open(corpus, encoding="utf-8") as f:
        n = encode(sp, (line.rstrip("\n") for line in f), a.out / f"tokens{a.vocab}.u16")
    print(f"vocab {a.vocab}: {n / 1e6:.2f} M tokens, {chars / max(1, n):.2f} characters per token")
    if a.valid:
        n = encode(sp, lines(a.valid, a.keep, a.min_chars, a.separator), a.out / f"valid{a.vocab}.u16")
        print(f"held-out: {n / 1e6:.3f} M tokens in valid{a.vocab}.u16")


if __name__ == "__main__":
    main()
