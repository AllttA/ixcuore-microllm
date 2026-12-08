"""Export a checkpoint for the engine, and measure what quantization costs first.

    python training/export.py runs/size2/model.pt --data data/ --eval          # quality table
    python training/export.py runs/size2/model.pt --data data/ --out size2.bin  # float32 (LYRALM01)
    python training/export.py runs/size2/model.pt --data data/ --q8 --group 32 --out size2_q8.bin

--eval prints validation loss for float32, float16, int8 (per row and per group) and int4 on the
same batches; int8 is what the engine runs, int4 is shown only as a reference (no int4 file format yet).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import MicroLM, apply_variant, export_f32, export_q8, pieces


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = MicroLM(*ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.eval()


def evaluate(path, data, n=40, batch=16):
    """Loss on n fixed batches of the validation set: valid<V>.u16 (held out by prepare.py --valid) when
    it exists, else the last 0.5 % of tokens<V>.u16 (the same split as train.py)."""
    model = load(path)
    vocab, seq = model.cfg[4], model.cfg[5]
    held = data / f"valid{vocab}.u16"
    if held.exists():
        val = np.fromfile(held, dtype=np.uint16)
    else:
        toks = np.memmap(data / f"tokens{vocab}.u16", dtype=np.uint16, mode="r")
        val = np.asarray(toks[int(len(toks) * 0.995):])
    print(f"validation: {'valid%d.u16 (held out)' % vocab if held.exists() else 'last 0.5 %% of tokens%d.u16' % vocab}, "
          f"{n} batches x {batch} x {seq} = {n * batch * seq} tokens")
    rng = np.random.default_rng(123)
    batches = []
    for _ in range(n):
        ix = rng.integers(0, len(val) - seq - 1, batch)
        batches.append((torch.from_numpy(np.stack([val[i:i + seq] for i in ix]).astype(np.int64)),
                        torch.from_numpy(np.stack([val[i + 1:i + seq + 1] for i in ix]).astype(np.int64))))
    print(f"{'variant':12s} {'loss':>7s} {'ppl':>7s} {'d_loss':>7s}")
    base = None
    for name, kind, group in [("f32", None, 0), ("f16", "f16", 0), ("int8 row", "int8", 0), ("int8 g64", "int8", 64),
                              ("int8 g32", "int8", 32), ("int4 g32", "int4", 32)]:
        if group and model.cfg[0] % group:
            continue
        m = load(path)
        if kind:
            apply_variant(m, kind, group)
        with torch.no_grad():
            v = float(np.mean([F.cross_entropy(m(x).view(-1, vocab), y.view(-1)).item() for x, y in batches]))
        base = v if base is None else base
        print(f"{name:12s} {v:7.4f} {math.exp(v):7.2f} {v - base:+7.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--data", type=Path, required=True, help="folder with tok<V>.model (and tokens<V>.u16 for --eval)")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--eval-batches", type=int, default=40, help="--eval: number of fixed validation batches of 16")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--q8", action="store_true", help="int8 weights (LYRALM02) instead of float32")
    ap.add_argument("--group", type=int, default=0, help="int8: columns per scale, 0 = one scale per row")
    a = ap.parse_args()
    if a.eval:
        evaluate(a.checkpoint, a.data, n=a.eval_batches)
    if a.out:
        import sentencepiece as spm
        model = load(a.checkpoint)
        sp = spm.SentencePieceProcessor(model_file=str(a.data / f"tok{model.cfg[4]}.model"))
        if a.q8:
            export_q8(model, pieces(sp), a.out, a.group)
        else:
            export_f32(model, pieces(sp), a.out)
        print("exported", a.out, a.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
