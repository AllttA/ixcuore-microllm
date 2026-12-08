"""Train a model on the CPU (or a GPU if PyTorch has one) and save a checkpoint.

    python training/train.py --data data/ --size 2 --minutes 30 --out runs/size2
    python training/train.py --data data/tinystories --size 4 --steps 30000 --batch 64 --amp bf16 \\
        --ckpt-every 1000 --out runs/ts7m            # add --resume to continue after an interruption

--data holds tok<V>.model and tokens<V>.u16 from training/prepare.py, with V the vocabulary of
--size (see SIZES in model.py; --vocab and the other --dim style flags override a size). If
valid<V>.u16 is there too, it is the validation set; otherwise the last 0.5 % of the tokens are.
Output in --out: model.pt (config + weights), train.log, samples at the end, and with --steps a
checkpoint.pt every --ckpt-every steps (weights, optimizer, step and random-generator states).
--resume continues from checkpoint.pt and reaches the same weights as an uninterrupted run on the
CPU; on a GPU, floating-point reductions may differ slightly between runs.
Export with training/export.py.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import SIZES, MicroLM

SAME = ("data", "size", "dim", "hidden", "layers", "heads", "vocab", "seq", "steps", "batch", "lr", "seed", "amp")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--size", type=int, default=2, choices=sorted(SIZES))
    for k in ("dim", "hidden", "layers", "heads", "vocab", "seq"):
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--minutes", type=float, default=30, help="wall-clock budget (the cosine schedule follows it)")
    ap.add_argument("--steps", type=int, help="fixed number of steps instead of --minutes (reproducible)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = PyTorch default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", choices=("none", "bf16"), default="none", help="bf16 autocast on a CUDA GPU")
    ap.add_argument("--ckpt-every", type=int, default=1000, help="with --steps: save checkpoint.pt every N steps")
    ap.add_argument("--resume", action="store_true", help="continue from --out/checkpoint.pt (needs --steps)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample", action="append", default=[], help="prompt to continue at the end (repeatable)")
    a = ap.parse_args()
    if a.resume and not a.steps:
        raise SystemExit("--resume needs --steps: a time budget cannot be continued reproducibly")
    cfg = list(SIZES[a.size])
    for i, k in enumerate(("dim", "hidden", "layers", "heads", "vocab", "seq")):
        if getattr(a, k):
            cfg[i] = getattr(a, k)
    dim, hidden, layers, heads, vocab, seq = cfg
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.amp == "bf16" and dev != "cuda":
        raise SystemExit("--amp bf16 needs a CUDA GPU")
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(a.data / f"tok{vocab}.model"))
    if sp.get_piece_size() != vocab:
        raise SystemExit(f"tokenizer has {sp.get_piece_size()} pieces, the model {vocab}")
    data = np.memmap(a.data / f"tokens{vocab}.u16", dtype=np.uint16, mode="r")
    held = a.data / f"valid{vocab}.u16"
    if held.exists():
        train, val = data, np.memmap(held, dtype=np.uint16, mode="r")
    else:
        split = int(len(data) * 0.995)
        train, val = data[:split], data[split:]
    if len(val) <= seq + 1:
        raise SystemExit("validation set shorter than one context")
    model = MicroLM(*cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed + 1)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt = a.out / "checkpoint.pt"
    sig = {k: str(getattr(a, k)) for k in SAME}
    step, spent = 0, 0.0
    if a.resume:
        if not ckpt.exists():
            raise SystemExit(f"no {ckpt} to resume from")
        ck = torch.load(ckpt, map_location=dev, weights_only=True)
        if ck["sig"] != sig:
            raise SystemExit(f"checkpoint was made with other settings: {ck['sig']}")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if dev == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        step, spent = ck["step"], ck["spent"]
    log = open(a.out / "train.log", "a" if a.resume else "w", encoding="utf-8")
    if a.resume:
        log.write(f"resumed at step {step}\n")
    else:
        log.write(json.dumps({"cfg": cfg, "args": {k: str(v) for k, v in vars(a).items()}, "tokens": int(len(train)),
                              "valid_tokens": int(len(val)), "held_out_file": held.exists(), "device": dev,
                              "torch": torch.__version__, "params": sum(p.numel() for p in model.parameters())}) + "\n")
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if a.amp == "bf16" else torch.autocast(dev, enabled=False)

    def batch(src, r):
        ix = r.integers(0, len(src) - seq - 1, a.batch)
        x = torch.from_numpy(np.stack([src[i:i + seq] for i in ix]).astype(np.int64)).to(dev)
        y = torch.from_numpy(np.stack([src[i + 1:i + seq + 1] for i in ix]).astype(np.int64)).to(dev)
        return x, y

    def val_loss():
        model.eval()
        r = np.random.default_rng(123)                 # the same validation batches every time
        with torch.no_grad(), amp:
            losses = [F.cross_entropy(model(x).float().view(-1, vocab), y.view(-1)).item()
                      for x, y in (batch(val, r) for _ in range(20))]
        model.train()
        return float(np.mean(losses))

    def save_checkpoint():
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"sig": sig, "cfg": cfg, "state": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "spent": spent + time.time() - t0, "np_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if dev == "cuda" else None}, tmp)
        os.replace(tmp, ckpt)                          # an interrupted save leaves the old checkpoint intact

    t0 = time.time()
    budget = a.minutes * 60
    while (step < a.steps) if a.steps else (time.time() - t0 < budget):
        frac = step / a.steps if a.steps else (time.time() - t0) / budget
        lr = a.lr * min(1.0, step / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(train, rng)
        with amp:
            loss = F.cross_entropy(model(x).float().view(-1, vocab), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % a.log_every == 0:
            msg = f"step {step} min {(spent + time.time() - t0) / 60:.1f} train {loss.item():.3f} val {val_loss():.3f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if a.steps and a.ckpt_every and step % a.ckpt_every == 0 and step < a.steps:
            save_checkpoint()
    v = val_loss()
    log.write(f"final step {step} val {v:.4f} ppl {math.exp(v):.2f} minutes {(spent + time.time() - t0) / 60:.1f}\n")
    torch.save({"cfg": cfg, "state": model.state_dict()}, a.out / "model.pt")
    model.eval()
    for prompt in a.sample:
        ids = sp.encode(prompt)
        with torch.no_grad():
            for _ in range(40):
                nxt = int(model(torch.tensor([ids[-seq:]], device=dev))[0, -1].argmax())
                if nxt == 1:
                    break
                ids.append(nxt)
        log.write(f"greedy [{prompt}] {sp.decode(ids)}\n")
    log.close()
    print(f"saved {a.out / 'model.pt'}  val loss {v:.4f}  ppl {math.exp(v):.2f}  steps {step}")


if __name__ == "__main__":
    main()
