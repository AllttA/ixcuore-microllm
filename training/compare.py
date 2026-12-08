"""Generate from fixed prompts with the C engine and compare model files (for example float32 against
int8), so the effect of quantization shows in text, not only in loss.

    python training/compare.py build/ts7m_f32.bin build/ts7m_q8.bin --prompts training/eval_prompts.txt

Runs build/microllm (make) greedily (-t 0), -n tokens per prompt, for every model. Prints each prompt
with every model's continuation, and per pair of models the number of prompts whose greedy text is
identical and the mean position (in characters) where the texts first differ. Greedy decoding has no
randomness: the same files give the same output on every machine with the same engine version.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def generate(cli, model, prompt, n):
    r = subprocess.run([str(cli), "generate", str(model), prompt, "-n", str(n), "-t", "0"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise SystemExit(f"{model}: microllm failed ({r.returncode}): {r.stderr.strip()}")
    return r.stdout.rstrip("\n"), r.stderr.strip()


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--prompts", type=Path, default=ROOT / "training/eval_prompts.txt")
    ap.add_argument("-n", type=int, default=100, help="new tokens per prompt")
    ap.add_argument("--cli", type=Path, default=ROOT / "build/microllm")
    a = ap.parse_args()
    if not a.cli.exists():
        raise SystemExit(f"{a.cli} not found: run make first")
    prompts = [p.strip() for p in a.prompts.read_text(encoding="utf-8").splitlines() if p.strip()]
    texts = {m: [] for m in a.models}
    for p in prompts:
        print(f"### {p}")
        for m in a.models:
            text, stats = generate(a.cli, m, p, a.n)
            texts[m].append(text)
            print(f"[{m.name}] {text}")
            print(f"    ({stats})")
        print()
    for i, x in enumerate(a.models):
        for y in a.models[i + 1:]:
            same = sum(1 for s, t in zip(texts[x], texts[y]) if s == t)
            diffs = [d for d in (first_difference(s, t) for s, t in zip(texts[x], texts[y])) if d is not None]
            where = f", mean first difference at character {sum(diffs) / len(diffs):.0f}" if diffs else ""
            print(f"{x.name} vs {y.name}: {same} of {len(prompts)} greedy texts identical{where}")


if __name__ == "__main__":
    sys.exit(main())
