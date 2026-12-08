"""Median and spread over several RESULTS.TXT files of the PSP app (platforms/psp).

    python benchmarks/summarize.py benchmarks/results/psp-3000_microllm-0.1.0_run*.txt

Prints one line per benchmark entry: median, min, max and the spread (max - min) / median, for decode
microseconds per token and the batched 64-token prompt; then the same for the trained-model lines
(load_ms, ttft_ms, decode tokens per second) when the files have them. Also checks that every run
reached the same last= token, and stops if one did not.
"""
import re
import statistics
import sys
from pathlib import Path


def parse(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = {}
    for m in re.finditer(r"^(\d) (f32|int8) (\d+) (\d+) (\d+) (\d+) (-?\d+) (\d+)$", text, re.M):
        rows[(int(m[1]), m[2])] = {"params": int(m[3]), "kib": int(m[4]), "us": int(m[5]), "prompt_us": int(m[7]),
                                   "last": int(m[8])}
    extra = {}
    for key in ("load_ms", "ttft_ms", "decode_tok_s10", "heap_free_kib", "vfpu_us", "scalar_us"):
        m = re.search(rf"\b{key}=(\d+)", text)
        if m:
            extra[key] = int(m[1])
    return rows, extra


def line(name, values, unit):
    med = statistics.median(values)
    spread = (max(values) - min(values)) / med * 100 if med else 0.0
    return f"{name:28s} median {med:>10.1f} {unit:8s} min {min(values):>9} max {max(values):>9} spread {spread:5.2f} %"


def main():
    files = sys.argv[1:]
    if not files:
        raise SystemExit(__doc__)
    runs = [parse(f) for f in files]
    print(f"{len(files)} runs")
    keys = sorted(set().union(*(r.keys() for r, _ in runs)))
    for k in keys:
        rows = [r[k] for r, _ in runs if k in r]
        lasts = {r["last"] for r in rows}
        if len(lasts) != 1:
            raise SystemExit(f"size {k[0]} {k[1]}: runs disagree on last= {sorted(lasts)}")
        print(line(f"size {k[0]} {k[1]} decode", [r["us"] for r in rows], "us/tok"), f"last={lasts.pop()}")
        if rows[0]["prompt_us"] > 0:
            print(line(f"size {k[0]} {k[1]} prompt64", [r["prompt_us"] for r in rows], "us/tok"))
    for key, unit in (("scalar_us", "us/tok"), ("vfpu_us", "us/tok"), ("heap_free_kib", "KiB"), ("load_ms", "ms"),
                      ("ttft_ms", "ms"), ("decode_tok_s10", "tok/s*10")):
        vals = [e[key] for _, e in runs if key in e]
        if vals:
            print(line(key, vals, unit))


if __name__ == "__main__":
    main()
