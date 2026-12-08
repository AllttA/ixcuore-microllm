"""Chart of the physical PSP-3000 run: tokens per second by model size, float32 and int8.

    python benchmarks/plot.py          # writes docs/img/psp3000_tokens_per_second.svg

Reads benchmarks/results/psp-3000_microllm-0.1.0_standalone_2026-12-07_run1.txt (the standalone app,
nothing else running). Every bar is labelled with its value; docs/BENCHMARKS.md has the same numbers as a table.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

root = Path(__file__).resolve().parents[1]
src = root / "benchmarks/results/psp-3000_microllm-0.1.0_standalone_2026-12-07_run1.txt"
text = src.read_text(encoding="utf-8")
f32, q8, params = {}, {}, {}
for m in re.finditer(r"^(\d) (f32|int8) (\d+) \d+ (\S+)", text, re.M):
    s, fmt, p, us = int(m[1]), m[2], int(m[3]), m[4]
    params[s] = p / 1000
    (f32 if fmt == "f32" else q8)[s] = 1e6 / int(us) if us.isdigit() else None

INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=100)
sizes = sorted(params)
h = 0.36
for i, s in enumerate(sizes):
    y = len(sizes) - 1 - i
    for off, val, color in ((-h / 2 - 0.01, q8.get(s), ORANGE), (h / 2 + 0.01, f32.get(s), BLUE)):
        if val is None:
            ax.text(2, y + off, "64.5 MiB: did not fit in RAM", va="center", fontsize=9, color=INK2)
            continue
        ax.barh(y + off, val, height=h, color=color, edgecolor="white", linewidth=1)
        ax.text(val + 4, y + off, f"{val:.1f}" if val < 100 else f"{val:.0f}", va="center", fontsize=9, color=INK)
labels = [f"{params[s] / 1000:.2f}M" if params[s] < 1000 else f"{params[s] / 1000:.1f}M" for s in sizes]
ax.set_yticks(range(len(sizes)), labels[::-1])
ax.set_xlabel("tokens per second (higher is better)")
ax.set_ylabel("parameters")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
ax.set_axisbelow(True)
ax.set_xlim(0, max(v for v in q8.values() if v) * 1.12)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=BLUE, label="float32 weights"), Patch(color=ORANGE, label="int8 weights")],
          loc="lower right", frameon=False)
ax.set_title("Decode speed on a physical PSP-3000 (333 MHz, VFPU)", loc="left", fontsize=12, color=INK, pad=14)
fig.text(0.01, 0.01, "Random weights, 64 greedy tokens, standalone app (platforms/psp), 2026-12-07.\n"
         "Data: benchmarks/results/psp-3000_microllm-0.1.0_standalone_2026-12-07_run1.txt (4 runs, spread under 0.1 %)", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
out = root / "docs/img/psp3000_tokens_per_second.svg"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, metadata={"Date": None})
fig.savefig(out.with_suffix(".png"))
print("wrote", out)
