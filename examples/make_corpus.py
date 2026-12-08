"""A synthetic English corpus for trying the whole pipeline without downloading anything.

    python examples/make_corpus.py --lines 60000 --out build/example/corpus.txt

Short "stories" from a small grammar (fixed seed: the same file every time). A model trained on it
learns the grammar, which makes the pipeline checkable (loss falls, int8 costs little, the C engine
continues a prompt the way PyTorch does); it says nothing about quality on real text.
For real text use your own files, or an openly licensed corpus whose licence you have checked
(see docs/TRAINING.md).
"""
import argparse
import random
from pathlib import Path

NAMES = "Tom Mia Leo Ana Sam Eva Max Lily Ben Zoe".split()
ANIMALS = "cat dog bird fox rabbit turtle frog bear".split()
PLACES = "park forest garden river beach kitchen school library".split()
THINGS = "ball book kite apple box hat cake drum".split()
COLORS = "red blue green yellow small big old shiny".split()
FEEL = "happy sad tired excited scared proud".split()


def story(r):
    n, a, p, t, c = r.choice(NAMES), r.choice(ANIMALS), r.choice(PLACES), r.choice(THINGS), r.choice(COLORS)
    f = r.choice(FEEL)
    s = [f"One day {n} went to the {p}.",
         f"{n} saw a {c} {a} near a {t}.",
         r.choice([f"The {a} wanted the {t}.", f"The {a} was {f}.", f"{n} said hello to the {a}."])]
    if r.random() < 0.6:
        s.append(r.choice([f"{n} gave the {t} to the {a}.", f"They played with the {t} all day.",
                           f"The {a} ran away with the {t}."]))
    s.append(r.choice([f"{n} felt {f}.", f"Then {n} went home.", f"It was a good day for {n} and the {a}."]))
    return " ".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("build/example/corpus.txt"))
    a = ap.parse_args()
    r = random.Random(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for _ in range(a.lines):
            f.write(story(r) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
