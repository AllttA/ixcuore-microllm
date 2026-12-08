"""The C engine computes the same network as training/model.py, from exported files.

A random model (perturbed so norms and scales look trained) is exported as LYRALM01 and as LYRALM02
(per row and per group of 32); `microllm logits` must give PyTorch's logits after a prompt, token by
token and batched, and the same greedy continuation. For int8 the reference is PyTorch with the same
int8-rounded weights, so the only difference left is float32 arithmetic order.
"""
import unittest

import torch

from common import TMP, cli, rel
from model import SIZES, MicroLM, apply_variant, export_f32, export_q8

PROMPT = [1, 17, 300, 5, 99, 42, 7, 511, 3, 250, 64]


def reference(model, prompt, n):
    with torch.no_grad():
        ids = list(prompt)
        first = model(torch.tensor([ids]))[0, -1]
        greedy = []
        logits = first
        for _ in range(n):
            nxt = int(logits.argmax())
            greedy.append(nxt)
            ids.append(nxt)
            logits = model(torch.tensor([ids]))[0, -1]
    return first, greedy


def random_model(seed):
    torch.manual_seed(seed)
    m = MicroLM(*SIZES[1]).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TMP.mkdir(parents=True, exist_ok=True)
        cls.vocab = [""] + ["\n"] + [f" t{i}" for i in range(2, SIZES[1][4])]

    def check(self, path, model, batch):
        first, greedy = reference(model, PROMPT, 12)
        out = cli("logits", rel(path), 12, *PROMPT, env=["MICROLLM_BATCH=1"] if batch else ()).strip().split("\n")
        logits = torch.tensor([float(v) for v in out[0].split()])
        err = float((logits - first).abs().max() / first.abs().max())
        self.assertLess(err, 1e-4, f"{path.name} batch={batch}: relative logit error {err}")
        self.assertEqual([int(v) for v in out[1].split()], greedy, f"{path.name} batch={batch}: greedy tokens differ")
        return err

    def test_float32(self):
        m = random_model(3)
        path = TMP / "parity_f32.bin"
        export_f32(m, self.vocab, path)
        print("f32 relative error", self.check(path, m, False))

    def test_int8(self):
        for group in (0, 32):
            m = random_model(4)
            path = TMP / f"parity_q8_g{group}.bin"
            export_q8(m, self.vocab, path, group)
            apply_variant(m, "int8", group)      # the reference sees the same rounded weights
            for batch in (False, True):
                print(f"int8 group {group} batch {batch} relative error", self.check(path, m, batch))


if __name__ == "__main__":
    unittest.main()
