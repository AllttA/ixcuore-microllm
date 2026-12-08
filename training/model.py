"""The network of src/lm.c in PyTorch, and the two model file formats.

The C engine is this module line by line: RMSNorm (eps 1e-5), RoPE on consecutive pairs with
frequency 10000^-(i mod hs)/hs, causal multi-head attention, SwiGLU, tied output embedding,
no biases. tests/python/test_parity.py checks that exported files give the same logits in C.
"""
import struct

import torch
import torch.nn as nn
import torch.nn.functional as F

# dim, hidden, layers, heads, vocab, seq: the five shapes of the benchmarks (platforms/psp/main.c)
SIZES = {1: (64, 192, 2, 4, 512, 128), 2: (128, 384, 4, 4, 1024, 128), 3: (192, 512, 6, 6, 2048, 128),
         4: (288, 768, 6, 6, 4096, 128), 5: (384, 1024, 8, 8, 4096, 128)}


def rmsnorm(x, w):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5))


class Block(nn.Module):
    def __init__(self, d, h, heads):
        super().__init__()
        self.heads = heads
        self.att_norm = nn.Parameter(torch.ones(d))
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.ffn_norm = nn.Parameter(torch.ones(d))
        self.w1, self.w3 = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        hs = d // self.heads
        xb = rmsnorm(x, self.att_norm)
        q, k, v = self.wq(xb), self.wk(xb), self.wv(xb)

        def rope(z):
            z = z.view(b, t, d // 2, 2)
            z0, z1 = z[..., 0], z[..., 1]
            return torch.stack((z0 * cos - z1 * sin, z0 * sin + z1 * cos), -1).view(b, t, d)
        q, k = rope(q), rope(k)
        q, k, v = (z.view(b, t, self.heads, hs).transpose(1, 2) for z in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(o.transpose(1, 2).reshape(b, t, d))
        xb = rmsnorm(x, self.ffn_norm)
        return x + self.w2(F.silu(self.w1(xb)) * self.w3(xb))


class MicroLM(nn.Module):
    def __init__(self, dim, hidden, layers, heads, vocab, seq):
        super().__init__()
        self.cfg = (dim, hidden, layers, heads, vocab, seq)
        self.emb = nn.Embedding(vocab, dim)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, hidden, heads) for _ in range(layers))
        self.out_norm = nn.Parameter(torch.ones(dim))
        hs = dim // heads
        i = torch.arange(0, dim, 2)
        freq = 1.0 / torch.pow(10000.0, (i % hs).float() / hs)
        ang = torch.arange(seq).float()[:, None] * freq[None, :]
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, self.cos[:t], self.sin[:t])
        return rmsnorm(x, self.out_norm) @ self.emb.weight.T


def pieces(sp):
    """Vocabulary strings for the model file from a SentencePiece model: the word marker becomes a
    space, </s> becomes "\\n" (id 1, end of text), unknown and control pieces become ""."""
    out = []
    for i in range(sp.get_piece_size()):
        if sp.is_unknown(i) or sp.is_control(i):
            out.append("\n" if sp.id_to_piece(i) == "</s>" else "")
        else:
            out.append(sp.id_to_piece(i).replace("▁", " "))
    return out


def _write_vocab(f, vocab_pieces):
    for piece in vocab_pieces:
        b = piece.encode("utf-8")
        if len(b) > 255:
            raise ValueError(f"piece longer than 255 bytes: {piece[:20]!r}")
        f.write(bytes([len(b)]) + b)


def export_f32(model, vocab_pieces, path):
    """LYRALM01: header, float32 weights per tensor kind with all layers in a row, vocabulary."""
    blocks = model.blocks
    parts = [model.emb.weight,
             torch.stack([b.att_norm for b in blocks]),
             torch.stack([b.wq.weight for b in blocks]), torch.stack([b.wk.weight for b in blocks]),
             torch.stack([b.wv.weight for b in blocks]), torch.stack([b.wo.weight for b in blocks]),
             torch.stack([b.ffn_norm for b in blocks]),
             torch.stack([b.w1.weight for b in blocks]), torch.stack([b.w2.weight for b in blocks]),
             torch.stack([b.w3.weight for b in blocks]),
             model.out_norm]
    with open(path, "wb") as f:
        f.write(b"LYRALM01" + struct.pack("<6i", *model.cfg))
        for p in parts:
            f.write(p.detach().float().contiguous().numpy().astype("<f4").tobytes())
        _write_vocab(f, vocab_pieces)


def quant_rows(w, group, qmax=127):
    """w: (rows, cols) float32 -> q int8 (rows, cols), s float32 (rows, cols // group); symmetric."""
    rows, cols = w.shape
    wg = w.reshape(rows, cols // group, group)
    s = wg.abs().amax(-1) / qmax
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(wg / s[..., None]).clamp(-qmax, qmax)
    return q.reshape(rows, cols).to(torch.int8), s.float()


def dequant(q, s, group):
    rows, cols = q.shape
    return (q.float().reshape(rows, cols // group, group) * s[..., None]).reshape(rows, cols)


def matrices(model):
    out = [("emb", model.emb.weight)]
    for i, b in enumerate(model.blocks):
        for n in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            out.append((f"{n}{i}", getattr(b, n).weight))
    return out


def apply_variant(model, kind, group=0):
    """In place: replace every matrix by its rounded value (kind: f16, int8, int4), to measure the
    quality cost of a format before exporting it."""
    with torch.no_grad():
        for _, w in matrices(model):
            if kind == "f16":
                w.copy_(w.half().float())
            else:
                g = group or w.shape[1]
                q, s = quant_rows(w.float(), g, 127 if kind == "int8" else 7)
                w.copy_(dequant(q, s, g))


def _pack_block(q):
    """(rows, cols) int8 -> src/gemv.c block order: 4 rows x 4 columns per 16 bytes."""
    rows, cols = q.shape
    return q.reshape(rows // 4, 4, cols // 4, 4).permute(0, 2, 1, 3).contiguous().numpy().astype("i1").tobytes()


def _pack_scales(s):
    """(rows, groups) -> sc[((r / 4) * groups + g) * 4 + r % 4]."""
    rows, groups = s.shape
    return s.reshape(rows // 4, 4, groups).permute(0, 2, 1).contiguous().numpy().astype("<f4").tobytes()


def export_q8(model, vocab_pieces, path, group=0, flags=0):
    """LYRALM02: int8 matrices with a float32 scale per row (group 0) or per group of columns."""
    blocks = model.blocks

    def mat(ws):
        qs, ss = [], []
        for w in ws:
            g = group or w.shape[1]
            if w.shape[1] % g or g % 8:
                raise ValueError(f"group {g} does not fit {w.shape[1]} columns (multiple of 8 needed)")
            q, s = quant_rows(w.detach().float(), g)
            qs.append(_pack_block(q)); ss.append(_pack_scales(s))
        return b"".join(qs) + b"".join(ss)

    def f32(t):
        return t.detach().float().contiguous().numpy().astype("<f4").tobytes()
    blob = [mat([model.emb.weight]), f32(torch.stack([b.att_norm for b in blocks]))]
    for n in ("wq", "wk", "wv", "wo"):
        blob.append(mat([getattr(b, n).weight for b in blocks]))
    blob.append(f32(torch.stack([b.ffn_norm for b in blocks])))
    for n in ("w1", "w2", "w3"):
        blob.append(mat([getattr(b, n).weight for b in blocks]))
    blob.append(f32(model.out_norm))
    with open(path, "wb") as f:
        f.write(b"LYRALM02" + struct.pack("<8i", *model.cfg, group, flags))
        for part in blob:
            f.write(part)
        _write_vocab(f, vocab_pieces)
