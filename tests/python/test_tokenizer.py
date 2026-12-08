"""src/tokenizer.c gives the same ids as SentencePiece for a BPE model trained like
training/prepare.py does (on a small synthetic bilingual corpus made here, no download)."""
import random
import unittest

import sentencepiece as spm

from common import TMP, cli, rel
from model import MicroLM, export_f32, pieces

WORDS = ("the a small robot found red blue box under old tree and then walked home slowly quickly "
         "because it was raining today tomorrow game console memory fast slow tiny model token "
         "маленький робот нашёл красную коробку под старым деревом потом пошёл домой медленно быстро "
         "потому что шёл дождь сегодня завтра игра память модель").split()


def sentence(r):
    s = " ".join(r.choice(WORDS) for _ in range(r.randint(3, 12)))
    return s[0].upper() + s[1:] + r.choice([".", "!", "?", ",", ""]) + (" " + str(r.randint(0, 999)) if r.random() < 0.2 else "")


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TMP.mkdir(parents=True, exist_ok=True)
        r = random.Random(5)
        corpus = TMP / "tok_corpus.txt"
        corpus.write_text("\n".join(sentence(r) for _ in range(4000)) + "\n", encoding="utf-8")
        prefix = TMP / "tok"
        spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(prefix), vocab_size=400, model_type="bpe",
                                       character_coverage=1.0, byte_fallback=False, bos_id=-1, eos_id=1, unk_id=0,
                                       pad_id=-1, minloglevel=2)
        cls.sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
        model = MicroLM(8, 16, 1, 2, cls.sp.get_piece_size(), 16)
        cls.model = TMP / "tok_model.bin"
        export_f32(model, pieces(cls.sp), cls.model)
        cls.lines = [sentence(r) for _ in range(300)] + [
            "", "   ", "robot", "  leading and trailing  ", "many    spaces\there", "ROBOT Робот",
            "unseen: xyzq ЖЩЪ 😀 é", "1234567890", "!!!", "a" * 200, "д" * 50]

    def test_same_ids_as_sentencepiece(self):
        out = cli("tokenize", rel(self.model), stdin="\n".join(self.lines).encode("utf-8") + b"\n").split("\n")
        bad = []
        for line, got in zip(self.lines, out):
            want = self.sp.encode(line)
            ids = [int(v) for v in got.split()]
            if ids != want:
                bad.append((line, ids, want))
        for line, ids, want in bad[:5]:
            print(ascii(line), "C", ids, "SentencePiece", want, [self.sp.id_to_piece(i) for i in want])
        self.assertEqual(len(bad), 0, f"{len(bad)} of {len(self.lines)} lines differ")


if __name__ == "__main__":
    unittest.main()
