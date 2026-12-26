import random
import unittest

import torch
import torch.nn.functional as F

from mt.data import BOS, EOS, PAD, collate, keep, make_batches, parse_row
from mt.decode import beam_search
from mt.model import ModelConfig, Transformer, apply_rope, rope_table

ARCHS = ("vanilla", "modern")


def tiny(arch, **overrides):
    values = dict(d_model=32, n_heads=4, enc_layers=2, dec_layers=2, d_ff=64, dropout=0.0,
                  max_len=64)
    values.update(overrides)
    torch.manual_seed(0)
    return Transformer(ModelConfig.preset(arch, 40, **values)).eval()


class DataTest(unittest.TestCase):
    def row(self, prompt, source, target):
        return {"prompt": prompt, "translation": {"source": source, "target": target}}

    def test_direction_from_every_prompt_template(self):
        en, vi = "Decide quickly.", "Quyết định nhanh lên."
        prompts = [
            ('Translate the following sentence into Vietnamese: "{}"', en, vi),
            ('Translate the following sentence into English: "{}"', vi, en),
            ('Dịch câu sau sang tiếng Việt: "{}"', en, vi),
            ('Dịch câu sau sang tiếng Anh: "{}"', vi, en),
            ('What is the Vietnamese translation for "{}"', en, vi),
            ('What is the English translation for "{}"', vi, en),
        ]
        for template, source, target in prompts:
            self.assertEqual(parse_row(self.row(template.format(source), source, target)),
                             (en, vi))

    def test_language_name_inside_sentence_does_not_flip_direction(self):
        en, vi = "I study English and Vietnamese.", "Tôi học tiếng Anh và tiếng Việt."
        row = self.row(f'Translate the following sentence into Vietnamese: "{en}"', en, vi)
        self.assertEqual(parse_row(row), (en, vi))

    def test_unknown_prompt_falls_back_to_diacritics(self):
        self.assertEqual(parse_row(self.row("", "Tệ thật đấy.", "That's bad.")),
                         ("That's bad.", "Tệ thật đấy."))
        self.assertIsNone(parse_row(self.row("", "OK", "OK")))

    def test_keep_drops_empty_identical_and_lopsided_pairs(self):
        self.assertTrue(keep("I am here.", "Tôi ở đây."))
        self.assertFalse(keep("", "Tôi ở đây."))
        self.assertFalse(keep("OK", "OK"))
        self.assertFalse(keep("Yes.", "từ " * 30))

    def test_batches_cover_everything_within_budget(self):
        lengths = [random.Random(1).randint(1, 40) for _ in range(500)]
        batches = make_batches(lengths, 200, random.Random(0), pool=64)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(500)))
        for batch in batches:
            self.assertLessEqual(max(lengths[i] for i in batch) * len(batch), 200)


class ModelTest(unittest.TestCase):
    def test_rope_score_depends_only_on_distance(self):
        cos, sin = rope_table(32, 8)
        q, k = torch.randn(8), torch.randn(8)
        rotated_q = apply_rope(q.expand(32, 8), cos, sin)
        rotated_k = apply_rope(k.expand(32, 8), cos, sin)
        scores = rotated_q @ rotated_k.T
        self.assertTrue(torch.allclose(scores[3, 7], scores[13, 17], atol=1e-5))
        self.assertFalse(torch.allclose(scores[3, 7], scores[3, 9], atol=1e-5))

    def test_decoder_cannot_see_future_tokens(self):
        for arch in ARCHS:
            model = tiny(arch)
            src = torch.randint(4, 40, (2, 7))
            tgt = torch.randint(4, 40, (2, 6))
            changed = tgt.clone()
            changed[:, 4:] = torch.randint(4, 40, (2, 2))
            a, b = model(src, tgt), model(src, changed)
            self.assertEqual(a.shape, (2, 6, 40))
            self.assertTrue(torch.allclose(a[:, :4], b[:, :4], atol=1e-5), arch)

    def test_padding_does_not_change_real_positions(self):
        for arch in ARCHS:
            model = tiny(arch)
            src = torch.randint(4, 40, (1, 5))
            tgt = torch.randint(4, 40, (1, 4))
            padded_src = F.pad(src, (0, 3), value=PAD)
            padded_tgt = F.pad(tgt, (0, 2), value=PAD)
            a, b = model(src, tgt), model(padded_src, padded_tgt)
            self.assertTrue(torch.allclose(a, b[:, :4], atol=1e-5), arch)

    def test_presets_have_comparable_size(self):
        vanilla = tiny("vanilla", d_model=64, d_ff=256).num_parameters()
        modern = tiny("modern", d_model=64, d_ff=256).num_parameters()
        self.assertLess(abs(vanilla - modern) / vanilla, 0.05)


class TrainDecodeTest(unittest.TestCase):
    def test_learns_to_copy_then_beam_search_reproduces(self):
        rng = random.Random(0)
        examples = []
        for _ in range(16):
            tokens = [rng.randint(4, 39) for _ in range(rng.randint(3, 8))]
            examples.append((tokens + [EOS], tokens))
        for arch in ARCHS:
            model = tiny(arch).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
            src, tgt_in, tgt_out = collate(examples, range(len(examples)))
            self.assertTrue((tgt_in[:, 0] == BOS).all())
            for _ in range(200):
                loss = F.cross_entropy(model(src, tgt_in).flatten(0, 1), tgt_out.flatten(),
                                       ignore_index=PAD)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            for beam in (1, 4):
                self.assertEqual(beam_search(model, src, beam=beam),
                                 [target for _, target in examples], f"{arch} beam={beam}")


class MetricsTest(unittest.TestCase):
    def test_chrf_is_perfect_for_identical_text(self):
        try:
            from sacrebleu.metrics import CHRF
        except ImportError:
            self.skipTest("chưa cài sacrebleu")
        text = ["Tôi sẽ gửi thư.", "Could you check my notes?"]
        self.assertAlmostEqual(CHRF(word_order=2).corpus_score(text, [text]).score, 100.0)


if __name__ == "__main__":
    unittest.main()
