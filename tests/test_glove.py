"""The GloVe text path: vocabulary layout, the table fit, and that export is exact."""
import os
import tempfile
import unittest
import numpy as np
import torch
from picovla.lang import VOCAB, WVOCAB, tokenize, phrase, SYNONYMS
from picovla.model import PicoVLA, fit_word_map
from picovla.sim import Task


class GloveTest(unittest.TestCase):
    def test_vocab_prefix_and_tokenizer(self):
        self.assertEqual(WVOCAB[:len(VOCAB)], VOCAB)
        self.assertEqual(tokenize("touch the crimson block")[2], 1)           # table model: <unk>
        wide = tokenize("touch the crimson block", wide=True)
        self.assertEqual(WVOCAB[wide[2]], "crimson")
        self.assertEqual(tokenize("push the red block left"), tokenize("push the red block left", wide=True))

    def test_wild_phrases_use_new_colour_words(self):
        rng = np.random.default_rng(0)
        for split in ["train", "heldout", "wild"]:
            text = phrase(Task("toward", "red", "blue"), rng, split)
            seen = [w for w in text.split() if w in VOCAB]
            if split == "wild":
                self.assertNotIn("red", text.split())
                self.assertNotIn("blue", text.split())
            self.assertTrue(seen)
        self.assertTrue(all(w in WVOCAB for v in SYNONYMS.values() for w in v))

    def test_fit_reproduces_table(self):
        torch.manual_seed(0)
        table = PicoVLA()
        glove = PicoVLA(text="glove")
        fit_word_map(glove, table.word.weight.data, alpha=1e-3)
        n = len(VOCAB)
        got = glove.word_map(glove.glove[:n])[2:]
        self.assertLess((got - table.word.weight.data[2:]).abs().max().item(), 0.05)

    def test_export_table_equals_map(self):
        torch.manual_seed(1)
        m = PicoVLA(text="glove")
        with tempfile.TemporaryDirectory() as d:
            ck, out = os.path.join(d, "m.pt"), os.path.join(d, "web")
            torch.save(m.state_dict(), ck)
            from picovla import export
            import sys
            sys.argv = ["export", "--ckpt", ck, "--out", out]
            export.main()
            sd = export.read_web(out)
        self.assertEqual(tuple(sd["word.weight"].shape), (len(WVOCAB), 128))
        self.assertTrue(torch.allclose(sd["word.weight"], m.word_map(m.glove), atol=1e-6))
        self.assertNotIn("word_map.weight", sd)


if __name__ == "__main__":
    unittest.main()
