"""Unit tests for helmet_logic.py. Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import helmet_logic as hl  # noqa: E402


class ClassNameTests(unittest.TestCase):
    def test_existing_two_class_names(self):
        self.assertEqual(hl.canonical_class("PROPER"), hl.PROPER)
        self.assertEqual(hl.canonical_class("IMPROPER"), hl.IMPROPER)

    def test_improper_is_not_confused_with_proper(self):
        self.assertNotEqual(hl.canonical_class("improper_helmet"), hl.PROPER)
        self.assertEqual(hl.canonical_class("improper_helmet"), hl.IMPROPER)

    def test_three_class_folder_names(self):
        for raw in ("no_helmet", "No Helmet", "NO-HELMET", "nohelmet"):
            self.assertEqual(hl.canonical_class(raw), hl.NO_HELMET, raw)
        self.assertEqual(hl.canonical_class("proper_helmet"), hl.PROPER)

    def test_supports_no_helmet(self):
        self.assertFalse(hl.supports_no_helmet([hl.PROPER, hl.IMPROPER]))
        self.assertTrue(hl.supports_no_helmet([hl.PROPER, hl.IMPROPER, hl.NO_HELMET]))


class DecisionTests(unittest.TestCase):
    def test_confident_classes(self):
        for cls in (hl.PROPER, hl.IMPROPER, hl.NO_HELMET):
            probs = {hl.PROPER: 5.0, hl.IMPROPER: 5.0, hl.NO_HELMET: 5.0}
            probs[cls] = 90.0
            self.assertEqual(hl.decide(probs)["decision"], cls)

    def test_low_confidence_is_undetermined_not_improper(self):
        probs = {hl.PROPER: 35.0, hl.IMPROPER: 40.0, hl.NO_HELMET: 25.0}
        verdict = hl.decide(probs)
        self.assertEqual(verdict["decision"], hl.UNDETERMINED)
        self.assertEqual(verdict["top_class"], hl.IMPROPER)  # best guess is kept for display only

    def test_two_class_model_near_coin_flip(self):
        verdict = hl.decide({hl.PROPER: 52.0, hl.IMPROPER: 48.0})
        self.assertEqual(verdict["decision"], hl.UNDETERMINED)

    def test_threshold_boundary(self):
        self.assertEqual(hl.decide({hl.PROPER: 60.0, hl.IMPROPER: 40.0})["decision"], hl.PROPER)
        self.assertEqual(hl.decide({hl.PROPER: 59.9, hl.IMPROPER: 40.1})["decision"], hl.UNDETERMINED)

    def test_no_helmet_never_returned_without_probability(self):
        # a 2-class model has no NO_HELMET entry, so it can never be the decision
        for p in (0.0, 30.0, 51.0, 99.0):
            verdict = hl.decide({hl.PROPER: p, hl.IMPROPER: 100.0 - p})
            self.assertNotEqual(verdict["decision"], hl.NO_HELMET)

    def test_probabilities_by_class(self):
        probs = hl.probabilities_by_class([0.1, 0.2, 0.7], ["improper_helmet", "no_helmet", "proper_helmet"])
        self.assertAlmostEqual(probs[hl.NO_HELMET], 20.0)
        self.assertAlmostEqual(probs[hl.PROPER], 70.0)
        with self.assertRaises(ValueError):
            hl.probabilities_by_class([0.5], ["a", "b"])

    def test_empty_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            hl.decide({})


class PreprocessTests(unittest.TestCase):
    def test_pad_square_keeps_whole_image(self):
        img = Image.new("RGB", (400, 100), (255, 0, 0))
        out = hl.pad_to_square(img)
        self.assertEqual(out.size, (400, 400))
        self.assertEqual(out.getpixel((200, 200)), (255, 0, 0))   # original centre kept
        self.assertEqual(out.getpixel((200, 10)), (114, 114, 114))  # padding only above/below

    def test_default_mode_leaves_image_unchanged(self):
        img = Image.new("RGB", (300, 100))
        self.assertIs(hl.preprocess(img, "center_crop"), img)


class MetricsTests(unittest.TestCase):
    def rows(self, pairs):
        return [{"ground_truth": g, "predicted_class": p} for g, p in pairs]

    def test_empty(self):
        self.assertIsNone(hl.compute_metrics([])["accuracy"])

    def test_three_class_metrics(self):
        rows = self.rows([
            ("PROPER", "PROPER"), ("PROPER", "PROPER"), ("PROPER", "IMPROPER"),
            ("IMPROPER", "IMPROPER"), ("IMPROPER", "NO HELMET"),
            ("NO HELMET", "NO HELMET"), ("NO HELMET", "UNABLE TO DETERMINE"),
        ])
        m = hl.compute_metrics(rows)
        self.assertEqual(m["n"], 7)
        self.assertAlmostEqual(m["accuracy"], 4 / 7 * 100)
        self.assertEqual(m["row_labels"], ["PROPER", "IMPROPER", "NO HELMET"])
        self.assertIn("UNABLE TO DETERMINE", m["col_labels"])
        # PROPER: tp=2 fp=0 fn=1 -> precision 100, recall 66.67
        self.assertAlmostEqual(m["per_class"]["PROPER"]["precision"], 100.0)
        self.assertAlmostEqual(m["per_class"]["PROPER"]["recall"], 2 / 3 * 100)
        # NO HELMET: tp=1 fp=1 (an IMPROPER image predicted NO HELMET) fn=1
        self.assertAlmostEqual(m["per_class"]["NO HELMET"]["precision"], 50.0)
        self.assertAlmostEqual(m["per_class"]["NO HELMET"]["recall"], 50.0)

    def test_absent_class_is_not_scored_zero(self):
        # only PROPER / IMPROPER verified: NO HELMET must not drag the macro average down
        rows = self.rows([("PROPER", "PROPER"), ("IMPROPER", "IMPROPER")])
        m = hl.compute_metrics(rows)
        self.assertEqual(m["row_labels"], ["PROPER", "IMPROPER"])
        self.assertAlmostEqual(m["macro_f1"], 100.0)


if __name__ == "__main__":
    unittest.main()
