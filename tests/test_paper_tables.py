"""Tolerance classes and the protocol filter of scripts/paper_tables.py."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_tables as P  # noqa: E402


class TestTint(unittest.TestCase):
    def setUp(self):
        P.AGREE.clear()
        P._CUR["id"] = "tx"

    def test_within_middle_far_and_missing_are_counted_once_each(self):
        P._tint(80.0, 80.5, 1.0)     # within
        P._tint(80.0, 82.0, 1.0)     # middle (<= 3x)
        P._tint(80.0, 90.0, 1.0)     # far
        P._tint(80.0, None, 1.0)     # paper has it, we do not
        P._tint(None, 70.0, 1.0)     # no paper value: not a comparison
        self.assertEqual(P.AGREE["tx"], [1, 1, 1, 1])

    def test_a_cell_without_ours_is_a_dash_not_a_number(self):
        self.assertEqual(P._fmt(None), "–")
        self.assertEqual(P._fmt((81.7634, 3)), "81.76")


class TestPaperValues(unittest.TestCase):
    """The transcribed paper numbers, spot-checked against the PDF."""

    def test_table1_llava_fox_row(self):
        self.assertEqual(P.T1[P.LLAVA]["fox"], (89.33, 86.70, 81.93))

    def test_table2_opera_llava(self):
        self.assertEqual(P.T2[P.LLAVA]["opera"], (49.00, 13.52))

    def test_table10_qwen_fox(self):
        self.assertEqual(P.T10["Qwen3-VL-8B"]["fox"], (87.03, 86.57, 48.12, 11.84))

    def test_every_table1_row_has_three_splits_per_backbone(self):
        for b, rows in P.T1.items():
            for m, v in rows.items():
                self.assertEqual(len(v), 3, (b, m))
                self.assertEqual(len(P.T8[b][m]), 3, (b, m))


if __name__ == "__main__":
    unittest.main()
