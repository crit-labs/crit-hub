"""Which column a decode fills: a self-reported decode that states its sampling is a sampled decode, one that does
not counts as greedy, and a crit Eval result's decodes follow its protocol.

    python -B -m unittest discover -s tools
"""
from pathlib import Path
import sys
import unittest

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUB / "tools"))
import card as cardlib  # noqa: E402

SAMPLING = {"source": "protocol_default", "settings": {"temperature": 1.0}}


def result(measured_with, sampling=None, greedy=None):
    out = {"measured_with": measured_with, "stats": {"decode_tok_s": 80.0}}
    if sampling:
        out["sampling"] = sampling
    if greedy is not None:
        out["more"] = {"greedy_decode_tok_s": greedy}
    return out


class DecodeColumnTests(unittest.TestCase):
    def test_self_reported_with_sampling_is_sampled(self):
        self.assertEqual(cardlib.decodes(result("in-process measurement", SAMPLING)), (80.0, None))

    def test_self_reported_without_sampling_counts_as_greedy(self):
        self.assertEqual(cardlib.decodes(result("in-process measurement")), (None, 80.0))

    def test_crit_eval_v7_keeps_both(self):
        self.assertEqual(cardlib.decodes(result("crit-eval-v7", greedy=90.0)), (80.0, 90.0))

    def test_crit_eval_v6_stays_greedy_even_with_sampling(self):
        self.assertEqual(cardlib.decodes(result("crit-eval-v6", SAMPLING)), (None, 80.0))

    def test_measured_line_names_the_sampling(self):
        lines = cardlib.measured([{**result("in-process measurement", SAMPLING), "gpu": "rtx5090", "model": "m@BF16",
                                   "quality_mode": "speed"}])
        self.assertIn("decode sampled at temperature 1.0: the protocol default", lines[0])


if __name__ == "__main__":
    unittest.main()
