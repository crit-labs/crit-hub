"""crit-hub reports decode sampled, never greedy: which decode a card shows, and which figures check_engines refuses.

    python -B -m unittest discover -s tools
"""
from pathlib import Path
import sys
import unittest

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUB / "tools"))
import card as cardlib  # noqa: E402
import check_engines  # noqa: E402

SAMPLING = {"source": "protocol_default", "settings": {"temperature": 1.0}}


def result(measured_with, sampling=None, decode=80.0, more=None, throughput=None):
    out = {"measured_with": measured_with, "stats": {"decode_tok_s": decode}}
    if sampling:
        out["sampling"] = sampling
    if more:
        out["more"] = more
    if throughput:
        out["throughput"] = throughput
    return out


class DecodeTests(unittest.TestCase):
    def test_self_reported_with_sampling_is_shown(self):
        self.assertEqual(cardlib.decode(result("in-process measurement", SAMPLING)), 80.0)

    def test_self_reported_without_sampling_is_not_shown(self):
        self.assertIsNone(cardlib.decode(result("in-process measurement")))

    def test_crit_eval_sampled_from_v7(self):
        self.assertEqual(cardlib.decode(result("crit-eval-v7")), 80.0)
        self.assertEqual(cardlib.decode(result("crit-eval-v0.10.2")), 80.0)

    def test_crit_eval_through_v6_is_not_shown(self):
        self.assertIsNone(cardlib.decode(result("crit-eval-v6", SAMPLING)))

    def test_table_has_no_greedy_column(self):
        self.assertNotIn("Decode (greedy)", cardlib.COLUMNS)

    def test_every_decode_sampled_from_v0_8_0(self):
        self.assertFalse(cardlib.all_sampled("crit-eval-v0.6.0"))
        self.assertFalse(cardlib.all_sampled("crit-eval-v7"))
        self.assertTrue(cardlib.all_sampled("crit-eval-v0.8.0"))
        self.assertTrue(cardlib.all_sampled("crit-eval-v0.10.2"))
        self.assertFalse(cardlib.all_sampled("in-process measurement"))

    def test_measured_line_names_the_sampling(self):
        lines = cardlib.measured([{**result("in-process measurement", SAMPLING), "gpu": "rtx5090", "model": "m@BF16",
                                   "quality_mode": "speed"}])
        self.assertIn("decode sampled at temperature 1.0: the protocol default", lines[0])


class GreedyProblemTests(unittest.TestCase):
    def test_sampled_results_pass(self):
        self.assertEqual(check_engines.greedy_problems("x", result("in-process", SAMPLING, more={
            "heldout_decode_tok_s": 70.0}, throughput=[{"concurrency": 2, "tok_s": 120.0}])), [])
        self.assertEqual(check_engines.greedy_problems("x", result("crit-eval-v0.8.1", more={
            "long_context_decode_tok_s": 60.0}, throughput=[{"concurrency": 2, "tok_s": 120.0}])), [])

    def test_self_reported_decode_without_sampling(self):
        self.assertTrue(check_engines.greedy_problems("x", result("in-process")))
        self.assertEqual(check_engines.greedy_problems("x", result("in-process", decode=None)), [])

    def test_crit_eval_v6_decode(self):
        self.assertTrue(check_engines.greedy_problems("x", result("crit-eval-v6")))
        self.assertEqual(check_engines.greedy_problems("x", result("crit-eval-v6", decode=None)), [])

    def test_greedy_further_figures_before_v0_8_0(self):
        self.assertTrue(check_engines.greedy_problems("x", result("crit-eval-v0.6.0", more={"heldout_decode_tok_s": 70.0})))
        self.assertTrue(check_engines.greedy_problems("x", result("crit-eval-v0.6.0", throughput=[
            {"concurrency": 2, "tok_s": 120.0}])))
        self.assertEqual(check_engines.greedy_problems("x", result("crit-eval-v0.6.0")), [])

    def test_greedy_decode_figure_is_gone(self):
        self.assertNotIn("greedy_decode_tok_s", cardlib.MORE)


if __name__ == "__main__":
    unittest.main()
