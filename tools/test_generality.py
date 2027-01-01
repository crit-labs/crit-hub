"""crit Eval's generality gate on cards: its verdict, or that it was not measured and why.

    python -B -m unittest discover -s tools
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card as cardlib  # noqa: E402


def result(state, detail):
    return {"load_ms": 1000, "generality": {"status": "measured" if state != "unmeasured" else "unmeasured"},
            "status": {"gates": [{"name": "quality", "state": "pass"},
                                 {"name": "generality", "state": state, "detail": detail}]}}


class GeneralityRowTests(unittest.TestCase):
    def test_a_card_says_the_verdict_or_that_it_was_not_measured(self):
        for state, said in (("pass", "passed: +3.9%"), ("fail", "failed: +3.9%"), ("unmeasured", "not measured: +3.9%")):
            with self.subTest(state=state):
                data = result(state, "+3.9%")
                self.assertEqual(cardlib.generality(data), said)
                self.assertIn(said, cardlib.measurement_tables(data)[0])
        self.assertEqual(cardlib.generality({"generality": {"status": "unmeasured", "reason": "no baseline"}}),
                         "not measured: no baseline")

    def test_a_result_from_before_the_paired_gate_has_no_row(self):
        data = result("pass", "+3.9%")
        del data["generality"]
        self.assertNotIn("generality", cardlib.measurement_tables(data)[0])


if __name__ == "__main__":
    unittest.main()
