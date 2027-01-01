"""The engine's start on cards: crit Eval's result `start` (seconds, cold or warm, phases, plugins), else its load time.

    python -B -m unittest discover -s tools
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card as cardlib  # noqa: E402


def rows(data):
    table = cardlib.measurement_tables(data)[0]
    return dict(line.strip("| ").split(" | ") for line in table.splitlines()[2:])


class StartRowTests(unittest.TestCase):
    def test_a_result_with_a_start_shows_it_with_its_longest_phases_and_plugins(self):
        start = {"seconds": 41.04, "source": "opened", "cold": False,
                 "phases": {"plugins": 31.0, "open": 4.0, "warm": 6.0, "setup": .01},
                 "plugins": {"model-template": 22.0, "grouped-experts": 6.0, "token-sampling": 2.0}}
        found = rows({"load_ms": 41_040, "start": start})
        self.assertEqual(found["Engine start"], "41.0 s, warm (plugins 31.0 s, warm 6.0 s, model-template 22.0 s, "
                                                "grouped-experts 6.0 s)")
        self.assertNotIn("Load time", found)
        cold = rows({"start": {**start, "seconds": 240.0, "cold": True, "phases": None, "plugins": None}})
        self.assertEqual(cold["Engine start"], "240.0 s, cold (built its kernels or plugin files)")
        unknown = rows({"start": {"seconds": 3.0, "cold": None}})
        self.assertEqual(unknown["Engine start"], "3.0 s")

    def test_a_result_from_before_eval_recorded_the_start_shows_its_load_time(self):
        self.assertEqual(rows({"load_ms": 33_300})["Load time"], "33.3 s")


if __name__ == "__main__":
    unittest.main()
