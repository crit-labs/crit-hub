"""The context on cards: a crit Eval result states only a context its result files served in full.

    python -B -m unittest discover -s tools
"""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HUB = Path(__file__).resolve().parents[1]
FIXTURES = HUB / "tools" / "fixtures" / "engines" / "crit-labs"
sys.path.insert(0, str(HUB / "tools"))
import card as cardlib  # noqa: E402
import check_engines  # noqa: E402
import export_engine  # noqa: E402

NAME = "mtp-adaptive-width"


class ServedContextTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.folder = self.root / "engines" / "crit-labs" / NAME
        shutil.copytree(FIXTURES / NAME, self.folder)
        self.file = self.folder / "evidence" / "crit-eval.json"
        self.data = json.loads(self.file.read_text(encoding="utf-8"))
        self.tokens = self.data["context"]["tokens"]

    def problems(self, claimed):
        """What the check finds with self.data as the evidence and `claimed` as the card's context."""
        self.file.write_text(json.dumps(self.data), encoding="utf-8")
        card, lock = cardlib.load(self.folder), cardlib.load_lock(self.folder)
        result = card["results"][0]
        result["stats"]["context_tokens"] = claimed
        result["evidence"][0]["sha256"] = export_engine.digest(self.file)
        cardlib.write(self.folder, card, lock)
        cardlib.main([self.folder], False)
        return check_engines.check(self.folder)

    def test_a_served_context_is_stated_and_passes(self):
        self.assertEqual(cardlib.served_context(self.data), self.tokens)
        self.assertEqual(export_engine.result_entry([self.data])["stats"]["context_tokens"], self.tokens)
        self.assertEqual(self.problems(self.tokens), [])

    def test_a_context_that_was_never_served_is_refused(self):
        points = self.data["context"]["points"]
        served = points.pop(str(self.tokens))
        for point in (None, {**served, "status": "skipped"}, {**served, "status": "failed"}):
            with self.subTest(status=point and point["status"]):
                if point:
                    points[str(self.tokens)] = point
                self.assertIsNone(export_engine.result_entry([self.data])["stats"]["context_tokens"])
                self.assertIn(f"context_tokens {self.tokens} is not the context its result files served",
                              "\n".join(self.problems(self.tokens)))
                self.assertEqual(self.problems(None), [])
                self.assertNotIn(f"| Context | {self.tokens:,} tokens |",
                                 (self.folder / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
