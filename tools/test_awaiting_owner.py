"""The engines that wait for their owner's approval of the new rendering: accepted only as published, never edited.

    python -B -m unittest tools.test_awaiting_owner
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_engines  # noqa: E402

ENGINES = Path(__file__).resolve().parent.parent / "engines"


class AwaitingOwner(unittest.TestCase):
    def test_published_files_pass_and_edited_ones_do_not(self):
        for name in check_engines.AWAITING_OWNER:
            self.assertEqual(check_engines.check(ENGINES / name), [], name)
            for file, old, new in (("README.md", "tok/s", "tok/s "), ("card.yaml", "greedy_decode_tok_s: ", "greedy_decode_tok_s: 1")):
                with tempfile.TemporaryDirectory() as tmp:
                    folder = Path(shutil.copytree(ENGINES / name, Path(tmp) / name))
                    path = folder / file
                    path.write_text(path.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
                    self.assertTrue(check_engines.check(folder), f"{name} {file}")

    def test_another_engine_is_never_excepted(self):
        for card in ENGINES.glob("*/*/card.yaml"):
            if f"{card.parent.parent.name}/{card.parent.name}" not in check_engines.AWAITING_OWNER:
                self.assertFalse(check_engines.awaits_owner(card.parent))


if __name__ == "__main__":
    unittest.main()
