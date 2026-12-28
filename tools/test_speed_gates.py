"""Which failed gates of a crit Eval result keep it off crit-hub: every one but the speed gates, whose verdicts stay in
the result file, and on the closed track every one.

    python -B -m unittest discover -s tools
"""
import hashlib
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
SLOWER = {"context": 49152, "slower": {"code": ["ttft"]}, "unmeasured": [], "passed": False}


class SpeedGateTests(unittest.TestCase):
    def checked(self, failed, lower=SLOWER, track="open"):
        """The check of a fixture engine whose result file failed the gates `failed`, its card rendered on `track`."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        folder = root / "engines" / "crit-labs" / NAME
        shutil.copytree(FIXTURES / NAME, folder)
        card, lock = cardlib.load(folder), cardlib.load_lock(folder)
        evidence = card["results"][0]["evidence"][0]
        path = folder / evidence["file"]
        data = json.loads(path.read_text(encoding="utf-8"))
        gates = [g for g in data["status"]["gates"] if g["name"] not in failed]
        data["status"]["gates"] = gates + [{"name": name, "state": "fail", "detail": "planted"} for name in failed]
        data.setdefault("context", {})["lower"] = lower
        path.write_text(json.dumps(data), encoding="utf-8")
        evidence["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        card["results"][0]["track"] = track
        cardlib.write(folder, card, lock)
        cardlib.main([folder], False)
        return check_engines.check(folder)

    def test_a_failed_speed_gate_refuses_nothing_on_the_open_track(self):
        for failed in (["lower_context"], ["generality"], ["lower_context", "generality"]):
            with self.subTest(failed=failed):
                self.assertEqual(self.checked(failed), [])

    def test_every_other_failed_gate_refuses_the_result(self):
        for name in ("coverage", "repeatable", "request_history", "prompt_cache", "quality", "sampling", "capacity",
                     "retrieval", "concurrency", "host_quiet", "exactness", "speculative_match", "a_gate_added_later"):
            with self.subTest(name=name):
                problems = "\n".join(self.checked([name, "generality"]))
                self.assertIn(f"failed gate(s) {name}", problems)
                self.assertNotIn("generality", problems)

    def test_a_lower_context_that_failed_for_more_than_speed_refuses_it(self):
        for lower in ({"context": 49152, "error": "out of memory"}, {**SLOWER, "unmeasured": ["chat"]},
                      {**SLOWER, "close": {"returned": False}}, {}):
            with self.subTest(lower=lower):
                self.assertIn("failed gate(s) lower_context", "\n".join(self.checked(["lower_context"], lower)))

    def test_a_closed_result_failed_no_gate(self):
        problems = "\n".join(self.checked(["generality"], track="closed"))
        self.assertIn("failed gate(s) generality: a closed result passed every gate it measured", problems)
        result = {"track": {"closed": {"qualifies": True}}, "status": {"gates": [{"name": "generality", "state": "pass"}]}}
        self.assertEqual(export_engine.track([result]), "closed")
        result["status"]["gates"][0]["state"] = "fail"
        self.assertEqual(export_engine.track([result]), "open")


if __name__ == "__main__":
    unittest.main()
