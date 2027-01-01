"""derived_from on an exported card: the crit-hub engine a run started from, or that the route it was built onto came
from, and never a local path or a guess.

    python -B -m unittest discover -s tools
"""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HUB = Path(__file__).resolve().parents[1]
FIXTURES = HUB / "tools" / "fixtures" / "engines"
sys.path.insert(0, str(HUB / "tools"))
import card as cardlib  # noqa: E402
import check_engines  # noqa: E402
import export_engine  # noqa: E402

ENGINE = "crit-labs/mtp-adaptive-width"
PULLED = "d" * 40   # the commit the route was pulled at, older than the card's


class LineageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.hub = self.root / "hub"
        shutil.copytree(FIXTURES, self.hub / "engines")
        folder = self.hub / "engines" / ENGINE
        self.card, self.provenance = cardlib.load(folder), cardlib.load_lock(folder)["provenance"]
        self.sealed = {k: self.provenance[k] for k in ("run_id", "candidate_id")}

    def onto(self, origin, digest="a" * 64):
        """The spec of a run built onto a combined engine on this machine, whose base route has `origin`."""
        engine = self.root / "store" / "someone" / "combined"
        for number, (route, about) in enumerate({"other@BF16": {"kind": "candidate"}, "toy@NVFP4": origin}.items()):
            folder = engine / "routes" / str(number)
            folder.mkdir(parents=True)
            (folder / "route.json").write_text(json.dumps({"route": route, "digest": digest, "origin": about}),
                                               encoding="utf-8")
        return {"onto_engine": {"engine": str(engine), "name": "someone/combined", "folder": str(engine),
                                "base": {"route": "toy@NVFP4", "digest": "a" * 64}}}

    def pull(self, **changes):
        source = {"repository": self.card["source"]["repository"], "revision": PULLED,
                  "path": self.card["source"]["path"], "route": "engine"}
        return {"kind": "pull", "source": source, "provenance": self.provenance,
                "taken_from": {"engine": "someone/elsewhere", "route": "toy@NVFP4"}} | changes

    def assert_parent(self, spec, revision):
        derived, unknown = export_engine.lineage(spec, self.hub)
        self.assertIsNone(unknown)
        self.assertEqual(derived, {"engine": ENGINE, "source": {
            "repository": self.card["source"]["repository"], "revision": revision, "path": self.card["source"]["path"]}})
        self.assertEqual(check_engines.check_lineage({"derived_from": derived}), [])

    def assert_unknown(self, spec):
        derived, unknown = export_engine.lineage(spec, self.hub)
        self.assertIsNone(derived)
        self.assertIn("fill in derived_from", unknown)
        self.assertNotIn(str(self.root), unknown)
        self.assertNotIn("someone", unknown)

    def test_a_run_started_from_an_engine_names_it(self):
        source = {"repository": "https://github.com/crit-labs/crit-engines", "revision": PULLED, "path": None}
        self.assertEqual(export_engine.lineage({"origin_engine": {"engine": ENGINE, "source": source}}, self.hub),
                         ({"engine": ENGINE, "source": {k: v for k, v in source.items() if v}}, None))

    def test_a_run_from_scratch_has_no_parent_and_asks_for_none(self):
        self.assertEqual(export_engine.lineage({}, self.hub), (None, None))

    def test_a_pulled_route_gives_its_engine_at_the_commit_it_was_pulled_at(self):
        self.assert_parent(self.onto(self.pull()), PULLED)

    def test_a_pulled_route_without_provenance_is_known_by_its_source(self):
        origin = self.pull()
        del origin["provenance"]   # an install an older crit made and a later one converted
        self.assert_parent(self.onto(origin), PULLED)

    def test_a_route_of_a_run_published_since_gives_the_engine_it_became(self):
        self.assert_parent(self.onto({"kind": "candidate", **self.sealed}), self.card["source"]["revision"])

    def test_an_engine_crit_hub_does_not_have_is_left_to_the_contributor(self):
        for origin in ({"kind": "candidate", "run_id": "run-x", "candidate_id": "candidate-0001",
                        "derived_from": {"onto_engine": "/somewhere/else"}, "taken_from": {"engine": ENGINE}},
                       self.pull(provenance={}, source={"repository": "https://github.com/a/b", "path": "c",
                                                        "revision": PULLED}), {}):
            with self.subTest(origin=origin):
                self.assert_unknown(self.onto(origin))
                shutil.rmtree(self.root / "store")

    def test_a_route_that_moved_on_or_is_gone_is_left_to_the_contributor(self):
        spec = self.onto(self.pull(), digest="b" * 64)
        self.assert_unknown(spec)
        shutil.rmtree(self.root / "store")
        self.assert_unknown(spec)


if __name__ == "__main__":
    unittest.main()
