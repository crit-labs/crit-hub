"""Routes on cards: a crit engine is one checkpoint's, card.lock.json may publish its one route, the check holds it to its
shape, and the exporter writes the route digest crit pull checks, by crit's algorithm (crit.engine.routes).

    python -B -m unittest discover -s tools
"""
import copy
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
# crit.engine.routes.package_digest of the package package() writes, computed by crit: the exporter must agree.
CRIT_DIGEST = "6f52747568a69621f266aa6affa5a6151b67eaff6dd01a749656c1902cbb953f"


class RouteDigestTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)

    def package(self):
        folder = self.root / "engine"
        (folder / "plugins" / "toy").mkdir(parents=True)
        (folder / "configuration.json").write_bytes(b'{"batch": 1, "plugins": {"model": {"id": "toy"}}}\n')
        (folder / "plugins" / "toy" / "plugin.json").write_bytes(b'{"id": "toy"}\n')
        (folder / "plugins" / "toy" / "model.py").write_bytes("# \u00fcn\u00efcode\n".encode())
        (folder / "manifest.json").write_bytes(b'{"ignored": true}\n')
        return folder

    def test_the_exporters_route_digest_is_crits(self):
        folder = self.package()
        self.assertEqual(export_engine.route_digest(folder), CRIT_DIGEST)
        (folder / "manifest.json").write_text("{}", encoding="utf-8")
        self.assertEqual(export_engine.route_digest(folder), CRIT_DIGEST, "the package's own manifest is not pinned")
        (folder / "plugins" / "toy" / "model.py").write_text("changed", encoding="utf-8")
        self.assertNotEqual(export_engine.route_digest(folder), CRIT_DIGEST)

    def test_bytecode_is_refused(self):
        folder = self.package()
        (folder / "plugins" / "toy" / "__pycache__").mkdir()
        (folder / "plugins" / "toy" / "__pycache__" / "model.pyc").write_bytes(b"\0")
        with self.assertRaisesRegex(ValueError, "bytecode"):
            export_engine.route_digest(folder)


class LockRouteTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.folder = self.root / "engines" / "crit-labs" / NAME
        shutil.copytree(FIXTURES / NAME, self.folder)
        self.card, self.lock = cardlib.load(self.folder), cardlib.load_lock(self.folder)
        self.model = next(iter(self.lock["checkpoints"]))

    def with_routes(self, routes):
        lock = copy.deepcopy(self.lock) | {"routes": routes}
        return check_engines.check_lock(self.card, lock)

    def route(self, **changes):
        return {"path": "engine", "source_digest": "a" * 64, "provenance": self.lock["provenance"]} | changes

    def test_an_engines_one_route_passes(self):
        self.assertEqual(check_engines.check_lock(self.card, self.lock), [], "a lock without routes still passes")
        self.assertEqual(self.with_routes({self.model: self.route()}), [])
        cardlib.write(self.folder, self.card, self.lock | {"routes": {self.model: self.route()}})
        self.assertEqual(check_engines.check(self.folder), [])

    def test_a_malformed_route_is_refused_naming_the_field(self):
        cases = [
            ({"other@BF16": self.route()}, "checkpoints lists no files of other@BF16"),
            ({self.model: self.route(path="../engine")}, "path is the route's package folder"),
            ({self.model: self.route(source_digest="nope")}, "source_digest is the route digest"),
            ({self.model: self.route(provenance={})}, "provenance needs the sealed run_id"),
            ({self.model: {"path": "engine"}}, r"is \{path, source_digest, provenance\}"),
            ({}, r"routes is \{<model>"),
            ({self.model: self.route(), f"{self.model}:exact": self.route()}, "a crit engine's one route"),
            ({f"{self.model}:exact": self.route()}, "checkpoints lists no files of .*:exact"),
        ]
        for routes, message in cases:
            with self.subTest(message=message):
                self.assertRegex("\n".join(self.with_routes(routes)), message)

    def two_checkpoints(self, origin):
        """The card and its lock with a second checkpoint, which the engine supports."""
        other, pinned = "other@BF16", {"repository": "someone/other", "revision": "b" * 40}
        self.card = self.card | {"origin": origin, "supports": [{"gpus": ["rtx5090"], "models": [other]}],
                                 "checkpoints": self.card["checkpoints"] | {other: pinned}}
        self.lock["checkpoints"][other] = pinned | {"files": [{"path": "a", "bytes": 1, "sha256": "c" * 64}]}
        return check_engines.check_checkpoints(self.card, self.lock) + check_engines.check_lock(self.card, self.lock)

    def test_a_crit_engine_is_one_checkpoints(self):
        found = self.two_checkpoints("crit")
        self.assertRegex(found[0], "card.yaml checkpoints lists 2: a crit engine is one checkpoint's")
        self.assertRegex(found[1], "card.lock.json checkpoints lists 2")
        self.assertEqual(len(found), 2)

    def test_an_external_engine_may_run_several(self):
        self.assertEqual(self.two_checkpoints("external"), [])

    def test_a_result_on_another_gpu_keeps_the_one_checkpoint(self):
        self.card["results"].append(copy.deepcopy(self.card["results"][0]) | {"gpu": "rtx4090"})
        self.assertEqual(check_engines.check_checkpoints(self.card, self.lock), [])

    def test_an_external_engine_has_no_routes(self):
        self.card = self.card | {"origin": "external"}
        self.assertRegex("\n".join(self.with_routes({self.model: self.route()})), "an external engine has none")


if __name__ == "__main__":
    unittest.main()
