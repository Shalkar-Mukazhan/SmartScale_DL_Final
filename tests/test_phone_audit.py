"""Phase 10: photo audit, provisional review and series_id support (no model is run)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.testset import validate_manifest
from src.utils import ROOT, sha256_file
from tests.fixtures import make_test_set

sys.path.insert(0, str(ROOT / "scripts"))
import audit_phone_photos as audit                       # noqa: E402
import review_phone_photos as review                      # noqa: E402


def jpeg(path: Path, seed: int, size=(40, 30), orientation: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    img.save(path, exif=exif)


class TestSeries(unittest.TestCase):
    """Repeated matched series of one physical object; object_id keeps its meaning."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.m = make_test_set(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def problems(self, m):
        return " | ".join(validate_manifest(m, self.root, known_hashes=set()))

    def two_series(self):
        """apple_02's photos become a second series of apple_01: one apple, two setups."""
        m = self.m.copy()
        m["series_id"] = m.object_id + "_s01"
        sel = m.object_id == "apple_02"
        m.loc[sel, "object_id"] = "apple_01"
        m.loc[sel, "series_id"] = "apple_01_s02"
        return m

    def test_two_complete_series_of_one_object_pass(self):
        m = self.two_series()
        self.assertEqual(self.problems(m), "")
        self.assertEqual(m[m.true_label == "apple"].object_id.nunique(), 9)   # objects, not series

    def test_incomplete_series_is_reported(self):
        m = self.two_series()
        m = m.drop(m[(m.series_id == "apple_01_s02") & (m.condition == "D")].index)
        self.assertIn("series apple_01_s02 lacks condition(s) ['D']", self.problems(m))

    def test_series_must_belong_to_its_object(self):
        m = self.two_series()
        m.loc[m.object_id == "banana_01", "series_id"] = "apple_01_s03"
        self.assertIn("series_id 'apple_01_s03' must look like banana_01_s01", self.problems(m))

    def test_extra_unmatched_photos_allowed_and_only_complete_series_are_matched(self):
        from src.testset import matched_series_mask, object_grouping_valid
        m = self.two_series()
        m.loc[m.series_id == "apple_01_s02", "series_id"] = ""          # extra photos of apple_01
        self.assertEqual(self.problems(m), "")
        self.assertEqual(int(matched_series_mask(m).sum()), 196)          # 49 objects x 4
        self.assertTrue(object_grouping_valid(m))

    def test_unknown_object_identity_is_allowed_but_disables_object_bootstrap(self):
        from src.testset import object_grouping_valid
        m = self.m.copy()
        m.loc[m.true_label == "banana", "object_id"] = "unknown"
        self.assertEqual(self.problems(m), "")
        self.assertFalse(object_grouping_valid(m))
        m["series_id"] = ""
        m.loc[m.image_id == "banana_01_low_none", "series_id"] = "banana_01_s01"
        self.assertIn("series_id needs a known object_id", self.problems(m))

    def test_unbalanced_conditions_and_unknown_metadata_allowed(self):
        m = self.m.copy()
        m = m.drop(m[(m.object_id == "apple_01") & (m.condition == "A")].index)
        extra = m.iloc[[0]].copy()
        m.loc[m.index[1], ["lighting", "packaging"]] = ["unknown", "other"]
        self.assertNotIn("lacks condition", self.problems(m))
        self.assertNotIn("invalid lighting", self.problems(m))

    def test_required_confirmation_and_composition(self):
        m = self.m.copy()
        m.loc[0, "human_confirmed"] = "false"
        m.loc[1, "composition"] = "mixed"
        text = self.problems(m)
        self.assertIn("invalid human_confirmed", text)
        self.assertIn("invalid composition", text)


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        src = self.root / "test"
        jpeg(src / "IMG_0001.JPG", 1, orientation=6)                  # rotated 90 degrees by EXIF
        jpeg(src / "IMG_0002.JPG", 2)
        shutil.copy(src / "IMG_0002.JPG", src / "IMG_0003.JPG")        # exact duplicate bytes
        (src / ".DS_Store").write_bytes(b"x")
        self.before = {p.name: sha256_file(p) for p in src.iterdir()}
        self.inv = audit.build_inventory(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ids_orientation_duplicates(self):
        inv = self.inv.set_index("source_id")
        self.assertEqual(sorted(inv.index), ["P0001", "P0002", "P0003"])     # .DS_Store ignored
        self.assertEqual((inv.loc["P0001", "width"], inv.loc["P0001", "height"]), (30, 40))
        self.assertEqual(inv.loc["P0003", "exact_duplicate_of"], "P0002")
        self.assertTrue((self.root / "data/private/audit/thumbs/P0001.jpg").exists())

    def test_originals_unchanged_and_verify(self):
        after = {p.name: sha256_file(p) for p in (self.root / "test").iterdir()}
        self.assertEqual(after, self.before)
        out = self.root / "data/private/audit"
        self.inv.to_csv(out / "original_inventory.csv", index=False)
        self.assertEqual(audit.verify_originals(self.root), [])
        jpeg(self.root / "test/IMG_0002.JPG", 9)
        self.assertIn("P0002: CHANGED", audit.verify_originals(self.root))

    def test_image_id_is_stable(self):
        self.assertEqual(audit.image_id("IMG_5740.HEIC"), "P5740")
        self.assertEqual(audit.image_id("IMG_5740.heic"), audit.image_id("IMG_5740.HEIC"))


@unittest.skipUnless(any((ROOT / "test").glob("*.HEIC")), "author's originals not present")
class TestRealHeic(unittest.TestCase):
    def test_decode_one_original_read_only(self):
        p = sorted((ROOT / "test").glob("*.HEIC"))[0]
        h = sha256_file(p)
        with Image.open(p) as im:
            facts = audit.exif_facts(im)
            self.assertGreater(min(im.size), 1000)
        self.assertIn("has_gps", facts)
        self.assertEqual(sha256_file(p), h)


class TestReview(unittest.TestCase):
    def row(self, **kw):
        base = dict(ai_suggested_label="apple", ai_flags="", ai_review_confidence="high",
                    ai_suggested_packaging="none", ai_suggested_lighting="normal")
        base.update(kw)
        return pd.Series(base)

    def test_primary_and_stress_are_separated(self):
        self.assertEqual(review.proposed_dataset(self.row()), "primary_candidate")
        # revised design: several instances of one class are primary (composition metadata)
        self.assertEqual(review.proposed_dataset(self.row(ai_suggested_label="multiple_same_class")),
                         "primary_candidate")
        self.assertEqual(review.proposed_dataset(self.row(ai_suggested_label="mixed_products")),
                         "stress_mixed_products")
        self.assertEqual(review.proposed_dataset(self.row(ai_flags="private_document")), "review_required")
        self.assertEqual(review.proposed_dataset(self.row(ai_flags="bitten")), "review_required")
        self.assertEqual(review.proposed_dataset(self.row(ai_suggested_lighting="uncertain")),
                         "primary_candidate")

    def test_import_keeps_provisional_and_human_apart(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            out = root / "data/private/audit"
            out.mkdir(parents=True)
            pd.DataFrame({"source_id": ["P1", "P2"]}).to_csv(out / "original_inventory.csv", index=False)
            dec = pd.DataFrame({"source_id": ["P1", "P2"], "human_label": ["apple", ""],
                                "human_lighting": ["low", ""], "human_packaging": ["none", ""],
                                "human_object_id": ["apple_01", ""], "human_series_id": ["apple_01_s01", ""],
                                "human_dataset": ["primary", ""], "human_reshoot": ["false", "false"],
                                "human_notes": ["[composition=one]", ""], "human_confirmed": ["true", "false"],
                                "human_confirmed_at": ["2026-12-20T10:00:00Z", ""]})
            f = root / "export.csv"
            dec.to_csv(f, index=False)
            got = review.import_decisions(f, root)
            self.assertEqual(got.human_confirmed.tolist(), [True, False])
            saved = pd.read_csv(out / "human_confirmation.csv")
            self.assertFalse(any(c.startswith("ai_") for c in saved.columns))
            dec.loc[1, "human_confirmed"] = "true"                       # confirmed without label
            dec.to_csv(f, index=False)
            with self.assertRaises(ValueError):
                review.import_decisions(f, root)


class TestPrivateDirectoryIgnored(unittest.TestCase):
    def test_gitignore_hides_originals_but_not_tests(self):
        if shutil.which("git") is None:
            self.skipTest("git not available")
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            shutil.copy(ROOT / ".gitignore", r / ".gitignore")
            subprocess.run(["git", "init", "-q", str(r)], check=True)
            paths = {"test/IMG_1.HEIC": True, "data/private/audit/review.html": True,
                     "tests/test_x.py": False, "data/test_public/test_manifest.csv": False}
            for p, ignored in paths.items():
                (r / p).parent.mkdir(parents=True, exist_ok=True)
                (r / p).write_text("x")
                rc = subprocess.run(["git", "-C", str(r), "check-ignore", "-q", p]).returncode
                self.assertEqual(rc == 0, ignored, p)


if __name__ == "__main__":
    unittest.main()


class TestReviewV2(unittest.TestCase):
    """review_v2.html export format -> human_confirmation.csv -> public export."""

    FIELDS = ["human_label", "human_lighting", "human_packaging", "human_object_id", "human_series_id",
              "human_dataset", "human_reshoot", "human_notes", "human_confirmed", "human_confirmed_at"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "data/private/audit"
        self.out.mkdir(parents=True)
        ids = [f"P{i:04d}" for i in range(1, 7)]
        for k, i in enumerate(ids):
            jpeg(self.root / "test" / f"IMG_{i[1:]}.JPG", 10 + k, size=(64, 48))
        inv = audit.build_inventory(self.root)
        inv.to_csv(self.out / "original_inventory.csv", index=False)
        pd.DataFrame({"source_id": ids, "ai_flags": ["", "", "", "", "", "private_document"],
                      "ai_background": "light_table", "ai_angle": "top"}).to_csv(self.out / "visual_review.csv",
                                                                                index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def export_file(self, rows):
        f = self.root / "human_confirmation_v2.csv"
        pd.DataFrame(rows, columns=["source_id"] + self.FIELDS).to_csv(f, index=False)
        return f

    def v2_row(self, sid, label, kind="one", dataset="primary", light="", ok="true"):
        notes = f"[composition={kind}] note" if dataset == "primary" else "apple+tomato"
        return [sid, label, light, "none", "", "", dataset, "false", notes, ok, "2026-12-20T18:00:00Z"]

    def test_v2_import_parses_composition_and_unknown(self):
        f = self.export_file([self.v2_row("P0001", "apple", "one", light="low"),
                              self.v2_row("P0002", "apple", "group"),
                              self.v2_row("P0003", "mixed_products", dataset="mixed_products"),
                              ["P0004", "", "", "", "", "", "", "false", "", "false", ""]])
        d = review.import_decisions(f, self.root).set_index("source_id")
        self.assertEqual(d.loc["P0001", "human_composition"], "single_instance")
        self.assertEqual(d.loc["P0002", "human_composition"], "multiple_same_class")
        self.assertEqual(d.loc["P0002", "human_lighting"], "unknown")      # blank + confirmed
        self.assertEqual(d.loc["P0001", "human_notes"], "note")
        self.assertFalse(d.loc["P0004", "human_confirmed"])                # never confirmed for the author
        self.assertEqual(int(d.human_confirmed.sum()), 3)

    def test_v2_import_refuses_private_document_in_primary_and_missing_class(self):
        with self.assertRaises(ValueError):
            review.import_decisions(self.export_file([self.v2_row("P0006", "apple")]), self.root)
        with self.assertRaises(ValueError):
            review.import_decisions(self.export_file([self.v2_row("P0001", "")]), self.root)

    def test_export_strips_metadata_and_keeps_minimum(self):
        rows = [self.v2_row(f"P000{i}", "apple" if i < 3 else "banana", light="normal") for i in range(1, 6)]
        review.import_decisions(self.export_file(rows), self.root)
        from src.testset import TestSetError
        with self.assertRaises(TestSetError):                              # 5 < 200: refused
            review.export_public(self.root, min_images=200, known_hashes=set())
        m = review.export_public(self.root, min_images=5, known_hashes=set())
        self.assertEqual(len(m), 5)
        self.assertEqual(set(m.object_id), {"unknown"})
        self.assertEqual(set(m.composition), {"single_instance"})
        from prepare_phone_test import metadata_problems
        for p in m.file_path:
            self.assertEqual(metadata_problems(self.root / p), [])
        self.assertTrue((self.out / "public_mapping.csv").exists())
        self.assertFalse((self.root / "data/test_public/FREEZE.json").exists())
