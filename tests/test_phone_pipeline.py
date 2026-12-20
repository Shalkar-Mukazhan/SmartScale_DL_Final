"""Phase 10.2: the complete smartphone pipeline on SYNTHETIC photos only.

review_v2 export CSV -> import -> anonymized export -> validate -> freeze -> git commit ->
preflight (network mocked). Covers unknown lighting, packaging=other, unknown object ids,
same-class groups and mixed photos. The real data/test_public is never touched.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preflight import check_test_freeze
from src.testset import freeze_test_set, read_manifest, summarize, validate_manifest
from src.utils import CLASS_NAMES, ROOT
from tests.fixtures import git
from tests.test_phone_audit import jpeg

sys.path.insert(0, str(ROOT / "scripts"))
import audit_phone_photos as audit                      # noqa: E402
import review_phone_photos as review                     # noqa: E402

FIELDS = ["human_label", "human_lighting", "human_packaging", "human_object_id", "human_series_id",
          "human_dataset", "human_reshoot", "human_notes", "human_confirmed", "human_confirmed_at"]
N_PRIMARY = 205


class TestFullPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        n = N_PRIMARY + 4                       # + 2 mixed, 1 private document, 1 unconfirmed
        for k in range(n):
            jpeg(root / "test" / f"IMG_{k + 1:04d}.JPG", 1000 + k, size=(48, 36), orientation=6 if k % 7 == 0 else None)
        out = root / "data/private/audit"
        audit.build_inventory(root).to_csv(out / "original_inventory.csv", index=False)
        ids = [f"P{k + 1:04d}" for k in range(n)]
        flags = [""] * n
        flags[N_PRIMARY + 2] = "private_document"
        pd.DataFrame({"source_id": ids, "ai_flags": flags, "ai_background": "light_table",
                      "ai_angle": ""}).to_csv(out / "visual_review.csv", index=False)
        rows = []
        for k, sid in enumerate(ids[:N_PRIMARY]):
            label = CLASS_NAMES[k % 5]
            light = ["normal", "low", ""][k % 3]                       # '' = unknown lighting
            pack = ["none", "transparent", "other"][k % 3]
            kind = "group" if k % 4 == 0 else "one"
            obj = f"{label}_01" if k < 5 else ""                      # mostly unknown identities
            rows.append([sid, label, light, pack, obj, "", "primary", "false", f"[composition={kind}] ",
                         "true", "2026-12-20T20:00:00Z"])
        rows.append([ids[N_PRIMARY], "mixed_products", "normal", "transparent", "", "", "mixed_products", "false",
                     "яблоко + помидор", "true", "2026-12-20T20:00:00Z"])
        rows.append([ids[N_PRIMARY + 1], "mixed_products", "low", "none", "", "", "mixed_products", "false",
                     "banana, cucumber and tomato", "true", "2026-12-20T20:00:00Z"])
        rows.append([ids[N_PRIMARY + 2], "uncertain", "", "", "", "", "exclude", "false", "", "true", ""])
        rows.append([ids[N_PRIMARY + 3], "", "", "", "", "", "", "false", "", "false", ""])
        f = root / "human_confirmation_v2.csv"
        pd.DataFrame(rows, columns=["source_id"] + FIELDS).to_csv(f, index=False)
        cls.decisions = review.import_decisions(f, root)
        cls.manifest = review.export_public(root, min_images=200, known_hashes=set())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_import(self):
        d = self.decisions
        self.assertEqual(int(d.human_confirmed.sum()), N_PRIMARY + 3)       # the author's ticks only
        self.assertIn("unknown", set(d.human_lighting))

    def test_2_export_schema_and_privacy(self):
        m = read_manifest(self.root / "data/test_public/test_manifest.csv")
        self.assertEqual(len(m), N_PRIMARY)
        self.assertEqual(set(m.lighting), {"normal", "low", "unknown"})
        self.assertIn("other", set(m.packaging))
        self.assertEqual(set(m.composition), {"single_instance", "multiple_same_class"})
        self.assertIn("unknown", set(m.object_id))
        self.assertEqual(set(m.angle), {"unknown"})
        self.assertNotIn("IMG_", (self.root / "data/test_public/test_manifest.csv").read_text())
        stress = pd.read_csv(self.root / "data/stress_test/stress_manifest.csv")
        self.assertEqual(stress.true_labels.tolist(), ["apple;tomato", "banana;cucumber;tomato"])
        self.assertEqual(validate_manifest(m, self.root, known_hashes=set()), [])

    def test_3_freeze_git_preflight(self):
        freeze = freeze_test_set(self.root, known_hashes=set())
        json.dumps(freeze)                                                  # serialisable
        self.assertEqual(freeze["n_images"], N_PRIMARY)
        self.assertEqual(summarize(read_manifest(self.root / "data/test_public/test_manifest.csv"))
                         ["images_in_matched_series"], 0)
        r = self.root
        git(r, "init", "-q")
        git(r, "remote", "add", "origin", "https://github.com/someone/smartscale-ai.git")
        git(r, "add", "data/test_public")
        git(r, "commit", "-q", "-m", "freeze")
        sha = git(r, "rev-parse", "HEAD")
        (r / "configs").mkdir(exist_ok=True)
        (r / "configs/test_freeze.yaml").write_text(f'freeze_commit: "{sha}"\ngithub_repo: "someone/smartscale-ai"\n')
        summary = check_test_freeze(r, known_hashes=set(), public_check=lambda repo, c: (True, ""),
                                    heads_check=lambda root: ([sha], ""))
        self.assertEqual(summary["freeze_commit"], sha)


if __name__ == "__main__":
    unittest.main()


class TestMetadataCheck(unittest.TestCase):
    """Marker search is limited to the header; real metadata segments are still refused."""

    def test_header_only(self):
        import io
        sys.path.insert(0, str(ROOT / "scripts"))
        from prepare_phone_test import metadata_problems
        from PIL import Image
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (120, 30, 30)).save(buf, "JPEG")
            data = buf.getvalue()
            sos = data.find(b"\xff\xda")
            body = data[:sos + 100] + b"GPS" + data[sos + 103:]        # chance bytes in pixel data
            (t / "chance.jpg").write_bytes(body)
            self.assertNotIn("byte marker b'GPS' found", metadata_problems(t / "chance.jpg"))
            exif = Image.Exif()
            exif[0x8825] = {1: "N", 2: (43.0, 15.0, 0.0)}
            Image.new("RGB", (64, 64)).save(t / "gps.jpg", "JPEG", exif=exif)
            Image.new("RGB", (64, 64)).save(t / "com.jpg", "JPEG", comment=b"hello")
            Image.new("RGB", (64, 64)).save(t / "icc.jpg", "JPEG", icc_profile=b"x" * 200)
            self.assertTrue(any("0xE1" in p for p in metadata_problems(t / "gps.jpg")))
            self.assertTrue(any("0xFE" in p for p in metadata_problems(t / "com.jpg")))
            self.assertTrue(any("0xE2" in p for p in metadata_problems(t / "icc.jpg")))
            (t / "tail.jpg").write_bytes(data + b"GPS secret")
            self.assertIn("data after end of image", metadata_problems(t / "tail.jpg"))
