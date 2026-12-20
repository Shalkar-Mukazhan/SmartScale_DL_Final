"""SOFTWARE TESTS ONLY on SYNTHETIC data in temporary folders:
business scenarios, calibration integration, the full report pipeline (freeze file ->
prediction files -> tables/figures/error gallery) and the iPhone photo export.
Nothing here is an experimental result; nothing is written to the real results/."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

import src.train as train
from src.business import (APPROVED, MISMATCH, REVIEW, build_scenarios, price_difference,
                          simulate_transactions, summarize, summarize_over_seeds, verify)
from src.calibration import expected_calibration_error, fit_temperature, softmax
from src.evaluate import build_prediction_frame, failure_gallery, report
from src.utils import CLASS_NAMES, ROOT, load_yaml
from tests.fixtures import make_test_set

sys.path.insert(0, str(ROOT / "scripts"))
import prepare_phone_test as phone                                      # noqa: E402

PRICES = {"price_per_kg": {"apple": 1.0, "banana": 0.8, "orange": 1.2, "tomato": 1.5, "cucumber": 1.1}}
P = PRICES["price_per_kg"]


class TestBusinessScenarios(unittest.TestCase):
    """The eight scenarios required in Phase 8.1 (prices are placeholders)."""

    def sim(self, true, selected, predicted, conf, threshold=0.8):
        df = pd.DataFrame({"true_label": [true], "selected_label": [selected],
                           "predicted_label": [predicted], "calibrated_confidence": [conf],
                           "threshold": [threshold], "weight_kg": [1.0]})
        return simulate_transactions(df, PRICES).iloc[0]

    def test_1_honest_correct_confident(self):
        r = self.sim("apple", "apple", "apple", 0.95)
        self.assertEqual(r.decision, APPROVED)
        self.assertEqual((r.simulated_underpayment, r.false_alarm), (0.0, False))

    def test_2_substitution_detected(self):
        r = self.sim("tomato", "banana", "tomato", 0.95)
        self.assertEqual(r.decision, MISMATCH)
        self.assertAlmostEqual(r.simulated_prevented_loss, P["tomato"] - P["banana"])
        self.assertEqual(r.simulated_underpayment, 0.0)

    def test_3_substitution_missed_by_model(self):
        r = self.sim("tomato", "banana", "banana", 0.95)                  # model fooled
        self.assertEqual(r.decision, APPROVED)
        self.assertAlmostEqual(r.simulated_underpayment, P["tomato"] - P["banana"])

    def test_4_low_confidence_goes_to_review(self):
        r = self.sim("tomato", "banana", "tomato", 0.40)
        self.assertEqual(r.decision, REVIEW)
        self.assertAlmostEqual(r.simulated_prevented_loss, P["tomato"] - P["banana"])  # assumption

    def test_5_honest_false_alarm(self):
        r = self.sim("apple", "apple", "orange", 0.95)
        self.assertEqual(r.decision, MISMATCH)
        self.assertTrue(r.false_alarm)

    def test_6_boundary_equal_threshold_is_accepted(self):
        self.assertEqual(verify("apple", "apple", 0.80, 0.80), APPROVED)
        self.assertEqual(verify("apple", "apple", np.nextafter(0.80, 0), 0.80), REVIEW)

    def test_7_invalid_inputs(self):
        with self.assertRaises(ValueError):
            verify("pineapple", "apple", 0.9, 0.8)
        with self.assertRaises(ValueError):
            price_difference("banana", "tomato", -1.0, P)
        with self.assertRaises(ValueError):
            price_difference("banana", "tomato", float("nan"), P)

    def test_8_nan_inf_confidence_goes_to_review(self):
        for c in [float("nan"), float("inf"), -0.1, 1.5, None]:
            self.assertEqual(verify("apple", "apple", c, 0.8), REVIEW, c)

    def test_seeds_not_added_as_purchases(self):
        pred = pd.concat([pd.DataFrame({"image_id": ["a", "b"], "experiment_id": "E2", "model": "m",
                                        "seed": s, "true_label": ["apple", "banana"],
                                        "predicted_label": ["apple", "banana"],
                                        "calibrated_confidence": [0.9, 0.9], "threshold": 0.8})
                          for s in (1, 2, 3)])
        per_seed = summarize(simulate_transactions(build_scenarios(pred), PRICES),
                             ["experiment_id", "model", "seed"])
        over = summarize_over_seeds(per_seed)
        honest = over[over.scenario == "honest"].iloc[0]
        self.assertEqual(honest.transactions_mean, 2)                  # 2 photos, not 6
        self.assertEqual(honest.n_seeds, 3)


class TestCalibrationIntegration(unittest.TestCase):
    def test_overconfident_model_gets_better_and_argmax_kept(self):
        rng = np.random.default_rng(0)                                  # SYNTHETIC logits
        labels = rng.integers(0, 5, 2000)
        logits = rng.normal(size=(2000, 5))
        logits[np.arange(2000), labels] += 1.0
        logits *= 4.0                                                   # overconfident
        t = fit_temperature(logits[:1000], labels[:1000])               # "validation" half
        self.assertGreater(t, 1.5)
        after = softmax(logits[1000:], t)
        self.assertTrue((after.argmax(1) == logits[1000:].argmax(1)).all())
        self.assertLess(expected_calibration_error(after, labels[1000:]),
                        expected_calibration_error(softmax(logits[1000:]), labels[1000:]))


def revise(manifest: pd.DataFrame) -> pd.DataFrame:
    """Revised design (2026-12-20): unknown objects/lighting, groups, matched series only for apples."""
    m = manifest.copy()
    m.loc[m.true_label == "banana", "object_id"] = "unknown"
    m.loc[m.index % 9 == 0, "lighting"] = "unknown"
    m.loc[m.index % 9 == 0, "condition"] = "unknown"
    m["composition"] = np.where(m.index % 4 == 0, "multiple_same_class", "single_instance")
    m["series_id"] = np.where((m.true_label == "apple") & (m.lighting != "unknown"), m.object_id + "_s01", "")
    return m


def synthetic_evaluation(root: Path, runs_dir: Path, accuracy=(0.55, 0.75), revised: bool = False) -> dict:
    """Freeze file + val/test prediction files for E1/E2 x 2 seeds, random but realistic."""
    manifest = make_test_set(root)
    cols = ["image_id", "object_id", "lighting", "packaging", "background", "angle", "condition"]
    if revised:
        manifest = revise(manifest)
        cols += ["composition", "series_id"]
    meta = manifest[cols]
    y_test = manifest.true_label.map(CLASS_NAMES.index).to_numpy()
    y_val = np.repeat(np.arange(5), 20)
    val_ids = [f"val{i:03d}" for i in range(100)]
    freeze = {"class_names": CLASS_NAMES, "runs": {}}
    for exp, acc in zip(["E1", "E2"], accuracy):
        for seed in (42, 123):
            rng = np.random.default_rng(seed + len(exp) + int(acc * 100))
            run_id = f"{exp}_m_seed{seed}"

            def logits_for(y):
                good = rng.random(len(y)) < acc
                target = np.where(good, y, (y + rng.integers(1, 5, len(y))) % 5)
                lo = rng.normal(size=(len(y), 5))
                lo[np.arange(len(y)), target] += 3.0
                return lo
            t, thr = 1.3, 0.6
            freeze["runs"][run_id] = {"experiment_id": exp, "model": "m", "seed": seed,
                                      "temperature": t, "threshold": thr}
            out = root / "results" / "predictions"
            out.mkdir(parents=True, exist_ok=True)
            build_prediction_frame(val_ids, y_val, logits_for(y_val), t, thr, exp, "m", seed) \
                .to_csv(out / f"val_{run_id}.csv", index=False)
            build_prediction_frame(manifest.image_id, y_test, logits_for(y_test), t, thr, exp, "m", seed,
                                   meta=meta).to_csv(out / f"test_{run_id}.csv", index=False)
            (runs_dir / run_id).mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [1.5, 1.0, 0.8], "val_loss": [1.4, 1.1, 1.2],
                          "train_accuracy": [0.4, 0.6, 0.7], "val_accuracy": [0.4, 0.55, 0.5],
                          "val_macro_f1": [0.35, 0.5, 0.45]}).to_csv(runs_dir / run_id / "history.csv",
                                                                       index=False)
    (root / "results" / "frozen").mkdir(parents=True)
    (root / "results/frozen/evaluation_freeze.json").write_text(json.dumps(freeze))
    return freeze


class TestReportPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(train, "RUNS_DIR", self.root / "runs")
        self.patch.start()
        synthetic_evaluation(self.root, self.root / "runs")
        self.real_results = sorted(p.name for p in (ROOT / "results").rglob("*"))

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_full_report_on_synthetic_predictions(self):
        out = report(load_yaml("configs/evaluation.yaml"), root=self.root, n_iter=40)
        tables = self.root / "results/tables/evaluation"
        figures = self.root / "results/figures/evaluation"
        for name in ["validation_metrics_per_run.csv", "test_metrics_mean_std.csv", "validation_vs_test.csv",
                     "bootstrap_results.csv", "test_conditions_mean_std.csv",
                     "test_condition_effects_object_bootstrap.csv", "test_calibration_bins_E2.csv",
                     "test_confusion_E1.csv", "business_SIMULATED_mean_std.csv",
                     "test_coverage_accuracy_curves.csv"]:
            self.assertTrue((tables / name).exists(), name)
        for name in ["test_confusion_E2.png", "test_reliability_E1.png", "test_confidence_E2.png",
                     "test_selective.png", "test_conditions_macro_f1.png", "training_curves_E1.png"]:
            self.assertTrue((figures / name).exists(), name)
        per_run = pd.read_csv(tables / "test_metrics_per_run.csv")
        self.assertFalse(any("selective_selective" in c for c in per_run.columns))
        self.assertTrue((per_run.calibration_changed_predictions == 0).all())
        boot = pd.read_csv(tables / "bootstrap_results.csv")
        self.assertTrue({"observed_pp", "ci_low_pp", "ci_high_pp"} <= set(boot.columns))
        self.assertGreater(boot.observed_pp[0], 0)                      # E2 synthetic is better
        cond = pd.read_csv(tables / "test_conditions_mean_std.csv")
        self.assertEqual(sorted(cond.condition.unique()), ["A", "B", "C", "D"])
        self.assertTrue((cond.n_objects_mean == 50).all())
        # failure gallery: unique photos, not repeated seeds
        unique = pd.read_csv(self.root / "results/error_gallery/unique_errors.csv", dtype={"image_id": str})
        self.assertFalse(unique.image_id.duplicated().any())
        self.assertGreaterEqual(out["n_unique_errors"], 12)
        tpl = pd.read_csv(self.root / "results/error_gallery/error_interpretation_template.csv")
        self.assertIn("human_category", tpl.columns)
        # nothing written into the project's real results folder
        self.assertEqual(sorted(p.name for p in (ROOT / "results").rglob("*")), self.real_results)

    def test_report_with_revised_design(self):
        import shutil
        shutil.rmtree(self.root / "results")
        shutil.rmtree(self.root / "data")
        synthetic_evaluation(self.root, self.root / "runs", revised=True)
        report(load_yaml("configs/evaluation.yaml"), root=self.root, n_iter=40)
        tables = self.root / "results/tables/evaluation"
        boot = pd.read_csv(tables / "bootstrap_results.csv")
        cluster = boot[boot.analysis.str.startswith("cluster")]
        self.assertIn("not performed", cluster.note.iloc[0])            # unknown banana identities
        self.assertFalse(boot.analysis.str.startswith("paired").sum() == 0)
        effects = pd.read_csv(tables / "test_condition_effects_object_bootstrap.csv")
        self.assertTrue((effects.n_objects <= 10).all())               # only matched apple series
        meta = pd.read_csv(tables / "test_metadata_breakdown_mean_std.csv")
        self.assertEqual(set(meta.column), {"lighting", "packaging", "composition"})
        self.assertIn("unknown", set(meta.group))
        self.assertTrue((self.root / "results/figures/evaluation/test_by_composition_accuracy.png").exists())

    def test_inconsistent_prediction_files_refused(self):
        pred = self.root / "results/predictions"
        (pred / "test_E2_m_seed123.csv").unlink()
        with self.assertRaises(SystemExit) as ctx:
            report(load_yaml("configs/evaluation.yaml"), root=self.root, n_iter=10)
        self.assertIn("missing prediction files", str(ctx.exception))

    def test_wrong_threshold_or_label_refused(self):
        f = self.root / "results/predictions/test_E1_m_seed42.csv"
        df = pd.read_csv(f, dtype={"image_id": str})
        df.loc[0, "true_label"] = "banana" if df.true_label[0] != "banana" else "apple"
        df["threshold"] = 0.9
        df.to_csv(f, index=False)
        with self.assertRaises(SystemExit) as ctx:
            report(load_yaml("configs/evaluation.yaml"), root=self.root, n_iter=10)
        text = str(ctx.exception)
        self.assertIn("temperature/threshold differ", text)
        self.assertIn("true_label and true_id disagree", text)

    def test_gallery_without_errors(self):
        p = pd.read_csv(self.root / "results/predictions/test_E1_m_seed42.csv", dtype={"image_id": str})
        p["predicted_id"] = p.true_id
        self.assertEqual(failure_gallery({"x": p}, self.root / "gallery", self.root), 0)


class TestPhoneExport(unittest.TestCase):
    """Synthetic 'iPhone' photos with EXIF orientation, camera model and GPS."""

    def make_photos(self, home: Path, n: int):
        home.mkdir(parents=True)
        rng = np.random.default_rng(1)
        for i in range(n):
            img = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
            exif = Image.Exif()
            exif[0x0112] = 6                                            # rotate 90 on display
            exif[0x010F], exif[0x0110] = "SyntheticMaker", "SyntheticPhone"
            exif[0x8825] = {1: "N", 2: (43.0, 15.0, 0.0)}               # fake GPS
            img.save(home / f"IMG_{i:04d}.JPG", exif=exif)

    def test_export_anonymises_and_protects_originals(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = phone.paths(root)
            self.make_photos(p["home"], 20)
            before = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in p["home"].iterdir()}
            plan = {c: 1 for c in CLASS_NAMES}
            phone.scan(root, plan)
            t = pd.read_csv(p["template"], dtype=str, keep_default_na=False)
            self.assertEqual(t.normal_no_bag[0], "IMG_0000.JPG")      # shooting order draft
            with self.assertRaises(Exception):                         # not confirmed yet
                phone.export(root, min_images=20, known_hashes=set())
            t["background"], t["angle"], t["human_confirmed"] = "table", "top", "yes"
            t.to_csv(p["template"], index=False)
            phone.scan(root, plan)                                     # must NOT overwrite confirmed
            self.assertEqual(pd.read_csv(p["template"], dtype=str).human_confirmed[0], "yes")
            m = phone.export(root, min_images=20, known_hashes=set())
            self.assertEqual(len(m), 20)
            first = root / m.file_path[0]
            self.assertEqual(first.name, "apple_01_normal_none.jpg")
            with Image.open(first) as im:
                self.assertEqual(im.size, (300, 400))                  # orientation applied
                self.assertEqual(dict(im.getexif()), {})               # no EXIF / GPS
                self.assertEqual(im.mode, "RGB")
            self.assertEqual(phone.metadata_problems(first), [])
            after = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in p["home"].iterdir()}
            self.assertEqual(before, after)                            # originals untouched
            with self.assertRaises(SystemExit):                        # no silent re-export
                phone.export(root, min_images=20, known_hashes=set())
            (p["test_dir"] / "FREEZE.json").write_text("{}")
            with self.assertRaises(SystemExit):                        # frozen: never again
                phone.export(root, replace_unfrozen=True, min_images=20, known_hashes=set())


if __name__ == "__main__":
    unittest.main()
