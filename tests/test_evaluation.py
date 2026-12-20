"""SOFTWARE TESTS ONLY - small artificial arrays; nothing here is a research result."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.bootstrap import (cluster_bootstrap_difference, domain_drop_bootstrap,
                           paired_bootstrap_difference, percentile_ci)
from src.business import (APPROVED, MISMATCH, REVIEW, build_scenarios, price_difference,
                          simulate_transactions, summarize, verify)
from src.calibration import (expected_calibration_error, fit_temperature, nll,
                             reliability_table, softmax)
from src.evaluate import aligned_predictions, build_prediction_frame, by_experiment, metrics_table
from src.metrics import classification_metrics, fast_macro_f1, mean_std_across_seeds
from src.preflight import PreflightError, check_test_freeze
from src.testset import TestSetError, validate_frozen_test_set
from src.selective import select_threshold, selective_metrics
from src.utils import CLASS_NAMES, sha256_file

RNG = np.random.default_rng(0)


class TestMetrics(unittest.TestCase):
    def test_fast_f1_matches_sklearn(self):
        for _ in range(50):
            y = RNG.integers(0, 5, 40)
            p = RNG.integers(0, 5, 40)
            ref = f1_score(y, p, labels=range(5), average="macro", zero_division=0)
            self.assertAlmostEqual(fast_macro_f1(y, p), ref, places=12)

    def test_fixed_label_space(self):
        m = classification_metrics([0, 0, 1], [0, 1, 1])     # classes 2-4 absent
        self.assertEqual(m["support_cucumber"], 0)
        self.assertAlmostEqual(m["accuracy"], 2 / 3)
        self.assertAlmostEqual(m["macro_f1"], (2 / 3 + 2 / 3) / 5)   # mean over all 5 classes

    def test_mean_std(self):
        df = pd.DataFrame({"model": ["a", "a", "a"], "seed": [1, 2, 3], "macro_f1": [0.5, 0.6, 0.7]})
        out = mean_std_across_seeds(df, ["model"])
        self.assertAlmostEqual(out.macro_f1_mean[0], 0.6)
        self.assertAlmostEqual(out.macro_f1_std[0], 0.1)
        self.assertEqual(out.n_seeds[0], 3)


class TestCalibration(unittest.TestCase):
    def test_softmax_and_argmax_invariance(self):
        z = RNG.normal(size=(20, 5)) * 3
        for t in [0.5, 1.0, 2.0]:
            p = softmax(z, t)
            self.assertTrue(np.allclose(p.sum(axis=1), 1))
            self.assertTrue(np.array_equal(p.argmax(1), z.argmax(1)))
        self.assertTrue(np.allclose(softmax(np.array([[1000.0, 0, 0, 0, 0]])).sum(), 1))  # stable

    def test_ece_perfect_and_empty_bins(self):
        # 10 samples at confidence 0.8 (bin 0.7-0.8), 8 correct -> perfectly calibrated
        probs = np.tile([0.8, 0.05, 0.05, 0.05, 0.05], (10, 1))
        labels = np.array([0] * 8 + [1] * 2)
        self.assertAlmostEqual(expected_calibration_error(probs, labels), 0.0)
        table = reliability_table(probs, labels)
        self.assertEqual(sum(r["count"] for r in table), 10)
        self.assertEqual(sum(r["count"] == 0 for r in table), 9)   # 9 empty bins handled
        # all wrong at confidence 0.8 -> ECE = 0.8
        self.assertAlmostEqual(expected_calibration_error(probs, np.ones(10, int)), 0.8)

    def test_temperature_recovers_known_value(self):
        # labels sampled from softmax(z / 2) -> fitted T should be close to 2
        z = RNG.normal(size=(20000, 5)) * 4
        p_true = softmax(z, 2.0)
        labels = np.array([RNG.choice(5, p=row) for row in p_true])
        t = fit_temperature(z, labels)
        self.assertGreater(t, 0)
        self.assertAlmostEqual(t, 2.0, delta=0.1)
        self.assertLessEqual(nll(softmax(z, t), labels), nll(softmax(z), labels))


class TestSelective(unittest.TestCase):
    def test_edges(self):
        conf = np.array([0.2, 0.5, 0.9, 0.95])
        correct = np.array([False, True, True, True])
        self.assertEqual(selective_metrics(conf, correct, 0.0)["coverage"], 1.0)
        m = selective_metrics(conf, correct, 0.99)                 # nothing accepted
        self.assertEqual(m["n_accepted"], 0)
        self.assertTrue(np.isnan(m["selective_accuracy"]))
        self.assertEqual(selective_metrics(conf, correct, 0.9)["n_accepted"], 2)   # >= threshold

    def test_rule_and_fallback(self):
        conf = np.linspace(0.01, 1.0, 100)
        correct = conf > 0.3                                          # errors only at low confidence
        chosen = select_threshold(conf, correct, 0.9, 30)
        self.assertTrue(chosen["target_achieved"])
        self.assertGreaterEqual(chosen["selective_accuracy"], 0.9)
        self.assertGreaterEqual(chosen["n_accepted"], 30)
        # 70 correct (conf > 0.3): accuracy >= 0.9 allows at most 7 accepted errors (0.24..0.30)
        self.assertAlmostEqual(chosen["threshold"], 0.24)
        fb = select_threshold(conf, np.zeros(100, bool), 0.9, 30)    # impossible target
        self.assertFalse(fb["target_achieved"])
        self.assertEqual(fb["threshold"], 0.8)
        few = select_threshold(np.full(20, 0.99), np.ones(20, bool), 0.9, 30)   # < 30 examples
        self.assertFalse(few["target_achieved"])


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(5), 10)

    def test_identical_models_zero(self):
        preds = {s: self.y.copy() for s in [42, 123, 2026]}
        r = paired_bootstrap_difference(self.y, preds, preds, n_iter=200)
        self.assertEqual((r["observed"], r["ci_low"], r["ci_high"]), (0.0, 0.0, 0.0))

    def test_better_model_positive_and_reproducible(self):
        bad = {s: (self.y + 1) % 5 for s in [1, 2]}                   # always wrong
        good = {s: self.y.copy() for s in [1, 2]}                     # always right
        r1 = paired_bootstrap_difference(self.y, bad, good, n_iter=300, seed=7)
        r2 = paired_bootstrap_difference(self.y, bad, good, n_iter=300, seed=7)
        self.assertEqual(r1["observed"], 1.0)
        self.assertGreater(r1["ci_low"], 0.9)
        self.assertEqual(r1, r2)                                      # fixed seed
        self.assertEqual(r1["per_seed_observed"], {1: 1.0, 2: 1.0})

    def test_domain_drop_and_cluster(self):
        good = {1: self.y.copy()}
        half = self.y.copy()
        half[::2] = (half[::2] + 1) % 5
        drop = domain_drop_bootstrap(self.y, good, self.y, {1: half}, n_iter=300)
        self.assertGreater(drop["observed"], 0)
        self.assertLessEqual(drop["ci_low"], drop["observed"])
        self.assertGreaterEqual(drop["ci_high"], drop["observed"])
        clusters = np.repeat(np.arange(10), 5)                       # 10 objects x 5 photos
        c = cluster_bootstrap_difference(self.y, {1: half}, good, clusters, n_iter=300)
        self.assertEqual(c["n_clusters"], 10)
        self.assertGreater(c["observed"], 0)

    def test_percentile_ci(self):
        lo, hi = percentile_ci(np.arange(101.0))
        self.assertAlmostEqual(lo, 2.5)
        self.assertAlmostEqual(hi, 97.5)


class TestBusiness(unittest.TestCase):
    PRICES = {"price_per_kg": {"apple": 1.0, "banana": 0.8, "orange": 1.2, "tomato": 1.5,
                               "cucumber": 1.1}}

    def test_decision_priority(self):
        self.assertEqual(verify("apple", "apple", 0.79, 0.8), REVIEW)       # low confidence first
        self.assertEqual(verify("apple", "tomato", 0.10, 0.8), REVIEW)
        self.assertEqual(verify("apple", "apple", 0.80, 0.8), APPROVED)     # equal -> accepted
        self.assertEqual(verify("banana", "tomato", 0.95, 0.8), MISMATCH)

    def test_losses(self):
        self.assertAlmostEqual(price_difference("banana", "tomato", 2.0, self.PRICES["price_per_kg"]), 1.4)
        df = pd.DataFrame({
            "true_label": ["tomato", "tomato", "tomato", "apple"],
            "selected_label": ["banana", "banana", "banana", "apple"],
            "predicted_label": ["banana", "tomato", "tomato", "apple"],
            "calibrated_confidence": [0.9, 0.9, 0.5, 0.5], "threshold": 0.8,
            "weight_kg": [1.0, 1.0, 1.0, 1.0]})
        sim = simulate_transactions(df, self.PRICES)
        self.assertEqual(sim.decision.tolist(), [APPROVED, MISMATCH, REVIEW, REVIEW])
        self.assertAlmostEqual(sim.simulated_underpayment.tolist()[0], 0.7)   # fooled model
        self.assertEqual(sim.simulated_prevented_loss.round(6).tolist(), [0.0, 0.7, 0.7, 0.0])
        self.assertAlmostEqual(sim.potential_price_difference[1], 0.7)      # model-based
        self.assertEqual(sim.false_alarm.tolist(), [False, False, False, True])
        self.assertTrue(sim.simulated.all())

    def test_scenarios(self):
        pred = pd.DataFrame({"image_id": ["x"], "true_label": ["apple"], "predicted_label": ["apple"],
                             "calibrated_confidence": [0.99], "threshold": [0.8]})
        sc = build_scenarios(pred)
        self.assertEqual(len(sc), 5)
        self.assertEqual((sc.scenario == "honest").sum(), 1)
        summary = summarize(simulate_transactions(sc, self.PRICES))
        self.assertEqual(summary.transactions.sum(), 5)


class TestExportAndPreflight(unittest.TestCase):
    def test_prediction_frame(self):
        logits = RNG.normal(size=(4, 5))
        labels = np.array([0, 1, 2, 3])
        df = build_prediction_frame(["a", "b", "c", "d"], labels, logits, 1.5, 0.6, "E2", "resnet18", 42)
        self.assertEqual(len([c for c in df if c.startswith("prob_cal_")]), 5)
        self.assertTrue(np.allclose(df.filter(like="prob_raw_").sum(axis=1), 1))
        self.assertTrue((df.calibrated_confidence <= df.raw_confidence + 1e-12).all())   # T > 1
        self.assertTrue(((df.calibrated_confidence >= 0.6) == df.accepted).all())

    def test_metrics_from_saved_predictions(self):
        labels = np.repeat(np.arange(5), 4)
        files = {}
        for exp, seed in [("E1", 1), ("E1", 2), ("E2", 1)]:
            logits = RNG.normal(size=(20, 5))
            files[f"{exp}_{seed}"] = build_prediction_frame(
                [f"img{i:02d}" for i in range(20)], labels, logits, 1.0, 0.5, exp, "m", seed)
        table = metrics_table(files, n_bins=10)
        self.assertEqual(len(table), 3)
        self.assertTrue({"macro_f1", "ece_after", "coverage", "selective_accuracy"} <= set(table.columns))
        self.assertFalse(any("selective_selective" in c for c in table.columns))
        self.assertTrue((table.calibration_changed_predictions == 0).all())
        order = np.array([f"img{i:02d}" for i in range(19, -1, -1)])      # reversed order
        aligned = aligned_predictions(by_experiment(files)["E1"], order)
        self.assertEqual(sorted(aligned), [1, 2])
        self.assertEqual(aligned[1][0], files["E1_1"].predicted_id.iloc[19])

    def test_old_weak_fixture_is_now_rejected(self):
        # The audit's scenario: ONE fake "JPEG", one class, file outside data/test_public.
        with tempfile.TemporaryDirectory() as d:                    # SYNTHETIC
            root = Path(d)
            (root / "data" / "test_public").mkdir(parents=True)
            fake = root / "outside.jpg"
            fake.write_bytes(b"synthetic bytes, not an image")
            m = pd.DataFrame([{"image_id": "x", "file_path": "outside.jpg", "true_label": "apple",
                               "object_id": "apple_01", "lighting": "normal", "packaging": "none",
                               "background": "table", "angle": "top", "sha256": sha256_file(fake),
                               "composition": "single_instance", "human_confirmed": "no"}])
            m.to_csv(root / "data/test_public/test_manifest.csv", index=False)
            (root / "data/test_public/FREEZE.json").write_text(json.dumps(
                {"n_images": 1, "manifest_sha256": sha256_file(root / "data/test_public/test_manifest.csv")}))
            with self.assertRaises(TestSetError) as ctx:
                validate_frozen_test_set(root, known_hashes=set())
            text = str(ctx.exception)
            for expected in ["at least 200", "classes without any photograph", "invalid human_confirmed",
                             "must be data/test_public/images"]:
                self.assertIn(expected, text)

    def test_real_test_set_is_frozen_and_valid(self):
        # Since 2026-12-20 the real set is frozen (commit 884fbfb). The local part of the
        # preflight (manifest, FREEZE.json, photos unchanged) must pass offline; the GitHub
        # part is checked by `python -m src.preflight` and by the mocked tests above.
        summary = check_test_freeze(check_git=False)
        self.assertGreaterEqual(summary["n_images"], 200)
        self.assertEqual(sorted(summary["images_per_class"]), sorted(CLASS_NAMES))


if __name__ == "__main__":
    unittest.main()
