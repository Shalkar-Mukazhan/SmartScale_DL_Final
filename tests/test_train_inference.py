"""SOFTWARE TESTS ONLY - experiment log, run bookkeeping, loss aggregation, checkpoints
and inference. No training: train_one_epoch is replaced by a fake that never calls
backward() or optimizer.step(); models are randomly initialised, never downloaded."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

import src.train as train
from src.inference import Predictor
from src.models import build_model
from src.preflight import PreflightError
from src.utils import CLASS_NAMES, ROOT, load_yaml

CFG = load_yaml("configs/cnn_baseline.yaml")


class TempRunDirs(unittest.TestCase):
    """Redirect results/runs and weights/ into a temporary folder for every test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.patches = [mock.patch.object(train, "RUNS_DIR", base / "runs"),
                        mock.patch.object(train, "WEIGHTS_DIR", base / "weights")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()


class TestExperimentLog(TempRunDirs):
    def test_mixed_rows_keep_fixed_schema(self):
        rows = [
            {"run_id": "E1_small_cnn_seed42", "experiment_id": "E1", "status": "completed",
             "best_val_macro_f1": 0.5, "epochs_run": 9},
            {"run_id": "E2_resnet18_seed42", "experiment_id": "E2", "status": "failed",
             "failure_reason": "RuntimeError: synthetic, with comma", "epochs_run": 0},
            {"run_id": "E3_resnet18_seed42", "experiment_id": "E3", "status": "completed",
             "class_weights": json.dumps([0.85, 0.85, 0.93, 0.85, 2.5]), "best_val_macro_f1": 0.6},
            {"run_id": "E1_small_cnn_seed123", "experiment_id": "E1", "status": "interrupted",
             "failure_reason": "KeyboardInterrupt"},
            {"run_id": "E2_resnet18_seed123", "experiment_id": "E2", "status": "completed",
             "best_val_macro_f1": 0.7, "checkpoint": "weights/x.pt"},
        ]
        for r in rows:
            train.append_experiment_log(r)
        log = train.read_experiment_log()
        self.assertEqual(log.columns.tolist(), train.EXPERIMENT_LOG_COLUMNS)
        self.assertEqual(len(log), 5)
        self.assertEqual(log.status.tolist(), ["completed", "failed", "completed", "interrupted", "completed"])
        self.assertTrue(log.class_weights.isna()[[0, 1, 3, 4]].all())
        self.assertEqual(json.loads(log.class_weights[2])[4], 2.5)
        self.assertEqual(log.failure_reason[1], "RuntimeError: synthetic, with comma")
        self.assertEqual(log.checkpoint[4], "weights/x.pt")
        self.assertAlmostEqual(log.best_val_macro_f1[4], 0.7)

    def test_unknown_field_and_old_header_refused(self):
        with self.assertRaises(ValueError):
            train.append_experiment_log({"run_id": "x", "surprise": 1})
        train.experiment_log_path().parent.mkdir(parents=True)
        train.experiment_log_path().write_text("run_id,status\nold,completed\n")
        with self.assertRaises(ValueError):
            train.append_experiment_log({"run_id": "y"})


class TestLossAggregation(unittest.TestCase):
    def test_weighted_epoch_loss_equals_full_loss(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(70, 5, generator=g)                       # SYNTHETIC
        labels = torch.randint(0, 5, (70,), generator=g)
        for weight in [None, torch.tensor([0.85, 0.85, 0.93, 0.85, 2.5])]:
            crit = nn.CrossEntropyLoss(weight=weight)
            total, denom = 0.0, 0.0
            for start in range(0, 70, 32):                             # batches 32, 32, 6
                lo, la = logits[start:start + 32], labels[start:start + 32]
                d = train.loss_denominator(crit, la)
                total += crit(lo, la).item() * d
                denom += d
            self.assertAlmostEqual(total / denom, crit(logits, labels).item(), places=5)
        # a simple mean of batch losses would be WRONG for the weighted loss
        crit = nn.CrossEntropyLoss(weight=torch.tensor([0.85, 0.85, 0.93, 0.85, 2.5]))
        naive = np.mean([crit(logits[s:s + 32], labels[s:s + 32]).item() for s in range(0, 70, 32)])
        self.assertNotAlmostEqual(naive, crit(logits, labels).item(), places=4)

    def test_validation_loss_unweighted(self):
        logits = np.random.default_rng(0).normal(size=(10, 5)).astype(np.float32)
        labels = np.arange(10) % 5
        ref = nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels)).item()
        self.assertAlmostEqual(train.val_loss_from_logits(logits, labels), ref, places=6)


def fake_loaders(n_val=10):
    """Objects with the attributes train_run uses; no images are read."""
    ds_train = SimpleNamespace(labels=[0, 1, 2, 3, 4] * 4)
    ds_val = SimpleNamespace(labels=list(range(5)) * 2, image_ids=[f"v{i:02d}" for i in range(n_val)])
    return SimpleNamespace(dataset=ds_train), SimpleNamespace(dataset=ds_val)


class TestTrainRunBookkeeping(TempRunDirs):
    def cfg(self, **training):
        cfg = json.loads(json.dumps(CFG))
        cfg["training"].update(device="cpu", max_epochs=10, patience=2, **training)
        return cfg

    def test_preflight_runs_before_archiving(self):
        cfg = self.cfg()
        old = train.RUNS_DIR / train.run_id_of(cfg, 42)
        old.mkdir(parents=True)
        (old / "status.json").write_text(json.dumps({"status": "failed"}))
        with mock.patch.object(train, "check_test_freeze", side_effect=PreflightError("blocked")):
            with self.assertRaises(PreflightError):
                train.train_run(cfg, 42)
        self.assertTrue(old.exists())                                  # nothing moved
        self.assertFalse(train.experiment_log_path().exists())

    def test_failed_run_logged_sanitised_and_preserved(self):
        cfg = self.cfg()
        error = RuntimeError(f"cannot open {ROOT}/data/x.jpg")
        with mock.patch.object(train, "check_test_freeze"), \
             mock.patch.object(train, "make_loaders", side_effect=error):
            self.assertEqual(train.train_run(cfg, 42), "failed")
            run_dir = train.RUNS_DIR / train.run_id_of(cfg, 42)
            self.assertNotIn(str(ROOT), (run_dir / "error.txt").read_text())
            log = train.read_experiment_log()
            self.assertIn("<project>", log.failure_reason[0])
            self.assertEqual(train.train_run(cfg, 42), "failed")      # retry
        attempts = list((train.RUNS_DIR / "_attempts").iterdir())
        self.assertEqual(len(attempts), 1)                             # first attempt kept
        self.assertEqual(len(train.read_experiment_log()), 2)

    def test_interrupted_run_logged(self):
        cfg = self.cfg()
        with mock.patch.object(train, "check_test_freeze"), \
             mock.patch.object(train, "make_loaders", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                train.train_run(cfg, 42)
        self.assertEqual(train.read_experiment_log().status[0], "interrupted")

    def test_completed_orchestration_without_training(self):
        """Epoch loop, early stopping, checkpoint save + safe reload, val predictions."""
        cfg = self.cfg()
        f1_by_epoch = iter([0.2, 0.5, 0.4, 0.45, 0.3, 0.1])            # best at epoch 2
        def fake_predict(model, loader, device):
            f1 = next(f1_by_epoch, 0.1)
            labels = np.arange(10) % 5
            logits = np.eye(5)[labels] * 5 if f1 >= 0.5 else np.eye(5)[(labels + 1) % 5] * 5
            return logits.astype(np.float32), labels
        def fake_metrics(y, p):
            return {"accuracy": 0.5, "macro_f1": next(metric_values)}
        metric_values = iter([0.2, 0.5, 0.4, 0.45])
        with mock.patch.object(train, "check_test_freeze"), \
             mock.patch.object(train, "make_loaders", return_value=fake_loaders()), \
             mock.patch.object(train, "train_one_epoch", return_value=(1.0, 0.5)) as fake_epoch, \
             mock.patch.object(train, "predict_logits", side_effect=fake_predict), \
             mock.patch.object(train, "classification_metrics", side_effect=fake_metrics):
            status = train.train_run(cfg, 42)
        self.assertEqual(status, "completed")
        self.assertEqual(fake_epoch.call_count, 4)                     # stopped after 2 epochs w/o gain
        run_id = train.run_id_of(cfg, 42)
        hist = pd.read_csv(train.RUNS_DIR / run_id / "history.csv")
        self.assertEqual(hist.loc[hist.is_best, "epoch"].tolist(), [1, 2])
        log = train.read_experiment_log()
        self.assertEqual((log.best_epoch[0], log.epochs_run[0]), (2, 4))
        ckpt = train.load_checkpoint(train.WEIGHTS_DIR / f"{run_id}.pt")   # weights_only=True
        self.assertEqual((ckpt["epoch"], ckpt["class_names"]), (2, CLASS_NAMES))
        val = pd.read_csv(train.RUNS_DIR / run_id / "val_predictions.csv", dtype={"image_id": str})
        self.assertEqual(val.image_id[0], "v00")                       # leading zeros kept
        with mock.patch.object(train, "check_test_freeze") as pf:
            self.assertEqual(train.train_run(cfg, 42), "skipped_completed")
            pf.assert_not_called()                                     # completed run untouched

    def test_cli_exit_code(self):
        with mock.patch.object(train, "train_run", return_value="failed"), \
             mock.patch.object(sys, "argv", ["train", "--config", "configs/cnn_baseline.yaml", "--seed", "42"]):
            self.assertEqual(train.main(), 1)
        with mock.patch.object(train, "train_run", return_value="completed"), \
             mock.patch.object(sys, "argv", ["train", "--config", "configs/cnn_baseline.yaml", "--seed", "42"]):
            self.assertEqual(train.main(), 0)


class TestInference(unittest.TestCase):
    def test_missing_checkpoint_is_clear(self):
        with self.assertRaises(FileNotFoundError):
            Predictor(Path(tempfile.gettempdir()) / "does_not_exist.pt", 1.0, 0.8, device="cpu")

    def test_random_untrained_checkpoint_offline(self):
        """RANDOM weights (not trained): only checks the mechanics, outputs are meaningless."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "random.pt"
            torch.manual_seed(0)
            model = build_model("small_cnn", pretrained=False)
            torch.save({"model_state_dict": model.state_dict(), "config": CFG, "seed": 0,
                        "epoch": 0, "val_macro_f1": 0.0, "class_names": CLASS_NAMES}, path)
            pred = Predictor(path, temperature=2.0, threshold=0.99, device="cpu")
            out = pred.predict(Image.new("RGB", (300, 120), (200, 30, 30)), selected_product="banana")
            self.assertAlmostEqual(sum(out["probabilities"].values()), 1.0, places=5)
            self.assertIn(out["predicted_product"], CLASS_NAMES)
            self.assertLessEqual(out["calibrated_confidence"], out["raw_confidence"] + 1e-9)  # T > 1
            self.assertEqual(out["decision"], "MANUAL_REVIEW")         # random model, threshold 0.99
            self.assertGreaterEqual(out["latency_ms"], 0)
            with self.assertRaises(ValueError):
                Predictor(path, temperature=0.0, threshold=0.8, device="cpu")
            with self.assertRaises(ValueError):
                Predictor(path, 1.0, 0.8, device="cpu", expected_sha256="0" * 64)


if __name__ == "__main__":
    unittest.main()
