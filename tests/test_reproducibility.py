"""Phase 10.2: the core runs without the GUI, on CPU, offline; run order and measured ETA."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.utils import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import run_experiments as runner                          # noqa: E402

CORE = ["src.data", "src.models", "src.train", "src.evaluate", "src.inference", "src.calibration",
        "src.selective", "src.bootstrap", "src.business", "src.metrics", "src.plots", "src.preflight",
        "src.testset"]


class TestCoreWithoutGui(unittest.TestCase):
    def test_core_imports_without_tkinter_opencv_or_demo(self):
        code = ("import sys\n"
                "for m in ['tkinter', '_tkinter', 'cv2', 'demo']: sys.modules[m] = None\n"
                f"import importlib\nfor m in {CORE!r}: importlib.import_module(m)\n"
                "print('ok')")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])

    def test_cli_inference_on_cpu_from_checkpoint_offline(self):
        """Untrained SmallCNN checkpoint (random weights, no optimizer); nothing downloaded."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            code = f"""
import sys, torch
for m in ['tkinter', '_tkinter', 'cv2', 'demo']: sys.modules[m] = None
from src.models import build_model
from src.utils import CLASS_NAMES, load_yaml
cfg = load_yaml('configs/cnn_baseline.yaml')
torch.save({{'model_state_dict': build_model('small_cnn').state_dict(), 'config': cfg, 'seed': 0,
            'epoch': 0, 'val_macro_f1': 0.0, 'class_names': CLASS_NAMES}}, r'{t / "ckpt.pt"}')
from PIL import Image
Image.new('RGB', (300, 200), (200, 30, 30)).save(r'{t / "photo.jpg"}')
"""
            env = {**os.environ, "TORCH_HOME": str(t / "torch_home")}
            subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, env=env)
            r = subprocess.run([sys.executable, "-m", "src.inference", "--checkpoint", str(t / "ckpt.pt"),
                                "--image", str(t / "photo.jpg"), "--device", "cpu", "--selected", "apple"],
                               cwd=ROOT, capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            out = json.loads(r.stdout)
            self.assertFalse(out["calibrated_with_frozen_temperature"])
            self.assertAlmostEqual(sum(out["probabilities"].values()), 1.0, places=4)
            self.assertFalse((t / "torch_home").exists())                 # no weights downloaded


class TestRunPlan(unittest.TestCase):
    def cfg(self, e, model, max_epochs=20):
        return {"experiment_id": e, "model": {"name": model}, "training": {"max_epochs": max_epochs}}

    def test_primary_pairs_first(self):
        runs = [(self.cfg(e, "m"), s) for e in ["E1", "E2", "E3"] for s in (42, 123, 2026)]
        order = [(c["experiment_id"], s) for c, s in runner.priority_order(runs, ["E1", "E2"])]
        self.assertEqual(order[:4], [("E1", 42), ("E2", 42), ("E1", 123), ("E2", 123)])
        self.assertEqual([e for e, _ in order[6:]], ["E3", "E3", "E3"])

    def test_eta_only_from_measurements(self):
        pending = [(self.cfg("E2", "resnet18"), 123), (self.cfg("E1", "small_cnn"), 123)]
        self.assertIn("unknown", runner.estimate_remaining(None, pending))
        log = pd.DataFrame([{"status": "completed", "model": "resnet18", "mean_epoch_seconds": 60.0,
                             "epochs_run": 10}])
        text = runner.estimate_remaining(log, pending)
        self.assertIn("about 10 min", text)
        self.assertIn("at most 20 min", text)
        self.assertIn("not estimated yet for ['E1']", text)


if __name__ == "__main__":
    unittest.main()
