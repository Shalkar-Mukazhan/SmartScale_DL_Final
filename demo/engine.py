"""Model access for the demo: discovers frozen E1/E2/E3 runs and loads them once.

Uses src/inference.Predictor (same preprocessing, temperature and threshold as the
research evaluation). Without a frozen evaluation and checkpoints the registry is empty
and the app runs in PREVIEW mode: no predictions are ever made up.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.inference import FREEZE_PATH, Predictor
from src.utils import ROOT, count_parameters

LABELS = {"E1": "E1 — SmallCNN", "E2": "E2 — ResNet-18", "E3": "E3 — Weighted ResNet-18"}


class ModelRegistry:
    def __init__(self, freeze_path: Path = FREEZE_PATH, log_path: Path | None = None):
        self.freeze_path = freeze_path
        self.log_path = log_path or ROOT / "results" / "runs" / "experiment_log.csv"
        self.entries: dict[str, dict] = {}
        self._loaded: dict[str, Predictor] = {}
        self.problem = ""
        self._discover()

    def _discover(self) -> None:
        if not self.freeze_path.exists():
            self.problem = "No frozen evaluation yet (results/frozen/evaluation_freeze.json). Train and freeze first."
            return
        runs = json.loads(self.freeze_path.read_text())["runs"]
        score = self._validation_scores()
        for run_id, info in runs.items():
            exp = info["experiment_id"]
            # demonstration seed = best VALIDATION macro-F1 (never chosen with test results)
            if exp not in self.entries or score.get(run_id, -1) > score.get(self.entries[exp]["run_id"], -1):
                self.entries[exp] = {"run_id": run_id, "seed": info["seed"], "model": info["model"],
                                     "val_macro_f1": score.get(run_id)}
        if not self.entries:
            self.problem = "The frozen evaluation contains no runs."

    def _validation_scores(self) -> dict[str, float]:
        try:
            log = pd.read_csv(self.log_path, dtype={"run_id": str})
            done = log[log.status == "completed"]
            return dict(zip(done.run_id, done.best_val_macro_f1.astype(float)))
        except (OSError, ValueError, KeyError):
            return {}

    @property
    def available(self) -> bool:
        return bool(self.entries)

    def label(self, exp: str) -> str:
        return LABELS.get(exp, exp)

    def predictor(self, exp: str) -> Predictor:
        """Loaded once per model and cached (never reloaded for every prediction)."""
        if exp not in self._loaded:
            self._loaded[exp] = Predictor.from_freeze(self.entries[exp]["run_id"], self.freeze_path)
        return self._loaded[exp]

    def info(self, exp: str) -> dict:
        p, e = self.predictor(exp), self.entries[exp]
        return {"experiment": exp, "label": self.label(exp), "run_id": e["run_id"], "seed": e["seed"],
                "architecture": e["model"], "parameters": count_parameters(p.model)[1],
                "input_size": p.image_size, "device": str(p.device),
                "temperature": p.temperature, "threshold": p.threshold,
                "val_macro_f1": e["val_macro_f1"]}
