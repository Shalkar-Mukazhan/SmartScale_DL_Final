"""Shared inference: one photo -> product, confidences, decision.

Used by the command line, the future webcam application (Phase 9) and the offline
defence demo. Works fully offline: the model is built with pretrained=False and the
trained weights are read from our own checkpoint, so nothing is ever downloaded.

    python -m src.inference --run-id E2_resnet18_seed42 --image photo.jpg --selected banana
    python -m src.inference --checkpoint weights/E2_resnet18_seed42.pt --image photo.jpg --device cpu

With --checkpoint (e.g. weights downloaded from the release link) the frozen temperature and
threshold are used when results/frozen/evaluation_freeze.json lists that checkpoint; otherwise
the output is marked uncalibrated (temperature 1, threshold from --threshold).

Temperature and threshold come from results/frozen/evaluation_freeze.json (fitted on
validation data). Example outputs shown in documentation are illustrative only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from src.business import verify
from src.calibration import softmax
from src.data import preprocess_image
from src.models import build_model
from src.train import load_checkpoint
from src.utils import CLASS_NAMES, ROOT, get_device, sha256_file

FREEZE_PATH = ROOT / "results" / "frozen" / "evaluation_freeze.json"


class Predictor:
    """Holds one trained model plus its frozen temperature and threshold."""

    def __init__(self, checkpoint: str | Path, temperature: float, threshold: float,
                 device: str = "auto", expected_sha256: str | None = None):
        checkpoint = Path(checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint.name} (train and freeze first)")
        if expected_sha256 and sha256_file(checkpoint) != expected_sha256:
            raise ValueError("checkpoint differs from the frozen evaluation checkpoint")
        if not temperature > 0 or not 0.0 <= threshold <= 1.0:
            raise ValueError("temperature must be > 0 and threshold in [0, 1]")
        self.device = get_device(device)
        ckpt = load_checkpoint(checkpoint, "cpu")            # safe loader, checks class mapping
        cfg = ckpt["config"]
        self.model = build_model(cfg["model"]["name"], pretrained=False,      # never downloads
                                 dropout=cfg["model"].get("dropout", 0.3))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()
        self.image_size = cfg["data"]["image_size"]
        self.temperature, self.threshold = float(temperature), float(threshold)

    @classmethod
    def from_freeze(cls, run_id: str, freeze_path: Path = FREEZE_PATH, device: str = "auto"):
        """Load a run with the temperature/threshold frozen on validation data."""
        if not freeze_path.exists():
            raise FileNotFoundError("no evaluation freeze yet (python -m src.evaluate freeze)")
        info = json.loads(freeze_path.read_text())["runs"][run_id]
        return cls(ROOT / info["checkpoint"], info["temperature"], info["threshold"], device,
                   expected_sha256=info["checkpoint_sha256"])

    def _sync(self) -> None:
        """GPU work is asynchronous: wait for it before reading the clock."""
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def predict(self, image: Image.Image, selected_product: str | None = None) -> dict:
        x = preprocess_image(image, self.image_size).to(self.device)  # same as validation/test
        self._sync()
        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(x).float().cpu().numpy()
        self._sync()
        latency_ms = 1000 * (time.perf_counter() - start)
        raw = softmax(logits)[0]
        cal = softmax(logits, self.temperature)[0]
        k = int(cal.argmax())
        out = {"predicted_product": CLASS_NAMES[k],
               "raw_confidence": float(raw.max()),
               "calibrated_confidence": float(cal[k]),
               "threshold": self.threshold,
               "selected_product": selected_product,
               "decision": None,
               "probabilities": {n: float(p) for n, p in zip(CLASS_NAMES, cal)},
               "raw_probabilities": {n: float(p) for n, p in zip(CLASS_NAMES, raw)},
               "latency_ms": round(latency_ms, 2)}
        if selected_product is not None:
            out["decision"] = verify(selected_product, out["predicted_product"],
                                     out["calibrated_confidence"], self.threshold)
        return out


def from_checkpoint(checkpoint: Path, device: str = "auto", threshold: float = 0.0,
                    freeze_path: Path = FREEZE_PATH) -> tuple[Predictor, bool]:
    """Any local checkpoint file. Returns (predictor, calibrated?)."""
    checkpoint = Path(checkpoint)
    if freeze_path.exists():
        for info in json.loads(freeze_path.read_text()).get("runs", {}).values():
            if Path(info["checkpoint"]).name == checkpoint.name:
                return Predictor(checkpoint, info["temperature"], info["threshold"], device,
                                 expected_sha256=info["checkpoint_sha256"]), True
    return Predictor(checkpoint, 1.0, threshold, device), False


def main() -> int:
    ap = argparse.ArgumentParser(description="Classify one photo with a trained model (offline).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-id", help="frozen run, e.g. E2_resnet18_seed42")
    src.add_argument("--checkpoint", help="path to a .pt file, e.g. weights/E2_resnet18_seed42.pt")
    ap.add_argument("--image", required=True)
    ap.add_argument("--selected", choices=CLASS_NAMES, help="product chosen by the customer")
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="only for an uncalibrated checkpoint (no evaluation freeze)")
    args = ap.parse_args()
    if args.run_id:
        predictor, calibrated = Predictor.from_freeze(args.run_id, device=args.device), True
    else:
        predictor, calibrated = from_checkpoint(Path(args.checkpoint), args.device, args.threshold)
    with Image.open(args.image) as img:
        out = predictor.predict(img.convert("RGB"), args.selected)
    out["calibrated_with_frozen_temperature"] = calibrated
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
