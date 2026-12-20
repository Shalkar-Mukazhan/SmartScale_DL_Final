"""Checkout logic of SmartScale AI: weight, prices, decisions, history, stale-prediction guard.

Pure Python (no Tkinter, no camera, no PyTorch), so every rule is unit-tested.
The customer's selected product is used ONLY here, after the classifier has run; it is
never an input of the neural network. All money values are model-based ESTIMATES.
"""
from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from src.business import APPROVED, MISMATCH, REVIEW, load_prices, price_difference, verify
from src.utils import CLASS_NAMES

MIXED, NO_PRODUCT = "MIXED_PRODUCTS", "NO_PRODUCT_DETECTED"
ZERO_DECIMAL_CURRENCIES = {"KZT", "JPY"}            # tenge has no everyday minor unit


# ------------------------------------------------------------------ weight and money
def parse_weight_g(text) -> float:
    """User text -> grams (> 0). Accepts '125', '12.5' and '12,5' (decimal comma).

    Rejects empty input, text, '25%', 0, negative numbers, NaN and infinity.
    """
    if isinstance(text, bool):
        raise ValueError("Enter a weight in grams.")
    if isinstance(text, (int, float)):
        value = float(text)
    else:
        cleaned = str(text).strip().replace(" ", "")
        if not cleaned:
            raise ValueError("Enter a weight in grams.")
        if cleaned.count(",") == 1 and "." not in cleaned:
            cleaned = cleaned.replace(",", ".")              # decimal comma: 12,5 -> 12.5
        try:
            value = float(cleaned)
        except ValueError:
            raise ValueError(f"'{str(text).strip()}' is not a number of grams.") from None
    if not math.isfinite(value):
        raise ValueError("Weight must be a finite number (not NaN or infinity).")
    if value < 0:
        raise ValueError("Weight cannot be negative.")
    if value == 0:
        raise ValueError("Weight must be greater than 0 g.")
    return value


def grams_to_kg(weight_g: float) -> float:
    return weight_g / 1000.0


def round_money(value: float, currency: str) -> Decimal:
    places = Decimal(1) if currency.upper() in ZERO_DECIMAL_CURRENCIES else Decimal("0.01")
    return Decimal(str(value)).quantize(places, rounding=ROUND_HALF_UP)


def money(value: float | None, currency: str, label: str | None = None) -> str:
    """Rounded amount; `currency` decides the decimals, `label` (e.g. DEMO) is what is displayed."""
    return "—" if value is None else f"{round_money(value, currency):,} {label or currency}"


def money_difference(value: float | None, currency: str, label: str | None = None) -> str:
    """Absolute difference; a non-zero amount that rounds to 0 is shown as '< 0.01' (never as 0)."""
    if value is None:
        return "—"
    amount = abs(value)
    if amount > 1e-12 and round_money(amount, currency) == 0:
        unit = "1" if currency.upper() in ZERO_DECIMAL_CURRENCIES else "0.01"
        return f"< {unit} {label or currency}"
    return money(amount, currency, label)


class PriceBook:
    """Prices per kg from configs/prices.yaml (placeholders until receipt prices are entered)."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_prices()
        self.per_kg = self.cfg["price_per_kg"]
        self.currency = str(self.cfg.get("currency", "UNITS"))
        self.simulated = bool(self.cfg.get("simulated", True))

    def total(self, product: str, weight_g: float) -> float:
        return self.per_kg[product] * grams_to_kg(weight_g)

    @property
    def display_currency(self) -> str:
        return "DEMO" if self.simulated else self.currency          # short label; config unchanged

    def label(self) -> str:
        return f"{self.currency} (SIMULATED placeholder prices)" if self.simulated else self.currency


# ------------------------------------------------------------------ decisions
@dataclass
class RegionResult:
    """Classifier output for one image or one region."""
    product: str
    calibrated_confidence: float
    threshold: float
    region_id: int = 1

    @property
    def accepted(self) -> bool:
        c = self.calibrated_confidence
        return isinstance(c, (int, float)) and math.isfinite(c) and 0.0 <= c <= 1.0 and c >= self.threshold


@dataclass
class Decision:
    status: str | None                       # None = no verification possible
    message: str
    detail: str = ""
    predicted: list[str] = field(default_factory=list)


def decide(selected: str | None, results: list[RegionResult], weight_g: float | None,
           segmentation_ok: bool = True) -> Decision:
    """Priority: invalid inputs -> no region -> segmentation -> MIXED -> uncertain -> verify."""
    if selected not in CLASS_NAMES:
        return Decision(None, "Select a product first.")
    if weight_g is None or not math.isfinite(weight_g) or weight_g <= 0:
        return Decision(None, "Enter or lock a weight greater than 0 g.")
    if not results:
        return Decision(NO_PRODUCT, "No product detected. Reposition the product or use manual regions.")
    names = [r.product for r in results]
    for r in results:
        if r.product not in CLASS_NAMES:
            return Decision(None, f"Unknown predicted class '{r.product}'.")
    confident = {r.product for r in results if r.accepted}
    if len(confident) >= 2:
        return Decision(MIXED, "Different products detected. Please separate the products and "
                               "weigh them individually.", predicted=names)
    if not segmentation_ok:
        return Decision(REVIEW, "Product regions look unreliable. A staff member should check.",
                        predicted=names)
    if any(not r.accepted for r in results):
        return Decision(REVIEW, "Insufficient confidence. A staff member should check.", predicted=names)
    product = next(iter(confident))
    group = f"SAME PRODUCT GROUP ({len(results)} regions of {product})" if len(results) > 1 else ""
    status = verify(selected, product, min(r.calibrated_confidence for r in results),
                    max(r.threshold for r in results))
    msg = {APPROVED: "The model agrees with the selected product. This is a model estimate, "
                     "not a guarantee that the product is correct.",
           MISMATCH: "The model recognised a different product. Please check the product "
                     "on the scale and the selected button.",
           REVIEW: "Insufficient confidence. A staff member should check."}[status]
    return Decision(status, msg, detail=group, predicted=names)


def price_summary(selected: str, predicted: str | None, weight_g: float | None, prices: PriceBook) -> dict:
    """Selected/predicted totals and the potential difference (model-based estimate)."""
    out = {"selected_total": None, "predicted_total": None, "difference": None, "kind": "none"}
    if weight_g is None or not math.isfinite(weight_g) or weight_g <= 0 or selected not in CLASS_NAMES:
        return out
    out["selected_total"] = prices.total(selected, weight_g)
    if predicted in CLASS_NAMES:
        out["predicted_total"] = prices.total(predicted, weight_g)
        diff = price_difference(selected, predicted, grams_to_kg(weight_g), prices.per_kg)
        out["difference"] = diff
        out["kind"] = ("possible underpayment" if diff > 1e-9 else
                       "possible overpayment" if diff < -1e-9 else "no price difference")
    return out


# ------------------------------------------------------------------ stale-prediction guard
class PredictionStore:
    """Keeps the last prediction only for the exact image/model/mode/regions it was made for."""

    def __init__(self):
        self.image_version = 0
        self._key = None
        self._value = None

    def new_image(self) -> None:
        self.image_version += 1
        self.clear()

    def clear(self) -> None:
        self._key = self._value = None

    def key(self, model_id: str, mode: str, regions: tuple = ()) -> tuple:
        return (self.image_version, model_id, mode, tuple(regions))

    def put(self, key: tuple, value) -> None:
        self._key, self._value = key, value

    def get(self, key: tuple):
        """The stored prediction, or None if image, model, mode or regions changed."""
        return self._value if key == self._key else None


# ------------------------------------------------------------------ session history
HISTORY_COLUMNS = ["number", "time", "selected", "predicted", "weight_g", "weight_source",
                   "selected_total", "potential_difference", "decision", "model", "confidence"]


class History:
    """Session-only list of confirmed demonstration transactions (not research results)."""

    def __init__(self):
        self.rows: list[dict] = []
        self._used: set[int] = set()

    def add(self, result_id: int, row: dict) -> bool:
        """One row per verification result; a second confirmation of the same result is ignored."""
        if result_id in self._used or not row.get("decision"):
            return False
        self._used.add(result_id)
        self.rows.append({"number": len(self.rows) + 1, "time": time.strftime("%H:%M:%S"), **row})
        return True

    def clear(self) -> None:
        self.rows.clear()
        self._used.clear()

    def counts(self) -> dict:
        d = [r["decision"] for r in self.rows]
        return {"approved": d.count(APPROVED), "mismatch": d.count(MISMATCH),
                "manual_review": d.count(REVIEW), "mixed": d.count(MIXED)}

    def export_csv(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"demo_history_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)
        return path
