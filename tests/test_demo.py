"""SOFTWARE TESTS for the SmartScale AI desktop logic: synthetic images only, no GUI window,
no webcam, no trackpad hardware, no training, no real model predictions."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from demo.camera import PERMISSION_HINT, bgr_to_rgb, load_image_file
from demo.checkout import (MIXED, NO_PRODUCT, History, PredictionStore, PriceBook, RegionResult, decide,
                           grams_to_kg, money, parse_weight_g, price_summary, round_money)
from demo.engine import ModelRegistry
from demo.multi_product import (DetectionParams, ViewGeometry, canvas_box_to_image_box, classify_regions,
                                detect_regions, Region)
from demo.scale import Calibration, ScaleModel, StableDetector
from src.business import APPROVED, MISMATCH, REVIEW

CFG = {"simulated": True, "currency": "KZT",
       "price_per_kg": {"apple": 1000.0, "banana": 800.0, "orange": 1200.0, "tomato": 1500.0, "cucumber": 1100.0}}
PRICES = PriceBook(CFG)


def R(product, conf, thr=0.8, i=1):
    return RegionResult(product, conf, thr, i)


class TestWeightAndPrice(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_weight_g("250"), 250.0)
        self.assertEqual(parse_weight_g("12,5"), 12.5)
        for bad in ["", "abc", "-1", "nan", "inf", "-inf", None]:
            with self.assertRaises(ValueError, msg=str(bad)):
                parse_weight_g(bad)

    def test_conversion_and_rounding(self):
        self.assertEqual(grams_to_kg(1500), 1.5)
        self.assertAlmostEqual(PRICES.total("tomato", 250), 375.0)
        self.assertEqual(str(round_money(2.675, "EXAMPLE")), "2.68")          # half-up, not float error
        self.assertEqual(money(374.5, "KZT"), "375 KZT")                       # tenge: whole units
        self.assertEqual(money(1.005, "USD"), "1.01 USD")
        self.assertEqual(money(None, "KZT"), "—")

    def test_price_summary(self):
        s = price_summary("banana", "tomato", 500, PRICES)
        self.assertAlmostEqual(s["difference"], 350.0)
        self.assertEqual(s["kind"], "possible underpayment")
        self.assertEqual(price_summary("tomato", "banana", 500, PRICES)["kind"], "possible overpayment")
        self.assertEqual(price_summary("apple", "apple", 500, PRICES)["kind"], "no price difference")
        self.assertIsNone(price_summary("apple", "tomato", 0, PRICES)["difference"])
        self.assertIsNone(price_summary("apple", "tomato", float("nan"), PRICES)["selected_total"])


class TestDecisions(unittest.TestCase):
    def test_no_verification_without_selection_or_weight(self):
        self.assertIsNone(decide(None, [R("apple", 0.9)], 100).status)
        for w in [None, 0, -5, float("nan"), float("inf")]:
            self.assertIsNone(decide("apple", [R("apple", 0.9)], w).status, w)

    def test_single_product(self):
        self.assertEqual(decide("apple", [R("apple", 0.95)], 100).status, APPROVED)
        self.assertEqual(decide("banana", [R("apple", 0.95)], 100).status, MISMATCH)
        self.assertEqual(decide("apple", [R("apple", 0.50)], 100).status, REVIEW)
        self.assertEqual(decide("apple", [R("apple", 0.80)], 100).status, APPROVED)    # equal threshold
        self.assertEqual(decide("apple", [R("apple", float("nan"))], 100).status, REVIEW)

    def test_same_product_group(self):
        d = decide("tomato", [R("tomato", 0.9, i=1), R("tomato", 0.95, i=2)], 400)
        self.assertEqual(d.status, APPROVED)
        self.assertIn("SAME PRODUCT GROUP", d.detail)
        self.assertEqual(decide("apple", [R("tomato", 0.9), R("tomato", 0.9)], 400).status, MISMATCH)

    def test_mixed_uncertain_empty(self):
        self.assertEqual(decide("tomato", [R("tomato", 0.9), R("cucumber", 0.9)], 400).status, MIXED)
        self.assertEqual(decide("tomato", [R("tomato", 0.9), R("cucumber", 0.9), R("apple", 0.3)], 400).status, MIXED)
        self.assertEqual(decide("tomato", [R("tomato", 0.9), R("cucumber", 0.4)], 400).status, REVIEW)
        self.assertEqual(decide("tomato", [], 400).status, NO_PRODUCT)
        self.assertEqual(decide("tomato", [R("tomato", 0.99)], 400, segmentation_ok=False).status, REVIEW)


class TestStaleAndHistory(unittest.TestCase):
    def test_stale_prediction_prevented(self):
        s = PredictionStore()
        s.new_image()
        k = s.key("E2", "single")
        s.put(k, "prediction A")
        self.assertEqual(s.get(s.key("E2", "single")), "prediction A")      # selected product change: reuse
        self.assertIsNone(s.get(s.key("E3", "single")))                      # other model
        self.assertIsNone(s.get(s.key("E2", "manual", ((1, 2, 3, 4),))))     # other regions/mode
        s.new_image()
        self.assertIsNone(s.get(s.key("E2", "single")))                      # new photograph

    def test_history_no_duplicates(self):
        h = History()
        row = {"decision": APPROVED, "selected": "apple"}
        self.assertTrue(h.add(1, row))
        self.assertFalse(h.add(1, row))                                      # same result confirmed twice
        self.assertFalse(h.add(2, {"decision": None}))                       # nothing verified
        h.add(3, {"decision": MISMATCH})
        h.add(4, {"decision": MIXED})
        self.assertEqual(h.counts(), {"approved": 1, "mismatch": 1, "manual_review": 0, "mixed": 1})
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(h.export_csv(Path(d)).exists())
        h.clear()
        self.assertEqual(h.rows, [])
        self.assertTrue(h.add(1, row))                                       # cleared: allowed again


class TestScale(unittest.TestCase):
    """Artificial sensor frames: logic only. Real sensor behaviour needs HARDWARE TEST."""

    def frames(self, s, raw, n=20, touches=1):
        for _ in range(n):
            s.feed({"connected": True, "touches": touches, "raw_pressure": raw})

    def test_uncalibrated_never_shows_grams(self):
        s = ScaleModel()
        s.set_sensor_enabled(True)
        self.frames(s, 50.0)
        self.assertIsNone(s.live_grams())
        self.assertEqual(s.tare(), "Zero set.")
        self.assertEqual(s.status(), "Calibration required")
        self.assertIsNone(s.weight_g)

    def test_tare_calibrate_lock(self):
        s = ScaleModel()
        s.set_sensor_enabled(True)
        self.frames(s, 50.0)
        s.tare()
        self.frames(s, 90.0)                                   # reference object adds 40 raw units
        s.calibrate([(200.0, s.raw)])                           # known 200 g -> 5 g per unit
        self.assertAlmostEqual(s.live_grams(), 200.0)
        self.frames(s, 60.0)                                   # a 10-unit object = 50 g
        self.assertAlmostEqual(s.live_grams(), 50.0)
        self.assertIn("locked", s.lock())
        self.assertEqual((s.source, round(s.weight_g)), ("TRACKPAD", 50))
        self.frames(s, 100.0)                                  # later readings do not change a lock
        self.assertAlmostEqual(s.weight_g, 50.0)
        s.reset_weight()
        self.assertIsNone(s.weight_g)

    def test_unstable_blocks_lock_and_tare(self):
        s = ScaleModel(Calibration(0.0, 1.0))
        s.set_sensor_enabled(True)
        for v in [10, 80, 15, 90, 20, 70, 11, 85, 14, 60, 30, 75]:
            s.feed({"connected": True, "touches": 1, "raw_pressure": float(v)})
        self.assertIn("not stable", s.tare())
        self.assertEqual(s.lock(), "Nothing stable to lock.")

    def test_no_contact_and_unavailable(self):
        s = ScaleModel()
        self.assertEqual(s.source, "UNAVAILABLE")
        s.set_sensor_enabled(True)
        s.feed({"connected": False})
        self.assertEqual(s.status(), "Disconnected")
        s.feed({"connected": True, "touches": 0, "raw_pressure": 0.0})
        self.assertEqual(s.status(), "Waiting for touch")
        self.assertIn("Rest a finger", s.tare())
        s.feed({"connected": True, "touches": 1, "raw_pressure": float("nan")})     # ignored
        self.assertIsNone(s.raw)

    def test_manual_source_labelled(self):
        s = ScaleModel()
        s.set_manual(123.0)
        self.assertEqual((s.source, s.weight_g, s.status()), ("MANUAL", 123.0, "Manual input"))

    def test_calibration_validation_and_file(self):
        with self.assertRaises(ValueError):
            Calibration.fit(10.0, [(100.0, 10.2)])              # barely changed
        with self.assertRaises(ValueError):
            Calibration.fit(10.0, [(-5.0, 20.0)])
        with self.assertRaises(ValueError):
            Calibration.fit(10.0, [])
        c = Calibration.fit(10.0, [(100.0, 30.0), (200.0, 50.0), (300.0, 70.0)])    # 5 g per unit, exactly
        self.assertAlmostEqual(c.grams_per_unit, 5.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            c.save(p)
            self.assertAlmostEqual(Calibration.load(p).grams_per_unit, 5.0)
            self.assertFalse(Calibration.load(Path(d) / "missing.json").calibrated)

    def test_container_tare(self):
        s = ScaleModel(Calibration(0.0, 2.0))
        s.set_sensor_enabled(True)
        s.zeroed = True
        self.frames(s, 10.0)                                   # container 20 g
        s.set_container_tare()
        self.frames(s, 35.0)                                   # container + 50 g
        self.assertAlmostEqual(s.live_grams(), 50.0)


class TestCameraAndImages(unittest.TestCase):
    def test_bgr_to_rgb(self):
        bgr = np.zeros((2, 2, 3), np.uint8)
        bgr[..., 0] = 255                                      # pure BLUE in BGR
        self.assertEqual(tuple(bgr_to_rgb(bgr)[0, 0]), (0, 0, 255))

    def test_load_image_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jpg"
            Image.new("RGB", (40, 20), (200, 10, 10)).save(p)
            self.assertEqual(load_image_file(p).size, (40, 20))
            (Path(d) / "bad.jpg").write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                load_image_file(Path(d) / "bad.jpg")
        self.assertIn("System Settings", PERMISSION_HINT)


def scene(objects, size=(480, 640), bg=(235, 235, 235)):
    """Synthetic image: plain background with coloured squares. objects = [(x0,y0,x1,y1,rgb)]."""
    img = np.full((*size, 3), bg, np.uint8)
    for x0, y0, x1, y1, c in objects:
        img[y0:y1, x0:x1] = c
    return img


class TestRegions(unittest.TestCase):
    def test_empty_scene_has_no_region(self):
        d = detect_regions(scene([]))
        self.assertEqual(d.regions, [])
        self.assertTrue(d.reliable)

    def test_two_objects_found_with_boxes(self):
        d = detect_regions(scene([(60, 80, 220, 260, (200, 30, 30)), (380, 150, 560, 330, (40, 150, 60))]))
        self.assertEqual(len(d.regions), 2)
        boxes = sorted(r.box for r in d.regions)
        self.assertTrue(abs(boxes[0][0] - 60) <= 6 and abs(boxes[1][2] - 560) <= 6)

    def test_tiny_noise_ignored_and_min_area(self):
        d = detect_regions(scene([(10, 10, 20, 20, (0, 0, 0)), (100, 100, 300, 300, (200, 30, 30))]))
        self.assertEqual(len(d.regions), 1)

    def test_background_reference(self):
        bg = scene([(0, 0, 640, 240, (180, 160, 140))])                       # patterned background
        img = bg.copy()
        img[300:420, 200:360] = (200, 30, 30)
        d = detect_regions(img, background=bg)
        self.assertEqual(len(d.regions), 1)
        with self.assertRaises(ValueError):
            detect_regions(img, background=bg[:100])

    def test_unreliable_when_everything_is_foreground(self):
        img = scene([(0, 0, 640, 480, (30, 30, 30))], bg=(235, 235, 235))
        img[:30], img[-30:], img[:, :30], img[:, -30:] = 235, 235, 235, 235     # border looks like background
        d = detect_regions(img, DetectionParams(max_foreground_frac=0.5))
        self.assertFalse(d.reliable)

    def test_overlapping_duplicates_suppressed(self):
        from demo.multi_product import suppress_duplicates
        kept = suppress_duplicates([Region((0, 0, 100, 100), 10000), Region((5, 5, 95, 95), 8100),
                                    Region((300, 300, 400, 400), 10000)], 0.5)
        self.assertEqual(len(kept), 2)

    def test_manual_coordinate_conversion(self):
        g = ViewGeometry(img_w=1000, img_h=500, canvas_w=500, canvas_h=500)    # letterboxed: scale 0.5, offset y 125
        self.assertEqual(g.scale, 0.5)
        self.assertEqual(g.offset, (0.0, 125.0))
        self.assertEqual(canvas_box_to_image_box((100, 200), (300, 300), g), (200, 150, 600, 350))
        self.assertEqual(canvas_box_to_image_box((300, 300), (100, 200), g), (200, 150, 600, 350))   # reversed drag
        self.assertEqual(canvas_box_to_image_box((-50, 0), (900, 900), g), (0, 0, 1000, 500))       # clipped
        self.assertIsNone(canvas_box_to_image_box((100, 200), (105, 204), g))                        # too small
        self.assertIsNone(canvas_box_to_image_box((10, 0), (200, 100), g))                           # in the grey bars
        rt = g.to_canvas(*g.to_image(321, 222))
        self.assertAlmostEqual(rt[0], 321)
        self.assertAlmostEqual(rt[1], 222)

    def test_classify_regions_uses_every_crop(self):
        class Fake:                                           # NOT a model: records crop sizes only
            def __init__(self):
                self.sizes = []

            def predict(self, im):
                self.sizes.append(im.size)
                return {"predicted_product": "apple", "calibrated_confidence": 0.9, "threshold": 0.8}
        f = Fake()
        out = classify_regions(f, Image.new("RGB", (640, 480)), [Region((0, 0, 100, 80)), Region((200, 200, 400, 300))])
        self.assertEqual(f.sizes, [(100, 80), (200, 100)])
        self.assertEqual([o["region_id"] for o in out], [1, 2])


class TestPreviewMode(unittest.TestCase):
    def test_missing_checkpoint_registry_is_empty_with_reason(self):
        with tempfile.TemporaryDirectory() as d:
            reg = ModelRegistry(Path(d) / "nope.json")
            self.assertFalse(reg.available)
            self.assertIn("No frozen evaluation", reg.problem)

    def test_registry_picks_best_validation_seed(self):
        with tempfile.TemporaryDirectory() as d:
            freeze = Path(d) / "f.json"
            freeze.write_text(json.dumps({"runs": {
                "E2_resnet18_seed42": {"experiment_id": "E2", "model": "resnet18", "seed": 42},
                "E2_resnet18_seed123": {"experiment_id": "E2", "model": "resnet18", "seed": 123}}}))
            log = Path(d) / "log.csv"
            log.write_text("run_id,status,best_val_macro_f1\nE2_resnet18_seed42,completed,0.80\n"
                           "E2_resnet18_seed123,completed,0.91\n")
            reg = ModelRegistry(freeze, log)
            self.assertEqual(reg.entries["E2"]["seed"], 123)



# ---------------------------------------------------------------- GUI flows (real Tk window, no camera)
try:
    import _tkinter                                                    # noqa: F401  (Tk 9 on macOS crashes on a 2nd root)
    import tkinter as tk
    HAVE_TK = True
except ImportError:
    HAVE_TK = False
_TK_ROOT = None


class FakePredictor:
    """TEST DOUBLE (never used by the application): fixed output to exercise the GUI wiring."""
    device, image_size, temperature, threshold = "cpu", 224, 1.0, 0.8
    model = None

    def __init__(self, product="apple", conf=0.95):
        self.product, self.conf, self.calls = product, conf, 0

    def predict(self, image, selected_product=None):
        self.calls += 1
        probs = {n: 0.01 for n in ("apple", "banana", "orange", "tomato", "cucumber")}
        probs[self.product] = self.conf
        return {"predicted_product": self.product, "raw_confidence": self.conf, "calibrated_confidence": self.conf,
                "threshold": self.threshold, "probabilities": probs, "raw_probabilities": probs, "latency_ms": 1.0}


@unittest.skipUnless(HAVE_TK, "Tkinter not available")
class TestAppFlows(unittest.TestCase):
    def setUp(self):
        global _TK_ROOT
        from demo.app import SmartScaleApp
        _TK_ROOT = _TK_ROOT or tk.Tk()                                  # one root for the whole test process
        self.root = _TK_ROOT
        self.app = SmartScaleApp(self.root, preview=True)
        self.root.update()
        self.img = Image.fromarray(scene([(60, 80, 220, 260, (200, 30, 30)), (380, 150, 560, 330, (40, 150, 60))]))

    def tearDown(self):
        self.app.shutdown()

    def test_preview_mode_never_predicts(self):
        a = self.app
        a.select_product("banana")
        a.weight_entry.insert(0, "500")
        a.apply_manual_weight()
        a.set_image(self.img)
        a.verify()
        self.assertIn("not trained", a.metric_vars["Predicted product"].get())
        self.assertEqual(a.metric_vars["Calibrated confidence"].get(), "unavailable")
        self.assertIn("verification disabled", a.banner.cget("text").lower())
        self.assertEqual(a.price_vars["Selected total"].get(), "0.40 DEMO")
        self.assertEqual(a.scale.source, "MANUAL")
        self.assertEqual(a.source_label.cget("text"), "MANUAL")

    def test_invalid_weight_and_reset(self):
        a = self.app
        for bad in ["-3", "abc", "nan"]:
            a.weight_entry.delete(0, "end")
            a.weight_entry.insert(0, bad)
            a.apply_manual_weight()
            self.assertTrue(a.weight_error.cget("text"), bad)
            self.assertIsNone(a.scale.weight_g)
        a.scale.set_manual(10)
        a.reset_weight()
        self.assertIsNone(a.scale.weight_g)
        a.select_product("apple")
        a.set_image(self.img)
        a.reset_image()
        self.assertIsNone(a.image)

    def test_auto_regions_and_manual_regions_in_preview(self):
        a = self.app
        a.set_image(self.img)
        a.mode_var.set("Automatic Multi-Product")
        a.on_mode()
        self.assertEqual(len(a._auto_regions), 2)
        a.verify()
        self.assertEqual(a.region_text.cget("text"), "2 region(s) extracted")
        a.mode_var.set("Manual Regions")
        a.on_mode()
        self.assertEqual(a.manual_regions, [])
        a.manual_regions.append((10, 10, 100, 100))
        a.remove_last_region()
        self.assertEqual(a.manual_regions, [])

    def trained(self, predictor):
        a = self.app
        a.preview = False
        a.registry.entries = {"E2": {"run_id": "E2_x", "seed": 1, "model": "resnet18", "val_macro_f1": 0.9}}
        a.registry._loaded = {"E2": predictor}
        a.registry.info = lambda exp: {"label": "E2 — ResNet-18", "seed": 1, "device": "cpu", "architecture": "resnet18",
                                       "run_id": "E2_x", "parameters": 1, "input_size": 224, "temperature": 1.0,
                                       "threshold": 0.8, "val_macro_f1": 0.9}
        a.model_var.set("E2 — ResNet-18")
        a.set_image(self.img)
        a.apply = None

    def test_trained_flow_decision_history_and_stale(self):
        a, p = self.app, FakePredictor("apple", 0.95)
        self.trained(p)
        a.select_product("apple")
        a.scale.set_manual(300)
        a.verify()
        self.assertEqual(a.current_decision.status, "APPROVED")
        calls = p.calls
        a.select_product("banana")                                    # selection changes: prediction reused
        self.assertEqual(p.calls, calls)
        self.assertEqual(a.current_decision.status, "PRODUCT_MISMATCH")
        self.assertIn("possible underpayment", a.price_vars["Potential difference"].get())
        a.confirm()
        a.confirm()                                                   # duplicate click
        self.assertEqual(len(a.history.rows), 1)
        a.set_image(self.img)                                         # new photograph: stale result gone
        self.assertEqual(a.metric_vars["Predicted product"].get(), "—")
        self.assertIsNone(a.current_decision.status)

    def test_trained_mixed_regions(self):
        a = self.app
        self.trained(FakePredictor("apple", 0.95))
        seq = iter(["apple", "tomato"])
        a.registry._loaded["E2"].predict = lambda im, selected_product=None: {
            **FakePredictor(next(seq), 0.95).predict(im), "latency_ms": 1.0}
        a.select_product("apple")
        a.scale.set_manual(300)
        a.mode_var.set("Manual Regions")
        a.on_mode()
        a.manual_regions[:] = [(60, 80, 220, 260), (380, 150, 560, 330)]
        a.verify()
        self.assertEqual(a.current_decision.status, "MIXED_PRODUCTS")
        self.assertIn("Object 2", a.region_text.cget("text"))


@unittest.skipUnless(HAVE_TK, "Tkinter not available")
class TestLayoutGeometry(unittest.TestCase):
    """Real Tk window: essential controls must be mapped, not squeezed and inside the Checkout tab."""

    @staticmethod
    def inside(w, anc):
        return (w.winfo_rootx() >= anc.winfo_rootx() - 1 and w.winfo_rooty() >= anc.winfo_rooty() - 1 and
                w.winfo_rootx() + w.winfo_width() <= anc.winfo_rootx() + anc.winfo_width() + 1 and
                w.winfo_rooty() + w.winfo_height() <= anc.winfo_rooty() + anc.winfo_height() + 1)

    def test_essential_controls_visible_at_three_sizes(self):
        global _TK_ROOT
        from demo.app import SmartScaleApp
        _TK_ROOT = _TK_ROOT or tk.Tk()
        a = SmartScaleApp(_TK_ROOT, preview=True)
        try:
            for source in ("Manual", "Trackpad"):
                a.source_var.set(source)
                a.on_source()
                for size in ("1100x700", "1200x760", "1350x820"):
                    _TK_ROOT.geometry(size)
                    _TK_ROOT.update_idletasks()
                    _TK_ROOT.update()
                    ess = {"start": a.camera_btn, "capture": a.capture_btn, "upload": a.upload_btn, "reset": a.reset_btn,
                           "verify": a.verify_btn, "banner": a.banner, "detect": a.detect_label}
                    ess.update({f"product_{k}": v for k, v in a.product_buttons.items()})
                    for name, w in ess.items():
                        msg = f"{name} @ {size} ({source})"
                        self.assertTrue(w.winfo_ismapped(), msg)
                        self.assertGreaterEqual(w.winfo_width(), w.winfo_reqwidth(), msg)
                        self.assertGreaterEqual(w.winfo_height(), w.winfo_reqheight(), msg)
                        self.assertTrue(self.inside(w, a.tab_checkout), msg)
                    self.assertGreaterEqual(a.canvas.winfo_height(), 150, size)       # preview stays usable
        finally:
            a.shutdown()

    def test_selected_product_is_high_contrast_and_camera_controls_enabled(self):
        global _TK_ROOT
        from demo.app import SmartScaleApp
        _TK_ROOT = _TK_ROOT or tk.Tk()
        a = SmartScaleApp(_TK_ROOT, preview=True)
        try:
            a.select_product("tomato")
            b = a.product_buttons["tomato"]
            self.assertEqual((b.cget("bg"), b.cget("fg")), ("#2563eb", "white"))
            self.assertEqual(a.product_buttons["apple"].cget("fg"), "#14213d")
            for w in (a.camera_btn, a.capture_btn, a.upload_btn, a.reset_btn):
                self.assertTrue(w.enabled)
        finally:
            a.shutdown()


if __name__ == "__main__":
    unittest.main()
