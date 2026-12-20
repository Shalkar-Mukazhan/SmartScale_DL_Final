"""SmartScale AI - Intelligent Self-Checkout System (local desktop demo).

    python -m demo.app --preview     # works now: camera, weight, regions, no AI predictions
    python -m demo.app               # after training: real frozen models E1/E2/E3

The customer's selected product never enters the neural network; it is compared with the
independent prediction afterwards (src/business.verify). Nothing is saved or uploaded.
"""
from __future__ import annotations

import argparse
import queue
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image

from demo import ui_components as ui
from demo.camera import Camera, frame_to_pil, load_image_file
from demo.checkout import (History, PredictionStore, PriceBook, RegionResult, decide, money, parse_weight_g,
                           price_summary)
from demo.engine import LABELS, ModelRegistry
from demo.multi_product import (DetectionParams, Region, canvas_box_to_image_box, classify_regions,
                                detect_regions)
from demo.scale import Calibration, ScaleModel, TrackpadReader, MANUAL, UNAVAILABLE
from src.utils import CLASS_NAMES, ROOT

HISTORY_DIR = Path(__file__).resolve().parent / "local"          # git-ignored
MODES = {"Single Product": "single", "Automatic Multi-Product": "auto", "Manual Regions": "manual"}
EXPERIMENTS = ["E1", "E2", "E3"]
SCALE_WARNING = "EXPERIMENTAL SCALE — NOT FOR COMMERCIAL MEASUREMENTS"


class SmartScaleApp:
    def __init__(self, root: tk.Tk, preview: bool = False):
        self.root = root
        self.registry = ModelRegistry()
        self.preview = preview or not self.registry.available
        self.prices = PriceBook()
        self.history = History()
        self.store = PredictionStore()
        self.scale = ScaleModel(Calibration.load())
        self.frames: queue.Queue = queue.Queue()
        self.reader = TrackpadReader(self.frames.put)
        self.camera = Camera()
        self.params = DetectionParams()
        self.image: Image.Image | None = None            # the exact image the model classifies
        self.live = False                                # show live preview (no frozen image)
        self.background: np.ndarray | None = None
        self.manual_regions: list[tuple] = []
        self._auto_regions: list[Region] = []
        self._auto_ok = True
        self.selected: str | None = None
        self.result_id = 0
        self.closing = False

        root.title("SmartScale AI — Intelligent Self-Checkout System")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1200, sw - 40)}x{min(780, sh - 100)}+20+20")
        root.minsize(1000, 640)
        ui.setup_style(root)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind_all("<Command-t>", lambda e: self.tare())
        self.root.bind_all("<Command-l>", lambda e: self.lock_weight())
        self.root.bind_all("<Key-t>", lambda e: self._plain_key(e, self.tare))
        self.root.bind_all("<Key-l>", lambda e: self._plain_key(e, self.lock_weight))
        self.refresh_all()
        root.after(100, self._tick_camera)
        root.after(100, self._tick_scale)
        if self.preview and not preview:
            messagebox.showinfo("Preview mode", self.registry.problem + "\n\nThe application continues in PREVIEW "
                                "mode: camera, weight, price and region extraction work; AI predictions do not.")

    # ================================================================== layout
    def _build(self) -> None:
        r = self.root
        r.columnconfigure(0, weight=1)
        r.rowconfigure(2, weight=1)
        head = tk.Frame(r, bg=ui.NAVY, padx=14, pady=6)
        head.grid(row=0, column=0, sticky="ew")
        tk.Label(head, text="SmartScale AI", bg=ui.NAVY, fg="white", font=(ui.FONT, 18, "bold")).pack(side="left")
        tk.Label(head, text="  Intelligent Self-Checkout System", bg=ui.NAVY, fg="#bfdbfe",
                 font=(ui.FONT, 11)).pack(side="left", pady=(5, 0))
        chips = tk.Frame(head, bg=ui.NAVY)
        chips.pack(side="right")
        self.chips = {n: ui.StatusChip(chips, n) for n in ["Camera", "Scale", "Model", "Device", "Mode"]}
        for c in self.chips.values():
            c.pack(side="left", padx=(12, 0))
        self.preview_banner = tk.Label(r, text="PREVIEW MODE — MODELS NOT TRAINED   ·   camera, weight and regions work; "
                                       "AI predictions are off", bg=ui.AMBER, fg="white", font=(ui.FONT, 11, "bold"), pady=2)
        self.preview_banner.grid(row=1, column=0, sticky="ew")
        if not self.preview:
            self.preview_banner.grid_remove()
        self.tabs = ttk.Notebook(r)
        self.tabs.grid(row=2, column=0, sticky="nsew", padx=8, pady=6)
        self.tab_checkout, self.tab_research = ttk.Frame(self.tabs), ttk.Frame(self.tabs)
        self.tab_history, self.tab_settings = ttk.Frame(self.tabs), ttk.Frame(self.tabs)
        for t, name in [(self.tab_checkout, "Checkout"), (self.tab_research, "Research"),
                        (self.tab_history, "History"), (self.tab_settings, "Settings")]:
            self.tabs.add(t, text=name)
        self._build_checkout()
        self._build_research()
        self._build_history()
        self._build_settings()

    def panel(self, parent, title: str) -> tk.Frame:
        f = tk.Frame(parent, bg=ui.PANEL, padx=10, pady=8, highlightbackground="#dbe1ec", highlightthickness=1)
        tk.Label(f, text=title, bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 13, "bold")).grid(row=0, column=0, sticky="w")
        f.columnconfigure(0, weight=1)
        return f

    def step(self, parent, row: int, text: str) -> None:
        tk.Label(parent, text=text, bg=ui.PANEL, fg=ui.BLUE, font=(ui.FONT, 11, "bold")).grid(
            row=row, column=0, sticky="w", pady=(8, 2))

    def _build_checkout(self) -> None:
        t = self.tab_checkout
        t.columnconfigure(0, weight=3, minsize=400)
        t.columnconfigure(1, weight=2, minsize=430)
        t.rowconfigure(0, weight=1)
        # ---------------- left: camera (grid: the canvas takes ONLY what the controls leave over)
        left = self.panel(t, "Product Camera")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 6))
        left.rowconfigure(1, weight=1)
        self.canvas = ui.ImageCanvas(left)
        self.canvas.grid(row=1, column=0, sticky="nsew", pady=4)
        self.canvas.on_box = self.add_manual_region
        self.canvas.bind("<Configure>", lambda e: self.draw_view())
        self.camera_msg = tk.Label(left, text="Camera off. Press Start Camera or Upload Image.", bg=ui.PANEL,
                                   fg=ui.MUTED, font=(ui.FONT, 11), anchor="w", justify="left")
        self.camera_msg.grid(row=2, column=0, sticky="ew")
        ui.autowrap(self.camera_msg, left, 20)
        controls = tk.Frame(left, bg=ui.PANEL)
        controls.grid(row=3, column=0, sticky="ew", pady=(4, 2))
        self.camera_btn = ui.Btn(controls, "Start Camera", self.toggle_camera, "primary")
        self.capture_btn = ui.Btn(controls, "Capture", self.capture)
        self.upload_btn = ui.Btn(controls, "Upload Image", self.upload)
        self.reset_btn = ui.Btn(controls, "Reset", self.reset_image)
        for i, b in enumerate([self.camera_btn, self.capture_btn, self.upload_btn, self.reset_btn]):
            b.grid(row=0, column=i, padx=(0, 5), sticky="ew")
            controls.columnconfigure(i, weight=1, uniform="cam")
        tk.Label(left, text="Recognition mode", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11)).grid(row=4, column=0, sticky="w", pady=(4, 0))
        self.mode_var = tk.StringVar(value="Single Product")
        ui.Segmented(left, list(MODES), self.mode_var, self.on_mode).grid(row=5, column=0, sticky="ew")
        self.manual_row = tk.Frame(left, bg=ui.PANEL)
        self.manual_row.grid(row=6, column=0, sticky="ew", pady=(4, 0))
        ui.Btn(self.manual_row, "Remove Last Region", self.remove_last_region, font_size=11, pady=5).pack(side="left", padx=(0, 5))
        ui.Btn(self.manual_row, "Clear Regions", self.clear_regions, font_size=11, pady=5).pack(side="left")
        self.mode_note = tk.Label(left, text="", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 10), justify="left", anchor="w")
        self.mode_note.grid(row=7, column=0, sticky="ew")
        ui.autowrap(self.mode_note, left, 20)

        # ---------------- right: steps (scrollable) + pinned action buttons
        right = self.panel(t, "Checkout")
        right.grid(row=0, column=1, sticky="nsew", pady=(0, 6))
        right.rowconfigure(1, weight=1)
        scroll = ui.ScrollFrame(right)
        scroll.grid(row=1, column=0, sticky="nsew")
        body = scroll.body
        body.columnconfigure(0, weight=1)
        self.step(body, 0, "STEP 1 — SELECT PRODUCT")
        grid = tk.Frame(body, bg=ui.PANEL)
        grid.grid(row=1, column=0, sticky="ew")
        self.product_buttons: dict[str, ui.Btn] = {}
        for i, name in enumerate(CLASS_NAMES):
            b = ui.Btn(grid, name.capitalize(), lambda n=name: self.select_product(n), font_size=11, padx=2, pady=9)
            b.grid(row=0, column=i, padx=2, sticky="ew")
            grid.columnconfigure(i, weight=1, uniform="prod")
            self.product_buttons[name] = b

        self.step(body, 2, "STEP 2 — WEIGHT")
        wrow = tk.Frame(body, bg=ui.PANEL)
        wrow.grid(row=3, column=0, sticky="ew")
        self.weight_label = tk.Label(wrow, text="— g", bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 30, "bold"))
        self.weight_label.pack(side="left")
        self.source_label = tk.Label(wrow, text="", bg=ui.GRAY, fg="white", font=(ui.FONT, 10, "bold"), padx=8, pady=2)
        self.source_label.pack(side="left", padx=10)
        self.source_var = tk.StringVar(value="Manual")
        ui.Segmented(body, ["Manual", "Trackpad"], self.source_var, self.on_source).grid(row=4, column=0, sticky="w", pady=4)
        self.scale_msg = tk.Label(body, text="", bg=ui.PANEL, fg=ui.RED, font=(ui.FONT, 11), anchor="w", justify="left")
        self.scale_msg.grid(row=5, column=0, sticky="ew")
        ui.autowrap(self.scale_msg, body, 10)
        self.weight_error = self.scale_msg                  # one line for scale messages and weight errors
        self.manual_frame = tk.Frame(body, bg=ui.PANEL)
        self.manual_frame.grid(row=6, column=0, sticky="ew")
        self.weight_entry = tk.Entry(self.manual_frame, width=8, font=(ui.FONT, 16), justify="right")
        self.weight_entry.pack(side="left")
        tk.Label(self.manual_frame, text="g", bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 14)).pack(side="left", padx=(3, 8))
        self.weight_entry.bind("<Return>", lambda e: self.apply_manual_weight())
        ui.Btn(self.manual_frame, "Apply Weight", self.apply_manual_weight, "primary", font_size=11, pady=6).pack(side="left", padx=(0, 5))
        ui.Btn(self.manual_frame, "Reset", self.reset_weight, font_size=11, pady=6).pack(side="left")
        self.track_frame = tk.Frame(body, bg=ui.PANEL)
        self.track_frame.grid(row=6, column=0, sticky="ew")
        self.sensor_status = tk.Label(self.track_frame, text="", bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 12, "bold"), anchor="w")
        self.sensor_status.grid(row=0, column=0, sticky="ew")
        self.raw_label = tk.Label(self.track_frame, text="", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11), anchor="w")
        self.raw_label.grid(row=1, column=0, sticky="ew")
        brow = tk.Frame(self.track_frame, bg=ui.PANEL)
        brow.grid(row=2, column=0, sticky="ew", pady=4)
        for i, (text, cmd) in enumerate([("Zero / Tare  ⌘T", self.tare), ("Calibrate", self.open_calibration),
                                         ("Lock Weight  ⌘L", self.lock_weight)]):
            ui.Btn(brow, text, cmd, font_size=11, pady=6).grid(row=0, column=i, padx=(0, 4), sticky="ew")
            brow.columnconfigure(i, weight=1)
        self.track_help = tk.Label(self.track_frame, text=(
            "1. Rest one finger lightly on the trackpad.\n2. Wait for the sensor reading (raw value).\n"
            "3. Press Command+T to zero the sensor.\n4. Calibrate with a known reference mass.\n"
            "5. Gently place an object.\n6. Press Command+L to lock the weight."), bg=ui.PANEL, fg=ui.MUTED,
            font=(ui.FONT, 10), justify="left", anchor="w")
        self.track_help.grid(row=3, column=0, sticky="ew")
        ui.autowrap(self.track_help, self.track_frame, 6)
        tk.Label(self.track_frame, text=SCALE_WARNING, bg=ui.PANEL, fg=ui.RED, font=(ui.FONT, 10, "bold"),
                 justify="left", anchor="w", wraplength=380).grid(row=4, column=0, sticky="ew", pady=(3, 0))
        self.track_frame.columnconfigure(0, weight=1)
        self.track_frame.grid_remove()

        self.step(body, 7, "STEP 3 — PRICE")
        self.price_vars = {k: tk.StringVar(value="—") for k in
                           ["Selected product", "Price per kg", "Selected total", "Predicted product price",
                            "Predicted total", "Potential difference"]}
        self.weight_var = tk.StringVar(value="—")
        pg = tk.Frame(body, bg=ui.PANEL)
        pg.grid(row=8, column=0, sticky="ew")
        for i, (k, v) in enumerate([("Product", self.price_vars["Selected product"]), ("Price per kg", self.price_vars["Price per kg"]),
                                    ("Weight", self.weight_var), ("Total", self.price_vars["Selected total"])]):
            tk.Label(pg, text=k, bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11), anchor="w").grid(row=i // 2 * 2, column=i % 2, sticky="w", padx=(0, 14))
            tk.Label(pg, textvariable=v, bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 14, "bold"), anchor="w").grid(row=i // 2 * 2 + 1, column=i % 2, sticky="w", padx=(0, 14))
        pg.columnconfigure((0, 1), weight=1)
        self.diff_label = tk.Label(body, text="", bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 11), anchor="w", justify="left")
        self.diff_label.grid(row=9, column=0, sticky="ew", pady=(4, 0))
        ui.autowrap(self.diff_label, body, 10)
        self.price_note = tk.Label(body, text="", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 10), anchor="w", justify="left")
        self.price_note.grid(row=10, column=0, sticky="ew")
        ui.autowrap(self.price_note, body, 10)

        # pinned: STEP 4 buttons are never inside the scroll area
        act = tk.Frame(right, bg=ui.PANEL)
        act.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        act.columnconfigure(0, weight=1)
        tk.Label(act, text="STEP 4 — VERIFICATION", bg=ui.PANEL, fg=ui.BLUE, font=(ui.FONT, 11, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        self.verify_btn = ui.Btn(act, "VERIFY PRODUCT", self.capture_and_verify, "primary", font_size=15, pady=11)
        self.verify_btn.grid(row=1, column=0, columnspan=2, sticky="ew", pady=3)
        ui.Btn(act, "NEW TRANSACTION", self.new_transaction, font_size=11, pady=7).grid(row=2, column=0, sticky="ew", padx=(0, 4))
        ui.Btn(act, "Confirm Transaction", self.confirm, font_size=11, pady=7).grid(row=2, column=1, sticky="ew")
        act.columnconfigure(1, weight=1)

        # ---------------- bottom: essential AI result only
        bottom = tk.Frame(t, bg=ui.BG)
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        self.detect_label = tk.Label(bottom, text="", bg=ui.BG, fg=ui.NAVY, font=(ui.FONT, 13, "bold"), anchor="w", justify="left")
        self.detect_label.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        ui.autowrap(self.detect_label, bottom, 10)
        self.banner = ui.Banner(bottom)
        self.banner.grid(row=1, column=0, sticky="ew")
        ui.autowrap(self.banner, bottom, 24)

    def _build_research(self) -> None:
        sf = ui.ScrollFrame(self.tab_research, bg=ui.BG)
        sf.pack(fill="both", expand=True)
        t = sf.body
        t.columnconfigure(0, weight=1)
        top = self.panel(t, "Model (frozen settings)")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.model_var = tk.StringVar(value=LABELS["E2"])
        ui.Segmented(top, [LABELS[e] for e in EXPERIMENTS], self.model_var, self.on_model).grid(row=1, column=0, sticky="w", pady=4)
        self.research_info = tk.Label(top, text="", bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 12), justify="left", anchor="w")
        self.research_info.grid(row=2, column=0, sticky="ew")
        ui.autowrap(self.research_info, top, 24)
        mid = self.panel(t, "Last analysis")
        mid.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        body = tk.Frame(mid, bg=ui.PANEL)
        body.grid(row=1, column=0, sticky="ew")
        self.metric_vars = {k: tk.StringVar(value="—") for k in
                            ["Predicted product", "Raw confidence", "Calibrated confidence", "Frozen threshold",
                             "Temperature", "Inference latency", "Device", "Model"]}
        mg = tk.Frame(body, bg=ui.PANEL)
        mg.pack(side="left", anchor="n")
        for i, (k, v) in enumerate(self.metric_vars.items()):
            tk.Label(mg, text=k, bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11)).grid(row=i, column=0, sticky="w")
            tk.Label(mg, textvariable=v, bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 12, "bold"), wraplength=300,
                     justify="left").grid(row=i, column=1, sticky="w", padx=10)
        self.bars = ui.ProbabilityBars(body, CLASS_NAMES)
        self.bars.pack(side="left", fill="x", expand=True, padx=14, anchor="n")
        self.region_text = tk.Label(body, text="", bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 11), justify="left", anchor="nw", width=30)
        self.region_text.pack(side="left", anchor="n")
        cmp_ = self.panel(t, "Compare E1 / E2 / E3 on the SAME captured image")
        cmp_.grid(row=2, column=0, sticky="ew")
        ui.Btn(cmp_, "Compare All Models", self.compare_models, "primary").grid(row=1, column=0, sticky="w", pady=4)
        cols = ("Model", "Prediction", "Raw confidence", "Calibrated confidence", "Decision", "Latency")
        self.compare_tree = ttk.Treeview(cmp_, columns=cols, show="headings", height=4)
        for c in cols:
            self.compare_tree.heading(c, text=c)
            self.compare_tree.column(c, width=130, anchor="center")
        self.compare_tree.grid(row=2, column=0, sticky="ew")
        pw = tk.Label(cmp_, text="Predicted product price / total (model-based estimate):", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11))
        pw.grid(row=3, column=0, sticky="w", pady=(6, 0))
        tk.Label(cmp_, textvariable=self.price_vars["Predicted product price"], bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 12, "bold")).grid(row=4, column=0, sticky="w")
        tk.Label(cmp_, textvariable=self.price_vars["Predicted total"], bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 12, "bold")).grid(row=5, column=0, sticky="w")
        note = tk.Label(cmp_, text="Confidence is a model estimate, not a guarantee of correctness. Real experiment metrics "
                        "are shown only after the evaluation has produced result files.", bg=ui.PANEL, fg=ui.MUTED,
                        font=(ui.FONT, 11), justify="left", anchor="w")
        note.grid(row=6, column=0, sticky="ew", pady=6)
        ui.autowrap(note, cmp_, 24)

    def _build_history(self) -> None:
        t = self.tab_history
        t.columnconfigure(0, weight=1)
        t.rowconfigure(0, weight=1)
        box = self.panel(t, "Demonstration session history (not research results; not real financial losses)")
        box.grid(row=0, column=0, sticky="nsew")
        box.rowconfigure(1, weight=1)
        cols = ("No.", "Time", "Selected", "Predicted", "Weight g", "Source", "Selected total", "Difference",
                "Decision", "Model", "Confidence")
        self.history_tree = ttk.Treeview(box, columns=cols, show="headings", height=10)
        for c in cols:
            self.history_tree.heading(c, text=c)
            self.history_tree.column(c, width=80, anchor="center", stretch=True)
        self.history_tree.grid(row=1, column=0, sticky="nsew", pady=6)
        self.history_summary = tk.Label(box, text="", bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 12), anchor="w")
        self.history_summary.grid(row=2, column=0, sticky="ew")
        row = tk.Frame(box, bg=ui.PANEL)
        row.grid(row=3, column=0, sticky="w", pady=6)
        ui.Btn(row, "Clear History", self.clear_history, font_size=11).pack(side="left", padx=(0, 6))
        ui.Btn(row, "Export CSV (local)", self.export_history, font_size=11).pack(side="left")

    def _build_settings(self) -> None:
        sf = ui.ScrollFrame(self.tab_settings, bg=ui.BG)
        sf.pack(fill="both", expand=True)
        t = sf.body
        t.columnconfigure(0, weight=1)
        box = self.panel(t, "Region extraction (Automatic Multi-Product)")
        box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.sens_var = tk.DoubleVar(value=self.params.sensitivity)
        self.area_var = tk.DoubleVar(value=100 * self.params.min_area_frac)
        self.pad_var = tk.DoubleVar(value=100 * self.params.padding_frac)
        self.split_var = tk.BooleanVar(value=False)
        for i, (text, var, lo, hi) in enumerate([("Sensitivity (colour distance from background)", self.sens_var, 8, 80),
                                                 ("Minimum region size (% of image)", self.area_var, 0.5, 15),
                                                 ("Crop padding (%)", self.pad_var, 0, 25)]):
            tk.Label(box, text=text, bg=ui.PANEL, fg=ui.NAVY, anchor="w", font=(ui.FONT, 12)).grid(row=1 + i, column=0, sticky="w")
            tk.Scale(box, variable=var, from_=lo, to=hi, resolution=0.5, orient="horizontal", length=260, bg=ui.PANEL,
                     highlightthickness=0, command=lambda v: self.on_params()).grid(row=1 + i, column=1, sticky="e")
        tk.Checkbutton(box, text="Split touching objects (watershed, experimental)", variable=self.split_var, bg=ui.PANEL,
                       fg=ui.NAVY, font=(ui.FONT, 12), command=self.on_params, activebackground=ui.PANEL).grid(row=4, column=0, sticky="w")
        r = tk.Frame(box, bg=ui.PANEL)
        r.grid(row=5, column=0, columnspan=2, sticky="w", pady=6)
        ui.Btn(r, "Capture Empty Background", self.capture_background, font_size=11).pack(side="left", padx=(0, 6))
        ui.Btn(r, "Clear Background", self.clear_background, font_size=11).pack(side="left")
        self.bg_label = tk.Label(box, text="No background reference: the image border is assumed to be plain background.",
                                 bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11), justify="left", anchor="w")
        self.bg_label.grid(row=6, column=0, columnspan=2, sticky="ew")
        ui.autowrap(self.bg_label, box, 24)
        hint = tk.Label(box, text="Background reference: capture the EMPTY scene, then place the products WITHOUT moving the "
                        "camera, and capture again. Experimental: transparent bags, reflections, overlapping or touching "
                        "objects and hands can produce wrong regions.", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11),
                        justify="left", anchor="w")
        hint.grid(row=7, column=0, columnspan=2, sticky="ew", pady=4)
        ui.autowrap(hint, box, 24)
        box.columnconfigure(1, weight=1)
        box2 = self.panel(t, "Display")
        box2.grid(row=1, column=0, sticky="ew")
        self.mirror_var = tk.BooleanVar(value=True)
        tk.Checkbutton(box2, text="Mirror the LIVE preview (the captured image and the AI input are never mirrored)",
                       variable=self.mirror_var, bg=ui.PANEL, fg=ui.NAVY, font=(ui.FONT, 12), activebackground=ui.PANEL).grid(row=1, column=0, sticky="w")

    # ================================================================== state helpers
    @property
    def mode(self) -> str:
        return MODES[self.mode_var.get()]

    @property
    def exp(self) -> str:
        return next(e for e in EXPERIMENTS if LABELS[e] == self.model_var.get())

    def m(self, value) -> str:
        return money(value, self.prices.currency, self.prices.display_currency)

    def _plain_key(self, event, action) -> None:
        if not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            action()

    def _region_sig(self) -> tuple:
        if self.mode == "manual":
            return tuple(self.manual_regions)
        if self.mode == "auto":
            return tuple(r.box for r in self._auto_regions)
        return ()

    def _key(self) -> tuple:
        return self.store.key(self.exp, self.mode, self._region_sig())

    def _model_ready(self) -> bool:
        return (not self.preview) and self.exp in self.registry.entries

    # ================================================================== camera and images
    def toggle_camera(self) -> None:
        self.stop_camera() if self.camera.running else self.start_camera()

    def start_camera(self) -> None:
        if self.camera.start():
            self.live = self.image is None
            self.camera_msg.config(text="Camera live. Press Capture to freeze a frame.", fg=ui.MUTED)
        self.refresh_header()

    def stop_camera(self) -> None:
        self.camera.stop()
        self.live = False
        self.camera_msg.config(text="Camera off. Press Start Camera or Upload Image.", fg=ui.MUTED)
        self.refresh_header()
        self.draw_view()

    def _tick_camera(self) -> None:
        if self.closing:
            return
        if self.camera.running and self.live:
            frame = self.camera.latest()
            if frame is not None:
                img = frame_to_pil(frame)
                if self.mirror_var.get():
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                self.canvas.show(img, guide=True)
        elif self.camera.error:
            self.refresh_header()
        self.root.after(40, self._tick_camera)

    def capture(self) -> bool:
        frame = self.camera.latest() if self.camera.running else None
        if frame is None:
            self.camera_msg.config(text="No camera frame. Press Start Camera, or use Upload Image.", fg=ui.RED)
            return False
        self.set_image(frame_to_pil(frame))                    # un-mirrored: exactly what the sensor saw
        return True

    def upload(self) -> None:
        path = filedialog.askopenfilename(title="Choose a photograph",
                                          filetypes=[("Images", "*.jpg *.jpeg *.png *.heic *.heif"), ("All files", "*.*")])
        if path:
            try:
                self.set_image(load_image_file(path))
            except ValueError as e:
                messagebox.showerror("Invalid image", str(e))

    def set_image(self, img: Image.Image) -> None:
        self.image, self.live = img, False
        self.manual_regions.clear()
        self._auto_regions, self._auto_ok = [], True
        self.store.new_image()
        self.camera_msg.config(text=f"Image ready ({img.width}×{img.height}). The whole image is analysed.", fg=ui.MUTED)
        self.on_mode(clear=False)
        self.refresh_all()

    def reset_image(self) -> None:
        self.image = None
        self.manual_regions.clear()
        self._auto_regions = []
        self.store.new_image()
        self.live = self.camera.running
        self.camera_msg.config(text="Camera live" if self.live else "Camera off", fg=ui.MUTED)
        self.refresh_all()

    def draw_view(self) -> None:
        if self.live and self.image is None:
            return
        boxes = None
        if self.image is not None:
            boxes = (self.manual_regions if self.mode == "manual" else [r.box for r in self._auto_regions]
                     if self.mode == "auto" else None)
        self.canvas.draw_enabled = self.mode == "manual" and self.image is not None
        self.canvas.show(self.image, boxes=boxes,
                         message="No image.\nStart the camera and press Capture, or Upload Image.")

    def capture_background(self) -> None:
        frame = self.camera.latest() if self.camera.running else None
        if frame is None:
            messagebox.showinfo("Background", "Start the camera first, with the EMPTY scene in view.")
            return
        self.background = np.asarray(frame_to_pil(frame))
        self.bg_label.config(text="Background reference captured. Keep the camera still.", fg=ui.GREEN)
        self.on_params()

    def clear_background(self) -> None:
        self.background = None
        self.bg_label.config(text="No background reference: the image border is assumed to be plain background.", fg=ui.MUTED)
        self.on_params()

    # ================================================================== modes / regions
    def on_mode(self, clear: bool = True) -> None:
        notes = {"single": "Single Product: the whole image is classified as one product.",
                 "auto": "EXPERIMENTAL automatic extraction (OpenCV). Needs a plain background; each region is "
                         "classified separately.",
                 "manual": "MANUAL REGION SELECTION: drag on the image to draw boxes; each box is classified separately."}
        self.mode_note.config(text=notes[self.mode])
        if self.mode == "manual":
            self.manual_row.grid()
        else:
            self.manual_row.grid_remove()
        if self.mode == "auto" and self.image is not None:
            self.run_detection()
        self.store.clear()
        self.refresh_all()

    def run_detection(self) -> None:
        bg = self.background if (self.background is not None and self.image is not None
                                 and self.background.shape[:2] == (self.image.height, self.image.width)) else None
        det = detect_regions(np.asarray(self.image), self.params, bg)
        self._auto_regions, self._auto_ok = det.regions, det.reliable
        self.camera_msg.config(text=f"{len(det.regions)} region(s) found" + ("" if det.reliable else f" — unreliable: {det.reason}"),
                               fg=ui.MUTED if det.reliable else ui.AMBER)

    def on_params(self) -> None:
        self.params = DetectionParams(sensitivity=self.sens_var.get(), min_area_frac=self.area_var.get() / 100,
                                      padding_frac=self.pad_var.get() / 100, split_touching=self.split_var.get())
        self.store.clear()
        if self.mode == "auto" and self.image is not None:
            self.run_detection()
        self.refresh_all()

    def add_manual_region(self, c0, c1) -> None:
        if self.image is None or self.canvas.geom is None:
            return
        box = canvas_box_to_image_box(c0, c1, self.canvas.geom)
        if box is None:
            self.camera_msg.config(text="Region too small or outside the image: ignored.", fg=ui.AMBER)
            return
        self.manual_regions.append(box)
        self.refresh_all()

    def remove_last_region(self) -> None:
        if self.manual_regions:
            self.manual_regions.pop()
            self.refresh_all()

    def clear_regions(self) -> None:
        self.manual_regions.clear()
        self.refresh_all()

    # ================================================================== product and weight
    def select_product(self, name: str) -> None:
        self.selected = name
        self.refresh_all()                                    # reuses the stored prediction if still valid

    def on_model(self) -> None:
        self.refresh_all()

    def apply_manual_weight(self) -> None:
        try:
            grams = parse_weight_g(self.weight_entry.get())
        except ValueError as e:
            self.weight_error.config(text=str(e))
            return
        self.weight_error.config(text="")
        self.scale.set_manual(grams)
        self.refresh_all()

    def reset_weight(self) -> None:
        self.scale.reset_weight()
        self.weight_entry.delete(0, "end")
        self.weight_error.config(text="")
        self.refresh_all()

    def on_source(self) -> None:
        """Manual / Trackpad selector: the trackpad helper runs only while 'Trackpad' is selected."""
        self.scale_msg.config(text="")
        if self.source_var.get() == "Trackpad":
            self.manual_frame.grid_remove()
            self.track_frame.grid()
            self.scale.set_sensor_enabled(True)
            if not self.reader.start():
                self.scale.set_sensor_enabled(False)
                self.source_var.set("Manual")
                self.manual_frame.grid()
                self.track_frame.grid_remove()
                self.scale_msg.config(text=f"Trackpad sensor unavailable: {self.reader.error or 'helper failed'}. Use manual weight.")
        else:
            self.reader.stop()
            self.scale.set_sensor_enabled(False)
            self.track_frame.grid_remove()
            self.manual_frame.grid()
        self.refresh_all()

    def tare(self) -> None:
        self.scale_msg.config(text=self.scale.tare())
        self.refresh_header()

    def lock_weight(self) -> None:
        self.scale_msg.config(text=self.scale.lock())
        self.refresh_all()

    def _tick_scale(self) -> None:
        if self.closing:
            return
        changed = False
        try:
            while True:
                self.scale.feed(self.frames.get_nowait())
                changed = True
        except queue.Empty:
            pass
        if changed:
            self.refresh_weight(decision=False)
        self.root.after(80, self._tick_scale)

    def open_calibration(self) -> None:
        if not self.scale.sensor_enabled:
            messagebox.showinfo("Calibration", "Enable the experimental trackpad scale first.")
            return
        win = tk.Toplevel(self.root, bg=ui.PANEL, padx=16, pady=12)
        win.title("Calibrate trackpad scale")
        text = ("Calibration needs a REAL object of known mass (e.g. a sealed 100 g weight or a calibrated item).\n\n"
                "1. Rest one finger lightly, keep it still, press Zero / Tare.\n"
                "2. Keep the finger there and gently place the reference object on the trackpad.\n"
                "3. Wait for 'Stable reading', enter the true mass in grams, press Add measurement.\n"
                "4. Repeat with other masses if you have them, then press Apply calibration.\n\n"
                + SCALE_WARNING)
        tk.Label(win, text=text, bg=ui.PANEL, fg=ui.NAVY, justify="left", font=(ui.FONT, 12)).pack(anchor="w")
        pairs: list[tuple[float, float]] = []
        entry = tk.Entry(win, width=10, font=(ui.FONT, 14))
        entry.pack(anchor="w", pady=6)
        info = tk.Label(win, text="No measurements yet.", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11))
        info.pack(anchor="w")

        def add():
            try:
                mass = parse_weight_g(entry.get())
                if self.scale.raw is None or not self.scale.detector.stable:
                    raise ValueError("Reading is not stable (or no finger contact).")
                pairs.append((mass, self.scale.raw))
                info.config(text=f"{len(pairs)} measurement(s): " + ", ".join(f"{m:g} g" for m, _ in pairs), fg=ui.NAVY)
            except ValueError as e:
                info.config(text=str(e), fg=ui.RED)

        def apply():
            try:
                self.scale.calibrate(pairs)
                self.scale.calibration.save()
                info.config(text="Calibration stored (this device only).", fg=ui.GREEN)
                self.refresh_all()
            except ValueError as e:
                info.config(text=str(e), fg=ui.RED)

        def reset():
            self.scale.reset_calibration()
            pairs.clear()
            info.config(text="Calibration reset.", fg=ui.NAVY)
            self.refresh_all()

        row = tk.Frame(win, bg=ui.PANEL)
        row.pack(anchor="w", pady=6)
        ui.button(row, "Add measurement", add).pack(side="left", padx=(0, 6))
        ui.button(row, "Apply calibration", apply, primary=True).pack(side="left", padx=(0, 6))
        ui.button(row, "Reset calibration", reset).pack(side="left")

    # ================================================================== verification
    def capture_and_verify(self) -> None:
        if self.image is None or self.live:
            if not self.capture():
                return
        self.verify()

    def verify(self) -> None:
        if self.image is None:
            self.banner.set(None, "No image. Capture or upload a photograph first.")
            return
        if self.mode == "auto":
            self.run_detection()
        regions = self._regions_for_mode()
        key = self._key()
        if self._model_ready():
            pad = self.params.padding_frac if self.mode == "auto" else 0.0
            self.banner.set(None, "Analysing…")
            self.root.update_idletasks()
            try:
                preds = classify_regions(self.registry.predictor(self.exp), self.image, regions, pad)
            except Exception as e:                                # noqa: BLE001
                self.banner.set(None, f"Model error: {type(e).__name__}. Switch to preview or check the checkpoint.")
                return
            self.store.put(key, {"preds": preds, "seg_ok": self._auto_ok if self.mode == "auto" else True})
        else:
            self.store.put(key, {"preds": None, "n_regions": len(regions), "seg_ok": self._auto_ok})
        self.refresh_all()

    def _regions_for_mode(self) -> list[Region]:
        if self.mode == "single":
            return [Region((0, 0, self.image.width, self.image.height), source="whole image")]
        if self.mode == "auto":
            return self._auto_regions
        return [Region(b, source="manual") for b in self.manual_regions]

    def compare_models(self) -> None:
        for i in self.compare_tree.get_children():
            self.compare_tree.delete(i)
        if self.image is None:
            self.compare_tree.insert("", "end", values=("—", "Capture or upload an image first", "", "", "", ""))
            return
        weight = self.scale.weight_g
        for exp in EXPERIMENTS:
            if self.preview or exp not in self.registry.entries:
                self.compare_tree.insert("", "end", values=(LABELS[exp], "Model not trained", "unavailable",
                                                            "unavailable", "Verification disabled", "—"))
                continue
            p = self.registry.predictor(exp).predict(self.image)             # same image for every model
            d = decide(self.selected, [RegionResult(p["predicted_product"], p["calibrated_confidence"], p["threshold"])], weight)
            self.compare_tree.insert("", "end", values=(LABELS[exp], p["predicted_product"].capitalize(),
                                                        f"{p['raw_confidence']:.3f}", f"{p['calibrated_confidence']:.3f}",
                                                        d.status or "n/a (select product, weight)", f"{p['latency_ms']:.1f} ms"))

    def confirm(self) -> None:
        stored = self.store.get(self._key())
        if not stored or not stored.get("preds") or self.current_decision.status is None:
            messagebox.showinfo("Confirm", "Nothing verified to confirm yet.")
            return
        preds, d = stored["preds"], self.current_decision
        ps = price_summary(self.selected, self._single_prediction(preds), self.scale.weight_g, self.prices)
        added = self.history.add(self.result_id, {
            "selected": self.selected, "predicted": ", ".join(sorted({p["predicted_product"] for p in preds})),
            "weight_g": round(self.scale.weight_g, 1), "weight_source": self.scale.source,
            "selected_total": self.m(ps["selected_total"]),
            "potential_difference": self.m(ps["difference"]),
            "decision": d.status, "model": self.exp, "confidence": f"{min(p['calibrated_confidence'] for p in preds):.3f}"})
        if not added:
            messagebox.showinfo("Confirm", "This verification result was already added to the history.")
        self.refresh_history()

    def new_transaction(self) -> None:
        """Clear image, product, weight and results for the next customer (history is kept)."""
        self.reset_image()
        self.selected = None
        self.scale.reset_weight()
        self.weight_entry.delete(0, "end")
        self.scale_msg.config(text="")
        self.refresh_all()

    def clear_history(self) -> None:
        self.history.clear()
        self.refresh_history()

    def export_history(self) -> None:
        if not self.history.rows:
            messagebox.showinfo("Export", "History is empty.")
            return
        path = self.history.export_csv(HISTORY_DIR)
        messagebox.showinfo("Export", f"Saved to demo/local/{path.name} (git-ignored; no photographs, no personal data).")

    # ================================================================== rendering
    current_decision = None

    def _single_prediction(self, preds) -> str | None:
        names = {p["predicted_product"] for p in preds}
        return next(iter(names)) if len(names) == 1 else None

    def refresh_all(self) -> None:
        self.draw_view()
        self.refresh_header()
        self.refresh_weight(decision=True)
        self.refresh_research()
        self.refresh_history()
        for n, b in self.product_buttons.items():
            sel = n == self.selected
            b.set_style("selected" if sel else "secondary")

    def refresh_header(self) -> None:
        cam = self.camera
        self.chips["Camera"].set("on" if cam.running else ("error" if cam.error else "off"),
                                 ui.GREEN if cam.running else (ui.RED if cam.error else ui.GRAY))
        if cam.error:
            self.camera_msg.config(text=cam.error, fg=ui.RED)
        self.camera_btn.config(text="Stop Camera" if cam.running else "Start Camera")
        self.camera_btn.set_style("secondary" if cam.running else "primary")
        self.chips["Scale"].set(self.scale.source, ui.GREEN if self.scale.source == "TRACKPAD" else
                                ui.BLUE if self.scale.source == MANUAL else ui.GRAY)
        if self.preview:
            self.chips["Model"].set("not trained", ui.AMBER)
            self.chips["Mode"].set("PREVIEW", ui.AMBER)
            self.chips["Device"].set("—", ui.GRAY)
        else:
            self.chips["Model"].set(self.exp if self._model_ready() else "unavailable", ui.GREEN if self._model_ready() else ui.RED)
            self.chips["Mode"].set("TRAINED", ui.GREEN)
            dev = str(self.registry.predictor(self.exp).device) if self._model_ready() and self.exp in self.registry._loaded else "—"
            self.chips["Device"].set(dev, ui.BLUE)

    def refresh_weight(self, decision: bool) -> None:
        s = self.scale
        w = s.weight_g
        if w is not None:
            self.weight_label.config(text=f"{w:,.1f} g")
        else:
            live = s.live_grams()
            if live is not None:
                self.weight_label.config(text=f"{live:,.1f} g (live)")
            elif s.raw is not None:
                self.weight_label.config(text=f"raw {s.raw:.1f}")          # uncalibrated: NOT grams
            else:
                self.weight_label.config(text="— g")
        colour = {"TRACKPAD": ui.GREEN, "MANUAL": ui.BLUE, "UNAVAILABLE": ui.GRAY}[s.source]
        self.source_label.config(text=s.source, bg=colour)
        self.weight_var.set(f"{w:,.1f} g" if w is not None else "—")
        self.sensor_status.config(text=f"Sensor: {s.status()}")
        if s.last_raw is not None:
            self.raw_label.config(text=f"Raw sensor reading: {s.last_raw:.2f}" + ("" if s.touches else "  (no touch)"))
        else:
            self.raw_label.config(text="Raw sensor reading: —")
        self.verify_btn.set_enabled(True)
        if decision:
            self.refresh_decision()

    def refresh_decision(self) -> None:
        stored = self.store.get(self._key()) if self.image is not None else None
        sel = self.selected
        self.price_vars["Selected product"].set(sel.capitalize() if sel else "—")
        self.price_vars["Price per kg"].set(self.m(self.prices.per_kg[sel]) if sel else "—")
        self.price_note.config(text="DEMO prices are simulated placeholders; amounts are model-based estimates."
                               if self.prices.simulated else "Amounts are model-based estimates.")
        weight = self.scale.weight_g
        preds = stored.get("preds") if stored else None
        pred_name = self._single_prediction(preds) if preds else None
        ps = price_summary(sel, pred_name, weight, self.prices) if sel else {"selected_total": None, "predicted_total": None,
                                                                          "difference": None, "kind": "none"}
        self.price_vars["Selected total"].set(self.m(ps["selected_total"]))
        self.price_vars["Predicted product price"].set(self.m(self.prices.per_kg[pred_name]) if pred_name else "—")
        self.price_vars["Predicted total"].set(self.m(ps["predicted_total"]))
        self.price_vars["Potential difference"].set(
            "—" if ps["difference"] is None else f"{self.m(abs(ps['difference']))} ({ps['kind']})")
        self.result_id += 1
        for v in self.metric_vars.values():
            v.set("—")
        self.bars.show(None)
        self.region_text.config(text="")
        self.diff_label.config(text="" if ps["difference"] is None else
                               f"Potential price difference: {self.m(abs(ps['difference']))} ({ps['kind']})")
        self.current_decision = decide(None, [], None)
        if stored is None:
            self.detect_label.config(text="Detected product: —")
            if self.image is None:
                self.banner.set(None, "Capture or upload an image, select a product and enter a weight.")
            else:
                self.banner.set(None, "Press VERIFY PRODUCT (the image, model, mode or regions changed).")
            self.metric_vars["Model"].set(LABELS[self.exp] + ("" if self._model_ready() else " (not trained)"))
            return
        if preds is None:                                          # PREVIEW: honest, no fake prediction
            self.metric_vars["Predicted product"].set("Model not trained — prediction unavailable")
            for k in ["Raw confidence", "Calibrated confidence", "Frozen threshold", "Temperature"]:
                self.metric_vars[k].set("unavailable")
            self.metric_vars["Model"].set(LABELS[self.exp] + " (not trained)")
            n = stored["n_regions"]
            self.region_text.config(text=f"{n} region(s) extracted" if self.mode != "single" else "")
            self.detect_label.config(text="Detected product: model not trained" +
                                     (f"   ·   {n} region(s) found" if self.mode != "single" else ""))
            self.banner.set(None, "PREVIEW MODE — verification disabled (model not trained)")
            return
        results = [RegionResult(p["predicted_product"], p["calibrated_confidence"], p["threshold"], p["region_id"]) for p in preds]
        d = decide(sel, results, weight, stored["seg_ok"])
        self.current_decision = d
        names = sorted({p["predicted_product"] for p in preds})
        self.metric_vars["Predicted product"].set(", ".join(n.capitalize() for n in names) if preds else "none")
        if preds:
            first = min(preds, key=lambda p: p["calibrated_confidence"])
            self.metric_vars["Raw confidence"].set(f"{first['raw_confidence']:.3f}")
            self.metric_vars["Calibrated confidence"].set(f"{first['calibrated_confidence']:.3f}")
            self.metric_vars["Frozen threshold"].set(f"{first['threshold']:.2f}")
            self.metric_vars["Inference latency"].set(f"{sum(p['latency_ms'] for p in preds):.1f} ms")
            info = self.registry.info(self.exp)
            self.metric_vars["Temperature"].set(f"{info['temperature']:.3f}")
            self.metric_vars["Device"].set(str(info["device"]))
            self.metric_vars["Model"].set(f"{info['label']} · seed {info['seed']}")
            if len(preds) == 1:
                self.bars.show(preds[0]["probabilities"], preds[0]["predicted_product"])
            self.detect_label.config(text="Detected product: " + ", ".join(n.capitalize() for n in names) +
                                     f"   ·   Calibrated confidence: {100 * first['calibrated_confidence']:.1f}%")
        else:
            self.detect_label.config(text="Detected product: none")
        if len(preds) > 1 or self.mode != "single":
            self.region_text.config(text="\n".join(
                f"Object {p['region_id']} — {p['predicted_product'].capitalize()} — {100 * p['calibrated_confidence']:.1f}%"
                + ("" if p["calibrated_confidence"] >= p["threshold"] else " (uncertain)") for p in preds))
        self.banner.set(d.status, d.message + (f"\n{d.detail}" if d.detail else ""))

    def refresh_research(self) -> None:
        if self.preview or not self._model_ready():
            self.research_info.config(text=f"{LABELS[self.exp]}\nModel not trained — no frozen temperature, threshold or "
                                           "checkpoint yet.\n" + (self.registry.problem or ""))
            return
        i = self.registry.info(self.exp)
        f1 = "n/a" if i["val_macro_f1"] is None else f"{i['val_macro_f1']:.3f}"
        self.research_info.config(text=(
            f"{i['label']}   (architecture {i['architecture']}, run {i['run_id']}, seed {i['seed']})\n"
            f"Trainable parameters: {i['parameters']:,}   Input size: {i['input_size']}×{i['input_size']}   Device: {i['device']}\n"
            f"Temperature (frozen, validation): {i['temperature']:.3f}   Acceptance threshold (frozen): {i['threshold']:.2f}\n"
            f"Demonstration seed chosen by best VALIDATION macro-F1: {f1}"))

    def refresh_history(self) -> None:
        for i in self.history_tree.get_children():
            self.history_tree.delete(i)
        for r in self.history.rows:
            self.history_tree.insert("", "end", values=(r["number"], r["time"], r["selected"], r["predicted"], r["weight_g"],
                                                        r["weight_source"], r["selected_total"], r["potential_difference"],
                                                        r["decision"], r["model"], r["confidence"]))
        c = self.history.counts()
        self.history_summary.config(text=f"Approved {c['approved']}   ·   Mismatches {c['mismatch']}   ·   "
                                         f"Manual reviews {c['manual_review']}   ·   Mixed-product warnings {c['mixed']}")

    # ================================================================== shutdown
    def shutdown(self) -> None:
        """Release camera and sensor helper, remove all widgets (the Tk root stays alive)."""
        self.closing = True
        self.camera.stop()
        self.reader.stop()
        for w in self.root.winfo_children():
            w.destroy()

    def close(self) -> None:
        self.shutdown()
        self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SmartScale AI desktop demo")
    ap.add_argument("--preview", action="store_true", help="run without trained models (no AI predictions)")
    ap.add_argument("--selftest", action="store_true", help="open the window, process events for 1 s, close")
    args = ap.parse_args(argv)
    root = tk.Tk()
    app = SmartScaleApp(root, preview=args.preview)
    if args.selftest:
        root.after(1000, app.close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
