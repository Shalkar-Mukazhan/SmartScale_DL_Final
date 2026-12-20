"""SmartScale AI - Intelligent Self-Checkout System (local desktop demo, DSSC5113).

    .venv/bin/python -m demo.app               # real frozen models E1/E2/E3 (weights/ + results/frozen/)
    .venv/bin/python -m demo.app --preview     # no AI predictions (camera, weight, price, regions work)
    .venv/bin/python -m demo.app --selftest    # open the window, process events for 1 s, close

The customer's selected product never enters the neural network; it is compared with the
independent prediction afterwards (demo.checkout.decide -> src.business.verify).
Camera frames stay in memory: nothing is saved or uploaded. The camera starts only when the
user presses Start Camera.
"""
from __future__ import annotations

import argparse
import queue
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from demo import ui_components as ui
from demo.camera import Camera, frame_to_pil, load_image_file
from demo.checkout import (History, PredictionStore, PriceBook, RegionResult, decide, money, money_difference,
                           parse_weight_g, price_summary)
from demo.engine import LABELS, ModelRegistry
from demo.multi_product import (DetectionParams, Region, canvas_box_to_image_box, classify_regions,
                                detect_regions, frame_vs_crop, pad_box)
from demo.scale import (LIVE, LOCKED, NO_CONTACT, NO_SENSOR, RAW, Calibration, ScaleModel, TrackpadReader)
from src.utils import CLASS_NAMES

AUTHOR = "Shalkar Mukazhan"
HISTORY_DIR = Path(__file__).resolve().parent / "local"          # git-ignored
MODES = {"Single Product": "single", "Automatic Multi-Product": "auto", "Manual Regions": "manual"}
EXPERIMENTS = ["E1", "E2", "E3"]
TABS = ["Checkout", "Research", "History", "Settings"]
MIN_W, MIN_H = 1000, 640
SCALE_WARNING = "Experimental scale — not for commercial measurements."
INPUT_NOTE = "letterboxed to 224×224, ImageNet normalisation (same preprocessing as the research)"


def pct(p: float) -> str:
    """Probability as a percentage; never shows 100.0 % for a value below 1 (or 0.0 % above 0)."""
    if 0.999 <= p < 1.0:
        return "> 99.9%"
    if 0.0 < p < 0.0005:
        return "< 0.1%"
    return f"{100 * p:.1f}%"


class SmartScaleApp:
    def __init__(self, root: tk.Tk, preview: bool = False):
        self.root = root
        self.registry = ModelRegistry()
        self.preview = preview or not self.registry.available
        self.forced_preview = preview
        self.prices = PriceBook()
        self.history = History()
        self.store = PredictionStore()
        self.scale = ScaleModel(Calibration.load())
        self.frames: queue.Queue = queue.Queue()
        self.reader = TrackpadReader(self.frames.put)
        self.camera = Camera()
        self.params = DetectionParams()
        self.image: Image.Image | None = None            # the exact (un-mirrored) image the model classifies
        self.image_source = ""                           # "camera" or "upload"
        self.live = False                                # showing the live preview (no frozen image)
        self.background: np.ndarray | None = None
        self.manual_regions: list[tuple] = []
        self._auto_regions: list[Region] = []
        self._auto_ok = True
        self.selected: str | None = None
        self.verify_id = 0                               # one id per VERIFY press (history uses it)
        self.confirmed_id: int | None = None
        self.compare_rows: list[dict] | None = None
        self.compare_key = None
        self.current_decision = decide(None, [], None)
        self.closing = False
        self._after: dict[str, str] = {}
        self._diag_window = None

        root.title(f"SmartScale AI — Intelligent Self-Checkout · {AUTHOR}")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1200, sw - 40)}x{min(760, sh - 90)}+20+20")
        root.minsize(min(MIN_W, sw - 40), min(MIN_H, sh - 90))  # smaller screens: the page scrolls
        ui.setup_style(root)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        try:
            root.createcommand("::tk::mac::Quit", self.close)  # Cmd+Q releases camera and helper too
        except tk.TclError:
            pass
        root.bind_all("<Command-t>", lambda e: self.tare())
        root.bind_all("<Command-l>", lambda e: self.lock_weight())
        root.bind_all("<Key-t>", lambda e: self._plain_key(e, self.tare))
        root.bind_all("<Key-l>", lambda e: self._plain_key(e, self.lock_weight))
        self.show_tab("Checkout")
        self.refresh_all()
        self._schedule("camera", 100, self._tick_camera)
        self._schedule("scale", 100, self._tick_scale)

    # ================================================================== timers
    def _schedule(self, name: str, ms: int, fn) -> None:
        if not self.closing:
            self._after[name] = self.root.after(ms, fn)

    # ================================================================== layout
    def _build(self) -> None:
        r = self.root
        r.columnconfigure(0, weight=1)
        r.rowconfigure(0, weight=1)
        self.viewport = ui.Viewport(r, MIN_W, MIN_H)
        self.viewport.grid(row=0, column=0, sticky="nsew")
        page = self.viewport.page
        page.columnconfigure(0, weight=1)
        page.rowconfigure(2, weight=1)

        head = tk.Frame(page, bg=ui.HEADER, padx=16, pady=8)
        head.grid(row=0, column=0, sticky="ew")
        tk.Label(head, text="SmartScale AI", bg=ui.HEADER, fg="white", font=(ui.FONT, 18, "bold")).pack(side="left")
        tk.Label(head, text=f"   Intelligent Self-Checkout  ·  {AUTHOR}", bg=ui.HEADER, fg=ui.HEADER_SUB,
                 font=(ui.FONT, 12)).pack(side="left", pady=(4, 0))
        chips = tk.Frame(head, bg=ui.HEADER)
        chips.pack(side="right")
        self.chips = {n: ui.StatusChip(chips, n) for n in ["Camera", "Scale", "Model", "Device"]}
        for c in self.chips.values():
            c.pack(side="left", padx=(14, 0))

        bar = tk.Frame(page, bg=ui.BG, padx=12)
        bar.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.tabbar = ui.TabBar(bar, TABS, self.show_tab)
        self.tabbar.pack(side="left")
        self.preview_note = tk.Label(bar, text="", bg=ui.BG, fg=ui.AMBER, font=(ui.FONT, 11, "bold"))
        self.preview_note.pack(side="right")

        self.content = tk.Frame(page, bg=ui.BG, padx=12, pady=8)
        self.content.grid(row=2, column=0, sticky="nsew")
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)
        self.tab_checkout, self.tab_research = tk.Frame(self.content, bg=ui.BG), tk.Frame(self.content, bg=ui.BG)
        self.tab_history, self.tab_settings = tk.Frame(self.content, bg=ui.BG), tk.Frame(self.content, bg=ui.BG)
        self.tab_frames = dict(zip(TABS, [self.tab_checkout, self.tab_research, self.tab_history, self.tab_settings]))
        for f in self.tab_frames.values():
            f.grid(row=0, column=0, sticky="nsew")
        self._build_checkout()
        self._build_research()
        self._build_history()
        self._build_settings()

    def show_tab(self, name: str) -> None:
        for n, f in self.tab_frames.items():
            (f.grid() if n == name else f.grid_remove())
        if self.tabbar.active != name:
            self.tabbar.select(name)

    def _label(self, parent, text="", size=12, colour=None, bold=False, **kw) -> tk.Label:
        kw.setdefault("anchor", "w")
        kw.setdefault("justify", "left")
        return tk.Label(parent, text=text, bg=ui._bg_of(parent), fg=colour or ui.TEXT,
                        font=(ui.FONT, size, "bold" if bold else "normal"), **kw)

    # ------------------------------------------------------------------ Checkout
    def _build_checkout(self) -> None:
        t = self.tab_checkout
        t.columnconfigure(0, weight=3, minsize=500)       # 500 + 450 + gap fit the 1000 px minimum
        t.columnconfigure(1, weight=2, minsize=450)
        t.rowconfigure(0, weight=1)

        # ---- left: camera
        left = ui.Card(t)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=1)
        self.canvas = ui.ImageCanvas(left)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.on_box = self.add_manual_region
        self.canvas.bind("<Configure>", lambda e: self.draw_view())
        self.camera_msg = self._label(left, "Camera off. Press Start Camera or Upload Image.", 11, ui.MUTED)
        self.camera_msg.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ui.autowrap(self.camera_msg, left, 26)
        controls = tk.Frame(left, bg=ui.PANEL)
        controls.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.camera_btn = ui.Btn(controls, "Start Camera", self.toggle_camera, "primary", font_size=11, padx=8)
        self.capture_btn = ui.Btn(controls, "Capture", self.capture, font_size=11, padx=8)
        self.upload_btn = ui.Btn(controls, "Upload Image", self.upload, font_size=11, padx=8)
        self.reset_btn = ui.Btn(controls, "Reset", self.reset_image, font_size=11, padx=8)
        for i, b in enumerate([self.camera_btn, self.capture_btn, self.upload_btn, self.reset_btn]):
            b.grid(row=0, column=i, padx=(0, 4), sticky="ew")
            controls.columnconfigure(i, weight=1, uniform="cam")
        self.mode_var = tk.StringVar(value="Single Product")
        ui.Segmented(left, list(MODES), self.mode_var, self.on_mode, padx=6).grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.manual_row = tk.Frame(left, bg=ui.PANEL)
        self.manual_row.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        ui.Btn(self.manual_row, "Remove Last Region", self.remove_last_region, font_size=11, pady=4).pack(side="left", padx=(0, 4))
        ui.Btn(self.manual_row, "Clear Regions", self.clear_regions, font_size=11, pady=4).pack(side="left", padx=(0, 4))
        self.diag_btn = ui.Btn(self.manual_row, "Frame vs crop", self.open_frame_vs_crop, font_size=11, pady=4)
        self.diag_btn.pack(side="left")
        self.mode_note = self._label(left, "", 11, ui.MUTED)
        self.mode_note.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        ui.autowrap(self.mode_note, left, 26)

        # ---- right: steps (scrollable) + pinned total and actions
        right = ui.Card(t, pad=(12, 8))
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        scroll = ui.ScrollFrame(right)
        scroll.grid(row=0, column=0, sticky="nsew")
        body = scroll.body
        body.columnconfigure(0, weight=1)

        ui.section(body, "1 · Product (your selection)").grid(row=0, column=0, sticky="w")
        grid = tk.Frame(body, bg=ui.PANEL)
        grid.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.product_buttons: dict[str, ui.Btn] = {}
        self.ai_marks: dict[str, tk.Label] = {}
        for i, name in enumerate(CLASS_NAMES):
            b = ui.Btn(grid, name.capitalize(), lambda n=name: self.select_product(n), font_size=11, padx=0, pady=8)
            b.grid(row=0, column=i, padx=2, sticky="ew")
            mark = tk.Label(grid, text=" ", bg=ui.PANEL, fg=ui.AI, font=(ui.FONT, 10, "bold"))
            mark.grid(row=1, column=i)
            grid.columnconfigure(i, weight=1, uniform="prod")
            self.product_buttons[name], self.ai_marks[name] = b, mark
        self.selection_label = self._label(body, "", 11, ui.MUTED)
        self.selection_label.grid(row=2, column=0, sticky="ew")
        ui.autowrap(self.selection_label, body, 12)

        ui.section(body, "2 · Weight").grid(row=3, column=0, sticky="w", pady=(10, 0))
        wtop = tk.Frame(body, bg=ui.PANEL)
        wtop.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.source_var = tk.StringVar(value="Manual")
        ui.Segmented(wtop, ["Manual", "Trackpad"], self.source_var, self.on_source).pack(side="left")
        self.source_label = ui.Badge(wtop, "MANUAL", ui.ACCENT)
        self.source_label.pack(side="right")
        self.weight_label = self._label(body, "— g", 26, bold=True)
        self.weight_label.grid(row=5, column=0, sticky="w", pady=(4, 0))
        self.weight_state = self._label(body, "", 11, ui.MUTED)
        self.weight_state.grid(row=6, column=0, sticky="ew")
        ui.autowrap(self.weight_state, body, 12)
        self.manual_frame = tk.Frame(body, bg=ui.PANEL)
        self.manual_frame.grid(row=7, column=0, sticky="ew", pady=(4, 0))
        self.weight_entry = tk.Entry(self.manual_frame, width=9, font=(ui.FONT, 15), justify="right", bg=ui.PANEL,
                                     fg=ui.TEXT, insertbackground=ui.TEXT, relief="solid", bd=1,
                                     highlightthickness=2, highlightcolor=ui.FOCUS, highlightbackground=ui.BORDER)
        self.weight_entry.pack(side="left")
        self._label(self.manual_frame, "g", 14).pack(side="left", padx=(4, 8))
        self.weight_entry.bind("<Return>", lambda e: self.apply_manual_weight())
        self.weight_entry.bind("<KeyRelease>", self.on_weight_typing)
        ui.Btn(self.manual_frame, "Apply Weight", self.apply_manual_weight, "primary", font_size=11, pady=5).pack(side="left", padx=(0, 4))
        ui.Btn(self.manual_frame, "Clear", self.reset_weight, font_size=11, pady=5).pack(side="left")
        self.track_frame = tk.Frame(body, bg=ui.PANEL)
        self.track_frame.grid(row=7, column=0, sticky="ew", pady=(4, 0))
        self.track_frame.columnconfigure(0, weight=1)
        self.raw_label = self._label(self.track_frame, "", 11, ui.MUTED)
        self.raw_label.grid(row=0, column=0, sticky="ew")
        brow = tk.Frame(self.track_frame, bg=ui.PANEL)
        brow.grid(row=1, column=0, sticky="ew", pady=4)
        for i, (text, cmd) in enumerate([("Zero / Tare ⌘T", self.tare), ("Calibrate", self.open_calibration),
                                         ("Lock Weight ⌘L", self.lock_weight)]):
            ui.Btn(brow, text, cmd, font_size=11, pady=5).grid(row=0, column=i, padx=(0, 4), sticky="ew")
            brow.columnconfigure(i, weight=1)
        self.track_help = self._label(self.track_frame, "Rest one finger lightly → ⌘T zero → Calibrate once with a "
                                      "known mass → place the object → ⌘L lock. " + SCALE_WARNING, 10, ui.MUTED)
        self.track_help.grid(row=2, column=0, sticky="ew")
        ui.autowrap(self.track_help, self.track_frame, 6)
        self.track_frame.grid_remove()
        self.scale_msg = self._label(body, "", 11, ui.RED)
        self.scale_msg.grid(row=8, column=0, sticky="ew")
        ui.autowrap(self.scale_msg, body, 12)
        self.weight_error = self.scale_msg               # one line for weight errors and scale messages

        ui.section(body, "3 · Price").grid(row=9, column=0, sticky="w", pady=(10, 0))
        self.price_vars = {k: tk.StringVar(value="—") for k in
                           ["Selected product", "Price per kg", "Selected total", "Predicted product price",
                            "Predicted total", "Potential difference"]}
        self.weight_var = tk.StringVar(value="—")
        pg = tk.Frame(body, bg=ui.PANEL)
        pg.grid(row=10, column=0, sticky="ew", pady=(2, 0))
        for i, (k, v) in enumerate([("Product", self.price_vars["Selected product"]),
                                    ("Price per kg", self.price_vars["Price per kg"]), ("Weight", self.weight_var)]):
            self._label(pg, k, 11, ui.MUTED).grid(row=0, column=i, sticky="w", padx=(0, 12))
            tk.Label(pg, textvariable=v, bg=ui.PANEL, fg=ui.TEXT, font=(ui.FONT, 13, "bold"), anchor="w").grid(
                row=1, column=i, sticky="w", padx=(0, 12))
            pg.columnconfigure(i, weight=1)
        self.price_note = self._label(body, "", 10, ui.MUTED)
        self.price_note.grid(row=11, column=0, sticky="ew", pady=(2, 0))
        ui.autowrap(self.price_note, body, 12)

        # pinned: total, difference and the actions are never inside the scroll area
        act = tk.Frame(right, bg=ui.PANEL)
        act.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        act.columnconfigure((0, 1), weight=1)
        tk.Frame(act, bg=ui.BORDER, height=1).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self._label(act, "Total", 13, ui.MUTED).grid(row=1, column=0, sticky="w")
        self.total_label = tk.Label(act, textvariable=self.price_vars["Selected total"], bg=ui.PANEL, fg=ui.TEXT,
                                    font=(ui.FONT, 22, "bold"), anchor="e")
        self.total_label.grid(row=1, column=1, sticky="e")
        self.diff_label = self._label(act, "", 11, ui.MUTED)
        self.diff_label.grid(row=2, column=0, columnspan=2, sticky="ew")
        ui.autowrap(self.diff_label, act, 6)
        self.verify_btn = ui.Btn(act, "Verify Product", self.capture_and_verify, "primary", font_size=15, pady=9)
        self.verify_btn.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 4))
        ui.Btn(act, "New Transaction", self.new_transaction, font_size=12, pady=6).grid(row=4, column=0, sticky="ew", padx=(0, 4))
        self.confirm_btn = ui.Btn(act, "Confirm Transaction", self.confirm, font_size=12, pady=6)
        self.confirm_btn.grid(row=4, column=1, sticky="ew")

        # ---- bottom: AI result and decision (always visible)
        bottom = tk.Frame(t, bg=ui.BG)
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        bottom.columnconfigure(0, weight=1)
        self.detect_label = tk.Label(bottom, text="", bg=ui.BG, fg=ui.AI, font=(ui.FONT, 13, "bold"),
                                     anchor="w", justify="left")
        self.detect_label.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ui.autowrap(self.detect_label, bottom, 10)
        self.banner = ui.Banner(bottom)
        self.banner.grid(row=1, column=0, sticky="ew")

    # ------------------------------------------------------------------ Research
    def _build_research(self) -> None:
        sf = ui.ScrollFrame(self.tab_research, bg=ui.BG)
        sf.pack(fill="both", expand=True)
        t = sf.body
        t.columnconfigure(0, weight=1)
        top = ui.Card(t, "Model (frozen settings)")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.model_var = tk.StringVar(value=LABELS["E2"])
        ui.Segmented(top, [LABELS[e] for e in EXPERIMENTS], self.model_var, self.on_model).grid(row=1, column=0, sticky="w", pady=6)
        self.research_info = self._label(top, "", 12)
        self.research_info.grid(row=2, column=0, sticky="ew")
        ui.autowrap(self.research_info, top, 30)
        self.threshold_note = self._label(top, "", 11, ui.AMBER)
        self.threshold_note.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        ui.autowrap(self.threshold_note, top, 30)

        mid = ui.Card(t, "Last analysis (the Checkout image)")
        mid.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.input_label = self._label(mid, "", 11, ui.MUTED)
        self.input_label.grid(row=1, column=0, sticky="ew", pady=(2, 6))
        ui.autowrap(self.input_label, mid, 30)
        body = tk.Frame(mid, bg=ui.PANEL)
        body.grid(row=2, column=0, sticky="ew")
        body.columnconfigure(1, weight=1)
        self.metric_vars = {k: tk.StringVar(value="—") for k in
                            ["Predicted product", "Raw confidence", "Calibrated confidence", "Frozen threshold",
                             "Temperature", "Inference latency", "Device", "Model"]}
        mg = tk.Frame(body, bg=ui.PANEL)
        mg.grid(row=0, column=0, sticky="nw")
        for i, (k, v) in enumerate(self.metric_vars.items()):
            self._label(mg, k, 11, ui.MUTED).grid(row=i, column=0, sticky="w")
            tk.Label(mg, textvariable=v, bg=ui.PANEL, fg=ui.TEXT, font=(ui.FONT, 12, "bold"), wraplength=260,
                     justify="left", anchor="w").grid(row=i, column=1, sticky="w", padx=10)
        bars = tk.Frame(body, bg=ui.PANEL)
        bars.grid(row=0, column=1, sticky="new", padx=14)
        bars.columnconfigure(0, weight=1)
        self._label(bars, "Calibrated probabilities (five classes)", 11, ui.MUTED).grid(row=0, column=0, sticky="w")
        self.bars = ui.ProbabilityBars(bars, CLASS_NAMES)
        self.bars.grid(row=1, column=0, sticky="ew")
        self.region_text = self._label(bars, "", 11, anchor="nw")
        self.region_text.grid(row=2, column=0, sticky="nw", pady=(6, 0))

        cmp_ = ui.Card(t, "Compare all models on the same image")
        cmp_.grid(row=2, column=0, sticky="ew")
        row = tk.Frame(cmp_, bg=ui.PANEL)
        row.grid(row=1, column=0, sticky="ew", pady=6)
        ui.Btn(row, "Compare All Models", self.compare_models, "primary").pack(side="left")
        self.compare_input = self._label(row, "", 11, ui.MUTED)
        self.compare_input.pack(side="left", padx=10)
        cols = ("Model", "Seed", "Input", "Prediction", "Raw conf.", "Calibrated conf.", "Threshold", "Decision", "Time")
        self.compare_tree = ttk.Treeview(cmp_, columns=cols, show="headings", height=4)
        for c, w in zip(cols, (150, 50, 140, 90, 75, 100, 70, 150, 60)):
            self.compare_tree.heading(c, text=c)
            self.compare_tree.column(c, width=w, minwidth=50, anchor="center", stretch=True)
        self.compare_tree.grid(row=2, column=0, sticky="ew")
        self.predicted_price_label = self._label(cmp_, "", 11, ui.MUTED)
        self.predicted_price_label.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        note = self._label(cmp_, "Confidence is the model's own estimate for this one image — it is not accuracy and "
                           "not a guarantee. Accuracy and macro-F1 come only from the evaluation files "
                           "(results/tables/evaluation/).", 11, ui.MUTED)
        note.grid(row=4, column=0, sticky="ew", pady=6)
        ui.autowrap(note, cmp_, 30)

    # ------------------------------------------------------------------ History
    def _build_history(self) -> None:
        t = self.tab_history
        t.columnconfigure(0, weight=1)
        t.rowconfigure(0, weight=1)
        box = ui.Card(t, "Session history")
        box.grid(row=0, column=0, sticky="nsew")
        box.rowconfigure(2, weight=1)
        self._label(box, "Demonstration only: not research results and not real financial losses. "
                    "Kept in memory; closing the app clears it.", 11, ui.MUTED).grid(row=1, column=0, sticky="w")
        cols = ("No.", "Time", "Selected", "AI result", "Weight g", "Source", "Total", "Difference",
                "Decision", "Model", "Calibrated conf.")
        self.history_tree = ttk.Treeview(box, columns=cols, show="headings", height=10)
        for c in cols:
            self.history_tree.heading(c, text=c)
            self.history_tree.column(c, width=85, minwidth=50, anchor="center", stretch=True)
        self.history_tree.grid(row=2, column=0, sticky="nsew", pady=6)
        self.history_empty = tk.Label(box, text="No confirmed transactions yet.\nVerify a product on the Checkout tab, "
                                      "then press Confirm Transaction.", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 13))
        self.history_empty.grid(row=2, column=0)
        self.history_summary = self._label(box, "", 12)
        self.history_summary.grid(row=3, column=0, sticky="ew")
        row = tk.Frame(box, bg=ui.PANEL)
        row.grid(row=4, column=0, sticky="ew", pady=6)
        ui.Btn(row, "Export CSV (no images)", self.export_history, font_size=11).pack(side="left", padx=(0, 6))
        ui.Btn(row, "Clear History", self.clear_history, "danger", font_size=11).pack(side="left")
        self.export_label = self._label(row, "", 11, ui.MUTED)
        self.export_label.pack(side="left", padx=10)

    # ------------------------------------------------------------------ Settings
    def _build_settings(self) -> None:
        sf = ui.ScrollFrame(self.tab_settings, bg=ui.BG)
        sf.pack(fill="both", expand=True)
        t = sf.body
        t.columnconfigure(0, weight=1)
        box = ui.Card(t, "Region extraction (Automatic Multi-Product)")
        box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        box.columnconfigure(1, weight=1)
        self.sens_var = tk.DoubleVar(value=self.params.sensitivity)
        self.area_var = tk.DoubleVar(value=100 * self.params.min_area_frac)
        self.pad_var = tk.DoubleVar(value=100 * self.params.padding_frac)
        self.split_var = tk.BooleanVar(value=False)
        self.slider_values: dict[str, tk.Label] = {}
        sliders = [("Sensitivity", self.sens_var, 8, 80, 1, "{:.0f} Lab ΔE",
                    "Minimum colour difference from the background. Higher = fewer, cleaner regions."),
                   ("Minimum region size", self.area_var, 0.5, 15, 0.5, "{:.1f} % of image",
                    "Smaller blobs are ignored (noise, crumbs, reflections)."),
                   ("Crop padding", self.pad_var, 0, 25, 1, "{:.0f} % of box",
                    "Margin added around each region before it is classified.")]
        for i, (name, var, lo, hi, res, fmt, hint) in enumerate(sliders):
            r0 = 1 + 2 * i
            self._label(box, name, 12, bold=True).grid(row=r0, column=0, sticky="w", pady=(8, 0))
            val = self._label(box, fmt.format(var.get()), 12, ui.ACCENT, bold=True)
            val.grid(row=r0, column=2, sticky="e", pady=(8, 0))
            tk.Scale(box, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal", showvalue=0,
                     bg=ui.PANEL, troughcolor=ui.SECONDARY, activebackground=ui.ACCENT, highlightthickness=0,
                     bd=0, sliderrelief="flat", command=lambda v, val=val, fmt=fmt: (
                         val.config(text=fmt.format(float(v))), self.on_params())).grid(
                row=r0, column=1, sticky="ew", padx=12, pady=(8, 0))
            self._label(box, hint, 10, ui.MUTED).grid(row=r0 + 1, column=0, columnspan=3, sticky="w")
            self.slider_values[name] = val
        tk.Checkbutton(box, text="Split touching objects (watershed, experimental)", variable=self.split_var,
                       bg=ui.PANEL, fg=ui.TEXT, selectcolor=ui.PANEL, activebackground=ui.PANEL,
                       activeforeground=ui.TEXT, highlightthickness=0, font=(ui.FONT, 12),
                       command=self.on_params).grid(row=7, column=0, columnspan=3, sticky="w", pady=(10, 0))
        r = tk.Frame(box, bg=ui.PANEL)
        r.grid(row=8, column=0, columnspan=3, sticky="w", pady=6)
        ui.Btn(r, "Capture Empty Background", self.capture_background, font_size=11).pack(side="left", padx=(0, 6))
        ui.Btn(r, "Clear Background", self.clear_background, font_size=11).pack(side="left")
        self.bg_label = self._label(box, "No background reference: the image border is assumed to be plain background.",
                                    11, ui.MUTED)
        self.bg_label.grid(row=9, column=0, columnspan=3, sticky="ew")
        ui.autowrap(self.bg_label, box, 30)
        hint = self._label(box, "Capture the EMPTY scene, then place the products without moving the camera. "
                           "Transparent bags, reflections, touching objects and hands can produce wrong regions.",
                           10, ui.MUTED)
        hint.grid(row=10, column=0, columnspan=3, sticky="ew", pady=4)
        ui.autowrap(hint, box, 30)
        box2 = ui.Card(t, "Display")
        box2.grid(row=1, column=0, sticky="ew")
        self.mirror_var = tk.BooleanVar(value=True)
        tk.Checkbutton(box2, text="Mirror the live preview (captured images and the AI input are never mirrored)",
                       variable=self.mirror_var, bg=ui.PANEL, fg=ui.TEXT, selectcolor=ui.PANEL,
                       activebackground=ui.PANEL, activeforeground=ui.TEXT, highlightthickness=0,
                       font=(ui.FONT, 12)).grid(row=1, column=0, sticky="w", pady=(6, 0))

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
        if self.scale.mode == "trackpad" and not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            action()

    def _region_sig(self) -> tuple:
        if self.mode == "manual":
            return tuple(self.manual_regions)
        if self.mode == "auto":
            return tuple(r.box for r in self._auto_regions)
        return ()

    def _key(self) -> tuple:
        return self.store.key(self.exp, self.mode, self._region_sig())

    def _model_ready(self, exp: str | None = None) -> bool:
        return (not self.preview) and (exp or self.exp) in self.registry.entries

    def _params_sig(self) -> tuple:
        p = self.params
        return (p.sensitivity, p.min_area_frac, p.padding_frac, p.split_touching, id(self.background))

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
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)       # display only
                self.canvas.show(img, guide=True, badge=("● LIVE", ui.RED),
                                 note="Live preview. Press Capture: the whole frame becomes the model input.")
        elif self.camera.error:
            self.refresh_header()
        self._schedule("camera", 40, self._tick_camera)

    def capture(self) -> bool:
        frame = self.camera.latest() if self.camera.running else None
        if frame is None:
            self.camera_msg.config(text="No camera frame. Press Start Camera, or use Upload Image.", fg=ui.RED)
            return False
        self.set_image(frame_to_pil(frame), source="camera")      # un-mirrored: exactly what the sensor saw
        return True

    def upload(self) -> None:
        path = filedialog.askopenfilename(title="Choose a photograph",
                                          filetypes=[("Images", "*.jpg *.jpeg *.png *.heic *.heif"), ("All files", "*.*")])
        if path:
            try:
                self.set_image(load_image_file(path), source="upload")
            except ValueError as e:
                messagebox.showerror("Invalid image", str(e))

    def _invalidate(self) -> None:
        """Image/region/settings changed: no old prediction, comparison or confirmation remains."""
        self.store.clear()
        self.compare_rows, self.compare_key = None, None
        self.confirmed_id = None
        self._close_diag()

    def set_image(self, img: Image.Image, source: str = "upload") -> None:
        self.image, self.image_source, self.live = img, source, False
        self.manual_regions.clear()
        self._auto_regions, self._auto_ok = [], True
        self.store.new_image()
        self._invalidate()
        self.camera_msg.config(text=f"Image ready ({img.width}×{img.height} px).", fg=ui.MUTED)
        self.on_mode(clear=False)

    def reset_image(self) -> None:
        self.image, self.image_source = None, ""
        self.manual_regions.clear()
        self._auto_regions = []
        self.store.new_image()
        self._invalidate()
        self.live = self.camera.running
        self.camera_msg.config(text="Camera live. Press Capture to freeze a frame." if self.live else
                               "Camera off. Press Start Camera or Upload Image.", fg=ui.MUTED)
        self.refresh_all()

    def draw_view(self) -> None:
        if self.live and self.image is None:
            return
        self.canvas.draw_enabled = self.mode == "manual" and self.image is not None
        if self.image is None:
            self.canvas.show(None, message="No image.\nStart the camera and press Capture, or Upload Image.")
            return
        badge = ("CAPTURED" if self.image_source == "camera" else "UPLOADED", ui.ACCENT)
        if self.mode == "single":
            self.canvas.show(self.image, whole_input=True, badge=badge,
                             note=f"Model input: the whole image ({self.image.width}×{self.image.height}), {INPUT_NOTE}.")
        elif self.mode == "manual":
            n = len(self.manual_regions)
            self.canvas.show(self.image, boxes=self.manual_regions, badge=badge,
                             note=("Drag on the image to draw a rectangle." if n == 0 else
                                   f"Model input: {n} selected rectangle(s), each classified separately."))
        else:
            padded = [pad_box(r.box, self.params.padding_frac, self.image.size) for r in self._auto_regions]
            self.canvas.show(self.image, boxes=padded, badge=badge,
                             note=f"Model input: {len(padded)} detected region(s) with {100 * self.params.padding_frac:.0f} % padding.")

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
                 "auto": "Experimental: OpenCV finds regions on a plain background; each region is classified separately.",
                 "manual": "Manual Regions: drag rectangles on the captured image. Frame vs crop compares the whole "
                           "frame with ONE rectangle (diagnostic only)."}
        self.mode_note.config(text=notes[self.mode])
        (self.manual_row.grid() if self.mode == "manual" else self.manual_row.grid_remove())
        if self.mode == "auto" and self.image is not None:
            self.run_detection()
        self._invalidate()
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
        if self.mode == "auto" and self.image is not None:
            self.run_detection()
        self._invalidate()
        self.refresh_all()

    def add_manual_region(self, c0, c1) -> None:
        if self.image is None or self.canvas.geom is None:
            return
        box = canvas_box_to_image_box(c0, c1, self.canvas.geom)
        if box is None:
            self.camera_msg.config(text="Region too small or outside the image: ignored.", fg=ui.AMBER)
            return
        self.manual_regions.append(box)
        self._invalidate()
        self.refresh_all()

    def remove_last_region(self) -> None:
        if self.manual_regions:
            self.manual_regions.pop()
            self._invalidate()
            self.refresh_all()

    def clear_regions(self) -> None:
        self.manual_regions.clear()
        self._invalidate()
        self.refresh_all()

    # ================================================================== product and weight
    def select_product(self, name: str) -> None:
        """Only the decision and the price change; the network's prediction is reused as it is."""
        self.selected = name
        self.refresh_all()

    def on_model(self) -> None:
        self._close_diag()
        self.confirmed_id = None
        self.refresh_all()

    def apply_manual_weight(self) -> None:
        try:
            grams = parse_weight_g(self.weight_entry.get())
        except ValueError as e:
            self.scale.clear_manual()                       # an invalid value never keeps the old total
            self.weight_error.config(text=str(e))
            self.refresh_all()
            return
        self.weight_error.config(text="")
        self.scale.set_manual(grams)
        self.refresh_all()

    def on_weight_typing(self, _event=None) -> None:
        """Editing an applied weight withdraws it until Apply Weight is pressed again."""
        if self.scale.manual_g is None:
            return
        try:
            same = parse_weight_g(self.weight_entry.get()) == self.scale.manual_g
        except ValueError:
            same = False
        if not same:
            self.scale.clear_manual()
            self.weight_error.config(text="Weight changed — press Apply Weight to use the new value.")
            self.refresh_all()

    def reset_weight(self) -> None:
        self.scale.reset_weight()
        self.weight_entry.delete(0, "end")
        self.weight_error.config(text="")
        self.refresh_all()

    def on_source(self) -> None:
        """Manual / Trackpad. A real change drops the previous manual or locked weight (calibration kept);
        the trackpad helper runs only while 'Trackpad' is selected."""
        wanted = "trackpad" if self.source_var.get() == "Trackpad" else "manual"
        changed = self.scale.set_mode(wanted)
        if changed:
            self.weight_entry.delete(0, "end")
            self.scale_msg.config(text="")
        if wanted == "trackpad":
            self.manual_frame.grid_remove()
            self.track_frame.grid()
            self.scale.set_sensor_enabled(True)
            if not self.reader.start():
                self.scale.set_sensor_enabled(False)
                self.scale_msg.config(text=f"Trackpad sensor unavailable: {self.reader.error or 'helper failed'}. "
                                           "Switch to Manual to type a weight.")
        else:
            self.reader.stop()
            self.scale.set_sensor_enabled(False)
            self.track_frame.grid_remove()
            self.manual_frame.grid()
        self.refresh_all()

    def tare(self) -> None:
        if self.scale.mode != "trackpad":
            return
        self.scale_msg.config(text=self.scale.tare())
        self.refresh_all()

    def lock_weight(self) -> None:
        if self.scale.mode != "trackpad":
            return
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
        self._schedule("scale", 80, self._tick_scale)

    def open_calibration(self) -> None:
        if not self.scale.sensor_enabled:
            messagebox.showinfo("Calibration", "Select Trackpad first (the sensor must be running).")
            return
        win = tk.Toplevel(self.root, bg=ui.PANEL, padx=16, pady=12)
        win.title("Calibrate trackpad scale")
        text = ("Calibration needs a REAL object of known mass (e.g. a sealed 100 g item).\n\n"
                "1. Rest one finger lightly, keep it still, press Zero / Tare.\n"
                "2. Keep the finger there and gently place the reference object.\n"
                "3. Wait for a stable reading, enter the true mass in grams, press Add measurement.\n"
                "4. Optionally repeat with other masses, then press Apply calibration.\n\n" + SCALE_WARNING)
        tk.Label(win, text=text, bg=ui.PANEL, fg=ui.TEXT, justify="left", font=(ui.FONT, 12)).pack(anchor="w")
        pairs: list[tuple[float, float]] = []
        entry = tk.Entry(win, width=10, font=(ui.FONT, 14), bg=ui.PANEL, fg=ui.TEXT, insertbackground=ui.TEXT)
        entry.pack(anchor="w", pady=6)
        info = tk.Label(win, text="No measurements yet.", bg=ui.PANEL, fg=ui.MUTED, font=(ui.FONT, 11))
        info.pack(anchor="w")

        def add():
            try:
                mass = parse_weight_g(entry.get())
                if self.scale.raw is None or not self.scale.detector.stable:
                    raise ValueError("Reading is not stable (or no finger contact).")
                pairs.append((mass, self.scale.raw))
                info.config(text=f"{len(pairs)} measurement(s): " + ", ".join(f"{m:g} g" for m, _ in pairs), fg=ui.TEXT)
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
            info.config(text="Calibration reset.", fg=ui.TEXT)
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
        self.verify_id += 1
        self.confirmed_id = None
        if self._model_ready():
            pad = self.params.padding_frac if self.mode == "auto" else 0.0
            self.banner.set(None, "Analysing…")
            self.root.update_idletasks()
            try:
                preds = classify_regions(self.registry.predictor(self.exp), self.image, regions, pad)
            except Exception as e:                                # noqa: BLE001
                self.store.clear()
                self.refresh_all()
                self.banner.set(None, f"Model unavailable ({type(e).__name__}: {e}). No prediction is shown.")
                return
            self.store.put(key, {"preds": preds, "seg_ok": self._auto_ok if self.mode == "auto" else True,
                                 "verify_id": self.verify_id})
        else:
            self.store.put(key, {"preds": None, "n_regions": len(regions), "seg_ok": self._auto_ok,
                                 "verify_id": self.verify_id})
        self.refresh_all()

    def _regions_for_mode(self) -> list[Region]:
        if self.mode == "single":
            return [Region((0, 0, self.image.width, self.image.height), source="whole image")]
        if self.mode == "auto":
            return self._auto_regions
        return [Region(b, source="manual") for b in self.manual_regions]

    def _input_description(self) -> str:
        if self.image is None:
            return "Input: no image yet."
        size = f"{self.image.width}×{self.image.height} px"
        if self.mode == "single":
            return f"Input: the whole frame ({size}) — {INPUT_NOTE}."
        if self.mode == "manual":
            boxes = "; ".join(f"#{i} ({b[0]},{b[1]})–({b[2]},{b[3]})" for i, b in enumerate(self.manual_regions, 1))
            return f"Input: {len(self.manual_regions)} selected rectangle(s) of the {size} frame {boxes}".strip() + "."
        return (f"Input: {len(self._auto_regions)} automatically detected region(s) of the {size} frame, "
                f"{100 * self.params.padding_frac:.0f} % padding.")

    # ------------------------------------------------------------------ compare all models
    def _compare_input(self) -> tuple[Image.Image, str]:
        if self.mode == "manual" and len(self.manual_regions) == 1:
            b = self.manual_regions[0]
            return self.image.crop(b), f"rectangle {b[2] - b[0]}×{b[3] - b[1]}"
        return self.image, f"whole frame {self.image.width}×{self.image.height}"

    def _compare_sig(self) -> tuple:
        return (self.store.image_version, self.mode, self._region_sig(), self._params_sig())

    def compare_models(self) -> None:
        if self.image is None:
            self.compare_rows, self.compare_key = [], None
            self.compare_input.config(text="Capture or upload an image first.")
            self._render_compare()
            return
        img, what = self._compare_input()
        rows = []
        for exp in EXPERIMENTS:
            row = {"exp": exp, "input": what, "pred": None, "seed": "—", "note": ""}
            if self.forced_preview:
                row["note"] = "preview mode"
            elif exp in self.registry.missing:
                row["note"] = "checkpoint missing"
            elif exp not in self.registry.entries:
                row["note"] = "not available"
            else:
                try:
                    row["pred"] = self.registry.predictor(exp).predict(img)      # the same image for every model
                    row["seed"] = self.registry.entries[exp]["seed"]
                except Exception as e:                                           # noqa: BLE001
                    row["note"] = f"error: {type(e).__name__}"
            rows.append(row)
        self.compare_rows, self.compare_key = rows, self._compare_sig()
        self.compare_input.config(text=f"Input for all models: {what}" +
                                  (" (one rectangle selected)" if "rectangle" in what else ""))
        self._render_compare()

    def _render_compare(self) -> None:
        for i in self.compare_tree.get_children():
            self.compare_tree.delete(i)
        for r in self.compare_rows or []:
            p = r["pred"]
            if p is None:
                self.compare_tree.insert("", "end", values=(LABELS[r["exp"]], r["seed"], r["input"], r["note"] or "—",
                                                            "—", "—", "—", "—", "—"))
                continue
            d = decide(self.selected, [RegionResult(p["predicted_product"], p["calibrated_confidence"], p["threshold"])],
                       self.scale.weight_g)
            self.compare_tree.insert("", "end", values=(
                LABELS[r["exp"]], r["seed"], r["input"], p["predicted_product"].capitalize(),
                pct(p['raw_confidence']), pct(p['calibrated_confidence']),
                f"{p['threshold']:.2f}", (d.status or "needs product + weight").replace("_", " "),
                f"{p['latency_ms']:.0f} ms"))

    # ------------------------------------------------------------------ frame vs crop (diagnostic)
    def frame_vs_crop_problem(self) -> str:
        if self.image is None or self.live:
            return "Capture (or upload) one frame first."
        if self.mode != "manual" or len(self.manual_regions) != 1:
            return "Manual Regions: draw exactly ONE rectangle around the product."
        if not self._model_ready():
            return "The active model is not available (preview mode or missing checkpoint)."
        return ""

    def open_frame_vs_crop(self) -> dict | None:
        problem = self.frame_vs_crop_problem()
        if problem:
            self.camera_msg.config(text="Frame vs crop: " + problem, fg=ui.AMBER)
            return None
        res = frame_vs_crop(self.registry.predictor(self.exp), self.image, self.manual_regions[0])
        self._show_diag(res)
        return res

    def _close_diag(self) -> None:
        if self._diag_window is not None:
            try:
                self._diag_window.destroy()
            except tk.TclError:
                pass
            self._diag_window = None

    def _show_diag(self, res: dict) -> None:
        self._close_diag()
        win = tk.Toplevel(self.root, bg=ui.BG, padx=14, pady=12)
        self._diag_window = win
        win.title("Frame vs crop — diagnostic (no transaction change, nothing saved)")
        info = self.registry.entries[self.exp]
        self._label(win, f"Same model for both: {LABELS[self.exp]} · seed {info['seed']} · frozen temperature and "
                         "threshold. The selected product is not passed to the model.", 12, ui.TEXT).grid(
            row=0, column=0, columnspan=2, sticky="w")
        photos = []
        x0, y0, x1, y1 = res["box"]
        titles = {"frame": f"Whole frame  {res['frame']['size'][0]}×{res['frame']['size'][1]} px",
                  "crop": f"Selected rectangle  ({x0},{y0})–({x1},{y1}),  {x1 - x0}×{y1 - y0} px"}
        for col, key in enumerate(("frame", "crop")):
            r = res[key]
            card = ui.Card(win, titles[key])
            card.grid(row=1, column=col, sticky="nsew", padx=(0, 8) if col == 0 else 0, pady=8)
            thumb = r["image"].copy()
            thumb.thumbnail((360, 270))
            ph = ImageTk.PhotoImage(thumb)
            photos.append(ph)
            tk.Label(card, image=ph, bg=ui.PANEL).grid(row=1, column=0, pady=6)
            self._label(card, f"Prediction: {r['predicted'].capitalize()}", 14, ui.AI, bold=True).grid(row=2, column=0, sticky="w")
            self._label(card, f"Raw confidence {pct(r['raw_confidence'])}   ·   "
                              f"Calibrated {pct(r['calibrated_confidence'])}", 12).grid(row=3, column=0, sticky="w")
            self._label(card, "Top 3: " + ",  ".join(f"{n} {pct(p)}" for n, p in r["top3"]), 12).grid(
                row=4, column=0, sticky="w")
        win._photos = photos                                     # keep references (in memory only)
        self._label(win, "Checks: class order apple, banana, orange, tomato, cucumber (from the checkpoint, verified at "
                         "load) · camera frames converted BGR → RGB · same letterbox 224 + ImageNet normalisation as the "
                         "research. This comparison is not part of the scientific results.", 10, ui.MUTED,
                    wraplength=760).grid(row=2, column=0, columnspan=2, sticky="w")
        ui.Btn(win, "Close", win.destroy, font_size=11).grid(row=3, column=1, sticky="e", pady=(8, 0))

    # ------------------------------------------------------------------ confirmation and history
    def can_confirm(self) -> bool:
        stored = self.store.get(self._key()) if self.image is not None else None
        return bool(stored and stored.get("preds") and self.current_decision.status is not None
                    and self.confirmed_id != stored.get("verify_id"))

    def confirm(self) -> None:
        stored = self.store.get(self._key()) if self.image is not None else None
        if not self.can_confirm():
            if stored and self.confirmed_id == stored.get("verify_id"):
                self.banner.set(self.current_decision.status, "Already confirmed. Press New Transaction for the next customer.")
            return
        preds, d = stored["preds"], self.current_decision
        ps = price_summary(self.selected, self._single_prediction(preds), self.scale.weight_g, self.prices)
        added = self.history.add(stored["verify_id"], {
            "selected": self.selected, "predicted": ", ".join(sorted({p["predicted_product"] for p in preds})),
            "weight_g": round(self.scale.weight_g, 1), "weight_source": self.scale.source,
            "selected_total": self.m(ps["selected_total"]),
            "potential_difference": money_difference(ps["difference"], self.prices.currency, self.prices.display_currency),
            "decision": d.status, "model": self.exp, "confidence": f"{min(p['calibrated_confidence'] for p in preds):.3f}"})
        if added:
            self.confirmed_id = stored["verify_id"]
        self.refresh_all()

    def new_transaction(self) -> None:
        """Clear image, product, weight and results for the next customer (history is kept)."""
        self.reset_image()
        self.selected = None
        self.scale.reset_weight()
        self.weight_entry.delete(0, "end")
        self.scale_msg.config(text="")
        self.refresh_all()

    def clear_history(self) -> None:
        if self.history.rows and not messagebox.askyesno("Clear history", "Remove all confirmed demo transactions?"):
            return
        self.history.clear()
        self.refresh_history()

    def export_history(self) -> Path | None:
        if not self.history.rows:
            self.export_label.config(text="History is empty — nothing to export.")
            return None
        path = self.history.export_csv(HISTORY_DIR)
        self.export_label.config(text=f"Saved demo/local/{path.name} (table only, no images).")
        return path

    # ================================================================== rendering
    def _single_prediction(self, preds) -> str | None:
        names = {p["predicted_product"] for p in preds}
        return next(iter(names)) if len(names) == 1 else None

    def refresh_all(self) -> None:
        if self.closing:
            return
        self.draw_view()
        self.refresh_weight(decision=True)
        self.refresh_research()                      # loads the active model once (cached)
        self.refresh_history()
        self.refresh_header()

    def refresh_header(self) -> None:
        cam = self.camera
        self.chips["Camera"].set("live" if cam.running else ("error" if cam.error else "off"),
                                 ui.RED if cam.running else (ui.AMBER if cam.error else ui.GRAY))
        if cam.error:
            self.camera_msg.config(text=cam.error, fg=ui.RED)
        self.camera_btn.config(text="Stop Camera" if cam.running else "Start Camera")
        self.camera_btn.set_style("secondary" if cam.running else "primary")
        state = self.scale.display_state()
        self.chips["Scale"].set(state.lower(), ui.GREEN if state in (LOCKED, "MANUAL") and self.scale.weight_g
                                else ui.AMBER if state in (RAW, LIVE) else ui.GRAY)
        if self.preview:
            self.chips["Model"].set("preview", ui.AMBER)
            self.chips["Device"].set("—", ui.GRAY)
            self.preview_note.config(text="PREVIEW — AI predictions are off" if self.forced_preview else
                                     "PREVIEW — " + (self.registry.problem or "models unavailable")[:90])
        else:
            ready = self._model_ready()
            seed = self.registry.entries[self.exp]["seed"] if ready else ""
            self.chips["Model"].set(f"{self.exp} · seed {seed}" if ready else f"{self.exp} missing",
                                    ui.GREEN if ready else ui.RED)
            dev = str(self.registry._loaded[self.exp].device) if ready and self.exp in self.registry._loaded else "—"
            self.chips["Device"].set(dev, ui.HEADER_SUB if dev != "—" else ui.GRAY)
            self.preview_note.config(text="")

    def refresh_weight(self, decision: bool) -> None:
        s = self.scale
        w = s.weight_g
        state = s.display_state()
        if s.mode == "manual":
            self.weight_label.config(text=f"{w:,.1f} g" if w is not None else "— g", fg=ui.TEXT)
            self.source_label.set("MANUAL" if w is not None else "NO WEIGHT", ui.ACCENT if w is not None else ui.GRAY)
            self.weight_state.config(text="" if w is not None else "Type the weight in grams and press Apply Weight.")
        else:
            live = s.live_grams()
            if state == LOCKED:
                text, colour, badge, msg = f"{w:,.1f} g", ui.TEXT, (LOCKED, ui.GREEN), "Weight locked. Clear it with New Transaction."
            elif state == LIVE:
                text, colour, badge, msg = f"{live:,.1f} g", ui.MUTED, (LIVE, ui.AMBER), "Live reading — press ⌘L to lock (live values are not priced)."
            elif state == RAW:
                text, colour, badge = f"raw {s.raw:.1f}", ui.MUTED, (RAW, ui.AMBER)
                msg = ("Not zeroed — press ⌘T with one finger resting." if not s.zeroed else
                       "Not calibrated — grams appear only after calibration with a known mass.")
            elif state == NO_CONTACT:
                text, colour, badge, msg = "— g", ui.MUTED, (NO_CONTACT, ui.GRAY), "Sensor found, no contact. Rest one finger lightly on the trackpad."
            else:
                text, colour, badge, msg = "— g", ui.MUTED, (NO_SENSOR, ui.GRAY), "No sensor signal (helper not running or no Force Touch trackpad)."
            self.weight_label.config(text=text, fg=colour)
            self.source_label.set(*badge)
            self.weight_state.config(text=msg)
        self.weight_var.set(f"{w:,.1f} g" if w is not None else "—")
        self.raw_label.config(text=f"Raw sensor reading: {s.last_raw:.2f}" + ("" if s.touches else "  (no contact)")
                              if s.last_raw is not None else "Raw sensor reading: —")
        if decision:
            self.refresh_decision()
        else:
            self.refresh_header()

    def refresh_decision(self) -> None:
        stored = self.store.get(self._key()) if self.image is not None else None
        sel = self.selected
        for n, b in self.product_buttons.items():
            b.set_style("selected" if n == sel else "secondary")
        self.price_vars["Selected product"].set(sel.capitalize() if sel else "—")
        self.price_vars["Price per kg"].set(self.m(self.prices.per_kg[sel]) if sel else "—")
        self.price_note.config(text="DEMO prices are placeholders from configs/prices.yaml, not real store prices."
                               if self.prices.simulated else "Prices from configs/prices.yaml.")
        weight = self.scale.weight_g
        preds = stored.get("preds") if stored else None
        pred_name = self._single_prediction(preds) if preds else None
        ps = price_summary(sel, pred_name, weight, self.prices) if sel else {"selected_total": None, "predicted_total": None,
                                                                          "difference": None, "kind": "none"}
        self.price_vars["Selected total"].set(self.m(ps["selected_total"]))
        self.price_vars["Predicted product price"].set(self.m(self.prices.per_kg[pred_name]) if pred_name else "—")
        self.price_vars["Predicted total"].set(self.m(ps["predicted_total"]))
        diff_text = money_difference(ps["difference"], self.prices.currency, self.prices.display_currency)
        self.price_vars["Potential difference"].set("—" if ps["difference"] is None else f"{diff_text} ({ps['kind']})")
        self.diff_label.config(text="Difference vs AI result: —" if ps["difference"] is None else
                               f"Difference vs AI result: {diff_text} ({ps['kind']})")
        self.predicted_price_label.config(
            text="AI-based estimate: —" if not pred_name else
            f"AI-based estimate: {pred_name.capitalize()} at {self.m(self.prices.per_kg[pred_name])}/kg → "
            f"{self.m(ps['predicted_total'])}")
        for n, mark in self.ai_marks.items():
            mark.config(text="▲ AI result" if preds and n in {p["predicted_product"] for p in preds} else " ")
        self.selection_label.config(text=f"Your selection: {sel.capitalize()} (green)  ·  AI result: blue marker"
                                    if sel else "Tap the product you put on the scale.")
        for v in self.metric_vars.values():
            v.set("—")
        self.bars.show(None)
        self.region_text.config(text="")
        self.input_label.config(text=self._input_description())
        self.current_decision = decide(None, [], None)
        try:
            self._fill_decision(stored, preds, sel, weight)
        finally:
            self.confirm_btn.set_enabled(self.can_confirm())
            self.confirm_btn.set_style("primary" if self.can_confirm() else "secondary")
            if stored and self.confirmed_id is not None and self.confirmed_id == stored.get("verify_id"):
                self.diff_label.config(text=self.diff_label.cget("text") + "   ·   Confirmed and added to History.")

    def _fill_decision(self, stored, preds, sel, weight) -> None:
        if stored is None:
            self.detect_label.config(text="AI result: —", fg=ui.MUTED)
            if self.image is None:
                self.banner.set(None, "Capture or upload an image, select a product and enter a weight.")
            else:
                self.banner.set(None, "Press Verify Product (the image, model, mode, regions or settings changed).")
            self.metric_vars["Model"].set(LABELS[self.exp] + ("" if self._model_ready() else " (unavailable)"))
            return
        if preds is None:                                          # PREVIEW: honest, no fake prediction
            self.metric_vars["Predicted product"].set("Model not loaded — prediction unavailable")
            for k in ["Raw confidence", "Calibrated confidence", "Frozen threshold", "Temperature"]:
                self.metric_vars[k].set("unavailable")
            self.metric_vars["Model"].set(LABELS[self.exp] + " (not loaded)")
            n = stored["n_regions"]
            self.region_text.config(text=f"{n} region(s) extracted" if self.mode != "single" else "")
            self.detect_label.config(text="AI result: model not loaded" +
                                     (f"   ·   {n} region(s) found" if self.mode != "single" else ""), fg=ui.MUTED)
            self.banner.set(None, "PREVIEW MODE — verification disabled (no AI prediction).")
            return
        results = [RegionResult(p["predicted_product"], p["calibrated_confidence"], p["threshold"], p["region_id"]) for p in preds]
        d = decide(sel, results, weight, stored["seg_ok"])
        self.current_decision = d
        names = sorted({p["predicted_product"] for p in preds})
        self.metric_vars["Predicted product"].set(", ".join(n.capitalize() for n in names) if preds else "none")
        if preds:
            first = min(preds, key=lambda p: p["calibrated_confidence"])
            self.metric_vars["Raw confidence"].set(pct(first['raw_confidence']))
            self.metric_vars["Calibrated confidence"].set(pct(first['calibrated_confidence']))
            self.metric_vars["Frozen threshold"].set(f"{first['threshold']:.2f}")
            self.metric_vars["Inference latency"].set(f"{sum(p['latency_ms'] for p in preds):.0f} ms")
            info = self.registry.info(self.exp)
            self.metric_vars["Temperature"].set(f"{info['temperature']:.3f}")
            self.metric_vars["Device"].set(str(info["device"]))
            self.metric_vars["Model"].set(f"{info['label']} · seed {info['seed']}")
            if len(preds) == 1:
                self.bars.show(preds[0]["probabilities"], preds[0]["predicted_product"])
            where = "whole frame" if self.mode == "single" else f"{len(preds)} region(s)"
            self.detect_label.config(text="AI result: " + ", ".join(n.capitalize() for n in names) +
                                     f"   ·   {LABELS[self.exp]}   ·   calibrated confidence "
                                     f"{pct(first['calibrated_confidence'])}   ·   input: {where}", fg=ui.AI)
        else:
            self.detect_label.config(text="AI result: no product region", fg=ui.MUTED)
        if len(preds) > 1 or self.mode != "single":
            self.region_text.config(text="\n".join(
                f"Object {p['region_id']} — {p['predicted_product'].capitalize()} — {pct(p['calibrated_confidence'])}"
                + ("" if p["calibrated_confidence"] >= p["threshold"] else " (uncertain)") for p in preds))
        self.banner.set(d.status, d.message + (f"  {d.detail}" if d.detail else ""))

    def refresh_research(self) -> None:
        if self.compare_rows is not None and self.compare_key != self._compare_sig():
            self.compare_rows, self.compare_key = None, None          # image/region/settings changed
            self.compare_input.config(text="")
        self._render_compare()
        exp = self.exp
        if self.preview or not self._model_ready():
            why = (self.registry.missing.get(exp) or self.registry.problem or
                   ("Started with --preview." if self.forced_preview else "Model unavailable."))
            self.research_info.config(text=f"{LABELS[exp]}\nNo prediction can be shown: {why}")
            self.threshold_note.config(text="")
            return
        try:
            i = self.registry.info(exp)
        except Exception as e:                                       # noqa: BLE001 (sha / class order / file)
            self.research_info.config(text=f"{LABELS[exp]}\nCheckpoint refused: {type(e).__name__}: {e}")
            self.threshold_note.config(text="")
            return
        f1 = "n/a" if i["val_macro_f1"] is None else f"{i['val_macro_f1']:.3f}"
        self.research_info.config(text=(
            f"{i['label']}  ·  run {i['run_id']}  ·  seed {i['seed']} (best validation macro-F1 {f1}, chosen before the test)\n"
            f"Architecture {i['architecture']}  ·  {i['parameters']:,} trainable parameters  ·  input "
            f"{i['input_size']}×{i['input_size']}  ·  device {i['device']}\n"
            f"Frozen on validation data: temperature {i['temperature']:.3f}, acceptance threshold {i['threshold']:.2f}\n"
            f"Checkpoint SHA-256 matches the evaluation freeze; class order: {i.get('class_order', ', '.join(CLASS_NAMES))}"))
        self.threshold_note.config(text="Threshold 0.00: confidence-based rejection is disabled for this model (the frozen "
                                        "validation rule accepted every image). Low confidence will NOT trigger Manual Review."
                                   if i["threshold"] <= 0 else "")

    def refresh_history(self) -> None:
        for i in self.history_tree.get_children():
            self.history_tree.delete(i)
        for r in self.history.rows:
            self.history_tree.insert("", "end", values=(r["number"], r["time"], r["selected"], r["predicted"], r["weight_g"],
                                                        r["weight_source"], r["selected_total"], r["potential_difference"],
                                                        r["decision"].replace("_", " "), r["model"], r["confidence"]))
        if self.history.rows:
            self.history_empty.grid_remove()
        else:
            self.history_empty.grid()
        c = self.history.counts()
        self.history_summary.config(text=f"Approved {c['approved']}   ·   Mismatches {c['mismatch']}   ·   "
                                         f"Manual reviews {c['manual_review']}   ·   Mixed products {c['mixed']}")

    # ================================================================== shutdown
    def shutdown(self) -> None:
        """Release camera, sensor helper and timers; remove all widgets (the Tk root stays alive)."""
        if self.closing:
            return
        self.closing = True
        for after_id in self._after.values():
            try:
                self.root.after_cancel(after_id)
            except tk.TclError:
                pass
        self._after.clear()
        self.camera.stop()
        self.reader.stop()
        self._close_diag()
        try:
            self.root.unbind_all("<MouseWheel>")
        except tk.TclError:
            pass
        for w in self.root.winfo_children():
            w.destroy()

    def close(self) -> None:
        already = self.closing
        self.shutdown()
        if not already:
            try:
                self.root.destroy()
            except tk.TclError:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SmartScale AI desktop demo")
    ap.add_argument("--preview", action="store_true", help="run without AI predictions")
    ap.add_argument("--selftest", action="store_true", help="open the window, process events for 1 s, close")
    args = ap.parse_args(argv)
    root = tk.Tk()
    app = SmartScaleApp(root, preview=args.preview)
    if args.selftest:
        def check_and_close():
            print(f"selftest: window {root.winfo_width()}x{root.winfo_height()}, mode "
                  f"{'preview' if app.preview else 'models'}, model {app.chips['Model'].value()}, "
                  f"device {app.chips['Device'].value()}, camera {'on' if app.camera.running else 'off'}")
            app.close()
        root.after(1000, check_and_close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
