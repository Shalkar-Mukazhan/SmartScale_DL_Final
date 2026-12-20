"""Small reusable Tkinter widgets and the light macOS-style theme of SmartScale AI.

Colours are set explicitly on every widget, and the window is pinned to the light (Aqua)
appearance, so the app looks the same when macOS uses the dark theme.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from demo.multi_product import ViewGeometry

# ---------------------------------------------------------------- palette (light theme)
BG = "#f3f6f4"            # window background
PANEL = "#ffffff"         # cards
HEADER = "#0f3b2e"        # dark green header
HEADER_SUB = "#a7e8cf"    # mint text on the header
ACCENT = "#0f7b5a"        # primary actions, active tab, the customer's selection (white text: 5.3:1)
ACCENT_HOVER = "#0b664a"
MINT = "#e3f6ee"          # soft mint fill
MINT_LINE = "#9fdcc4"
FOCUS = "#2bb58a"         # keyboard focus ring
TEXT = "#1d2b25"          # main text (15:1 on white)
MUTED = "#53635b"         # secondary text (6:1 on white)
BORDER = "#d6e2dc"
SECONDARY = "#edf2ef"
SECONDARY_HOVER = "#dfe9e4"
AI = "#3346b8"            # the AI result (distinct from the customer's selection)
CANVAS_BG = "#17211d"
GREEN, RED, AMBER, ORANGE, GRAY = "#15803d", "#b91c1c", "#a16207", "#c2410c", "#64748b"
NAVY, BLUE = TEXT, ACCENT  # names used by older code
FONT = "Helvetica Neue"

STATUS_STYLE = {                     # decision -> (colour, headline)
    "APPROVED": (GREEN, "APPROVED"),
    "PRODUCT_MISMATCH": (RED, "PRODUCT MISMATCH"),
    "MANUAL_REVIEW": (AMBER, "MANUAL REVIEW"),
    "MIXED_PRODUCTS": (ORANGE, "MIXED PRODUCTS"),
    "NO_PRODUCT_DETECTED": (AMBER, "NO PRODUCT DETECTED"),
    None: (GRAY, "WAITING FOR INPUT"),
}


def setup_style(root: tk.Tk) -> None:
    root.configure(bg=BG)
    try:                             # light window chrome even in macOS dark mode (Tk on macOS only)
        root.tk.call("::tk::unsupported::MacWindowStyle", "appearance", root._w, "aqua")
    except tk.TclError:
        pass
    root.option_add("*Entry.background", PANEL)
    root.option_add("*Entry.foreground", TEXT)
    root.option_add("*Entry.insertBackground", TEXT)
    root.option_add("*Entry.selectBackground", MINT_LINE)
    root.option_add("*Entry.selectForeground", TEXT)
    root.option_add("*Entry.disabledBackground", SECONDARY)
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure("TFrame", background=BG)
    st.configure("Treeview", font=(FONT, 11), rowheight=26, background=PANEL, fieldbackground=PANEL,
                 foreground=TEXT, bordercolor=BORDER)
    st.map("Treeview", background=[("selected", MINT)], foreground=[("selected", TEXT)])
    st.configure("Treeview.Heading", font=(FONT, 11, "bold"), background=SECONDARY, foreground=TEXT,
                 bordercolor=BORDER, relief="flat")
    st.map("Treeview.Heading", background=[("active", SECONDARY_HOVER)])
    st.configure("Prob.Horizontal.TProgressbar", troughcolor=SECONDARY, background=AI, thickness=10,
                 bordercolor=SECONDARY, lightcolor=AI, darkcolor=AI)
    st.configure("Vertical.TScrollbar", background=SECONDARY, troughcolor=BG, bordercolor=BG, arrowcolor=MUTED)
    st.configure("Horizontal.TScrollbar", background=SECONDARY, troughcolor=BG, bordercolor=BG, arrowcolor=MUTED)


BTN_STYLES = {                       # style -> (background, text colour, hover background)
    "primary": (ACCENT, "white", ACCENT_HOVER),
    "secondary": (SECONDARY, TEXT, SECONDARY_HOVER),
    "selected": (ACCENT, "white", ACCENT_HOVER),
    "disabled": ("#f1f3f2", "#8a968f", "#f1f3f2"),
    "danger": ("#fbeaea", RED, "#f6d9d9"),
}


def _bg_of(widget) -> str:
    try:
        return widget.cget("bg")
    except tk.TclError:
        return BG


class Btn(tk.Label):
    """Flat button built from a Label (macOS ignores colours of tk.Button, a Label obeys them).

    Keyboard: Tab moves the focus (visible mint ring), Return or Space presses the button.
    Disabled buttons are greyed out and ignore clicks and keys.
    """

    def __init__(self, parent, text, command=None, style="secondary", font_size=12, bold=True, **kw):
        super().__init__(parent, text=text, font=(FONT, font_size, "bold" if bold else "normal"),
                         padx=kw.pop("padx", 12), pady=kw.pop("pady", 7), cursor="pointinghand", bd=0,
                         takefocus=1, highlightthickness=2, highlightcolor=FOCUS,
                         highlightbackground=_bg_of(parent), **kw)
        self.command, self.style, self.enabled = command, style, True
        self.bind("<Button-1>", self._click)
        self.bind("<Return>", self._click)
        self.bind("<space>", self._click)
        self.bind("<Enter>", lambda e: self._paint(hover=True))
        self.bind("<Leave>", lambda e: self._paint())
        self._paint()

    def _paint(self, hover: bool = False) -> None:
        bg, fg, over = BTN_STYLES["disabled" if not self.enabled else self.style]
        super().config(bg=over if hover and self.enabled else bg, fg=fg)

    def _click(self, _event=None):
        if self.enabled and self.command:
            self.focus_set()
            self.command()
        return "break"

    def invoke(self) -> None:
        self._click()

    def set_style(self, style: str) -> None:
        self.style = style
        self._paint()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.config(cursor="pointinghand" if enabled else "arrow", takefocus=1 if enabled else 0)
        self._paint()


def button(parent, text, command, primary=False, **kw) -> Btn:
    return Btn(parent, text, command, "primary" if primary else "secondary", **kw)


class Segmented(tk.Frame):
    """Row of mutually exclusive buttons bound to a StringVar."""

    def __init__(self, parent, options: list[str], variable: tk.StringVar, command=None, font_size=11,
                 bg: str | None = None, padx: int = 10):
        super().__init__(parent, bg=bg or _bg_of(parent))
        self.var, self.command, self.buttons = variable, command, {}
        for i, o in enumerate(options):
            b = Btn(self, o, lambda o=o: self.choose(o), font_size=font_size, padx=padx, pady=5)
            b.grid(row=0, column=i, padx=(0, 4), sticky="ew")
            self.columnconfigure(i, weight=1)
            self.buttons[o] = b
        variable.trace_add("write", lambda *_: self.paint())
        self.paint()

    def choose(self, option: str) -> None:
        self.var.set(option)
        if self.command:
            self.command()

    def paint(self) -> None:
        for o, b in self.buttons.items():
            b.set_style("selected" if o == self.var.get() else "secondary")


class TabBar(tk.Frame):
    """Custom tabs (no grey system tabs): the active tab is mint text on white with an underline."""

    def __init__(self, parent, names: list[str], command):
        super().__init__(parent, bg=BG)
        self.command, self.items, self.active = command, {}, None
        for i, n in enumerate(names):
            cell = tk.Frame(self, bg=BG)
            cell.grid(row=0, column=i, padx=(0, 2))
            lab = tk.Label(cell, text=n, font=(FONT, 13, "bold"), padx=16, pady=6, cursor="pointinghand",
                           takefocus=1, highlightthickness=2, highlightcolor=FOCUS, highlightbackground=BG)
            lab.pack()
            line = tk.Frame(cell, height=3, bg=BG)
            line.pack(fill="x")
            for seq in ("<Button-1>", "<Return>", "<space>"):
                lab.bind(seq, lambda e, n=n: self.select(n))
            self.items[n] = (lab, line)

    def select(self, name: str) -> None:
        self.active = name
        for n, (lab, line) in self.items.items():
            on = n == name
            lab.config(bg=PANEL if on else BG, fg=ACCENT if on else MUTED, highlightbackground=PANEL if on else BG)
            line.config(bg=ACCENT if on else BG)
        self.command(name)


def autowrap(label: tk.Widget, container: tk.Widget, pad: int = 8) -> None:
    """Keep a label's wrap width equal to its container width (text never runs out of the panel)."""
    def fit(e):
        try:
            label.config(wraplength=max(80, e.width - pad))
        except tk.TclError:
            pass
    container.bind("<Configure>", fit, add="+")


class ScrollFrame(tk.Frame):
    """Vertically scrollable area; put widgets into `.body`. The wheel scrolls only when needed."""

    def __init__(self, parent, bg=PANEL):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0, width=1, height=1)  # size from the layout
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self._set_bar)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.bar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.body = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        for w in (self.canvas, self.body):
            w.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
            w.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _set_bar(self, lo, hi) -> None:
        self.bar.set(lo, hi)
        if float(lo) <= 0.0 and float(hi) >= 1.0:
            self.bar.grid_remove()                    # nothing to scroll: no scroll bar
        else:
            self.bar.grid()

    def _wheel(self, e) -> None:
        if self.body.winfo_reqheight() > self.canvas.winfo_height():
            self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")


class Viewport(tk.Frame):
    """Holds the whole page. Above the minimum size it simply fills the window; below it the
    page keeps its minimum size and scroll bars appear (instead of squeezing the controls)."""

    def __init__(self, parent, min_w: int, min_h: int, bg=BG):
        super().__init__(parent, bg=bg)
        self.min_w, self.min_h = min_w, min_h
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.hbar = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=self.vbar.set, xscrollcommand=self.hbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.page = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, window=self.page, anchor="nw")
        self.canvas.bind("<Configure>", self._fit)

    def _fit(self, e) -> None:
        w, h = max(e.width, self.min_w), max(e.height, self.min_h)
        self.canvas.itemconfigure(self._win, width=w, height=h)
        self.canvas.configure(scrollregion=(0, 0, w, h))
        (self.hbar.grid(row=1, column=0, sticky="ew") if e.width < self.min_w else self.hbar.grid_remove())
        (self.vbar.grid(row=0, column=1, sticky="ns") if e.height < self.min_h else self.vbar.grid_remove())


class Card(tk.Frame):
    """White card with a soft border and a small title."""

    def __init__(self, parent, title: str = "", pad=(12, 10)):
        super().__init__(parent, bg=PANEL, padx=pad[0], pady=pad[1], highlightbackground=BORDER,
                         highlightcolor=BORDER, highlightthickness=1)
        self.columnconfigure(0, weight=1)
        if title:
            tk.Label(self, text=title, bg=PANEL, fg=TEXT, font=(FONT, 13, "bold")).grid(row=0, column=0, sticky="w")


def section(parent, text: str) -> tk.Label:
    return tk.Label(parent, text=text.upper(), bg=_bg_of(parent), fg=MUTED, font=(FONT, 10, "bold"))


class Badge(tk.Label):
    """Small coloured pill, e.g. LIVE / CAPTURED / MANUAL / LOCKED."""

    def __init__(self, parent, text="", colour=GRAY):
        super().__init__(parent, text=text, bg=colour, fg="white", font=(FONT, 10, "bold"), padx=8, pady=2)

    def set(self, text: str, colour: str) -> None:
        self.config(text=text, bg=colour)


class StatusChip(tk.Frame):
    """Header indicator: coloured dot + 'Label: value'."""

    def __init__(self, parent, label: str):
        super().__init__(parent, bg=HEADER)
        self.label = label
        self.dot = tk.Canvas(self, width=10, height=10, bg=HEADER, highlightthickness=0)
        self.dot.pack(side="left", padx=(0, 5))
        self.circle = self.dot.create_oval(1, 1, 9, 9, fill=GRAY, outline="")
        self.text = tk.Label(self, bg=HEADER, fg="white", font=(FONT, 11))
        self.text.pack(side="left")
        self.set("-", GRAY)

    def set(self, value: str, colour: str) -> None:
        self.dot.itemconfig(self.circle, fill=colour)
        self.text.config(text=f"{self.label}: {value}")

    def value(self) -> str:
        return self.text.cget("text").split(": ", 1)[-1]


class ProbabilityBars(tk.Frame):
    """Five horizontal bars; empty (and labelled) when there is no real prediction."""

    def __init__(self, parent, names: list[str]):
        super().__init__(parent, bg=PANEL)
        self.names = names
        self.bars, self.values = {}, {}
        for i, n in enumerate(names):
            tk.Label(self, text=n.capitalize(), width=9, anchor="w", bg=PANEL, fg=TEXT,
                     font=(FONT, 11)).grid(row=i, column=0, sticky="w")
            bar = ttk.Progressbar(self, style="Prob.Horizontal.TProgressbar", maximum=100, length=160)
            bar.grid(row=i, column=1, padx=6, pady=2, sticky="ew")
            val = tk.Label(self, text="—", width=7, anchor="e", bg=PANEL, fg=TEXT, font=(FONT, 11))
            val.grid(row=i, column=2)
            self.bars[n], self.values[n] = bar, val
        self.columnconfigure(1, weight=1)

    def show(self, probs: dict | None, highlight: str | None = None) -> None:
        for n in self.names:
            if probs is None:
                self.bars[n]["value"] = 0
                self.values[n].config(text="—", font=(FONT, 11))
            else:
                self.bars[n]["value"] = 100 * probs[n]
                p = probs[n]
                text = "> 99.9%" if 0.999 <= p < 1 else "< 0.1%" if 0 < p < 0.0005 else f"{100 * p:.1f}%"
                self.values[n].config(text=text, font=(FONT, 11, "bold" if n == highlight else "normal"))


class Banner(tk.Frame):
    """Decision card: coloured strip with a short headline and a plain-language explanation."""

    def __init__(self, parent):
        super().__init__(parent, bg=GRAY, padx=12, pady=6)
        self.columnconfigure(0, weight=1)
        self.head = tk.Label(self, bg=GRAY, fg="white", font=(FONT, 14, "bold"), anchor="w")
        self.head.grid(row=0, column=0, sticky="w")
        self.msg = tk.Label(self, bg=GRAY, fg="white", font=(FONT, 12), anchor="w", justify="left")
        self.msg.grid(row=1, column=0, sticky="ew")
        self.bind("<Configure>", lambda e: self.msg.config(wraplength=max(120, e.width - 30)), add="+")
        self.status = None
        self.set(None, "Select a product, add a weight and capture an image.")

    def set(self, status, message: str) -> None:
        colour, head = STATUS_STYLE.get(status, STATUS_STYLE[None])
        self.status = status
        for w in (self, self.head, self.msg):
            w.config(bg=colour)
        self.head.config(text=head)
        self.msg.config(text=message)

    def text(self) -> str:
        return f"{self.head.cget('text')}\n{self.msg.cget('text')}"


class ImageCanvas(tk.Canvas):
    """Shows a PIL image letterboxed with: a LIVE/CAPTURED badge, the exact model input
    (whole frame or numbered boxes) and mouse box drawing for manual regions."""

    def __init__(self, parent, width=320, height=200):
        super().__init__(parent, width=width, height=height, bg=CANVAS_BG, highlightthickness=0)
        self._photo = None
        self.geom: ViewGeometry | None = None
        self.on_box = None                       # callback(c0, c1) when the user finishes a drag
        self.draw_enabled = False
        self._drag = None
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)

    def show(self, image: Image.Image | None, boxes: list | None = None, labels: list | None = None,
             guide: bool = False, message: str = "", badge: tuple[str, str] | None = None,
             whole_input: bool = False, note: str = "") -> None:
        self.delete("all")
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        if image is None:
            self.geom = None
            self.create_text(cw / 2, ch / 2, text=message, fill="#d5e4dc", font=(FONT, 15), width=max(40, cw - 60),
                             justify="center")
            return
        self.geom = g = ViewGeometry(image.width, image.height, cw, ch)
        shown = image.resize((max(1, int(image.width * g.scale)), max(1, int(image.height * g.scale))), Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(shown)
        ox, oy = g.offset
        self.create_image(ox, oy, image=self._photo, anchor="nw")
        if guide:                                # live: the dashed box is only a placement hint
            x0, y0 = g.to_canvas(image.width * 0.2, image.height * 0.15)
            x1, y1 = g.to_canvas(image.width * 0.8, image.height * 0.85)
            self.create_rectangle(x0, y0, x1, y1, outline=MINT_LINE, width=2, dash=(8, 6))
        if whole_input:                          # the model receives the whole frame
            x0, y0 = g.to_canvas(0, 0)
            x1, y1 = g.to_canvas(image.width, image.height)
            self.create_rectangle(x0 + 1, y0 + 1, x1 - 1, y1 - 1, outline=FOCUS, width=3)
        for i, b in enumerate(boxes or []):
            x0, y0 = g.to_canvas(b[0], b[1])
            x1, y1 = g.to_canvas(b[2], b[3])
            self.create_rectangle(x0, y0, x1, y1, outline="#fbbf24", width=3)
            tag = (labels[i] if labels and i < len(labels) else str(i + 1))
            self.create_rectangle(x0, y0, x0 + 8 * len(tag) + 14, y0 + 22, fill="#fbbf24", outline="")
            self.create_text(x0 + 7, y0 + 11, text=tag, anchor="w", fill="#111827", font=(FONT, 11, "bold"))
        if badge:
            text, colour = badge
            tid = self.create_text(16, 16, text=text, anchor="nw", fill="white", font=(FONT, 11, "bold"))
            bx0, by0, bx1, by1 = self.bbox(tid)
            rid = self.create_rectangle(bx0 - 8, by0 - 4, bx1 + 8, by1 + 4, fill=colour, outline="")
            self.tag_raise(tid, rid)
        if note:
            tid = self.create_text(16, ch - 12, text=note, anchor="sw", fill="white", font=(FONT, 11),
                                   width=max(80, cw - 40))
            bx0, by0, bx1, by1 = self.bbox(tid)
            rid = self.create_rectangle(bx0 - 8, by0 - 4, bx1 + 8, by1 + 4, fill=HEADER, outline="")
            self.tag_raise(tid, rid)

    def _press(self, e):
        if self.draw_enabled and self.geom:
            self._drag = (e.x, e.y)

    def _move(self, e):
        if self._drag:
            self.delete("rubber")
            self.create_rectangle(*self._drag, e.x, e.y, outline="#22d3ee", width=2, dash=(4, 3), tags="rubber")

    def _release(self, e):
        if self._drag:
            c0, self._drag = self._drag, None
            self.delete("rubber")
            if self.on_box:
                self.on_box(c0, (e.x, e.y))
