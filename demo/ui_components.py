"""Small reusable Tkinter widgets and the colour theme of SmartScale AI."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from demo.multi_product import ViewGeometry

BG, PANEL, NAVY, BLUE = "#f3f5f9", "#ffffff", "#14213d", "#2563eb"
GREEN, RED, AMBER, ORANGE, GRAY = "#16a34a", "#dc2626", "#d97706", "#ea580c", "#9ca3af"
MUTED = "#6b7280"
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
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure("TNotebook", background=BG, borderwidth=0)
    st.configure("TNotebook.Tab", font=(FONT, 12, "bold"), padding=(18, 8), background="#e5e9f2", foreground=NAVY)
    st.map("TNotebook.Tab", background=[("selected", PANEL)])
    st.configure("TFrame", background=BG)
    st.configure("Panel.TFrame", background=PANEL)
    st.configure("TLabel", background=PANEL, foreground=NAVY, font=(FONT, 12))
    st.configure("Muted.TLabel", foreground=MUTED, font=(FONT, 11))
    st.configure("Title.TLabel", font=(FONT, 13, "bold"))
    st.configure("Treeview", font=(FONT, 11), rowheight=26)
    st.configure("Treeview.Heading", font=(FONT, 11, "bold"))
    st.configure("Prob.Horizontal.TProgressbar", troughcolor="#e5e9f2", background=BLUE, thickness=10)


BTN_STYLES = {                       # style -> (background, text colour, hover background)
    "primary": (BLUE, "white", "#1d4ed8"),
    "secondary": ("#e5e9f2", NAVY, "#d3d9e6"),
    "selected": (BLUE, "white", "#1d4ed8"),
    "disabled": ("#eef0f5", "#9aa3b2", "#eef0f5"),
}


class Btn(tk.Label):
    """Flat button built from a Label: macOS ignores colours of tk.Button, a Label obeys them."""

    def __init__(self, parent, text, command=None, style="secondary", font_size=12, bold=True, **kw):
        super().__init__(parent, text=text, font=(FONT, font_size, "bold" if bold else "normal"),
                         padx=kw.pop("padx", 12), pady=kw.pop("pady", 7), cursor="pointinghand", bd=0, **kw)
        self.command, self.style, self.enabled = command, style, True
        self.bind("<Button-1>", self._click)
        self.bind("<Enter>", lambda e: self._paint(hover=True))
        self.bind("<Leave>", lambda e: self._paint())
        self._paint()

    def _paint(self, hover: bool = False) -> None:
        bg, fg, over = BTN_STYLES["disabled" if not self.enabled else self.style]
        super().config(bg=over if hover and self.enabled else bg, fg=fg)

    def _click(self, _event) -> None:
        if self.enabled and self.command:
            self.command()

    def set_style(self, style: str) -> None:
        self.style = style
        self._paint()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.config(cursor="pointinghand" if enabled else "arrow")
        self._paint()


def button(parent, text, command, primary=False, **kw) -> Btn:
    return Btn(parent, text, command, "primary" if primary else "secondary", **kw)


class Segmented(tk.Frame):
    """Row of mutually exclusive buttons bound to a StringVar."""

    def __init__(self, parent, options: list[str], variable: tk.StringVar, command=None, font_size=11):
        super().__init__(parent, bg=PANEL)
        self.var, self.command, self.buttons = variable, command, {}
        for i, o in enumerate(options):
            b = Btn(self, o, lambda o=o: self.choose(o), font_size=font_size, padx=10, pady=6)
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


def autowrap(label: tk.Label, container: tk.Widget, pad: int = 8) -> None:
    """Keep a label's wrap width equal to its container width (text never runs out of the panel)."""
    container.bind("<Configure>", lambda e: label.config(wraplength=max(80, e.width - pad)), add="+")


class ScrollFrame(tk.Frame):
    """Vertically scrollable area; put widgets into `.body`. Only for secondary content."""

    def __init__(self, parent, bg=PANEL):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        bar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.body = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        for w in (self.canvas, self.body):
            w.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
            w.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e) -> None:
        if self.body.winfo_reqheight() > self.canvas.winfo_height():
            self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")


class StatusChip(tk.Frame):
    """Header indicator: coloured dot + 'Label: value'."""

    def __init__(self, parent, label: str):
        super().__init__(parent, bg=NAVY)
        self.label = label
        self.dot = tk.Canvas(self, width=12, height=12, bg=NAVY, highlightthickness=0)
        self.dot.pack(side="left", padx=(0, 5))
        self.circle = self.dot.create_oval(1, 1, 11, 11, fill=GRAY, outline="")
        self.text = tk.Label(self, bg=NAVY, fg="white", font=(FONT, 10))
        self.text.pack(side="left")
        self.set("-", GRAY)

    def set(self, value: str, colour: str) -> None:
        self.dot.itemconfig(self.circle, fill=colour)
        self.text.config(text=f"{self.label}: {value}")


class ProbabilityBars(tk.Frame):
    """Five horizontal bars; empty (and labelled) when there is no real prediction."""

    def __init__(self, parent, names: list[str]):
        super().__init__(parent, bg=PANEL)
        self.names = names
        self.bars, self.values = {}, {}
        for i, n in enumerate(names):
            tk.Label(self, text=n.capitalize(), width=9, anchor="w", bg=PANEL, fg=NAVY,
                     font=(FONT, 11)).grid(row=i, column=0, sticky="w")
            bar = ttk.Progressbar(self, style="Prob.Horizontal.TProgressbar", maximum=100, length=200)
            bar.grid(row=i, column=1, padx=6, pady=1, sticky="ew")
            val = tk.Label(self, text="—", width=7, anchor="e", bg=PANEL, fg=NAVY, font=(FONT, 11))
            val.grid(row=i, column=2)
            self.bars[n], self.values[n] = bar, val
        self.columnconfigure(1, weight=1)

    def show(self, probs: dict | None, highlight: str | None = None) -> None:
        for n in self.names:
            if probs is None:
                self.bars[n]["value"] = 0
                self.values[n].config(text="—")
            else:
                self.bars[n]["value"] = 100 * probs[n]
                self.values[n].config(text=f"{100 * probs[n]:.1f}%", font=(FONT, 11, "bold" if n == highlight else "normal"))


class Banner(tk.Label):
    """Final decision banner."""

    def __init__(self, parent):
        super().__init__(parent, font=(FONT, 15, "bold"), fg="white", pady=6)
        self.set(None, "Select a product, add a weight and capture an image.")

    def set(self, status, message: str) -> None:
        colour, head = STATUS_STYLE.get(status, STATUS_STYLE[None])
        self.config(bg=colour, text=f"{head}\n{message}", justify="center", font=(FONT, 15, "bold"))


class ImageCanvas(tk.Canvas):
    """Shows a PIL image letterboxed, with guide, numbered region boxes and mouse box drawing."""

    def __init__(self, parent, width=320, height=200):
        super().__init__(parent, width=width, height=height, bg="#0f172a", highlightthickness=0)
        self._photo = None
        self.geom: ViewGeometry | None = None
        self.on_box = None                       # callback(c0, c1) when the user finishes a drag
        self.draw_enabled = False
        self._drag = None
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)

    def show(self, image: Image.Image | None, boxes: list | None = None, labels: list | None = None,
             guide: bool = False, message: str = "") -> None:
        self.delete("all")
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        if image is None:
            self.geom = None
            self.create_text(cw / 2, ch / 2, text=message, fill="#cbd5e1", font=(FONT, 15), width=max(40, cw - 60),
                             justify="center")
            return
        self.geom = g = ViewGeometry(image.width, image.height, cw, ch)
        shown = image.resize((max(1, int(image.width * g.scale)), max(1, int(image.height * g.scale))), Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(shown)
        ox, oy = g.offset
        self.create_image(ox, oy, image=self._photo, anchor="nw")
        if guide:                                # the WHOLE frame is classified; the guide is a hint
            x0, y0 = g.to_canvas(image.width * 0.2, image.height * 0.15)
            x1, y1 = g.to_canvas(image.width * 0.8, image.height * 0.85)
            self.create_rectangle(x0, y0, x1, y1, outline="#93c5fd", width=2, dash=(8, 6))
            self.create_text((x0 + x1) / 2, y0 - 12, text="Place the product here (the whole frame is analysed)",
                             fill="#bfdbfe", font=(FONT, 11))
        for i, b in enumerate(boxes or []):
            x0, y0 = g.to_canvas(b[0], b[1])
            x1, y1 = g.to_canvas(b[2], b[3])
            self.create_rectangle(x0, y0, x1, y1, outline="#fbbf24", width=3)
            tag = (labels[i] if labels and i < len(labels) else str(i + 1))
            self.create_rectangle(x0, y0, x0 + 8 * len(tag) + 14, y0 + 22, fill="#fbbf24", outline="")
            self.create_text(x0 + 7, y0 + 11, text=tag, anchor="w", fill="#111827", font=(FONT, 11, "bold"))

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
