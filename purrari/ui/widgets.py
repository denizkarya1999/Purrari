"""Small reusable widgets: cards, stat tiles, the image view, bars and the timeline."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .. import theme
from ..theme import px


class Card(tk.Frame):
    """A white panel with a hairline border and an optional heading."""

    def __init__(self, parent, title: str | None = None, padding: int = 14, width: int | None = None):
        super().__init__(parent, background=theme.CARD, highlightbackground=theme.BORDER,
                         highlightcolor=theme.BORDER, highlightthickness=1)
        self.body = ttk.Frame(self, style="Card.TFrame", padding=px(padding))
        self.body.pack(fill="both", expand=True)
        if width:  # fixed-width side panel: its content must not stretch it
            self.body.configure(width=px(width))
            self.body.pack_propagate(False)
        if title:
            ttk.Label(self.body, text=title, style="CardHeading.TLabel").pack(anchor="w", pady=(0, px(8)))


class StatTile(ttk.Frame):
    """A labeled number with a short note under it."""

    def __init__(self, parent, label: str, hero: bool = False, compact: bool = False):
        super().__init__(parent, style="Card.TFrame")
        ttk.Label(self, text=label, style="CardMuted.TLabel").pack(anchor="w")
        style = "CardHero.TLabel" if hero else ("CardHeading.TLabel" if compact else "CardValue.TLabel")
        self._value = ttk.Label(self, text="–", style=style)
        self._value.pack(anchor="w")
        self._note = None
        if not compact:  # compact tiles show the number only
            self._note = ttk.Label(self, text="", style="CardMuted.TLabel", justify="left")
            self._note.pack(anchor="w")

    def set(self, value: str, note: str = "") -> None:
        self._value.configure(text=value)
        if self._note is not None:
            self._note.configure(text=note)


class ImageView(tk.Canvas):
    """Dark area that shows one image, centred. Used for the camera and for files."""

    def __init__(self, parent, hint: str = "", on_resize=None):
        super().__init__(parent, background=theme.VIDEO_BACKGROUND, highlightthickness=0)
        self._photo: ImageTk.PhotoImage | None = None
        self._hint = hint
        self._on_resize = on_resize
        self._resize_job = None
        self.bind("<Configure>", self._configure)

    def target_size(self) -> tuple[int, int]:
        """Pixels available for the image."""
        return max(160, self.winfo_width()), max(120, self.winfo_height())

    def show(self, image: Image.Image) -> None:
        self._photo = ImageTk.PhotoImage(image)
        self.delete("all")
        self.create_image(self.winfo_width() // 2, self.winfo_height() // 2, image=self._photo, anchor="center")

    def clear(self, hint: str | None = None) -> None:
        if hint is not None:
            self._hint = hint
        self._photo = None
        self._draw_hint()

    def _draw_hint(self) -> None:
        self.delete("all")
        self.create_text(
            self.winfo_width() // 2, self.winfo_height() // 2, text=self._hint, fill="#a3a29b",
            font=theme.FONTS.get("body"), justify="center", width=max(px(200), self.winfo_width() - px(80)),
        )

    def _configure(self, _event) -> None:
        if self._photo is None:
            self._draw_hint()
        elif self._on_resize:  # let the owner draw the image again at the new size
            if self._resize_job:
                self.after_cancel(self._resize_job)
            self._resize_job = self.after(120, self._on_resize)
        else:
            self.coords("all", self.winfo_width() // 2, self.winfo_height() // 2)


class BarList(tk.Canvas):
    """Horizontal bars, one row per emotion: name, thin bar, value."""

    def __init__(self, parent, rows: int = 7):
        self.row_height, self.bar, self.label_width, self.value_width = px(22), px(8), px(84), px(46)
        super().__init__(parent, background=theme.CARD, highlightthickness=0, height=max(1, rows * self.row_height))
        self._rows: list[tuple[str, float, str, str]] = []
        self.bind("<Configure>", lambda _e: self._draw())

    def set_rows(self, rows: list[tuple[str, float, str, str]]) -> None:
        """rows: (label, share from 0 to 1, bar color, value text)."""
        self._rows = rows
        self.configure(height=max(1, len(rows) * self.row_height))
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        left, right = self.label_width, max(self.label_width + px(20), width - self.value_width)
        for index, (label, share, color, value_text) in enumerate(self._rows):
            middle = index * self.row_height + self.row_height // 2
            top, bottom = middle - self.bar // 2, middle + self.bar // 2
            self.create_text(0, middle, text=label, anchor="w", fill=theme.INK_2, font=theme.FONTS.get("small"))
            self.create_rectangle(left, top, right, bottom, fill=theme.TRACK, outline="")
            length = (right - left) * min(1.0, max(0.0, share))
            if length >= 1:
                end = left + length
                radius = min(self.bar / 2, length / 2)
                # square at the start, rounded at the data end
                self.create_rectangle(left, top, end - radius, bottom, fill=color, outline="")
                self.create_oval(end - 2 * radius, top, end, bottom, fill=color, outline="")
            self.create_text(width, middle, text=value_text, anchor="e", fill=theme.INK, font=theme.FONTS.get("small"))


class Timeline(tk.Canvas):
    """Colored bands over time: which emotion was shown when.

    Each row is a list of (time in seconds, color or None). A sample is drawn from
    its own time to the time of the next sample.
    """

    def __init__(self, parent, row_names: list[str]):
        self.row_height, self.gap, self.label_width = px(16), px(8), px(84)
        height = len(row_names) * (self.row_height + self.gap) + px(14)
        super().__init__(parent, background=theme.CARD, highlightthickness=0, height=height)
        self._names = row_names
        self._rows: list[list[tuple[float, str | None]]] = [[] for _ in row_names]
        self._range = (0.0, 1.0)
        self._labels = ("", "")
        self.bind("<Configure>", lambda _e: self._draw())

    def set_data(self, rows: list[list[tuple[float, str | None]]], start: float, end: float,
                 start_label: str = "", end_label: str = "") -> None:
        self._rows = rows
        self._range = (start, max(end, start + 1e-6))
        self._labels = (start_label, end_label)
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        left, right = self.label_width, max(self.label_width + px(20), width - 2)
        start, end = self._range
        scale = (right - left) / (end - start)
        for index, (name, samples) in enumerate(zip(self._names, self._rows)):
            top = index * (self.row_height + self.gap)
            self.create_text(0, top + self.row_height // 2, text=name, anchor="w", fill=theme.INK_2,
                             font=theme.FONTS.get("small"))
            self.create_rectangle(left, top, right, top + self.row_height, fill=theme.TRACK, outline="")
            for begin, finish, color in self._runs(samples, end):
                x1 = max(left, left + (begin - start) * scale)
                x2 = min(right, max(x1 + 1, left + (finish - start) * scale))
                if x2 > left and x1 < right:
                    self.create_rectangle(x1, top, x2, top + self.row_height, fill=color, outline="")
        bottom = len(self._names) * (self.row_height + self.gap) + px(2)
        font = theme.FONTS.get("small")
        self.create_text(left, bottom, text=self._labels[0], anchor="w", fill=theme.MUTED, font=font)
        self.create_text(right, bottom, text=self._labels[1], anchor="e", fill=theme.MUTED, font=font)

    @staticmethod
    def _runs(samples: list[tuple[float, str | None]], end: float) -> list[tuple[float, float, str]]:
        """Join neighboring samples of the same color into (begin, finish, color) runs."""
        runs: list[tuple[float, float, str | None]] = []
        for position, (moment, color) in enumerate(samples):
            finish = samples[position + 1][0] if position + 1 < len(samples) else min(end, moment + 0.5)
            if runs and runs[-1][2] == color and runs[-1][1] == moment:
                runs[-1] = (runs[-1][0], finish, color)
            else:
                runs.append((moment, finish, color))
        return [run for run in runs if run[2]]


class Legend(tk.Canvas):
    """A row of colored dots with names: which color is which emotion."""

    def __init__(self, parent, items: list[tuple[str, str]] | None = None):
        super().__init__(parent, background=theme.CARD, highlightthickness=0, height=px(20))
        self._items = items or []
        self.bind("<Configure>", lambda _e: self._draw())

    def set_items(self, items: list[tuple[str, str]]) -> None:
        self._items = items
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        font = theme.FONTS.get("small")
        dot, line = px(10), px(20)
        x, y, width = 0, line // 2, self.winfo_width()
        for name, color in self._items:
            needed = dot + px(6) + (font.measure(name) if font else px(60)) + px(14)
            if x + needed > width and x > 0:  # wrap to the next line
                x, y = 0, y + line
            self.create_oval(x, y - dot // 2, x + dot, y + dot // 2, fill=color, outline="")
            self.create_text(x + dot + px(6), y, text=name, anchor="w", fill=theme.INK_2, font=font)
            x += needed
        self.configure(height=(y + line // 2) if self._items else 1)


def rows_to_show(values, limit: int = 7) -> list[int]:
    """Class ids to list in a bar panel.

    The seven emotions always fit. A model with more classes shows only the
    `limit` classes with the highest values.
    """
    if len(values) <= limit + 1:
        return list(range(len(values)))
    return sorted(sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:limit])


def labeled_scale(parent, text: str, variable: tk.DoubleVar, low: float, high: float, fmt, width: int = 150):
    """A slider with its name in front and its current value behind it."""
    frame = ttk.Frame(parent, style="Card.TFrame")
    ttk.Label(frame, text=text, style="Card.TLabel").pack(side="left")
    value = ttk.Label(frame, text=fmt(variable.get()), style="CardMuted.TLabel", width=6)
    scale = ttk.Scale(frame, from_=low, to=high, variable=variable, length=px(width))
    scale.pack(side="left", padx=(px(8), px(6)))
    value.pack(side="left")
    variable.trace_add("write", lambda *_: value.configure(text=fmt(variable.get())))
    return frame


def figure_canvas(parent, on_hover=None):
    """A matplotlib figure inside the window, sharp at the screen's scale.

    Returns (figure, canvas). The figure starts small and grows with its container.
    """
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(3, 2.4), dpi=100 * theme.SCALE, layout="constrained")
    canvas = FigureCanvasTkAgg(figure, master=parent)
    widget = canvas.get_tk_widget()
    widget.configure(highlightthickness=0, background=theme.CARD)
    # The screen's scale is already in the figure's dpi. matplotlib would apply its own
    # guess on top when the widget appears, which leaves the chart larger than its area.
    widget.unbind("<Map>")
    if on_hover:
        canvas.mpl_connect("motion_notify_event", on_hover)
    return figure, canvas
