"""Small reusable widgets: cards, stat tiles, the image view, bars and the timeline."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .. import theme
from ..theme import px


class Card(tk.Frame):
    """A panel with a hairline border and an optional heading."""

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


class FlowRow(ttk.Frame):
    """A row of controls that wraps onto more lines when the window is too narrow.

    Every control keeps the size it asks for, so the text of a button is never cut
    off: what does not fit on a line moves to the next one.
    """

    def __init__(self, parent, gap: int = 8, line_gap: int = 8, style: str = "Card.TFrame"):
        super().__init__(parent, style=style, height=1)
        self._items: list[tuple[tk.Widget, int]] = []  # each control and the space before it
        self._gap, self._line_gap = px(gap), px(line_gap)
        self._placed: list[tuple[int, int]] | None = None
        self._size = (1, 1)  # the height and width this row asks for
        self.lines = 1
        self.bind("<Configure>", self._flow)

    def add(self, widget, gap: int | None = None):
        """Put `widget`, a child of this row, at its end. `gap` is the space before it."""
        self._items.append((widget, self._gap if gap is None else px(gap)))
        widget.bind("<Configure>", self._flow, add="+")  # its text may change, and with it its width
        self._flow()
        return widget

    def _flow(self, _event=None) -> None:
        available = self.winfo_width()
        lines: list[list[tuple[tk.Widget, int, int]]] = [[]]  # per line: control, x, width
        x = 0
        for widget, gap in self._items:
            width = widget.winfo_reqwidth()
            space = gap if lines[-1] else 0
            if lines[-1] and available > 1 and x + space + width > available:
                lines.append([])
                x = space = 0
            lines[-1].append((widget, x + space, width))
            x += space + width

        positions, y = [], 0
        for line in lines:
            height = max((widget.winfo_reqheight() for widget, _, _ in line), default=0)
            positions += [(left, y + (height - widget.winfo_reqheight()) // 2) for widget, left, _ in line]
            y += height + self._line_gap
        total = max(1, y - self._line_gap)
        widest = max((width for line in lines for _, _, width in line), default=1)
        if positions != self._placed:
            self._placed = positions
            for (widget, _), (left, top) in zip(self._items, positions):
                widget.place(x=left, y=top)
        self.lines = len(lines)
        if self._size != (total, widest):
            self._size = (total, widest)
            self.configure(height=total, width=widest)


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
            self.winfo_width() // 2, self.winfo_height() // 2, text=self._hint, fill=theme.MUTED,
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

    def __init__(self, parent, rows: int = 7, label_width: int = 84, value_width: int = 46):
        self.row_height, self.bar, self.label_width, self.value_width = px(22), px(8), px(label_width), px(value_width)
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
    its own time to the time of the next sample, but for a second at most: a
    stretch that was never looked at (a jump in a video) stays empty.
    """

    LONGEST_SAMPLE = 1.0  # seconds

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
            finish = min(end, moment + Timeline.LONGEST_SAMPLE)
            if position + 1 < len(samples):
                finish = min(finish, samples[position + 1][0])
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


class StageTrack(tk.Canvas):
    """The stages of the exchange as a row of dots: done, current, still to come."""

    def __init__(self, parent, names: list[str]):
        super().__init__(parent, background=theme.CARD, highlightthickness=0, height=px(40))
        self._names = names
        self._current = 0
        self._ended = False
        self.bind("<Configure>", lambda _e: self._draw())

    def set(self, names: list[str], current: int, ended: bool = False) -> None:
        """`current` is the index of the stage in progress; len(names) - 1 is the last dot."""
        if (names, current, ended) != (self._names, self._current, self._ended):
            self._names, self._current, self._ended = list(names), current, ended
            self._draw()

    def _draw(self) -> None:
        self.delete("all")
        count, width = len(self._names), self.winfo_width()
        if count == 0 or width < px(40):
            return
        radius, y = px(6), px(12)
        font, bold = theme.FONTS.get("small"), theme.FONTS.get("small_bold")
        slot = width / count
        centres = [slot * (index + 0.5) for index in range(count)]
        for index in range(count - 1):  # the line between two dots
            done = index < self._current
            self.create_line(centres[index] + radius + px(3), y, centres[index + 1] - radius - px(3), y,
                             fill=theme.ACCENT if done else theme.QUIET, width=px(2))
        for index, (name, x) in enumerate(zip(self._names, centres)):
            if index < self._current:  # done
                self.create_oval(x - radius, y - radius, x + radius, y + radius, fill=theme.ACCENT, outline="")
            elif index == self._current:  # where the exchange is now
                self.create_oval(x - radius - px(2), y - radius - px(2), x + radius + px(2), y + radius + px(2),
                                 fill=theme.CARD, outline=theme.INK_2 if self._ended else theme.ACCENT, width=px(3))
            else:
                self.create_oval(x - radius, y - radius, x + radius, y + radius, fill=theme.CARD, outline=theme.QUIET,
                                 width=px(2))
            current = index == self._current
            self.create_text(x, y + radius + px(13), text=name, anchor="center",
                             fill=theme.INK if current else theme.INK_2, font=bold if current else font)


class ActionGlyph(tk.Canvas):
    """A round sign for the recommended action, readable at a glance.

    wait = pause bars, ask permission = question mark, continue = arrow, end = square.
    """

    def __init__(self, parent, size: int = 44):
        self._size = px(size)
        super().__init__(parent, width=self._size, height=self._size, background=theme.CARD, highlightthickness=0)
        self._action: str | None = None
        self._draw()

    def set(self, action: str | None) -> None:
        if action != self._action:
            self._action = action
            self._draw()

    def _draw(self) -> None:
        self.delete("all")
        size, action = self._size, self._action
        fill = theme.ACCENT if action else theme.TRACK
        self.create_oval(1, 1, size - 1, size - 1, fill=fill, outline="")
        middle, unit, white = size / 2, size / 10, theme.ON_FILL
        if action == "wait":
            for x in (middle - 1.8 * unit, middle + 0.6 * unit):
                self.create_rectangle(x, middle - 2 * unit, x + 1.2 * unit, middle + 2 * unit, fill=white, outline="")
        elif action == "ask permission":
            self.create_text(middle, middle, text="?", fill=white,
                             font=(theme.FONTS.get("family", "TkDefaultFont"), 18, "bold"))
        elif action == "continue":
            self.create_polygon(middle - 1.5 * unit, middle - 2.2 * unit, middle - 1.5 * unit, middle + 2.2 * unit,
                                middle + 2.4 * unit, middle, fill=white, outline="")
        elif action == "end":
            self.create_rectangle(middle - 1.9 * unit, middle - 1.9 * unit, middle + 1.9 * unit, middle + 1.9 * unit,
                                  fill=white, outline="")


def reading_text(parent) -> tk.Text:
    """A read-only text area with a scrollbar, for longer explanations. Fill it with `set_text`."""
    frame = ttk.Frame(parent, style="Card.TFrame")
    frame.pack(fill="both", expand=True)
    text = tk.Text(frame, wrap="word", relief="flat", background=theme.CARD, foreground=theme.INK,
                   selectbackground=theme.ACCENT_FILL, selectforeground=theme.ON_FILL, inactiveselectbackground=theme.SELECT,
                   font=theme.FONTS["body"], height=10, padx=px(4), pady=px(4), spacing1=px(2), spacing3=px(4),
                   highlightthickness=0, state="disabled")
    scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    text.pack(side="left", fill="both", expand=True)
    return text


def set_text(widget: tk.Text, content: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", content)
    widget.configure(state="disabled")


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
