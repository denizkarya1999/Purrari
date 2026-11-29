"""Colors, fonts and widget styles used across the application."""

from __future__ import annotations

import os
import re
import subprocess
from contextlib import contextmanager

# --- Surfaces and text -------------------------------------------------------
# The application is dark. The steps below are chosen for a dark surface, they are
# not the light ones turned around: text and marks were checked against CARD.
PAGE = "#0d0d0d"  # window background
CARD = "#1a1a19"  # panels and chart background
RAISED = "#262624"  # buttons, entry fields and table headings: one step above a panel
HOVER = "#30302d"  # a control under the pointer
INK = "#f0efec"  # main text
INK_2 = "#c3c2b7"  # secondary text
MUTED = "#898781"  # axis labels, hints
FAINT = "#6f6e68"  # text of a control that is switched off
GRID = "#2c2c2a"  # hairlines
AXIS = "#383835"
BORDER = "#313130"
EDGE = "#4a4945"  # outline of a button or an entry field
TRACK = "#2c2c2a"  # empty part of a bar or slider
QUIET = "#5f5e58"  # a mark that steps back: an option not chosen, a stage still to come, a count of zero
VIDEO_BACKGROUND = "#000000"
ACCENT = "#3987e5"  # single-series charts, progress, the chosen option
ACCENT_FILL = "#256abf"  # a filled button: white text is easy to read on it
ACCENT_HOVER = "#2a78d6"
ACCENT_PRESSED = "#1c5cab"
ACCENT_SOFT = "#1c5cab"  # the interval behind a dot in a chart
SECOND = "#d95926"  # second series in a chart
HIGHLIGHT = "#40330d"  # rows and notes that ask for a look
SELECT = "#1d4a7e"  # the selected row of a table
ON_FILL = "#ffffff"  # text and signs on a filled button
DARK_INK = "#0b0b0b"  # text on a light fill

# One hue for the confusion matrix. On a dark surface the ramp runs from dark to
# light: an empty cell stays near the surface and a full one is the brightest.
BLUE_RAMP = ["#14243a", "#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]

# Charts that are saved for a report are drawn in light colors: they will be read
# on paper. See `print_colors`.
PRINT_COLORS = {
    "CARD": "#ffffff", "INK": "#0b0b0b", "INK_2": "#52514e", "MUTED": "#898781", "GRID": "#e1e0d9",
    "AXIS": "#c3c2b7", "QUIET": "#c3c2b7", "ACCENT": "#2a78d6", "ACCENT_SOFT": "#86b6ef", "SECOND": "#eb6834",
    "BLUE_RAMP": ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
}

# --- Emotion colors ----------------------------------------------------------
# One fixed color per emotion, the same in every tab, in the model's class order.
# Checked on the dark surface: every color stands out from it (3:1 or more) and
# neighbors differ clearly for full color vision. For red-green colorblind readers
# Surprise and Anger are the closest pair, so a color is never shown without the
# name of its emotion next to it.
EMOTION_COLORS = {
    "happy": "#c98500",
    "neutral": "#d55181",
    "sad": "#3987e5",
    "surprise": "#199e70",
    "anger": "#e66767",
    "disgust": "#0ca30c",
    "fear": "#9085e9",
}

# Other spellings datasets use for the same seven emotions.
_ALIASES = {
    "happiness": "happy",
    "joy": "happy",
    "angry": "anger",
    "sadness": "sad",
    "surprised": "surprise",
    "disgusted": "disgust",
    "fearful": "fear",
    "scared": "fear",
}

# Fallback for models whose classes are not emotions.
_OTHER_COLORS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]


def emotion_key(label: str) -> str:
    """Canonical lower-case name of an emotion ('Angry' -> 'anger')."""
    key = str(label).strip().lower()
    return _ALIASES.get(key, key)


def display_name(label: str) -> str:
    """Class name as shown in the interface ('anger' -> 'Anger')."""
    text = str(label).strip()
    return text[:1].upper() + text[1:]


def color_for(label: str, class_id: int = 0, n_classes: int = 0) -> str:
    """Color of a class: its emotion color, or a neutral fallback for other models."""
    key = emotion_key(label)
    if key in EMOTION_COLORS:
        return EMOTION_COLORS[key]
    if 0 < n_classes <= len(_OTHER_COLORS):
        return _OTHER_COLORS[class_id % len(_OTHER_COLORS)]
    return ACCENT


def luminance(color) -> float:
    """Relative luminance (0 = black, 1 = white) of a "#rrggbb" color or an (r, g, b) triple from 0 to 1."""
    if isinstance(color, str):
        color = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in list(color)[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_on(color) -> str:
    """Dark or white text, whichever has more contrast with the given fill color."""
    fill = luminance(color)
    on_dark, on_white = (fill + 0.05) / (luminance(DARK_INK) + 0.05), 1.05 / (fill + 0.05)
    return DARK_INK if on_dark >= on_white else ON_FILL


def is_emotion_model(names: dict[int, str]) -> bool:
    """True when most of the model's classes are known emotions."""
    known = sum(1 for name in names.values() if emotion_key(name) in EMOTION_COLORS)
    return known >= max(1, len(names) / 2)


# --- Screen scale ------------------------------------------------------------
# Sizes in this program are written for a standard 96-dpi screen. On a high-dpi
# screen (for example 4K at 200%) the system already enlarges the fonts, so every
# size given in pixels has to be enlarged by the same factor to keep the layout.
SCALE = 1.0


def px(value: float) -> int:
    """A size in standard pixels converted to pixels of this screen."""
    return int(round(value * SCALE))


def _detect_scale(root) -> float:
    override = os.environ.get("PURRARI_SCALE")
    if override:
        return max(0.5, float(override))
    dpi = float(root.winfo_fpixels("1i"))
    if root.tk.call("tk", "windowingsystem") == "x11":
        # Tk only sees the X server's 96 dpi. The desktop's real setting is Xft.dpi.
        try:
            resources = subprocess.run(["xrdb", "-query"], capture_output=True, text=True, timeout=2).stdout
            match = re.search(r"Xft\.dpi:\s*([\d.]+)", resources)
            if match:
                dpi = float(match.group(1))
        except (OSError, subprocess.SubprocessError):
            pass
    return max(1.0, round(dpi / 96 * 4) / 4)  # in steps of 25%


# --- Tk fonts and ttk styles -------------------------------------------------
FONTS: dict[str, object] = {}


def setup_tk(root) -> None:
    """Apply fonts and ttk styles. Call once after creating the Tk window."""
    import tkinter.font as tkfont
    from tkinter import ttk

    global SCALE
    SCALE = _detect_scale(root)

    base = tkfont.nametofont("TkDefaultFont")
    family = base.actual("family")
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkTooltipFont"):
        tkfont.nametofont(name).configure(family=family, size=10)
    FONTS.update(
        family=family,
        small=tkfont.Font(family=family, size=9),
        small_bold=tkfont.Font(family=family, size=9, weight="bold"),
        body=tkfont.Font(family=family, size=10),
        bold=tkfont.Font(family=family, size=10, weight="bold"),
        heading=tkfont.Font(family=family, size=11, weight="bold"),
        title=tkfont.Font(family=family, size=15, weight="bold"),
        value=tkfont.Font(family=family, size=17, weight="bold"),
        hero=tkfont.Font(family=family, size=26, weight="bold"),
    )

    root.configure(background=PAGE)
    for option, value in (("font", FONTS["body"]), ("background", RAISED), ("foreground", INK),
                          ("selectBackground", ACCENT_FILL), ("selectForeground", ON_FILL)):
        root.option_add(f"*TCombobox*Listbox.{option}", value)  # the list a combobox drops down

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        ".",
        background=PAGE,
        foreground=INK,
        font=FONTS["body"],
        bordercolor=BORDER,
        lightcolor=PAGE,
        darkcolor=PAGE,
        troughcolor=TRACK,
        focuscolor=ACCENT,
        fieldbackground=RAISED,
        insertcolor=INK,
        selectbackground=ACCENT_FILL,
        selectforeground=ON_FILL,
    )
    style.map(".", foreground=[("disabled", FAINT)])
    style.configure("TFrame", background=PAGE)
    style.configure("Card.TFrame", background=CARD)
    style.configure("Header.TFrame", background=CARD)

    style.configure("TLabel", background=PAGE, foreground=INK)
    style.configure("Muted.TLabel", background=PAGE, foreground=INK_2)
    for prefix, background in (("Card", CARD), ("Header", CARD)):
        style.configure(f"{prefix}.TLabel", background=background, foreground=INK)
        style.configure(f"{prefix}Muted.TLabel", background=background, foreground=INK_2, font=FONTS["small"])
        style.configure(f"{prefix}Heading.TLabel", background=background, foreground=INK, font=FONTS["heading"])
        style.configure(f"{prefix}Value.TLabel", background=background, foreground=INK, font=FONTS["value"])
        style.configure(f"{prefix}Hero.TLabel", background=background, foreground=INK, font=FONTS["hero"])
    style.configure("Title.TLabel", background=CARD, foreground=INK, font=FONTS["title"])
    style.configure("Warning.TLabel", background=HIGHLIGHT, foreground=INK, padding=(px(16), px(7)))
    style.configure("Note.TLabel", background=HIGHLIGHT, foreground=INK, padding=(px(10), px(6)))

    # --- buttons ---
    switched_off = [("disabled", CARD)]  # a button that is switched off lies flat on its panel
    style.configure("TButton", padding=(px(12), px(6)), background=RAISED, foreground=INK, bordercolor=EDGE,
                    lightcolor=RAISED, darkcolor=RAISED)
    style.map(
        "TButton",
        background=[*switched_off, ("pressed", CARD), ("active", HOVER)],
        foreground=[("disabled", FAINT)],
        bordercolor=[("disabled", BORDER)],
        lightcolor=[*switched_off, ("pressed", CARD), ("active", HOVER)],
        darkcolor=[*switched_off, ("pressed", CARD), ("active", HOVER)],
    )
    filled = dict(background=ACCENT_FILL, foreground=ON_FILL, bordercolor=ACCENT_FILL, lightcolor=ACCENT_FILL,
                  darkcolor=ACCENT_FILL)
    filled_states = [*switched_off, ("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)]
    filled_map = dict(background=filled_states, foreground=[("disabled", FAINT)],
                      bordercolor=[("disabled", BORDER), ("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)],
                      lightcolor=filled_states, darkcolor=filled_states)
    style.configure("Accent.TButton", **filled)
    style.map("Accent.TButton", **filled_map)
    # Large buttons for the person's Continue and Stop answers in the Coach tab.
    style.configure("Big.TButton", padding=(px(14), px(12)), font=FONTS["heading"])
    style.configure("BigAccent.TButton", padding=(px(14), px(12)), font=FONTS["heading"], **filled)
    style.map("BigAccent.TButton", **filled_map)

    # A two-way switch made of radio buttons, for the choice of agent in the Coach tab.
    style.configure("Switch.Toolbutton", padding=(px(8), px(4)), anchor="center", font=FONTS["small_bold"],
                    background=RAISED, foreground=INK_2, bordercolor=EDGE, lightcolor=RAISED, darkcolor=RAISED,
                    relief="solid", borderwidth=1)
    style.map(
        "Switch.Toolbutton",
        background=[("selected", ACCENT_FILL), ("pressed", CARD), ("active", HOVER)],
        foreground=[("selected", ON_FILL)],
        bordercolor=[("selected", ACCENT_FILL)],
        lightcolor=[("selected", ACCENT_FILL), ("active", HOVER)],
        darkcolor=[("selected", ACCENT_FILL), ("active", HOVER)],
    )

    style.configure("TCheckbutton", background=CARD, foreground=INK, indicatorbackground=RAISED,
                    indicatorforeground=ON_FILL, indicatormargin=(0, 0, px(6), 0), indicatorsize=px(13),
                    upperbordercolor=EDGE, lowerbordercolor=EDGE)
    style.map(
        "TCheckbutton",
        background=[("active", CARD)],
        indicatorbackground=[("selected", ACCENT_FILL), ("active", HOVER)],
        upperbordercolor=[("selected", ACCENT_FILL)],
        lowerbordercolor=[("selected", ACCENT_FILL)],
    )

    # --- fields ---
    field = dict(fieldbackground=RAISED, foreground=INK, bordercolor=EDGE, lightcolor=RAISED, darkcolor=RAISED,
                 padding=px(4))
    style.configure("TEntry", **field)
    style.configure("TCombobox", background=RAISED, arrowcolor=INK_2, arrowsize=px(14), **field)
    style.map("TCombobox", fieldbackground=[("readonly", RAISED)], background=[("active", HOVER)],
              foreground=[("disabled", FAINT)], selectbackground=[("readonly", RAISED)],
              selectforeground=[("readonly", INK)])
    style.configure("TSpinbox", background=RAISED, arrowcolor=INK_2, arrowsize=px(11), **field)
    style.map("TSpinbox", background=[("active", HOVER)])

    # --- tabs and tables ---
    style.configure("TNotebook", background=PAGE, borderwidth=0, tabmargins=(px(12), px(6), px(12), 0))
    # Narrow enough for all six titles to fit side by side in the smallest window.
    style.configure("TNotebook.Tab", padding=(px(15), px(8)), background=PAGE, foreground=INK_2, font=FONTS["bold"],
                    bordercolor=BORDER)
    style.map(
        "TNotebook.Tab",
        background=[("selected", CARD), ("active", CARD)],
        foreground=[("selected", INK)],
        lightcolor=[("selected", CARD), ("active", CARD)],
        padding=[("selected", (px(15), px(8)))],
        expand=[("selected", (0, 0, 0, 0))],
    )
    style.configure(
        "Treeview", background=CARD, fieldbackground=CARD, foreground=INK, rowheight=px(26), bordercolor=BORDER,
        lightcolor=CARD, darkcolor=CARD, borderwidth=0, indent=px(8),
    )
    style.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", INK)])
    style.configure("Treeview.Heading", background=RAISED, foreground=INK_2, font=FONTS["bold"], relief="flat",
                    bordercolor=RAISED, lightcolor=RAISED, darkcolor=RAISED, padding=(px(6), px(5)))
    style.map("Treeview.Heading", background=[("active", HOVER)])

    # --- bars, sliders and scrollbars ---
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=TRACK, bordercolor=TRACK,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=px(6))
    style.configure("Horizontal.TScale", background=MUTED, troughcolor=TRACK, bordercolor=TRACK, lightcolor=MUTED,
                    darkcolor=MUTED, sliderlength=px(22), sliderthickness=px(14))
    style.map("Horizontal.TScale", background=[("active", INK_2)], lightcolor=[("active", INK_2)],
              darkcolor=[("active", INK_2)])
    for bar in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
        style.configure(bar, background=EDGE, troughcolor=CARD, bordercolor=CARD, lightcolor=EDGE, darkcolor=EDGE,
                        arrowcolor=INK_2, arrowsize=px(13))
        style.map(bar, background=[("disabled", CARD), ("active", QUIET)], lightcolor=[("disabled", CARD)],
                  darkcolor=[("disabled", CARD)], arrowcolor=[("disabled", BORDER)])
    style.configure("TSeparator", background=BORDER)


@contextmanager
def print_colors():
    """Light colors while a chart is drawn for a saved report: it will be read on paper.

    Use it as `with theme.print_colors():` around drawing and saving the figure.
    """
    on_screen = {name: globals()[name] for name in PRINT_COLORS}
    globals().update(PRINT_COLORS)
    setup_matplotlib()
    try:
        yield
    finally:
        globals().update(on_screen)
        setup_matplotlib()


def setup_matplotlib() -> None:
    """Chart defaults: quiet axes, hairline grid, thin lines, the system typeface."""
    import warnings

    import matplotlib

    # A chart on a tab that has not been opened yet has no size; it is drawn again when shown.
    warnings.filterwarnings("ignore", message="constrained_layout not applied")
    matplotlib.rcParams.update(
        {
            "font.family": ["Ubuntu Sans", "Ubuntu", "DejaVu Sans", "sans-serif"],
            "font.size": 9.5,
            "figure.facecolor": CARD,
            "axes.facecolor": CARD,
            "savefig.facecolor": CARD,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": INK,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )
