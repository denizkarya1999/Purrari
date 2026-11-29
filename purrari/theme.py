"""Colors, fonts and widget styles used across the application."""

from __future__ import annotations

import os
import re
import subprocess

# --- Surfaces and text -------------------------------------------------------
PAGE = "#f4f3ef"  # window background
CARD = "#ffffff"  # panels and chart background
INK = "#0b0b0b"  # main text
INK_2 = "#52514e"  # secondary text
MUTED = "#898781"  # axis labels, hints
GRID = "#e1e0d9"  # hairlines
AXIS = "#c3c2b7"
BORDER = "#dddcd5"
TRACK = "#ecebe6"  # empty part of a bar or slider
VIDEO_BACKGROUND = "#161615"
ACCENT = "#2a78d6"  # buttons, single-series charts
ACCENT_DARK = "#1c5cab"
ACCENT_LIGHT = "#86b6ef"
SECOND = "#eb6834"  # second series (validation curves)

GOOD = "#0ca30c"
WARNING = "#fab219"
CRITICAL = "#d03b3b"

# Light-to-dark blue ramp for the confusion matrix (one hue: darker = more faces).
BLUE_RAMP = ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# --- Emotion colors ----------------------------------------------------------
# One fixed color per emotion, the same in every tab. The order (the model's class
# order) was checked for colorblind safety: neighbors stay distinguishable, and a
# text label always accompanies the color.
EMOTION_COLORS = {
    "happy": "#eda100",
    "neutral": "#e87ba4",
    "sad": "#2a78d6",
    "surprise": "#1baf7a",
    "anger": "#e34948",
    "disgust": "#008300",
    "fear": "#6250d6",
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
_OTHER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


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


def text_on(color: str) -> str:
    """Black or white, whichever is readable on the given fill color."""
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return INK if luminance > 160 else "#ffffff"


def is_emotion_model(names: dict[int, str]) -> bool:
    """True when most of the model's classes are known emotions."""
    known = sum(1 for name in names.values() if emotion_key(name) in EMOTION_COLORS)
    return known >= max(1, len(names) / 2)


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))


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
    root.option_add("*TCombobox*Listbox.font", FONTS["body"])
    root.option_add("*TCombobox*Listbox.background", CARD)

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
    )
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
    style.configure("Warning.TLabel", background="#fdf3d8", foreground=INK, padding=(px(16), px(7)))

    style.configure("TButton", padding=(px(12), px(6)), background=CARD, bordercolor=AXIS, lightcolor=CARD,
                    darkcolor=CARD)
    style.map(
        "TButton",
        background=[("disabled", PAGE), ("pressed", GRID), ("active", "#f0efec")],
        foreground=[("disabled", MUTED)],
    )
    style.configure(
        "Accent.TButton", background=ACCENT, foreground="#ffffff", bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT
    )
    style.map(
        "Accent.TButton",
        background=[("disabled", AXIS), ("pressed", ACCENT_DARK), ("active", "#256abf")],
        foreground=[("disabled", "#ffffff")],
        bordercolor=[("disabled", AXIS)],
        lightcolor=[("disabled", AXIS)],
        darkcolor=[("disabled", AXIS)],
    )

    # Large buttons for the person's Continue and Stop answers in the Coach tab.
    style.configure("Big.TButton", padding=(px(14), px(12)), font=FONTS["heading"])
    style.configure("BigAccent.TButton", padding=(px(14), px(12)), font=FONTS["heading"], background=ACCENT,
                    foreground="#ffffff", bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT)
    style.map(
        "BigAccent.TButton",
        background=[("disabled", AXIS), ("pressed", ACCENT_DARK), ("active", "#256abf")],
        foreground=[("disabled", "#ffffff")],
        bordercolor=[("disabled", AXIS)],
        lightcolor=[("disabled", AXIS)],
        darkcolor=[("disabled", AXIS)],
    )
    style.configure("Note.TLabel", background="#fdf3d8", foreground=INK, padding=(px(10), px(6)))

    # A two-way switch made of radio buttons, for the choice of agent in the Coach tab.
    style.configure("Switch.Toolbutton", padding=(px(8), px(4)), anchor="center", font=FONTS["small_bold"],
                    background=CARD, foreground=INK_2, bordercolor=AXIS, lightcolor=CARD, darkcolor=CARD,
                    relief="solid", borderwidth=1)
    style.map(
        "Switch.Toolbutton",
        background=[("selected", ACCENT), ("pressed", GRID), ("active", "#f0efec")],
        foreground=[("selected", "#ffffff")],
        bordercolor=[("selected", ACCENT)],
        lightcolor=[("selected", ACCENT)],
        darkcolor=[("selected", ACCENT)],
    )

    style.configure("TCheckbutton", background=CARD, foreground=INK, indicatorbackground=CARD,
                    indicatorforeground="#ffffff", indicatormargin=(0, 0, px(6), 0), indicatorsize=px(13),
                    upperbordercolor=AXIS, lowerbordercolor=AXIS)
    style.map(
        "TCheckbutton",
        background=[("active", CARD)],
        indicatorbackground=[("selected", ACCENT), ("active", "#f0efec")],
        upperbordercolor=[("selected", ACCENT)],
        lowerbordercolor=[("selected", ACCENT)],
    )
    style.configure("TEntry", fieldbackground=CARD, bordercolor=AXIS, padding=px(4))
    style.configure("TCombobox", fieldbackground=CARD, background=CARD, bordercolor=AXIS, padding=px(4),
                    arrowcolor=INK_2, arrowsize=px(14))
    style.map("TCombobox", fieldbackground=[("readonly", CARD)], selectbackground=[("readonly", CARD)],
              selectforeground=[("readonly", INK)])
    style.configure("TSpinbox", fieldbackground=CARD, bordercolor=AXIS, padding=px(4), arrowcolor=INK_2,
                    arrowsize=px(11))

    style.configure("TNotebook", background=PAGE, borderwidth=0, tabmargins=(px(12), px(6), px(12), 0))
    style.configure("TNotebook.Tab", padding=(px(18), px(8)), background=PAGE, foreground=INK_2, font=FONTS["bold"])
    style.map(
        "TNotebook.Tab",
        background=[("selected", CARD), ("active", "#ecebe6")],
        foreground=[("selected", INK)],
        padding=[("selected", (px(18), px(8)))],
        expand=[("selected", (0, 0, 0, 0))],
    )
    style.configure(
        "Treeview", background=CARD, fieldbackground=CARD, foreground=INK, rowheight=px(26), bordercolor=BORDER,
        borderwidth=0, indent=px(8),
    )
    style.map("Treeview", background=[("selected", "#dbe9fb")], foreground=[("selected", INK)])
    style.configure("Treeview.Heading", background="#f3f2ee", foreground=INK_2, font=FONTS["bold"], relief="flat",
                    padding=(px(6), px(5)))
    style.map("Treeview.Heading", background=[("active", "#ecebe6")])

    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=TRACK, bordercolor=TRACK,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=px(6))
    style.configure("Horizontal.TScale", background=CARD, troughcolor=GRID, sliderlength=px(22),
                    sliderthickness=px(14))
    style.configure("Vertical.TScrollbar", background=CARD, troughcolor=PAGE, bordercolor=PAGE, arrowcolor=INK_2,
                    arrowsize=px(13))
    style.configure("TSeparator", background=BORDER)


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
