"""The planner settings window: emotion groups, the confidence needed, and the costs."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .. import config, planner, theme
from ..planner import PlannerSettings
from ..theme import px

_GROUP_TITLES = {planner.EASE: "At ease", planner.UNEASY: "Uneasy", planner.UNSURE: "Unsure"}
_GROUP_KEYS = {title: key for key, title in _GROUP_TITLES.items()}


def open_planner_settings(app) -> None:
    """Show the settings window, or bring it to the front when it is already open."""
    existing = getattr(app, "_planner_dialog", None)
    if existing is not None and existing.winfo_exists():
        existing.lift()
        existing.focus_set()
        return
    app._planner_dialog = PlannerDialog(app)


class PlannerDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app, background=theme.CARD, padx=px(18), pady=px(16))
        self.app = app
        self.title("Planner settings")
        self.transient(app)
        self.resizable(False, False)
        self.groups: dict[str, tk.StringVar] = {}
        self.sure = tk.DoubleVar()
        self.penalty = tk.DoubleVar()
        self.patience = tk.IntVar()
        self.early_end = tk.DoubleVar()
        self._build()
        self._fill(app.planner_settings)
        for variable in (*self.groups.values(), self.sure, self.penalty, self.patience, self.early_end):
            variable.trace_add("write", lambda *_: self._describe())
        self._describe()
        self.bind("<Escape>", lambda _e: self.destroy())

    def _build(self) -> None:
        ttk.Label(self, text="How each emotion counts", style="CardHeading.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(
            self, style="CardMuted.TLabel", wraplength=px(430), justify="left",
            text="At ease: the coach may continue. Uneasy: going on needs the person's permission. "
                 "Unsure: the coach waits for a clearer sign.",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(px(2), px(8)))
        row = 2
        for emotion in planner.DEFAULT_COMFORT:
            label = ttk.Frame(self, style="Card.TFrame")
            label.grid(row=row, column=0, sticky="w", pady=px(2))
            dot = tk.Canvas(label, width=px(12), height=px(12), background=theme.CARD, highlightthickness=0)
            dot.create_oval(1, 1, px(11), px(11), fill=theme.color_for(emotion), outline="")
            dot.pack(side="left", padx=(0, px(8)))
            ttk.Label(label, text=theme.display_name(emotion), style="Card.TLabel").pack(side="left")
            self.groups[emotion] = tk.StringVar()
            ttk.Combobox(self, textvariable=self.groups[emotion], values=list(_GROUP_KEYS), state="readonly",
                         width=12).grid(row=row, column=1, sticky="e", pady=px(2))
            row += 1

        ttk.Separator(self).grid(row=row, column=0, columnspan=2, sticky="ew", pady=px(12))
        ttk.Label(self, text="Confidence and costs", style="CardHeading.TLabel").grid(
            row=row + 1, column=0, columnspan=2, sticky="w", pady=(0, px(6)))
        row += 2
        fields = [
            ("Trust an emotion from a confidence of", self.sure, 0.05, 0.95, 0.05, "%.2f"),
            ("Extra cost of asking again (per open question)", self.penalty, 0.0, 20.0, 0.5, "%.1f"),
            ("Waits until a question counts as unanswered", self.patience, 1, 10, 1, "%.0f"),
            ("Extra cost of ending without a Stop press", self.early_end, 0.0, 50.0, 0.5, "%.1f"),
        ]
        for text, variable, low, high, increment, fmt in fields:
            ttk.Label(self, text=text, style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=px(3))
            ttk.Spinbox(self, textvariable=variable, from_=low, to=high, increment=increment, format=fmt,
                        width=7).grid(row=row, column=1, sticky="e", pady=px(3))
            row += 1
        ttk.Label(self, text="Every action costs 1. These are added on top.", style="CardMuted.TLabel").grid(
            row=row, column=0, columnspan=2, sticky="w")

        self.meaning = ttk.Label(self, text="", style="Note.TLabel", wraplength=px(420), justify="left")
        self.meaning.grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=(px(12), 0))

        buttons = ttk.Frame(self, style="Card.TFrame")
        buttons.grid(row=row + 2, column=0, columnspan=2, sticky="ew", pady=(px(14), 0))
        ttk.Button(buttons, text="Reset", command=lambda: self._fill(PlannerSettings(
            stages=self.app.planner_settings.stages))).pack(side="left")
        ttk.Button(buttons, text="Save as my defaults", command=self._save_defaults).pack(side="left", padx=(px(8), 0))
        self.apply_button = ttk.Button(buttons, text="Apply", style="Accent.TButton", command=self._apply)
        self.apply_button.pack(side="right")
        ttk.Button(buttons, text="Close", command=self.destroy).pack(side="right", padx=px(8))
        self.columnconfigure(0, weight=1)

    def _fill(self, settings: PlannerSettings) -> None:
        for emotion, variable in self.groups.items():
            variable.set(_GROUP_TITLES[settings.comfort.get(emotion, planner.UNSURE)])
        self.sure.set(round(settings.sure_confidence, 2))
        self.penalty.set(settings.repeat_penalty)
        self.patience.set(settings.patience)
        self.early_end.set(settings.early_end_cost)

    def _read(self) -> PlannerSettings:
        """The settings as typed. Raises ValueError when a field cannot be used."""
        try:
            values = (float(self.sure.get()), float(self.penalty.get()), int(self.patience.get()),
                      float(self.early_end.get()))
        except (tk.TclError, ValueError):
            raise ValueError("Every field needs a number.") from None
        current = self.app.planner_settings
        comfort = {**current.comfort, **{emotion: _GROUP_KEYS[v.get()] for emotion, v in self.groups.items()}}
        return PlannerSettings(stages=current.stages, comfort=comfort, sure_confidence=values[0],
                               repeat_penalty=values[1], patience=values[2], early_end_cost=values[3])

    def _describe(self) -> None:
        """Say in one sentence what the typed costs lead to."""
        try:
            settings = self._read()
        except ValueError as error:
            self.meaning.configure(text=str(error))
            self.apply_button.configure(state="disabled")
            return
        self.apply_button.configure(state="normal")
        self.meaning.configure(text=planner.describe_model(settings).splitlines()[-1])

    def _apply(self) -> bool:
        try:
            self.app.set_planner_settings(self._read())
        except ValueError as error:
            messagebox.showerror(config.APP_NAME, str(error), parent=self)
            return False
        return True

    def _save_defaults(self) -> None:
        if self._apply():
            self.app.planner_settings.save(config.PLANNER_SETTINGS_FILE)
            self.app.set_status(f"Planner settings saved to {config.PLANNER_SETTINGS_FILE}")
