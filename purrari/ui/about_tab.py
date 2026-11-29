"""About tab: the version, what the application was developed for, the developer and the release date."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .. import config, theme
from ..theme import px
from .widgets import Card


class AboutTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        card = Card(self, padding=28)
        card.grid(row=0, column=0)  # in the middle of the tab, as large as its text
        icon = config.ASSETS_DIR / "icon-256.png"
        if icon.is_file():
            size = px(96)
            self._icon = ImageTk.PhotoImage(Image.open(icon).resize((size, size), Image.LANCZOS))
            tk.Label(card.body, image=self._icon, background=theme.CARD, borderwidth=0).pack(pady=(0, px(12)))
        ttk.Label(card.body, text="Purrari", style="Title.TLabel").pack()
        ttk.Label(card.body, text="Face-Based Emotion Detection", style="CardMuted.TLabel").pack(pady=(0, px(18)))
        for line in config.ABOUT_LINES:
            ttk.Label(card.body, text=line, style="Card.TLabel").pack(pady=px(3))

    def refresh_model(self) -> None:
        """Nothing here depends on the model."""

    def shutdown(self) -> None:
        """Nothing to stop."""
