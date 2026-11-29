"""Training results tab: the model's facts and its loss and accuracy curves."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.figure import Figure

from .. import charts, config, theme
from ..detector import ModelInfo
from ..training_log import METRIC_COLUMNS, TrainingHistory, history_from_checkpoint, history_from_csv
from ..theme import px
from .widgets import Card, figure_canvas


class TrainingTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.history: TrainingHistory | None = None
        self.axes: list = []
        self.hover_lines: list = []
        self._build()

    def _build(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = Card(self, "Model and training setup", width=420)
        left.grid(row=0, column=0, sticky="ns")
        self.note = ttk.Label(left.body, text="", style="CardMuted.TLabel", wraplength=px(390), justify="left")
        self.note.pack(side="bottom", anchor="w", pady=(px(10), 0))
        table = ttk.Frame(left.body, style="Card.TFrame")
        table.pack(fill="both", expand=True)
        self.facts = ttk.Treeview(table, columns=("value",), show="tree", selectmode="none", height=20)
        self.facts.column("#0", width=px(176), stretch=False)
        self.facts.column("value", width=px(190), stretch=True)
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.facts.yview)
        self.facts.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.facts.pack(side="left", fill="both", expand=True)

        right = Card(self, "Training history")
        right.grid(row=0, column=1, sticky="nsew", padx=(px(12), 0))
        tools = ttk.Frame(right.body, style="Card.TFrame")
        tools.pack(fill="x")
        self.source_label = ttk.Label(tools, text="", style="CardMuted.TLabel")
        self.source_label.pack(side="left")
        ttk.Button(tools, text="Save figure…", command=self.save_figure).pack(side="right")
        ttk.Button(tools, text="Open results.csv…", command=self.open_csv).pack(side="right", padx=(0, px(6)))
        self.hover_label = ttk.Label(right.body, text="", style="CardMuted.TLabel")
        self.hover_label.pack(side="bottom", anchor="w", pady=(px(4), 0))
        self.figure, self.canvas = figure_canvas(right.body, on_hover=self._hover)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(px(8), 0))
        self._draw()

    # ------------------------------------------------------------------ model
    def refresh_model(self) -> None:
        info: ModelInfo | None = self.app.model_info
        self.facts.delete(*self.facts.get_children())
        self.history = None
        if info is not None:
            self.history = history_from_checkpoint(info.train_results, info.path.name)
            for name, value in self._fact_rows(info):
                self.facts.insert("", "end", text=name, values=(value,))
            if info.train_args.get("optimizer") == "auto":
                self.note.configure(text="Optimizer “auto”: Ultralytics chose the optimizer and the learning rate "
                                         "itself and did not use lr0. The learning rate rows show what was applied.")
            elif not info.train_args:
                self.note.configure(text="This file does not store its training settings.")
            else:
                self.note.configure(text="")
        self._draw()

    def _fact_rows(self, info: ModelInfo) -> list[tuple[str, str]]:
        """The facts worth knowing about the model, as (name, value) rows."""
        args = info.train_args
        names = [theme.display_name(info.names[i]) for i in sorted(info.names)]
        if len(names) > 10:
            class_rows = [("Classes", f"{len(names)} classes")]
        else:  # three names per row, so the list is never cut off
            lines = [", ".join(names[i:i + 3]) for i in range(0, len(names), 3)]
            class_rows = [("Classes" if i == 0 else "", line + ("," if i < len(lines) - 1 else ""))
                          for i, line in enumerate(lines)]
        rows = [
            ("File", info.path.name),
            ("Format", f"{info.format}, {info.file_size_mb:.1f} MB"),
            ("Runs on", info.device.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")),
        ]
        if info.parameters:
            rows.append(("Parameters", f"{info.parameters / 1e6:.1f} million"))
        rows.extend(class_rows)
        if info.trained_on:
            rows.append(("Trained on", _date(info.trained_on)))
        if info.ultralytics_version:
            rows.append(("Ultralytics version", info.ultralytics_version))
        for label, key in (("Started from", "model"), ("Dataset file", "data"), ("Epochs", "epochs"),
                           ("Image size", "imgsz"), ("Batch size", "batch"), ("Optimizer", "optimizer"),
                           ("Early-stop patience", "patience"), ("Mosaic off for last", "close_mosaic"),
                           ("Random seed", "seed")):
            if key in args:
                value = args[key]
                if key in ("model", "data"):
                    value = Path(str(value)).name
                if key == "close_mosaic":
                    value = f"{value} epochs"
                rows.append((label, str(value)))
        history = self.history
        if history is not None:
            rates = history.columns.get("lr/pg0")
            if rates is not None and len(rates):
                rows.append(("Learning rate, start", f"{rates[0]:.6f}"))
                rows.append(("Learning rate, end", f"{rates[-1]:.6f}"))
            best = history.best_epoch
            if best is not None:
                rows.append(("Best epoch", f"{best} of {int(history.epochs.max())}"))
                at_best = history.row(best)
                for column, label in METRIC_COLUMNS.items():
                    if column in at_best:
                        rows.append((f"{label}, best epoch", f"{at_best[column]:.3f}"))
        return rows

    # ------------------------------------------------------------------ chart
    def _draw(self) -> None:
        self.axes = charts.draw_training(self.figure, self.history)
        self.hover_lines = [axes.axvline(0, color=theme.INK_2, linewidth=0.8, visible=False) for axes in self.axes]
        self.canvas.draw_idle()
        if self.history is not None:
            self.source_label.configure(text=f"{len(self.history.epochs)} epochs, read from {self.history.source}")
            self.hover_label.configure(text="Move the mouse over a chart to read the values of one epoch.")
        else:
            self.source_label.configure(text="No training history loaded")
            self.hover_label.configure(text="")

    def _hover(self, event) -> None:
        if self.history is None or not self.axes:
            return
        inside = event.inaxes in self.axes and event.xdata is not None
        for line in self.hover_lines:
            line.set_visible(inside)
            if inside:
                line.set_xdata([round(event.xdata), round(event.xdata)])
        if inside:
            self.hover_label.configure(text=charts.training_hover_text(self.history, event.xdata))
        self.canvas.draw_idle()

    def open_csv(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Choose results.csv from a training run",
                                          filetypes=[("CSV file", "*.csv"), ("All files", "*")])
        if not path:
            return
        try:
            history = history_from_csv(path)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror(config.APP_NAME, f"Could not read this file: {error}")
            return
        if history is None:
            messagebox.showerror(config.APP_NAME, "This file has no “epoch” column, so it is not a training log.")
            return
        self.history = history
        self._draw()

    def save_figure(self) -> None:
        if self.history is None:
            return
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        path = filedialog.asksaveasfilename(
            parent=self, title="Save training curves", initialdir=config.OUTPUTS_DIR, defaultextension=".png",
            initialfile=f"training_curves_{datetime.now():%Y%m%d}.png", filetypes=[("PNG image", "*.png")])
        if path:
            figure = Figure(figsize=(11, 6.4), dpi=200, layout="constrained")
            charts.draw_training(figure, self.history)
            figure.savefig(path)
            self.app.set_status(f"Figure saved to {path}")

    def shutdown(self) -> None:
        pass


def _date(text: str) -> str:
    try:
        moment = datetime.fromisoformat(text)
        return f"{moment:%B} {moment.day}, {moment.year}"
    except ValueError:
        return text
