"""Action comparison tab: the two agents side by side, from a Coach session log.

Open a log saved in the Coach tab. The tab shows how often uniform-cost search
and the if-then rules chose the same action, where they differ, and how each one
reached its action at every step. It also writes the action-comparison report.
"""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.figure import Figure

from .. import charts, coach_log, comparison, config
from ..comparison import Comparison
from ..theme import px
from .coach_tab import AGENT_SHORT, DIFFER_BACKGROUND, title_of
from .widgets import Card, FlowRow, StatTile, figure_canvas, reading_text, set_text

HINT = "Open a session log saved in the Coach tab with “Save session log…”."


def _percent(value: float) -> str:
    return "–" if value != value else f"{value:.1%}"


class CompareTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.result: Comparison | None = None
        self.notes_of_log: list[str] = []
        self.source: Path | None = None
        self.rows: dict[str, dict] = {}  # table item -> logged step
        self.path = tk.StringVar()
        self._build()
        self._show_result()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        setup = Card(self, padding=12)
        setup.grid(row=0, column=0, sticky="ew")
        row = ttk.Frame(setup.body, style="Card.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Session log", style="CardHeading.TLabel").pack(side="left")
        # Packed from the right first, so a narrow window shortens the path and not the buttons.
        self.save_button = ttk.Button(row, text="Save report…", command=self.save_report, state="disabled")
        self.save_button.pack(side="right", padx=(px(6), 0))
        ttk.Button(row, text="Open log…", style="Accent.TButton", command=self.browse).pack(side="right")
        entry = ttk.Entry(row, textvariable=self.path)
        entry.pack(side="left", fill="x", expand=True, padx=(px(10), px(8)))
        entry.bind("<Return>", lambda _e: self.open(self.path.get()))

        self.notes = ttk.Label(setup.body, style="Note.TLabel", justify="left", wraplength=px(1380), text=HINT)
        self.notes.pack(fill="x", pady=(px(10), 0))
        self.notes.bind("<Configure>", lambda event: self.notes.configure(wraplength=max(px(200), event.width - px(24))))

        tiles = Card(self, padding=12)
        tiles.grid(row=1, column=0, sticky="ew", pady=(px(10), 0))
        flow = FlowRow(tiles.body, gap=34)
        flow.pack(fill="x")
        self.tiles = {}
        for key, label, hero in [("same", "Agents choose the same action", True), ("compared", "Compared steps", False),
                                 ("differ", "Agents differ", False), ("logged", "Logged steps", False),
                                 ("reference", "Match the reference actions", False)]:
            self.tiles[key] = flow.add(StatTile(flow, label, hero=hero))

        book = ttk.Notebook(self)
        book.grid(row=2, column=0, sticky="nsew", pady=(px(10), 0))
        self.book = book

        # --- every step, with how each agent decided on the right ---
        steps_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(steps_page, text="Steps")
        steps_page.columnconfigure(0, weight=5, uniform="steps")
        steps_page.columnconfigure(1, weight=3, uniform="steps")
        steps_page.rowconfigure(0, weight=1)
        table = ttk.Frame(steps_page, style="Card.TFrame")
        table.grid(row=0, column=0, sticky="nsew")
        columns = [("step", "Step", 48), ("exchange", "Exchange", 84), ("stage", "Stage", 102),
                   ("emotion", "Emotion", 110), ("looks", "Looks", 64), ("person", "Person", 76),
                   ("decided", "Decided by", 94), ("search", "Search agent", 116), ("rules", "If-then rules", 116),
                   ("agents", "Agents", 68), ("reference", "Reference", 116)]
        self.columns = [key for key, _, _ in columns]
        self.table = ttk.Treeview(table, columns=self.columns, show="headings", selectmode="browse", height=6)
        for key, title, width in columns:
            self.table.heading(key, text=title, anchor="w")
            # Wide enough for the longest value, so a narrow window scrolls sideways and cuts nothing.
            self.table.column(key, width=px(width), minwidth=px(width), anchor="w", stretch=True)
        self.table.tag_configure("differ", background=DIFFER_BACKGROUND)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        sideways = ttk.Scrollbar(table, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=scroll.set, xscrollcommand=sideways.set)
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        sideways.grid(row=1, column=0, sticky="ew")
        self.table.bind("<<TreeviewSelect>>", lambda _e: self._show_step())

        detail = ttk.Frame(steps_page, style="Card.TFrame")
        detail.grid(row=0, column=1, sticky="nsew", padx=(px(14), 0))
        ttk.Label(detail, text="How each agent decided", style="CardHeading.TLabel").pack(anchor="w")
        ttk.Label(detail, text="Select a step. In yellow rows the two agents differ.", style="CardMuted.TLabel").pack(
            anchor="w", pady=(px(2), px(8)))
        self.detail = reading_text(detail)

        # --- the chart and the written summary ---
        summary_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(summary_page, text="Summary")
        summary_page.columnconfigure(0, weight=1, uniform="summary")
        summary_page.columnconfigure(1, weight=1, uniform="summary")
        summary_page.rowconfigure(0, weight=1)
        self.figure, self.canvas = figure_canvas(summary_page)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        report = ttk.Frame(summary_page, style="Card.TFrame")
        report.grid(row=0, column=1, sticky="nsew", padx=(px(14), 0))
        self.report = reading_text(report)

    # ---------------------------------------------------------------- the log
    def browse(self) -> None:
        folders = [self.source.parent if self.source else None, self.app.coach.log_folder, config.OUTPUTS_DIR]
        start = next((folder for folder in folders if folder and folder.is_dir()), config.ROOT)
        path = filedialog.askopenfilename(parent=self, title="Choose a coach session log", initialdir=str(start),
                                          filetypes=[("Text file", "*.txt"), ("All files", "*")])
        if path:
            self.open(path)

    def open(self, path: str | Path) -> bool:
        """Read a session log and compare the two agents on its steps."""
        if not str(path).strip():
            return False
        path = Path(str(path).strip()).expanduser()
        try:
            notes, rows = coach_log.read_log(path)
        except (OSError, ValueError) as error:
            messagebox.showerror(config.APP_NAME, f"Could not read {path.name}.\n\n{error}", parent=self)
            return False
        self.source, self.notes_of_log = path, notes
        self.path.set(str(path))
        self.result = comparison.compare(rows)
        self._show_result()
        self.app.set_status(f"Compared the two agents on {len(rows)} logged steps from {path.name}.")
        return True

    # ---------------------------------------------------------------- showing
    def _show_result(self) -> None:
        result = self.result
        self.table.delete(*self.table.get_children())
        self.rows = {}
        self.save_button.configure(state="normal" if result else "disabled")
        if result is None:
            for tile in self.tiles.values():
                tile.set("–")
            self.notes.configure(text=HINT)
            set_text(self.detail, "")
            set_text(self.report, "")
            charts.draw_cross_table(self.figure, None)
            self.canvas.draw_idle()
            return

        low, high = result.same.interval
        self.tiles["same"].set(_percent(result.same.rate),
                               f"{result.same.matches} of {result.same.total} steps"
                               + (f"  ·  95% interval {low:.0%} to {high:.0%}" if result.same.total else ""))
        self.tiles["compared"].set(str(len(result.both)), "with both agents logged")
        self.tiles["differ"].set(str(len(result.differing)), "yellow rows")
        self.tiles["logged"].set(str(len(result.rows)),
                                 f"in {result.exchanges} exchange{'' if result.exchanges == 1 else 's'}")
        if result.reference:
            r = result.reference
            self.tiles["reference"].set(f"{r.search.matches}/{r.search.total}  ·  {r.rules.matches}/{r.rules.total}",
                                        "search agent  ·  if-then rules")
        else:
            self.tiles["reference"].set("–", "no reference actions in the log")
        self.notes.configure(text="  ".join(result.warnings()) or
                             "Both agents got the same state at every step. Select a step to see how each one decided.")

        # The reference column is shown only for a log that has reference actions.
        self.table.configure(displaycolumns=[key for key in self.columns if key != "reference" or result.reference])
        for index, row in enumerate(result.rows):
            item = str(index)
            self.rows[item] = row
            differ = row["agents_differ"]
            emotion = f"{row['emotion']} {row['confidence']:.0%}" if row["emotion"] else "No face"
            self.table.insert("", "end", iid=item, tags=("differ",) if differ else (), values=(
                row["step"], row["exchange"], row["stage"].capitalize(), emotion, row["looks"].capitalize(),
                row["person"].capitalize() or "–", AGENT_SHORT.get(row["decided_by"], "–"),
                title_of(row["search_agent"]) if row["search_agent"] else coach_log.NOT_LOGGED,
                title_of(row["rule_agent"]) if row["rule_agent"] else coach_log.NOT_LOGGED,
                "–" if differ is None else ("Differ" if differ else "Same"),
                title_of(row["reference"]) if row["reference"] else "–"))
        set_text(self.report, comparison.report_text(result, self.notes_of_log, self.source.name))
        charts.draw_cross_table(self.figure, result)
        self.canvas.draw_idle()
        first = next((item for item, row in self.rows.items() if row["agents_differ"]), "0")
        self.table.selection_set(first)  # start on the first step where the agents differ
        self.table.see(first)

    def _show_step(self) -> None:
        selected = self.table.selection()
        row = self.rows.get(selected[0]) if selected else None
        set_text(self.detail, "\n".join(coach_log.step_lines(row)) if row else "")

    # ----------------------------------------------------------------- saving
    def save_report(self) -> None:
        if self.result is None:
            return
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        parent = filedialog.askdirectory(parent=self, title="Choose where to save the report folder",
                                         initialdir=str(config.OUTPUTS_DIR))
        if parent:
            folder = self.write_report(Path(parent) / f"action_comparison_{datetime.now():%Y%m%d_%H%M%S}")
            self.app.set_status(f"Action-comparison report saved to {folder}")

    def write_report(self, folder: Path) -> Path:
        comparison.save_report(self.result, self.notes_of_log, self.source.name, folder)
        figure = Figure(figsize=(6.4, 5.4), dpi=200, layout="constrained")
        charts.draw_cross_table(figure, self.result)
        figure.savefig(folder / "actions_of_both_agents.png")
        return folder

    def refresh_model(self) -> None:
        """The comparison reads a saved log, not the camera: nothing depends on the model."""

    def shutdown(self) -> None:
        pass
