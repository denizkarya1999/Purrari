"""Action comparison tab: both agents on the same scripted scenarios.

Shows how often the search agent and the if-then rules recommend the action the
reference rubric calls for, step by step, and writes the action-comparison report.
"""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.figure import Figure

from .. import charts, config, planner, scenarios, theme
from ..scenarios import ComparisonResult, ScenarioSet, StepResult
from ..theme import px
from .coach_tab import DIFFER_BACKGROUND, title_of
from .planner_dialog import open_planner_settings
from .widgets import Card, StatTile, figure_canvas, reading_text, set_text

NO_REFERENCE = "(not given)"


def _percent(value: float) -> str:
    return "–" if value != value else f"{value:.1%}"


class CompareTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.scenario_set: ScenarioSet | None = None
        self.result: ComparisonResult | None = None
        self.unsaved = False
        self.rows: dict[str, StepResult] = {}

        self.path = tk.StringVar()
        self.rubric = tk.StringVar()
        self.source = tk.StringVar()
        self.reference = tk.StringVar(value=NO_REFERENCE)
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
        ttk.Label(row, text="Scenarios", style="CardHeading.TLabel").pack(side="left")
        entry = ttk.Entry(row, textvariable=self.path)
        entry.pack(side="left", fill="x", expand=True, padx=(px(10), px(8)))
        entry.bind("<Return>", lambda _e: self.open(self.path.get()))
        ttk.Button(row, text="Open…", command=self.browse).pack(side="left")
        ttk.Button(row, text="Open example", command=lambda: self.open(config.EXAMPLE_SCENARIOS)).pack(
            side="left", padx=(px(6), 0))
        self.save_scenarios_button = ttk.Button(row, text="Save scenarios…", command=self.save_scenarios,
                                                state="disabled")
        self.save_scenarios_button.pack(side="left", padx=(px(6), 0))
        ttk.Button(row, text="Planner settings…", command=lambda: open_planner_settings(self.app)).pack(
            side="left", padx=(px(6), 0))
        self.save_button = ttk.Button(row, text="Save report…", style="Accent.TButton", command=self.save_report,
                                      state="disabled")
        self.save_button.pack(side="left", padx=(px(6), 0))

        row = ttk.Frame(setup.body, style="Card.TFrame")
        row.pack(fill="x", pady=(px(10), 0))
        ttk.Label(row, text="Reference rubric", style="Card.TLabel").pack(side="left")
        rubric = ttk.Entry(row, textvariable=self.rubric, width=30)
        rubric.pack(side="left", padx=(px(8), px(16)))
        ttk.Label(row, text="Source of the reference actions", style="Card.TLabel").pack(side="left")
        source = ttk.Entry(row, textvariable=self.source)
        source.pack(side="left", fill="x", expand=True, padx=(px(8), 0))
        for field in (rubric, source):
            field.bind("<Return>", lambda _e: self._rubric_edited())
            field.bind("<FocusOut>", lambda _e: self._rubric_edited())

        self.notes = ttk.Label(setup.body, style="Note.TLabel", justify="left", wraplength=px(1380),
                               text="Open a scenario file, or press “Open example” to see how it works.")
        self.notes.pack(fill="x", pady=(px(10), 0))
        self.notes.bind("<Configure>", lambda event: self.notes.configure(wraplength=max(px(200), event.width - px(24))))

        tiles = Card(self, padding=12)
        tiles.grid(row=1, column=0, sticky="ew", pady=(px(10), 0))
        self.tiles = {}
        names = [("search", "Search agent agrees", True), ("rules", "If-then rules agree", False),
                 ("scored", "Scored steps", False), ("paired", "Only one agent matches", False),
                 ("differ", "Agents differ", False)]
        for column, (key, label, hero) in enumerate(names):
            tile = StatTile(tiles.body, label, hero=hero)
            tile.grid(row=0, column=column, sticky="nw", padx=(0, px(34)))
            self.tiles[key] = tile

        book = ttk.Notebook(self)
        book.grid(row=2, column=0, sticky="nsew", pady=(px(10), 0))

        # --- every step, with the selected step explained on the right ---
        steps_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(steps_page, text="Steps")
        steps_page.columnconfigure(0, weight=1)
        steps_page.rowconfigure(0, weight=1)
        table = ttk.Frame(steps_page, style="Card.TFrame")
        table.grid(row=0, column=0, sticky="nsew")
        columns = [("scenario", "Scenario", 166), ("step", "Step", 50), ("stage", "Stage", 100),
                   ("emotion", "Emotion", 104), ("looks", "Looks", 68), ("person", "Person", 76),
                   ("reference", "Reference", 112), ("search", "Search agent", 136), ("rules", "If-then rules", 136)]
        self.table = ttk.Treeview(table, columns=[c for c, _, _ in columns], show="headings", selectmode="browse",
                                  height=6)
        for key, title, width in columns:
            self.table.heading(key, text=title, anchor="w")
            self.table.column(key, width=px(width), minwidth=px(40), anchor="w", stretch=key == "scenario")
        self.table.tag_configure("differ", background=DIFFER_BACKGROUND)
        self.table.tag_configure("over", foreground=theme.MUTED)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", lambda _e: self._show_step())

        detail = ttk.Frame(steps_page, style="Card.TFrame", width=px(390))
        detail.grid(row=0, column=1, sticky="ns", padx=(px(14), 0))
        detail.pack_propagate(False)
        ttk.Label(detail, text="Selected step", style="CardHeading.TLabel").pack(anchor="w")
        edit = ttk.Frame(detail, style="Card.TFrame")
        edit.pack(fill="x", pady=(px(8), 0))
        ttk.Label(edit, text="Reference action", style="Card.TLabel").pack(side="left")
        self.reference_box = ttk.Combobox(edit, textvariable=self.reference, state="disabled", width=16,
                                          values=[NO_REFERENCE] + [title_of(a) for a in planner.ACTIONS])
        self.reference_box.pack(side="left", padx=(px(8), 0))
        self.reference_box.bind("<<ComboboxSelected>>", lambda _e: self._reference_chosen())
        ttk.Label(detail, style="CardMuted.TLabel", wraplength=px(384), justify="left",
                  text="Set the action your rubric calls for here. Yellow rows: the two agents differ.").pack(
            anchor="w", pady=(px(4), 0))
        self.detail = ttk.Label(detail, text="", style="Card.TLabel", wraplength=px(384), justify="left")
        self.detail.pack(anchor="w", pady=(px(10), 0))

        # --- chart and the two small tables ---
        chart_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(chart_page, text="Agreement")
        chart_page.columnconfigure(0, weight=3, uniform="agreement")
        chart_page.columnconfigure(1, weight=2, uniform="agreement")
        chart_page.rowconfigure(0, weight=1)
        self.figure, self.canvas = figure_canvas(chart_page)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        tables = ttk.Frame(chart_page, style="Card.TFrame")
        tables.grid(row=0, column=1, sticky="nsew", padx=(px(14), 0))
        ttk.Label(tables, text="By reference action", style="CardHeading.TLabel").pack(anchor="w")
        self.by_action = self._small_table(tables, [("reference", "Reference action", 150), ("steps", "Steps", 60),
                                                    ("search", "Search agent", 130), ("rules", "If-then rules", 130)], 4)
        ttk.Label(tables, text="The same steps, both agents", style="CardHeading.TLabel").pack(
            anchor="w", pady=(px(14), 0))
        self.paired_label = ttk.Label(tables, text="", style="Card.TLabel", wraplength=px(480), justify="left")
        self.paired_label.pack(anchor="w", pady=(px(6), 0))
        self.paired_note = ttk.Label(tables, text="", style="CardMuted.TLabel", wraplength=px(480), justify="left")
        self.paired_note.pack(anchor="w", pady=(px(4), 0))
        tables.bind("<Configure>", lambda event: [label.configure(wraplength=max(px(200), event.width - px(8)))
                                                  for label in (self.paired_label, self.paired_note)])

        # --- how the numbers come about ---
        method_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(method_page, text="How the comparison is made")
        self.method = reading_text(method_page)

    def _small_table(self, parent, columns: list[tuple[str, str, int]], height: int) -> ttk.Treeview:
        table = ttk.Treeview(parent, columns=[c for c, _, _ in columns], show="headings", height=height,
                             selectmode="none")
        for index, (key, title, width) in enumerate(columns):
            anchor = "w" if index == 0 else "e"
            table.heading(key, text=title, anchor=anchor)
            table.column(key, width=px(width), anchor=anchor, stretch=index == 0)
        table.pack(fill="x", pady=(px(6), 0))
        return table

    # -------------------------------------------------------------- scenarios
    def browse(self) -> None:
        start = config.SCENARIOS_DIR if config.SCENARIOS_DIR.is_dir() else config.ROOT
        path = filedialog.askopenfilename(parent=self, title="Choose a scenario file", initialdir=start,
                                          filetypes=[("Scenario file", "*.yaml *.yml"), ("All files", "*")])
        if path:
            self.open(path)

    def open(self, path: str | Path) -> bool:
        if self.unsaved and not messagebox.askokcancel(
                config.APP_NAME, "The reference actions you changed are not saved. Open another file anyway?",
                parent=self):
            return False
        try:
            scenario_set = scenarios.load_scenarios(path)
            result = scenarios.compare(scenario_set, self.app.planner_settings)
        except (OSError, ValueError) as error:
            messagebox.showerror(config.APP_NAME, str(error), parent=self)
            return False
        self.scenario_set, self.result, self.unsaved = scenario_set, result, False
        self.path.set(str(path))
        self.rubric.set(scenario_set.rubric)
        self.source.set(scenario_set.source)
        self._show_result()
        self.app.set_status(f"Compared both agents on {len(result.steps)} steps from {Path(path).name}.")
        return True

    def run(self, keep: str | None = None) -> None:
        """Run both agents again, for example after a reference action or a setting changed."""
        if self.scenario_set is None:
            return
        try:
            self.result = scenarios.compare(self.scenario_set, self.app.planner_settings)
        except ValueError as error:
            messagebox.showerror(config.APP_NAME, str(error), parent=self)
            return
        self._show_result(keep)

    def planner_settings_changed(self) -> None:
        selection = self.table.selection()
        self.run(selection[0] if selection else None)

    def _rubric_edited(self) -> None:
        scenario_set = self.scenario_set
        if scenario_set is None:
            return
        rubric, source = self.rubric.get().strip(), self.source.get().strip()
        if (rubric, source) == (scenario_set.rubric, scenario_set.source):
            return
        scenario_set.rubric, scenario_set.source = rubric, source
        self.unsaved = True
        self._show_notes()

    def _reference_chosen(self) -> None:
        """The reference action of the selected step was set in the window."""
        selection = self.table.selection()
        if not selection or self.result is None:
            return
        step = self.rows[selection[0]].step
        chosen = self.reference.get()
        new = None if chosen == NO_REFERENCE else next(a for a in planner.ACTIONS if title_of(a) == chosen)
        if new == step.reference:
            return
        step.reference = new
        self.unsaved = True
        self.run(selection[0])  # later steps of the scenario may now be in another situation

    def save_scenarios(self) -> None:
        scenario_set = self.scenario_set
        if scenario_set is None:
            return
        self._rubric_edited()
        config.SCENARIOS_DIR.mkdir(exist_ok=True)
        name = "my_scenarios.yaml" if scenario_set.example or not scenario_set.path else scenario_set.path.name
        path = filedialog.asksaveasfilename(parent=self, title="Save scenarios", initialdir=config.SCENARIOS_DIR,
                                            initialfile=name, defaultextension=".yaml",
                                            filetypes=[("Scenario file", "*.yaml *.yml")])
        if not path:
            return
        if scenario_set.example and scenario_set.source:
            scenario_set.example = False  # a named source makes it the user's own rubric
        scenarios.save_scenarios(scenario_set, path)
        scenario_set.path = Path(path)
        self.path.set(path)
        self.unsaved = False
        self.run()
        self.app.set_status(f"Scenarios saved to {path}")

    # ---------------------------------------------------------------- results
    def _show_notes(self) -> None:
        result = self.result
        if result is None:
            text = "Open a scenario file, or press “Open example” to see how it works."
        else:
            notes = result.warnings()
            if self.unsaved:
                notes.append("Changes to the scenarios are not saved yet (“Save scenarios…”).")
            text = "  ".join(notes) if notes else (
                f"Reference actions: {result.scenario_set.rubric or 'rubric not named'}. "
                f"Source: {result.scenario_set.source}.")
        self.notes.configure(text=text)

    def _show_result(self, keep: str | None = None) -> None:
        result = self.result
        self.table.delete(*self.table.get_children())
        self.rows = {}
        self.by_action.delete(*self.by_action.get_children())
        self._show_notes()
        self._write_method()
        charts.draw_agreement(self.figure, result)
        self.canvas.draw_idle()
        has_result = result is not None
        self.save_scenarios_button.configure(state="normal" if has_result else "disabled")
        self.save_button.configure(state="normal" if has_result and result.scored else "disabled")
        if result is None:
            for tile in self.tiles.values():
                tile.set("–")
            self.paired_label.configure(text="")
            self.paired_note.configure(text="")
            self._show_step()
            return

        for index, s in enumerate(result.steps):
            key = str(index)
            self.rows[key] = s
            emotion = f"{theme.display_name(s.step.emotion)} {s.step.confidence:.0%}" if s.step.emotion else "No face"
            tags = ("over",) if s.over else (("differ",) if s.agents_differ else ())
            self.table.insert("", "end", iid=key, tags=tags, values=(
                s.scenario, s.number, s.stage.capitalize(), emotion, s.state.comfort.capitalize(),
                s.step.person.capitalize() or "–", title_of(s.step.reference) if s.step.reference else "–",
                self._cell(s.search.action, s.search_match), self._cell(s.rules.action, s.rules_match)))
        if keep in self.rows:
            self.table.selection_set(keep)
            self.table.see(keep)

        example = "  (example file)" if result.scenario_set.example else ""
        for key, agreement in (("search", result.search), ("rules", result.rules)):
            low, high = agreement.interval
            if agreement.total:
                self.tiles[key].set(_percent(agreement.rate), f"{agreement.matches} of {agreement.total} scored steps"
                                    f"{example}\n95% interval {_percent(low)} to {_percent(high)}")
            else:
                self.tiles[key].set("–", "no step has a reference action yet")
        self.tiles["scored"].set(f"{len(result.scored)} of {result.decided}", "steps with a reference action")
        paired, p = result.paired, result.p_value
        self.tiles["paired"].set(f"{paired['search_only']} : {paired['rules_only']}",
                                 "search agent : if-then rules\n"
                                 + ("no such step" if p is None else f"exact McNemar p = {p:.3f}"))
        self.tiles["differ"].set(f"{result.agents_differ} of {result.decided}", "steps with different actions")

        for row in result.by_reference():
            def share(a) -> str:
                return f"{a.matches} of {a.total}  ({_percent(a.rate)})" if a.total else "–"
            self.by_action.insert("", "end", values=(title_of(row["reference"]), row["steps"], share(row["search"]),
                                                     share(row["rules"])))
        self.paired_label.configure(
            text=f"Both match the reference: {paired['both']}.  Only the search agent: {paired['search_only']}.  "
                 f"Only the if-then rules: {paired['rules_only']}.  Neither: {paired['neither']}."
            if result.scored else "No step has a reference action yet.")
        self.paired_note.configure(text=scenarios.describe_p(p) if result.scored else "")
        self._show_step()

    @staticmethod
    def _cell(action: str | None, match: bool | None) -> str:
        if action is None:
            return "–"
        mark = "" if match is None else ("  ✓" if match else "  ✗")
        return title_of(action) + mark

    def _show_step(self) -> None:
        selection = self.table.selection()
        if not selection or selection[0] not in self.rows:
            self.detail.configure(text="Select a step in the table to see why each agent chose its action."
                                  if self.rows else "")
            self.reference_box.configure(state="disabled")
            self.reference.set(NO_REFERENCE)
            return
        s = self.rows[selection[0]]
        settings = self.app.planner_settings
        self.reference_box.configure(state="readonly")
        self.reference.set(title_of(s.step.reference) if s.step.reference else NO_REFERENCE)
        seen = f"{theme.display_name(s.step.emotion)} at {s.step.confidence:.0%}" if s.step.emotion else "no face"
        lines = [f"{s.scenario}, step {s.number}", "",
                 f"Stage: {s.stage}. The camera shows {seen}, so the person looks {s.state.comfort}."]
        if s.state.person:
            lines.append(f"The person pressed {s.state.person.capitalize()}.")
        if s.state.prompts:
            times = "once" if s.state.prompts == 1 else f"{s.state.prompts} times"
            fresh = s.state.waited < settings.patience
            lines.append(f"Asked {times} at this stage, " + (f"waited {s.state.waited} of {settings.patience}."
                                                           if fresh else "and no answer came."))
        if s.over:
            lines += ["", "The exchange was already over here, so there is nothing to decide and the step is not scored."]
        else:
            costs = ", ".join(f"{a} {c:g}" for a, c in s.search.options.items() if c is not None)
            lines += [
                "",
                f"Search agent: {title_of(s.search.action)}. {s.search.reason}",
                f"Plan: {' → '.join(s.search.plan)} (cost {s.search.cost:g}).",
                f"Cheapest plan by first action: {costs}.",
                "",
                f"If-then rules: {title_of(s.rules.action)}. {s.rules.reason}",
            ]
            if s.step.reference is None:
                lines += ["", "No reference action yet. The search agent's action carries the story to the next step."]
        if s.step.note:
            lines += ["", f"Note in the file: {s.step.note}"]
        self.detail.configure(text="\n".join(lines))

    def _write_method(self) -> None:
        settings = self.app.planner_settings
        text = "\n".join([
            "Both agents get the same emotion, confidence, stage and Continue or Stop press at every step.",
            "Each step is judged in the situation the script describes: the history (which stage it is, whether a "
            "question was already asked) is what the reference actions did up to that step. Where a step has no "
            "reference action, the search agent's own action carries the story on.",
            "Agreement: the share of scored steps where the agent's action is the reference action, with a Wilson "
            "95% interval. It measures the match with the chosen rubric, not clinical validity.",
            "Paired comparison: both agents are judged on the same steps, so only the steps where exactly one of "
            "them matches the reference can tell them apart. The exact McNemar test says how likely a split at "
            "least this uneven is when both agents are equally good.",
            "",
            "SEARCH AGENT (uniform-cost search)",
            planner.describe_model(settings),
            "",
            "IF-THEN RULES (baseline)",
            planner.RULES_TEXT,
        ])
        set_text(self.method, text)

    # ----------------------------------------------------------------- saving
    def save_report(self) -> None:
        if self.result is None:
            return
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        parent = filedialog.askdirectory(parent=self, title="Choose where to save the report folder",
                                         initialdir=config.OUTPUTS_DIR)
        if parent:
            folder = self.write_report(Path(parent) / f"action_comparison_{datetime.now():%Y%m%d_%H%M%S}")
            self.app.set_status(f"Action-comparison report saved to {folder}")

    def write_report(self, folder: Path) -> Path:
        scenarios.save_comparison(self.result, folder)
        figure = Figure(figsize=(7.6, 4.6), dpi=200, layout="constrained")
        charts.draw_agreement(figure, self.result)
        figure.savefig(folder / "agreement.png")
        return folder

    def refresh_model(self) -> None:
        """The comparison uses scripted emotions, not the camera: nothing depends on the model."""

    def shutdown(self) -> None:
        pass
