"""What the tabs share when they show the steps of a session: the titles and the steps table."""

from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .. import coach_log, config, planner, theme
from ..theme import px

ACTION_TITLES = {planner.WAIT: "Wait", planner.ASK: "Ask permission", planner.CONTINUE: "Continue", planner.END: "End"}
AGENT_TITLES = {planner.SEARCH_AGENT: "Uniform-cost search", planner.RULE_AGENT: "If-then rules"}
OVER_TITLES = {coach_log.ENDED: "Ended", coach_log.FINISHED: "Finished"}

# Every column the table can have: title and width. The widths hold the longest value, so a
# narrow window scrolls sideways and cuts nothing.
COLUMNS = {
    "step": ("Step", 48), "exchange": ("Exchange", 84), "time": ("Time", 60), "emotion": ("Emotion", 110),
    "looks": ("Looks", 64), "person": ("Person said", 98), "search_stage": ("Search stage", 106),
    "search": ("Search action", 116), "rules_stage": ("Rules stage", 106), "rules": ("Rules action", 116),
    "agents": ("Agents", 68),
}


def title_of(action: str | None) -> str:
    return ACTION_TITLES.get(action, "–")


def agent_cells(entry: dict | None) -> tuple[str, str]:
    """The two table cells of one agent at a step: the stage of its own exchange, and its action."""
    if entry is None:
        return "–", coach_log.NOT_LOGGED
    if entry["action"] is None:
        return OVER_TITLES[entry["outcome"]], "–"
    return entry["stage"].capitalize(), title_of(entry["action"])


def cells_of(row: dict) -> dict[str, str]:
    """One logged step as table cells, by column."""
    same = coach_log.same_action(row)  # None unless both agents decided on an action
    search_stage, search = agent_cells(row["agents"][planner.SEARCH_AGENT])
    rules_stage, rules = agent_cells(row["agents"][planner.RULE_AGENT])
    return {
        "step": str(row["step"]), "exchange": str(row["exchange"]), "time": f"{row['seconds']:.1f} s",
        "emotion": f"{row['emotion']} {row['confidence']:.0%}" if row["emotion"] else "No face",
        "looks": row["looks"].capitalize(), "person": row["person"].capitalize() or "–",
        "search_stage": search_stage, "search": search, "rules_stage": rules_stage, "rules": rules,
        "agents": "–" if same is None else ("Same" if same else "Differ"),
    }


def steps_summary(session) -> str:
    """A session in a few words: its steps, and how often the agents differ."""
    taken, logged = session.step_count, len(session.log)
    if logged == taken:
        steps = "1 step" if taken == 1 else f"{taken} steps"
    else:
        steps = f"{logged} of {taken} steps logged"
    if session.compared and session.compared == logged:
        differ = f"agents differ in {session.differ_count}"
    elif session.compared:
        differ = f"agents differ in {session.differ_count} of {session.compared} compared"
    else:
        differ = "agents not compared" if taken else "agents differ in 0"
    return f"{steps}  ·  {differ}"


def save_log(tab, session, notes: list[str], title: str, name: str) -> Path | None:
    """Ask where to put a session log and write it there as a text file. Returns the file, or None."""
    app = tab.app
    folder = app.log_folder if app.log_folder and app.log_folder.is_dir() else config.OUTPUTS_DIR
    folder.mkdir(exist_ok=True)
    chosen = filedialog.asksaveasfilename(parent=tab, title=title, initialdir=str(folder), defaultextension=".txt",
                                          initialfile=name, filetypes=[("Text file", "*.txt")])
    if not chosen:
        return None
    path = coach_log.text_path(chosen)  # always a .txt file
    if path != Path(chosen) and path.exists() and not messagebox.askyesno(
            config.APP_NAME, f"{path.name} already exists. Replace it?", parent=tab):
        return None
    try:
        session.save(path, notes)
    except OSError as error:
        messagebox.showerror(config.APP_NAME, f"Could not save the log to {path}.\n\n{error}", parent=tab)
        return None
    app.log_folder = path.parent  # the next dialog opens there
    return path


class StepsTable(ttk.Frame):
    """The logged steps, one row each. Each agent has its own stage and action: after the two
    differ, their exchanges are not at the same point. Rows where they differ are highlighted."""

    def __init__(self, parent, columns: tuple[str, ...], height: int = 5, on_select=None):
        super().__init__(parent, style="Card.TFrame")
        self.columns = columns
        self.steps: dict[str, dict] = {}  # table item -> logged step
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=height,
                                 selectmode="browse" if on_select else "none")
        for key in columns:
            title, width = COLUMNS[key]
            self.tree.heading(key, text=title, anchor="w")
            self.tree.column(key, width=px(width), minwidth=px(width), anchor="w", stretch=True)
        self.tree.tag_configure("differ", background=theme.HIGHLIGHT)
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        sideways = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=sideways.set)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        sideways.grid(row=1, column=0, sticky="ew")
        if on_select:
            self.tree.bind("<<TreeviewSelect>>", lambda _e: on_select(self.selected()))

    def add(self, row: dict) -> str:
        """Put a logged step at the end of the table and scroll to it."""
        cells = cells_of(row)
        differ = coach_log.same_action(row) is False
        item = self.tree.insert("", "end", tags=("differ",) if differ else (),
                                values=[cells[key] for key in self.columns])
        self.steps[item] = row
        self.tree.see(item)
        return item

    def clear(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self.steps = {}

    def selected(self) -> dict | None:
        chosen = self.tree.selection()
        return self.steps.get(chosen[0]) if chosen else None

    def select(self, item: str) -> None:
        self.tree.selection_set(item)
        self.tree.see(item)
