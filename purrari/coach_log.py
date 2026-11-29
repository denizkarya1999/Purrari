"""The session log: what is written down for a step, the text file, and reading it back.

Each agent runs its own exchange on the same input: the camera and the button
presses in the Coach tab, or a video in the file tab. The log is a plain text file. After a few lines about the session it has
one block per logged step: what the camera showed, and then for each agent, apart
from the other, where its own exchange stands, the action it decided on and how it
got there. The Action comparison tab reads the same file.

A step in memory is a dict with these keys:

    exchange, step, seconds, trigger      which step, when, and what set it off
    emotion, confidence, looks            what the camera showed ("" = no face)
    person                                "" (nothing), "continue" or "stop"
    agents                                agent name -> what that agent did (below), or None when not logged
    on_screen                             the agent whose advice was shown large ("" for a video: none was)
    camera_to_advice_ms                   None when unknown

What one agent did at a step:

    action                                None when its exchange was already over
    stage, questions_unanswered, waits_since_question     where its own exchange stood
    trace                                 lines on how the action was reached
    outcome                               "" while its exchange goes on, else "ended" or "finished"
    reference                             a reference action added by hand, or None
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from . import planner
from .planner import ACTIONS, AGENTS, RULE_AGENT, SEARCH_AGENT, InteractionState, PlannerSettings, Recommendation

NOT_LOGGED = "not logged"
ENDED, FINISHED = "ended", "finished"  # how an exchange is over: it was ended, or every stage is done
AGENT_LINES = {SEARCH_AGENT: "Uniform-cost search", RULE_AGENT: "If-then rules"}
REFERENCE_LINE = "Reference action"
_OVER_LINE = "Its exchange after this action"
_HEADER = re.compile(r"^Step (\d+) \| exchange (\d+) \| ([\d.]+) s \| (.+)$")
_EMOTION = re.compile(r"^(?:(?P<name>.+) (?P<percent>\d+)%|no face), looks (?P<looks>.+)$")
_QUESTIONS = re.compile(r"^(\d+), waits since the last one: (\d+)$")
_DELAY = re.compile(r"^([\d.]+) ms$")


# ----------------------------------------------------------------------------
# Writing a step down
# ----------------------------------------------------------------------------


def search_trace(recommendation: Recommendation) -> list[str]:
    """How uniform-cost search reached its action: the plan with its costs and the other options."""
    if recommendation.action is None:
        return []
    lines = []
    if recommendation.plan:
        costs = recommendation.plan_costs if len(recommendation.plan_costs) == len(recommendation.plan) else None
        plan = planner.describe_plan(recommendation.plan, costs, arrow=" > ", times=" x")
        lines.append(f"Plan: {plan} = cost {recommendation.cost:g}")
        options = " | ".join(f"{action} {'not allowed' if cost is None else format(cost, 'g')}"
                             for action, cost in recommendation.options.items())
        lines.append(f"Cheapest plan by first action: {options}")
    lines.append(f"Reason: {recommendation.reason}")
    if recommendation.plan:
        lines.append(f"States expanded: {recommendation.expanded}")
    return lines


def rules_trace(recommendation: Recommendation) -> list[str]:
    """How the if-then rules reached their action: every rule tried, in order, up to the one that held."""
    return [f"Rule {number}, {condition}: " + (f"yes, so {recommendation.action}" if held else "no")
            for number, condition, held in recommendation.checks]


def outcome_of(state: InteractionState, settings: PlannerSettings) -> str:
    """“ended”, “finished”, or “” while the exchange goes on."""
    if state.ended:
        return ENDED
    return FINISHED if state.is_over(settings) else ""


def agent_entry(agent: str, state: InteractionState, recommendation: Recommendation, after: InteractionState,
                settings: PlannerSettings) -> dict:
    """What one agent did at a step of its own exchange.

    `state` is where its exchange stood when it decided and `after` where it
    stands once the action is taken. With no action (its exchange was already
    over) the two are the same.
    """
    entry = _blank_entry()
    if recommendation.action is None:
        entry["outcome"] = outcome_of(state, settings) or FINISHED
        return entry
    trace = rules_trace if agent == RULE_AGENT else search_trace
    entry.update(action=recommendation.action, stage=settings.stage_name(state.stage),
                 questions_unanswered=state.prompts, waits_since_question=state.waited,
                 trace=trace(recommendation), outcome=outcome_of(after, settings))
    return entry


def _blank_entry() -> dict:
    return {"action": None, "stage": "", "questions_unanswered": 0, "waits_since_question": 0, "trace": [],
            "outcome": "", "reference": None}


def take_step(states: dict[str, InteractionState], advice: dict[str, Recommendation], settings: PlannerSettings,
              logged: tuple[str, ...] = AGENTS) -> tuple[dict[str, InteractionState], dict[str, dict | None]]:
    """One step of both exchanges: each agent's own action is taken in its own exchange.

    Returns the new state of each exchange, and for each agent what it did (None
    for an agent that is not in `logged`: it acts all the same, but is not
    written down).
    """
    after, entries = {}, {}
    for agent in AGENTS:
        state, recommendation = states[agent], advice[agent]
        after[agent] = state if recommendation.action is None else planner.take(state, recommendation.action, settings)
        entries[agent] = (agent_entry(agent, state, recommendation, after[agent], settings)
                          if agent in logged else None)
    return after, entries


def worth_writing(entries: dict[str, dict | None]) -> bool:
    """A step is written down when at least one logged agent decided on an action at it."""
    return any(entry and entry["action"] for entry in entries.values())


def action_of(row: dict, agent: str) -> str | None:
    """The action `agent` decided on at this step. None when it is not logged or its exchange was over."""
    entry = row["agents"].get(agent)
    return entry["action"] if entry else None


def same_action(row: dict) -> bool | None:
    """Whether both agents decided on the same action at this step. None unless both decided on one."""
    search, rules = action_of(row, SEARCH_AGENT), action_of(row, RULE_AGENT)
    return None if search is None or rules is None else search == rules


def _agent_lines(agent: str, entry: dict | None) -> list[str]:
    title = AGENT_LINES[agent]
    if entry is None:
        return [f"  {title}: {NOT_LOGGED}"]
    if entry["action"] is None:
        return [f"  {title}: exchange {entry['outcome'] or FINISHED}"]
    lines = [
        f"  {title}: {entry['action']}",
        f"    Stage: {entry['stage']}",
        f"    Questions without an answer: {entry['questions_unanswered']}, "
        f"waits since the last one: {entry['waits_since_question']}",
        *(f"    {line}" for line in entry["trace"]),
    ]
    if entry["outcome"]:
        lines.append(f"    {_OVER_LINE}: {entry['outcome']}")
    if entry.get("reference"):
        lines.append(f"    {REFERENCE_LINE}: {entry['reference']}")
    return lines


def step_lines(row: dict) -> list[str]:
    """One logged step as lines of text."""
    face = f"{row['emotion']} {row['confidence']:.0%}" if row.get("emotion") else "no face"
    same = same_action(row)
    lines = [
        f"Step {row['step']} | exchange {row['exchange']} | {row['seconds']:.1f} s | {row['trigger']}",
        f"  Emotion: {face}, looks {row['looks']}",
        f"  Person said: {row.get('person') or 'nothing'}",
    ]
    for agent in AGENTS:
        lines += _agent_lines(agent, row["agents"].get(agent))
    lines.append(f"  Agents: {'not compared' if same is None else ('same' if same else 'differ')}")
    if row.get("on_screen"):
        lines.append(f"  On screen: {row['on_screen']}")
    delay = row.get("camera_to_advice_ms")
    if delay is not None and math.isfinite(delay):
        lines.append(f"  Camera to advice: {delay:.0f} ms")
    return lines


def log_text(rows: list[dict], notes: list[str]) -> str:
    """The session log as text: the notes about the session, then every logged step."""
    lines = list(notes)
    for row in rows:
        lines += ["", *step_lines(row)]
    return "\n".join(lines) + "\n"


def text_path(chosen: str | Path) -> Path:
    """The file to write: the chosen one, with “.txt” added when it has another ending."""
    path = Path(chosen)
    return path if path.suffix.lower() == ".txt" else path.with_name(path.name + ".txt")


# ----------------------------------------------------------------------------
# Reading a log back
# ----------------------------------------------------------------------------


def _action(text: str, line_number: int) -> str:
    """An action as written in the log."""
    value = text.strip().rstrip(".").lower()
    if value not in ACTIONS:
        raise ValueError(f"Line {line_number}: “{text.strip()}” is not an action. Use one of: {', '.join(ACTIONS)}.")
    return value


def _read_agent(value: str, line_number: int) -> dict | None:
    """The line that names an agent: its action, “not logged”, or that its exchange is over."""
    if value == NOT_LOGGED:
        return None
    entry = _blank_entry()
    if value in (f"exchange {ENDED}", f"exchange {FINISHED}"):
        entry["outcome"] = value.split()[1]
    else:
        entry["action"] = _action(value, line_number)
    return entry


def _read_detail(entry: dict, text: str, line_number: int) -> None:
    """One indented line under an agent: where its exchange stands, or how it decided."""
    key, colon, value = text.partition(":")
    value = value.strip()
    if colon and key == "Stage":
        entry["stage"] = value
    elif colon and key == "Questions without an answer":
        match = _QUESTIONS.match(value)
        if not match:
            raise ValueError(f"Line {line_number}: cannot read the open questions from “{value}”.")
        entry["questions_unanswered"], entry["waits_since_question"] = int(match[1]), int(match[2])
    elif colon and key == _OVER_LINE:
        if value not in (ENDED, FINISHED):
            raise ValueError(f"Line {line_number}: an exchange is “{ENDED}” or “{FINISHED}”, not “{value}”.")
        entry["outcome"] = value
    elif colon and key.lower() == REFERENCE_LINE.lower():
        entry["reference"] = _action(value, line_number)
    else:
        entry["trace"].append(text)


def parse_log(text: str) -> tuple[list[str], list[dict]]:
    """Read a session log. Returns (the notes at the top, the logged steps).

    Raises ValueError with the line number when a line cannot be understood.
    """
    agent_of_line = {line: agent for agent, line in AGENT_LINES.items()}
    notes: list[str] = []
    rows: list[dict] = []
    row: dict | None = None
    entry: dict | None = None  # the agent the indented lines belong to
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        header = _HEADER.match(line)
        if header:
            row = {"exchange": int(header[2]), "step": int(header[1]), "seconds": float(header[3]),
                   "trigger": header[4].strip(), "emotion": "", "confidence": 0.0, "looks": "", "person": "",
                   "agents": {agent: None for agent in AGENTS}, "on_screen": "", "camera_to_advice_ms": None}
            rows.append(row)
            entry = None
            continue
        if row is None:
            notes.append(line)
            continue
        if not line.strip():
            continue
        if line.startswith("    ") and entry is not None:
            _read_detail(entry, line.strip(), number)
            continue
        key, colon, value = line.strip().partition(":")
        value = value.strip()
        if not colon:
            raise ValueError(f"Line {number}: expected “name: value” but found “{line.strip()}”.")
        entry = None
        if key == "Emotion":
            match = _EMOTION.match(value)
            if not match:
                raise ValueError(f"Line {number}: cannot read the emotion from “{value}”.")
            row["looks"] = match["looks"]
            if match["name"]:
                row["emotion"], row["confidence"] = match["name"], int(match["percent"]) / 100
        elif key == "Person said":
            if value not in ("nothing", "continue", "stop"):
                raise ValueError(f"Line {number}: the person said “{value}”? Use nothing, continue or stop.")
            row["person"] = "" if value == "nothing" else value
        elif key in agent_of_line:
            entry = row["agents"][agent_of_line[key]] = _read_agent(value, number)
        elif key == "Agents":
            pass  # follows from the two actions
        elif key == "On screen":
            if value not in AGENTS:
                raise ValueError(f"Line {number}: “{value}” is not an agent. Use {SEARCH_AGENT} or {RULE_AGENT}.")
            row["on_screen"] = value
        elif key == "Camera to advice":
            match = _DELAY.match(value)
            row["camera_to_advice_ms"] = float(match[1]) if match else None
        else:
            raise ValueError(f"Line {number}: unknown entry “{key}”. A log saved by an older version of Purrari "
                             "cannot be read: save a new one in the Coach tab.")

    if not rows:
        raise ValueError("No steps found. Choose a log saved with “Save session log…” in the Coach tab or with "
                         "“Save action log…” for a video.")
    while notes and not notes[-1].strip():
        notes.pop()
    return notes, rows


def read_log(path: str | Path) -> tuple[list[str], list[dict]]:
    """Read a session log file. Raises ValueError or OSError with a readable message."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("There is no such file.")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} is not a text file.") from None
    return parse_log(text)


def rule_number(entry: dict | None) -> int | None:
    """The number of the rule that decided for the if-then rules, read from their trace."""
    for line in (entry or {}).get("trace", []):
        match = re.match(r"^Rule (\d+), .*: yes", line)
        if match:
            return int(match[1])
    return None
