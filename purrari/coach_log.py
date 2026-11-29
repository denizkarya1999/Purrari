"""The Coach's session log: what is written down for a step, the text file, and reading it back.

The log is a plain text file. After a few lines about the session it has one block
per logged step: the state, what each agent recommended and how it got there, and
the action that was taken. The Action comparison tab reads the same file.

A step in memory is a dict with these keys:

    exchange, step, seconds, trigger      which step, when, and what set it off
    stage, emotion, confidence, looks     what the camera showed ("" = no face)
    person                                "" (nothing), "continue" or "stop"
    questions_unanswered, waits_since_question
    search_agent, search_trace            the action, or None when not logged; lines on how it was reached
    rule_agent, rules_trace               the same for the if-then rules
    agents_differ                         None unless both agents are logged
    decided_by, action_taken              the action is None when the deciding agent is not logged
    camera_to_advice_ms                   None when unknown
    reference                             a reference action added by hand, or None
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from . import planner
from .planner import ACTIONS, AGENTS, RULE_AGENT, SEARCH_AGENT, Recommendation

NOT_LOGGED = "not logged"
SEARCH_LINE, RULES_LINE = "Uniform-cost search", "If-then rules"
REFERENCE_LINE = "Reference action"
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


def action_record(decided_by: str, search: Recommendation, rules: Recommendation,
                  log_search: bool = True, log_rules: bool = True) -> dict:
    """The agent part of one logged step.

    An agent whose actions are not logged leaves its action empty (None) and has
    no trace. The action taken is the action of the agent that decided, so it is
    empty too when that agent is not logged. Whether the agents differ is known
    only when both are logged.
    """
    if decided_by not in AGENTS:
        raise ValueError(f"Unknown agent “{decided_by}”. Use “{SEARCH_AGENT}” or “{RULE_AGENT}”.")
    logged = {SEARCH_AGENT: log_search, RULE_AGENT: log_rules}
    acting = rules if decided_by == RULE_AGENT else search
    return {
        "search_agent": search.action if log_search else None,
        "search_trace": search_trace(search) if log_search else [],
        "rule_agent": rules.action if log_rules else None,
        "rules_trace": rules_trace(rules) if log_rules else [],
        "agents_differ": search.action != rules.action if log_search and log_rules else None,
        "decided_by": decided_by,
        "action_taken": acting.action if logged[decided_by] else None,
    }


def step_lines(row: dict) -> list[str]:
    """One logged step as lines of text."""
    def action(value):
        return NOT_LOGGED if value is None else value

    face = f"{row['emotion']} {row['confidence']:.0%}" if row.get("emotion") else "no face"
    differ = row.get("agents_differ")
    lines = [
        f"Step {row['step']} | exchange {row['exchange']} | {row['seconds']:.1f} s | {row['trigger']}",
        f"  Stage: {row['stage']}",
        f"  Emotion: {face}, looks {row['looks']}",
        f"  Person said: {row.get('person') or 'nothing'}",
        f"  Questions without an answer: {row['questions_unanswered']}, "
        f"waits since the last one: {row['waits_since_question']}",
        f"  {SEARCH_LINE}: {action(row.get('search_agent'))}",
        *(f"    {line}" for line in row.get("search_trace", [])),
        f"  {RULES_LINE}: {action(row.get('rule_agent'))}",
        *(f"    {line}" for line in row.get("rules_trace", [])),
        f"  Agents: {'not compared' if differ is None else ('differ' if differ else 'same')}",
        f"  Decided by: {row['decided_by']}",
        f"  Action taken: {action(row.get('action_taken'))}",
    ]
    delay = row.get("camera_to_advice_ms")
    if delay is not None and math.isfinite(delay):
        lines.append(f"  Camera to advice: {delay:.0f} ms")
    if row.get("reference"):
        lines.append(f"  {REFERENCE_LINE}: {row['reference']}")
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


def _action(text: str, line_number: int, allow_none: bool = True) -> str | None:
    """An action as written in the log. “not logged” and an empty value mean none."""
    value = text.strip().rstrip(".").lower()
    if allow_none and value in ("", NOT_LOGGED):
        return None
    if value not in ACTIONS:
        raise ValueError(f"Line {line_number}: “{text.strip()}” is not an action. Use one of: {', '.join(ACTIONS)}.")
    return value


def parse_log(text: str) -> tuple[list[str], list[dict]]:
    """Read a session log. Returns (the notes at the top, the logged steps).

    Raises ValueError with the line number when a line cannot be understood.
    """
    notes: list[str] = []
    rows: list[dict] = []
    row: dict | None = None
    trace: list[str] | None = None  # where the indented lines under an agent go
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        header = _HEADER.match(line)
        if header:
            row = {
                "exchange": int(header[2]), "step": int(header[1]), "seconds": float(header[3]),
                "trigger": header[4].strip(), "stage": "", "emotion": "", "confidence": 0.0, "looks": "",
                "person": "", "questions_unanswered": 0, "waits_since_question": 0,
                "search_agent": None, "search_trace": [], "rule_agent": None, "rules_trace": [],
                "agents_differ": None, "decided_by": "", "action_taken": None, "camera_to_advice_ms": None,
                "reference": None,
            }
            rows.append(row)
            trace = None
            continue
        if row is None:
            notes.append(line)
            continue
        if not line.strip():
            continue
        if line.startswith("    ") and trace is not None:  # a line on how an agent decided
            trace.append(line.strip())
            continue
        key, colon, value = line.strip().partition(":")
        value = value.strip()
        if not colon:
            raise ValueError(f"Line {number}: expected “name: value” but found “{line.strip()}”.")
        trace = None
        if key == "Stage":
            row["stage"] = value
        elif key == "Emotion":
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
        elif key == "Questions without an answer":
            match = _QUESTIONS.match(value)
            if not match:
                raise ValueError(f"Line {number}: cannot read the open questions from “{value}”.")
            row["questions_unanswered"], row["waits_since_question"] = int(match[1]), int(match[2])
        elif key == SEARCH_LINE:
            row["search_agent"] = _action(value, number)
            trace = row["search_trace"]
        elif key == RULES_LINE:
            row["rule_agent"] = _action(value, number)
            trace = row["rules_trace"]
        elif key == "Agents":
            pass  # worked out again below from the two actions
        elif key == "Decided by":
            if value not in AGENTS:
                raise ValueError(f"Line {number}: “{value}” is not an agent. Use {SEARCH_AGENT} or {RULE_AGENT}.")
            row["decided_by"] = value
        elif key == "Action taken":
            row["action_taken"] = _action(value, number)
        elif key == "Camera to advice":
            match = _DELAY.match(value)
            row["camera_to_advice_ms"] = float(match[1]) if match else None
        elif key.lower() == REFERENCE_LINE.lower():
            row["reference"] = _action(value, number)
        else:
            raise ValueError(f"Line {number}: unknown entry “{key}”.")

    if not rows:
        raise ValueError("No steps found. Choose a session log saved with “Save session log…” in the Coach tab.")
    for row in rows:
        if row["search_agent"] is not None and row["rule_agent"] is not None:
            row["agents_differ"] = row["search_agent"] != row["rule_agent"]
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


def rule_number(row: dict) -> int | None:
    """The number of the rule that decided for the if-then rules, read from their trace."""
    for line in row.get("rules_trace", []):
        match = re.match(r"^Rule (\d+), .*: yes", line)
        if match:
            return int(match[1])
    return None
