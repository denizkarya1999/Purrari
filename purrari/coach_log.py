"""What the Coach writes down: one record per step, and the session log as plain text.

Kept apart from the window so it can be tested without one.
"""

from __future__ import annotations

import math
from pathlib import Path

from . import planner, theme
from .planner import RULE_AGENT, SEARCH_AGENT, Recommendation

NOT_LOGGED = "not logged"
_TRIGGERS = {"timer": "timer", "button": "Step now", "continue button": "Continue pressed",
             "stop button": "Stop pressed"}


def action_record(decided_by: str, search: Recommendation, rules: Recommendation,
                  log_search: bool = True, log_rules: bool = True) -> dict:
    """The agent columns of one logged step.

    An agent whose actions are not logged leaves its columns empty (None). The
    action taken is the action of the agent that decided, so it is empty too
    when that agent is not logged. Whether the agents differ is known only when
    both are logged.
    """
    if decided_by not in planner.AGENTS:
        raise ValueError(f"Unknown agent “{decided_by}”. Use “{SEARCH_AGENT}” or “{RULE_AGENT}”.")
    logged = {SEARCH_AGENT: log_search, RULE_AGENT: log_rules}
    acting = rules if decided_by == RULE_AGENT else search
    return {
        "decided_by": decided_by,
        "action_taken": acting.action if logged[decided_by] else None,
        "search_agent": search.action if log_search else None,
        "search_plan": " > ".join(search.plan) if log_search else None,
        "search_plan_cost": search.cost if log_search else None,
        "rule_agent": rules.action if log_rules else None,
        "agents_differ": search.action != rules.action if log_search and log_rules else None,
    }


def _fold(plan: str) -> str:
    """“wait > continue > continue” becomes “wait > continue x2”."""
    actions = [part for part in plan.split(" > ") if part]
    return planner.describe_plan(actions).replace(" → ", " > ").replace(" ×", " x")


def step_lines(row: dict) -> list[str]:
    """One logged step as a few lines of text."""
    if row.get("emotion"):
        face = f"{theme.display_name(row['emotion'])} {row['confidence']:.0%} (looks {row['looks']})"
    else:
        face = f"no face (looks {row['looks']})"
    said = f"the person said {row['person']}" if row.get("person") else "the person said nothing"
    asked, waits = row["questions_unanswered"], row["waits_since_question"]
    if asked:
        question = (f"{asked} question{'' if asked == 1 else 's'} without an answer, "
                    f"{waits} wait{'' if waits == 1 else 's'} since the last one")
    else:
        question = "no question open"

    search, rules, differ = row.get("search_agent"), row.get("rule_agent"), row.get("agents_differ")
    if search is None:
        search_line = NOT_LOGGED
    elif row.get("search_plan"):
        search_line = f"{search}. Plan: {_fold(row['search_plan'])}, cost {row['search_plan_cost']:g}."
    else:
        search_line = f"{search}."
    if rules is None:
        rules_line = NOT_LOGGED
    elif differ is None:
        rules_line = f"{rules}."
    else:
        rules_line = f"{rules} ({'differs from' if differ else 'same as'} the search)."

    taken = row.get("action_taken")
    last = f"Decided by {row['decided_by']}. Action taken: {NOT_LOGGED if taken is None else taken}."
    delay = row.get("camera_to_advice_ms")
    if delay is not None and math.isfinite(delay):
        last += f" Camera to advice: {delay:.0f} ms."
    return [
        f"Step {row['step']} | exchange {row['exchange']} | {row['seconds']:.1f} s | "
        f"{_TRIGGERS.get(row['trigger'], row['trigger'])}",
        f"  State: {row['stage']} stage, {face}, {said}, {question}.",
        f"  Uniform-cost search: {search_line}",
        f"  If-then rules: {rules_line}",
        f"  {last}",
    ]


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
