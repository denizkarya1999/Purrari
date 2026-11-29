"""Action comparison: the two agents side by side, from a saved session log.

In the log each agent runs its own exchange on the same input (the camera and the
button presses, or a video), and its decisions are written down apart from the
other agent's. This module puts the two next to each other: how each agent's exchange
went, how often the two decided on the same action at the same step, where they
differ, and, when the log carries reference actions, how often each agent matches
them.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import coach_log, planner
from .coach_log import AGENT_LINES, action_of, same_action
from .evaluation import wilson_interval
from .planner import ACTIONS, AGENTS, RULE_AGENT, RULES, SEARCH_AGENT

FEW_STEPS = 30  # below this the interval is too wide to say much
METHOD = (
    "Each agent runs its own exchange on the same input: the camera and the button presses, or a video. At a step "
    "each agent decides in the state of its own exchange, and its own action is taken there. So after the agents "
    "differ, each one goes on from the state its own choice led to, and the two may stand at different stages. A "
    "step is compared when both agents decided on an action at it; steps where one agent's exchange was already "
    "over, or where it was not logged, are left out. In a Coach session the person in front of the camera saw the "
    "advice of one agent only (“On screen” in the log), so the exchange of the other agent assumes the person would "
    "have looked and pressed the same. The person in a video saw no advice at all, so there both exchanges assume "
    "that. The interval is a 95% Wilson interval; it treats the steps as independent, which steps of one exchange "
    "are not, so read it as a rough guide."
)
STILL_GOING = "still going at the last logged step"


@dataclass
class Agreement:
    matches: int
    total: int

    @property
    def rate(self) -> float:
        return self.matches / self.total if self.total else float("nan")

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.matches, self.total)

    def text(self) -> str:
        """“12 of 16 (75.0%, 95% interval 50.5% to 89.8%)”."""
        if not self.total:
            return "no steps"
        low, high = self.interval
        return f"{self.matches} of {self.total} ({self.rate:.1%}, 95% interval {low:.1%} to {high:.1%})"


def exact_mcnemar(first_only: int, second_only: int) -> float | None:
    """Two-sided exact McNemar test for two agents judged at the same steps.

    Only the steps where exactly one agent matched its reference carry
    information. If the agents were equally good, each of those steps would be
    a coin flip. The result is the probability of a split at least this uneven.
    None when there is no such step.
    """
    n = first_only + second_only
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(min(first_only, second_only) + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass
class Run:
    """One agent's own exchange: what it did from the first step to the last one logged."""

    exchange: int
    agent: str
    actions: list[str]  # in the order it took them
    last_stage: str  # the stage of its last action
    outcome: str  # "ended", "finished", or "" when it was still going at the last logged step

    @property
    def steps(self) -> int:
        return len(self.actions)

    @property
    def standing(self) -> str:
        return {coach_log.ENDED: "ended", coach_log.FINISHED: "finished: every stage done"}.get(self.outcome,
                                                                                                 STILL_GOING)


@dataclass
class Reference:
    """How the agents do against reference actions written into the log."""

    search: Agreement  # over the steps where the agent has a reference action
    rules: Agreement
    both: int  # of the steps where both have one: both match, only one, neither
    search_only: int
    rules_only: int
    neither: int

    @property
    def p_value(self) -> float | None:
        return exact_mcnemar(self.search_only, self.rules_only)


@dataclass
class Comparison:
    rows: list[dict]  # every logged step
    both: list[dict]  # the steps at which both agents decided on an action
    same: Agreement
    cross: dict[tuple[str, str], int]  # (search agent's action, rules' action) -> steps
    by_looks: list[tuple[str, Agreement]]
    actions: dict[str, Counter]  # per agent: how often it chose each action
    rules_used: Counter  # rule number -> steps it decided
    runs: list[Run]  # each agent's own exchange, in the order of the log
    on_screen: Counter  # agent -> steps at which its advice was shown
    exchanges: int
    reference: Reference | None

    @property
    def differing(self) -> list[dict]:
        return [row for row in self.both if not same_action(row)]

    def warnings(self) -> list[str]:
        notes = []
        if not self.both:
            notes.append("At no step did both agents decide on an action, so there is nothing to compare. Switch on "
                         "both “Log the actions of” options in the Coach tab.")
        elif len(self.both) < FEW_STEPS:
            compared = "1 step was" if len(self.both) == 1 else f"{len(self.both)} steps were"
            notes.append(f"Only {compared} compared. With so few steps the interval is wide.")
        left_out = len(self.rows) - len(self.both)
        if self.both and left_out:
            notes.append(f"{left_out} logged step{'' if left_out == 1 else 's'} at which only one agent decided "
                         f"{'is' if left_out == 1 else 'are'} left out of the comparison.")
        return notes

    def summary(self) -> dict:
        def agreement(a: Agreement) -> dict:
            low, high = a.interval
            return {"matches": a.matches, "steps": a.total, "rate": _number(a.rate),
                    "interval_95": [_number(low), _number(high)]}

        result = {
            "logged_steps": len(self.rows),
            "compared_steps": len(self.both),
            "exchanges": self.exchanges,
            "same_action": agreement(self.same),
            "different_action": len(self.differing),
            "cross_table": {search: {rules: self.cross[search, rules] for rules in ACTIONS} for search in ACTIONS},
            "by_looks": {looks: agreement(a) for looks, a in self.by_looks},
            "actions": {agent: {action: counts[action] for action in ACTIONS}
                        for agent, counts in self.actions.items()},
            "rules_used": {f"rule {number}": self.rules_used[number] for number, *_ in RULES},
            "each_agents_exchange": [
                {"exchange": run.exchange, "agent": run.agent, "steps": run.steps, "actions": run.actions,
                 "last_stage": run.last_stage, "outcome": run.outcome or "still going"} for run in self.runs],
            "advice_on_screen": {agent: self.on_screen[agent] for agent in AGENTS},
        }
        if self.reference:
            r = self.reference
            result["reference"] = {
                "search_agent": agreement(r.search), "if_then_rules": agreement(r.rules),
                "both_match": r.both, "only_search_matches": r.search_only, "only_rules_match": r.rules_only,
                "neither_matches": r.neither, "mcnemar_p": r.p_value,
            }
        return result


def _number(value: float) -> float | None:
    return None if value != value else round(value, 4)


def _grouped(rows: list[dict], key: str) -> list[tuple[str, Agreement]]:
    """Agreement of the two agents for each value of `key`, in order of first appearance."""
    names = list(dict.fromkeys(row[key] for row in rows))
    return [(name, Agreement(sum(same_action(row) for row in rows if row[key] == name),
                             sum(row[key] == name for row in rows))) for name in names]


def _runs(rows: list[dict]) -> list[Run]:
    runs = []
    for exchange in dict.fromkeys(row["exchange"] for row in rows):
        for agent in AGENTS:
            entries = [row["agents"][agent] for row in rows if row["exchange"] == exchange and row["agents"][agent]]
            acted = [entry for entry in entries if entry["action"]]
            if acted:  # an agent that was not logged in this exchange has no run
                outcome = next((entry["outcome"] for entry in reversed(entries) if entry["outcome"]), "")
                runs.append(Run(exchange, agent, [entry["action"] for entry in acted], acted[-1]["stage"], outcome))
    return runs


def _reference(rows: list[dict]) -> Reference | None:
    def matches(row: dict, agent: str) -> bool | None:
        entry = row["agents"][agent]
        return entry["action"] == entry["reference"] if entry and entry["action"] and entry["reference"] else None

    search = [m for m in (matches(row, SEARCH_AGENT) for row in rows) if m is not None]
    rules = [m for m in (matches(row, RULE_AGENT) for row in rows) if m is not None]
    if not search and not rules:
        return None
    pairs = [pair for pair in ((matches(row, SEARCH_AGENT), matches(row, RULE_AGENT)) for row in rows)
             if None not in pair]
    return Reference(
        search=Agreement(sum(search), len(search)), rules=Agreement(sum(rules), len(rules)),
        both=pairs.count((True, True)), search_only=pairs.count((True, False)),
        rules_only=pairs.count((False, True)), neither=pairs.count((False, False)),
    )


def compare(rows: list[dict]) -> Comparison:
    """Put the two agents side by side over the logged steps (see coach_log for the keys of a step)."""
    both = [row for row in rows if same_action(row) is not None]
    cross = {(search, rules): 0 for search in ACTIONS for rules in ACTIONS}
    for row in both:
        cross[action_of(row, SEARCH_AGENT), action_of(row, RULE_AGENT)] += 1
    return Comparison(
        rows=rows,
        both=both,
        same=Agreement(sum(same_action(row) for row in both), len(both)),
        cross=cross,
        by_looks=_grouped(both, "looks"),
        actions={agent: Counter(action for action in (action_of(row, agent) for row in rows) if action)
                 for agent in AGENTS},
        rules_used=Counter(number for number in (coach_log.rule_number(row["agents"][RULE_AGENT]) for row in rows)
                           if number is not None),
        runs=_runs(rows),
        on_screen=Counter(row["on_screen"] for row in rows),
        exchanges=len({row["exchange"] for row in rows}),
        reference=_reference(rows),
    )


# ----------------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------------


def describe_p(p: float | None) -> str:
    if p is None:
        return "There is no step where exactly one agent matched its reference, so the two cannot be told apart."
    verdict = ("a split this uneven would be unusual if the agents were equally good"
               if p < 0.05 else "a split like this is well within chance if the agents were equally good")
    return f"Exact McNemar test on those steps: p = {p:.3f} ({verdict})."


def _face(row: dict) -> str:
    return f"{row['emotion']} {row['confidence']:.0%}" if row["emotion"] else "no face"


def _cells(entry: dict | None) -> tuple[str, str]:
    """The stage and the action of one agent at a step, as written in a table."""
    if entry is None:
        return "", coach_log.NOT_LOGGED
    if entry["action"] is None:
        return "", f"exchange {entry['outcome']}"
    return entry["stage"], entry["action"]


def _table(header: list[str], lines: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)]


def report_text(result: Comparison, notes: list[str], source: str) -> str:
    """The action-comparison report in Markdown."""
    def share(a: Agreement) -> str:
        return f"{a.matches} of {a.total}" + (f" ({a.rate:.0%})" if a.total else "")

    def decided(row: dict, agent: str) -> list[str]:
        entry = row["agents"][agent]
        questions = entry["questions_unanswered"]
        return [f"- {AGENT_LINES[agent]}, at the {entry['stage']} stage of its own exchange with {questions} "
                f"question{'' if questions == 1 else 's'} without an answer: **{entry['action']}**",
                *(f"  - {line}" for line in entry["trace"])]

    out = ["# Action comparison: uniform-cost search and if-then rules", "", f"Session log: `{source}`", ""]
    out += ["## Each agent's own exchange", "",
            "Both agents got the same input. Each one decided apart from the other, and its own action was taken "
            "in its own exchange.", ""]
    out += _table(["Exchange", "Agent", "Steps", *ACTIONS, "Last stage", "How it stands"],
                  [[run.exchange, AGENT_LINES[run.agent], run.steps, *(run.actions.count(action) for action in ACTIONS),
                    run.last_stage, run.standing] for run in result.runs])
    out += [""]
    for run in result.runs:
        sequence = planner.describe_plan(run.actions, arrow=" > ", times=" x")
        out += [f"- Exchange {run.exchange}, {AGENT_LINES[run.agent]}: {sequence}"]

    out += ["", "## The two agents at the same steps", ""]
    out += [f"- Logged steps: {len(result.rows)}, in {result.exchanges} "
            f"exchange{'' if result.exchanges == 1 else 's'}.",
            f"- Steps at which both agents decided on an action: {len(result.both)}.",
            f"- Same action: {result.same.text()}.",
            f"- Different action: {len(result.differing)}."]
    if any(result.on_screen[agent] for agent in AGENTS):  # a log made from a video has no advice on screen
        out += [f"- Advice on screen: uniform-cost search at {result.on_screen[SEARCH_AGENT]} steps, "
                f"the if-then rules at {result.on_screen[RULE_AGENT]}."]
    out += [""]
    for warning in result.warnings():
        out += [f"> {warning}", ""]
    out += ["Steps by the action of each agent (rows: uniform-cost search, columns: if-then rules):", ""]
    out += _table(["search \\ rules", *ACTIONS],
                  [[search, *(result.cross[search, rules] for rules in ACTIONS)] for search in ACTIONS])
    out += ["", "Same action by how the person looks:", ""]
    out += _table(["How the person looks", "Steps", "Same action"],
                  [[looks, a.total, share(a)] for looks, a in result.by_looks])

    out += ["", "## What each agent chose", ""]
    out += _table(["Action", "Uniform-cost search", "If-then rules"],
                  [[action, result.actions[SEARCH_AGENT][action], result.actions[RULE_AGENT][action]]
                   for action in ACTIONS])
    out += ["", "The rule that decided for the if-then rules:", ""]
    out += _table(["Rule", "Condition", "Action", "Steps"],
                  [[number, condition, action, result.rules_used[number]] for number, condition, _, action, _ in RULES])

    if result.reference:
        r = result.reference
        out += ["", "## Agreement with the reference actions", "",
                f"- Uniform-cost search matches its reference action: {r.search.text()}.",
                f"- If-then rules match their reference action: {r.rules.text()}.",
                f"- At the steps where both have one: both match in {r.both}, only the search in {r.search_only}, "
                f"only the rules in {r.rules_only}, neither in {r.neither}.",
                f"- {describe_p(r.p_value)}", "",
                "Agreement measures match with the reference actions written into the log, not clinical validity. "
                "Name the rubric and its source wherever you report these numbers."]

    out += ["", "## Steps where the agents differ", ""]
    if result.differing:
        for row in result.differing:
            out += [f"**Step {row['step']}** (exchange {row['exchange']}, {_face(row)}, looks {row['looks']}, "
                    f"person said {row['person'] or 'nothing'}).", "",
                    *decided(row, SEARCH_AGENT), *decided(row, RULE_AGENT), ""]
    else:
        out += ["None." if result.both else "At no step did both agents decide on an action.", ""]

    out += ["## How to read this", "", METHOD, "", "## The session", "", "```text", *notes, "```"]
    out += ["", "## Every logged step", ""]
    lines = []
    for row in result.rows:
        same = same_action(row)
        lines.append([row["step"], row["exchange"], _face(row), row["looks"], row["person"] or "nothing",
                      *_cells(row["agents"][SEARCH_AGENT]), *_cells(row["agents"][RULE_AGENT]),
                      "" if same is None else ("yes" if same else "no")])
    out += _table(["Step", "Exchange", "Emotion", "Looks", "Person said", "Search: stage", "Search: action",
                   "Rules: stage", "Rules: action", "Same"], lines)
    return "\n".join(out) + "\n"


def save_report(result: Comparison, notes: list[str], source: str, folder: Path) -> Path:
    """Write the report, the numbers behind it and a copy of the log to one folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "action_comparison_report.md").write_text(report_text(result, notes, source), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(result.summary(), indent=2) + "\n", encoding="utf-8")
    (folder / "session_log.txt").write_text(coach_log.log_text(result.rows, notes), encoding="utf-8")
    per_agent = ["action", "stage", "questions_unanswered", "waits_since_question", "exchange_after", "reference",
                 "how_it_decided"]
    with open(folder / "steps.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "exchange", "seconds", "trigger", "emotion", "confidence", "looks", "person",
                         "on_screen", *(f"search_{name}" for name in per_agent),
                         *(f"rules_{name}" for name in per_agent), "rule_number", "same_action"])
        for row in result.rows:
            same = same_action(row)
            cells = []
            for agent in AGENTS:
                entry = row["agents"][agent]
                if entry is None:
                    cells += [coach_log.NOT_LOGGED, "", "", "", "", "", ""]
                elif entry["action"] is None:
                    cells += ["", "", "", "", entry["outcome"], "", ""]
                else:
                    cells += [entry["action"], entry["stage"], entry["questions_unanswered"],
                              entry["waits_since_question"], entry["outcome"], entry["reference"] or "",
                              " / ".join(entry["trace"])]
            writer.writerow([
                row["step"], row["exchange"], row["seconds"], row["trigger"], row["emotion"],
                f"{row['confidence']:.2f}" if row["emotion"] else "", row["looks"], row["person"], row["on_screen"],
                *cells, coach_log.rule_number(row["agents"][RULE_AGENT]) or "",
                "" if same is None else ("yes" if same else "no"),
            ])
    return folder
