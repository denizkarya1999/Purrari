"""Action comparison: the two agents side by side, from a Coach session log.

The log has, for every logged step, the state and the action of each agent. This
module counts how often the two agents chose the same action, where they differ,
and, when the log carries reference actions, how often each agent matches them.

What the numbers can and cannot say: the steps are the ones that happened in the
session. After the agents differ, the exchange goes on with the action of the
agent that decided, so the other agent is never seen in the states its own choice
would have led to.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import coach_log
from .evaluation import wilson_interval
from .planner import ACTIONS, RULE_AGENT, RULES, SEARCH_AGENT

FEW_STEPS = 30  # below this the interval is too wide to say much
METHOD = (
    "Both agents get the same state at every step, so each step is a fair pair. The steps are the ones that "
    "happened in the session: after the agents differ, the exchange goes on with the action of the agent that "
    "decided, so the other agent is never seen in the states its own choice would have led to. A step logged "
    "with one agent only is left out of the comparison. The interval is a 95% Wilson interval; it treats the "
    "steps as independent, which steps of one exchange are not, so read it as a rough guide."
)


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
    """Two-sided exact McNemar test for two agents judged on the same steps.

    Only the steps where exactly one agent matched the reference carry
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
class Reference:
    """How the agents do against reference actions written into the log."""

    steps: int  # logged steps that carry a reference action
    search: Agreement
    rules: Agreement
    both: int  # of the steps with both agents: both match, only one, neither
    search_only: int
    rules_only: int
    neither: int

    @property
    def p_value(self) -> float | None:
        return exact_mcnemar(self.search_only, self.rules_only)


@dataclass
class Comparison:
    rows: list[dict]  # every logged step
    both: list[dict]  # the steps that have the actions of both agents
    same: Agreement
    cross: dict[tuple[str, str], int]  # (search agent's action, rules' action) -> steps
    by_looks: list[tuple[str, Agreement]]
    by_stage: list[tuple[str, Agreement]]
    actions: dict[str, Counter]  # per agent: how often it chose each action
    rules_used: Counter  # rule number -> steps it decided
    decided: Counter  # agent -> steps it decided
    exchanges: int
    reference: Reference | None

    @property
    def differing(self) -> list[dict]:
        return [row for row in self.both if row["agents_differ"]]

    def warnings(self) -> list[str]:
        notes = []
        if not self.both:
            notes.append("No step has the actions of both agents, so there is nothing to compare. Switch on both "
                         "“Log the actions of” options in the Coach tab.")
        elif len(self.both) < FEW_STEPS:
            notes.append(f"Only {len(self.both)} steps were compared. With so few steps the interval is wide.")
        left_out = len(self.rows) - len(self.both)
        if self.both and left_out:
            notes.append(f"{left_out} logged step{'' if left_out == 1 else 's'} with one agent only "
                         f"{'is' if left_out == 1 else 'are'} left out of the comparison.")
        if self.reference and self.reference.steps < len(self.rows):
            notes.append(f"{self.reference.steps} of {len(self.rows)} logged steps have a reference action.")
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
            "steps_decided_by": {agent: self.decided[agent] for agent in (SEARCH_AGENT, RULE_AGENT)},
            "cross_table": {search: {rules: self.cross[search, rules] for rules in ACTIONS} for search in ACTIONS},
            "by_looks": {looks: agreement(a) for looks, a in self.by_looks},
            "by_stage": {stage: agreement(a) for stage, a in self.by_stage},
            "actions": {agent: {action: counts[action] for action in ACTIONS}
                        for agent, counts in self.actions.items()},
            "rules_used": {f"rule {number}": self.rules_used[number] for number, *_ in RULES},
        }
        if self.reference:
            r = self.reference
            result["reference"] = {
                "steps_with_reference": r.steps, "search_agent": agreement(r.search), "if_then_rules": agreement(r.rules),
                "both_match": r.both, "only_search_matches": r.search_only, "only_rules_match": r.rules_only,
                "neither_matches": r.neither, "mcnemar_p": r.p_value,
            }
        return result


def _number(value: float) -> float | None:
    return None if value != value else round(value, 4)


def _grouped(rows: list[dict], key: str) -> list[tuple[str, Agreement]]:
    """Agreement of the two agents for each value of `key`, in order of first appearance."""
    names = list(dict.fromkeys(row[key] for row in rows))
    return [(name, Agreement(sum(not row["agents_differ"] for row in rows if row[key] == name),
                             sum(row[key] == name for row in rows))) for name in names]


def compare(rows: list[dict]) -> Comparison:
    """Count how the two agents compare over the logged steps (see coach_log for the keys of a step)."""
    both = [row for row in rows if row["search_agent"] is not None and row["rule_agent"] is not None]
    cross = {(search, rules): 0 for search in ACTIONS for rules in ACTIONS}
    for row in both:
        cross[row["search_agent"], row["rule_agent"]] += 1

    reference = None
    marked = [row for row in rows if row.get("reference")]
    if marked:
        search = [row for row in marked if row["search_agent"] is not None]
        rules = [row for row in marked if row["rule_agent"] is not None]
        pairs = [(row["search_agent"] == row["reference"], row["rule_agent"] == row["reference"])
                 for row in marked if row in both]
        reference = Reference(
            steps=len(marked),
            search=Agreement(sum(row["search_agent"] == row["reference"] for row in search), len(search)),
            rules=Agreement(sum(row["rule_agent"] == row["reference"] for row in rules), len(rules)),
            both=pairs.count((True, True)), search_only=pairs.count((True, False)),
            rules_only=pairs.count((False, True)), neither=pairs.count((False, False)),
        )

    return Comparison(
        rows=rows,
        both=both,
        same=Agreement(sum(not row["agents_differ"] for row in both), len(both)),
        cross=cross,
        by_looks=_grouped(both, "looks"),
        by_stage=_grouped(both, "stage"),
        actions={SEARCH_AGENT: Counter(row["search_agent"] for row in rows if row["search_agent"] is not None),
                 RULE_AGENT: Counter(row["rule_agent"] for row in rows if row["rule_agent"] is not None)},
        rules_used=Counter(number for number in map(coach_log.rule_number, rows) if number is not None),
        decided=Counter(row["decided_by"] for row in rows),
        exchanges=len({row["exchange"] for row in rows}),
        reference=reference,
    )


# ----------------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------------


def describe_p(p: float | None) -> str:
    if p is None:
        return "There is no step where exactly one agent matched the reference, so the two cannot be told apart."
    verdict = ("a split this uneven would be unusual if the agents were equally good"
               if p < 0.05 else "a split like this is well within chance if the agents were equally good")
    return f"Exact McNemar test on those steps: p = {p:.3f} ({verdict})."


def _face(row: dict) -> str:
    return f"{row['emotion']} {row['confidence']:.0%}" if row["emotion"] else "no face"


def _table(header: list[str], lines: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)]


def report_text(result: Comparison, notes: list[str], source: str) -> str:
    """The action-comparison report in Markdown."""
    def share(a: Agreement) -> str:
        return f"{a.matches} of {a.total}" + (f" ({a.rate:.0%})" if a.total else "")

    out = ["# Action comparison: uniform-cost search and if-then rules", "", f"Session log: `{source}`", ""]
    out += ["## The two agents at the same steps", ""]
    out += [f"- Logged steps: {len(result.rows)}, in {result.exchanges} "
            f"exchange{'' if result.exchanges == 1 else 's'}.",
            f"- Steps with the actions of both agents: {len(result.both)}.",
            f"- Same action: {result.same.text()}.",
            f"- Different action: {len(result.differing)}.",
            f"- Steps decided by uniform-cost search: {result.decided[SEARCH_AGENT]}, "
            f"by the if-then rules: {result.decided[RULE_AGENT]}.", ""]
    for warning in result.warnings():
        out += [f"> {warning}", ""]
    out += ["Steps by the action of each agent (rows: uniform-cost search, columns: if-then rules):", ""]
    out += _table(["search \\ rules", *ACTIONS],
                  [[search, *(result.cross[search, rules] for rules in ACTIONS)] for search in ACTIONS])

    out += ["", "## Where they agree", ""]
    out += _table(["How the person looks", "Steps", "Same action"],
                  [[looks, a.total, share(a)] for looks, a in result.by_looks])
    out += [""]
    out += _table(["Stage", "Steps", "Same action"], [[stage, a.total, share(a)] for stage, a in result.by_stage])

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
                f"- Logged steps with a reference action: {r.steps}.",
                f"- Uniform-cost search matches: {r.search.text()}.",
                f"- If-then rules match: {r.rules.text()}.",
                f"- On the steps with both agents: both match in {r.both}, only the search in {r.search_only}, "
                f"only the rules in {r.rules_only}, neither in {r.neither}.",
                f"- {describe_p(r.p_value)}", "",
                "Agreement measures match with the reference actions written into the log, not clinical validity. "
                "Name the rubric and its source wherever you report these numbers."]

    out += ["", "## Steps where the agents differ", ""]
    if result.differing:
        for row in result.differing:
            out += [f"**Step {row['step']}** (exchange {row['exchange']}, {row['stage']}, {_face(row)}, "
                    f"looks {row['looks']}, person said {row['person'] or 'nothing'}). "
                    f"Decided by {row['decided_by']}.", "",
                    f"- Uniform-cost search: **{row['search_agent']}**",
                    *(f"  - {line}" for line in row["search_trace"]),
                    f"- If-then rules: **{row['rule_agent']}**",
                    *(f"  - {line}" for line in row["rules_trace"]), ""]
    else:
        out += ["None." if result.both else "No step has both agents.", ""]

    out += ["## How to read this", "", METHOD, "", "## The session", "", "```text", *notes, "```"]
    out += ["", "## Every logged step", ""]
    out += _table(["Step", "Exchange", "Stage", "Emotion", "Looks", "Person said", "Decided by",
                   "Uniform-cost search", "If-then rules", "Same", "Reference"],
                  [[row["step"], row["exchange"], row["stage"], _face(row), row["looks"], row["person"] or "nothing",
                    row["decided_by"], row["search_agent"] or coach_log.NOT_LOGGED,
                    row["rule_agent"] or coach_log.NOT_LOGGED,
                    "" if row["agents_differ"] is None else ("no" if row["agents_differ"] else "yes"),
                    row.get("reference") or ""] for row in result.rows])
    return "\n".join(out) + "\n"


def save_report(result: Comparison, notes: list[str], source: str, folder: Path) -> Path:
    """Write the report, the numbers behind it and a copy of the log to one folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "action_comparison_report.md").write_text(report_text(result, notes, source), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(result.summary(), indent=2) + "\n", encoding="utf-8")
    (folder / "session_log.txt").write_text(coach_log.log_text(result.rows, notes), encoding="utf-8")
    with open(folder / "steps.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "exchange", "seconds", "trigger", "stage", "emotion", "confidence", "looks",
                         "person", "questions_unanswered", "waits_since_question", "decided_by", "action_taken",
                         "search_agent", "rule_agent", "rule_number", "agents_differ", "reference",
                         "how_the_search_decided", "how_the_rules_decided"])
        for row in result.rows:
            differ = row["agents_differ"]
            writer.writerow([
                row["step"], row["exchange"], row["seconds"], row["trigger"], row["stage"], row["emotion"],
                f"{row['confidence']:.2f}" if row["emotion"] else "", row["looks"], row["person"],
                row["questions_unanswered"], row["waits_since_question"], row["decided_by"],
                row["action_taken"] or "", row["search_agent"] or "", row["rule_agent"] or "",
                coach_log.rule_number(row) or "", "" if differ is None else ("yes" if differ else "no"),
                row.get("reference") or "", " / ".join(row["search_trace"]), " / ".join(row["rules_trace"]),
            ])
    return folder
