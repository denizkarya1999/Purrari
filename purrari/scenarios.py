"""Scripted scenarios and the action comparison.

A scenario is a short script: at every step it says what the camera would show
(emotion and confidence), whether the person pressed Continue or Stop, and which
action the reference rubric calls for. Both agents are run on the same steps and
their actions are compared with the reference.

How a step is judged: both agents decide in the situation the script describes.
The history (was a question already asked, which stage is it) is what the
reference actions did up to that step. Where a step has no reference action, the
search agent's own action carries the history on.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import yaml

from . import planner
from .evaluation import wilson_interval
from .planner import ACTIONS, InteractionState, Observation, PlannerSettings, Recommendation

_ACTION_ALIASES = {
    "ask": planner.ASK,
    "ask for permission": planner.ASK,
    "prompt": planner.ASK,
    "stop": planner.END,
    "end interaction": planner.END,
    "go on": planner.CONTINUE,
    "proceed": planner.CONTINUE,
}
_NOTHING = {"", "none", "null", "no", "-", "–", "?"}


@dataclass
class Step:
    emotion: str | None  # None = no face in view
    confidence: float = 0.0
    person: str = planner.NO_PRESS  # Continue or Stop pressed before this step
    reference: str | None = None  # the rubric's action, None = not given yet
    note: str = ""
    stage: str | None = None  # optional: say outright which stage this step is in


@dataclass
class Scenario:
    name: str
    steps: list[Step]
    start_stage: str | None = None
    note: str = ""


@dataclass
class ScenarioSet:
    scenarios: list[Scenario]
    rubric: str = ""  # name of the reference rubric
    source: str = ""  # the psychology source the reference actions come from
    note: str = ""
    example: bool = False  # True for the file that only shows the format
    path: Path | None = None

    @property
    def n_steps(self) -> int:
        return sum(len(s.steps) for s in self.scenarios)


# ----------------------------------------------------------------------------
# Reading and writing scenario files (YAML)
# ----------------------------------------------------------------------------


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def parse_action(value) -> str | None:
    """'Ask permission', 'ask_permission' and 'ask' all mean the same action."""
    text = _text(value).lower().replace("_", " ").replace("-", " ")
    if text in _NOTHING:
        return None
    text = _ACTION_ALIASES.get(text, text)
    if text not in ACTIONS:
        raise ValueError(f"“{value}” is not an action. Use one of: {', '.join(ACTIONS)}.")
    return text


def _parse_step(data: dict) -> Step:
    if not isinstance(data, dict):
        raise ValueError("a step must be a mapping with at least an emotion")
    emotion = _text(data.get("emotion"))
    if emotion.lower() in _NOTHING or emotion.lower() in ("no face", "no_face"):
        emotion = ""
    try:
        confidence = float(data.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        raise ValueError(f"confidence “{data.get('confidence')}” is not a number") from None
    if not 0 <= confidence <= 1:
        raise ValueError(f"confidence {confidence} must be between 0 and 1")
    person = _text(data.get("person")).lower()
    person = planner.NO_PRESS if person in _NOTHING else person
    if person not in planner.PRESSES:
        raise ValueError(f"person “{data.get('person')}” must be continue, stop or left empty")
    return Step(emotion or None, confidence, person, parse_action(data.get("reference")), _text(data.get("note")),
                _text(data.get("stage")) or None)


def parse_scenarios(data: dict, path: Path | None = None) -> ScenarioSet:
    if not isinstance(data, dict) or not isinstance(data.get("scenarios"), list) or not data["scenarios"]:
        raise ValueError("The file needs a “scenarios:” list with at least one scenario.")
    rubric = data.get("rubric") or {}
    if isinstance(rubric, str):
        rubric = {"name": rubric}
    scenarios = []
    for number, entry in enumerate(data["scenarios"], start=1):
        name = _text(entry.get("name") if isinstance(entry, dict) else "") or f"Scenario {number}"
        steps = entry.get("steps") if isinstance(entry, dict) else None
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Scenario “{name}” has no steps.")
        parsed = []
        for index, step in enumerate(steps, start=1):
            try:
                parsed.append(_parse_step(step))
            except ValueError as error:
                raise ValueError(f"Scenario “{name}”, step {index}: {error}.") from None
        scenarios.append(Scenario(name, parsed, _text(entry.get("start_stage")) or None, _text(entry.get("note"))))
    return ScenarioSet(scenarios, _text(rubric.get("name")), _text(rubric.get("source")), _text(rubric.get("note")),
                       bool(rubric.get("example", False)), path)


def load_scenarios(path: str | Path) -> ScenarioSet:
    path = Path(path).expanduser()
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"{path.name} is not valid YAML: {error}") from None
    return parse_scenarios(data, path)


_FILE_HEADER = """\
# Scripted scenarios for the Purrari action comparison.
#
# rubric:     where the reference actions come from. Name the psychology source.
# scenarios:  each one is a short script, read from top to bottom.
#   emotion     what the camera shows: Happy, Neutral, Sad, Surprise, anger, disgust, fear, or none (no face)
#   confidence  the model's confidence for that emotion, 0 to 1
#   person      continue or stop when the person pressed that button before this step
#   reference   the action the rubric calls for: wait, ask permission, continue or end
#               (leave it out while it is not decided; the step is then not scored)
#   stage       optional: greeting, conversation or closing, to set the stage by hand
#   note        optional
"""


def scenarios_to_dict(scenario_set: ScenarioSet) -> dict:
    rubric = {"name": scenario_set.rubric, "source": scenario_set.source}
    if scenario_set.note:
        rubric["note"] = scenario_set.note
    if scenario_set.example:
        rubric["example"] = True
    scenarios = []
    for scenario in scenario_set.scenarios:
        entry: dict = {"name": scenario.name}
        if scenario.note:
            entry["note"] = scenario.note
        if scenario.start_stage:
            entry["start_stage"] = scenario.start_stage
        entry["steps"] = []
        for step in scenario.steps:
            item: dict = {"emotion": step.emotion or "none", "confidence": round(step.confidence, 3)}
            if step.stage:
                item["stage"] = step.stage
            if step.person:
                item["person"] = step.person
            if step.reference:
                item["reference"] = step.reference
            if step.note:
                item["note"] = step.note
            entry["steps"].append(item)
        scenarios.append(entry)
    return {"rubric": rubric, "scenarios": scenarios}


def save_scenarios(scenario_set: ScenarioSet, path: str | Path) -> None:
    body = yaml.safe_dump(scenarios_to_dict(scenario_set), sort_keys=False, allow_unicode=True, width=100)
    Path(path).write_text(_FILE_HEADER + "\n" + body)


# ----------------------------------------------------------------------------
# Running both agents on the scenarios
# ----------------------------------------------------------------------------


@dataclass
class StepResult:
    scenario: str
    number: int  # step number inside the scenario, starting at 1
    step: Step
    state: InteractionState  # the state both agents decided in
    stage: str
    search: Recommendation
    rules: Recommendation
    over: bool = False  # the exchange was already over: nothing to decide, not scored
    carried_by: str = ""  # which action moved the story on: "reference" or "search agent"

    @property
    def scored(self) -> bool:
        return self.step.reference is not None and not self.over

    @property
    def search_match(self) -> bool | None:
        return self.search.action == self.step.reference if self.scored else None

    @property
    def rules_match(self) -> bool | None:
        return self.rules.action == self.step.reference if self.scored else None

    @property
    def agents_differ(self) -> bool:
        return not self.over and self.search.action != self.rules.action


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
class ComparisonResult:
    steps: list[StepResult]
    settings: PlannerSettings
    scenario_set: ScenarioSet
    compared_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def scored(self) -> list[StepResult]:
        return [s for s in self.steps if s.scored]

    @property
    def search(self) -> Agreement:
        return Agreement(sum(bool(s.search_match) for s in self.scored), len(self.scored))

    @property
    def rules(self) -> Agreement:
        return Agreement(sum(bool(s.rules_match) for s in self.scored), len(self.scored))

    @property
    def paired(self) -> dict[str, int]:
        """The scored steps split by which agent matched the reference."""
        counts = {"both": 0, "search_only": 0, "rules_only": 0, "neither": 0}
        for s in self.scored:
            key = {(True, True): "both", (True, False): "search_only", (False, True): "rules_only"}.get(
                (bool(s.search_match), bool(s.rules_match)), "neither")
            counts[key] += 1
        return counts

    @property
    def p_value(self) -> float | None:
        paired = self.paired
        return exact_mcnemar(paired["search_only"], paired["rules_only"])

    @property
    def agents_differ(self) -> int:
        """Steps (scored or not) where the two agents recommend different actions."""
        return sum(s.agents_differ for s in self.steps)

    @property
    def decided(self) -> int:
        """Steps in which there was something to decide."""
        return sum(not s.over for s in self.steps)

    def by_reference(self) -> list[dict]:
        """Agreement of both agents, split by the action the reference asked for."""
        rows = []
        for action in ACTIONS:
            steps = [s for s in self.scored if s.step.reference == action]
            rows.append({
                "reference": action,
                "steps": len(steps),
                "search": Agreement(sum(bool(s.search_match) for s in steps), len(steps)),
                "rules": Agreement(sum(bool(s.rules_match) for s in steps), len(steps)),
            })
        return rows

    def warnings(self) -> list[str]:
        """Things a reader must know before trusting the agreement numbers."""
        notes = []
        if self.scenario_set.example:
            notes.append("This is the example file. Its reference actions only show the format; they are not a "
                         "rubric. Do not report these numbers as results.")
        elif not self.scenario_set.source:
            notes.append("The file names no source for its reference actions (rubric: source).")
        missing = self.decided - len(self.scored)
        if missing:
            notes.append(f"{missing} of {self.decided} steps have no reference action and are not scored.")
        after_end = sum(s.over for s in self.steps)
        if after_end:
            notes.append(f"{after_end} steps come after the exchange was already over and are not scored.")
        if 0 < len(self.scored) < 30:
            notes.append(f"Only {len(self.scored)} scored steps: the intervals are wide and a difference between "
                         "the agents can easily be chance.")
        return notes

    def summary(self) -> dict:
        def agreement(a: Agreement) -> dict:
            low, high = a.interval
            return {"matches": a.matches, "steps": a.total, "agreement": a.rate, "ci95": [low, high]}

        return {
            "compared_at": self.compared_at,
            "scenario_file": str(self.scenario_set.path) if self.scenario_set.path else "",
            "rubric": self.scenario_set.rubric,
            "rubric_source": self.scenario_set.source,
            "example_file": self.scenario_set.example,
            "scenarios": len(self.scenario_set.scenarios),
            "steps": len(self.steps),
            "scored_steps": len(self.scored),
            "search_agent": agreement(self.search),
            "rule_agent": agreement(self.rules),
            "paired": self.paired,
            "exact_mcnemar_p": self.p_value,
            "agents_differ_steps": self.agents_differ,
            "by_reference_action": [
                {"reference": r["reference"], "steps": r["steps"], "search_matches": r["search"].matches,
                 "rule_matches": r["rules"].matches} for r in self.by_reference()],
            "warnings": self.warnings(),
            "planner_settings": self.settings.to_dict(),
        }


def run_scenario(scenario: Scenario, settings: PlannerSettings) -> list[StepResult]:
    start = settings.stage_number(scenario.start_stage) if scenario.start_stage else 0
    state = InteractionState(stage=start)
    results = []
    for number, step in enumerate(scenario.steps, start=1):
        if step.stage is not None and not state.ended:
            stage = settings.stage_number(step.stage)
            if stage != state.stage:  # the script jumps to another stage: its questions start afresh
                state = replace(state, stage=stage, prompts=0, waited=0)
        state = planner.observe(state, Observation(step.emotion, step.confidence), step.person, settings)
        over = state.is_over(settings)
        search, rules = planner.search_agent(state, settings), planner.rule_agent(state, settings)
        follow, carried_by = (step.reference, "reference") if step.reference else (search.action, "search agent")
        results.append(StepResult(scenario.name, number, step, state, settings.stage_name(state.stage), search, rules,
                                  over, "" if over else carried_by))
        if not over and follow is not None:
            state = planner.take(state, follow, settings)
    return results


def compare(scenario_set: ScenarioSet, settings: PlannerSettings) -> ComparisonResult:
    """Run both agents on every step of every scenario."""
    steps: list[StepResult] = []
    for scenario in scenario_set.scenarios:
        try:
            steps.extend(run_scenario(scenario, settings))
        except ValueError as error:
            raise ValueError(f"Scenario “{scenario.name}”: {error}") from None
    return ComparisonResult(steps, settings, scenario_set)


# ----------------------------------------------------------------------------
# The saved report
# ----------------------------------------------------------------------------


def _percent(value: float) -> str:
    return "–" if value != value else f"{value:.1%}"


def _mark(match: bool | None) -> str:
    return "" if match is None else ("match" if match else "differs")


def describe_p(p: float | None) -> str:
    if p is None:
        return "There is no step where exactly one agent matched the reference, so the two cannot be told apart."
    verdict = ("a split this uneven would be unusual if the agents were equally good"
               if p < 0.05 else "a split like this is well within chance if the agents were equally good")
    return f"Exact McNemar test on those steps: p = {p:.3f} ({verdict})."


def report_text(result: ComparisonResult) -> str:
    """The action-comparison report as Markdown."""
    scenario_set, search, rules, paired = result.scenario_set, result.search, result.rules, result.paired
    lines = [
        "# Action-comparison report",
        "",
        f"- Compared: {result.compared_at}",
        f"- Scenario file: {scenario_set.path.name if scenario_set.path else 'not saved'}",
        f"- Reference rubric: {scenario_set.rubric or 'not named'}",
        f"- Source of the reference actions: {scenario_set.source or 'not named'}",
        f"- Scenarios: {len(scenario_set.scenarios)}, steps: {len(result.steps)}, "
        f"steps with a reference action that were scored: {len(result.scored)}",
    ]
    if result.warnings():
        lines += ["", "## Read this first", ""] + [f"- {note}" for note in result.warnings()]
    lines += [
        "",
        "## Agreement with the reference actions",
        "",
        "| Agent | Matches | Scored steps | Agreement | 95% interval |",
        "|---|---|---|---|---|",
    ]
    for name, a in (("Search agent (uniform-cost search)", search), ("If-then rules (baseline)", rules)):
        low, high = a.interval
        lines.append(f"| {name} | {a.matches} | {a.total} | {_percent(a.rate)} | {_percent(low)} to {_percent(high)} |")
    lines += [
        "",
        "Agreement is the share of scored steps where the agent's action is the reference action. It measures the "
        "match with the chosen rubric, not clinical validity. The interval is the Wilson score interval.",
        "",
        "## The same steps, both agents",
        "",
        "| | Steps |",
        "|---|---|",
        f"| Both match the reference | {paired['both']} |",
        f"| Only the search agent matches | {paired['search_only']} |",
        f"| Only the if-then rules match | {paired['rules_only']} |",
        f"| Neither matches | {paired['neither']} |",
        "",
        describe_p(result.p_value),
        f"The two agents recommend different actions in {result.agents_differ} of {result.decided} steps.",
        "",
        "## By reference action",
        "",
        "| Reference action | Scored steps | Search agent matches | If-then rules match |",
        "|---|---|---|---|",
    ]
    for row in result.by_reference():
        lines.append(f"| {row['reference']} | {row['steps']} | {row['search'].matches} | {row['rules'].matches} |")
    lines += [
        "",
        "## Every step",
        "",
        "| Scenario | Step | Stage | Emotion | Confidence | Looks | Person | Reference | Search agent | If-then rules |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in result.steps:
        lines.append(
            f"| {s.scenario} | {s.number} | {s.stage} | {s.step.emotion or 'no face'} | {s.step.confidence:.2f} | "
            f"{s.state.comfort} | {s.step.person or '–'} | {s.step.reference or '–'} | "
            f"{_with_mark(s.search.action, s.search_match)} | {_with_mark(s.rules.action, s.rules_match)} |")
    lines += [
        "",
        "## How the comparison was made",
        "",
        "Both agents get the same emotion, confidence, stage and Continue or Stop press at every step. Each step is "
        "judged in the situation the script describes: the history (which stage it is, whether a question was "
        "already asked) is what the reference actions did up to that step. Where a step has no reference action, "
        "the search agent's own action carries the story on.",
        "",
        "### Search agent",
        "",
        planner.describe_model(result.settings).replace("\n", "\n\n"),
        "",
        "### If-then rules",
        "",
        planner.RULES_TEXT,
        "",
    ]
    return "\n".join(lines)


def _with_mark(action: str | None, match: bool | None) -> str:
    text = action or "–"
    return text if match is None else f"{text} ({_mark(match)})"


def save_comparison(result: ComparisonResult, folder: Path) -> Path:
    """Write the report, the numbers behind it and the settings to one folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(result.summary(), indent=2) + "\n")
    (folder / "action_comparison_report.md").write_text(report_text(result))
    result.settings.save(folder / "planner_settings.json")
    save_scenarios(result.scenario_set, folder / "scenarios.yaml")

    with open(folder / "steps.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["scenario", "step", "stage", "emotion", "confidence", "looks", "person", "questions_unanswered",
                         "waits_since_question", "reference", "search_agent", "search_matches", "search_plan",
                         "search_plan_cost", "rule_agent", "rules_match", "story_carried_by", "note"])
        for s in result.steps:
            writer.writerow([
                s.scenario, s.number, s.stage, s.step.emotion or "", f"{s.step.confidence:.3f}", s.state.comfort,
                s.step.person, s.state.prompts, s.state.waited, s.step.reference or "", s.search.action or "",
                _mark(s.search_match), " > ".join(s.search.plan), "" if s.search.cost is None else f"{s.search.cost:g}",
                s.rules.action or "", _mark(s.rules_match), s.carried_by, s.step.note,
            ])

    with open(folder / "by_reference_action.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["reference_action", "scored_steps", "search_matches", "search_agreement", "rule_matches",
                         "rule_agreement"])
        for row in result.by_reference():
            writer.writerow([row["reference"], row["steps"], row["search"].matches,
                             "" if not row["steps"] else f"{row['search'].rate:.4f}", row["rules"].matches,
                             "" if not row["steps"] else f"{row['rules'].rate:.4f}"])
    return folder
