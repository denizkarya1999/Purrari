"""Tests for the action comparison: the two agents side by side, from a session log."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from purrari import coach_log, comparison
from purrari.planner import (
    ACTIONS,
    ASK,
    CONTINUE,
    END,
    RULE_AGENT,
    SEARCH_AGENT,
    WAIT,
    InteractionState,
    Observation,
    PlannerSettings,
    observe,
    rule_agent,
    search_agent,
    take,
)

S = PlannerSettings()
NOTES = ["Purrari coach session log", "Model: weights.pt"]


def session(emotions: list[str | None], decided_by: str = SEARCH_AGENT, log_search: bool = True,
            log_rules: bool = True, exchange: int = 1, first_step: int = 1) -> list[dict]:
    """The logged steps of one exchange in which the camera shows `emotions`, one per step."""
    state, rows = InteractionState(), []
    for step, emotion in enumerate(emotions, start=first_step):
        state = observe(state, Observation(emotion, 0.8), "", S)
        search, rules = search_agent(state, S), rule_agent(state, S)
        if search.action is None:
            break
        record = coach_log.action_record(decided_by, search, rules, log_search, log_rules)
        rows.append({"exchange": exchange, "step": step, "seconds": float(step), "trigger": "timer",
                     "stage": S.stages[state.stage], "emotion": (emotion or "").capitalize(), "confidence": 0.8,
                     "looks": state.comfort, "person": state.person, "questions_unanswered": state.prompts,
                     "waits_since_question": state.waited, **record, "camera_to_advice_ms": 60.0, "reference": None})
        state = take(state, (rules if decided_by == RULE_AGENT else search).action, S)
    return rows


class TwoAgentsAtTheSameSteps(unittest.TestCase):
    def setUp(self):
        # An uneasy person and nobody presses a button: the search asks, waits twice, asks again, waits twice
        # and ends. The rules ask at every step.
        self.rows = session(["fear"] * 10)
        self.result = comparison.compare(self.rows)

    def test_the_session_is_the_one_the_planner_tests_describe(self):
        self.assertEqual([row["search_agent"] for row in self.rows], [ASK, WAIT, WAIT, ASK, WAIT, WAIT, END])
        self.assertEqual({row["rule_agent"] for row in self.rows}, {ASK})

    def test_same_and_different_actions_are_counted(self):
        self.assertEqual((self.result.same.matches, self.result.same.total), (2, 7))
        self.assertEqual([row["step"] for row in self.result.differing], [2, 3, 5, 6, 7])
        low, high = self.result.same.interval
        self.assertTrue(0 < low < 2 / 7 < high < 1)
        self.assertEqual(self.result.same.text(), f"2 of 7 (28.6%, 95% interval {low:.1%} to {high:.1%})")

    def test_the_cross_table_has_every_pair_of_actions(self):
        self.assertEqual(len(self.result.cross), len(ACTIONS) ** 2)
        self.assertEqual(sum(self.result.cross.values()), 7)
        self.assertEqual((self.result.cross[ASK, ASK], self.result.cross[WAIT, ASK], self.result.cross[END, ASK]),
                         (2, 4, 1))

    def test_actions_rules_and_deciders_are_counted(self):
        self.assertEqual(dict(self.result.actions[SEARCH_AGENT]), {ASK: 2, WAIT: 4, END: 1})
        self.assertEqual(dict(self.result.actions[RULE_AGENT]), {ASK: 7})
        self.assertEqual(dict(self.result.rules_used), {4: 7})  # rule 4: the person looks uneasy
        self.assertEqual(dict(self.result.decided), {SEARCH_AGENT: 7})
        self.assertEqual(self.result.exchanges, 1)

    def test_agreement_is_split_by_looks_and_by_stage(self):
        rows = session(["happy", "fear", "fear", "happy", "happy"])
        result = comparison.compare(rows)
        looks = {name: (a.matches, a.total) for name, a in result.by_looks}
        self.assertEqual(looks, {"at ease": (3, 3), "uneasy": (1, 2)})
        self.assertEqual([name for name, _ in result.by_stage], ["greeting", "conversation", "closing"])
        self.assertEqual(sum(a.total for _, a in result.by_stage), len(rows))

    def test_few_steps_are_pointed_out(self):
        self.assertIn("Only 7 steps were compared", " ".join(self.result.warnings()))
        many = comparison.compare(session(["fear"] * 10) * 5)
        self.assertEqual(many.warnings(), [])


class StepsWithOneAgentOnly(unittest.TestCase):
    def test_they_are_listed_but_not_compared(self):
        rows = session(["fear"] * 3) + session(["fear"] * 3, log_rules=False, exchange=2, first_step=4)
        result = comparison.compare(rows)
        self.assertEqual((len(result.rows), len(result.both), result.exchanges), (6, 3, 2))
        self.assertEqual(result.same.total, 3)
        self.assertEqual(sum(result.actions[SEARCH_AGENT].values()), 6)  # what it chose is still counted
        self.assertEqual(sum(result.actions[RULE_AGENT].values()), 3)
        self.assertIn("3 logged steps with one agent only are left out", " ".join(result.warnings()))

    def test_a_log_without_any_pair_says_so(self):
        result = comparison.compare(session(["fear"] * 3, log_search=False))
        self.assertEqual((result.same.total, result.same.text()), (0, "no steps"))
        self.assertIn("nothing to compare", result.warnings()[0])
        self.assertIn("No step has both agents.", comparison.report_text(result, NOTES, "session.txt"))


class ReferenceActions(unittest.TestCase):
    def setUp(self):
        self.rows = session(["fear"] * 10)
        # A rubric that waits after a question and never ends on its own.
        for row, reference in zip(self.rows, [ASK, WAIT, WAIT, WAIT, WAIT, None, None]):
            row["reference"] = reference
        self.reference = comparison.compare(self.rows).reference

    def test_each_agent_is_scored_on_the_steps_that_have_a_reference(self):
        r = self.reference
        self.assertEqual(r.steps, 5)
        self.assertEqual((r.search.matches, r.search.total), (4, 5))
        self.assertEqual((r.rules.matches, r.rules.total), (1, 5))
        self.assertEqual((r.both, r.search_only, r.rules_only, r.neither), (1, 3, 0, 1))
        self.assertEqual(r.p_value, 0.25)  # three steps, all in favour of the search: 2 x (1/2)^3

    def test_a_log_without_reference_actions_has_no_reference_part(self):
        result = comparison.compare(session(["fear"] * 10))
        self.assertIsNone(result.reference)
        self.assertNotIn("reference", result.summary())
        self.assertNotIn("## Agreement with the reference actions", comparison.report_text(result, NOTES, "a.txt"))

    def test_exact_mcnemar(self):
        self.assertIsNone(comparison.exact_mcnemar(0, 0))
        self.assertEqual(comparison.exact_mcnemar(1, 1), 1.0)
        self.assertEqual(comparison.exact_mcnemar(5, 0), 2 / 32)
        self.assertEqual(comparison.exact_mcnemar(0, 5), comparison.exact_mcnemar(5, 0))


class Report(unittest.TestCase):
    def setUp(self):
        self.rows = session(["fear"] * 10)
        self.rows[1]["reference"] = WAIT
        self.result = comparison.compare(self.rows)

    def test_the_report_shows_how_each_agent_decided_where_they_differ(self):
        text = comparison.report_text(self.result, NOTES, "session.txt")
        self.assertIn("Session log: `session.txt`", text)
        self.assertIn("- Same action: 2 of 7 (28.6%", text)
        self.assertIn("| wait | 0 | 4 | 0 | 0 |", text)  # the search waited four times while the rules asked
        self.assertIn("**Step 2** (exchange 1, greeting, Fear 80%, looks uneasy, person said nothing)", text)
        self.assertIn("  - Plan: wait (1) > continue (1) x3 = cost 4", text)
        self.assertIn("  - Rule 4, the person looks uneasy: yes, so ask permission", text)
        self.assertIn("## Agreement with the reference actions", text)
        self.assertIn(comparison.METHOD, text)
        self.assertIn("```text\nPurrari coach session log\nModel: weights.pt\n```", text)

    def test_the_saved_folder_has_the_report_the_numbers_and_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            comparison.save_report(self.result, NOTES, "session.txt", Path(folder) / "report")
            saved = Path(folder) / "report"
            self.assertEqual(sorted(p.name for p in saved.iterdir()),
                             ["action_comparison_report.md", "session_log.txt", "steps.csv", "summary.json"])
            summary = json.loads((saved / "summary.json").read_text())
            self.assertEqual((summary["compared_steps"], summary["different_action"]), (7, 5))
            self.assertEqual(summary["same_action"]["matches"], 2)
            self.assertEqual(summary["cross_table"][WAIT][ASK], 4)
            self.assertEqual(summary["rules_used"]["rule 4"], 7)
            self.assertEqual(summary["reference"]["only_search_matches"], 1)
            self.assertEqual(summary["actions"][RULE_AGENT][CONTINUE], 0)
            # The copy of the log can be opened again and gives the same comparison.
            notes, rows = coach_log.read_log(saved / "session_log.txt")
            self.assertEqual((notes, rows), (NOTES, self.rows))
            with open(saved / "steps.csv", newline="", encoding="utf-8") as file:
                table = list(csv.DictReader(file))
            self.assertEqual(len(table), 7)
            self.assertEqual((table[1]["search_agent"], table[1]["rule_agent"], table[1]["agents_differ"],
                              table[1]["rule_number"], table[1]["reference"]), (WAIT, ASK, "yes", "4", WAIT))
            self.assertIn("Plan: wait (1)", table[1]["how_the_search_decided"])


if __name__ == "__main__":
    unittest.main()
