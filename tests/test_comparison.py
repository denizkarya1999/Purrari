"""Tests for the action comparison: the two agents side by side, from a session log."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from purrari import coach_log, comparison
from purrari.planner import ACTIONS, ASK, CONTINUE, END, RULE_AGENT, SEARCH_AGENT, WAIT

from .sessions import session

NOTES = ["Purrari coach session log", "Model: weights.pt"]


class TwoAgentsAtTheSameSteps(unittest.TestCase):
    def setUp(self):
        # An uneasy person and nobody presses a button. In its own exchange the search asks, waits twice, asks
        # again, waits twice and ends. In theirs the rules ask at every step.
        self.rows = session(["fear"] * 9)
        self.result = comparison.compare(self.rows)

    def test_only_steps_where_both_agents_decided_are_compared(self):
        self.assertEqual((len(self.result.rows), len(self.result.both)), (9, 7))  # the search's exchange ended at 7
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

    def test_every_action_of_an_agent_is_counted_also_where_the_other_had_none(self):
        self.assertEqual(dict(self.result.actions[SEARCH_AGENT]), {ASK: 2, WAIT: 4, END: 1})
        self.assertEqual(dict(self.result.actions[RULE_AGENT]), {ASK: 9})
        self.assertEqual(dict(self.result.rules_used), {4: 9})  # rule 4: the person looks uneasy
        self.assertEqual(dict(self.result.on_screen), {SEARCH_AGENT: 9})
        self.assertEqual(self.result.exchanges, 1)

    def test_each_agents_own_exchange_is_summed_up(self):
        search, rules = self.result.runs
        self.assertEqual((search.exchange, search.agent, search.steps), (1, SEARCH_AGENT, 7))
        self.assertEqual(search.actions, [ASK, WAIT, WAIT, ASK, WAIT, WAIT, END])
        self.assertEqual((search.last_stage, search.outcome, search.standing), ("greeting", "ended", "ended"))
        self.assertEqual((rules.agent, rules.steps, rules.outcome), (RULE_AGENT, 9, ""))
        self.assertEqual(rules.standing, comparison.STILL_GOING)

        finished = comparison.compare(session(["happy"] * 3)).runs
        self.assertEqual([(run.steps, run.last_stage, run.outcome) for run in finished], [(3, "closing", "finished")] * 2)

    def test_agreement_is_split_by_how_the_person_looks(self):
        result = comparison.compare(session(["happy", "fear", "fear", "happy", "happy"]))
        looks = {name: (a.matches, a.total) for name, a in result.by_looks}
        self.assertEqual(looks, {"at ease": (3, 3), "uneasy": (1, 2)})

    def test_few_steps_and_left_out_steps_are_pointed_out(self):
        warnings = " ".join(self.result.warnings())
        self.assertIn("Only 7 steps were compared", warnings)
        self.assertIn("2 logged steps at which only one agent decided are left out", warnings)
        many = comparison.compare(session(["fear"] * 7) * 5)
        self.assertEqual(many.warnings(), [])
        one = comparison.compare(session(["fear"]))
        self.assertIn("Only 1 step was compared", " ".join(one.warnings()))


class StepsWithOneAgentOnly(unittest.TestCase):
    def test_an_exchange_logged_with_one_agent_is_listed_but_not_compared(self):
        rows = session(["fear"] * 3) + session(["fear"] * 3, logged=(SEARCH_AGENT,), exchange=2, first_step=4)
        result = comparison.compare(rows)
        self.assertEqual((len(result.rows), len(result.both), result.exchanges), (6, 3, 2))
        self.assertEqual(sum(result.actions[SEARCH_AGENT].values()), 6)  # what it chose is still counted
        self.assertEqual(sum(result.actions[RULE_AGENT].values()), 3)
        self.assertEqual([(run.exchange, run.agent) for run in result.runs],
                         [(1, SEARCH_AGENT), (1, RULE_AGENT), (2, SEARCH_AGENT)])

    def test_a_log_without_any_pair_says_so(self):
        result = comparison.compare(session(["fear"] * 3, logged=(RULE_AGENT,)))
        self.assertEqual((result.same.total, result.same.text()), (0, "no steps"))
        self.assertIn("nothing to compare", result.warnings()[0])
        self.assertIn("At no step did both agents decide on an action.",
                      comparison.report_text(result, NOTES, "session.txt"))


class ReferenceActions(unittest.TestCase):
    def setUp(self):
        self.rows = session(["fear"] * 9)
        # A rubric that asks once and then waits. Each agent is judged in the state of its own exchange.
        for row in self.rows[:5]:
            for entry in row["agents"].values():
                entry["reference"] = WAIT if entry["questions_unanswered"] else ASK
        self.rows[7]["agents"][RULE_AGENT]["reference"] = WAIT  # a step at which the search's exchange was over
        self.reference = comparison.compare(self.rows).reference

    def test_each_agent_is_scored_on_its_own_steps(self):
        r = self.reference
        self.assertEqual((r.search.matches, r.search.total), (4, 5))  # asking a second time is the one miss
        self.assertEqual((r.rules.matches, r.rules.total), (1, 6))
        self.assertEqual((r.both, r.search_only, r.rules_only, r.neither), (1, 3, 0, 1))
        self.assertEqual(r.p_value, 0.25)  # three steps, all in favour of the search: 2 x (1/2)^3

    def test_a_log_without_reference_actions_has_no_reference_part(self):
        result = comparison.compare(session(["fear"] * 9))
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
        self.rows = session(["fear"] * 9)
        self.rows[1]["agents"][SEARCH_AGENT]["reference"] = WAIT
        self.result = comparison.compare(self.rows)

    def test_the_report_shows_each_agents_exchange_and_how_each_decided(self):
        text = comparison.report_text(self.result, NOTES, "session.txt")
        self.assertIn("Session log: `session.txt`", text)
        self.assertIn("| 1 | Uniform-cost search | 7 | 4 | 2 | 0 | 1 | greeting | ended |", text)
        self.assertIn(f"| 1 | If-then rules | 9 | 0 | 9 | 0 | 0 | greeting | {comparison.STILL_GOING} |", text)
        self.assertIn("- Exchange 1, Uniform-cost search: ask permission > wait x2 > ask permission > wait x2 > end",
                      text)
        self.assertIn("- Exchange 1, If-then rules: ask permission x9", text)
        self.assertIn("- Same action: 2 of 7 (28.6%", text)
        self.assertIn("| wait | 0 | 4 | 0 | 0 |", text)  # the search waited four times while the rules asked
        self.assertIn("**Step 3** (exchange 1, Fear 80%, looks uneasy, person said nothing).", text)
        self.assertIn("- Uniform-cost search, at the greeting stage of its own exchange with 1 question without an "
                      "answer: **wait**", text)
        self.assertIn("- If-then rules, at the greeting stage of its own exchange with 2 questions without an "
                      "answer: **ask permission**", text)
        self.assertIn("  - Plan: wait (1) > continue (1) x3 = cost 4", text)
        self.assertIn("  - Rule 4, the person looks uneasy: yes, so ask permission", text)
        self.assertIn("| 8 | 1 | Fear 80% | uneasy | nothing |  | exchange ended | greeting | ask permission |  |", text)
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
            self.assertEqual((summary["logged_steps"], summary["compared_steps"], summary["different_action"]),
                             (9, 7, 5))
            self.assertEqual(summary["same_action"]["matches"], 2)
            self.assertEqual(summary["cross_table"][WAIT][ASK], 4)
            self.assertEqual(summary["rules_used"]["rule 4"], 9)
            self.assertEqual(summary["actions"][RULE_AGENT][CONTINUE], 0)
            self.assertEqual([(run["agent"], run["steps"], run["outcome"]) for run in summary["each_agents_exchange"]],
                             [(SEARCH_AGENT, 7, "ended"), (RULE_AGENT, 9, "still going")])
            self.assertEqual(summary["reference"]["search_agent"]["matches"], 1)
            # The copy of the log can be opened again and gives the same comparison.
            notes, rows = coach_log.read_log(saved / "session_log.txt")
            self.assertEqual((notes, rows), (NOTES, self.rows))
            with open(saved / "steps.csv", newline="", encoding="utf-8") as file:
                table = list(csv.DictReader(file))
            self.assertEqual(len(table), 9)
            second = table[1]
            self.assertEqual((second["search_action"], second["rules_action"], second["same_action"]),
                             (WAIT, ASK, "no"))
            self.assertEqual((second["search_questions_unanswered"], second["rules_questions_unanswered"]), ("1", "1"))
            self.assertEqual((second["search_reference"], second["rule_number"]), (WAIT, "4"))
            self.assertIn("Plan: wait (1)", second["search_how_it_decided"])
            self.assertEqual((table[6]["search_action"], table[6]["search_exchange_after"]), (END, "ended"))
            self.assertEqual((table[7]["search_action"], table[7]["search_exchange_after"], table[7]["same_action"]),
                             ("", "ended", ""))


if __name__ == "__main__":
    unittest.main()
