"""Tests for the Coach's session log: each agent's own exchange, what is written down, and reading it back."""

import tempfile
import unittest
from pathlib import Path

from purrari import coach_log
from purrari.planner import (
    AGENTS,
    ASK,
    CONTINUE,
    END,
    RULE_AGENT,
    SEARCH_AGENT,
    WAIT,
    InteractionState,
    Observation,
    observe,
    rule_agent,
    search_agent,
)

from .sessions import S, session

NOTES = ["Purrari coach session log", "Model: weights.pt", "How the if-then rules decide:", "  1. Stop was pressed: end."]


def actions(rows: list[dict], agent: str) -> list[str | None]:
    return [coach_log.action_of(row, agent) for row in rows]


class EachAgentRunsItsOwnExchange(unittest.TestCase):
    """Both agents see the same thing; each one's action is taken in its own exchange only."""

    def setUp(self):
        # An uneasy person and nobody presses a button.
        self.rows = session(["fear"] * 9)

    def test_each_agent_follows_its_own_decisions(self):
        self.assertEqual(actions(self.rows, SEARCH_AGENT), [ASK, WAIT, WAIT, ASK, WAIT, WAIT, END, None, None])
        self.assertEqual(actions(self.rows, RULE_AGENT), [ASK] * 9)

    def test_the_exchanges_drift_apart_after_the_agents_differ(self):
        def questions(agent):
            return [row["agents"][agent]["questions_unanswered"] for row in self.rows[:7]]

        self.assertEqual(questions(SEARCH_AGENT), [0, 1, 1, 1, 2, 2, 2])  # it asked twice and waited in between
        self.assertEqual(questions(RULE_AGENT), [0, 1, 2, 3, 4, 5, 6])  # it asked at every step
        self.assertEqual([row["agents"][SEARCH_AGENT]["waits_since_question"] for row in self.rows[:7]],
                         [0, 0, 1, 2, 0, 1, 2])

    def test_an_exchange_that_is_over_takes_no_more_actions_while_the_other_goes_on(self):
        ended = self.rows[6]["agents"][SEARCH_AGENT]
        self.assertEqual((ended["action"], ended["outcome"]), (END, coach_log.ENDED))
        later = self.rows[7]["agents"][SEARCH_AGENT]
        self.assertEqual((later["action"], later["outcome"], later["trace"]), (None, coach_log.ENDED, []))
        self.assertEqual(self.rows[7]["agents"][RULE_AGENT]["outcome"], "")  # the rules never end on their own

    def test_a_press_reaches_both_exchanges(self):
        rows = session(["fear", "fear", ("fear", "continue"), "happy", "happy", "happy"])
        self.assertEqual(actions(rows, SEARCH_AGENT), [ASK, WAIT, CONTINUE, CONTINUE, CONTINUE])
        self.assertEqual(actions(rows, RULE_AGENT), [ASK, ASK, CONTINUE, CONTINUE, CONTINUE])
        self.assertEqual([row["person"] for row in rows], ["", "", "continue", "", ""])
        for agent in AGENTS:  # both went through every stage, so the steps stop there
            self.assertEqual([row["agents"][agent]["stage"] for row in rows][2:], ["greeting", "conversation", "closing"])
            self.assertEqual(rows[-1]["agents"][agent]["outcome"], coach_log.FINISHED)

        rows = session(["fear", (None, "stop"), "fear"])
        self.assertEqual((actions(rows, SEARCH_AGENT), actions(rows, RULE_AGENT)), ([ASK, END], [ASK, END]))

    def test_an_agent_that_is_not_logged_acts_all_the_same(self):
        rows = session(["fear"] * 9, logged=(RULE_AGENT,))
        self.assertTrue(all(row["agents"][SEARCH_AGENT] is None for row in rows))
        self.assertEqual(actions(rows, RULE_AGENT), [ASK] * 9)
        # The rules go on unseen after the search has ended, but a step with nothing to write is left out.
        rows = session(["fear"] * 9, logged=(SEARCH_AGENT,))
        self.assertEqual(actions(rows, SEARCH_AGENT), [ASK, WAIT, WAIT, ASK, WAIT, WAIT, END])
        self.assertEqual(session(["fear"] * 3, logged=()), [])

    def test_same_action_needs_an_action_of_both_agents(self):
        self.assertEqual([coach_log.same_action(row) for row in self.rows],
                         [True, False, False, True, False, False, False, None, None])
        one_agent = session(["fear"] * 2, logged=(SEARCH_AGENT,))
        self.assertEqual([coach_log.same_action(row) for row in one_agent], [None, None])


class HowTheAgentsDecided(unittest.TestCase):
    """The lines under each agent say how it reached its action."""

    def setUp(self):
        state = observe(InteractionState(prompts=1), Observation("fear", 0.8), "", S)
        self.search, self.rules = search_agent(state, S), rule_agent(state, S)

    def test_the_search_shows_its_plan_with_costs_and_the_other_first_actions(self):
        self.assertEqual(coach_log.search_trace(self.search), [
            "Plan: wait (1) > continue (1) x3 = cost 4",
            "Cheapest plan by first action: wait 4 | ask permission 7 | continue not allowed | end 8",
            "Reason: A question is waiting for an answer. Asking again now would cost more than waiting.",
            f"States expanded: {self.search.expanded}",
        ])

    def test_the_rules_show_every_rule_tried_up_to_the_one_that_held(self):
        self.assertEqual(coach_log.rules_trace(self.rules), [
            "Rule 1, Stop was pressed: no",
            "Rule 2, Continue was pressed: no",
            "Rule 3, the expression is unclear: no",
            "Rule 4, the person looks uneasy: yes, so ask permission",
        ])

    def test_a_press_decides_at_the_first_rule(self):
        state = observe(InteractionState(), Observation(), "stop", S)
        self.assertEqual(coach_log.rules_trace(rule_agent(state, S)), ["Rule 1, Stop was pressed: yes, so end"])
        self.assertEqual(coach_log.search_trace(search_agent(state, S))[0], "Plan: end (1) = cost 1")

    def test_the_rule_that_decided_is_read_from_the_trace(self):
        row = session(["fear"])[0]
        self.assertEqual(coach_log.rule_number(row["agents"][RULE_AGENT]), 4)
        self.assertIsNone(coach_log.rule_number(row["agents"][SEARCH_AGENT]))
        self.assertIsNone(coach_log.rule_number(None))


class TextLog(unittest.TestCase):
    def setUp(self):
        self.rows = session(["fear"] * 9)

    def test_a_step_has_each_agent_apart_with_its_own_exchange(self):
        search = self.rows[2]["agents"][SEARCH_AGENT]
        self.assertEqual(coach_log.step_lines(self.rows[2]), [
            "Step 3 | exchange 1 | 3.0 s | timer",
            "  Emotion: Fear 80%, looks uneasy",
            "  Person said: nothing",
            "  Uniform-cost search: wait",
            "    Stage: greeting",
            "    Questions without an answer: 1, waits since the last one: 1",
            "    Plan: wait (1) > continue (1) x3 = cost 4",
            "    Cheapest plan by first action: wait 4 | ask permission 7 | continue not allowed | end 8",
            "    Reason: A question is waiting for an answer. Asking again now would cost more than waiting.",
            f"    {search['trace'][-1]}",
            "  If-then rules: ask permission",
            "    Stage: greeting",
            "    Questions without an answer: 2, waits since the last one: 0",
            "    Rule 1, Stop was pressed: no",
            "    Rule 2, Continue was pressed: no",
            "    Rule 3, the expression is unclear: no",
            "    Rule 4, the person looks uneasy: yes, so ask permission",
            "  Agents: differ",
            "  On screen: uniform-cost search",
            "  Camera to advice: 60 ms",
        ])

    def test_the_end_of_an_exchange_is_written_down(self):
        lines = coach_log.step_lines(self.rows[6])
        self.assertIn("  Uniform-cost search: end", lines)
        self.assertIn("    Its exchange after this action: ended", lines)
        lines = coach_log.step_lines(self.rows[7])
        self.assertEqual(lines[3:5], ["  Uniform-cost search: exchange ended", "  If-then rules: ask permission"])
        self.assertIn("  Agents: not compared", lines)

        finished = session(["happy"] * 3)[-1]
        self.assertEqual(coach_log.step_lines(finished).count("    Its exchange after this action: finished"), 2)

    def test_an_agent_that_is_not_logged_is_marked(self):
        lines = coach_log.step_lines(session(["fear"], logged=(SEARCH_AGENT,))[0])
        self.assertIn("  If-then rules: not logged", lines)
        self.assertIn("  Agents: not compared", lines)
        self.assertFalse(any(line.strip().startswith("Rule ") for line in lines))

    def test_no_face_a_press_and_no_delay(self):
        row = {**session([(None, "stop")], on_screen=RULE_AGENT)[0], "camera_to_advice_ms": float("nan")}
        lines = coach_log.step_lines(row)
        self.assertEqual(lines[:3], ["Step 1 | exchange 1 | 1.0 s | Stop pressed", "  Emotion: no face, looks unsure",
                                     "  Person said: stop"])
        self.assertEqual(lines[-2:], ["  Agents: same", "  On screen: if-then rules"])

    def test_a_step_of_a_video_has_no_on_screen_line_and_is_read_back(self):
        rows = session(["fear"] * 3, on_screen="")
        lines = coach_log.step_lines(rows[0])
        self.assertEqual(lines[-2:], ["  Agents: same", "  Camera to advice: 60 ms"])
        self.assertFalse(any(line.startswith("  On screen") for line in lines))
        text = coach_log.log_text(rows, NOTES)
        self.assertEqual(coach_log.parse_log(text), (NOTES, rows))

    def test_the_log_is_the_notes_then_the_steps(self):
        text = coach_log.log_text(self.rows[:2], NOTES)
        blocks = text.split("\n\n")
        self.assertEqual(blocks[0], "\n".join(NOTES))
        self.assertEqual(len(blocks), 3)
        self.assertTrue(blocks[2].startswith("Step 2 | "))
        self.assertTrue(text.endswith("ms\n"))

    def test_the_file_is_always_a_txt_file(self):
        self.assertEqual(coach_log.text_path("/tmp/a/session.txt"), Path("/tmp/a/session.txt"))
        self.assertEqual(coach_log.text_path("/tmp/a/SESSION.TXT"), Path("/tmp/a/SESSION.TXT"))
        self.assertEqual(coach_log.text_path("/tmp/a/session"), Path("/tmp/a/session.txt"))
        self.assertEqual(coach_log.text_path("/tmp/a/session.csv"), Path("/tmp/a/session.csv.txt"))


class ReadingALog(unittest.TestCase):
    """The Action comparison tab reads the file the Coach tab wrote."""

    def setUp(self):
        self.rows = (session(["fear"] * 9)  # the search ends its exchange, the rules go on
                     + session(["fear", (None, "stop")], logged=(RULE_AGENT,), exchange=2, first_step=10,
                               on_screen=RULE_AGENT)
                     + session(["happy"] * 3, exchange=3, first_step=12))
        self.rows[-1]["camera_to_advice_ms"] = None
        self.text = coach_log.log_text(self.rows, NOTES)

    def test_what_was_written_is_read_back_unchanged(self):
        notes, rows = coach_log.parse_log(self.text)
        self.assertEqual(notes, NOTES)
        self.assertEqual(rows, self.rows)
        self.assertEqual(coach_log.log_text(rows, notes), self.text)

    def test_a_file_is_read_the_same_way(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "session.txt"
            path.write_text(self.text, encoding="utf-8")
            self.assertEqual(coach_log.read_log(path), (NOTES, self.rows))
            (Path(folder) / "picture.txt").write_bytes(b"\xff\xd8\xff\xe0 not text")
            with self.assertRaisesRegex(ValueError, "not a text file"):
                coach_log.read_log(Path(folder) / "picture.txt")
            with self.assertRaisesRegex(ValueError, "no such file"):
                coach_log.read_log(Path(folder) / "missing.txt")

    def test_a_reference_action_added_by_hand_belongs_to_the_agent_it_stands_under(self):
        rule_4 = "    Rule 4, the person looks uneasy: yes, so ask permission\n"
        marked = self.text.replace(rule_4, rule_4 + "    reference action: Wait.\n", 1)
        _, rows = coach_log.parse_log(marked)
        self.assertEqual(rows[0]["agents"][RULE_AGENT]["reference"], WAIT)
        self.assertIsNone(rows[0]["agents"][SEARCH_AGENT]["reference"])
        self.assertIsNone(rows[1]["agents"][RULE_AGENT]["reference"])
        self.assertIn("    Reference action: wait", coach_log.step_lines(rows[0]))
        self.assertEqual(rows[0]["agents"][RULE_AGENT]["trace"], self.rows[0]["agents"][RULE_AGENT]["trace"])

    def test_a_line_that_cannot_be_read_is_named_by_its_number(self):
        number = self.text.splitlines().index("  Uniform-cost search: wait") + 1
        for bad, message in [("  Uniform-cost search: dance", "not an action"), ("  Mood: fine", "unknown entry"),
                             ("  no colon here", "expected")]:
            with self.assertRaisesRegex(ValueError, f"^Line {number}: .*{message}"):
                coach_log.parse_log(self.text.replace("  Uniform-cost search: wait", bad, 1))

    def test_a_log_of_an_older_version_is_refused_with_a_reason(self):
        old = "Old log\n\nStep 1 | exchange 1 | 2.0 s | timer\n  Stage: greeting\n  Decided by: if-then rules\n"
        with self.assertRaisesRegex(ValueError, "Line 4: unknown entry “Stage”. A log saved by an older version"):
            coach_log.parse_log(old)

    def test_a_file_without_steps_is_refused(self):
        with self.assertRaisesRegex(ValueError, "No steps found"):
            coach_log.parse_log("Shopping list\nmilk\n")


if __name__ == "__main__":
    unittest.main()
