"""Tests for the Coach's session log: what is written down for a step, and reading it back."""

import tempfile
import unittest
from pathlib import Path

from purrari import coach_log
from purrari.planner import (
    ASK,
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
)

S = PlannerSettings()
NOTES = ["Purrari coach session log", "Model: weights.pt", "How the if-then rules decide:", "  1. Stop was pressed: end."]


def both_agents(state: InteractionState, emotion: str | None, confidence: float = 0.8, press: str = ""):
    state = observe(state, Observation(emotion, confidence), press, S)
    return state, search_agent(state, S), rule_agent(state, S)


def row_of(record: dict, state: InteractionState, step: int = 1, emotion: str = "Fear") -> dict:
    """A whole logged step, as the Coach tab builds it."""
    return {"exchange": 1, "step": step, "seconds": 3.4, "trigger": "timer", "stage": "greeting", "emotion": emotion,
            "confidence": 0.8, "looks": state.comfort, "person": state.person,
            "questions_unanswered": state.prompts, "waits_since_question": state.waited, **record,
            "camera_to_advice_ms": 62.0, "reference": None}


class ActionRecord(unittest.TestCase):
    def setUp(self):
        # A question was asked and the person still looks uneasy: the search waits, the rules ask again.
        self.state, self.search, self.rules = both_agents(InteractionState(prompts=1), "fear")

    def test_both_agents_logged(self):
        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules)
        self.assertEqual((record["search_agent"], record["rule_agent"]), (WAIT, ASK))
        self.assertEqual(record["action_taken"], WAIT)
        self.assertIs(record["agents_differ"], True)
        self.assertTrue(record["search_trace"] and record["rules_trace"])

    def test_the_action_taken_is_the_one_of_the_agent_that_decided(self):
        self.assertEqual(coach_log.action_record(RULE_AGENT, self.search, self.rules)["action_taken"], ASK)

    def test_an_agent_that_is_not_logged_leaves_no_action_and_no_trace(self):
        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules, log_rules=False)
        self.assertEqual((record["search_agent"], record["action_taken"]), (WAIT, WAIT))
        self.assertIsNone(record["rule_agent"])
        self.assertEqual(record["rules_trace"], [])
        self.assertIsNone(record["agents_differ"])  # nothing to compare with

        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules, log_search=False)
        self.assertEqual(record["rule_agent"], ASK)
        self.assertEqual(record["search_trace"], [])
        for key in ("search_agent", "action_taken", "agents_differ"):
            self.assertIsNone(record[key], key)  # the action taken was the search agent's

    def test_agents_that_agree(self):
        _, search, rules = both_agents(InteractionState(), "Happy")
        self.assertIs(coach_log.action_record(SEARCH_AGENT, search, rules)["agents_differ"], False)

    def test_unknown_agent_is_refused(self):
        with self.assertRaises(ValueError):
            coach_log.action_record("coin toss", self.search, self.rules)


class HowTheAgentsDecided(unittest.TestCase):
    """The lines under each agent say how it reached its action."""

    def setUp(self):
        self.state, self.search, self.rules = both_agents(InteractionState(prompts=1), "fear")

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
        _, search, rules = both_agents(InteractionState(), None, press="stop")
        self.assertEqual(coach_log.rules_trace(rules), ["Rule 1, Stop was pressed: yes, so end"])
        self.assertEqual(coach_log.search_trace(search)[0], "Plan: end (1) = cost 1")

    def test_a_finished_exchange_has_no_trace(self):
        _, search, rules = both_agents(InteractionState(stage=len(S.stages)), "Happy")
        self.assertIsNone(search.action)
        self.assertEqual((coach_log.search_trace(search), coach_log.rules_trace(rules)), ([], []))

    def test_the_rule_that_decided_is_read_from_the_trace(self):
        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules)
        self.assertEqual(coach_log.rule_number(record), 4)
        self.assertIsNone(coach_log.rule_number({"rules_trace": []}))


class TextLog(unittest.TestCase):
    def setUp(self):
        self.state, self.search, self.rules = both_agents(InteractionState(prompts=1), "fear")

    def row(self, step: int = 1, **logged) -> dict:
        return row_of(coach_log.action_record(SEARCH_AGENT, self.search, self.rules, **logged), self.state, step)

    def test_a_step_with_both_agents(self):
        self.assertEqual(coach_log.step_lines(self.row()), [
            "Step 1 | exchange 1 | 3.4 s | timer",
            "  Stage: greeting",
            "  Emotion: Fear 80%, looks uneasy",
            "  Person said: nothing",
            "  Questions without an answer: 1, waits since the last one: 0",
            "  Uniform-cost search: wait",
            "    Plan: wait (1) > continue (1) x3 = cost 4",
            "    Cheapest plan by first action: wait 4 | ask permission 7 | continue not allowed | end 8",
            "    Reason: A question is waiting for an answer. Asking again now would cost more than waiting.",
            f"    States expanded: {self.search.expanded}",
            "  If-then rules: ask permission",
            "    Rule 1, Stop was pressed: no",
            "    Rule 2, Continue was pressed: no",
            "    Rule 3, the expression is unclear: no",
            "    Rule 4, the person looks uneasy: yes, so ask permission",
            "  Agents: differ",
            "  Decided by: uniform-cost search",
            "  Action taken: wait",
            "  Camera to advice: 62 ms",
        ])

    def test_an_agent_that_is_not_logged_is_marked(self):
        lines = coach_log.step_lines(self.row(log_rules=False))
        self.assertIn("  If-then rules: not logged", lines)
        self.assertIn("  Agents: not compared", lines)
        self.assertIn("  Action taken: wait", lines)
        self.assertFalse(any(line.strip().startswith("Rule ") for line in lines))

        lines = coach_log.step_lines(self.row(log_search=False))
        self.assertIn("  Uniform-cost search: not logged", lines)
        self.assertIn("  Action taken: not logged", lines)  # the search agent decided this step
        self.assertFalse(any(line.strip().startswith("Plan:") for line in lines))

    def test_no_face_a_press_and_no_delay(self):
        state, search, rules = both_agents(InteractionState(), None, press="stop")
        row = {**row_of(coach_log.action_record(RULE_AGENT, search, rules), state, emotion=""),
               "confidence": 0.0, "trigger": "Stop pressed", "camera_to_advice_ms": float("nan")}
        lines = coach_log.step_lines(row)
        self.assertEqual(lines[0], "Step 1 | exchange 1 | 3.4 s | Stop pressed")
        self.assertIn("  Emotion: no face, looks unsure", lines)
        self.assertIn("  Person said: stop", lines)
        self.assertEqual(lines[-3:], ["  Agents: same", "  Decided by: if-then rules", "  Action taken: end"])

    def test_the_log_is_the_notes_then_the_steps(self):
        text = coach_log.log_text([self.row(1), self.row(2)], NOTES)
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
        state, search, rules = both_agents(InteractionState(prompts=1), "fear")
        differ = row_of(coach_log.action_record(SEARCH_AGENT, search, rules), state, 1)
        one_agent = row_of(coach_log.action_record(SEARCH_AGENT, search, rules, log_search=False), state, 2)
        state, search, rules = both_agents(InteractionState(), None, press="stop")
        stopped = {**row_of(coach_log.action_record(RULE_AGENT, search, rules), state, 4, emotion=""),
                   "confidence": 0.0, "trigger": "Stop pressed", "camera_to_advice_ms": None, "exchange": 2}
        self.rows = [differ, one_agent, stopped]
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

    def test_a_reference_action_added_by_hand_is_read(self):
        marked = self.text.replace("  Action taken: wait\n", "  Action taken: wait\n  reference action: Wait.\n")
        _, rows = coach_log.parse_log(marked)
        self.assertEqual([row["reference"] for row in rows], [WAIT, None, None])
        self.assertIn("  Reference action: wait", coach_log.step_lines(rows[0]))

    def test_whether_the_agents_differ_follows_the_two_actions(self):
        edited = self.text.replace("  If-then rules: ask permission\n", "  If-then rules: wait\n", 1)
        _, rows = coach_log.parse_log(edited)
        self.assertIs(rows[0]["agents_differ"], False)  # the “Agents:” line is not trusted
        self.assertIsNone(rows[1]["agents_differ"])
        self.assertEqual(rows[2]["action_taken"], END)

    def test_a_line_that_cannot_be_read_is_named_by_its_number(self):
        number = self.text.splitlines().index("  Action taken: wait") + 1
        for bad, message in [("  Action taken: dance", "not an action"), ("  Mood: fine", "unknown entry"),
                             ("  no colon here", "expected")]:
            with self.assertRaisesRegex(ValueError, f"^Line {number}: .*{message}"):
                coach_log.parse_log(self.text.replace("  Action taken: wait", bad, 1))

    def test_a_file_without_steps_is_refused(self):
        with self.assertRaisesRegex(ValueError, "No steps found"):
            coach_log.parse_log("Shopping list\nmilk\n")


if __name__ == "__main__":
    unittest.main()
