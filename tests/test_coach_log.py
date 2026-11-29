"""Tests for what the Coach writes down: the record of a step and the text log."""

import unittest
from pathlib import Path

from purrari import coach_log
from purrari.planner import (
    ASK,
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


def both_agents(state: InteractionState, emotion: str, confidence: float = 0.8):
    state = observe(state, Observation(emotion, confidence), "", S)
    return state, search_agent(state, S), rule_agent(state, S)


def row_of(record: dict, state: InteractionState, step: int = 1) -> dict:
    """A whole logged step, as the Coach tab builds it."""
    return {"exchange": 1, "step": step, "seconds": 3.44, "trigger": "timer", "stage": "greeting", "emotion": "fear",
            "confidence": 0.8, "looks": state.comfort, "person": state.person,
            "questions_unanswered": state.prompts, "waits_since_question": state.waited, **record,
            "camera_to_advice_ms": 61.6}


class ActionRecord(unittest.TestCase):
    def setUp(self):
        # A question was asked and the person still looks uneasy: the search waits, the rules ask again.
        self.state, self.search, self.rules = both_agents(InteractionState(prompts=1), "fear")

    def test_both_agents_logged(self):
        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules)
        self.assertEqual((record["search_agent"], record["rule_agent"]), (WAIT, ASK))
        self.assertEqual(record["action_taken"], WAIT)
        self.assertEqual(record["search_plan"], "wait > continue > continue > continue")
        self.assertEqual(record["search_plan_cost"], 4)
        self.assertIs(record["agents_differ"], True)

    def test_the_action_taken_is_the_one_of_the_agent_that_decided(self):
        self.assertEqual(coach_log.action_record(RULE_AGENT, self.search, self.rules)["action_taken"], ASK)

    def test_an_agent_that_is_not_logged_leaves_its_columns_empty(self):
        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules, log_rules=False)
        self.assertEqual((record["search_agent"], record["action_taken"]), (WAIT, WAIT))
        self.assertIsNone(record["rule_agent"])
        self.assertIsNone(record["agents_differ"])  # nothing to compare with

        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules, log_search=False)
        self.assertEqual(record["rule_agent"], ASK)
        for key in ("search_agent", "search_plan", "search_plan_cost", "action_taken", "agents_differ"):
            self.assertIsNone(record[key], key)  # the action taken was the search agent's

    def test_agents_that_agree(self):
        _, search, rules = both_agents(InteractionState(), "Happy")
        self.assertIs(coach_log.action_record(SEARCH_AGENT, search, rules)["agents_differ"], False)

    def test_unknown_agent_is_refused(self):
        with self.assertRaises(ValueError):
            coach_log.action_record("coin toss", self.search, self.rules)


class TextLog(unittest.TestCase):
    def setUp(self):
        self.state, self.search, self.rules = both_agents(InteractionState(prompts=1), "fear")

    def lines(self, **logged) -> list[str]:
        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules, **logged)
        return coach_log.step_lines(row_of(record, self.state))

    def test_a_step_with_both_agents(self):
        self.assertEqual(self.lines(), [
            "Step 1 | exchange 1 | 3.4 s | timer",
            "  State: greeting stage, Fear 80% (looks uneasy), the person said nothing, "
            "1 question without an answer, 0 waits since the last one.",
            "  Uniform-cost search: wait. Plan: wait > continue x3, cost 4.",
            "  If-then rules: ask permission (differs from the search).",
            "  Decided by uniform-cost search. Action taken: wait. Camera to advice: 62 ms.",
        ])

    def test_an_agent_that_is_not_logged_is_marked(self):
        lines = self.lines(log_rules=False)
        self.assertEqual(lines[3], "  If-then rules: not logged")
        self.assertIn("Action taken: wait.", lines[4])

        lines = self.lines(log_search=False)
        self.assertEqual(lines[2], "  Uniform-cost search: not logged")
        self.assertEqual(lines[3], "  If-then rules: ask permission.")  # no comparison without the other agent
        self.assertIn("Action taken: not logged.", lines[4])

    def test_no_face_and_a_press(self):
        state = observe(InteractionState(), Observation(), "stop", S)
        record = coach_log.action_record(RULE_AGENT, search_agent(state, S), rule_agent(state, S))
        row = {**row_of(record, state), "emotion": "", "confidence": 0.0, "trigger": "stop button",
               "camera_to_advice_ms": float("nan")}
        lines = coach_log.step_lines(row)
        self.assertEqual(lines[0], "Step 1 | exchange 1 | 3.4 s | Stop pressed")
        self.assertIn("no face (looks unsure), the person said stop, no question open.", lines[1])
        self.assertEqual(lines[4], "  Decided by if-then rules. Action taken: end.")  # no delay without a frame

    def test_the_log_is_the_notes_then_the_steps(self):
        record = coach_log.action_record(SEARCH_AGENT, self.search, self.rules)
        rows = [row_of(record, self.state, step) for step in (1, 2)]
        text = coach_log.log_text(rows, ["Purrari coach session log", "Model: weights.pt"])
        blocks = text.split("\n\n")
        self.assertEqual(blocks[0], "Purrari coach session log\nModel: weights.pt")
        self.assertEqual(len(blocks), 3)
        self.assertTrue(blocks[2].startswith("Step 2 | "))
        self.assertTrue(text.endswith(".\n"))

    def test_the_file_is_always_a_txt_file(self):
        self.assertEqual(coach_log.text_path("/tmp/a/session.txt"), Path("/tmp/a/session.txt"))
        self.assertEqual(coach_log.text_path("/tmp/a/SESSION.TXT"), Path("/tmp/a/SESSION.TXT"))
        self.assertEqual(coach_log.text_path("/tmp/a/session"), Path("/tmp/a/session.txt"))
        self.assertEqual(coach_log.text_path("/tmp/a/session.csv"), Path("/tmp/a/session.csv.txt"))


if __name__ == "__main__":
    unittest.main()
