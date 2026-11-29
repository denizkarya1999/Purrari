"""Tests for a session of the two agents, as the Coach tab and the file tab run it."""

import dataclasses
import tempfile
import unittest
from pathlib import Path

from purrari import coach_log
from purrari.planner import ASK, CONTINUE, END, RULE_AGENT, SEARCH_AGENT, WAIT, Observation, PlannerSettings
from purrari.session import Session


def uneasy(run: Session) -> None:
    run.see(Observation("fear", 0.8))


class Steps(unittest.TestCase):
    def test_both_agents_decide_before_the_first_step(self):
        run = Session(PlannerSettings())
        self.assertEqual({agent: advice.action for agent, advice in run.advice.items()},
                         {SEARCH_AGENT: WAIT, RULE_AGENT: WAIT})  # nothing seen yet: the expression is unclear
        uneasy(run)
        self.assertEqual({agent: advice.action for agent, advice in run.advice.items()},
                         {SEARCH_AGENT: ASK, RULE_AGENT: ASK})

    def test_a_step_is_written_down_and_counted(self):
        run = Session(PlannerSettings())
        uneasy(run)
        first = run.step("timer", 3.0)
        uneasy(run)
        second = run.step("timer", 6.004, on_screen=RULE_AGENT, delay_ms=61.26)
        self.assertEqual((first["step"], first["exchange"], first["seconds"], first["emotion"], first["looks"]),
                         (1, 1, 3.0, "Fear", "uneasy"))
        self.assertEqual((first["on_screen"], first["camera_to_advice_ms"]), ("", None))
        self.assertEqual((second["seconds"], second["on_screen"], second["camera_to_advice_ms"]),
                         (6.0, RULE_AGENT, 61.3))
        self.assertEqual([coach_log.action_of(second, agent) for agent in (SEARCH_AGENT, RULE_AGENT)], [WAIT, ASK])
        self.assertEqual((run.step_count, len(run.log), run.compared, run.differ_count), (2, 2, 2, 1))

    def test_a_press_is_seen_by_both_exchanges(self):
        run = Session(PlannerSettings())
        uneasy(run)
        run.see(press="continue")
        row = run.step("Continue pressed", 1.0)
        self.assertEqual(row["person"], "continue")
        self.assertEqual([coach_log.action_of(row, agent) for agent in (SEARCH_AGENT, RULE_AGENT)], [CONTINUE] * 2)

    def test_no_step_is_taken_once_both_exchanges_are_over(self):
        run = Session(PlannerSettings())
        run.see(Observation("fear", 0.8), press="stop")
        self.assertEqual(coach_log.action_of(run.step("Stop pressed", 1.0), SEARCH_AGENT), END)
        self.assertTrue(run.over)
        self.assertEqual((run.outcome(SEARCH_AGENT), run.outcome(RULE_AGENT)), ("ended", "ended"))
        self.assertIsNone(run.step("timer", 4.0))
        self.assertEqual(run.step_count, 1)

    def test_an_agent_that_is_not_logged_acts_but_is_not_written_down(self):
        run = Session(PlannerSettings())
        uneasy(run)
        row = run.step("timer", 3.0, logged=(SEARCH_AGENT,))
        self.assertIsNone(row["agents"][RULE_AGENT])
        self.assertEqual(run.states[RULE_AGENT].prompts, 1)  # the rules asked all the same
        self.assertIsNone(run.step("timer", 6.0, logged=()))  # nothing logged: the step is taken, not kept
        self.assertEqual((run.step_count, len(run.log), run.compared), (2, 1, 0))


class Exchanges(unittest.TestCase):
    def test_a_restart_begins_a_new_exchange_and_keeps_the_log(self):
        run = Session(PlannerSettings())
        uneasy(run)
        run.step("timer", 3.0)
        run.restart()
        self.assertEqual((run.exchange, run.states[SEARCH_AGENT].prompts, len(run.log)), (2, 0, 1))
        self.assertEqual(run.advice[SEARCH_AGENT].action, ASK)  # decided again, on what is still on screen
        run.restart()  # no step was taken in exchange 2: it stays exchange 2
        self.assertEqual(run.exchange, 2)
        self.assertEqual(run.step("timer", 6.0)["exchange"], 2)

    def test_without_answers_the_search_ends_its_exchange_and_the_rules_never_do(self):
        run = Session(PlannerSettings())
        for second in range(1, 13):
            uneasy(run)
            run.step("timer", float(second))
        self.assertEqual((run.outcome(SEARCH_AGENT), run.outcome(RULE_AGENT), run.over), ("ended", "", False))
        self.assertEqual((len(run.log), run.compared), (12, 7))  # from step 8 on only the rules decide

    def test_a_video_begins_a_new_exchange_for_both_when_either_one_is_over(self):
        # What the file tab does with a video, where nobody presses a button.
        run = Session(PlannerSettings())
        for second in range(1, 13):
            uneasy(run)
            if run.outcome(SEARCH_AGENT) or run.outcome(RULE_AGENT):
                run.restart()
            run.step("timer", float(second))
        self.assertEqual([row["exchange"] for row in run.log], [1] * 7 + [2] * 5)
        self.assertEqual((len(run.log), run.compared), (12, 12))  # both decide at every step
        self.assertTrue(all(row["person"] == "" for row in run.log))

    def test_new_planner_settings_are_used_from_the_next_decision(self):
        run = Session(PlannerSettings())
        run.see(Observation("fear", 0.3))  # below the confidence that is trusted: unsure
        self.assertEqual(run.advice[RULE_AGENT].action, WAIT)
        run.use(dataclasses.replace(run.settings, sure_confidence=0.2))
        self.assertEqual(run.advice[RULE_AGENT].action, ASK)


class SavedLog(unittest.TestCase):
    def test_the_notes_say_what_was_used_and_how_each_agent_decides(self):
        run = Session(PlannerSettings())
        uneasy(run)
        run.step("timer", 3.0)
        notes = run.notes("Purrari video action log", ["Video: clip.mp4"], "the same video", ["No presses."])
        self.assertEqual((notes[0], notes[2]), ("Purrari video action log", "Video: clip.mp4"))
        text = "\n".join(notes)
        self.assertIn("Steps taken: 1, logged: 1", text)
        self.assertIn("Each runs its own exchange on the same video, and its own action", text)
        self.assertIn("No presses.", text)
        self.assertIn("How uniform-cost search decides:", text)
        self.assertIn("  4. The person looks uneasy: ask permission.", text)

    def test_the_saved_file_is_read_back_by_the_action_comparison(self):
        run = Session(PlannerSettings())
        for second in (3.0, 6.0, 9.0):
            uneasy(run)
            run.step("timer", second)
        notes = run.notes("Purrari video action log", ["Video: clip.mp4"], "the same video")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip_actions.txt"
            run.save(path, notes)
            self.assertEqual(coach_log.read_log(path), (notes, run.log))


if __name__ == "__main__":
    unittest.main()
