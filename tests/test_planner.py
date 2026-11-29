"""Tests for the coach: state, uniform-cost search and the if-then rules."""

import itertools
import tempfile
import unittest
from pathlib import Path

from purrari import planner
from purrari.planner import (
    ASK,
    CONTINUE,
    EASE,
    END,
    SAID_CONTINUE,
    SAID_STOP,
    UNEASY,
    UNSURE,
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


def seen(state: InteractionState, emotion: str | None, confidence: float = 0.8, press: str = "") -> InteractionState:
    return observe(state, Observation(emotion, confidence), press, S)


def brute_force_cost(state: InteractionState, settings: PlannerSettings, depth: int = 7) -> float:
    """Cheapest plan cost by trying every action sequence up to `depth` actions."""
    if state.is_over(settings):
        return 0.0
    if depth == 0:
        return float("inf")
    return min(
        planner.action_cost(state, action, settings)
        + brute_force_cost(planner.predict(state, action, settings), settings, depth - 1)
        for action in planner.allowed_actions(state, settings)
    )


class StateRepresentation(unittest.TestCase):
    def test_emotions_fall_into_three_groups(self):
        self.assertEqual(planner.comfort_of(Observation("Happy", 0.9), S), EASE)
        self.assertEqual(planner.comfort_of(Observation("fear", 0.9), S), UNEASY)
        self.assertEqual(planner.comfort_of(Observation("Surprise", 0.9), S), UNSURE)

    def test_other_spellings_of_an_emotion_are_understood(self):
        self.assertEqual(planner.comfort_of(Observation("angry", 0.9), S), UNEASY)
        self.assertEqual(planner.comfort_of(Observation("Fearful", 0.9), S), UNEASY)

    def test_low_confidence_and_no_face_are_unsure(self):
        self.assertEqual(planner.comfort_of(Observation("fear", S.sure_confidence - 0.01), S), UNSURE)
        self.assertEqual(planner.comfort_of(Observation(None, 0.0), S), UNSURE)
        self.assertEqual(planner.comfort_of(Observation("not an emotion", 0.9), S), UNSURE)

    def test_a_press_stays_until_it_is_acted_on(self):
        state = seen(InteractionState(), "Sad", press=SAID_CONTINUE)
        state = seen(state, "Sad")  # a new frame without a press
        self.assertEqual(state.person, SAID_CONTINUE)
        self.assertEqual(take(state, CONTINUE, S).person, "")

    def test_bad_settings_are_refused(self):
        with self.assertRaises(ValueError):
            PlannerSettings(patience=0)
        with self.assertRaises(ValueError):
            PlannerSettings(comfort={"happy": "cheerful"})
        with self.assertRaises(ValueError):
            PlannerSettings(repeat_penalty=-1)

    def test_settings_survive_saving(self):
        settings = PlannerSettings(repeat_penalty=3.5, patience=4, comfort={**planner.DEFAULT_COMFORT, "surprise": EASE})
        with tempfile.TemporaryDirectory() as folder:
            settings.save(Path(folder) / "settings.json")
            self.assertEqual(PlannerSettings.load(Path(folder) / "settings.json"), settings)


class SearchAgent(unittest.TestCase):
    def test_worked_example_of_the_milestone(self):
        """Fear at the greeting: ask permission. Fear again after asking: wait."""
        state = seen(InteractionState(), "fear")
        first = search_agent(state, S)
        self.assertEqual(first.action, ASK)
        state = seen(take(state, first.action, S), "fear")
        second = search_agent(state, S)
        self.assertEqual(second.action, WAIT)
        self.assertGreater(second.options[ASK], second.options[WAIT])  # because a second prompt is costly

    def test_low_confidence_means_wait(self):
        self.assertEqual(search_agent(seen(InteractionState(), "fear", 0.2), S).action, WAIT)
        self.assertEqual(search_agent(seen(InteractionState(), None, 0.0), S).action, WAIT)

    def test_at_ease_means_continue_through_every_stage(self):
        state, actions = InteractionState(), []
        while not state.is_over(S):
            state = seen(state, "Happy")
            actions.append(search_agent(state, S).action)
            state = take(state, actions[-1], S)
        self.assertEqual(actions, [CONTINUE] * len(S.stages))
        self.assertFalse(state.ended)

    def test_stop_overrides_everything(self):
        for emotion, stage in (("Happy", 0), ("fear", 1), (None, 2)):
            state = seen(InteractionState(stage=stage, prompts=1), emotion, press=SAID_STOP)
            recommendation = search_agent(state, S)
            self.assertEqual((recommendation.action, recommendation.plan, recommendation.cost), (END, [END], 1.0))

    def test_continue_press_overrides_an_uneasy_face(self):
        state = seen(InteractionState(prompts=1), "anger", press=SAID_CONTINUE)
        self.assertEqual(search_agent(state, S).action, CONTINUE)

    def test_no_answer_asks_once_more_then_ends(self):
        """With the default costs: ask, wait, wait, ask again, wait, wait, end."""
        state, actions = InteractionState(), []
        while not state.is_over(S) and len(actions) < 20:
            state = seen(state, "fear")
            actions.append(search_agent(state, S).action)
            state = take(state, actions[-1], S)
        self.assertEqual(actions, [ASK, WAIT, WAIT, ASK, WAIT, WAIT, END])

    def test_a_higher_penalty_means_fewer_repeated_questions(self):
        def questions(penalty: float) -> int:
            settings = PlannerSettings(repeat_penalty=penalty)
            state, asked = InteractionState(), 0
            for _ in range(60):
                if state.is_over(settings):
                    break
                state = observe(state, Observation("fear", 0.8), "", settings)
                action = search_agent(state, settings).action
                asked += action == ASK
                state = take(state, action, settings)
            return asked

        self.assertEqual(questions(4.0), 1)
        self.assertEqual(questions(2.0), 2)
        self.assertEqual(questions(1.0), 4)

    def test_permission_is_needed_again_at_the_next_stage(self):
        state = seen(InteractionState(prompts=1), "Sad", press=SAID_CONTINUE)
        state = seen(take(state, CONTINUE, S), "Sad")
        self.assertEqual((state.stage, state.prompts), (1, 0))
        self.assertEqual(search_agent(state, S).action, ASK)

    def test_finished_exchange_needs_no_action(self):
        self.assertIsNone(search_agent(InteractionState(stage=S.finished), S).action)
        self.assertIsNone(rule_agent(InteractionState(ended=True), S).action)

    def test_search_finds_the_cheapest_plan(self):
        """Compare uniform-cost search with trying every action sequence."""
        for settings in (S, PlannerSettings(repeat_penalty=0.5, early_end_cost=2.5, patience=1)):
            for stage, comfort, person, prompts, waited in itertools.product(
                    range(3), planner.COMFORTS, planner.PRESSES, range(3), range(3)):
                if waited > settings.patience or (waited and not prompts):
                    continue
                state = InteractionState(stage, comfort, person, prompts, waited)
                plan = planner.uniform_cost_search(state, settings)
                self.assertIsNotNone(plan, state)
                self.assertAlmostEqual(plan.cost, brute_force_cost(state, settings), msg=str(state))

    def test_the_plan_cost_is_the_sum_of_its_action_costs(self):
        state = seen(InteractionState(prompts=1, waited=2), "fear")
        recommendation = search_agent(state, S)
        cost, current = 0.0, state
        for action in recommendation.plan:
            cost += planner.action_cost(current, action, S)
            current = planner.predict(current, action, S)
        self.assertAlmostEqual(cost, recommendation.cost)
        self.assertTrue(current.is_over(S))
        self.assertEqual(recommendation.cost, min(c for c in recommendation.options.values() if c is not None))


class RuleAgent(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(rule_agent(seen(InteractionState(), "Happy"), S).action, CONTINUE)
        self.assertEqual(rule_agent(seen(InteractionState(), "disgust"), S).action, ASK)
        self.assertEqual(rule_agent(seen(InteractionState(), "disgust", 0.1), S).action, WAIT)
        self.assertEqual(rule_agent(seen(InteractionState(), "Happy", press=SAID_STOP), S).action, END)
        self.assertEqual(rule_agent(seen(InteractionState(), "disgust", press=SAID_CONTINUE), S).action, CONTINUE)

    def test_rules_do_not_remember_that_a_question_was_asked(self):
        asked = seen(InteractionState(prompts=1), "fear")
        self.assertEqual(rule_agent(asked, S).action, ASK)
        self.assertEqual(search_agent(asked, S).action, WAIT)

    def test_both_agents_obey_the_same_presses(self):
        for emotion, press in itertools.product(("Happy", "fear", None), (SAID_STOP, SAID_CONTINUE)):
            state = seen(InteractionState(), emotion, press=press)
            self.assertEqual(search_agent(state, S).action, rule_agent(state, S).action)


class ChoiceOfAgent(unittest.TestCase):
    """The Coach tab lets either agent decide the steps."""

    AGENTS = {planner.SEARCH_AGENT: search_agent, planner.RULE_AGENT: rule_agent}

    def actions_taken(self, agent: str, emotion: str, steps: int) -> list[str]:
        """An exchange in which the camera keeps showing `emotion` and nobody presses a button."""
        state, taken = InteractionState(), []
        for _ in range(steps):
            state = seen(state, emotion)
            action = self.AGENTS[agent](state, S).action
            if action is None:
                break
            taken.append(action)
            state = take(state, action, S)
        return taken

    def test_the_search_gives_up_and_the_rules_keep_asking(self):
        self.assertEqual(self.actions_taken(planner.SEARCH_AGENT, "fear", 20),
                         [ASK, WAIT, WAIT, ASK, WAIT, WAIT, END])
        self.assertEqual(self.actions_taken(planner.RULE_AGENT, "fear", 20), [ASK] * 20)

    def test_both_agents_finish_with_a_person_at_ease(self):
        for agent in planner.AGENTS:
            self.assertEqual(self.actions_taken(agent, "Happy", 20), [CONTINUE] * 3)

    def test_a_plan_is_written_with_repeats_folded(self):
        self.assertEqual(planner.describe_plan([ASK, WAIT, CONTINUE, CONTINUE, CONTINUE]),
                         "ask permission → wait → continue ×3")
        self.assertEqual(planner.describe_plan([WAIT]), "wait")
        self.assertEqual(planner.describe_plan([]), "")
        self.assertEqual(planner.describe_plan([ASK, WAIT, CONTINUE, CONTINUE], [3, 1, 1, 1], " > ", " x"),
                         "ask permission (3) > wait (1) > continue (1) x2")


class HowTheAgentsDecide(unittest.TestCase):
    """Each recommendation carries how it was reached, for the session log."""

    def test_the_search_says_what_every_action_of_its_plan_costs(self):
        stale = seen(InteractionState(prompts=1, waited=2), "fear")  # asked once, no answer after two waits
        found = search_agent(stale, S)
        self.assertEqual(found.plan, [ASK, WAIT, CONTINUE, CONTINUE, CONTINUE])
        self.assertEqual(found.plan_costs, [3.0, 1.0, 1.0, 1.0, 1.0])  # asking again costs the penalty on top
        self.assertEqual(sum(found.plan_costs), found.cost)
        self.assertEqual(found.options, {WAIT: 8.0, ASK: 7.0, CONTINUE: None, END: 8.0})
        self.assertEqual(found.options[found.action], min(c for c in found.options.values() if c is not None))

    def test_the_rules_say_which_rules_were_tried(self):
        fired = rule_agent(seen(InteractionState(), "fear"), S)
        self.assertEqual([(number, held) for number, _, held in fired.checks],
                         [(1, False), (2, False), (3, False), (4, True)])
        stopped = rule_agent(seen(InteractionState(), "fear", press=SAID_STOP), S)
        self.assertEqual([(number, held) for number, _, held in stopped.checks], [(1, True)])
        at_ease = rule_agent(seen(InteractionState(), "Happy"), S)
        self.assertEqual(len(at_ease.checks), 5)
        self.assertTrue(at_ease.checks[-1][2])

    def test_the_rule_table_matches_the_written_rules(self):
        self.assertEqual([number for number, *_ in planner.RULES], [1, 2, 3, 4, 5])
        self.assertEqual([action for *_, action, _ in planner.RULES], [END, CONTINUE, WAIT, ASK, CONTINUE])
        self.assertEqual(planner.describe_rules().splitlines()[3], "4. The person looks uneasy: ask permission.")
        self.assertEqual(len(planner.describe_rules().splitlines()), len(planner.RULES))


if __name__ == "__main__":
    unittest.main()
