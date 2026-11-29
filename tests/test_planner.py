"""Tests for the coach: state, uniform-cost search, if-then rules and the action comparison."""

import itertools
import tempfile
import unittest
from pathlib import Path

from purrari import config, planner, scenarios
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

    @staticmethod
    def actions_taken(agent: str, emotion: str, steps: int) -> list[str]:
        """An exchange in which the camera keeps showing `emotion` and nobody presses a button."""
        state, taken = InteractionState(), []
        for _ in range(steps):
            state = seen(state, emotion)
            action = planner.recommend(agent, state, S).action
            if action is None:
                break
            taken.append(action)
            state = take(state, action, S)
        return taken

    def test_recommend_asks_the_named_agent(self):
        asked = seen(InteractionState(prompts=1), "fear")
        self.assertEqual(planner.recommend(planner.SEARCH_AGENT, asked, S).action, WAIT)
        self.assertEqual(planner.recommend(planner.RULE_AGENT, asked, S).action, ASK)
        with self.assertRaises(ValueError):
            planner.recommend("coin toss", asked, S)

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


class Scenarios(unittest.TestCase):
    def script(self, steps: list[dict], **rubric) -> scenarios.ScenarioSet:
        return scenarios.parse_scenarios({"rubric": rubric, "scenarios": [{"name": "Test", "steps": steps}]})

    def test_example_file_loads_and_is_marked_as_an_example(self):
        example = scenarios.load_scenarios(config.EXAMPLE_SCENARIOS)
        self.assertTrue(example.example)
        result = scenarios.compare(example, S)
        self.assertEqual(len(result.steps), example.n_steps)
        self.assertTrue(any("example file" in note for note in result.warnings()))

    def test_agreement_counts(self):
        result = scenarios.compare(self.script([
            {"emotion": "fear", "confidence": 0.8, "reference": "ask permission"},  # both match
            {"emotion": "fear", "confidence": 0.8, "reference": "wait"},  # only the search agent matches
            {"emotion": "fear", "confidence": 0.8, "reference": "ask"},  # only the rules match
            {"emotion": "Happy", "confidence": 0.8, "reference": "end"},  # neither matches
            {"emotion": "Happy", "confidence": 0.8},  # no reference: not scored
        ], name="Test rubric", source="A source"), S)
        self.assertEqual(result.paired, {"both": 1, "search_only": 1, "rules_only": 1, "neither": 1})
        self.assertEqual((result.search.matches, result.search.total), (2, 4))
        self.assertEqual((result.rules.matches, result.rules.total), (2, 4))
        self.assertEqual(result.agents_differ, 2)
        self.assertEqual(result.p_value, 1.0)

    def test_history_follows_the_reference_actions(self):
        """After a reference 'continue' the next step is in the next stage for both agents."""
        result = scenarios.compare(self.script([
            {"emotion": "fear", "confidence": 0.8, "reference": "continue"},
            {"emotion": "fear", "confidence": 0.8, "reference": "ask permission"},
        ]), S)
        self.assertEqual([s.stage for s in result.steps], ["greeting", "conversation"])
        self.assertEqual(result.steps[1].state.prompts, 0)

    def test_steps_after_the_end_are_not_scored(self):
        result = scenarios.compare(self.script([
            {"emotion": "Sad", "confidence": 0.8, "person": "stop", "reference": "end"},
            {"emotion": "Sad", "confidence": 0.8, "reference": "wait"},
        ]), S)
        self.assertTrue(result.steps[1].over)
        self.assertEqual(len(result.scored), 1)

    def test_a_stage_can_be_set_by_hand(self):
        result = scenarios.compare(self.script([{"emotion": "Happy", "confidence": 0.8, "stage": "closing"}]), S)
        self.assertEqual(result.steps[0].stage, "closing")
        self.assertEqual(result.steps[0].search.plan, [CONTINUE])

    def test_bad_files_get_a_clear_message(self):
        for steps, expected in (
                ([{"emotion": "fear", "confidence": 1.5}], "between 0 and 1"),
                ([{"emotion": "fear", "confidence": 0.5, "reference": "hug"}], "not an action"),
                ([{"emotion": "fear", "confidence": 0.5, "person": "maybe"}], "continue, stop"),
        ):
            with self.assertRaisesRegex(ValueError, expected):
                self.script(steps)
        with self.assertRaisesRegex(ValueError, "scenarios"):
            scenarios.parse_scenarios({"rubric": {}})

    def test_exact_mcnemar(self):
        self.assertIsNone(scenarios.exact_mcnemar(0, 0))
        self.assertAlmostEqual(scenarios.exact_mcnemar(5, 5), 1.0)
        self.assertAlmostEqual(scenarios.exact_mcnemar(8, 0), 2 / 2**8)
        self.assertAlmostEqual(scenarios.exact_mcnemar(1, 6), 2 * (1 + 7) / 2**7)
        self.assertAlmostEqual(scenarios.exact_mcnemar(6, 1), scenarios.exact_mcnemar(1, 6))

    def test_report_files_and_round_trip(self):
        result = scenarios.compare(scenarios.load_scenarios(config.EXAMPLE_SCENARIOS), S)
        with tempfile.TemporaryDirectory() as folder:
            saved = scenarios.save_comparison(result, Path(folder) / "report")
            names = {p.name for p in saved.iterdir()}
            self.assertEqual(names, {"summary.json", "action_comparison_report.md", "steps.csv",
                                     "by_reference_action.csv", "planner_settings.json", "scenarios.yaml"})
            again = scenarios.load_scenarios(saved / "scenarios.yaml")
            self.assertEqual(scenarios.scenarios_to_dict(again), scenarios.scenarios_to_dict(result.scenario_set))
            self.assertIn("Do not report these numbers", (saved / "action_comparison_report.md").read_text())
            self.assertEqual(PlannerSettings.load(saved / "planner_settings.json"), S)


if __name__ == "__main__":
    unittest.main()
