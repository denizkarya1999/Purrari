"""A session of the two agents without the window: the same input, each agent in its own exchange.

The Coach tab feeds a session from the camera, the file tab from a video. Both
agents see the same thing and decide at every step, each one apart from the other.
At a step each agent's own action counts as taken in its own exchange: "continue"
moves it to the next stage, "ask permission" leaves a question open, and so on. So
after the agents differ, each one goes on from the state its own choice led to.

The steps are written down as coach_log describes, and saved as a text file that
the Action comparison tab reads.
"""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import datetime

import numpy as np

from . import coach_log, planner, theme
from .planner import AGENTS, RULE_AGENT, SEARCH_AGENT, InteractionState, Observation, PlannerSettings, Recommendation


class Session:
    def __init__(self, settings: PlannerSettings):
        self.settings = settings
        self.states = {agent: InteractionState() for agent in AGENTS}  # each agent's own exchange
        self.advice = {agent: Recommendation(None, "") for agent in AGENTS}
        self.observation = Observation()
        self.exchange = 1
        self.log: list[dict] = []  # the steps that were written down
        self.step_count = 0  # steps taken, logged or not
        self.exchange_steps = 0  # steps taken in the current exchange
        self.compared = 0  # logged steps at which both agents decided on an action
        self.differ_count = 0  # ...in which the two actions differ
        self.plan_times: deque[float] = deque(maxlen=600)  # how long both agents took to decide, in ms
        self.decide()

    def see(self, observation: Observation | None = None, press: str = planner.NO_PRESS) -> None:
        """Both exchanges see the same thing: the emotion on screen now and, at a press, what the person said.

        Each agent then decides again, in the state of its own exchange.
        """
        if observation is not None:
            self.observation = observation
        for agent, state in self.states.items():
            self.states[agent] = planner.observe(state, self.observation, press, self.settings)
        self.decide()

    def decide(self) -> None:
        """Ask each agent what to do in the state of its own exchange."""
        started = time.perf_counter()
        self.advice = {SEARCH_AGENT: planner.search_agent(self.states[SEARCH_AGENT], self.settings),
                       RULE_AGENT: planner.rule_agent(self.states[RULE_AGENT], self.settings)}
        self.plan_times.append((time.perf_counter() - started) * 1000)

    @property
    def over(self) -> bool:
        """True when the exchanges of both agents are over."""
        return all(state.is_over(self.settings) for state in self.states.values())

    def outcome(self, agent: str) -> str:
        """“ended”, “finished”, or “” while that agent's exchange goes on."""
        return coach_log.outcome_of(self.states[agent], self.settings)

    def step(self, trigger: str, seconds: float, on_screen: str = "", logged: tuple[str, ...] = AGENTS,
             delay_ms: float | None = None) -> dict | None:
        """Take each agent's own action in its own exchange.

        Returns the step as it was written down, or None when nothing was written:
        an agent that is not in `logged` acts all the same, but what it did is left
        out, and a step at which no logged agent decided on an action is not kept.
        """
        if self.over:
            return None
        seen, before = self.observation, self.states
        self.step_count += 1
        self.exchange_steps += 1
        self.states, entries = coach_log.take_step(before, self.advice, self.settings, logged)
        row = None
        if coach_log.worth_writing(entries):
            row = {  # the keys are described in coach_log
                "exchange": self.exchange,
                "step": self.step_count,
                "seconds": round(seconds, 2),
                "trigger": trigger,
                "emotion": theme.display_name(seen.emotion) if seen.emotion else "",
                "confidence": round(seen.confidence, 3),
                "looks": before[SEARCH_AGENT].comfort,  # the same for both agents: it follows from the picture alone
                "person": next((state.person for state in before.values() if state.person), planner.NO_PRESS),
                "agents": entries,
                "on_screen": on_screen,
                "camera_to_advice_ms": None if delay_ms is None else round(delay_ms, 1),
            }
            self.log.append(row)
            same = coach_log.same_action(row)  # None unless both agents decided on an action
            if same is not None:
                self.compared += 1
                self.differ_count += not same
        self.decide()
        return row

    def restart(self) -> None:
        """Begin a new exchange at the first stage, for both agents. The steps so far stay in the log."""
        self.states = {agent: InteractionState() for agent in AGENTS}
        if self.exchange_steps:
            self.exchange += 1
            self.exchange_steps = 0
        self.see()

    def use(self, settings: PlannerSettings) -> None:
        """The costs or emotion groups were changed: decide again with the new ones."""
        self.settings = settings
        for agent, state in self.states.items():
            if state.stage > settings.finished:  # the exchange now has fewer stages than it had reached
                self.states[agent] = InteractionState()
        self.see()

    def notes(self, title: str, setup: list[str], same_input: str, more: list[str] | None = None) -> list[str]:
        """The lines at the top of a saved log: what was used, the counts and how each agent decides.

        `setup` describes the input (model, thresholds, the camera or the video),
        `same_input` names what both agents got, and `more` holds lines that only
        one kind of session has.
        """
        lines = [
            title,
            f"Saved: {datetime.now():%Y-%m-%d %H:%M:%S}",
            *setup,
            f"Planner settings: {json.dumps(self.settings.to_dict())}",
            f"Steps taken: {self.step_count}, logged: {len(self.log)}",
            f"Logged steps at which both agents decided on an action: {self.compared}. "
            f"The actions differ in {self.differ_count} of them.",
            f"Both agents decide at every step, each one apart from the other. Each runs its own exchange on "
            f"{same_input}, and its own action is taken in its own exchange. So after the agents differ, each one "
            "goes on from the state its own choice led to.",
            *(more or []),
        ]
        if self.plan_times:
            lines.append(f"Planning time (both agents): median {np.median(self.plan_times):.2f} ms")
        lines.append("How uniform-cost search decides:")
        lines += [f"  {line}" for line in planner.describe_model(self.settings).splitlines()]
        lines.append("How the if-then rules decide (they are tried in this order and the first one that holds "
                     "gives the action):")
        lines += [f"  {line}" for line in planner.describe_rules().splitlines()]
        lines.append("Under each agent: where its own exchange stands, then how it reached its action. For the "
                     "search, the plan with the cost of every action and the cheapest plan for each possible first "
                     "action. For the rules, every rule tried.")
        lines.append(f"To compare with a rubric, add a line “    {coach_log.REFERENCE_LINE}: wait” (or ask permission, "
                     "continue, end) under an agent, next to its other lines. The Action comparison tab reads this "
                     "file.")
        return lines

    def save(self, path, notes: list[str]) -> None:
        """Write the log to `path` as a text file."""
        with open(path, "w", encoding="utf-8") as file:
            file.write(coach_log.log_text(self.log, notes))
