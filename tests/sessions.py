"""A Coach session without the window: both agents on the same input, each in its own exchange."""

from purrari import coach_log
from purrari.planner import (
    AGENTS,
    RULE_AGENT,
    SEARCH_AGENT,
    InteractionState,
    Observation,
    PlannerSettings,
    observe,
    rule_agent,
    search_agent,
)

S = PlannerSettings()


def session(inputs: list, logged: tuple[str, ...] = AGENTS, exchange: int = 1, first_step: int = 1,
            on_screen: str = SEARCH_AGENT) -> list[dict]:
    """The logged steps of one exchange, as the Coach tab builds them.

    `inputs` has one entry per step: the emotion the camera shows (None for no
    face), or a pair (emotion, press) when the person presses Continue or Stop.
    The steps stop when the exchanges of both agents are over.
    """
    states = {agent: InteractionState() for agent in AGENTS}
    rows = []
    for step, seen in enumerate(inputs, start=first_step):
        emotion, press = seen if isinstance(seen, tuple) else (seen, "")
        states = {agent: observe(state, Observation(emotion, 0.8), press, S) for agent, state in states.items()}
        if all(state.is_over(S) for state in states.values()):
            break
        advice = {SEARCH_AGENT: search_agent(states[SEARCH_AGENT], S), RULE_AGENT: rule_agent(states[RULE_AGENT], S)}
        looks = states[SEARCH_AGENT].comfort
        states, entries = coach_log.take_step(states, advice, S, logged)
        if not coach_log.worth_writing(entries):
            continue  # the step is taken, and counted, but nothing is written down
        rows.append({"exchange": exchange, "step": step, "seconds": float(step),
                     "trigger": f"{press.capitalize()} pressed" if press else "timer",
                     "emotion": (emotion or "").capitalize(), "confidence": 0.8 if emotion else 0.0, "looks": looks,
                     "person": press, "agents": entries, "on_screen": on_screen, "camera_to_advice_ms": 60.0})
    return rows
