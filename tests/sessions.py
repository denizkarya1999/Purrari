"""A session without the window: both agents on the same input, each in its own exchange."""

from purrari.planner import AGENTS, SEARCH_AGENT, Observation, PlannerSettings
from purrari.session import Session

S = PlannerSettings()


def session(inputs: list, logged: tuple[str, ...] = AGENTS, exchange: int = 1, first_step: int = 1,
            on_screen: str = SEARCH_AGENT) -> list[dict]:
    """The logged steps of one exchange, as the Coach tab builds them.

    `inputs` has one entry per step: the emotion the camera shows (None for no
    face), or a pair (emotion, press) when the person presses Continue or Stop.
    The steps stop when the exchanges of both agents are over.
    """
    run = Session(S)
    run.exchange, run.step_count = exchange, first_step - 1
    for seen in inputs:
        emotion, press = seen if isinstance(seen, tuple) else (seen, "")
        run.see(Observation(emotion, 0.8 if emotion else 0.0), press)
        if run.over:
            break
        run.step(f"{press.capitalize()} pressed" if press else "timer", float(run.step_count + 1), on_screen, logged,
                 delay_ms=60.0)
    return run.log
