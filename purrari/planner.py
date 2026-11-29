"""The coach: turn what the camera sees into one recommended action.

Two agents get exactly the same input and can be compared:

- the search agent plans with uniform-cost search over the interaction state,
- the rule agent applies a few if-then rules to the current observation only
  (the baseline).

The pipeline is: detector output (emotion and confidence) -> `comfort_of` (the
state representation: at ease, uneasy or unsure) -> `InteractionState` -> agent
-> one of four actions.

Every number and every emotion grouping in `PlannerSettings` is a default that
can be changed in the window. They are not taken from a psychology source.
"""

from __future__ import annotations

import heapq
import itertools
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .theme import emotion_key

# --- Actions -----------------------------------------------------------------
WAIT, ASK, CONTINUE, END = "wait", "ask permission", "continue", "end"
# Also the order used to break ties between equally cheap plans: gentlest first.
ACTIONS = (WAIT, ASK, CONTINUE, END)
_RANK = {action: rank for rank, action in enumerate(ACTIONS)}

# --- How the person looks (from emotion and confidence) ----------------------
EASE, UNEASY, UNSURE = "at ease", "uneasy", "unsure"
COMFORTS = (EASE, UNEASY, UNSURE)

# --- What the person said with the Continue and Stop buttons -----------------
NO_PRESS, SAID_CONTINUE, SAID_STOP = "", "continue", "stop"
PRESSES = (NO_PRESS, SAID_CONTINUE, SAID_STOP)

DEFAULT_COMFORT = {
    "happy": EASE,
    "neutral": EASE,
    "surprise": UNSURE,  # can go either way, so the agent waits for a clearer sign
    "sad": UNEASY,
    "anger": UNEASY,
    "disgust": UNEASY,
    "fear": UNEASY,
}


@dataclass
class PlannerSettings:
    """Everything that can be tuned. The same settings feed both agents."""

    stages: tuple[str, ...] = ("greeting", "conversation", "closing")
    comfort: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_COMFORT))
    sure_confidence: float = 0.40  # below this the emotion counts as "unsure"
    repeat_penalty: float = 2.0  # extra cost of asking again, times the questions already unanswered
    patience: int = 2  # waits after a question during which an answer is still expected
    early_end_cost: float = 4.0  # extra cost of ending when the person did not ask to stop

    def __post_init__(self) -> None:
        self.stages = tuple(str(s) for s in self.stages)
        self.comfort = {emotion_key(k): v for k, v in self.comfort.items()}
        if not self.stages:
            raise ValueError("The exchange needs at least one stage.")
        for emotion, comfort in self.comfort.items():
            if comfort not in COMFORTS:
                raise ValueError(f"“{comfort}” is not a valid group for {emotion}. Use one of: {', '.join(COMFORTS)}.")
        if not 0 <= self.sure_confidence <= 1:
            raise ValueError("The confidence needed to trust an emotion must be between 0 and 1.")
        if self.repeat_penalty < 0 or self.early_end_cost < 0:
            raise ValueError("Costs cannot be negative.")
        if int(self.patience) < 1:
            raise ValueError("Patience must be at least 1 wait.")
        self.patience = int(self.patience)

    @property
    def finished(self) -> int:
        """The stage number that means: every stage is done."""
        return len(self.stages)

    def stage_name(self, stage: int) -> str:
        return self.stages[stage] if 0 <= stage < len(self.stages) else "finished"

    def stage_number(self, name: str) -> int:
        wanted = str(name).strip().lower()
        names = [s.lower() for s in self.stages] + ["finished"]
        if wanted not in names:
            raise ValueError(f"Unknown stage “{name}”. Stages: {', '.join(names)}.")
        return names.index(wanted)

    def to_dict(self) -> dict:
        return {
            "stages": list(self.stages),
            "comfort": dict(self.comfort),
            "sure_confidence": self.sure_confidence,
            "repeat_penalty": self.repeat_penalty,
            "patience": self.patience,
            "early_end_cost": self.early_end_cost,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PlannerSettings":
        known = {key: data[key] for key in cls().to_dict() if key in data}
        if "comfort" in known:  # emotions the file does not mention keep their default group
            known["comfort"] = {**DEFAULT_COMFORT, **{emotion_key(k): v for k, v in known["comfort"].items()}}
        return cls(**known)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "PlannerSettings":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """What the detector reports for the main face. emotion None = no face."""

    emotion: str | None = None
    confidence: float = 0.0


def comfort_of(observation: Observation, settings: PlannerSettings) -> str:
    """The state representation: one of three groups from emotion and confidence.

    No face, a confidence below the threshold and an emotion without a group all
    mean "unsure".
    """
    if observation.emotion is None or observation.confidence < settings.sure_confidence:
        return UNSURE
    return settings.comfort.get(emotion_key(observation.emotion), UNSURE)


@dataclass(frozen=True)
class InteractionState:
    """Everything the agents may use to decide.

    stage     how far the exchange is (an index into settings.stages; one past
              the last stage means finished)
    comfort   how the person looks: at ease, uneasy or unsure
    person    the last Continue or Stop press that has not been acted on
    prompts   questions asked at this stage that got no answer yet
    waited    waits since the last question
    ended     the agent ended the exchange
    """

    stage: int = 0
    comfort: str = UNSURE
    person: str = NO_PRESS
    prompts: int = 0
    waited: int = 0
    ended: bool = False

    def is_over(self, settings: PlannerSettings) -> bool:
        """Goal test: every stage is done, or the exchange was ended."""
        return self.ended or self.stage >= settings.finished


def observe(state: InteractionState, observation: Observation, press: str, settings: PlannerSettings) -> InteractionState:
    """Put a new observation into the state. A press stays until it is acted on."""
    if press not in PRESSES:
        raise ValueError(f"Unknown press “{press}”. Use “continue”, “stop” or nothing.")
    return replace(state, comfort=comfort_of(observation, settings), person=press or state.person)


def take(state: InteractionState, action: str, settings: PlannerSettings) -> InteractionState:
    """Bookkeeping after an action was really taken (before the next observation)."""
    if action == CONTINUE:
        return replace(state, stage=min(state.stage + 1, settings.finished), person=NO_PRESS, prompts=0, waited=0)
    if action == ASK:
        return replace(state, prompts=state.prompts + 1, waited=0)
    if action == WAIT:
        waited = min(state.waited + 1, settings.patience) if state.prompts else 0
        return replace(state, waited=waited)
    if action == END:
        return replace(state, ended=True)
    raise ValueError(f"Unknown action “{action}”.")


# ----------------------------------------------------------------------------
# The planning model: what the search agent assumes each action leads to
# ----------------------------------------------------------------------------


def allowed_actions(state: InteractionState, settings: PlannerSettings) -> list[str]:
    """Which actions are open in a state.

    A press overrides everything: after Stop the only action is to end, after
    Continue the only action is to continue. Without a press, continuing is
    allowed only when the person looks at ease.
    """
    if state.is_over(settings):
        return []
    if state.person == SAID_STOP:
        return [END]
    if state.person == SAID_CONTINUE:
        return [CONTINUE]
    actions = [WAIT, ASK]
    if state.comfort == EASE:
        actions.append(CONTINUE)
    actions.append(END)
    return actions


def action_cost(state: InteractionState, action: str, settings: PlannerSettings) -> float:
    """Every action costs 1. Two things cost extra.

    - Asking again while earlier questions are unanswered: the penalty times the
      number of unanswered questions (the second question costs one penalty, the
      third two, and so on).
    - Ending when the person did not ask to stop: a fixed cost plus one for every
      stage left undone, so ending early is never cheaper than finishing.
    """
    if action == ASK:
        return 1.0 + settings.repeat_penalty * state.prompts
    if action == END and state.person != SAID_STOP:
        return 1.0 + settings.early_end_cost + (settings.finished - state.stage)
    return 1.0


def predict(state: InteractionState, action: str, settings: PlannerSettings) -> InteractionState:
    """The state the search agent expects after an action.

    The model is deliberately simple and hopeful. It assumes that
    - a question is answered with "continue" on the next wait, as long as the
      question is fresh (fewer than `patience` waits since it was asked),
    - an unclear expression clears up after a wait,
    - a person who was allowed to go on stays at ease,
    - an uneasy person stays uneasy until they are asked.
    When the camera or a button shows something else, the agent simply plans
    again from the new state.
    """
    after = take(state, action, settings)
    if action == WAIT:
        if state.prompts and state.waited < settings.patience:
            return replace(after, person=SAID_CONTINUE)
        if state.comfort == UNSURE:
            return replace(after, comfort=EASE)
    elif action == CONTINUE:
        return replace(after, comfort=EASE)
    return after


@dataclass
class Plan:
    actions: list[str]
    cost: float
    expanded: int = 0  # states the search took off the frontier


def uniform_cost_search(start: InteractionState, settings: PlannerSettings, max_expanded: int = 20000) -> Plan | None:
    """The cheapest sequence of actions from `start` to a finished or ended exchange.

    Plain uniform-cost search: always expand the cheapest path found so far and
    stop when a goal state is taken off the frontier. Between plans of equal cost
    the one with the gentler actions first wins (wait, ask, continue, end), so the
    result never depends on chance.
    """
    frontier: list[tuple[float, tuple[int, ...], InteractionState]] = [(0.0, (), start)]
    best: dict[InteractionState, tuple[float, tuple[int, ...]]] = {start: (0.0, ())}
    expanded = 0
    while frontier:
        cost, ranks, state = heapq.heappop(frontier)
        if (cost, ranks) > best[state]:
            continue  # a cheaper way to this state was found in the meantime
        if state.is_over(settings):
            return Plan([ACTIONS[rank] for rank in ranks], cost, expanded)
        expanded += 1
        if expanded > max_expanded:
            break
        for action in allowed_actions(state, settings):
            following = predict(state, action, settings)
            entry = (round(cost + action_cost(state, action, settings), 6), ranks + (_RANK[action],))
            if following not in best or entry < best[following]:
                best[following] = entry
                heapq.heappush(frontier, (*entry, following))
    return None


# ----------------------------------------------------------------------------
# The two agents
# ----------------------------------------------------------------------------


@dataclass
class Recommendation:
    action: str | None  # None when the exchange is already over
    reason: str
    plan: list[str] = field(default_factory=list)  # search agent: the whole plan, first action included
    cost: float | None = None  # search agent: cost of that plan
    options: dict[str, float | None] = field(default_factory=dict)  # cheapest total cost per first action
    expanded: int = 0


def _over_reason(state: InteractionState) -> str:
    return "The exchange was ended." if state.ended else "Every stage of the exchange is done."


def search_agent(state: InteractionState, settings: PlannerSettings) -> Recommendation:
    """Uniform-cost search: recommend the first action of the cheapest plan."""
    if state.is_over(settings):
        return Recommendation(None, _over_reason(state))
    plan = uniform_cost_search(state, settings)
    if plan is None or not plan.actions:
        return Recommendation(WAIT, "No plan was found, so the safe choice is to wait.")

    # What the best plan would cost with each possible first action: this is the
    # comparison the search makes, shown in the window as the explanation.
    options: dict[str, float | None] = {action: None for action in ACTIONS}
    expanded = plan.expanded
    for action in allowed_actions(state, settings):
        rest = uniform_cost_search(predict(state, action, settings), settings)
        if rest is not None:
            options[action] = round(action_cost(state, action, settings) + rest.cost, 6)
            expanded += rest.expanded
    action = plan.actions[0]
    return Recommendation(action, _search_reason(state, action, settings), plan.actions, plan.cost, options, expanded)


def _search_reason(state: InteractionState, action: str, settings: PlannerSettings) -> str:
    if state.person == SAID_STOP:
        return "The person asked to stop."
    if state.person == SAID_CONTINUE:
        return "The person said to continue."
    fresh = state.prompts and state.waited < settings.patience
    if action == WAIT:
        if fresh:
            return "A question is waiting for an answer. Asking again now would cost more than waiting."
        return "The expression is not clear enough to act on. Waiting costs less than asking."
    if action == ASK:
        if state.prompts:
            return "No answer after waiting. Asking once more costs less than ending the exchange."
        return "The person looks uneasy, so going on needs their permission."
    if action == CONTINUE:
        return "The person looks at ease."
    questions = "question" if state.prompts == 1 else "questions"
    return f"No answer to {state.prompts} {questions}. Asking again would cost more than ending."


def rule_agent(state: InteractionState, settings: PlannerSettings) -> Recommendation:
    """The baseline: if-then rules on the current observation.

    It gets the same emotion group, the same stage and the same Continue and Stop
    presses as the search agent, but it does not look ahead and does not use what
    happened before (for example that a question was already asked).
    """
    if state.is_over(settings):
        return Recommendation(None, _over_reason(state))
    if state.person == SAID_STOP:
        return Recommendation(END, "Rule 1: the person asked to stop.")
    if state.person == SAID_CONTINUE:
        return Recommendation(CONTINUE, "Rule 2: the person said to continue.")
    if state.comfort == UNSURE:
        return Recommendation(WAIT, "Rule 3: the expression is not clear.")
    if state.comfort == UNEASY:
        return Recommendation(ASK, "Rule 4: the person looks uneasy.")
    return Recommendation(CONTINUE, "Rule 5: the person looks at ease.")


def describe_plan(actions: list[str]) -> str:
    """A plan in one line, with repeated actions folded: wait → continue ×3."""
    parts = []
    for action, group in itertools.groupby(actions):
        count = len(list(group))
        parts.append(action if count == 1 else f"{action} ×{count}")
    return " → ".join(parts)


SEARCH_AGENT, RULE_AGENT = "uniform-cost search", "if-then rules"
AGENTS = (SEARCH_AGENT, RULE_AGENT)


def recommend(agent: str, state: InteractionState, settings: PlannerSettings) -> Recommendation:
    """What the named agent would do in `state`."""
    if agent == SEARCH_AGENT:
        return search_agent(state, settings)
    if agent == RULE_AGENT:
        return rule_agent(state, settings)
    raise ValueError(f"Unknown agent “{agent}”. Use “{SEARCH_AGENT}” or “{RULE_AGENT}”.")


RULES_TEXT = (
    "1. Stop was pressed: end.\n"
    "2. Continue was pressed: continue.\n"
    "3. The expression is unclear (no face, low confidence, or an emotion in the “unsure” group): wait.\n"
    "4. The person looks uneasy: ask permission.\n"
    "5. Otherwise (the person looks at ease): continue."
)


def describe_model(settings: PlannerSettings) -> str:
    """The search problem in plain words, for the window and the saved report."""
    groups = {comfort: [e for e, c in settings.comfort.items() if c == comfort] for comfort in COMFORTS}
    listed = "; ".join(f"{comfort}: {', '.join(names) if names else 'none'}" for comfort, names in groups.items())
    repeats = 0
    # Asking the (k+1)-th time is chosen while k x penalty + 1 is not above the cost of ending early.
    while settings.repeat_penalty * (repeats + 1) + 1 <= settings.early_end_cost and repeats < 50:
        repeats += 1
    if repeats >= 50:
        ending = "With these costs the agent keeps asking and never ends on its own."
    else:
        times = {0: "does not repeat a question", 1: "repeats a question once"}.get(repeats, f"repeats a question {repeats} times")
        ending = f"With these costs the agent {times} before it ends an exchange that gets no answer."
    return "\n".join([
        f"Stages: {', '.join(settings.stages)}, then finished.",
        f"How the person looks: {listed}. An emotion with confidence below {settings.sure_confidence:.2f}, "
        "or no face, counts as unsure.",
        "State: stage, how the person looks, the last Continue or Stop press, questions without an answer at this "
        "stage, and waits since the last question.",
        "Actions: wait, ask permission, continue (allowed when the person looks at ease or pressed Continue), end.",
        "Goal: every stage is done, or the exchange is ended.",
        f"Cost: 1 per action. Asking again costs {settings.repeat_penalty:g} extra for every question still "
        f"unanswered. Ending without a Stop press costs {settings.early_end_cost:g} extra plus 1 for every stage "
        "left undone.",
        "Presses override the plan: after Stop the only action is end, after Continue the only action is continue.",
        f"What the plan assumes: a question is answered on the next wait while it is fresh ({settings.patience} "
        f"{'wait' if settings.patience == 1 else 'waits'}), an unclear expression clears up after a wait, and a "
        "person who was allowed to go on stays at ease. When the camera or a button shows something else, the "
        "agent plans again.",
        ending,
    ])
