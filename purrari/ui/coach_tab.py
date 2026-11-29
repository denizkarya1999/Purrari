"""Coach tab: the webcam prototype of the interaction coach.

Camera frame -> emotion detector -> averaged emotion and confidence -> interaction
state -> agent -> recommended action on screen. The Continue and Stop buttons
stand for what the person says.

Both agents decide at every step, each one apart from the other: uniform-cost
search and the if-then rules each run their own exchange on the same camera input
and the same button presses (see session.Session). A press on Continue or Stop is a
step of its own, at once. A switch chooses whose advice is shown large on screen.

Two options choose whose actions are written down: the search agent's, the
rules', both (the default) or neither. They change the steps table and the saved
session log, not the exchanges themselves. The log is saved as a text file, in a
place the user chooses.
"""

from __future__ import annotations

import math
import queue
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from tkinter import messagebox, ttk

import numpy as np

from .. import coach_log, config, drawing, planner, theme
from ..detector import emotion_scores
from ..planner import Observation
from ..session import Session
from ..smoothing import EmotionSmoother, pick_label
from ..theme import px
from ..video import VideoWorker
from .planner_dialog import open_planner_settings
from .steps import AGENT_TITLES, StepsTable, save_log, steps_summary, title_of
from .widgets import ActionGlyph, BarList, Card, FlowRow, ImageView, StageTrack, labeled_scale

PANEL_REFRESH_SECONDS = 0.12
AGENT_ON_SCREEN = {planner.SEARCH_AGENT: "The advice of uniform-cost search is now on screen.",
                   planner.RULE_AGENT: "The advice of the if-then rules is now on screen."}
AGENT_STATE_TITLES = {planner.SEARCH_AGENT: "State of the search agent's exchange",
                      planner.RULE_AGENT: "State of the rules' exchange"}
AGENT_GOES_ON = {planner.SEARCH_AGENT: "Uniform-cost search goes on with its own exchange.",
                 planner.RULE_AGENT: "The if-then rules go on with their own exchange."}
AGENT_NOT_LOGGED = {planner.SEARCH_AGENT: "The actions of uniform-cost search are not logged from now on.",
                    planner.RULE_AGENT: "The actions of the if-then rules are not logged from now on."}
AGENT_LOGGED = {planner.SEARCH_AGENT: "The actions of uniform-cost search are logged from now on.",
                planner.RULE_AGENT: "The actions of the if-then rules are logged from now on."}


class CoachTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.worker: VideoWorker | None = None
        self.settings = {"confidence": config.DEFAULT_CONFIDENCE, "one_box": True, "mirror": True, "zoom": 1.0}
        self.camera = tk.StringVar(value=str(app.camera_source if app.camera_source is not None else 0))
        self.mirror = tk.BooleanVar(value=True)
        self.zoom = tk.DoubleVar(value=1.0)
        self.smoothing_seconds = tk.DoubleVar(value=config.DEFAULT_SMOOTHING_SECONDS)
        self.auto = tk.BooleanVar(value=True)
        self.agent = tk.StringVar(value=planner.SEARCH_AGENT)  # the agent whose advice is shown large
        # Whose actions are written to the steps table and the session log.
        self.logged = {agent: tk.BooleanVar(value=True) for agent in planner.AGENTS}
        self.step_seconds = tk.DoubleVar(value=config.DEFAULT_STEP_SECONDS)
        self.smoother: EmotionSmoother | None = None
        self.class_names: list[str] = []
        self.last_image = None
        self._reset_session()
        self._build()
        for variable in (app.confidence, app.one_box, self.mirror, self.zoom, self.smoothing_seconds):
            variable.trace_add("write", lambda *_: self._sync_settings())
        self.auto.trace_add("write", lambda *_: self._schedule_step())
        self.agent.trace_add("write", lambda *_: self._agent_changed())
        for agent, variable in self.logged.items():
            variable.trace_add("write", lambda *_, agent=agent: self._logging_changed(agent))
        self._sync_settings()
        self.refresh_model()
        self._update_panel()
        self.after(15, self._poll)

    @property
    def planner_settings(self) -> planner.PlannerSettings:
        return self.app.planner_settings

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.view = ImageView(self, hint="Press “Start coach” to begin.\n\nSit close to the camera or use Zoom: "
                                         "the model was trained on close-up faces.")
        self.view.grid(row=0, column=0, sticky="nsew")

        # --- steps taken so far ---
        steps = Card(self, padding=10)
        steps.grid(row=1, column=0, sticky="ew", pady=(px(10), 0))
        heading = ttk.Frame(steps.body, style="Card.TFrame")
        heading.pack(fill="x", pady=(0, px(8)))
        ttk.Label(heading, text="Steps of this session", style="CardHeading.TLabel").pack(side="left")
        self.session_label = ttk.Label(heading, text="", style="CardMuted.TLabel")
        self.session_label.pack(side="right")
        self.table = StepsTable(steps.body, ("step", "time", "emotion", "looks", "person", "search_stage", "search",
                                             "rules_stage", "rules", "agents"))
        self.table.pack(fill="x")

        # --- controls ---
        controls = Card(self, padding=10)
        controls.grid(row=2, column=0, sticky="ew", pady=(px(10), 0))
        # Both rows wrap in a narrow window, so no button is ever cut off.
        row = FlowRow(controls.body)
        row.pack(fill="x")
        camera = ttk.Frame(row, style="Card.TFrame")
        ttk.Label(camera, text="Camera", style="Card.TLabel").pack(side="left")
        ttk.Combobox(camera, textvariable=self.camera, values=["0", "1", "2", "3"], width=10).pack(
            side="left", padx=(px(8), 0))
        row.add(camera)
        self.start_button = row.add(ttk.Button(row, text="Start coach", style="Accent.TButton", command=self.toggle),
                                    gap=10)
        self.restart_button = row.add(ttk.Button(row, text="Restart exchange", command=self.restart))
        self.step_button = row.add(ttk.Button(row, text="Step now", command=lambda: self.step("Step now"),
                                              state="disabled"))
        self.log_button = row.add(ttk.Button(row, text="Save session log…", command=self.save_log, state="disabled"))
        row.add(ttk.Button(row, text="Planner settings…", command=lambda: open_planner_settings(self.app)))

        options = FlowRow(controls.body, gap=10)
        options.pack(fill="x", pady=(px(10), 0))
        every = ttk.Frame(options, style="Card.TFrame")
        ttk.Checkbutton(every, text="Step every", variable=self.auto).pack(side="left")
        labeled_scale(every, "", self.step_seconds, 1.0, 10.0, lambda v: f"{v:.1f} s", width=90).pack(side="left")
        options.add(every)
        options.add(labeled_scale(options, "Average over", self.smoothing_seconds, 0.0, 3.0, lambda v: f"{v:.1f} s",
                                  width=90))
        options.add(labeled_scale(options, "Zoom", self.zoom, 1.0, 3.0, lambda v: f"{v:.1f}×", width=90))
        options.add(ttk.Checkbutton(options, text="Mirror", variable=self.mirror), gap=6)

        logging = FlowRow(controls.body, gap=12)
        logging.pack(fill="x", pady=(px(10), 0))
        first = ttk.Frame(logging, style="Card.TFrame")  # the label stays with its first box when the row wraps
        ttk.Label(first, text="Log the actions of", style="Card.TLabel").pack(side="left")
        ttk.Checkbutton(first, text=AGENT_TITLES[planner.SEARCH_AGENT],
                        variable=self.logged[planner.SEARCH_AGENT]).pack(side="left", padx=(px(10), 0))
        logging.add(first)
        logging.add(ttk.Checkbutton(logging, text=AGENT_TITLES[planner.RULE_AGENT],
                                    variable=self.logged[planner.RULE_AGENT]))
        logging.add(ttk.Label(logging, text="in the steps table and the saved text file",
                              style="CardMuted.TLabel"))

        # --- side panel ---
        side = ttk.Frame(self, width=px(400))
        side.grid(row=0, column=1, rowspan=3, sticky="ns", padx=(px(12), 0))
        side.pack_propagate(False)

        card = Card(side, padding=12)
        card.pack(fill="x")
        heading = ttk.Frame(card.body, style="Card.TFrame")
        heading.pack(fill="x", pady=(0, px(8)))
        ttk.Label(heading, text="Advice from", style="CardHeading.TLabel").pack(side="left")
        switch = ttk.Frame(heading, style="Card.TFrame")  # whose advice is shown large; both agents always decide
        switch.pack(side="right")
        for agent in planner.AGENTS:
            ttk.Radiobutton(switch, text=AGENT_TITLES[agent], value=agent, variable=self.agent,
                            style="Switch.Toolbutton").pack(side="left")
        head = ttk.Frame(card.body, style="Card.TFrame")
        head.pack(fill="x")
        self.glyph = ActionGlyph(head)
        self.glyph.pack(side="left", padx=(0, px(12)))
        self.action_label = ttk.Label(head, text="–", style="CardHero.TLabel")
        self.action_label.pack(side="left")
        self.reason_label = ttk.Label(card.body, text="", style="Card.TLabel", wraplength=px(370), justify="left")
        self.reason_label.pack(anchor="w", pady=(px(8), 0))
        self.plan_label = ttk.Label(card.body, text="", style="CardMuted.TLabel", wraplength=px(370), justify="left")
        self.plan_label.pack(anchor="w", pady=(px(4), 0))
        timer = ttk.Frame(card.body, style="Card.TFrame")
        timer.pack(fill="x", pady=(px(8), 0))
        self.countdown_label = ttk.Label(timer, text="", style="CardMuted.TLabel")
        self.countdown_label.pack(side="right", padx=(px(10), 0))
        self.countdown = ttk.Progressbar(timer, mode="determinate", maximum=1.0)
        self.countdown.pack(side="left", fill="x", expand=True)

        card = Card(side, "The person says", padding=12)
        card.pack(fill="x", pady=(px(10), 0))
        buttons = ttk.Frame(card.body, style="Card.TFrame")
        buttons.pack(fill="x")
        buttons.columnconfigure((0, 1), weight=1, uniform="press")
        self.continue_button = ttk.Button(buttons, text="Continue", style="BigAccent.TButton", state="disabled",
                                          command=lambda: self.press(planner.SAID_CONTINUE))
        self.continue_button.grid(row=0, column=0, sticky="ew", padx=(0, px(5)))
        self.stop_button = ttk.Button(buttons, text="Stop", style="Big.TButton", state="disabled",
                                      command=lambda: self.press(planner.SAID_STOP))
        self.stop_button.grid(row=0, column=1, sticky="ew", padx=(px(5), 0))

        card = Card(side, padding=12)  # the exchange of the agent that is on screen
        card.pack(fill="x", pady=(px(10), 0))
        self.state_title = ttk.Label(card.body, text="", style="CardHeading.TLabel")
        self.state_title.pack(anchor="w", pady=(0, px(8)))
        self.track = StageTrack(card.body, [])
        self.track.pack(fill="x")
        facts = ttk.Frame(card.body, style="Card.TFrame")
        facts.pack(fill="x", pady=(px(6), 0))
        facts.columnconfigure(1, weight=1)
        self.facts = {}
        for index, (key, label) in enumerate([("looks", "The person looks"), ("person", "The person said"),
                                              ("question", "Open question")]):
            ttk.Label(facts, text=label, style="CardMuted.TLabel").grid(row=index, column=0, sticky="w", pady=px(1))
            value = ttk.Label(facts, text="–", style="Card.TLabel")
            value.grid(row=index, column=1, sticky="w", padx=(px(12), 0))
            self.facts[key] = value

        # The comparison the search makes: what the cheapest plan costs with each first action.
        # Under it, the agent that is not on screen.
        card = Card(side, padding=12)
        card.pack(fill="x", pady=(px(10), 0))
        self.why_title = ttk.Label(card.body, text="", style="CardHeading.TLabel")
        self.why_title.pack(anchor="w", pady=(0, px(8)))
        self.options = BarList(card.body, rows=4, label_width=104, value_width=96)
        self.options.pack(fill="x")
        ttk.Separator(card.body).pack(fill="x", pady=px(6))
        self.other_label = ttk.Label(card.body, text="", style="Card.TLabel", wraplength=px(370), justify="left")
        self.other_label.pack(anchor="w")
        self.other_note = ttk.Label(card.body, text="", style="CardMuted.TLabel", wraplength=px(370), justify="left")
        self.other_note.pack(anchor="w")

    # --------------------------------------------------------------- settings
    def _sync_settings(self) -> None:
        """Copy the Tk variables into a plain dict the camera thread can read."""
        self.settings["confidence"] = float(self.app.confidence.get())
        self.settings["one_box"] = bool(self.app.one_box.get())
        self.settings["mirror"] = bool(self.mirror.get())
        self.settings["zoom"] = float(self.zoom.get())
        if self.smoother is not None:
            self.smoother.window_seconds = float(self.smoothing_seconds.get())

    def refresh_model(self) -> None:
        """A model was loaded: its class names decide what the camera can report."""
        self.stop()
        detector = self.app.detector
        names = detector.names if detector else {}
        self.class_names = [names[i] for i in sorted(names)]
        self.smoother = EmotionSmoother(len(names), float(self.smoothing_seconds.get())) if names else None
        self.start_button.configure(state="normal" if detector else "disabled")

    def planner_settings_changed(self) -> None:
        """The costs or emotion groups were changed: decide again with the new ones."""
        self.session.use(self.planner_settings)
        self._update_panel()

    def _reset_session(self) -> None:
        """Forget the steps and start a new exchange at the first stage, one for each agent."""
        self.session = Session(self.planner_settings)
        self.latencies: deque[float] = deque(maxlen=600)
        self.last_latency_ms = float("nan")
        self.next_step_at: float | None = None
        self.started_at = time.perf_counter()
        self._panel_updated = 0.0

    # ----------------------------------------------------------------- camera
    def toggle(self) -> None:
        if self.worker:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        detector = self.app.detector
        if detector is None or self.smoother is None:
            messagebox.showinfo(config.APP_NAME, "Load a model first.")
            return
        self.app.pause_camera(keep=self)  # one camera, one tab
        text = self.camera.get().strip()
        source: int | str = int(text) if text.isdigit() else text
        self._reset_session()
        self.table.clear()
        self.smoother.reset()
        self.worker = VideoWorker(source, detector, self.settings, live=True)
        self.worker.start()
        self._schedule_step()
        self.start_button.configure(text="Stop coach")
        for button in (self.continue_button, self.stop_button, self.step_button):
            button.configure(state="normal")
        self.log_button.configure(state="disabled")
        self._update_panel()
        self.app.set_status(f"Coach is running on camera {text}.")

    def stop(self) -> None:
        if self.worker:
            self.worker.stop()
            self.worker = None
            self.next_step_at = None
            self.start_button.configure(text="Start coach")
            for button in (self.continue_button, self.stop_button, self.step_button):
                button.configure(state="disabled")
            self.log_button.configure(state="normal" if self.session.log else "disabled")
            self._update_panel()
            self.app.set_status("Coach stopped.")

    @property
    def running(self) -> bool:
        return self.worker is not None

    def _poll(self) -> None:
        """Runs in the main thread: pick up the newest analysed frame."""
        worker = self.worker
        if worker:
            try:
                packet = worker.packets.get_nowait()
            except queue.Empty:
                packet = None
            if packet is not None:
                if packet.kind == "frame":
                    self._show(packet)
                else:
                    self.stop()
                    self.view.clear(packet.message or "The camera stopped.")
                    if packet.message:
                        self.app.set_status(packet.message)
            elif time.perf_counter() - self._panel_updated >= PANEL_REFRESH_SECONDS:
                self._update_countdown()
        self.after(10, self._poll)

    # --------------------------------------------------------------- deciding
    def _show(self, packet) -> None:
        detector = self.app.detector
        if detector is None or self.smoother is None:
            return
        result = packet.result
        n = detector.n_classes
        self.last_image = drawing.render(packet.frame, result.detections, self.view.target_size(), n)
        self.view.show(self.last_image)

        # State representation: the averaged emotion of the main face and its confidence.
        scores = emotion_scores(result.main_face, result.candidates, n)
        averaged = self.smoother.update(scores, packet.grabbed_at)
        label = pick_label(averaged, self.settings["confidence"])
        self.session.see(Observation(detector.names[label], float(averaged[label])) if label is not None
                         else Observation())

        now = time.perf_counter()
        self.last_latency_ms = (now - packet.grabbed_at) * 1000  # frame read -> recommendation ready and drawn
        self.latencies.append(self.last_latency_ms)
        if self.auto.get() and self.next_step_at is not None and now >= self.next_step_at:
            self.step("timer")
        if now - self._panel_updated >= PANEL_REFRESH_SECONDS:
            self._update_panel()

    def _agent_changed(self) -> None:
        """The advice of the other agent is on screen from now on. Both exchanges go on as they are."""
        self._schedule_step()  # a full interval to read the new recommendation
        self._update_panel()
        if self.worker:
            self.app.set_status(AGENT_ON_SCREEN[self.agent.get()])

    def _logging_changed(self, agent: str) -> None:
        """Logging of one agent was switched on or off. It counts from the next step on."""
        on = bool(self.logged[agent].get())
        self.app.set_status((AGENT_LOGGED if on else AGENT_NOT_LOGGED)[agent])
        self.session_label.configure(text=self.session_summary())

    def _schedule_step(self) -> None:
        on = self.worker is not None and self.auto.get() and not self.session.over
        self.next_step_at = time.perf_counter() + float(self.step_seconds.get()) if on else None

    def step(self, trigger: str) -> None:
        """Take each agent's own action in its own exchange, and write the step down."""
        session, settings = self.session, self.planner_settings
        if self.worker is None or session.over:
            return
        before = session.states
        # With an option off the agent still acts, but what it did is not written down.
        logged = tuple(agent for agent in planner.AGENTS if self.logged[agent].get())
        row = session.step(trigger, time.perf_counter() - self.started_at, self.agent.get(), logged,
                           self.last_latency_ms)
        if row:  # with both options off the step is taken but not written down
            self.table.add(row)

        self._schedule_step()
        self._update_panel()
        closed = [f"{AGENT_TITLES[agent]}: exchange {session.outcome(agent)}" for agent in planner.AGENTS
                  if session.states[agent].is_over(settings) and not before[agent].is_over(settings)]
        if closed:
            going = next((agent for agent in planner.AGENTS if not session.states[agent].is_over(settings)), None)
            self.app.set_status(".  ".join(closed) + "." + (f"  {AGENT_GOES_ON[going]}" if going else ""))

    def press(self, kind: str) -> None:
        """The person pressed Continue or Stop: both agents plan again and act on it at once."""
        if self.worker is None or self.session.over:
            return
        self.session.see(press=kind)
        self.step("Continue pressed" if kind == planner.SAID_CONTINUE else "Stop pressed")

    def restart(self) -> None:
        """Begin a new exchange at the first stage, for both agents. The steps so far stay in the log."""
        self.session.restart()
        self._schedule_step()
        self._update_panel()
        if self.worker:
            self.app.set_status("New exchange started at the first stage, for both agents.")

    # ------------------------------------------------------------------ panel
    def _update_countdown(self) -> None:
        if self.next_step_at is None:
            self.countdown.configure(value=0)
            return
        length = max(0.1, float(self.step_seconds.get()))
        left = max(0.0, self.next_step_at - time.perf_counter())
        self.countdown.configure(value=min(1.0, 1 - left / length))
        self.countdown_label.configure(text=f"taken in {math.ceil(left)} s")

    def _update_panel(self) -> None:
        self._panel_updated = time.perf_counter()
        session, settings, agent = self.session, self.planner_settings, self.agent.get()
        by_search = agent == planner.SEARCH_AGENT
        other_agent = planner.RULE_AGENT if by_search else planner.SEARCH_AGENT
        state, acting = session.states[agent], session.advice[agent]  # the exchange and the advice on screen
        search = session.advice[planner.SEARCH_AGENT]
        over = state.is_over(settings)

        self.state_title.configure(text=AGENT_STATE_TITLES[agent])
        self.track.set([s.capitalize() for s in settings.stages] + ["Finished"], state.stage, state.ended)

        if self.worker is None and not session.step_count:
            self.glyph.set(None)
            self.action_label.configure(text="–")
            self.reason_label.configure(text="Start the coach to get a recommendation.")
            self.plan_label.configure(text="")
        elif over:
            self.glyph.set(None)
            self.action_label.configure(text="Ended" if state.ended else "Finished")
            self.reason_label.configure(text=acting.reason)
            self.plan_label.configure(text="“Restart exchange” begins again at the first stage." if session.over
                                      else AGENT_GOES_ON[other_agent])
        else:
            self.glyph.set(acting.action)
            self.action_label.configure(text=title_of(acting.action))
            self.reason_label.configure(text=acting.reason)
            if not by_search:
                self.plan_label.configure(text="The rules look only at this moment: no plan and no cost.")
            else:
                plan = planner.describe_plan(search.plan)
                self.plan_label.configure(text=f"Plan: {plan}. Cost {search.cost:g}." if search.plan else "")

        if self.next_step_at is None:
            self.countdown.configure(value=0)
            if self.worker is None:
                note = "camera off"
            elif session.over:
                note = "exchange over"
            else:
                note = "use “Step now”"
            self.countdown_label.configure(text=note)
        else:
            self._update_countdown()

        seen = session.observation
        if seen.emotion:
            looks = f"{state.comfort.capitalize()}  ({theme.display_name(seen.emotion)} {seen.confidence:.0%})"
        else:
            looks = "Unsure  (no face)" if self.worker else "–"
        self.facts["looks"].configure(text=looks)
        self.facts["person"].configure(text=state.person.capitalize() or "Nothing yet")
        if state.prompts:
            asked = "Asked once" if state.prompts == 1 else f"Asked {state.prompts} times"
            fresh = state.waited < settings.patience
            waited = f"waited {state.waited} of {settings.patience}" if fresh else "no answer"
            self.facts["question"].configure(text=f"{asked}, {waited}")
        else:
            self.facts["question"].configure(text="None")

        idle = self.worker is None and not session.step_count  # nothing has been seen yet
        options = {} if idle else search.options
        costs = [c for c in options.values() if c is not None]
        longest = max(costs) if costs else 1.0
        rows = []
        for action in planner.ACTIONS:
            cost = options.get(action)
            chosen = action == search.action
            if cost is None:
                rows.append((title_of(action), 0.0, theme.QUIET, "not allowed" if options else "–"))
            else:
                rows.append((title_of(action), cost / longest, theme.ACCENT if chosen else theme.QUIET,
                             f"cost {cost:g}" + ("  ✓" if chosen else "")))
        self.options.set_rows(rows)

        # The agent that is not on screen, in its own exchange.
        self.why_title.configure(text="Why: cheapest plan by first action" if by_search
                                 else "Search agent, in its own exchange")
        other = session.advice[other_agent]
        if idle:
            self.other_label.configure(text=f"{AGENT_TITLES[other_agent]}: –")
            self.other_note.configure(text="")
        elif other.action is None:
            self.other_label.configure(text=f"{AGENT_TITLES[other_agent]}: exchange {session.outcome(other_agent)}")
            self.other_note.configure(text="")
        else:
            compared = "" if acting.action is None else ("  (same)" if other.action == acting.action else "  (differs)")
            self.other_label.configure(text=f"{AGENT_TITLES[other_agent]}: {title_of(other.action)}{compared}")
            self.other_note.configure(text=other.reason)

        self.session_label.configure(text=self.session_summary())

    def session_summary(self) -> str:
        """The session in one line: steps, how often the agents differ, and the two timings."""
        if not self.latencies:
            return ""
        return (f"{steps_summary(self.session)}  ·  camera to advice {np.median(self.latencies):.0f} ms  ·  "
                f"planning {np.median(self.session.plan_times):.1f} ms")

    # ----------------------------------------------------------------- saving
    def save_log(self) -> None:
        """Ask where to put the session log and write it there as a text file."""
        if not self.session.log:
            return
        path = save_log(self, self.session, self.log_notes(), "Save coach session log",
                        f"coach_session_{datetime.now():%Y%m%d_%H%M%S}.txt")
        if path:
            self.app.set_status(f"Coach session log saved to {path}. Open it in the Action comparison tab to compare "
                                "the agents.")

    def log_notes(self) -> list[str]:
        """The top of the saved log: what was used, the counts and the timing."""
        detector = self.app.detector
        setup = [
            f"Model: {detector.path.name if detector else ''}",
            f"Detection confidence threshold: {self.settings['confidence']:.2f}",
            f"Averaging window: {self.smoothing_seconds.get():.1f} s",
            f"Zoom: {self.zoom.get():.1f}x",
        ]
        more = [f"“{coach_log.NOT_LOGGED}” means the option to log that agent's actions was off at that step.",
                "“On screen” names the agent whose advice was shown large at that step."]
        if self.latencies:
            more.append(f"Camera-to-advice delay over the last {len(self.latencies)} frames: "
                        f"median {np.median(self.latencies):.1f} ms, 95th percentile "
                        f"{np.percentile(self.latencies, 95):.1f} ms")
        return self.session.notes("Purrari coach session log", setup,
                                  "the same camera input and the same button presses", more)

    def shutdown(self) -> None:
        self.stop()
