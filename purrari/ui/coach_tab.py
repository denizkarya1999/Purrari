"""Coach tab: the webcam prototype of the interaction coach.

Camera frame -> emotion detector -> averaged emotion and confidence -> interaction
state -> agent -> recommended action on screen. A switch chooses the agent that
decides: uniform-cost search (the default) or the if-then rules. Both get the same
input, and the one that does not decide is shown next to it for comparison. The
Continue and Stop buttons stand for what the person says.

The exchange moves in steps. At every step the action of the deciding agent
counts as taken: "continue" moves to the next stage, "ask permission" leaves a
question open, and so on. A press on Continue or Stop is a step of its own, at once.

Two options choose whose actions are written down: the search agent's, the
rules', both (the default) or neither. They change the steps table and the saved
session log, not the exchange itself. The log is saved as a text file, in a
place the user chooses.
"""

from __future__ import annotations

import json
import math
import queue
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .. import coach_log, config, drawing, planner, theme
from ..detector import emotion_scores
from ..planner import InteractionState, Observation
from ..smoothing import EmotionSmoother, pick_label
from ..theme import px
from ..video import VideoWorker
from .planner_dialog import open_planner_settings
from .widgets import ActionGlyph, BarList, Card, FlowRow, ImageView, StageTrack, labeled_scale

PANEL_REFRESH_SECONDS = 0.12
ACTION_TITLES = {planner.WAIT: "Wait", planner.ASK: "Ask permission", planner.CONTINUE: "Continue", planner.END: "End"}
AGENT_TITLES = {planner.SEARCH_AGENT: "Uniform-cost search", planner.RULE_AGENT: "If-then rules"}
AGENT_SHORT = {planner.SEARCH_AGENT: "Search", planner.RULE_AGENT: "Rules"}
AGENT_NOW_DECIDES = {planner.SEARCH_AGENT: "Uniform-cost search now decides the steps.",
                     planner.RULE_AGENT: "The if-then rules now decide the steps."}
AGENT_NOT_LOGGED = {planner.SEARCH_AGENT: "The actions of uniform-cost search are not logged from now on.",
                    planner.RULE_AGENT: "The actions of the if-then rules are not logged from now on."}
AGENT_LOGGED = {planner.SEARCH_AGENT: "The actions of uniform-cost search are logged from now on.",
                planner.RULE_AGENT: "The actions of the if-then rules are logged from now on."}
DIFFER_BACKGROUND = "#fdf3d8"


def title_of(action: str | None) -> str:
    return ACTION_TITLES.get(action, "–")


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
        self.agent = tk.StringVar(value=planner.SEARCH_AGENT)  # the agent whose action is taken at each step
        # Whose actions are written to the steps table and the session log.
        self.logged = {agent: tk.BooleanVar(value=True) for agent in planner.AGENTS}
        self.step_seconds = tk.DoubleVar(value=config.DEFAULT_STEP_SECONDS)
        self.smoother: EmotionSmoother | None = None
        self.class_names: list[str] = []
        self.last_image = None
        self.log: list[dict] = []
        self.log_folder: Path | None = None  # where the last log was saved; the next dialog opens there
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
        self._decide()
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
        columns = [("step", "Step", 50), ("time", "Time", 62), ("stage", "Stage", 110), ("emotion", "Emotion", 118),
                   ("looks", "Looks", 74), ("person", "Person said", 96), ("decided", "Decided by", 92),
                   ("search", "Search agent", 128), ("rules", "If-then rules", 190)]
        table = ttk.Frame(steps.body, style="Card.TFrame")
        table.pack(fill="x")
        self.table = ttk.Treeview(table, columns=[c for c, _, _ in columns], show="headings", height=5,
                                  selectmode="none")
        for key, title, width in columns:
            self.table.heading(key, text=title, anchor="w")
            self.table.column(key, width=px(width), anchor="w", stretch=key == "rules")
        self.table.tag_configure("differ", background=DIFFER_BACKGROUND)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="x", expand=True)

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
        ttk.Label(heading, text="Decided by", style="CardHeading.TLabel").pack(side="left")
        switch = ttk.Frame(heading, style="Card.TFrame")  # which agent decides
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

        card = Card(side, "Interaction state", padding=12)
        card.pack(fill="x", pady=(px(10), 0))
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
        # Under it, the agent that does not decide.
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
        self.state = planner.observe(self.state, self.observation, planner.NO_PRESS, self.planner_settings)
        if self.state.stage > self.planner_settings.finished:
            self.state = InteractionState()
        self._decide()
        self._update_panel()

    def _reset_session(self) -> None:
        """Forget the steps and start a new exchange at the first stage."""
        self.state = InteractionState()
        self.observation = Observation()
        self.search = self.rules = planner.Recommendation(None, "")
        self.exchange = 1
        self.log = []
        self.step_count = 0  # steps taken, logged or not
        self.exchange_steps = 0  # steps taken in the current exchange
        self.compared = 0  # logged steps with the actions of both agents
        self.differ_count = 0  # ...in which the two actions differ
        self.decided = {agent: 0 for agent in planner.AGENTS}  # steps each agent decided
        self.latencies: deque[float] = deque(maxlen=600)
        self.plan_times: deque[float] = deque(maxlen=600)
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
        self.table.delete(*self.table.get_children())
        self.smoother.reset()
        self.worker = VideoWorker(source, detector, self.settings, live=True)
        self.worker.start()
        self._schedule_step()
        self.start_button.configure(text="Stop coach")
        for button in (self.continue_button, self.stop_button, self.step_button):
            button.configure(state="normal")
        self.log_button.configure(state="disabled")
        self._decide()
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
            self.log_button.configure(state="normal" if self.log else "disabled")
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
        self.observation = (Observation(detector.names[label], float(averaged[label])) if label is not None
                            else Observation())
        self.state = planner.observe(self.state, self.observation, planner.NO_PRESS, self.planner_settings)
        self._decide()

        now = time.perf_counter()
        self.last_latency_ms = (now - packet.grabbed_at) * 1000  # frame read -> recommendation ready and drawn
        self.latencies.append(self.last_latency_ms)
        if self.auto.get() and self.next_step_at is not None and now >= self.next_step_at:
            self.step("timer")
        if now - self._panel_updated >= PANEL_REFRESH_SECONDS:
            self._update_panel()

    def _decide(self) -> None:
        """Ask both agents what to do in the current state."""
        started = time.perf_counter()
        self.search = planner.search_agent(self.state, self.planner_settings)
        self.rules = planner.rule_agent(self.state, self.planner_settings)
        self.plan_times.append((time.perf_counter() - started) * 1000)

    @property
    def acting(self) -> planner.Recommendation:
        """The recommendation of the agent that decides."""
        return self.rules if self.agent.get() == planner.RULE_AGENT else self.search

    def _agent_changed(self) -> None:
        """The other agent decides from now on. The exchange and its steps so far stay."""
        self._schedule_step()  # a full interval to read the new recommendation
        self._update_panel()
        if self.worker:
            self.app.set_status(AGENT_NOW_DECIDES[self.agent.get()])

    def _logging_changed(self, agent: str) -> None:
        """Logging of one agent was switched on or off. It counts from the next step on."""
        on = bool(self.logged[agent].get())
        self.app.set_status((AGENT_LOGGED if on else AGENT_NOT_LOGGED)[agent])
        self.session_label.configure(text=self.session_summary())

    def _schedule_step(self) -> None:
        on = self.worker is not None and self.auto.get() and not self.state.is_over(self.planner_settings)
        self.next_step_at = time.perf_counter() + float(self.step_seconds.get()) if on else None

    def step(self, trigger: str) -> None:
        """Take the action of the agent that decides: write it down and move the exchange on."""
        settings = self.planner_settings
        agent, acting = self.agent.get(), self.acting
        if self.worker is None or acting.action is None or self.state.is_over(settings):
            return
        state, search, rules, seen = self.state, self.search, self.rules, self.observation
        self.step_count += 1
        self.exchange_steps += 1
        self.decided[agent] += 1
        log_search = bool(self.logged[planner.SEARCH_AGENT].get())
        log_rules = bool(self.logged[planner.RULE_AGENT].get())
        if log_search or log_rules:  # with both options off the step is taken but not written down
            record = coach_log.action_record(agent, search, rules, log_search, log_rules)
            differ = record["agents_differ"]  # None unless both agents are logged
            if differ is not None:
                self.compared += 1
                self.differ_count += differ
            row = {  # the keys are described in coach_log
                "exchange": self.exchange,
                "step": self.step_count,
                "seconds": round(time.perf_counter() - self.started_at, 2),
                "trigger": trigger,
                "stage": settings.stage_name(state.stage),
                "emotion": theme.display_name(seen.emotion) if seen.emotion else "",
                "confidence": round(seen.confidence, 3),
                "looks": state.comfort,
                "person": state.person,
                "questions_unanswered": state.prompts,
                "waits_since_question": state.waited,
                **record,
                "camera_to_advice_ms": round(self.last_latency_ms, 1),
                "reference": None,
            }
            self.log.append(row)
            emotion = f"{row['emotion']} {seen.confidence:.0%}" if seen.emotion else "No face"
            item = self.table.insert("", "end", tags=("differ",) if differ else (), values=(
                row["step"], f"{row['seconds']:.1f} s", row["stage"].capitalize(), emotion,
                state.comfort.capitalize(), state.person.capitalize() or "–", AGENT_SHORT[agent],
                title_of(search.action) if log_search else coach_log.NOT_LOGGED,
                (title_of(rules.action) + ("  (differs)" if differ else "")) if log_rules
                else coach_log.NOT_LOGGED))
            self.table.see(item)

        self.state = planner.take(state, acting.action, settings)
        self._decide()
        self._schedule_step()
        self._update_panel()
        if self.state.is_over(settings):
            self.app.set_status("The exchange was ended." if self.state.ended else "The exchange is finished.")

    def press(self, kind: str) -> None:
        """The person pressed Continue or Stop: plan again and act on it at once."""
        if self.worker is None or self.state.is_over(self.planner_settings):
            return
        self.state = planner.observe(self.state, self.observation, kind, self.planner_settings)
        self._decide()
        self.step("Continue pressed" if kind == planner.SAID_CONTINUE else "Stop pressed")

    def restart(self) -> None:
        """Begin a new exchange at the first stage. The steps so far stay in the log."""
        self.state = planner.observe(InteractionState(), self.observation, planner.NO_PRESS, self.planner_settings)
        if self.exchange_steps:
            self.exchange += 1
            self.exchange_steps = 0
        self._decide()
        self._schedule_step()
        self._update_panel()
        if self.worker:
            self.app.set_status("New exchange started at the first stage.")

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
        settings, state, search, rules = self.planner_settings, self.state, self.search, self.rules
        agent, acting = self.agent.get(), self.acting
        by_search = agent == planner.SEARCH_AGENT
        over = state.is_over(settings)

        self.track.set([s.capitalize() for s in settings.stages] + ["Finished"], state.stage, state.ended)

        if self.worker is None and not self.step_count:
            self.glyph.set(None)
            self.action_label.configure(text="–")
            self.reason_label.configure(text="Start the coach to get a recommendation.")
            self.plan_label.configure(text="")
        elif over:
            self.glyph.set(None)
            self.action_label.configure(text="Ended" if state.ended else "Finished")
            self.reason_label.configure(text=acting.reason)
            self.plan_label.configure(text="“Restart exchange” begins again at the first stage.")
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
            elif over:
                note = "exchange over"
            else:
                note = "use “Step now”"
            self.countdown_label.configure(text=note)
        else:
            self._update_countdown()

        seen = self.observation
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

        idle = self.worker is None and not self.step_count  # nothing has been seen yet
        options = {} if idle else search.options
        costs = [c for c in options.values() if c is not None]
        longest = max(costs) if costs else 1.0
        rows = []
        for action in planner.ACTIONS:
            cost = options.get(action)
            chosen = action == search.action
            if cost is None:
                rows.append((title_of(action), 0.0, theme.AXIS, "not allowed" if options else "–"))
            else:
                rows.append((title_of(action), cost / longest, theme.ACCENT if chosen else theme.AXIS,
                             f"cost {cost:g}" + ("  ✓" if chosen else "")))
        self.options.set_rows(rows)

        # The agent that does not decide, for comparison.
        self.why_title.configure(text="Why: cheapest plan by first action" if by_search
                                 else "Search agent, for comparison")
        other_agent = planner.RULE_AGENT if by_search else planner.SEARCH_AGENT
        other = rules if by_search else search
        if other.action is None or idle:
            self.other_label.configure(text=f"{AGENT_TITLES[other_agent]}: –")
            self.other_note.configure(text="")
        else:
            same = other.action == acting.action
            self.other_label.configure(text=f"{AGENT_TITLES[other_agent]}: {title_of(other.action)}"
                                            + ("  (same)" if same else "  (differs)"))
            self.other_note.configure(text=other.reason)

        self.session_label.configure(text=self.session_summary())

    def session_summary(self) -> str:
        """The session in one line: steps, how often the agents differ, and the two timings."""
        if not self.latencies:
            return ""
        taken, logged = self.step_count, len(self.log)
        if logged == taken:
            steps = "1 step" if taken == 1 else f"{taken} steps"
        else:
            steps = f"{logged} of {taken} steps logged"
        if self.compared == logged:
            differ = f"agents differ in {self.differ_count}" if logged or not taken else "agents not compared"
        elif self.compared:
            differ = f"agents differ in {self.differ_count} of {self.compared} compared"
        else:
            differ = "agents not compared"
        return (f"{steps}  ·  {differ}  ·  camera to advice "
                f"{np.median(self.latencies):.0f} ms  ·  planning {np.median(self.plan_times):.1f} ms")

    # ----------------------------------------------------------------- saving
    def save_log(self) -> None:
        """Ask where to put the session log and write it there as a text file."""
        if not self.log:
            return
        folder = self.log_folder if self.log_folder and self.log_folder.is_dir() else config.OUTPUTS_DIR
        folder.mkdir(exist_ok=True)
        chosen = filedialog.asksaveasfilename(
            parent=self, title="Save coach session log", initialdir=str(folder), defaultextension=".txt",
            initialfile=f"coach_session_{datetime.now():%Y%m%d_%H%M%S}.txt", filetypes=[("Text file", "*.txt")],
        )
        if not chosen:
            return
        path = coach_log.text_path(chosen)  # always a .txt file
        if path != Path(chosen) and path.exists() and not messagebox.askyesno(
                config.APP_NAME, f"{path.name} already exists. Replace it?", parent=self):
            return
        try:
            self.write_log(path)
        except OSError as error:
            messagebox.showerror(config.APP_NAME, f"Could not save the log to {path}.\n\n{error}", parent=self)
            return
        self.log_folder = path.parent
        self.app.set_status(f"Coach session log saved to {path}. Open it in the Action comparison tab to compare "
                            "the agents.")

    def write_log(self, path: str | Path) -> None:
        """The session as text: what was used, the counts and the timing, then every logged step."""
        detector = self.app.detector
        notes = [
            "Purrari coach session log",
            f"Saved: {datetime.now():%Y-%m-%d %H:%M:%S}",
            f"Model: {detector.path.name if detector else ''}",
            f"Detection confidence threshold: {self.settings['confidence']:.2f}",
            f"Averaging window: {self.smoothing_seconds.get():.1f} s",
            f"Zoom: {self.zoom.get():.1f}x",
            f"Planner settings: {json.dumps(self.planner_settings.to_dict())}",
            f"Steps taken: {self.step_count}, logged: {len(self.log)}",
            "Steps decided by " + ", by ".join(f"{agent}: {count}" for agent, count in self.decided.items()),
            f"Logged steps with the actions of both agents: {self.compared}. "
            f"The agents differ in {self.differ_count} of them.",
        ]
        if self.latencies:
            notes.append(f"Camera-to-advice delay over the last {len(self.latencies)} frames: "
                         f"median {np.median(self.latencies):.1f} ms, 95th percentile "
                         f"{np.percentile(self.latencies, 95):.1f} ms")
        if self.plan_times:
            notes.append(f"Planning time (both agents): median {np.median(self.plan_times):.2f} ms")
        notes.append("How uniform-cost search decides:")
        notes += [f"  {line}" for line in planner.describe_model(self.planner_settings).splitlines()]
        notes.append("How the if-then rules decide (they are tried in this order and the first one that holds "
                     "gives the action):")
        notes += [f"  {line}" for line in planner.describe_rules().splitlines()]
        notes.append(f"“{coach_log.NOT_LOGGED}” means the option to log that agent's actions was off at that step.")
        notes.append("Under each agent: how it reached its action. For the search, the plan with the cost of every "
                     "action and the cheapest plan for each possible first action. For the rules, every rule tried.")
        notes.append(f"To compare with a rubric, add a line “  {coach_log.REFERENCE_LINE}: wait” (or ask permission, "
                     "continue, end) to a step. The Action comparison tab reads this file.")
        Path(path).write_text(coach_log.log_text(self.log, notes), encoding="utf-8")

    def shutdown(self) -> None:
        self.stop()
