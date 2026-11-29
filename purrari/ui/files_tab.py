"""File tab (Local File Inference with Actions): the model on images and videos chosen from disk.

For a video the two agents also decide on actions, as in the Coach tab: the
averaged emotion of the main face is what both see, and every few seconds of the
video each agent's own action is taken in its own exchange (see session.Session).
The steps are listed under the picture and saved as a text file, in the same
format as the Coach's session log, so the Action comparison tab reads it too.
Nobody can press Continue or Stop in a video, so an exchange never gets an answer
and the if-then rules can go on asking without end. So when the exchange of either
agent is over, a new exchange begins for both with the next step: that keeps both
agents deciding at the same steps, which is what the comparison needs.
"""

from __future__ import annotations

import csv
import queue
import threading
import tkinter as tk
from collections import Counter
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from .. import config, drawing, theme
from ..detector import FrameResult, emotion_scores
from ..planner import AGENTS, Observation
from ..session import Session
from ..smoothing import EmotionSmoother, pick_label
from ..theme import px
from ..video import VideoWorker
from .steps import AGENT_TITLES, StepsTable, save_log, steps_summary, title_of
from .widgets import BarList, Card, FlowRow, ImageView, Timeline, labeled_scale, rows_to_show

HINT = ("Add images to analyse them, or open a video.\n\nFor a video the two agents also decide on actions, "
        "and the action log can be saved as a text file.")
FRAME_RATE_WHEN_UNKNOWN = 30.0  # for a video file that does not say how fast it plays


class FilesTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.images: list[Path] = []
        self.results: dict[Path, FrameResult] = {}  # raw model output per image
        self.failed: set[Path] = set()
        self.current: Path | None = None
        self.current_frame = None
        self.current_detections: list = []  # boxes drawn on the picture right now
        self.last_image = None
        self.batch_stop = threading.Event()

        self.video: VideoWorker | None = None
        self.video_path: Path | None = None
        self.video_settings = {"confidence": config.DEFAULT_CONFIDENCE, "one_box": True, "mirror": False}
        self.video_log: dict[int, tuple] = {}  # frame number -> (seconds, class id or None, confidence, faces)
        self.seeking = False
        # For a video: both agents on the averaged emotion of the main face, a step every few seconds of the video.
        self.session: Session | None = None
        self.smoother: EmotionSmoother | None = None
        self.step_seconds = tk.DoubleVar(value=config.DEFAULT_STEP_SECONDS)
        self.next_step_at = 0.0  # place in the video, in seconds
        self.last_index = -1  # the frame shown last: the next one follows it unless the video jumped

        self._build()
        for variable in (app.confidence, app.one_box):
            variable.trace_add("write", lambda *_: self._settings_changed())
        self._settings_changed()
        self.after(15, self._poll_video)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # --- left: file list ---
        left = Card(self, "Files", width=300)
        left.grid(row=0, column=0, sticky="ns")
        buttons = ttk.Frame(left.body, style="Card.TFrame")
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Add images…", style="Accent.TButton", command=self.add_images).pack(side="left")
        ttk.Button(buttons, text="Add folder…", command=self.add_folder).pack(side="left", padx=(px(6), 0))
        more = ttk.Frame(left.body, style="Card.TFrame")
        more.pack(fill="x", pady=(px(6), px(8)))
        ttk.Button(more, text="Open video…", command=self.open_video).pack(side="left")
        ttk.Button(more, text="Clear", command=self.clear).pack(side="left", padx=(px(6), 0))

        self.file_list = ttk.Treeview(left.body, columns=("result",), show="tree headings", selectmode="browse", height=4)
        self.file_list.heading("#0", text="File", anchor="w")
        self.file_list.heading("result", text="Result", anchor="w")
        self.file_list.column("#0", width=px(150), stretch=True)
        self.file_list.column("result", width=px(120), stretch=False)
        self.file_list.bind("<<TreeviewSelect>>", lambda _e: self._select())

        # Packed from the bottom up so the list is what shrinks in a small window.
        ttk.Button(left.body, text="Export results as CSV…", command=self.export_csv).pack(
            side="bottom", anchor="w", pady=(px(10), 0))
        self.summary_bars = BarList(left.body, rows=0)
        self.summary_bars.pack(side="bottom", fill="x")
        self.summary_label = ttk.Label(left.body, text="No files yet.", style="CardMuted.TLabel", wraplength=px(270))
        self.summary_label.pack(side="bottom", anchor="w", pady=(px(10), px(4)))
        self.file_list.pack(fill="both", expand=True)

        # --- middle: the picture ---
        middle = ttk.Frame(self)
        middle.grid(row=0, column=1, sticky="nsew", padx=px(12))
        middle.columnconfigure(0, weight=1)
        middle.rowconfigure(0, weight=1)
        self.view = ImageView(middle, hint=HINT, on_resize=self._redraw)
        self.view.grid(row=0, column=0, sticky="nsew")

        bar = Card(middle, padding=10)
        bar.grid(row=1, column=0, sticky="ew", pady=(px(10), 0))
        top = FlowRow(bar.body, gap=18)  # wraps in a narrow window, so the checkbox keeps its text
        top.pack(fill="x")
        top.add(labeled_scale(top, "Confidence threshold", self.app.confidence, 0.05, 0.95, lambda v: f"{v:.0%}"))
        top.add(ttk.Checkbutton(top, text="One box per face", variable=self.app.one_box))
        self.caption = top.add(ttk.Label(top, text="", style="CardMuted.TLabel"))

        self.video_bar = ttk.Frame(bar.body, style="Card.TFrame")
        self.play_button = ttk.Button(self.video_bar, text="Pause", command=self.toggle_video, width=8)
        self.play_button.pack(side="left")
        self.position = tk.DoubleVar(value=0)
        self.seek_scale = ttk.Scale(self.video_bar, from_=0, to=1, variable=self.position)
        self.seek_scale.pack(side="left", fill="x", expand=True, padx=px(10))
        self.seek_scale.bind("<ButtonPress-1>", lambda _e: setattr(self, "seeking", True))
        self.seek_scale.bind("<ButtonRelease-1>", self._seek)
        self.time_label = ttk.Label(self.video_bar, text="0:00 / 0:00", style="CardMuted.TLabel")
        self.time_label.pack(side="left")
        self.video_timeline = Timeline(bar.body, ["Main face"])

        # --- right: details of the selected image ---
        right = Card(self, "Faces in this image", width=320)
        right.grid(row=0, column=2, sticky="ns")
        # Packed first, from the bottom, so a low window never hides the button.
        ttk.Button(right.body, text="Save annotated image…", command=self.save_image).pack(
            side="bottom", anchor="w", pady=(px(10), 0))
        self.faces_table = ttk.Treeview(right.body, columns=("emotion", "confidence", "size"), show="headings", height=3)
        for column, title, width in (("emotion", "Emotion", 110), ("confidence", "Confidence", 100), ("size", "Box size", 90)):
            self.faces_table.heading(column, text=title, anchor="w")
            self.faces_table.column(column, width=px(width), anchor="w")
        self.faces_table.pack(fill="x")
        ttk.Label(right.body, text="Confidence per emotion", style="CardHeading.TLabel").pack(
            anchor="w", pady=(px(12), 0))
        ttk.Label(right.body, text="For the largest face in the image.", style="CardMuted.TLabel").pack(
            anchor="w", pady=(0, px(6)))
        self.bars = BarList(right.body)
        self.bars.pack(fill="x")
        self.timing = ttk.Label(right.body, text="", style="CardMuted.TLabel", wraplength=px(270), justify="left")
        self.timing.pack(anchor="w", pady=(px(8), 0))

        # --- under everything, for a video: what each agent decides ---
        self.actions = Card(self, padding=10)
        heading = ttk.Frame(self.actions.body, style="Card.TFrame")
        heading.pack(fill="x", pady=(0, px(8)))
        ttk.Label(heading, text="Actions of both agents", style="CardHeading.TLabel").pack(side="left")
        self.actions_summary = ttk.Label(heading, text="", style="CardMuted.TLabel")
        self.actions_summary.pack(side="right")
        row = FlowRow(self.actions.body, gap=18)  # wraps in a narrow window, so the button keeps its text
        row.pack(fill="x", pady=(0, px(8)))
        self.log_button = row.add(ttk.Button(row, text="Save action log…", style="Accent.TButton",
                                             command=self.save_action_log, state="disabled"))
        row.add(labeled_scale(row, "Step every", self.step_seconds, 1.0, 10.0, lambda v: f"{v:.1f} s", width=90))
        # What each agent would do now, in its own exchange. Last in the row: their length changes.
        self.now_labels = {agent: row.add(ttk.Label(row, text="", style="Card.TLabel")) for agent in AGENTS}
        self.steps_table = StepsTable(self.actions.body, ("step", "exchange", "time", "emotion", "looks",
                                                          "search_stage", "search", "rules_stage", "rules", "agents"),
                                      height=4)
        self.steps_table.pack(fill="x")
        self.refresh_model()

    # ---------------------------------------------------------------- helpers
    def _class_names(self) -> list[str]:
        detector = self.app.detector
        return [theme.display_name(detector.names[i]) for i in sorted(detector.names)] if detector else []

    def _class_colors(self) -> list[str]:
        detector = self.app.detector
        names = detector.names if detector else {}
        return [theme.color_for(names[i], i, len(names)) for i in sorted(names)]

    def _judged(self, result: FrameResult) -> FrameResult:
        """Apply the current confidence threshold to a stored result."""
        return result.with_threshold(float(self.app.confidence.get()), bool(self.app.one_box.get()))

    def refresh_model(self) -> None:
        """A new model was loaded: forget old results and analyse the files again."""
        self.stop_video()
        self.results.clear()
        self.failed.clear()
        self._show_details(None)
        if self.images and self.app.detector:
            self._analyse(list(self.images))
        self._update_summary()

    def _settings_changed(self) -> None:
        self.video_settings["confidence"] = float(self.app.confidence.get())
        self.video_settings["one_box"] = bool(self.app.one_box.get())
        if self.video is None:
            for path in self.images:
                self._update_row(path)
            self._update_summary()
            self._redraw()

    # ----------------------------------------------------------------- images
    def add_images(self) -> None:
        patterns = " ".join(f"*{s}" for s in config.IMAGE_SUFFIXES)
        paths = filedialog.askopenfilenames(parent=self, title="Choose images", filetypes=[("Images", patterns), ("All files", "*")])
        self.add_paths([Path(p) for p in paths])

    def add_folder(self) -> None:
        folder = filedialog.askdirectory(parent=self, title="Choose a folder with images")
        if folder:
            paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in config.IMAGE_SUFFIXES)
            if not paths:
                messagebox.showinfo(config.APP_NAME, "This folder has no images.")
            self.add_paths(paths)

    def add_paths(self, paths: list[Path]) -> None:
        if self.app.detector is None:
            messagebox.showinfo(config.APP_NAME, "Load a model first.")
            return
        new = [p for p in paths if p not in self.images]
        if not new:
            return
        self.stop_video()
        for path in new:
            self.images.append(path)
            self.file_list.insert("", "end", iid=str(path), text=path.name, values=("waiting…",))
        self._analyse(new)
        if self.current is None:
            self.file_list.selection_set(str(new[0]))

    def _analyse(self, paths: list[Path]) -> None:
        """Run the model on the images in a background thread, one after another."""
        detector = self.app.detector
        self.batch_stop = stop = threading.Event()

        def work():
            for path in paths:
                if stop.is_set():
                    return
                frame = cv2.imread(str(path))
                if frame is None:
                    self.app.on_ui(lambda p=path: self._image_done(p, None))
                    continue
                result = detector.predict(frame, confidence=config.CANDIDATE_CONFIDENCE, one_box_per_face=False)
                self.app.on_ui(lambda p=path, r=result: self._image_done(p, r))

        threading.Thread(target=work, daemon=True).start()

    def _image_done(self, path: Path, result: FrameResult | None) -> None:
        if path not in self.images or self.app.detector is None:
            return  # the list was cleared in the meantime
        if result is None:
            self.failed.add(path)
        else:
            self.results[path] = result
        self._update_row(path)
        self._update_summary()
        if path == self.current:
            self._redraw()

    def _update_row(self, path: Path) -> None:
        if not self.file_list.exists(str(path)):
            return
        if path in self.failed:
            text = "cannot read"
        elif path not in self.results:
            text = "waiting…"
        else:
            faces = self._judged(self.results[path]).detections
            if not faces:
                text = "no face"
            else:
                best = max(faces, key=lambda d: d.area)
                text = f"{theme.display_name(best.label)} {best.confidence:.0%}"
                if len(faces) > 1:
                    text += f" +{len(faces) - 1}"
        self.file_list.set(str(path), "result", text)

    def _update_summary(self) -> None:
        """Count the emotions found across all images."""
        names, colors = self._class_names(), self._class_colors()
        counts: Counter[int] = Counter()
        for path in self.images:
            if path in self.results:
                counts.update(d.class_id for d in self._judged(self.results[path]).detections)
        total = sum(counts.values())
        done = len(self.results) + len(self.failed)
        if not self.images:
            self.summary_label.configure(text="No files yet.")
            self.summary_bars.set_rows([])
            return
        self.summary_label.configure(text=f"{done} of {len(self.images)} images analysed, {total} faces found")
        most = max(counts.values(), default=0)
        totals = [counts[i] for i in range(len(names))]
        self.summary_bars.set_rows(
            [(names[i], totals[i] / most if most else 0.0, colors[i], str(totals[i])) for i in rows_to_show(totals)])

    def _select(self) -> None:
        selection = self.file_list.selection()
        if not selection or self.video is not None:
            return
        self.current = Path(selection[0])
        self.current_frame = cv2.imread(str(self.current))
        self._redraw()

    def _redraw(self) -> None:
        """Draw the selected image with the current threshold."""
        if self.video is not None or self.current is None:
            return
        detector = self.app.detector
        if self.current_frame is None or detector is None:
            self.view.clear("This file could not be read as an image.")
            return
        result = self.results.get(self.current)
        judged = self._judged(result) if result else None
        self.current_detections = judged.detections if judged else []
        self.last_image = drawing.render(
            self.current_frame, self.current_detections, self.view.target_size(), detector.n_classes)
        self.view.show(self.last_image)
        self._show_details(judged)
        height, width = self.current_frame.shape[:2]
        self.caption.configure(text=f"{self.current.name}  ·  {width}×{height}")

    def _show_details(self, judged: FrameResult | None) -> None:
        detector = self.app.detector
        self.faces_table.delete(*self.faces_table.get_children())
        names, colors = self._class_names(), self._class_colors()
        if judged is None or detector is None:
            self.bars.set_rows([(names[i], 0.0, colors[i], "–") for i in rows_to_show([0] * len(names))])
            self.timing.configure(text="")
            return
        for det in sorted(judged.detections, key=lambda d: d.area, reverse=True):
            x1, y1, x2, y2 = det.box
            self.faces_table.insert("", "end", values=(theme.display_name(det.label), f"{det.confidence:.1%}",
                                                       f"{x2 - x1:.0f}×{y2 - y1:.0f}"))
        scores = emotion_scores(judged.main_face, judged.candidates, detector.n_classes)
        self.bars.set_rows([(names[i], float(scores[i]), colors[i], f"{scores[i]:.0%}") for i in rows_to_show(scores)])
        # One line: with a video open there is no room for a second one.
        self.timing.configure(text=f"Model {judged.inference_ms:.0f} ms  ·  whole image {judged.total_ms:.0f} ms")

    def clear(self) -> None:
        self.batch_stop.set()
        self.stop_video()
        self.images.clear()
        self.results.clear()
        self.failed.clear()
        self.current = self.current_frame = self.last_image = None
        self.file_list.delete(*self.file_list.get_children())
        self.view.clear(HINT)
        self.caption.configure(text="")
        self._show_details(None)
        self._update_summary()

    # ------------------------------------------------------------------ video
    def open_video(self, path: str | Path | None = None) -> None:
        if self.app.detector is None:
            messagebox.showinfo(config.APP_NAME, "Load a model first.")
            return
        if path is None:
            patterns = " ".join(f"*{s}" for s in config.VIDEO_SUFFIXES)
            path = filedialog.askopenfilename(parent=self, title="Choose a video", filetypes=[("Videos", patterns), ("All files", "*")])
        if not path:
            return
        self.stop_video()
        detector = self.app.detector
        self.video_path = Path(path)
        self.video_log = {}
        self.session = Session(self.app.planner_settings)
        self.smoother = EmotionSmoother(detector.n_classes, config.DEFAULT_SMOOTHING_SECONDS)
        self.next_step_at, self.last_index = float(self.step_seconds.get()), -1
        self.steps_table.clear()
        self.log_button.configure(state="disabled")
        self.video = VideoWorker(str(path), detector, self.video_settings, live=False)
        self.video.start()
        self.video_bar.pack(fill="x", pady=(px(10), 0))
        self.video_timeline.pack(fill="x", pady=(px(10), 0))
        self.actions.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(px(10), 0))
        self.play_button.configure(text="Pause")
        self.caption.configure(text=self.video_path.name)
        self._show_actions()
        self.app.set_status(f"Playing {self.video_path.name}. Every frame is analysed, and both agents decide on "
                            "an action at every step.")

    def stop_video(self) -> None:
        if self.video:
            self.video.stop()
            self.video = None
        self.session = None
        if hasattr(self, "actions"):
            self.video_bar.pack_forget()
            self.video_timeline.pack_forget()
            self.actions.grid_remove()

    def toggle_video(self) -> None:
        if not self.video:
            return
        if not self.video.is_alive():  # it played to its end: begin again, with a new action log
            self.open_video(self.video_path)
            return
        self.video.set_paused(not self.video.paused)
        self.play_button.configure(text="Play" if self.video.paused else "Pause")

    def _seek(self, _event) -> None:
        self.seeking = False
        if self.video and self.video.frame_count:
            self.video.seek(int(self.position.get() * (self.video.frame_count - 1)))

    def _poll_video(self) -> None:
        video = self.video
        if video:
            try:
                packet = video.packets.get_nowait()
            except queue.Empty:
                packet = None
            if packet is not None:
                if packet.kind == "frame":
                    self._show_video_frame(packet)
                elif packet.kind == "end":
                    self.play_button.configure(text="Play")
                    video.set_paused(True)
                    self._show_actions()
                    self.app.set_status(f"Finished {self.video_path.name}: {len(self.video_log)} frames analysed, "
                                        f"{steps_summary(self.session)}.")
                else:
                    self.stop_video()
                    self.view.clear(packet.message)
                    self.app.set_status(packet.message)
        self.after(10, self._poll_video)

    def _show_video_frame(self, packet) -> None:
        detector, video = self.app.detector, self.video
        if detector is None or video is None:
            return
        result = packet.result
        self.current_frame = packet.frame
        self.current_detections = result.detections
        self.last_image = drawing.render(packet.frame, result.detections, self.view.target_size(), detector.n_classes)
        self.view.show(self.last_image)
        face = result.main_face
        self.video_log[packet.index] = (
            packet.seconds, face.class_id if face else None, face.confidence if face else 0.0, len(result.detections)
        )
        duration = video.frame_count / video.fps if video.fps > 0 else 0.0
        if not self.seeking and video.frame_count > 1:
            self.position.set(packet.index / (video.frame_count - 1))
        self.time_label.configure(text=f"{_clock(packet.seconds)} / {_clock(duration)}")
        self._agents_see(packet)
        if packet.index % 3 == 0:  # the side panels do not need every frame
            self._show_details(result)
            self._show_actions()
            colors = self._class_colors()
            samples = [(seconds, colors[c] if c is not None else None)
                       for _, (seconds, c, _, _) in sorted(self.video_log.items())]
            self.video_timeline.set_data([samples], 0.0, max(duration, packet.seconds), "0:00", _clock(duration))

    # ---------------------------------------------------- actions for a video
    def _agents_see(self, packet) -> None:
        """Show both agents the averaged emotion of this frame and, when it is time, take a step."""
        detector, video, session = self.app.detector, self.video, self.session
        # The clock is the video's own, so the same video gives the same steps however fast it is analysed.
        seconds = packet.seconds if video.fps > 0 else packet.index / FRAME_RATE_WHEN_UNKNOWN
        if packet.index != self.last_index + 1:  # the video jumped: these frames do not follow the ones before
            self.smoother.reset()
            session.restart()
            self.next_step_at = seconds + float(self.step_seconds.get())
            self.app.set_status("The video jumped, so a new exchange begins for both agents.")
        self.last_index = packet.index

        result = packet.result
        scores = emotion_scores(result.main_face, result.candidates, detector.n_classes)
        averaged = self.smoother.update(scores, seconds)
        label = pick_label(averaged, self.video_settings["confidence"])
        session.see(Observation(detector.names[label], float(averaged[label])) if label is not None
                    else Observation())
        if seconds >= self.next_step_at:
            if any(session.outcome(agent) for agent in AGENTS):
                session.restart()  # one exchange is over: the next one begins for both, with this step
            row = session.step("timer", seconds)
            if row:
                self.steps_table.add(row)
                self.log_button.configure(state="normal")
            self.next_step_at += float(self.step_seconds.get())
            if self.next_step_at <= seconds:  # the interval was made shorter than the time already gone by
                self.next_step_at = seconds + float(self.step_seconds.get())

    def planner_settings_changed(self) -> None:
        """The costs or emotion groups were changed: for a video that is open, both agents decide again."""
        if self.session is not None:
            self.session.use(self.app.planner_settings)
            self._show_actions()

    def _show_actions(self) -> None:
        """What each agent would do now, and the session in a few words."""
        session = self.session
        if session is None:
            return
        for agent in AGENTS:
            action, over = session.advice[agent].action, session.outcome(agent)
            stage = session.settings.stage_name(session.states[agent].stage)
            now = f"exchange {over}" if over else f"{title_of(action)}, at the {stage} stage"
            self.now_labels[agent].configure(text=f"{AGENT_TITLES[agent]}: {now}")
        self.actions_summary.configure(text=f"{steps_summary(session)}  ·  exchange {session.exchange}")

    def action_log_notes(self) -> list[str]:
        """The top of the saved action log: the video, what was used and the counts."""
        detector, video = self.app.detector, self.video
        rate = f"{video.fps:.1f} frames per second" if video.fps > 0 else (
            f"frame rate unknown, taken as {FRAME_RATE_WHEN_UNKNOWN:.0f} per second")
        setup = [
            f"Video: {self.video_path.name} ({video.frame_count} frames, {rate})",
            f"Model: {detector.path.name if detector else ''}",
            f"Detection confidence threshold: {self.video_settings['confidence']:.2f}",
            f"Averaging window: {config.DEFAULT_SMOOTHING_SECONDS:.1f} s of the video",
            f"A step is taken every {self.step_seconds.get():.1f} s of the video. The time of a step is its place "
            "in the video.",
        ]
        more = ["Nobody can press Continue or Stop in a video, so the person says nothing at any step.",
                "When the exchange of either agent is over, a new exchange begins for both with the next step, so "
                "that both go on deciding at the same steps. The agent that was cut short is listed as still going. "
                "A jump in the video also begins a new exchange.",
                "The person in the video saw no advice, so the steps have no “On screen” line."]
        return self.session.notes("Purrari video action log", setup, "the same video", more)

    def save_action_log(self) -> None:
        """Ask where to put the action log of the video and write it there as a text file."""
        if self.session is None or not self.session.log:
            return
        path = save_log(self, self.session, self.action_log_notes(), "Save action log",
                        f"{self.video_path.stem}_actions_{datetime.now():%Y%m%d_%H%M%S}.txt")
        if path:
            self.app.set_status(f"Action log saved to {path}. Open it in the Action comparison tab to compare the "
                                "agents.")

    # ---------------------------------------------------------------- saving
    def save_image(self) -> None:
        """Save the picture at its full size with the boxes drawn on it."""
        detector = self.app.detector
        if self.current_frame is None or detector is None:
            return
        if self.video is not None:
            name = f"{self.video_path.stem}_frame.png"
        else:
            name = f"{self.current.stem}_emotions.png"
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        path = filedialog.asksaveasfilename(parent=self, title="Save annotated image", initialdir=config.OUTPUTS_DIR,
                                            initialfile=name, defaultextension=".png", filetypes=[("PNG image", "*.png")])
        if path:
            drawing.render(self.current_frame, self.current_detections, None, detector.n_classes).save(path)
            self.app.set_status(f"Image saved to {path}")

    def export_csv(self) -> None:
        """Images: one row per face. Video: one row per analysed frame."""
        detector = self.app.detector
        if detector is None or not (self.results or self.video_log):
            messagebox.showinfo(config.APP_NAME, "There are no results to export yet.")
            return
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        path = filedialog.asksaveasfilename(
            parent=self, title="Export results", initialdir=config.OUTPUTS_DIR, defaultextension=".csv",
            initialfile=f"file_results_{datetime.now():%Y%m%d_%H%M%S}.csv", filetypes=[("CSV file", "*.csv")],
        )
        if not path:
            return
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            if self.video_log and self.video is not None:
                writer.writerow(["video", "frame", "seconds", "faces", "main_face_emotion", "confidence"])
                for index, (seconds, class_id, confidence, faces) in sorted(self.video_log.items()):
                    emotion = detector.names[class_id] if class_id is not None else ""
                    writer.writerow([self.video_path.name, index, f"{seconds:.3f}", faces, emotion,
                                     f"{confidence:.4f}" if emotion else ""])
            else:
                writer.writerow(["image", "emotion", "confidence", "x1", "y1", "x2", "y2", "model_ms"])
                for image in self.images:
                    if image not in self.results:
                        continue
                    judged = self._judged(self.results[image])
                    if not judged.detections:
                        writer.writerow([image.name, "", "", "", "", "", "", f"{judged.inference_ms:.1f}"])
                    for det in judged.detections:
                        writer.writerow([image.name, det.label, f"{det.confidence:.4f}",
                                         *(f"{v:.1f}" for v in det.box), f"{judged.inference_ms:.1f}"])
        self.app.set_status(f"Results exported to {path}")

    def shutdown(self) -> None:
        self.batch_stop.set()
        self.stop_video()


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"
