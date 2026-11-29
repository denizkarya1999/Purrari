"""Live camera tab: real-time emotion detection from the webcam."""

from __future__ import annotations

import csv
import queue
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .. import config, drawing, theme
from ..detector import emotion_scores
from ..smoothing import ChangeCounter, EmotionSmoother, pick_label
from ..video import VideoWorker
from ..theme import px
from .widgets import BarList, Card, FlowRow, ImageView, Legend, StatTile, Timeline, labeled_scale, rows_to_show

TIMELINE_SECONDS = 30  # how far back the timeline looks
PANEL_REFRESH_SECONDS = 0.12  # the side panel is redrawn about 8 times per second


class LiveTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.worker: VideoWorker | None = None
        self.settings = {"confidence": config.DEFAULT_CONFIDENCE, "one_box": True, "mirror": True, "zoom": 1.0}
        self.zoom = tk.DoubleVar(value=1.0)
        self.smoothing_seconds = tk.DoubleVar(value=config.DEFAULT_SMOOTHING_SECONDS)
        self.mirror = tk.BooleanVar(value=True)
        self.camera = tk.StringVar(value=str(app.camera_source if app.camera_source is not None else 0))
        self.last_image = None
        self._reset_session()
        self._build()
        for variable in (app.confidence, app.one_box, self.mirror, self.zoom, self.smoothing_seconds):
            variable.trace_add("write", lambda *_: self._sync_settings())
        self._sync_settings()
        self.after(15, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.view = ImageView(self, hint="Press “Start camera” to begin.")
        self.view.grid(row=0, column=0, sticky="nsew")

        session = Card(self, padding=10)
        session.grid(row=1, column=0, sticky="ew", pady=(px(10), 0))
        self.tiles = {}
        names = [("fps", "Frames per second"), ("latency", "Camera to screen"), ("inference", "Model time"),
                 ("frames", "Frames"), ("raw_changes", "Label changes, each frame"),
                 ("smooth_changes", "Label changes, averaged")]
        for index, (key, label) in enumerate(names):
            tile = StatTile(session.body, label, compact=True)
            tile.grid(row=0, column=index, sticky="nw", padx=(0, px(14)))
            self.tiles[key] = tile
        session.body.columnconfigure(tuple(range(len(names))), weight=1)

        controls = Card(self, padding=10)
        controls.grid(row=2, column=0, sticky="ew", pady=(px(10), 0))
        # Both rows wrap in a narrow window, so no button is ever cut off.
        row = FlowRow(controls.body)
        row.pack(fill="x")
        camera = ttk.Frame(row, style="Card.TFrame")
        ttk.Label(camera, text="Camera", style="Card.TLabel").pack(side="left")
        ttk.Combobox(camera, textvariable=self.camera, values=["0", "1", "2", "3"], width=12).pack(
            side="left", padx=(px(8), 0))
        row.add(camera)
        self.start_button = row.add(ttk.Button(row, text="Start camera", style="Accent.TButton", command=self.toggle),
                                    gap=10)
        self.snapshot_button = row.add(ttk.Button(row, text="Save snapshot", command=self.save_snapshot,
                                                  state="disabled"))
        self.log_button = row.add(ttk.Button(row, text="Save session log…", command=self.save_log, state="disabled"))

        options = FlowRow(controls.body, gap=10)
        options.pack(fill="x", pady=(px(10), 0))
        options.add(labeled_scale(options, "Confidence threshold", self.app.confidence, 0.05, 0.95,
                                  lambda v: f"{v:.0%}", width=110))
        options.add(labeled_scale(options, "Average over", self.smoothing_seconds, 0.0, 3.0, lambda v: f"{v:.1f} s",
                                  width=110))
        # The model was trained on close-up faces: zooming in helps at a normal sitting distance.
        options.add(labeled_scale(options, "Zoom", self.zoom, 1.0, 3.0, lambda v: f"{v:.1f}×", width=90))
        options.add(ttk.Checkbutton(options, text="One box per face", variable=self.app.one_box), gap=8)
        options.add(ttk.Checkbutton(options, text="Mirror", variable=self.mirror), gap=12)

        side = ttk.Frame(self, width=px(350))
        side.grid(row=0, column=1, rowspan=3, sticky="ns", padx=(px(12), 0))
        side.pack_propagate(False)

        now = Card(side, "Current emotion")
        now.pack(fill="x")
        head = ttk.Frame(now.body, style="Card.TFrame")
        head.pack(fill="x")
        self.dot = tk.Canvas(head, width=px(18), height=px(18), background=theme.CARD, highlightthickness=0)
        self.dot.pack(side="left", padx=(0, px(8)))
        self.emotion_label = ttk.Label(head, text="–", style="CardValue.TLabel")
        self.emotion_label.pack(side="left")
        self.emotion_note = ttk.Label(now.body, text="Camera is off.", style="CardMuted.TLabel")
        self.emotion_note.pack(anchor="w", pady=(px(4), 0))
        self.frame_note = ttk.Label(now.body, text="", style="CardMuted.TLabel")
        self.frame_note.pack(anchor="w")

        bars = Card(side, "Confidence per emotion")
        bars.pack(fill="x", pady=(px(10), 0))
        ttk.Label(bars.body, text="For the largest face in view.", style="CardMuted.TLabel").pack(anchor="w", pady=(0, px(6)))
        self.bars = BarList(bars.body)
        self.bars.pack(fill="x")

        timeline = Card(side, f"Last {TIMELINE_SECONDS} seconds")
        timeline.pack(fill="x", pady=(px(10), 0))
        self.timeline = Timeline(timeline.body, ["Each frame", "Averaged"])
        self.timeline.pack(fill="x")
        self.legend = Legend(timeline.body)
        self.legend.pack(fill="x", pady=(px(6), 0))

        self.refresh_model()

    # --------------------------------------------------------------- settings
    def _sync_settings(self) -> None:
        """Copy the Tk variables into a plain dict the camera thread can read."""
        self.settings["confidence"] = float(self.app.confidence.get())
        self.settings["one_box"] = bool(self.app.one_box.get())
        self.settings["mirror"] = bool(self.mirror.get())
        self.settings["zoom"] = float(self.zoom.get())
        if hasattr(self, "smoother") and self.smoother is not None:
            self.smoother.window_seconds = float(self.smoothing_seconds.get())

    def refresh_model(self) -> None:
        """Called when a model is loaded: rebuild everything that depends on its classes."""
        self.stop()
        detector = self.app.detector
        names = detector.names if detector else {}
        self.class_names = [theme.display_name(names[i]) for i in sorted(names)]
        self.class_colors = [theme.color_for(names[i], i, len(names)) for i in sorted(names)]
        self.smoother = EmotionSmoother(len(names), float(self.smoothing_seconds.get())) if names else None
        self._show_bars(np.zeros(len(names)), "–")
        emotions = list(zip(self.class_names, self.class_colors))
        self.legend.set_items(emotions if len(emotions) <= 8 else [])  # too many classes to list
        self.start_button.configure(state="normal" if detector else "disabled")

    def _reset_session(self) -> None:
        self.log: list[tuple] = []
        self.history: deque[tuple[float, int | None, int | None]] = deque()  # time, raw label, averaged label
        self.raw_changes, self.smooth_changes = ChangeCounter(), ChangeCounter()
        self.latencies: deque[float] = deque(maxlen=600)
        self.inference_times: deque[float] = deque(maxlen=600)
        self.display_times: deque[float] = deque(maxlen=60)
        self.frames = 0
        self._panel_updated = 0.0

    # ----------------------------------------------------------------- camera
    def toggle(self) -> None:
        if self.worker:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        detector = self.app.detector
        if detector is None:
            messagebox.showinfo(config.APP_NAME, "Load a model first.")
            return
        self.app.pause_camera(keep=self)  # the Coach tab may be using the camera
        text = self.camera.get().strip()
        source: int | str = int(text) if text.isdigit() else text  # a number is a camera, anything else a path or URL
        self._reset_session()
        self.smoother.reset()
        self.worker = VideoWorker(source, detector, self.settings, live=True)
        self.worker.start()
        self.start_button.configure(text="Stop camera")
        self.emotion_note.configure(text="Starting the camera…")
        self.app.set_status(f"Camera {text} is running.")

    def stop(self) -> None:
        if self.worker:
            self.worker.stop()
            self.worker = None
            self.start_button.configure(text="Start camera")
            self.app.set_status("Camera stopped.")
        if hasattr(self, "log_button"):
            self.log_button.configure(state="normal" if self.log else "disabled")

    @property
    def running(self) -> bool:
        return self.worker is not None

    # ------------------------------------------------------- frame processing
    def _poll(self) -> None:
        """Runs in the main thread: pick up the newest analysed frame and show it."""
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
                    self.emotion_note.configure(text="Camera is off.")
                    if packet.message:
                        self.app.set_status(packet.message)
        self.after(10, self._poll)

    def _show(self, packet) -> None:
        detector = self.app.detector
        if detector is None or self.smoother is None:
            return
        result = packet.result
        confidence = self.settings["confidence"]
        n = detector.n_classes

        self.last_image = drawing.render(packet.frame, result.detections, self.view.target_size(), n)
        self.view.show(self.last_image)
        shown_at = time.perf_counter()

        # Scores of the main face in this frame, and their average over the window.
        face = result.main_face
        scores = emotion_scores(face, result.candidates, n)
        averaged = self.smoother.update(scores, packet.grabbed_at)
        raw_label = pick_label(scores, confidence)
        smooth_label = pick_label(averaged, confidence)

        self.frames += 1
        self.raw_changes.update(raw_label)
        self.smooth_changes.update(smooth_label)
        latency_ms = (shown_at - packet.grabbed_at) * 1000  # frame read -> picture on screen
        self.latencies.append(latency_ms)
        self.inference_times.append(result.inference_ms)
        self.display_times.append(shown_at)
        self.history.append((packet.seconds, raw_label, smooth_label))
        while self.history and packet.seconds - self.history[0][0] > TIMELINE_SECONDS:
            self.history.popleft()
        self.log.append(
            (round(packet.seconds, 3), len(result.detections),
             detector.names[raw_label] if raw_label is not None else "",
             round(float(scores[raw_label]), 4) if raw_label is not None else "",
             detector.names[smooth_label] if smooth_label is not None else "",
             round(float(averaged[smooth_label]), 4) if smooth_label is not None else "",
             round(result.inference_ms, 2), round(latency_ms, 2))
        )

        if shown_at - self._panel_updated >= PANEL_REFRESH_SECONDS:
            self._panel_updated = shown_at
            self._update_panel(face, scores, averaged, raw_label, smooth_label, packet.seconds)
        if self.frames == 1:
            self.snapshot_button.configure(state="normal")

    def _update_panel(self, face, scores, averaged, raw_label, smooth_label, now: float) -> None:
        window = float(self.smoothing_seconds.get())
        self.dot.delete("all")
        if smooth_label is not None:
            self.dot.create_oval(px(2), px(2), px(16), px(16), fill=self.class_colors[smooth_label], outline="")
            self.emotion_label.configure(text=self.class_names[smooth_label])
            how = f"averaged over {window:.1f} s" if window > 0 else "this frame"
            self.emotion_note.configure(text=f"{averaged[smooth_label]:.0%} confidence, {how}")
        else:
            self.emotion_label.configure(text="No face" if face is None and averaged.max() < 0.05 else "Not sure")
            self.emotion_note.configure(text="No emotion is above the confidence threshold.")
        if raw_label is not None:
            self.frame_note.configure(text=f"This frame alone: {self.class_names[raw_label]} {scores[raw_label]:.0%}")
        else:
            self.frame_note.configure(text="This frame alone: no face found")

        self._show_bars(averaged)
        raw_row = [(t, self.class_colors[r] if r is not None else None) for t, r, _ in self.history]
        smooth_row = [(t, self.class_colors[s] if s is not None else None) for t, _, s in self.history]
        self.timeline.set_data([raw_row, smooth_row], now - TIMELINE_SECONDS, now, f"{TIMELINE_SECONDS} s ago", "now")

        if len(self.display_times) >= 2:
            fps = (len(self.display_times) - 1) / (self.display_times[-1] - self.display_times[0])
            self.tiles["fps"].set(f"{fps:.1f}")
        self.tiles["latency"].set(f"{np.median(self.latencies):.0f} ms")
        self.tiles["inference"].set(f"{np.median(self.inference_times):.0f} ms")
        self.tiles["frames"].set(f"{self.frames:,}")
        self.tiles["raw_changes"].set(str(self.raw_changes.changes))
        self.tiles["smooth_changes"].set(str(self.smooth_changes.changes))

    def _show_bars(self, values, text: str | None = None) -> None:
        self.bars.set_rows(
            [(self.class_names[i], float(values[i]), self.class_colors[i], text or f"{values[i]:.0%}")
             for i in rows_to_show(values)]
        )

    # ---------------------------------------------------------------- saving
    def save_snapshot(self) -> None:
        if self.last_image is None:
            return
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        path = config.OUTPUTS_DIR / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.png"
        self.last_image.save(path)
        self.app.set_status(f"Snapshot saved to {path}")

    def save_log(self) -> None:
        """One row per frame, plus a summary of the session as comment lines on top."""
        if not self.log:
            return
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        path = filedialog.asksaveasfilename(
            parent=self, title="Save session log", initialdir=config.OUTPUTS_DIR, defaultextension=".csv",
            initialfile=f"live_session_{datetime.now():%Y%m%d_%H%M%S}.csv", filetypes=[("CSV file", "*.csv")],
        )
        if not path:
            return
        latencies = [row[7] for row in self.log]
        with open(path, "w", newline="") as file:
            file.write(f"# model: {self.app.detector.path.name}\n")
            file.write(f"# confidence threshold: {self.settings['confidence']:.2f}\n")
            file.write(f"# averaging window (s): {self.smoothing_seconds.get():.1f}\n")
            file.write(f"# zoom: {self.zoom.get():.1f}\n")
            file.write(f"# frames: {len(self.log)}\n")
            file.write(f"# camera-to-screen latency ms: median {np.median(latencies):.1f}, "
                       f"95th percentile {np.percentile(latencies, 95):.1f}\n")
            file.write(f"# label changes: {self.raw_changes.changes} each frame, {self.smooth_changes.changes} averaged\n")
            writer = csv.writer(file)
            writer.writerow(["seconds", "faces", "frame_emotion", "frame_confidence", "averaged_emotion",
                             "averaged_confidence", "inference_ms", "camera_to_screen_ms"])
            writer.writerows(self.log)
        self.app.set_status(f"Session log saved to {path}")

    def shutdown(self) -> None:
        self.stop()
