"""Background thread that reads frames from a camera or a video file and runs the model.

Tkinter must only be touched from the main thread, so this thread never updates the
window. It puts finished frames in a queue and the window picks them up.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .detector import EmotionDetector, FrameResult


@dataclass
class Packet:
    """One analysed frame, or a message ('error' / 'end') for the window."""

    kind: str = "frame"
    frame: np.ndarray | None = None
    result: FrameResult | None = None
    grabbed_at: float = 0.0  # time.perf_counter() when the frame was read
    index: int = 0  # frame number in the video
    seconds: float = 0.0  # position in the video, or time since the camera started
    message: str = ""


def zoom_in(frame: np.ndarray, zoom: float) -> np.ndarray:
    """Keep the middle of the frame: zoom 2 keeps half the width and half the height.

    The emotion model was trained on close-up faces. Zooming in lets it work when
    the person sits at a normal distance from the camera.
    """
    if zoom <= 1.01:
        return frame
    height, width = frame.shape[:2]
    new_height, new_width = max(16, int(height / zoom)), max(16, int(width / zoom))
    top, left = (height - new_height) // 2, (width - new_width) // 2
    return np.ascontiguousarray(frame[top:top + new_height, left:left + new_width])


class VideoWorker(threading.Thread):
    """Read frames, run the detector and hand the results to the window.

    live=True (camera): only the newest frame matters, older ones are dropped.
    live=False (video file): every frame is analysed, in order, no faster than the
    video's own frame rate.
    """

    def __init__(self, source: int | str, detector: EmotionDetector, settings: dict, live: bool):
        super().__init__(daemon=True)
        self.source = source
        self.detector = detector
        self.settings = settings  # plain dict the window keeps up to date: confidence, one_box, mirror, zoom
        self.live = live
        self.packets: queue.Queue[Packet] = queue.Queue(maxsize=1 if live else 2)
        self.frame_count = 0
        self.fps = 0.0
        self._stop = threading.Event()
        self._playing = threading.Event()
        self._playing.set()
        self._seek_to: int | None = None

    # --- controls, called from the window ---
    def stop(self) -> None:
        self._stop.set()
        self._playing.set()  # wake the thread if it is paused

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._playing.clear()
        else:
            self._playing.set()

    @property
    def paused(self) -> bool:
        return not self._playing.is_set()

    def seek(self, frame_index: int) -> None:
        self._seek_to = max(0, int(frame_index))

    # --- the thread itself ---
    def _send(self, packet: Packet) -> None:
        if self.live:
            try:  # drop the frame nobody looked at, keep the newest
                self.packets.get_nowait()
            except queue.Empty:
                pass
            self.packets.put(packet)
            return
        while not self._stop.is_set():
            try:
                self.packets.put(packet, timeout=0.1)
                return
            except queue.Full:
                continue

    def _open(self) -> cv2.VideoCapture:
        if isinstance(self.source, int) and sys.platform.startswith("linux"):
            capture = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        else:
            capture = cv2.VideoCapture(self.source)
        if self.live:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the camera from queueing old frames
        return capture

    def run(self) -> None:
        capture = self._open()
        if not capture.isOpened():
            name = f"camera {self.source}" if isinstance(self.source, int) else str(self.source)
            self.packets.put(Packet(kind="error", message=f"Could not open {name}."))
            return
        self.fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_count = 0 if self.live else int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_interval = 1.0 / self.fps if (not self.live and self.fps > 0) else 0.0
        started = time.perf_counter()
        index = 0
        try:
            while not self._stop.is_set():
                self._playing.wait()
                if self._stop.is_set():
                    break
                if self._seek_to is not None:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, self._seek_to)
                    index, self._seek_to = self._seek_to, None
                loop_started = time.perf_counter()
                ok, frame = capture.read()
                if not ok:
                    kind = "error" if self.live else "end"
                    self._send(Packet(kind=kind, message="The camera stopped sending frames." if self.live else ""))
                    break
                grabbed_at = time.perf_counter()
                if self.live and self.settings.get("mirror", True):
                    frame = cv2.flip(frame, 1)
                frame = zoom_in(frame, float(self.settings.get("zoom", 1.0)))
                result = self.detector.predict(
                    frame,
                    confidence=float(self.settings.get("confidence", 0.25)),
                    one_box_per_face=bool(self.settings.get("one_box", True)),
                )
                seconds = grabbed_at - started if self.live else (index / self.fps if self.fps > 0 else 0.0)
                self._send(Packet("frame", frame, result, grabbed_at, index, seconds))
                index += 1
                if frame_interval:  # do not play a file faster than it was recorded
                    time.sleep(max(0.0, frame_interval - (time.perf_counter() - loop_started)))
        except Exception as error:  # report instead of dying silently in the background
            self.packets.put(Packet(kind="error", message=f"{type(error).__name__}: {error}"))
        finally:
            capture.release()
