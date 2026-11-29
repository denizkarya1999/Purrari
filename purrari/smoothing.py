"""Steady the live emotion label by averaging over a short time window.

A single frame can flip between two emotions even when the face does not change.
Averaging the scores of the last second or so removes most of those jumps.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class EmotionSmoother:
    """Average the per-emotion scores of the main face over the last few seconds."""

    def __init__(self, n_classes: int, window_seconds: float = 1.0):
        self.n_classes = n_classes
        self.window_seconds = window_seconds
        self._history: deque[tuple[float, np.ndarray]] = deque()

    def reset(self) -> None:
        self._history.clear()

    def update(self, scores: np.ndarray, timestamp: float) -> np.ndarray:
        """Add the scores of a new frame and return the average over the window.

        `scores` holds one confidence per emotion (all zeros when no face is seen).
        With a window of 0 seconds the result is just the newest frame.
        """
        self._history.append((timestamp, np.asarray(scores, dtype=float)))
        while self._history and timestamp - self._history[0][0] > self.window_seconds:
            self._history.popleft()
        return np.mean([s for _, s in self._history], axis=0)


def pick_label(scores: np.ndarray, threshold: float) -> int | None:
    """Class id with the highest score, or None when the model is not sure enough."""
    if len(scores) == 0:
        return None
    best = int(np.argmax(scores))
    return best if scores[best] >= threshold else None


class ChangeCounter:
    """Count how often a label switches from one emotion to another.

    Used to compare the raw per-frame label with the smoothed one: fewer changes
    for the same video means a steadier output.
    """

    def __init__(self) -> None:
        self.changes = 0
        self._last: int | None = None

    def reset(self) -> None:
        self.changes = 0
        self._last = None

    def update(self, label: int | None) -> None:
        if label is None:  # no face or unsure: not counted as a change
            return
        if self._last is not None and label != self._last:
            self.changes += 1
        self._last = label
