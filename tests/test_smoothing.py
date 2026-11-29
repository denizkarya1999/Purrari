"""Tests for the live smoothing and the emotion names and colors."""

import unittest

import numpy as np

from purrari.smoothing import ChangeCounter, EmotionSmoother, pick_label
from purrari.theme import color_for, display_name, emotion_key, is_emotion_model


class SmoothingTests(unittest.TestCase):
    def test_average_over_the_window(self):
        smoother = EmotionSmoother(n_classes=2, window_seconds=1.0)
        smoother.update(np.array([1.0, 0.0]), timestamp=0.0)
        mean = smoother.update(np.array([0.0, 1.0]), timestamp=0.5)
        np.testing.assert_allclose(mean, [0.5, 0.5])
        # at t=1.6 the frame from t=0.0 and t=0.5 are older than one second
        mean = smoother.update(np.array([0.0, 0.2]), timestamp=1.6)
        np.testing.assert_allclose(mean, [0.0, 0.2])

    def test_window_of_zero_returns_the_newest_frame(self):
        smoother = EmotionSmoother(n_classes=2, window_seconds=0.0)
        smoother.update(np.array([1.0, 0.0]), timestamp=0.0)
        np.testing.assert_allclose(smoother.update(np.array([0.0, 0.6]), timestamp=0.1), [0.0, 0.6])

    def test_one_odd_frame_does_not_flip_the_smoothed_label(self):
        smoother = EmotionSmoother(n_classes=2, window_seconds=1.0)
        raw, smooth = ChangeCounter(), ChangeCounter()
        for frame in range(30):
            scores = np.array([0.1, 0.8]) if frame == 15 else np.array([0.7, 0.1])  # one outlier frame
            raw.update(pick_label(scores, 0.25))
            smooth.update(pick_label(smoother.update(scores, frame / 30), 0.25))
        self.assertEqual(raw.changes, 2)  # there and back
        self.assertEqual(smooth.changes, 0)

    def test_pick_label_needs_enough_confidence(self):
        self.assertEqual(pick_label(np.array([0.1, 0.6]), 0.25), 1)
        self.assertIsNone(pick_label(np.array([0.1, 0.2]), 0.25))
        self.assertIsNone(pick_label(np.array([]), 0.25))

    def test_change_counter_ignores_frames_without_a_label(self):
        counter = ChangeCounter()
        for label in (0, None, 0, 1, None, 1, 0):
            counter.update(label)
        self.assertEqual(counter.changes, 2)


class TimelineTests(unittest.TestCase):
    def test_a_stretch_that_was_never_looked_at_stays_empty(self):
        from purrari.ui.widgets import Timeline

        samples = [(0.0, "a"), (0.1, "a"), (4.0, "a"), (30.0, "b"), (30.1, None), (30.2, "b")]
        self.assertEqual(Timeline._runs(samples, 50.0),
                         [(0.0, 1.1, "a"), (4.0, 5.0, "a"), (30.0, 30.1, "b"), (30.2, 31.2, "b")])


class ThemeTests(unittest.TestCase):
    def test_names_and_colors(self):
        self.assertEqual(emotion_key("Angry"), "anger")
        self.assertEqual(display_name("anger"), "Anger")
        self.assertEqual(color_for("Happy"), color_for("happiness"))
        self.assertTrue(is_emotion_model({0: "Happy", 1: "anger", 2: "Sad"}))
        self.assertFalse(is_emotion_model({0: "Finger"}))


if __name__ == "__main__":
    unittest.main()
