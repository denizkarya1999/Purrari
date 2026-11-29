"""Tests for the live smoothing and the training-history reader."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from purrari.smoothing import ChangeCounter, EmotionSmoother, pick_label
from purrari.theme import color_for, display_name, emotion_key, is_emotion_model
from purrari.training_log import history_from_checkpoint, history_from_csv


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


class ThemeTests(unittest.TestCase):
    def test_names_and_colors(self):
        self.assertEqual(emotion_key("Angry"), "anger")
        self.assertEqual(display_name("anger"), "Anger")
        self.assertEqual(color_for("Happy"), color_for("happiness"))
        self.assertTrue(is_emotion_model({0: "Happy", 1: "anger", 2: "Sad"}))
        self.assertFalse(is_emotion_model({0: "Finger"}))


class TrainingHistoryTests(unittest.TestCase):
    TABLE = {
        "epoch": [1, 2, 3],
        "time": [10.0, 20.0, 30.0],
        "train/box_loss": [1.5, 1.2, 1.0],
        "val/box_loss": [1.6, 1.3, 1.4],
        "metrics/mAP50(B)": [0.3, 0.6, 0.5],
        "metrics/mAP50-95(B)": [0.2, 0.4, 0.3],
    }

    def test_history_from_checkpoint(self):
        history = history_from_checkpoint(self.TABLE, "model.pt")
        self.assertEqual(history.loss_names, ["box_loss"])
        self.assertEqual(history.best_epoch, 2)
        self.assertAlmostEqual(history.row(3)["val/box_loss"], 1.4)
        self.assertIsNone(history_from_checkpoint(None, "model.pt"))

    def test_history_from_csv_with_padded_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            keys = list(self.TABLE)
            lines = [",".join(f"  {k}" for k in keys)]  # old Ultralytics versions pad the column names
            lines += [",".join(str(self.TABLE[k][i]) for k in keys) for i in range(3)]
            path.write_text("\n".join(lines) + "\n")
            history = history_from_csv(path)
            self.assertEqual(history.best_epoch, 2)
            self.assertEqual(list(history.epochs), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
