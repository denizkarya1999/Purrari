"""Tests for the evaluation maths. Run with: python3 -m unittest discover tests"""

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from purrari.detector import Detection, box_iou, emotion_scores, merge_same_face
from purrari.evaluation import (
    EvaluationResult,
    add_to_matrix,
    load_dataset,
    map_classes,
    match_faces,
    read_labels,
    score_image,
    wilson_interval,
)


def det(box, class_id, confidence):
    return Detection(box=tuple(box), class_id=class_id, label=str(class_id), confidence=confidence)


class BoxTests(unittest.TestCase):
    def test_iou_of_identical_and_separate_boxes(self):
        a = np.array([[0, 0, 10, 10]])
        self.assertAlmostEqual(box_iou(a, a)[0, 0], 1.0)
        self.assertAlmostEqual(box_iou(a, np.array([[20, 20, 30, 30]]))[0, 0], 0.0)
        # half-overlapping boxes: intersection 50, union 150
        self.assertAlmostEqual(box_iou(a, np.array([[5, 0, 15, 10]]))[0, 0], 1 / 3)

    def test_merge_keeps_the_most_confident_box_per_face(self):
        boxes = [det((0, 0, 100, 100), 0, 0.4), det((2, 2, 100, 100), 1, 0.7), det((300, 300, 400, 400), 2, 0.5)]
        kept = merge_same_face(boxes)
        self.assertEqual(sorted(d.class_id for d in kept), [1, 2])

    def test_emotion_scores_take_the_best_confidence_per_class(self):
        face = det((0, 0, 100, 100), 1, 0.7)
        candidates = [face, det((1, 1, 99, 99), 0, 0.2), det((0, 0, 100, 98), 0, 0.3), det((500, 500, 600, 600), 2, 0.9)]
        scores = emotion_scores(face, candidates, 3)
        np.testing.assert_allclose(scores, [0.3, 0.7, 0.0])


class MatchingTests(unittest.TestCase):
    def test_each_face_gets_at_most_one_detection(self):
        faces = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=float)
        detections = np.array([[0, 0, 90, 100], [5, 0, 100, 100], [600, 600, 700, 700]], dtype=float)
        matched = match_faces(faces, detections, 0.45)
        self.assertEqual(matched[0], 1)  # the detection that overlaps face 0 most
        self.assertEqual(matched[1], -1)  # face 1 was missed

    def test_score_image_counts_correct_wrong_missed_and_extra(self):
        labels = [(0, (0, 0, 100, 100)), (1, (200, 0, 300, 100)), (2, (400, 0, 500, 100))]
        detections = [
            det((0, 0, 100, 100), 0, 0.9),  # correct
            det((200, 0, 300, 100), 3, 0.8),  # wrong emotion
            det((700, 700, 800, 800), 1, 0.6),  # no face here
        ]
        faces, extra = score_image(labels, detections, 0.45)
        self.assertEqual([f.predicted_id for f in faces], [0, 3, None])
        self.assertEqual(len(extra), 1)

        matrix = np.zeros((5, 5), dtype=int)
        add_to_matrix(matrix, faces, extra)
        self.assertEqual(matrix[0, 0], 1)  # correct
        self.assertEqual(matrix[3, 1], 1)  # predicted 3, true 1
        self.assertEqual(matrix[4, 2], 1)  # missed
        self.assertEqual(matrix[1, 4], 1)  # extra detection

    def test_same_matrix_as_ultralytics(self):
        """Random boxes: our confusion matrix must equal the Ultralytics one."""
        try:
            import torch
            from ultralytics.utils.metrics import ConfusionMatrix
        except ImportError:
            self.skipTest("ultralytics is not installed")

        rng = np.random.default_rng(579)
        n_classes = 7
        names = {i: str(i) for i in range(n_classes)}
        for iou_threshold in (0.45, 0.5):
            theirs = ConfusionMatrix(names=names)
            ours = np.zeros((n_classes + 1, n_classes + 1), dtype=int)
            for _ in range(300):
                n_faces, n_dets = rng.integers(0, 4), rng.integers(0, 6)
                corners = rng.uniform(0, 500, size=(n_faces, 2))
                face_boxes = np.hstack([corners, corners + rng.uniform(60, 140, size=(n_faces, 2))])
                face_classes = rng.integers(0, n_classes, size=n_faces)
                # detections: jittered copies of faces, plus random boxes
                det_boxes, det_classes = [], []
                for _ in range(n_dets):
                    if n_faces and rng.random() < 0.75:
                        source = rng.integers(0, n_faces)
                        det_boxes.append(face_boxes[source] + rng.normal(0, 14, size=4))
                        same = rng.random() < 0.6
                        det_classes.append(face_classes[source] if same else rng.integers(0, n_classes))
                    else:
                        corner = rng.uniform(0, 500, size=2)
                        det_boxes.append(np.hstack([corner, corner + rng.uniform(60, 140, size=2)]))
                        det_classes.append(rng.integers(0, n_classes))
                det_boxes = np.array(det_boxes, dtype=float).reshape(-1, 4)
                det_conf = rng.uniform(0.3, 1.0, size=n_dets)

                labels = [(int(c), tuple(b)) for c, b in zip(face_classes, face_boxes)]
                detections = [det(b, int(c), float(p)) for b, c, p in zip(det_boxes, det_classes, det_conf)]
                faces, extra = score_image(labels, detections, iou_threshold)
                add_to_matrix(ours, faces, extra)

                theirs.process_batch(
                    {
                        "cls": torch.tensor(np.array(det_classes, dtype=float)),
                        "conf": torch.tensor(det_conf),
                        "bboxes": torch.tensor(det_boxes),
                    },
                    {"cls": torch.tensor(face_classes.astype(float)), "bboxes": torch.tensor(face_boxes.reshape(-1, 4))},
                    conf=0.25,
                    iou_thres=iou_threshold,
                )
            np.testing.assert_array_equal(ours, np.asarray(theirs.matrix).astype(int))
            self.assertGreater(ours.sum(), 500)  # the test really exercised the matcher


class StatisticsTests(unittest.TestCase):
    def test_wilson_interval(self):
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)
        low, high = wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.2)  # zero hits in ten tries does not prove 0%
        self.assertTrue(all(math.isnan(v) for v in wilson_interval(0, 0)))

    def test_result_metrics(self):
        # 2 emotions. Columns are the true emotion: A has 10 faces, B has 5.
        matrix = np.array(
            [
                [8, 1, 2],  # predicted A: 8 right, 1 really B, 2 with no face
                [1, 3, 0],  # predicted B: 1 really A, 3 right
                [1, 1, 0],  # not detected: 1 A face, 1 B face
            ]
        )
        result = EvaluationResult(names=["A", "B"], matrix=matrix, records=[])
        self.assertEqual(result.total_faces, 15)
        self.assertAlmostEqual(result.overall_accuracy, 11 / 15)
        np.testing.assert_allclose(result.class_accuracy, [0.8, 0.6])
        self.assertAlmostEqual(result.mean_class_accuracy, 0.7)
        self.assertEqual(result.missed, 2)
        self.assertEqual(result.wrong_emotion, 2)
        self.assertEqual(result.extra_detections, 2)
        np.testing.assert_allclose(result.precision, [8 / 11, 3 / 4])
        self.assertAlmostEqual(result.majority_baseline, 10 / 15)
        self.assertAlmostEqual(result.chance_baseline, 0.5)
        rows = result.class_rows()
        self.assertEqual(rows[-1]["emotion"], "All faces")
        self.assertEqual(rows[-1]["correct"], 11)


class DatasetTests(unittest.TestCase):
    def _make_dataset(self, root: Path) -> None:
        for split in ("test", "valid"):
            (root / split / "images").mkdir(parents=True)
            (root / split / "labels").mkdir(parents=True)
        cv2.imwrite(str(root / "test" / "images" / "a.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))
        cv2.imwrite(str(root / "valid" / "images" / "b.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))
        (root / "test" / "labels" / "a.txt").write_text("1 0.5 0.5 0.5 0.4\n0 0.1 0.1 0.3 0.1 0.3 0.5 0.1 0.5\n")
        # Roboflow writes split paths one level too high ("../test/images")
        (root / "data.yaml").write_text(
            "train: ../train/images\nval: ../valid/images\ntest: ../test/images\nnc: 2\nnames: ['Angry', 'Happy']\n"
        )

    def test_load_dataset_from_yaml_and_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._make_dataset(root)
            for source in (root / "data.yaml", root):
                dataset = load_dataset(source)
                self.assertEqual(dataset.names, ["Angry", "Happy"])
                self.assertEqual(sorted(dataset.splits), ["test", "valid"])
                self.assertEqual(dataset.splits["test"][0].name, "a.jpg")

    def test_read_labels_boxes_and_polygons(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._make_dataset(root)
            labels = read_labels(root / "test" / "images" / "a.jpg", width=200, height=100)
            self.assertEqual(labels[0][0], 1)
            np.testing.assert_allclose(labels[0][1], (50, 30, 150, 70))  # centre box in pixels
            self.assertEqual(labels[1][0], 0)
            np.testing.assert_allclose(labels[1][1], (20, 10, 60, 50))  # box around the polygon
            self.assertEqual(read_labels(root / "valid" / "images" / "b.jpg", 200, 100), [])

    def test_map_classes_by_name(self):
        model_names = {0: "Happy", 1: "anger"}
        self.assertEqual(map_classes(["Angry", "Happy"], model_names), {0: 1, 1: 0})
        self.assertEqual(map_classes(None, model_names), {0: 0, 1: 1})
        with self.assertRaises(ValueError):
            map_classes(["Finger"], model_names)


if __name__ == "__main__":
    unittest.main()
