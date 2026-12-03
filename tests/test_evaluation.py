"""Tests for the evaluation maths. Run with: python3 -m unittest discover tests"""

import csv
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from purrari.detector import Detection, box_iou, emotion_scores, merge_same_face
from purrari.evaluation import (
    CHOSEN,
    EvaluationResult,
    ImageRecord,
    add_to_matrix,
    compare_summaries,
    dataset_from_photos,
    difference_interval,
    evaluate,
    load_dataset,
    load_summary,
    map_classes,
    match_faces,
    photo_rows,
    photo_verdict,
    read_labels,
    save_report,
    save_test_set_comparison,
    score_image,
    score_whole_image,
    unknown_classes,
    unlabeled_images,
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

    def test_a_photo_is_listed_face_by_face(self):
        labels = [(0, (0, 0, 100, 100)), (1, (200, 0, 300, 100)), (2, (400, 0, 500, 100))]
        right, wrong, nowhere = (det((0, 0, 100, 100), 0, 0.9), det((200, 0, 300, 100), 3, 0.8),
                                 det((700, 700, 800, 800), 1, 0.6))
        faces, extra = score_image(labels, [right, wrong, nowhere], 0.45)
        self.assertEqual([face.detection for face in faces], [right, wrong, None])  # each face keeps its detection
        record = ImageRecord(Path("a.png"), faces, labels, [right, wrong, nowhere], extra, 5.0)
        self.assertEqual(photo_rows(record), [(right, 0, "correct"), (wrong, 1, "wrong emotion"), (None, 2, "missed"),
                                              (nowhere, None, "extra detection")])
        self.assertEqual(photo_verdict(record), "1 of 3 labeled faces correct. 1 with the wrong emotion. "
                                                "1 not detected. 1 detection matches no labeled face.")

        one = ImageRecord(Path("b.png"), faces[:1], labels[:1], [right], [], 5.0)
        self.assertEqual(photo_verdict(one), "The labeled face: correct.")
        empty = ImageRecord(Path("c.png"), [], [], [nowhere], [nowhere], 5.0)
        self.assertEqual(photo_verdict(empty), "This photo is labeled as having no face. "
                                               "1 detection matches no labeled face.")

    def test_a_photo_without_a_label_lists_its_detections_largest_first(self):
        small, large = det((0, 0, 10, 10), 6, 0.9), det((0, 0, 50, 50), 0, 0.4)
        record = ImageRecord(Path("a.png"), [], [], [small, large], [], 5.0, labeled=False)
        self.assertEqual(photo_rows(record), [(large, None, "no label"), (small, None, "no label")])
        self.assertIn("listed and not judged", photo_verdict(record))
        nothing = ImageRecord(Path("b.png"), [], [], [], [], 5.0, labeled=False)
        self.assertEqual((photo_rows(nothing), photo_verdict(nothing)),
                         ([], "No label for this photo. The model found no face in it."))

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


class FakeDetector:
    """Stands in for the model: the brightness of the test image decides what it 'detects'.

    Gray level 10 * k means emotion k with confidence 0.9; a black image means no detection.
    """

    names = {0: "Happy", 1: "Neutral", 2: "Sad", 3: "Surprise", 4: "anger", 5: "disgust", 6: "fear"}
    n_classes = 7
    path = Path("fake.pt")

    def warm_up(self):
        pass

    def predict(self, frame, confidence=0.25, one_box_per_face=False):
        from purrari.detector import FrameResult

        level = int(round(float(frame.mean())))
        detections = []
        if level > 0:
            height, width = frame.shape[:2]
            detections = [det((0, 0, width, height), level // 10 - 1, 0.9),
                          det((0, 0, width // 2, height // 2), 6, 0.3)]  # a weaker second box
        return FrameResult(detections=detections, candidates=detections, inference_ms=1.0, total_ms=2.0)


def write_gray(path: Path, level: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((32, 32, 3), level, dtype=np.uint8))


class FolderDatasetTests(unittest.TestCase):
    """Datasets with one folder per emotion, the usual shape of an independent test set."""

    def _make(self, root: Path) -> None:
        # angry: two right, one missed.  happy: one right, one called Sad.  contempt: unknown to the model.
        for name, levels in (("angry", [50, 50, 0]), ("happy", [10, 30]), ("contempt", [20])):
            for index, level in enumerate(levels):
                write_gray(root / "test" / name / f"{index}.png", level)
        write_gray(root / "train" / "happy" / "0.png", 10)
        write_gray(root / "train" / "angry" / "0.png", 50)

    def test_folders_are_read_as_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            self._make(Path(folder))
            dataset = load_dataset(folder)
            self.assertEqual(dataset.kind, "one folder per emotion")
            self.assertEqual(dataset.names, ["angry", "contempt", "happy"])
            self.assertEqual({split: len(images) for split, images in dataset.splits.items()}, {"test": 6, "train": 2})
            image = Path(folder) / "test" / "happy" / "0.png"
            self.assertEqual(dataset.names[dataset.image_labels[image]], "happy")
            # the split folder itself can be opened too
            self.assertEqual(len(load_dataset(Path(folder) / "test").splits["test"]), 6)

    def test_yolo_folders_are_not_mistaken_for_class_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "test"):
                write_gray(root / split / "images" / "a.png", 10)
                (root / split / "labels").mkdir(parents=True)
                (root / split / "labels" / "a.txt").write_text("0 0.5 0.5 1 1\n")
            self.assertEqual(load_dataset(root).kind, "YOLO boxes")

    def test_unknown_classes_are_an_error_unless_skipped(self):
        names = ["angry", "contempt", "happy"]
        with self.assertRaises(ValueError):
            map_classes(names, FakeDetector.names)
        self.assertEqual(map_classes(names, FakeDetector.names, skip_unknown=True), {0: 4, 2: 0})
        self.assertEqual(unknown_classes(names, FakeDetector.names), ["contempt"])

    def test_whole_image_scoring(self):
        faces, extra = score_whole_image(4, [det((0, 0, 5, 5), 6, 0.3), det((0, 0, 9, 9), 4, 0.9)])
        self.assertTrue(faces[0].correct)
        self.assertEqual((faces[0].confidence, extra), (0.9, []))
        self.assertIsNone(score_whole_image(4, [])[0][0].predicted_id)

    def test_further_detections_in_a_folder_photo_are_listed_as_not_counted(self):
        weak, best = det((0, 0, 5, 5), 6, 0.3), det((0, 0, 9, 9), 4, 0.9)
        faces, extra = score_whole_image(4, [weak, best])
        record = ImageRecord(Path("happy/a.png"), faces, [(4, (0, 0, 9, 9))], [weak, best], extra, 5.0, True)
        self.assertEqual(photo_rows(record), [(best, 4, "correct"), (weak, None, "not counted")])
        self.assertEqual(photo_verdict(record), "The labeled face: correct.")

    def test_evaluate_on_a_folder_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            self._make(Path(folder))
            dataset = load_dataset(folder)
            detector = FakeDetector()
            class_map = map_classes(dataset.names, detector.names, skip_unknown=True)
            result = evaluate(detector, dataset.splits["test"], class_map, image_labels=dataset.image_labels)
            self.assertEqual(len(result.records), 5)  # the contempt image is left out
            self.assertEqual(result.total_faces, 5)
            self.assertEqual(int(result.correct.sum()), 3)
            self.assertEqual((result.missed, result.wrong_emotion, result.extra_detections), (1, 1, 0))
            self.assertAlmostEqual(result.class_accuracy[4], 2 / 3)  # anger
            self.assertAlmostEqual(result.class_accuracy[0], 1 / 2)  # Happy
            self.assertTrue(result.settings["labels"].startswith("one emotion per image"))
            self.assertTrue(result.settings["one_box_per_face"])
            saved = save_report(result, Path(folder) / "report")
            summary = load_summary(saved)  # the folder is enough
            self.assertEqual(summary["faces"], 5)
            self.assertEqual(len(summary["per_emotion"]), 8)
            self.assertNotIn("NaN", (saved / "summary.json").read_text())


class ChosenPhotosTests(unittest.TestCase):
    """Photos chosen one by one: scored where a label can be found, only listed where not."""

    def test_photos_without_a_label_are_run_and_listed_but_count_in_no_number(self):
        with tempfile.TemporaryDirectory() as folder:
            trip = Path(folder) / "trip"
            write_gray(trip / "a.png", 10)
            write_gray(trip / "b.png", 0)
            (trip / "notes.txt").write_text("not a photo")
            dataset = dataset_from_photos([trip / "b.png", trip / "a.png", trip / "notes.txt", trip / "a.png"])
            images = dataset.splits[CHOSEN]
            self.assertEqual([image.name for image in images], ["a.png", "b.png"])  # once each, photos only
            self.assertEqual((dataset.root, dataset.names, dataset.image_labels, dataset.chosen),
                             (trip, None, None, True))
            unlabeled = unlabeled_images(dataset, images)
            self.assertEqual(unlabeled, set(images))

            detector = FakeDetector()
            result = evaluate(detector, images, map_classes(None, detector.names), unlabeled=unlabeled)
            self.assertEqual((len(result.records), result.unlabeled, result.total_faces), (2, 2, 0))
            self.assertEqual(int(result.matrix.sum()), 0)  # a detection in a photo without a label is no error
            self.assertEqual([(len(r.detections), r.labeled, r.has_error) for r in result.records],
                             [(2, False, False), (0, False, False)])
            self.assertTrue(all(det in result.records[0].candidates for det in result.records[0].detections))
            saved = save_report(result, Path(folder) / "report")
            with open(saved / "predictions.csv", newline="") as file:
                rows = [(row["image"], row["predicted_emotion"], row["outcome"]) for row in csv.DictReader(file)]
            self.assertEqual(rows, [("a.png", "0", "no label"), ("a.png", "6", "no label"),
                                    ("b.png", "", "no label, no face found")])
            self.assertEqual(load_summary(saved)["images_without_label"], 2)

    def test_label_files_are_used_for_the_photos_that_have_one(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_gray(root / "test" / "images" / "a.png", 10)  # the model will say Happy
            write_gray(root / "test" / "images" / "b.png", 50)
            (root / "test" / "labels").mkdir()
            (root / "test" / "labels" / "a.txt").write_text("1 0.5 0.5 1 1\n")  # class 1 of the dataset: Happy
            (root / "data.yaml").write_text("names: ['Angry', 'Happy']\n")
            dataset = dataset_from_photos([root / "test" / "images" / "a.png", root / "test" / "images" / "b.png"])
            images = dataset.splits[CHOSEN]
            self.assertEqual(dataset.names, ["Angry", "Happy"])  # from the data.yaml two folders above
            unlabeled = unlabeled_images(dataset, images)
            self.assertEqual([image.name for image in unlabeled], ["b.png"])

            detector = FakeDetector()
            result = evaluate(detector, images, map_classes(dataset.names, detector.names), unlabeled=unlabeled)
            self.assertEqual((len(result.records), result.unlabeled, result.total_faces), (2, 1, 1))
            self.assertEqual((int(result.correct.sum()), result.extra_detections), (1, 1))  # a.png alone is scored

    def test_a_folder_named_after_an_emotion_is_a_label(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_gray(root / "happy" / "1.png", 10)  # found, and right
            write_gray(root / "Angry" / "1.png", 0)  # not detected
            write_gray(root / "misc" / "1.png", 30)  # no label: "misc" is no emotion
            dataset = dataset_from_photos([root / "happy" / "1.png", root / "Angry" / "1.png", root / "misc" / "1.png"])
            images = dataset.splits[CHOSEN]
            self.assertEqual((dataset.root, dataset.names), (root, ["Angry", "happy"]))
            unlabeled = unlabeled_images(dataset, images)
            self.assertEqual(unlabeled, {root / "misc" / "1.png"})

            detector = FakeDetector()
            result = evaluate(detector, images, map_classes(dataset.names, detector.names),
                              image_labels=dataset.image_labels, unlabeled=unlabeled)
            self.assertEqual((len(result.records), result.unlabeled, result.total_faces), (3, 1, 2))
            self.assertEqual((int(result.correct.sum()), result.missed), (1, 1))

    def test_in_a_dataset_a_missing_label_file_means_no_face_unless_every_file_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("a.png", "b.png"):
                write_gray(root / "test" / "images" / name, 10)
                write_gray(root / "valid" / "images" / name, 10)
            (root / "test" / "labels").mkdir()
            (root / "test" / "labels" / "a.txt").write_text("0 0.5 0.5 1 1\n")
            dataset = load_dataset(root)
            self.assertEqual(unlabeled_images(dataset, dataset.splits["test"]), set())  # b.png: no face, as in Ultralytics
            self.assertEqual(unlabeled_images(dataset, dataset.splits["valid"]), set(dataset.splits["valid"]))

    def test_choosing_no_photo_is_refused(self):
        with self.assertRaises(ValueError):
            dataset_from_photos(["notes.txt"])


class TwoTestSetsTests(unittest.TestCase):
    def summary(self, counts: dict[str, tuple[int, int]]) -> dict:
        rows = [{"emotion": name, "faces": faces, "correct": correct} for name, (correct, faces) in counts.items()]
        total_correct, total = sum(c for c, _ in counts.values()), sum(f for _, f in counts.values())
        rows.append({"emotion": "All faces", "faces": total, "correct": total_correct})
        return {"overall_accuracy": total_correct / total, "faces": total, "per_emotion": rows}

    def test_difference_interval(self):
        difference, low, high = difference_interval(80, 100, 60, 100)
        self.assertAlmostEqual(difference, -0.2)
        self.assertLess(low, -0.2)
        self.assertLess(high, 0)  # 80% and 60% of 100 faces each really differ
        self.assertGreater(high, -0.2)
        same = difference_interval(50, 100, 50, 100)
        self.assertAlmostEqual(same[0], 0.0)
        self.assertLess(same[1], 0)
        self.assertGreater(same[2], 0)
        self.assertTrue(all(math.isnan(v) for v in difference_interval(1, 2, 0, 0)))

    def test_emotions_are_paired_by_name(self):
        first = self.summary({"Happy": (80, 100), "anger": (60, 100), "fear": (10, 20)})
        second = self.summary({"angry": (30, 100), "happy": (70, 100)})  # other spelling, other order, no fear
        rows = compare_summaries(first, second)
        self.assertEqual([row["emotion"] for row in rows], ["Happy", "anger", "All faces"])
        self.assertAlmostEqual(rows[0]["difference"], -0.10)
        self.assertAlmostEqual(rows[1]["difference"], -0.30)
        self.assertEqual((rows[2]["first_faces"], rows[2]["second_faces"]), (220, 200))

    def test_old_reports_without_per_emotion_numbers_still_load(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "summary.json").write_text('{"overall_accuracy": 0.5, "faces": 4}')
            with self.assertRaises(ValueError):
                load_summary(root / "summary.json")
            (root / "per_emotion.csv").write_text("emotion,faces,correct,accuracy\nHappy,4,2,0.5\nAll faces,4,2,0.5\n")
            summary = load_summary(root / "summary.json")
            self.assertEqual(summary["per_emotion"][0]["correct"], 2)
            (root / "other.json").write_text('{"hello": 1}')
            with self.assertRaises(ValueError):
                load_summary(root / "other.json")

    def test_comparison_file(self):
        first = {**self.summary({"Happy": (80, 100)}), "dataset": "/data/a", "split": "test"}
        second = {**self.summary({"Happy": (60, 100)}), "dataset": "/data/b", "split": "test"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "comparison.csv"
            save_test_set_comparison(compare_summaries(first, second), first, second, path)
            text = path.read_text()
            self.assertIn("# second: Independent test set, /data/b", text)
            self.assertIn("Happy,100,80,0.8,", text)


if __name__ == "__main__":
    unittest.main()
