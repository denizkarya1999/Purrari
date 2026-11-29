"""Measure the model on a labeled test set.

The rule is the one from the project milestone and the training notebook:
a labeled face counts as correct only when one detection matches it (their boxes
overlap enough) and that detection has the right emotion. A missed face and a
wrong emotion are both errors.

The matching follows the Ultralytics confusion matrix step by step, so the
numbers here can be compared directly with `model.val()` in the notebook.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from . import config
from .detector import Detection, EmotionDetector, box_iou
from .theme import emotion_key

# ----------------------------------------------------------------------------
# Dataset loading (YOLO format: one .txt label file per image)
# ----------------------------------------------------------------------------


@dataclass
class Dataset:
    root: Path
    splits: dict[str, list[Path]]  # split name -> image files
    names: list[str] | None = None  # class names from data.yaml (None when unknown)


def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in config.IMAGE_SUFFIXES)


def _find_split_folder(base: Path, entry: str) -> Path | None:
    """Resolve a split path from data.yaml. Roboflow writes paths like '../test/images'."""
    candidates = [base / entry, base / entry.replace("../", "", 1)]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return None


def load_dataset(path: str | Path) -> Dataset:
    """Open a dataset from its data.yaml file or from a folder.

    Accepted folders: one with `test/`, `valid/` or `train/` inside (each holding
    `images/` and `labels/`), one with `images/` and `labels/`, or a plain folder
    of images with their .txt files next to them.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    names: list[str] | None = None
    splits: dict[str, list[Path]] = {}

    if path.is_file():
        data = yaml.safe_load(path.read_text()) or {}
        root = path.parent
        base = root / str(data["path"]) if data.get("path") else root
        raw_names = data.get("names")
        if isinstance(raw_names, dict):
            names = [str(raw_names[k]) for k in sorted(raw_names)]
        elif isinstance(raw_names, list):
            names = [str(n) for n in raw_names]
        for key, split in (("test", "test"), ("val", "valid"), ("train", "train")):
            entry = data.get(key)
            folder = _find_split_folder(base, str(entry)) if isinstance(entry, str) else None
            if folder is None and (root / split / "images").is_dir():
                folder = root / split / "images"
            if folder is not None:
                images = _list_images(folder)
                if images:
                    splits[split] = images
    else:
        root = path
        yaml_file = root / "data.yaml"
        if yaml_file.is_file():
            return load_dataset(yaml_file)
        for split in ("test", "valid", "val", "train"):
            folder = root / split / "images"
            if folder.is_dir() and _list_images(folder):
                splits["valid" if split == "val" else split] = _list_images(folder)
        if not splits:
            folder = root / "images" if (root / "images").is_dir() else root
            images = _list_images(folder)
            if images:
                splits[root.name] = images

    if not splits:
        raise ValueError(f"No images found in {path}")
    return Dataset(root=root, splits=splits, names=names)


def label_file_for(image: Path) -> Path:
    """labels/x.txt for images/x.jpg, or x.txt next to the image."""
    if image.parent.name == "images":
        return image.parent.parent / "labels" / (image.stem + ".txt")
    return image.with_suffix(".txt")


def read_labels(image: Path, width: int, height: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Read the labeled faces of one image as (class id, pixel box) pairs."""
    label_file = label_file_for(image)
    if not label_file.is_file():
        return []
    faces = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        values = [float(v) for v in parts[1:]]
        if len(values) == 4:  # box: centre x, centre y, width, height (0 to 1)
            cx, cy, w, h = values
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:  # polygon: x y x y ... -> the box around it
            xs, ys = values[0::2], values[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        faces.append((class_id, (x1 * width, y1 * height, x2 * width, y2 * height)))
    return faces


def map_classes(dataset_names: list[str] | None, model_names: dict[int, str]) -> dict[int, int]:
    """Translate dataset class ids to model class ids by comparing the names.

    'Angry' in a dataset and 'anger' in the model are the same emotion. Without
    dataset names the ids are assumed to be the same as the model's.
    """
    if not dataset_names:
        return {i: i for i in model_names}
    model_ids = {emotion_key(name): class_id for class_id, name in model_names.items()}
    mapping, missing = {}, []
    for dataset_id, name in enumerate(dataset_names):
        if emotion_key(name) in model_ids:
            mapping[dataset_id] = model_ids[emotion_key(name)]
        else:
            missing.append(name)
    if missing:
        raise ValueError(
            "The dataset has classes the model does not know: "
            + ", ".join(missing)
            + ". Model classes: "
            + ", ".join(model_names.values())
        )
    return mapping


# ----------------------------------------------------------------------------
# Matching detections to labeled faces
# ----------------------------------------------------------------------------


def match_faces(gt_boxes: np.ndarray, pred_boxes: np.ndarray, iou_threshold: float) -> np.ndarray:
    """For every labeled face return the index of its detection, or -1 if missed.

    Same steps as Ultralytics `ConfusionMatrix.process_batch`:
    1. list every (face, detection) pair whose boxes overlap more than the threshold,
    2. each detection keeps only the face it overlaps most,
    3. each face keeps only the detection that overlaps it most.
    So one detection can explain at most one face, and one face gets at most one detection.
    """
    n_faces = len(gt_boxes)
    matched = np.full(n_faces, -1, dtype=int)
    if n_faces == 0 or len(pred_boxes) == 0:
        return matched

    iou = box_iou(gt_boxes, pred_boxes)
    face_idx, det_idx = np.nonzero(iou > iou_threshold)
    if len(face_idx) == 0:
        return matched

    pairs = np.stack([face_idx, det_idx, iou[face_idx, det_idx]], axis=1)
    if len(pairs) > 1:
        pairs = pairs[pairs[:, 2].argsort()[::-1]]  # best overlap first
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]  # one face per detection
        pairs = pairs[pairs[:, 2].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]  # one detection per face
    matched[pairs[:, 0].astype(int)] = pairs[:, 1].astype(int)
    return matched


def score_image(
    labels: list[tuple[int, tuple[float, float, float, float]]],
    detections: list[Detection],
    iou_threshold: float,
) -> tuple[list["FaceOutcome"], list[Detection]]:
    """Compare the detections of one image with its labeled faces.

    Returns what happened to every labeled face, and the detections left over
    (those that match no labeled face).
    """
    gt_boxes = np.array([box for _, box in labels], dtype=float).reshape(-1, 4)
    pred_boxes = np.array([d.box for d in detections], dtype=float).reshape(-1, 4)
    matched = match_faces(gt_boxes, pred_boxes, iou_threshold)
    overlaps = box_iou(gt_boxes, pred_boxes) if len(labels) and len(detections) else None

    faces = []
    for face_index, (true_id, _) in enumerate(labels):
        det_index = int(matched[face_index])
        if det_index >= 0:
            det = detections[det_index]
            faces.append(FaceOutcome(true_id, det.class_id, det.confidence, float(overlaps[face_index, det_index])))
        else:
            faces.append(FaceOutcome(true_id, None))
    used = set(matched[matched >= 0].tolist())
    extra = [d for i, d in enumerate(detections) if i not in used]
    return faces, extra


def add_to_matrix(matrix: np.ndarray, faces: list["FaceOutcome"], extra: list[Detection]) -> None:
    """Count one image in the confusion matrix (rows = predicted, columns = true).

    The last row holds missed faces, the last column detections without a face.
    """
    background = matrix.shape[0] - 1
    for face in faces:
        row = background if face.predicted_id is None else face.predicted_id
        matrix[row, face.true_id] += 1
    for det in extra:
        matrix[det.class_id, background] += 1



# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of an accuracy (Wilson score interval).

    Accuracy on a test set is an estimate: with other test images it would come out
    a little different. The interval says how far the true accuracy can plausibly be
    from the measured one. Wilson stays inside 0 to 1 and works for small classes.
    """
    if total == 0:
        return (float("nan"), float("nan"))
    p = correct / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def _safe_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.maximum(b, 1e-12), np.nan)


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------


@dataclass
class FaceOutcome:
    """What happened to one labeled face."""

    true_id: int
    predicted_id: int | None  # None = the face was not detected
    confidence: float = 0.0
    iou: float = 0.0

    @property
    def correct(self) -> bool:
        return self.predicted_id == self.true_id


@dataclass
class ImageRecord:
    path: Path
    faces: list[FaceOutcome]
    labels: list[tuple[int, tuple[float, float, float, float]]]  # true (class id, box)
    detections: list[Detection]
    extra: list[Detection]  # detections that match no labeled face
    latency_ms: float

    @property
    def has_error(self) -> bool:
        return bool(self.extra) or any(not face.correct for face in self.faces)


@dataclass
class EvaluationResult:
    names: list[str]  # model class names, in class-id order
    matrix: np.ndarray  # rows = predicted, columns = true, last row/column = background
    records: list[ImageRecord]
    settings: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def faces(self) -> np.ndarray:
        """Labeled faces per emotion."""
        return self.matrix[:, : self.n].sum(axis=0)

    @property
    def correct(self) -> np.ndarray:
        """Faces found with the right emotion, per emotion."""
        return self.matrix.diagonal()[: self.n]

    @property
    def class_accuracy(self) -> np.ndarray:
        return _safe_divide(self.correct, self.faces)

    @property
    def total_faces(self) -> int:
        return int(self.faces.sum())

    @property
    def overall_accuracy(self) -> float:
        return float(self.correct.sum() / self.total_faces) if self.total_faces else float("nan")

    @property
    def mean_class_accuracy(self) -> float:
        """Every emotion counts the same, however many faces it has."""
        values = self.class_accuracy
        return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")

    @property
    def missed(self) -> int:
        """Labeled faces with no detection at all."""
        return int(self.matrix[self.n, : self.n].sum())

    @property
    def wrong_emotion(self) -> int:
        """Faces that were detected but given the wrong emotion."""
        return self.total_faces - int(self.correct.sum()) - self.missed

    @property
    def extra_detections(self) -> int:
        """Detections where no face is labeled."""
        return int(self.matrix[: self.n, self.n].sum())

    @property
    def precision(self) -> np.ndarray:
        """Of all detections given an emotion, the share that was right."""
        return _safe_divide(self.correct, self.matrix[: self.n, :].sum(axis=1))

    @property
    def f1(self) -> np.ndarray:
        precision, recall = self.precision, self.class_accuracy
        return _safe_divide(2 * precision * recall, precision + recall)

    @property
    def majority_baseline(self) -> float:
        """Accuracy of always answering the most common emotion."""
        return float(self.faces.max() / self.total_faces) if self.total_faces else float("nan")

    @property
    def chance_baseline(self) -> float:
        """Accuracy of guessing an emotion at random."""
        return 1 / self.n

    def latency_summary(self) -> dict[str, float]:
        values = np.array([r.latency_ms for r in self.records], dtype=float)
        if len(values) == 0:
            return {}
        return {
            "mean_ms": float(values.mean()),
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "images_per_second": float(1000 / values.mean()) if values.mean() > 0 else float("nan"),
        }

    def class_rows(self) -> list[dict]:
        """One table row per emotion, plus one for all faces together."""
        rows = []
        for i, name in enumerate(self.names):
            faces, correct = int(self.faces[i]), int(self.correct[i])
            low, high = wilson_interval(correct, faces)
            rows.append(
                {
                    "emotion": name,
                    "faces": faces,
                    "correct": correct,
                    "accuracy": float(self.class_accuracy[i]),
                    "ci_low": low,
                    "ci_high": high,
                    "precision": float(self.precision[i]),
                    "f1": float(self.f1[i]),
                }
            )
        low, high = wilson_interval(int(self.correct.sum()), self.total_faces)
        rows.append(
            {
                "emotion": "All faces",
                "faces": self.total_faces,
                "correct": int(self.correct.sum()),
                "accuracy": self.overall_accuracy,
                "ci_low": low,
                "ci_high": high,
                "precision": float("nan"),
                "f1": float("nan"),
            }
        )
        return rows

    def summary(self) -> dict:
        low, high = wilson_interval(int(self.correct.sum()), self.total_faces)
        return {
            **self.settings,
            "images": len(self.records),
            "faces": self.total_faces,
            "correct": int(self.correct.sum()),
            "overall_accuracy": self.overall_accuracy,
            "overall_accuracy_ci95": [low, high],
            "mean_class_accuracy": self.mean_class_accuracy,
            "wrong_emotion": self.wrong_emotion,
            "missed_faces": self.missed,
            "extra_detections": self.extra_detections,
            "majority_baseline": self.majority_baseline,
            "chance_baseline": self.chance_baseline,
            "latency": self.latency_summary(),
        }


# ----------------------------------------------------------------------------
# Running the evaluation
# ----------------------------------------------------------------------------


def evaluate(
    detector: EmotionDetector,
    images: list[Path],
    class_map: dict[int, int],
    confidence: float = config.DEFAULT_CONFIDENCE,
    iou_threshold: float = config.DEFAULT_MATCH_IOU,
    on_progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    settings: dict | None = None,
) -> EvaluationResult:
    """Run the model on every image and compare its detections with the labels."""
    n = detector.n_classes
    names = [detector.names[i] for i in range(n)]
    matrix = np.zeros((n + 1, n + 1), dtype=int)
    records: list[ImageRecord] = []

    detector.warm_up()  # keep the slow first run out of the latency numbers
    started = time.perf_counter()
    for index, path in enumerate(images):
        if should_stop and should_stop():
            break
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        labels = [(class_map[c], box) for c, box in read_labels(path, width, height) if c in class_map]

        # Raw model output above the threshold, exactly what the notebook's val() scored.
        result = detector.predict(frame, confidence=confidence, one_box_per_face=False)
        detections = [d for d in result.detections if d.confidence > confidence]

        faces, extra = score_image(labels, detections, iou_threshold)
        add_to_matrix(matrix, faces, extra)

        records.append(ImageRecord(path, faces, labels, detections, extra, result.total_ms))
        if on_progress:
            on_progress(index + 1, len(images))

    info = dict(settings or {})
    info.update(
        {
            "model": detector.path.name,
            "confidence_threshold": confidence,
            "match_iou": iou_threshold,
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
    )
    return EvaluationResult(names=names, matrix=matrix, records=records, settings=info)


# ----------------------------------------------------------------------------
# Saving a report
# ----------------------------------------------------------------------------


def save_report(result: EvaluationResult, folder: Path) -> Path:
    """Write the numbers behind every figure as CSV and JSON files."""
    folder.mkdir(parents=True, exist_ok=True)

    (folder / "summary.json").write_text(json.dumps(result.summary(), indent=2, default=str))

    with open(folder / "per_emotion.csv", "w", newline="") as file:
        rows = result.class_rows()
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    labels = result.names + ["background"]
    with open(folder / "confusion_matrix.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["predicted \\ true"] + labels)
        for label, row in zip(labels, result.matrix.tolist()):
            writer.writerow([label] + row)

    with open(folder / "predictions.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "true_emotion", "predicted_emotion", "confidence", "iou", "outcome", "latency_ms"])
        for record in result.records:
            for face in record.faces:
                predicted = result.names[face.predicted_id] if face.predicted_id is not None else ""
                outcome = "correct" if face.correct else ("missed" if face.predicted_id is None else "wrong emotion")
                writer.writerow(
                    [
                        record.path.name,
                        result.names[face.true_id],
                        predicted,
                        f"{face.confidence:.4f}" if predicted else "",
                        f"{face.iou:.4f}" if predicted else "",
                        outcome,
                        f"{record.latency_ms:.2f}",
                    ]
                )
            for det in record.extra:
                writer.writerow(
                    [record.path.name, "", det.label, f"{det.confidence:.4f}", "", "extra detection", f"{record.latency_ms:.2f}"]
                )
    return folder
