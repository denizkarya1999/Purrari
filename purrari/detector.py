"""Load the YOLO26 emotion model and run it on one frame at a time."""

from __future__ import annotations

import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config


@dataclass(frozen=True)
class Detection:
    """One face found by the model."""

    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    class_id: int
    label: str
    confidence: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class FrameResult:
    """Everything the model said about one frame."""

    detections: list[Detection]  # faces at or above the confidence threshold
    candidates: list[Detection]  # every box the model returned (down to the candidate floor)
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0  # wall-clock time of the whole predict call
    image_size: tuple[int, int] = (0, 0)  # width, height

    @property
    def main_face(self) -> Detection | None:
        """The largest face: the person closest to the camera."""
        return max(self.detections, key=lambda d: d.area, default=None)

    def with_threshold(self, confidence: float, one_box_per_face: bool = True) -> "FrameResult":
        """The same frame judged with another confidence threshold (no new inference)."""
        detections = [d for d in self.candidates if d.confidence >= confidence]
        if one_box_per_face:
            detections = merge_same_face(detections)
        return FrameResult(
            detections, self.candidates, self.preprocess_ms, self.inference_ms, self.postprocess_ms,
            self.total_ms, self.image_size,
        )


@dataclass
class ModelInfo:
    """Facts about the loaded model, shown in the Training results tab."""

    path: Path
    file_size_mb: float
    format: str
    names: dict[int, str]
    device: str
    parameters: int | None = None
    trained_on: str | None = None  # date the checkpoint was written
    ultralytics_version: str | None = None
    train_args: dict = field(default_factory=dict)
    train_metrics: dict = field(default_factory=dict)
    train_results: dict | None = None  # results.csv stored inside the checkpoint


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in `a` with every box in `b`.

    Both arrays hold x1, y1, x2, y2 rows. Returns an array of shape (len(a), len(b)).
    """
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    left_top = np.maximum(a[:, None, :2], b[None, :, :2])
    right_bottom = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(right_bottom - left_top, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - overlap
    return overlap / np.maximum(union, 1e-9)


def merge_same_face(detections: list[Detection], iou: float = config.SAME_FACE_IOU) -> list[Detection]:
    """Keep one box per face: the most confident of every group of overlapping boxes.

    The model can return two boxes with different emotions on the same face.
    For display we keep only the stronger one.
    """
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(box_iou(np.array([det.box]), np.array([k.box]))[0, 0] < iou for k in kept):
            kept.append(det)
    return kept


def emotion_scores(face: Detection | None, candidates: list[Detection], n_classes: int) -> np.ndarray:
    """Highest confidence the model gave each emotion on one face.

    A detection model outputs one score per box, not one per class. To see how the
    model is torn between emotions, collect every box that overlaps the face and
    take the best confidence for each emotion.
    """
    scores = np.zeros(n_classes, dtype=float)
    if face is None:
        return scores
    for det in candidates:
        if box_iou(np.array([face.box]), np.array([det.box]))[0, 0] >= config.SAME_FACE_IOU:
            scores[det.class_id] = max(scores[det.class_id], det.confidence)
    return scores


def is_torchscript(path: Path) -> bool:
    """True when the file is a TorchScript export, whatever its extension says."""
    if path.suffix.lower() == ".torchscript":
        return True
    try:
        with zipfile.ZipFile(path) as archive:
            return any("/code/" in name for name in archive.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def find_default_weights() -> Path | None:
    """Pick the weights to load at start-up: an emotion model first, then any model."""
    if not config.MODELS_DIR.is_dir():
        return None
    files = sorted(p for p in config.MODELS_DIR.iterdir() if p.suffix.lower() in config.WEIGHT_SUFFIXES)
    emotion_files = [p for p in files if "emotion" in p.name.lower()]
    return (emotion_files or files or [None])[0]


def pick_device(choice: str = "auto") -> str:
    """Turn 'auto', 'gpu' or 'cpu' into a device string for PyTorch."""
    import torch

    if choice == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def device_label(device: str) -> str:
    """Readable device name for the status bar."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


class EmotionDetector:
    """Wraps an Ultralytics YOLO model. Safe to call from several threads."""

    def __init__(self, weights: str | Path, device: str = "auto"):
        from ultralytics import YOLO

        self.path = Path(weights)
        if not self.path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.path}")

        load_path = self.path
        self.format = "PyTorch"
        if is_torchscript(self.path):
            self.format = "TorchScript"
            if self.path.suffix.lower() != ".torchscript":
                # Ultralytics picks the loader from the extension, so give it the right one.
                cache = config.OUTPUTS_DIR / ".cache"
                cache.mkdir(parents=True, exist_ok=True)
                load_path = cache / (self.path.stem + ".torchscript")
                if load_path.is_symlink() or load_path.exists():
                    load_path.unlink()
                load_path.symlink_to(self.path.resolve())
        elif self.path.suffix.lower() == ".onnx":
            self.format = "ONNX"

        self.model = YOLO(str(load_path), task="detect")
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self.device = pick_device(device)
        self._lock = threading.Lock()  # one inference at a time (the GPU is shared by all tabs)

    @property
    def n_classes(self) -> int:
        return len(self.names)

    def warm_up(self) -> None:
        """Run one blank frame so the first real frame is not slow."""
        blank = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype=np.uint8)
        self.predict(blank)

    def predict(
        self,
        frame_bgr: np.ndarray,
        confidence: float = config.DEFAULT_CONFIDENCE,
        one_box_per_face: bool = True,
    ) -> FrameResult:
        """Find the faces in one BGR image and name their emotion."""
        floor = min(confidence, config.CANDIDATE_CONFIDENCE)
        start = time.perf_counter()
        with self._lock:
            result = self.model.predict(
                frame_bgr, conf=floor, imgsz=config.IMAGE_SIZE, device=self.device, verbose=False
            )[0]
        total_ms = (time.perf_counter() - start) * 1000

        boxes = result.boxes
        candidates = [
            Detection(
                box=tuple(float(v) for v in xyxy),
                class_id=int(cls),
                label=self.names.get(int(cls), str(int(cls))),
                confidence=float(conf),
            )
            for xyxy, cls, conf in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())
        ]
        height, width = frame_bgr.shape[:2]
        speed = result.speed or {}
        return FrameResult(
            detections=[],
            candidates=candidates,
            preprocess_ms=float(speed.get("preprocess") or 0.0),
            inference_ms=float(speed.get("inference") or 0.0),
            postprocess_ms=float(speed.get("postprocess") or 0.0),
            total_ms=total_ms,
            image_size=(width, height),
        ).with_threshold(confidence, one_box_per_face)

    def info(self) -> ModelInfo:
        """Collect what the checkpoint says about itself and its training run."""
        info = ModelInfo(
            path=self.path,
            file_size_mb=self.path.stat().st_size / 1e6,
            format=self.format,
            names=self.names,
            device=device_label(self.device),
        )
        checkpoint = getattr(self.model, "ckpt", None) or {}
        if isinstance(checkpoint, dict):
            info.trained_on = checkpoint.get("date")
            info.ultralytics_version = checkpoint.get("version")
            info.train_args = dict(checkpoint.get("train_args") or {})
            info.train_metrics = dict(checkpoint.get("train_metrics") or {})
            info.train_results = checkpoint.get("train_results") or None
        network = getattr(self.model, "model", None)
        if hasattr(network, "parameters"):
            info.parameters = sum(p.numel() for p in network.parameters())
        return info
