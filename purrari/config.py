"""Paths and default settings shared by the whole application."""

from pathlib import Path

APP_NAME = "Purrari Face-Based Emotion Detection"
VERSION = "1.0"
# The About tab shows these lines as they stand.
ABOUT_LINES = (
    f"Version {VERSION}",
    "Developed for CIS 579 - Artificial Intelligence",
    "Developer: Deniz K. Acikbas",
    "Release Date: November 29th 2026",
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"    # put the trained weights here
OUTPUTS_DIR = ROOT / "outputs"  # snapshots, session logs and evaluation reports
ASSETS_DIR = ROOT / "assets"
PLANNER_SETTINGS_FILE = ROOT / "planner_settings.json"  # written by "Save as my defaults"

WEIGHT_SUFFIXES = (".pt", ".torchscript", ".onnx")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm")

# A face is shown (and counted) only when the model is at least this confident.
# 0.25 is the threshold of the Ultralytics confusion matrix. On the validation
# split, thresholds from 0.10 to 0.30 scored the same within noise, so it was kept.
DEFAULT_CONFIDENCE = 0.25

# Weaker detections are still collected down to this floor. They are never drawn;
# they only fill the "confidence per emotion" bars for the main face.
CANDIDATE_CONFIDENCE = 0.05

# A detection belongs to a labeled face when their boxes overlap more than this.
# 0.45 is what the Ultralytics confusion matrix uses. The numbers still differ
# from the notebook's model.val(), which scores other detections: see evaluation.py.
DEFAULT_MATCH_IOU = 0.45

# Boxes that overlap more than this are treated as the same face: only the most
# confident one is shown, and only that one is scored in an evaluation.
SAME_FACE_IOU = 0.5

# Live view: average the emotion scores over this many seconds.
DEFAULT_SMOOTHING_SECONDS = 1.0

# Coach tab: the recommended action is taken as done every this many seconds.
DEFAULT_STEP_SECONDS = 3.0

# The model was trained on 640 px images. Padding the input, as model.val() does,
# gave no gain beyond noise on the validation split.
IMAGE_SIZE = 640

# On a 64-bit ARM computer without a GPU, such as a Raspberry Pi, ordinary .pt weights are
# exported once to ONNX and run with ONNX Runtime, which is much faster there than PyTorch
# (the README has the measurements). The export keeps the input shape free, so the model
# sees the same pixels either way. Set this to False to stay with PyTorch.
ARM_CPU_EXPORT = True
