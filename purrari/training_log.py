"""Read the training history (loss and accuracy per epoch).

Ultralytics writes one row per epoch to results.csv and also stores the same table
inside the weights file, so the curves can be shown from the .pt file alone.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Validation scores Ultralytics reports after every epoch (column name -> readable name).
METRIC_COLUMNS = {
    "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall",
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
}


@dataclass
class TrainingHistory:
    epochs: np.ndarray
    columns: dict[str, np.ndarray]  # column name -> one value per epoch
    source: str  # where the history came from

    @property
    def loss_names(self) -> list[str]:
        """Loss parts that have both a training and a validation curve, e.g. 'box_loss'."""
        names = [c.split("/", 1)[1] for c in self.columns if c.startswith("train/") and "loss" in c]
        return [n for n in names if f"val/{n}" in self.columns]

    @property
    def metric_names(self) -> list[str]:
        return [c for c in METRIC_COLUMNS if c in self.columns]

    @property
    def fitness(self) -> np.ndarray | None:
        """The score Ultralytics uses to pick best.pt: 0.1 x mAP50 + 0.9 x mAP50-95."""
        if "metrics/mAP50(B)" not in self.columns or "metrics/mAP50-95(B)" not in self.columns:
            return None
        return 0.1 * self.columns["metrics/mAP50(B)"] + 0.9 * self.columns["metrics/mAP50-95(B)"]

    @property
    def best_epoch(self) -> int | None:
        """Epoch whose weights were saved as best.pt."""
        fitness = self.fitness
        if fitness is None or len(fitness) == 0:
            return None
        return int(self.epochs[int(np.nanargmax(fitness))])

    def row(self, epoch: int) -> dict[str, float]:
        """All values of one epoch."""
        index = int(np.argmin(np.abs(self.epochs - epoch)))
        return {name: float(values[index]) for name, values in self.columns.items()}


def _build(table: dict[str, list], source: str) -> TrainingHistory | None:
    columns = {}
    for name, values in table.items():
        try:
            columns[str(name).strip()] = np.array([float(v) for v in values], dtype=float)
        except (TypeError, ValueError):
            continue  # skip text columns
    epochs = columns.pop("epoch", None)
    if epochs is None or len(epochs) == 0:
        return None
    columns.pop("time", None)
    return TrainingHistory(epochs=epochs, columns=columns, source=source)


def history_from_checkpoint(train_results: dict | None, source: str) -> TrainingHistory | None:
    """Training history stored inside a weights file (None when it has none)."""
    if not train_results:
        return None
    return _build(train_results, source)


def history_from_csv(path: str | Path) -> TrainingHistory | None:
    """Training history from an Ultralytics results.csv file."""
    path = Path(path)
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return None
    table = {key: [row[key] for row in rows] for key in rows[0] if key is not None}
    return _build(table, path.name)
