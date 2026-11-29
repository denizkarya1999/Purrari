"""Charts for the Evaluation and Training results tabs (drawn with matplotlib).

Every function draws onto a Figure it is given, so the same code serves the
window and the saved PNG files.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import theme
from .evaluation import EvaluationResult
from .training_log import METRIC_COLUMNS, TrainingHistory

MAX_CHART_CLASSES = 12  # the emotion model has 7; more than this cannot be read in a chart

_BLUES = LinearSegmentedColormap.from_list("purrari_blues", theme.BLUE_RAMP)
_METRIC_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed order, one per score


def _message(figure: Figure, text: str) -> None:
    """Empty state: a short hint in the middle of the figure."""
    figure.clear()
    figure.text(0.5, 0.5, text, ha="center", va="center", color=theme.MUTED, fontsize=10.5)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


def draw_confusion_matrix(figure: Figure, result: EvaluationResult | None) -> None:
    """Counts of (predicted emotion, true emotion) pairs.

    Rows are what the model said, columns are the labels, as in the training
    notebook. The color shows the share of each true emotion (each column adds
    up to 100%), so emotions with different numbers of faces can be compared.
    """
    if result is None or result.total_faces == 0:
        _message(figure, "Run an evaluation to see the confusion matrix.")
        return
    if result.n > MAX_CHART_CLASSES:
        _message(figure, f"This model has {result.n} classes, too many for a readable matrix.\n"
                         "“Save report…” writes the full matrix to confusion_matrix.csv.")
        return
    figure.clear()
    axes = figure.add_subplot(111)
    n = result.n
    matrix = result.matrix
    names = [theme.display_name(name) for name in result.names]

    column_totals = matrix.sum(axis=0)
    share = matrix / np.maximum(column_totals, 1)
    colored = np.ma.masked_where(matrix == 0, share)  # empty cells stay white
    mesh = axes.pcolormesh(
        np.arange(n + 2), np.arange(n + 2), colored, cmap=_BLUES, vmin=0, vmax=1, edgecolors=theme.CARD, linewidth=2
    )
    for row in range(n + 1):
        for column in range(n + 1):
            if row == n and column == n:
                continue  # "no face, not detected" cannot be counted
            count = int(matrix[row, column])
            if count == 0:
                color = theme.AXIS
            else:
                color = "#ffffff" if share[row, column] > 0.45 else theme.INK
            weight = "bold" if row == column else "normal"
            axes.text(column + 0.5, row + 0.5, str(count), ha="center", va="center", color=color,
                      fontsize=9.5, fontweight=weight)

    axes.set_xticks(np.arange(n + 1) + 0.5, names + ["No face"], rotation=35, ha="right", rotation_mode="anchor")
    axes.set_yticks(np.arange(n + 1) + 0.5, names + ["Not detected"])
    axes.tick_params(length=0, labelcolor=theme.INK_2)
    axes.set_xlabel("True emotion")
    axes.set_ylabel("Predicted emotion")
    axes.set_title("Confusion matrix")
    axes.invert_yaxis()
    axes.set_aspect("equal")
    axes.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)

    bar = figure.colorbar(mesh, ax=axes, fraction=0.035, pad=0.03, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.set_label("Share of the true emotion's faces", color=theme.INK_2, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)


def confusion_cell_text(result: EvaluationResult, x: float, y: float) -> str:
    """Sentence describing the matrix cell under the mouse pointer."""
    n = result.n
    column, row = int(x), int(y)
    if not (0 <= column <= n and 0 <= row <= n) or (row == n and column == n):
        return ""
    count = int(result.matrix[row, column])
    names = [theme.display_name(name) for name in result.names]
    if column == n:
        return f"{count} detections labeled {names[row]} where no face is labeled."
    total = int(result.matrix[:, column].sum())
    share = f"{count / total:.1%}" if total else "0%"
    if row == n:
        return f"{count} of {total} {names[column]} faces were not detected ({share})."
    verdict = "correct" if row == column else "wrong emotion"
    return f"{count} of {total} {names[column]} faces were predicted as {names[row]} ({share}, {verdict})."


def draw_class_accuracy(figure: Figure, result: EvaluationResult | None) -> None:
    """Accuracy per emotion as a dot with its 95% confidence interval.

    The dashed line is the baseline: the accuracy of always answering the most
    common emotion. An interval that stays right of the line means the model is
    reliably better than that baseline for this emotion.
    """
    if result is None or result.total_faces == 0:
        _message(figure, "Run an evaluation to see the accuracy per emotion.")
        return
    if result.n > MAX_CHART_CLASSES:
        _message(figure, f"This model has {result.n} classes, too many for a readable chart.\n"
                         "The “Per-emotion table” tab lists every class.")
        return
    figure.clear()
    axes = figure.add_subplot(111)
    rows = result.class_rows()
    positions = list(range(len(rows) - 1)) + [len(rows) - 0.5]  # a gap before "All faces"

    for position, row in zip(positions, rows):
        if not np.isfinite(row["accuracy"]):
            continue
        overall = row["emotion"] == "All faces"
        dot, bar = (theme.INK, theme.INK_2) if overall else (theme.ACCENT, theme.ACCENT_LIGHT)
        axes.plot([row["ci_low"], row["ci_high"]], [position, position], color=bar, linewidth=2.5, zorder=2)
        axes.plot(row["accuracy"], position, "o", markersize=9.5, color=dot, markeredgecolor=theme.CARD,
                  markeredgewidth=2, zorder=3)
        axes.text(1.03, position, f"{row['accuracy']:.1%}", transform=axes.get_yaxis_transform(), va="center",
                  ha="left", color=theme.INK, fontsize=9.5, fontweight="bold" if overall else "normal")
        axes.text(1.2, position, f"{row['ci_low']:.0%} to {row['ci_high']:.0%}", transform=axes.get_yaxis_transform(),
                  va="center", ha="left", color=theme.MUTED, fontsize=9)

    baseline = result.majority_baseline
    axes.axvline(baseline, color=theme.MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    axes.text(baseline + 0.012, -0.85, f"Baseline {baseline:.1%}", color=theme.MUTED, fontsize=8.5, va="center")

    axes.set_yticks(positions, [theme.display_name(row["emotion"]) for row in rows])
    axes.tick_params(axis="y", length=0, labelcolor=theme.INK_2)
    axes.set_ylim(positions[-1] + 0.7, -1.3)
    axes.set_xlim(0, 1)
    axes.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0%", "20%", "40%", "60%", "80%", "100%"])
    axes.grid(axis="y", visible=False)
    axes.spines["left"].set_visible(False)
    axes.set_xlabel("Accuracy (faces found with the right emotion)")
    axes.set_title("Accuracy per emotion, with 95% confidence interval")
    axes.text(1.03, -1.0, "Accuracy", transform=axes.get_yaxis_transform(), color=theme.INK_2, fontsize=8.5, va="center")
    axes.text(1.2, -1.0, "95% interval", transform=axes.get_yaxis_transform(), color=theme.INK_2, fontsize=8.5,
              va="center")


def draw_test_sets(figure: Figure, rows: list[dict] | None, first_name: str, second_name: str) -> None:
    """Accuracy per emotion on two test sets, side by side, with 95% intervals.

    `rows` comes from evaluation.compare_summaries. The last row (all faces) is
    set apart. The column on the right is the difference in percentage points.
    """
    if not rows:
        _message(figure, "Evaluate both test sets (or load a saved report for one of them)\n"
                         "to see them side by side.")
        return
    if len(rows) > MAX_CHART_CLASSES + 1:
        _message(figure, "Too many classes for a readable chart. The table lists every class.")
        return
    figure.clear()
    axes = figure.add_subplot(111)
    positions = list(range(len(rows) - 1)) + [len(rows) - 0.5]  # a gap before "All faces"
    series = ((first_name, theme.ACCENT, -0.16, "first"), (second_name, theme.SECOND, 0.16, "second"))
    for position, row in zip(positions, rows):
        for _, color, offset, key in series:
            accuracy, (low, high) = row[f"{key}_accuracy"], row[f"{key}_ci"]
            if not np.isfinite(accuracy):
                continue
            axes.plot([low, high], [position + offset] * 2, color=color, linewidth=2.2, alpha=0.45, zorder=2,
                      solid_capstyle="round", clip_on=False)
            axes.plot(accuracy, position + offset, "o", markersize=8.5, color=color, markeredgecolor=theme.CARD,
                      markeredgewidth=2, zorder=3, clip_on=False)
        if np.isfinite(row["difference"]):
            axes.text(1.03, position, f"{row['difference'] * 100:+.1f}", transform=axes.get_yaxis_transform(),
                      va="center", ha="left", color=theme.INK, fontsize=9.5,
                      fontweight="bold" if position == positions[-1] else "normal")
    axes.text(1.03, 1.02, "Points", transform=axes.transAxes, color=theme.INK_2, fontsize=8.5, va="bottom")
    axes.set_yticks(positions, [theme.display_name(row["emotion"]) for row in rows])
    axes.tick_params(axis="y", length=0, labelcolor=theme.INK_2, pad=9)
    axes.set_ylim(positions[-1] + 0.7, -0.7)
    axes.set_xlim(0, 1)
    axes.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0%", "20%", "40%", "60%", "80%", "100%"])
    axes.grid(axis="y", visible=False)
    axes.spines["left"].set_visible(False)
    axes.set_xlabel("Accuracy (faces found with the right emotion)")
    axes.set_title("Accuracy on both test sets, with 95% interval", pad=26)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, color=color, label=name)
               for name, color, _, _ in series]
    axes.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=2, frameon=False,
                handletextpad=0.2, columnspacing=1.4, borderaxespad=0.1, labelcolor=theme.INK_2, fontsize=9)


# ----------------------------------------------------------------------------
# Action comparison
# ----------------------------------------------------------------------------


def draw_agreement(figure: Figure, result) -> None:
    """How often each agent's action is the reference action, with 95% intervals.

    One row for all scored steps, then one row per reference action, so it shows
    where the two agents part ways. `result` is a scenarios.ComparisonResult.
    """
    if result is None or not result.scored:
        _message(figure, "Open scenarios with reference actions to see\nhow often each agent matches them.")
        return
    figure.clear()
    axes = figure.add_subplot(111)
    rows = [("All scored steps", result.search, result.rules)]
    rows += [(f"Reference: {r['reference']}", r["search"], r["rules"]) for r in result.by_reference() if r["steps"]]
    positions = [0.0] + [1.4 + index for index in range(len(rows) - 1)]  # a gap after the total

    series = (("Search agent", theme.ACCENT, -0.16), ("If-then rules", theme.SECOND, 0.16))
    for position, (_, search, rules) in zip(positions, rows):
        for (_, color, offset), agreement in zip(series, (search, rules)):
            low, high = agreement.interval
            axes.plot([low, high], [position + offset] * 2, color=color, linewidth=2.2, alpha=0.45, zorder=2,
                      solid_capstyle="round", clip_on=False)
            axes.plot(agreement.rate, position + offset, "o", markersize=9, color=color, markeredgecolor=theme.CARD,
                      markeredgewidth=2, zorder=3, clip_on=False)
        weight = "bold" if position == 0 else "normal"
        for x, agreement in ((1.03, search), (1.2, rules)):
            axes.text(x, position, f"{agreement.matches} of {agreement.total}", transform=axes.get_yaxis_transform(),
                      va="center", ha="left", color=theme.INK, fontsize=9.5, fontweight=weight)

    axes.text(1.03, 1.02, "Search", transform=axes.transAxes, color=theme.INK_2, fontsize=8.5, va="bottom")
    axes.text(1.2, 1.02, "Rules", transform=axes.transAxes, color=theme.INK_2, fontsize=8.5, va="bottom")
    axes.set_yticks(positions, [name for name, _, _ in rows])
    axes.tick_params(axis="y", length=0, labelcolor=theme.INK_2, pad=9)
    axes.set_ylim(positions[-1] + 0.7, -0.7)
    axes.set_xlim(0, 1)
    axes.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0%", "20%", "40%", "60%", "80%", "100%"])
    axes.grid(axis="y", visible=False)
    axes.spines["left"].set_visible(False)
    axes.set_xlabel("Steps where the agent's action is the reference action")
    axes.set_title("Agreement with the reference actions, with 95% interval", pad=26)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, color=color, label=name) for name, color, _ in series]
    axes.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=2, frameon=False,
                handletextpad=0.2, columnspacing=1.4, borderaxespad=0.1, labelcolor=theme.INK_2, fontsize=9)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------


def _loss_title(name: str) -> str:
    titles = {
        "box_loss": "Box loss (where the face is)",
        "cls_loss": "Class loss (which emotion)",
        "dfl_loss": "DFL loss (box edges)",
        "l1_loss": "L1 loss (box edges)",
    }
    return titles.get(name, name.replace("_", " ").capitalize())


def draw_training(figure: Figure, history: TrainingHistory | None) -> list:
    """Loss curves (training against validation) and validation scores per epoch.

    Returns the axes so the window can add a hover line. Each loss gets its own
    small chart because the losses live on different scales.
    """
    if history is None:
        _message(figure, "This model file has no training history.\nOpen a results.csv file to see the curves.")
        return []
    figure.clear()
    losses = history.loss_names
    metrics = history.metric_names
    columns = max(1, len(losses))
    grid = figure.add_gridspec(2 if losses and metrics else 1, columns, height_ratios=[1, 1.1] if losses and metrics else [1])
    best = history.best_epoch
    all_axes = []

    for index, loss in enumerate(losses):
        axes = figure.add_subplot(grid[0, index])
        axes.plot(history.epochs, history.columns[f"train/{loss}"], color=theme.ACCENT, label="Training")
        axes.plot(history.epochs, history.columns[f"val/{loss}"], color=theme.SECOND, label="Validation")
        axes.set_title(_loss_title(loss))
        axes.set_xlabel("Epoch")
        axes.margins(x=0.02)
        all_axes.append(axes)
    if losses:
        handles = [Line2D([], [], color=theme.ACCENT, label="Training"), Line2D([], [], color=theme.SECOND, label="Validation")]
        figure.legend(handles=handles, loc="outside upper right", ncols=2, handlelength=1.6)

    if metrics:
        axes = figure.add_subplot(grid[-1, :])
        for color, column in zip(_METRIC_COLORS, metrics):
            axes.plot(history.epochs, history.columns[column], color=color, label=METRIC_COLUMNS[column])
        axes.set_ylim(0, 1)
        axes.set_title("Validation scores after each epoch")
        axes.set_xlabel("Epoch")
        axes.set_ylabel("Score (0 to 1)")
        axes.margins(x=0.02)
        axes.legend(loc="lower right", ncols=len(metrics), handlelength=1.6)
        all_axes.append(axes)

    if best is not None:
        for axes in all_axes:
            axes.axvline(best, color=theme.MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        # Write the note on the side of the line that has room for it.
        on_right_half = best > (history.epochs.min() + history.epochs.max()) / 2
        all_axes[-1].annotate(
            f"best epoch {best}", xy=(best, 1), xycoords=("data", "axes fraction"),
            xytext=(-5 if on_right_half else 5, -4), textcoords="offset points", va="top",
            ha="right" if on_right_half else "left", color=theme.MUTED, fontsize=8.5,
        )
    return all_axes


def training_hover_text(history: TrainingHistory, epoch: float) -> str:
    """One-line readout of every curve at the epoch under the mouse pointer."""
    nearest = int(history.epochs[int(np.argmin(np.abs(history.epochs - epoch)))])
    row = history.row(nearest)
    parts = [f"Epoch {nearest}"]
    for loss in history.loss_names:
        short = loss.replace("_loss", "")
        parts.append(f"{short} loss {row[f'train/{loss}']:.3f} train / {row[f'val/{loss}']:.3f} val")
    for column in history.metric_names:
        parts.append(f"{METRIC_COLUMNS[column]} {row[column]:.3f}")
    return "   ·   ".join(parts)
