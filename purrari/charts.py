"""Charts for the inference and Action comparison tabs (drawn with matplotlib).

Every function draws onto a Figure it is given, so the same code serves the
window and the saved PNG files.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import theme
from .evaluation import EvaluationResult

MAX_CHART_CLASSES = 12  # the emotion model has 7; more than this cannot be read in a chart



def _blues() -> LinearSegmentedColormap:
    """The one-hue ramp of the matrices, as it is right now: dark on screen, light in a saved report."""
    return LinearSegmentedColormap.from_list("purrari_blues", theme.BLUE_RAMP)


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
        _message(figure, "These photos have no labels, so there is no confusion matrix.\n"
                         "The Photos page lists what the model found." if result is not None and result.records
                 else "Run the model on photos with labels to see the confusion matrix.")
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
    colored = np.ma.masked_where(matrix == 0, share)  # empty cells keep the color of the surface
    blues = _blues()
    mesh = axes.pcolormesh(
        np.arange(n + 2), np.arange(n + 2), colored, cmap=blues, vmin=0, vmax=1, edgecolors=theme.CARD, linewidth=2
    )
    for row in range(n + 1):
        for column in range(n + 1):
            if row == n and column == n:
                continue  # "no face, not detected" cannot be counted
            count = int(matrix[row, column])
            color = theme.QUIET if count == 0 else theme.text_on(blues(share[row, column]))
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
        _message(figure, "" if result is not None and result.records
                 else "Run the model on photos with labels to see the accuracy per emotion.")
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
        dot, bar = (theme.INK, theme.MUTED) if overall else (theme.ACCENT, theme.ACCENT_SOFT)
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


def draw_cross_table(figure: Figure, result) -> None:
    """The two agents at the same steps: how often each pair of actions occurred.

    Rows are the action of uniform-cost search, columns the action of the if-then
    rules. The diagonal holds the steps where both chose the same action. `result`
    is a comparison.Comparison.
    """
    if result is None or not result.both:
        _message(figure, "Open a session log with the actions of both agents\nto see how they compare.")
        return
    from .planner import ACTIONS

    figure.clear()
    axes = figure.add_subplot(111)
    n = len(ACTIONS)
    counts = np.array([[result.cross[search, rules] for rules in ACTIONS] for search in ACTIONS], dtype=float)
    share = counts / max(counts.sum(), 1)
    colored = np.ma.masked_where(counts == 0, share)  # empty cells keep the color of the surface
    blues, most = _blues(), max(share.max(), 1e-9)
    axes.pcolormesh(np.arange(n + 1), np.arange(n + 1), colored, cmap=blues, vmin=0, vmax=most,
                    edgecolors=theme.CARD, linewidth=2)
    for row in range(n):
        for column in range(n):
            count = int(counts[row, column])
            color = theme.QUIET if count == 0 else theme.text_on(blues(share[row, column] / most))
            axes.text(column + 0.5, row + 0.5, str(count), ha="center", va="center", color=color, fontsize=11,
                      fontweight="bold" if row == column else "normal")
        # the diagonal, where the agents agree, gets a thin frame
        axes.add_patch(Rectangle((row + 0.04, row + 0.04), 0.92, 0.92, fill=False, edgecolor=theme.INK_2,
                                 linewidth=1.0))
    names = [action.capitalize() for action in ACTIONS]
    axes.set_xticks(np.arange(n) + 0.5, names)
    axes.set_yticks(np.arange(n) + 0.5, names)
    axes.tick_params(length=0, labelcolor=theme.INK_2)
    axes.set_xlabel("If-then rules")
    axes.set_ylabel("Uniform-cost search")
    same, total = result.same.matches, result.same.total
    axes.set_title(f"Action of each agent at the same step\nsame action in {same} of {total} steps (framed cells)")
    axes.invert_yaxis()
    axes.set_aspect("equal")
    axes.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)
