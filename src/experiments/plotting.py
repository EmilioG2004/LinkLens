"""Static figures generated exclusively from actual experiment artifacts.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.evaluation import EvaluationResult


def _target(directory: str | Path, filename: str) -> Path:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    return root / filename


def _finish(figure: plt.Figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_class_distribution(frames: Mapping[str, pd.DataFrame], directory: str | Path) -> Path:
    rows = []
    for split, frame in frames.items():
        for label, count in frame["label"].value_counts().sort_index().items():
            rows.append(
                {
                    "split": split,
                    "class": "phishing" if int(label) == 1 else "legitimate",
                    "count": int(count),
                }
            )
    figure, axis = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=pd.DataFrame(rows), x="split", y="count", hue="class", ax=axis)
    axis.set_title("Class distribution for shared experiment membership")
    axis.set_ylabel("URLs")
    return _finish(figure, _target(directory, "class_distribution.png"))


def plot_model_comparison(table: pd.DataFrame, directory: str | Path) -> Path:
    melted = table.melt(
        id_vars="model",
        value_vars=["f1", "recall", "precision", "pr_auc"],
        var_name="metric",
        value_name="value",
    )
    figure, axis = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=melted, x="model", y="value", hue="metric", ax=axis)
    axis.set_ylim(0, 1.02)
    axis.set_title("Held-out test performance on unseen domain groups")
    axis.tick_params(axis="x", rotation=18)
    return _finish(figure, _target(directory, "model_comparison.png"))


def plot_latency(table: pd.DataFrame, directory: str | Path) -> Path:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=table, x="model", y="mean_latency_ms", ax=axis, color="#38bdf8")
    axis.set_yscale("log")
    axis.set_title("Mean inference latency per URL (log scale)")
    axis.set_ylabel("milliseconds")
    axis.tick_params(axis="x", rotation=18)
    return _finish(figure, _target(directory, "latency_comparison.png"))


def plot_confusion_matrices(results: Sequence[EvaluationResult], directory: str | Path) -> Path:
    count = len(results)
    columns = min(3, count)
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.3 * columns, 3.8 * rows), squeeze=False)
    for axis, result in zip(axes.flat, results, strict=False):
        matrix = np.asarray(
            [
                [result.metrics.true_negatives, result.metrics.false_positives],
                [result.metrics.false_negatives, result.metrics.true_positives],
            ]
        )
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis)
        axis.set_title(result.model_name)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_xticklabels(["legitimate", "phishing"])
        axis.set_yticklabels(["legitimate", "phishing"], rotation=0)
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    figure.suptitle("Held-out confusion matrices", y=1.01)
    return _finish(figure, _target(directory, "confusion_matrices.png"))


def plot_curves(results: Sequence[EvaluationResult], directory: str | Path) -> tuple[Path, Path]:
    roc_figure, roc_axis = plt.subplots(figsize=(6.5, 5.5))
    pr_figure, pr_axis = plt.subplots(figsize=(6.5, 5.5))
    for result in results:
        payload = result.to_dict().get("curves", {})
        roc = payload.get("roc", {})
        precision_recall = payload.get("precision_recall", {})
        roc_axis.plot(
            roc.get("false_positive_rate", []),
            roc.get("true_positive_rate", []),
            label=f"{result.model_name} (AUC={result.metrics.roc_auc:.3f})",
        )
        pr_axis.plot(
            precision_recall.get("recall", []),
            precision_recall.get("precision", []),
            label=f"{result.model_name} (AP={result.metrics.pr_auc:.3f})",
        )
    roc_axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    roc_axis.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    roc_axis.legend(fontsize=8)
    pr_axis.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    pr_axis.legend(fontsize=8)
    return (
        _finish(roc_figure, _target(directory, "roc_curves.png")),
        _finish(pr_figure, _target(directory, "precision_recall_curves.png")),
    )


def plot_training_curves(
    histories: Mapping[str, Mapping[str, Sequence[float]]], directory: str | Path
) -> Path:
    figure, axis = plt.subplots(figsize=(8, 5))
    for name, history in histories.items():
        epochs = np.arange(1, len(history.get("train_loss", [])) + 1)
        axis.plot(epochs, history.get("train_loss", []), linestyle="--", label=f"{name} train")
        axis.plot(epochs, history.get("validation_loss", []), label=f"{name} validation")
    axis.set(xlabel="Epoch", ylabel="BCE loss", title="Training and validation loss")
    axis.legend(fontsize=8)
    return _finish(figure, _target(directory, "training_curves.png"))


def plot_experiment_table(
    table: pd.DataFrame,
    *,
    category: str,
    title: str,
    filename: str,
    directory: str | Path,
) -> Path:
    figure, axis = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=table, x=category, y="validation_pr_auc", ax=axis, color="#a78bfa")
    axis.set_ylim(0, 1.02)
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=20)
    return _finish(figure, _target(directory, filename))


def plot_length_analysis(table: pd.DataFrame, directory: str | Path) -> Path:
    melted = table.melt(
        id_vars="length_band",
        value_vars=["f1", "false_positive_rate", "false_negative_rate"],
        var_name="metric",
        value_name="value",
    )
    figure, axis = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=melted, x="length_band", y="value", hue="metric", ax=axis)
    axis.set_ylim(0, 1.02)
    axis.set_title("Recommended-model performance by URL length")
    axis.tick_params(axis="x", rotation=15)
    return _finish(figure, _target(directory, "error_analysis_by_length.png"))
