"""Evaluation metrics and figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from . import config

LABELS = [config.NEGATIVE, config.POSITIVE]
TICKS = ["Negative (-1)", "Positive (+1)"]
POSITIVE_COLOR = "#257de0"
NEGATIVE_COLOR = "#ec4647"


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy plus precision / recall / F1 (positive class and macro average)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=config.POSITIVE, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=config.POSITIVE, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=config.POSITIVE, zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "report": classification_report(y_true, y_pred, labels=LABELS,
                                        target_names=["Negative", "Positive"],
                                        zero_division=0, output_dict=True),
    }


def plot_confusion_matrix(cm, title: str, path: Path) -> None:
    cm = np.asarray(cm)
    share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.55 else "#0b0b0b", fontsize=11)
    ax.set_xticks([0, 1], TICKS)
    ax.set_yticks([0, 1], TICKS, rotation=90, va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_model_comparison(results: dict, path: Path) -> None:
    """Grouped horizontal bars: one group per metric, one bar per model."""
    metrics = ["accuracy", "precision", "recall", "f1"]
    names = list(results)
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
    fig, ax = plt.subplots(figsize=(8, 4.2))
    height = 0.8 / len(names)
    for k, name in enumerate(names):
        vals = [results[name]["test"][m] for m in metrics]
        pos = np.arange(len(metrics)) + k * height
        ax.barh(pos, vals, height=height * 0.9, color=palette[k % 4], label=name)
    ax.set_yticks(np.arange(len(metrics)) + 0.4 - height / 2,
                  [m.capitalize() if m != "f1" else "F1-score" for m in metrics])
    lo = min(results[n]["test"][m] for n in names for m in metrics)
    ax.set_xlim(max(0.0, lo - 0.05), 1.0)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title("Test-set metrics by model")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def format_table(results: dict) -> str:
    header = (f"{'Model':<22}{'CV F1':>9}{'Accuracy':>10}{'Precision':>11}"
              f"{'Recall':>9}{'F1':>8}{'Train s':>9}")
    lines = [header, "-" * len(header)]
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["cv_f1_mean"]):
        t = r["test"]
        lines.append(f"{name:<22}{r['cv_f1_mean']:>9.4f}{t['accuracy']:>10.4f}"
                     f"{t['precision']:>11.4f}{t['recall']:>9.4f}{t['f1']:>8.4f}"
                     f"{r['train_seconds']:>9.1f}")
    return "\n".join(lines)
