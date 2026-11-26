"""Shared helpers for training / evaluation scripts (metrics, plots, paths)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
MODELS = ROOT / "models"
FIGS.mkdir(parents=True, exist_ok=True)
SEED = 42


def metrics(y_true, y_pred, labels):
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def report_text(y_true, y_pred, labels):
    return classification_report(y_true, y_pred, labels=labels, digits=3, zero_division=0)


def plot_confusion(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(labels), 0.8 + 0.75 * len(labels)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    thr = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thr else "#222")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)),
                          encoding="utf-8")


def group_split(df, group_col, label_col, seed=SEED, fracs=(0.70, 0.15, 0.15)):
    """Stratified group split: per class, whole groups go to train / val / test."""
    rng = np.random.RandomState(seed)
    split = {}
    for _, sub in df.groupby(label_col):
        groups = sorted(sub[group_col].unique())
        rng.shuffle(groups)
        n = len(groups)
        n_test = max(1, int(round(n * fracs[2])))
        n_val = max(1, int(round(n * fracs[1])))
        for i, g in enumerate(groups):
            split[g] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return df[group_col].map(split)
