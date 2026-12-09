"""Evaluation harness — Brier (primary), ROC-AUC, log-loss, reliability diagram.

Shared by every model (baselines now, GNN later) so numbers are comparable.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-7


def evaluate_predictions(y_true, y_prob, name: str = "") -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), EPS, 1 - EPS)
    multiclass = len(np.unique(y_true)) > 1
    return {
        "n": int(len(y_true)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if multiclass else float("nan"),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
    }


def results_table(results: dict) -> str:
    """results: {model_name: metrics-dict} -> printable table, sorted by Brier."""
    df = pd.DataFrame(results).T[["n", "brier", "roc_auc", "log_loss"]]
    return df.sort_values("brier").round(4).to_string()


def reliability_diagram(curves: dict, out_path, n_bins: int = 10, min_per_bin: int = 5) -> None:
    """curves: {name: (y_true, y_prob)} -> overlaid reliability plot."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", c="#999", label="perfect")
    bins = np.linspace(0, 1, n_bins + 1)
    for name, (yt, yp) in curves.items():
        yt = np.asarray(yt).astype(int)
        yp = np.asarray(yp, dtype=float)
        idx = np.clip(np.digitize(yp, bins) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() >= min_per_bin:
                xs.append(yp[m].mean())
                ys.append(yt[m].mean())
        ax.plot(xs, ys, "o-", label=name)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("predicted xG"); ax.set_ylabel("observed goal rate")
    ax.set_title("Reliability (test split)"); ax.legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
