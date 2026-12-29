"""Held-out metrics. Nothing here invents a score."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def wilson_interval(correct: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for a binomial proportion. An interval, not a guarantee."""
    if n <= 0:
        return None
    p = correct / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def classification_report(y_true, y_pred, y_proba) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    correct = int((y_true == y_pred).sum())
    n = int(len(y_true))
    try:
        auc = float(roc_auc_score(y_true, y_proba))
    except ValueError as exc:
        auc = None
        auc_error = f"{type(exc).__name__}: {exc}"
    else:
        auc_error = None
    proba_matrix = np.column_stack([1.0 - y_proba, y_proba])
    return {
        "n": n,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_disaster": float(precision),
        "recall_disaster": float(recall),
        "f1_disaster": float(f1),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": auc,
        "roc_auc_error": auc_error,
        "log_loss": float(log_loss(y_true, proba_matrix, labels=[0, 1])),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "errors": int(n - correct),
        "correct": correct,
        "accuracy_wilson95": wilson_interval(correct, n),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def predict_from_proba(y_proba, threshold: float = 0.5) -> np.ndarray:
    y_proba = np.asarray(y_proba, dtype=float)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]
    return (y_proba >= threshold).astype(int)
