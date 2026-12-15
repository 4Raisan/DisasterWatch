"""Charts from measured metrics only. Models that did not run are omitted."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DISPLAY_NAMES


def _measured(models: list[dict]) -> list[dict]:
    return [m for m in models if m.get("status") == "measured" and m.get("test_metrics")]


_CHART_NAMES = {
    "ensemble": "Ens. Distil+BERTweet",
    "ensemble_distilbert_bert_retrain": "Ens. Distil+retrain",
    "ensemble_bert_retrain_bertweet": "Ens. retrain+BERTweet",
}


def _chart_name(model: dict) -> str:
    key = model["model"]
    return _CHART_NAMES.get(key, DISPLAY_NAMES.get(key, key))


def _labels(models: list[dict]) -> list[str]:
    return [_chart_name(m) for m in models]


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _bar(names, series: dict[str, list[float]], ylabel: str, title: str, path: Path, percent: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(16.2, 6.4))
    x = np.arange(len(names))
    width = 0.8 / max(len(series), 1)
    colors = ["#1d3557", "#2a9d8f", "#e9c46a", "#e76f51"]
    for i, (label, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width=width, label=label, color=colors[i % len(colors)])
        for bar, value in zip(bars, values):
            text = f"{value:.1f}%" if percent else f"{value:.3f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                text,
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x, names, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.set_ylim(0, _ylim(series, percent))
    _save(fig, path)


def _ylim(series: dict[str, list[float]], percent: bool) -> float:
    peak = 0.0
    for values in series.values():
        if values:
            peak = max(peak, max(values))
    if percent:
        return min(100.0, peak * 1.18 + 1)
    return peak * 1.18 + 1e-6


def write_charts(models: list[dict], directory: Path) -> list[Path]:
    measured = _measured(models)
    directory.mkdir(parents=True, exist_ok=True)
    if not measured:
        return []
    names = _labels(measured)
    paths = []

    acc_path = directory / "accuracy_f1.png"
    _bar(
        names,
        {
            "Test accuracy": [100 * m["test_metrics"]["accuracy"] for m in measured],
            "Test disaster F1": [100 * m["test_metrics"]["f1_disaster"] for m in measured],
            "Test macro F1": [100 * m["test_metrics"]["f1_macro"] for m in measured],
        },
        "Percent",
        "Held-out test accuracy and F1 (measured)",
        acc_path,
        percent=True,
    )
    paths.append(acc_path)

    time_path = directory / "training_time.png"
    fig, ax = plt.subplots(figsize=(16.2, 6.4))
    seconds = [max(m["train_seconds"], 1e-3) for m in measured]
    bars = ax.bar(names, seconds, color="#1d3557")
    ax.set_yscale("log")
    ax.set_ylabel("Seconds (log scale)")
    ax.set_title("Training wall-clock (measured, log scale)")
    for bar, value in zip(bars, seconds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}s", ha="center", va="bottom", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=8)
    _save(fig, time_path)
    paths.append(time_path)

    infer_vals = []
    infer_names = []
    for model in measured:
        infer = model.get("inference") or {}
        if isinstance(infer, dict) and infer.get("median_seconds") is not None:
            infer_names.append(_chart_name(model))
            infer_vals.append(infer["median_seconds"] * 1000.0)
    infer_path = directory / "inference_time.png"
    if infer_names:
        fig, ax = plt.subplots(figsize=(16.2, 6.4))
        bars = ax.bar(infer_names, [max(v, 1e-3) for v in infer_vals], color="#2a9d8f")
        ax.set_yscale("log")
        ax.set_ylabel("Milliseconds per tweet (median, log scale)")
        ax.set_title("CPU inference, batch size 1, after warmup (measured, log scale)")
        for bar, value in zip(bars, infer_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=8)
        _save(fig, infer_path)
        paths.append(infer_path)

    size_names = []
    size_mb = []
    for model in measured:
        if model.get("model_size_bytes"):
            size_names.append(_chart_name(model))
            size_mb.append(model["model_size_bytes"] / (1024 * 1024))
    size_path = directory / "model_size.png"
    if size_names:
        fig, ax = plt.subplots(figsize=(16.2, 6.4))
        bars = ax.bar(size_names, [max(v, 1e-3) for v in size_mb], color="#e9c46a")
        ax.set_yscale("log")
        ax.set_ylabel("Megabytes on disk (log scale)")
        ax.set_title("Saved model size (measured, log scale)")
        for bar, value in zip(bars, size_mb):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}", ha="center", va="bottom", fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=8)
        _save(fig, size_path)
        paths.append(size_path)

    cost_path = directory / "accuracy_vs_cost.png"
    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    label_offset = {
        "multinomial_nb": (8, -2),
        "logreg_tfidf": (8, 2),
        "linear_svc": (8, 8),
        "ensemble": (12, -4),
        "ensemble_distilbert_bert_retrain": (14, -16),
        "ensemble_bert_retrain_bertweet": (14, 6),
        "distilbert": (-62, 12),
        "bert_base": (8, 8),
        "bert_base_retrain": (-108, -16),
        "bertweet": (8, -12),
    }
    for model in measured:
        x = model["train_seconds"]
        y = 100 * model["test_metrics"]["accuracy"]
        size = model.get("model_size_bytes") or 0
        area = 40 + (size / (1024 * 1024)) * 0.35
        ax.scatter([x], [y], s=max(40, min(area, 360)), color="#e76f51")
        ax.annotate(
            _chart_name(model),
            (x, y),
            textcoords="offset points",
            xytext=label_offset.get(model["model"], (6, 6)),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_ylim(72.2, 84.2)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin / 2.2, xmax * 1.2)
    ax.set_xlabel("Training wall-clock (seconds, log scale)")
    ax.set_ylabel("Held-out test accuracy (%)")
    ax.set_title("Test accuracy vs training time (measured; marker grows with disk size)")
    _save(fig, cost_path)
    paths.append(cost_path)
    return paths
