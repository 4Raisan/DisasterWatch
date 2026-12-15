"""Validation-only weighted soft vote of DistilBERT and BERTweet."""

from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from . import config as C
from .common import path_size_bytes, peak_rss_bytes, rss_bytes, set_seed, write_json
from .metrics import classification_report, predict_from_proba
from .transformer import load_finetuned, positive_proba


def weight_grid(step: float = C.ENSEMBLE_GRID_STEP) -> list[float]:
    values = np.round(np.arange(0.0, 1.0 + 1e-9, step), 10)
    return [float(v) for v in values]


def select_weights(
    y_val,
    proba_first,
    proba_second,
    first_name: str = "distilbert",
    second_name: str = "bertweet",
) -> tuple[dict, list[dict]]:
    """Pick the first member's weight on validation macro-F1. Test labels are not an argument."""
    y_val = np.asarray(y_val).astype(int)
    p1 = np.asarray(proba_first, dtype=float)
    p2 = np.asarray(proba_second, dtype=float)
    best_key = None
    best_row = None
    rows = []
    for weight in weight_grid():
        blended = weight * p1 + (1.0 - weight) * p2
        pred = predict_from_proba(blended, C.THRESHOLD)
        row = {
            f"{first_name}_weight": weight,
            f"{second_name}_weight": float(round(1.0 - weight, 10)),
            "val_f1_macro": float(f1_score(y_val, pred, average="macro", zero_division=0)),
            "val_accuracy": float(accuracy_score(y_val, pred)),
            "val_f1_disaster": float(f1_score(y_val, pred, average="binary", pos_label=1, zero_division=0)),
        }
        rows.append(row)
        # Higher macro-F1, then accuracy, then disaster F1, then closer to 0.5.
        key = (
            row["val_f1_macro"],
            row["val_accuracy"],
            row["val_f1_disaster"],
            -abs(weight - 0.5),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_row = row
    assert best_row is not None
    return best_row, rows


def blend(proba_distilbert, proba_bertweet, distilbert_weight: float) -> np.ndarray:
    return distilbert_weight * np.asarray(proba_distilbert, dtype=float) + (
        1.0 - distilbert_weight
    ) * np.asarray(proba_bertweet, dtype=float)


def evaluate_frozen(
    train,
    val,
    test,
    proba,
    chosen: dict,
    grid: list[dict],
    search_seconds: float,
    model_key: str = "ensemble",
    members: tuple[str, str] = ("distilbert", "bertweet"),
) -> dict:
    """Score the frozen weight. Call this only after select_weights has returned."""
    first, second = members
    if f"{first}_weight" not in chosen:
        raise KeyError(f"chosen weight is missing {first}_weight")

    def one(frame, split_name):
        p = proba[split_name]
        pred = predict_from_proba(p, C.THRESHOLD)
        return p, pred, classification_report(frame["target"], pred, p)

    p_train, pred_train, train_metrics = one(train, "train")
    p_val, pred_val, val_metrics = one(val, "validation")
    p_test, pred_test, test_metrics = one(test, "test")
    return {
        "model": model_key,
        "status": "measured",
        "display_name": C.DISPLAY_NAMES[model_key],
        "family": "ensemble",
        "probability_method": (
            f"Soft vote: {first}_weight * P_{first} + {second}_weight * P_{second}. "
            "Weights chosen by validation macro-F1 on a 0.1 grid before any test metric was computed."
        ),
        "hyperparameters": {
            "members": [C.TRANSFORMER_MODELS[name] for name in members],
            "member_keys": list(members),
            "grid_step": C.ENSEMBLE_GRID_STEP,
            "selection_metric": "validation macro-F1",
            "tie_break": ["validation accuracy", "validation disaster F1", "weight closer to 0.5"],
            "threshold": C.THRESHOLD,
            "chosen": chosen,
        },
        "weight_grid_validation_only": grid,
        "definitions": {
            "train_loss": "log_loss of the frozen ensemble on the training split; weights were not fit to this loss",
            "train_accuracy": "accuracy of the frozen ensemble on the training split",
            "train_seconds": "wall clock of the validation weight search only, not member fine-tuning",
        },
        "train_loss": train_metrics["log_loss"],
        "train_accuracy": train_metrics["accuracy"],
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "train_seconds": float(search_seconds),
        "model_size_bytes": sum(path_size_bytes(C.MODEL_DIR / name) for name in members),
        "model_size_note": (
            "Sum of the two member directories. The ensemble adds only a weight JSON; "
            "member bytes are not a third copy of the weights."
        ),
        "weight_file_bytes": None,
        "peak_rss_bytes": int(peak_rss_bytes()),
        "rss_before_fit_bytes": int(rss_bytes()),
        "gpu_vram": "not measured (weight search is NumPy on CPU)",
        "probabilities": {"train": p_train, "validation": p_val, "test": p_test},
        "predictions": {
            "train": pred_train.astype(int),
            "validation": pred_val.astype(int),
            "test": pred_test.astype(int),
        },
    }


def time_ensemble_inference(text: str, distilbert_weight: float) -> dict:
    set_seed(C.SEED)
    rss_before = rss_bytes()
    model_a, tok_a, device = load_finetuned("distilbert", torch.device("cpu"))
    model_b, tok_b, _ = load_finetuned("bertweet", torch.device("cpu"))

    def once() -> float:
        p1 = float(positive_proba(model_a, tok_a, [text], device, batch_size=1)[0])
        p2 = float(positive_proba(model_b, tok_b, [text], device, batch_size=1)[0])
        return distilbert_weight * p1 + (1.0 - distilbert_weight) * p2

    for _ in range(C.INFERENCE_WARMUP):
        once()
    samples = []
    for _ in range(C.INFERENCE_REPEATS):
        t0 = time.perf_counter()
        once()
        samples.append(time.perf_counter() - t0)
    arr = np.asarray(samples, dtype=float)
    return {
        "device": "cpu",
        "batch_size": 1,
        "warmup_runs": C.INFERENCE_WARMUP,
        "timed_runs": C.INFERENCE_REPEATS,
        "median_seconds": float(np.median(arr)),
        "min_seconds": float(arr.min()),
        "max_seconds": float(arr.max()),
        "seconds": [float(x) for x in arr],
        "includes_tokenization": True,
        "sequential_member_forwards": True,
        "rss_before_bytes": int(rss_before),
        "peak_rss_bytes": int(peak_rss_bytes()),
        "note": "Both members are loaded and run one after the other on CPU. Median is the full soft vote.",
    }


def save_weight_file(chosen: dict, model_key: str = "ensemble") -> int:
    path = C.MODEL_DIR / model_key / "weights.json"
    write_json(path, chosen)
    return path_size_bytes(path)


def time_pair_inference(text: str, members: tuple[str, str], first_weight: float) -> dict:
    set_seed(C.SEED)
    rss_before = rss_bytes()
    loaded = [load_finetuned(name, torch.device("cpu")) for name in members]
    device = loaded[0][2]

    def once() -> float:
        probs = [
            float(positive_proba(model, tokenizer, [text], device, batch_size=1)[0])
            for model, tokenizer, _device in loaded
        ]
        return first_weight * probs[0] + (1.0 - first_weight) * probs[1]

    for _ in range(C.INFERENCE_WARMUP):
        once()
    samples = []
    for _ in range(C.INFERENCE_REPEATS):
        t0 = time.perf_counter()
        once()
        samples.append(time.perf_counter() - t0)
    arr = np.asarray(samples, dtype=float)
    return {
        "device": "cpu",
        "batch_size": 1,
        "warmup_runs": C.INFERENCE_WARMUP,
        "timed_runs": C.INFERENCE_REPEATS,
        "median_seconds": float(np.median(arr)),
        "min_seconds": float(arr.min()),
        "max_seconds": float(arr.max()),
        "seconds": [float(x) for x in arr],
        "includes_tokenization": True,
        "sequential_member_forwards": True,
        "members": list(members),
        "rss_before_bytes": int(rss_before),
        "peak_rss_bytes": int(peak_rss_bytes()),
        "note": "Both members are loaded and run one after the other on CPU. Median is the full soft vote.",
    }


def fit_named_ensemble(model_key: str, train, val, test, inference_text: str) -> dict:
    """Validation-only soft vote. Test labels are not used to pick the weight."""
    if model_key not in C.ENSEMBLE_SPECS:
        raise KeyError(model_key)
    members = C.ENSEMBLE_SPECS[model_key]
    for name in members:
        proba_path = C.PROBS_DIR / f"{name}_validation_proba.npy"
        if not proba_path.exists():
            raise FileNotFoundError(
                f"Cannot build {model_key}: {proba_path.name} is missing. The member model did not finish."
            )
    member_proba = {
        name: {
            split_name: np.load(C.PROBS_DIR / f"{name}_{split_name}_proba.npy")
            for split_name in ("train", "validation", "test")
        }
        for name in members
    }
    t0 = time.perf_counter()
    chosen, grid = select_weights(
        val["target"].to_numpy(),
        member_proba[members[0]]["validation"],
        member_proba[members[1]]["validation"],
        first_name=members[0],
        second_name=members[1],
    )
    search_seconds = time.perf_counter() - t0
    first_weight = float(chosen[f"{members[0]}_weight"])
    blended = {
        split_name: blend(
            member_proba[members[0]][split_name],
            member_proba[members[1]][split_name],
            first_weight,
        )
        for split_name in ("train", "validation", "test")
    }
    result = evaluate_frozen(
        train,
        val,
        test,
        blended,
        chosen,
        grid,
        search_seconds,
        model_key=model_key,
        members=members,
    )
    result["weight_file_bytes"] = int(save_weight_file(chosen, model_key))
    try:
        result["inference"] = time_pair_inference(inference_text, members, first_weight)
        infer_peak = result["inference"].get("peak_rss_bytes")
        if infer_peak:
            result["peak_rss_bytes"] = max(int(result.get("peak_rss_bytes") or 0), int(infer_peak))
    except Exception as exc:
        import traceback

        result["inference"] = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    return result
