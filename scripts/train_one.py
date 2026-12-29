#!/usr/bin/env python3
"""Train one benchmark model and write results/partial/<model>.json.

Probabilities are stored as .npy files and removed from the JSON.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.disasterwatch import config as C
from src.disasterwatch.common import read_json, set_seed, write_json
from src.disasterwatch.data import load_splits


def _save_arrays(model_key: str, result: dict) -> None:
    probs = result.pop("probabilities", None)
    preds = result.pop("predictions", None)
    C.PROBS_DIR.mkdir(parents=True, exist_ok=True)
    if probs:
        for split_name, values in probs.items():
            np.save(C.PROBS_DIR / f"{model_key}_{split_name}_proba.npy", np.asarray(values, dtype=np.float64))
    if preds:
        for split_name, values in preds.items():
            np.save(C.PROBS_DIR / f"{model_key}_{split_name}_pred.npy", np.asarray(values, dtype=np.int64))


def _failure(model_key: str, exc: BaseException) -> dict:
    return {
        "model": model_key,
        "status": "failed",
        "display_name": C.DISPLAY_NAMES.get(model_key, model_key),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }


def train(model_key: str) -> dict:
    set_seed(C.SEED)
    train_df, val_df, test_df = load_splits()
    split = read_json(C.SPLIT_JSON)
    inference_text = split["split"]["inference_example"]["text"]
    C.PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = C.PARTIAL_DIR / f"{model_key}.json"

    if model_key in {"multinomial_nb", "logreg_tfidf", "linear_svc"}:
        from src.disasterwatch.classical import train_classical

        result = train_classical(model_key, train_df, val_df, test_df, inference_text)
        _save_arrays(model_key, result)
        write_json(out_path, result)
        return result

    if model_key in C.TRANSFORMER_MODELS:
        from src.disasterwatch.transformer import train_transformer

        result = train_transformer(model_key, train_df, val_df, test_df, inference_text)
        _save_arrays(model_key, result)
        write_json(out_path, result)
        return result

    if model_key in C.ENSEMBLE_SPECS and model_key != "ensemble":
        from src.disasterwatch.ensemble import fit_named_ensemble

        result = fit_named_ensemble(model_key, train_df, val_df, test_df, inference_text)
        _save_arrays(model_key, result)
        write_json(out_path, result)
        return result

    if model_key == "ensemble":
        from src.disasterwatch.ensemble import (
            blend,
            evaluate_frozen,
            save_weight_file,
            select_weights,
            time_ensemble_inference,
        )

        needed = ["distilbert", "bertweet"]
        for name in needed:
            proba = C.PROBS_DIR / f"{name}_validation_proba.npy"
            if not proba.exists():
                raise FileNotFoundError(
                    f"Cannot build the ensemble: {proba.name} is missing. "
                    "The member model did not finish."
                )
        member_proba = {
            name: {
                split_name: np.load(C.PROBS_DIR / f"{name}_{split_name}_proba.npy")
                for split_name in ("train", "validation", "test")
            }
            for name in needed
        }
        # Test probabilities are loaded but not passed into select_weights.
        t0 = time.perf_counter()
        chosen, grid = select_weights(
            val_df["target"].to_numpy(),
            member_proba["distilbert"]["validation"],
            member_proba["bertweet"]["validation"],
        )
        search_seconds = time.perf_counter() - t0
        blended = {
            split_name: blend(
                member_proba["distilbert"][split_name],
                member_proba["bertweet"][split_name],
                chosen["distilbert_weight"],
            )
            for split_name in ("train", "validation", "test")
        }
        result = evaluate_frozen(train_df, val_df, test_df, blended, chosen, grid, search_seconds)
        result.pop("members_placeholder", None)
        weight_bytes = save_weight_file(chosen)
        result["weight_file_bytes"] = int(weight_bytes)
        _save_arrays(model_key, result)
        write_json(out_path, result)
        try:
            result["inference"] = time_ensemble_inference(
                inference_text, float(chosen["distilbert_weight"])
            )
        except Exception as exc:
            result["inference"] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        write_json(out_path, result)
        return result

    raise SystemExit(f"Unknown model {model_key}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=C.MODEL_ORDER)
    args = parser.parse_args()
    try:
        result = train(args.model)
    except Exception as exc:
        failed = _failure(args.model, exc)
        C.PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
        write_json(C.PARTIAL_DIR / f"{args.model}.json", failed)
        traceback.print_exc()
        raise SystemExit(1) from exc
    status = result.get("status")
    test = (result.get("test_metrics") or {}).get("accuracy")
    print(f"[done] {args.model} status={status} test_accuracy={test}", flush=True)


if __name__ == "__main__":
    main()
