#!/usr/bin/env python3
"""Score saved models on the full cleaned labelled split. Does not fit or save weights."""

from __future__ import annotations

import gc
import json
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.disasterwatch import config as C
from src.disasterwatch.classical import load_pipeline
from src.disasterwatch.common import read_json, write_json
from src.disasterwatch.data import load_full_labelled_splits, prepare_full_labelled
from src.disasterwatch.metrics import classification_report, predict_from_proba


FROZEN = {
    "ensemble": {
        "members": ("distilbert", "bertweet"),
        "first_weight": 0.0,
        "display_name": "Ensemble (DistilBERT+BERTweet)",
        "weight_note": "Frozen from the earlier validation search: DistilBERT 0.0, BERTweet 1.0. Not refit.",
    },
    "ensemble_distilbert_bert_retrain": {
        "members": ("distilbert", "bert_base_retrain"),
        "first_weight": 0.7,
        "display_name": "Ensemble (DistilBERT+BERT-base retrain)",
        "weight_note": "Frozen from the earlier validation search: DistilBERT 0.7, BERT-base retrain 0.3. Not refit.",
    },
    "ensemble_bert_retrain_bertweet": {
        "members": ("bert_base_retrain", "bertweet"),
        "first_weight": 0.6,
        "display_name": "Ensemble (BERT-base retrain+BERTweet)",
        "weight_note": "Frozen from the earlier validation search: BERT-base retrain 0.6, BERTweet 0.4. Not refit.",
    },
}

CLASSICAL = (
    ("multinomial_nb", "Multinomial NB"),
    ("logreg_tfidf", "Logistic regression"),
    ("linear_svc", "Linear SVM"),
)

TRANSFORMERS = (
    ("distilbert", "DistilBERT", "models/distilbert, the saved distilbert-base-uncased fine-tune. Not updated."),
    (
        "bert_base_retrain",
        "BERT-base (on-disk fine-tune)",
        "models/bert_base is not on disk. Scored the saved bert-base-uncased fine-tune in models/bert_base_retrain. Not updated.",
    ),
    ("bertweet", "BERTweet", "models/bertweet, the saved vinai/bertweet-base fine-tune. Not updated."),
)


def _confirm_frozen_files() -> None:
    expected = {
        "ensemble": ("distilbert_weight", 0.0),
        "ensemble_distilbert_bert_retrain": ("distilbert_weight", 0.7),
        "ensemble_bert_retrain_bertweet": ("bert_base_retrain_weight", 0.6),
    }
    for key, (field, value) in expected.items():
        path = C.MODEL_DIR / key / "weights.json"
        chosen = json.loads(path.read_text(encoding="utf-8"))
        got = chosen[field]
        if abs(float(got) - value) > 1e-9:
            raise RuntimeError(f"{path} has {field}={got}, expected {value}")


def _score_classical(key: str, display: str, test) -> dict:
    pipe = load_pipeline(key)
    proba = np.asarray(pipe.predict_proba(test["text"].tolist())[:, 1], dtype=np.float64)
    pred = np.asarray(pipe.predict(test["text"].tolist())).astype(int)
    metrics = classification_report(test["target"], pred, proba)
    return {
        "model": key,
        "display_name": display,
        "status": "measured",
        "family": "classical",
        "test_metrics": metrics,
        "weight_note": f"models/{key}/pipeline.joblib from the 1,800-row fit. Not refit.",
        "probabilities_test": proba,
    }


def _score_transformer(key: str, display: str, weight_note: str, test) -> dict:
    import torch

    from src.disasterwatch.transformer import load_finetuned, positive_proba

    model, tokenizer, device = load_finetuned(key, torch.device("cpu"))
    with torch.inference_mode():
        proba = positive_proba(model, tokenizer, test["text"].tolist(), device, batch_size=16)
    pred = predict_from_proba(proba, C.THRESHOLD)
    metrics = classification_report(test["target"], pred, proba)
    del model, tokenizer
    gc.collect()
    return {
        "model": key,
        "display_name": display,
        "status": "measured",
        "family": "transformer",
        "test_metrics": metrics,
        "weight_note": weight_note,
        "probabilities_test": proba,
    }


def _fail(key: str, display: str, exc: BaseException) -> dict:
    return {
        "model": key,
        "display_name": display,
        "status": "not measured",
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
        "test_metrics": None,
        "weight_note": "",
    }


def _public(row: dict) -> dict:
    out = {k: v for k, v in row.items() if k != "probabilities_test"}
    return out


def main() -> None:
    _confirm_frozen_files()
    if not C.FULL_LABELLED_SPLIT_JSON.exists():
        prepare_full_labelled()
    train, val, test = load_full_labelled_splits()
    # The validation frame is loaded only to record its size. It is not used to choose weights.
    split_payload = read_json(C.FULL_LABELLED_SPLIT_JSON)
    split_info = split_payload["split"]
    member_proba: dict[str, np.ndarray] = {}
    rows = []

    for key, display in CLASSICAL:
        try:
            row = _score_classical(key, display, test)
        except Exception as exc:
            row = _fail(key, display, exc)
            print(f"[not measured] {key}: {type(exc).__name__}: {exc}", flush=True)
        else:
            acc = row["test_metrics"]["accuracy"]
            print(f"[measured] {key} accuracy={acc:.4f}", flush=True)
        rows.append(row)

    for key, display, note in TRANSFORMERS:
        try:
            row = _score_transformer(key, display, note, test)
        except Exception as exc:
            row = _fail(key, display, exc)
            print(f"[not measured] {key}: {type(exc).__name__}: {exc}", flush=True)
        else:
            member_proba[key] = row["probabilities_test"]
            acc = row["test_metrics"]["accuracy"]
            print(f"[measured] {key} accuracy={acc:.4f}", flush=True)
        rows.append(row)

    for key, spec in FROZEN.items():
        first, second = spec["members"]
        try:
            if first not in member_proba or second not in member_proba:
                missing = [name for name in (first, second) if name not in member_proba]
                raise FileNotFoundError(f"member probabilities missing: {missing}")
            weight = float(spec["first_weight"])
            blended = weight * member_proba[first] + (1.0 - weight) * member_proba[second]
            pred = predict_from_proba(blended, C.THRESHOLD)
            metrics = classification_report(test["target"], pred, blended)
            row = {
                "model": key,
                "display_name": spec["display_name"],
                "status": "measured",
                "family": "ensemble",
                "test_metrics": metrics,
                "weight_note": spec["weight_note"],
                "frozen_first_weight": weight,
                "members": list(spec["members"]),
            }
            print(f"[measured] {key} accuracy={metrics['accuracy']:.4f}", flush=True)
        except Exception as exc:
            row = _fail(key, spec["display_name"], exc)
            print(f"[not measured] {key}: {type(exc).__name__}: {exc}", flush=True)
        rows.append(row)

    payload = {
        "weights_updated": False,
        "kaggle_unlabelled_test_used": False,
        "protocol": split_info.get("protocol"),
        "seed": C.SEED,
        "split_fractions": {"train": 0.65, "validation": 0.15, "test": 0.20},
        "split": {
            "train_n": split_info["train"]["n"],
            "validation_n": split_info["validation"]["n"],
            "test_n": split_info["test"]["n"],
            "train_class_counts": split_info["train"]["class_counts"],
            "validation_class_counts": split_info["validation"]["class_counts"],
            "test_class_counts": split_info["test"]["class_counts"],
            "ids_file": "results/full_labelled/split.json",
        },
        "loaded_but_not_used_for_weights": {
            "train_n": int(len(train)),
            "validation_n": int(len(val)),
        },
        "bert_base_note": (
            "BERT-base in this section is the on-disk fine-tune at `models/bert_base_retrain` "
            "(`bert-base-uncased`). `models/bert_base` is not on disk, so the recorded original "
            "checkpoint could not be loaded. These weights were not fine-tuned again."
        ),
        "ensemble_note": (
            "Each ensemble weight was frozen on the earlier 300-row validation split. "
            "This file reports accuracy on the new test split only."
        ),
        "models": [_public(row) for row in rows],
    }
    write_json(C.FULL_LABELLED_METRICS, payload)
    print(f"wrote {C.FULL_LABELLED_METRICS}", flush=True)


if __name__ == "__main__":
    main()
