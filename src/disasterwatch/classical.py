"""TF-IDF models. Training is real sklearn fit, not simulated scores."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config as C
from .common import path_size_bytes, peak_rss_bytes, rss_bytes, set_seed
from .metrics import classification_report


def make_vectorizer() -> TfidfVectorizer:
    params = dict(C.TFIDF)
    dtype_name = params.pop("dtype", "float64")
    params["dtype"] = np.float64 if dtype_name == "float64" else np.float32
    return TfidfVectorizer(**params)


def build_estimator(model_key: str):
    if model_key == "multinomial_nb":
        clf = MultinomialNB(alpha=C.NB_ALPHA)
        probability = "MultinomialNB.predict_proba"
    elif model_key == "logreg_tfidf":
        clf = LogisticRegression(**C.LR_PARAMS)
        probability = "LogisticRegression.predict_proba (lbfgs)"
    elif model_key == "linear_svc":
        base = LinearSVC(**C.SVM_PARAMS)
        clf = CalibratedClassifierCV(estimator=base, **C.SVM_CALIBRATION)
        probability = (
            "CalibratedClassifierCV sigmoid, cv=3, ensemble=False, fit on the training "
            "split only. The base LinearSVC is refit on all training rows; the calibrator "
            "is fit on out-of-fold decision scores. ROC-AUC uses calibrated predict_proba[:, 1]. "
            "Test rows are not used."
        )
    else:
        raise KeyError(model_key)
    pipe = Pipeline([("tfidf", make_vectorizer()), ("clf", clf)])
    return pipe, probability


def time_predict_one(pipe: Pipeline, text: str) -> dict:
    for _ in range(C.INFERENCE_WARMUP):
        pipe.predict_proba([text])
    samples = []
    for _ in range(C.INFERENCE_REPEATS):
        t0 = time.perf_counter()
        pipe.predict_proba([text])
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
        "includes_vectorizer": True,
    }


def train_classical(model_key: str, train, val, test, inference_text: str) -> dict:
    set_seed(C.SEED)
    rss_before = rss_bytes()
    pipe, probability_method = build_estimator(model_key)
    t0 = time.perf_counter()
    pipe.fit(train["text"].tolist(), train["target"].to_numpy())
    train_seconds = time.perf_counter() - t0

    def bundle(frame):
        proba = pipe.predict_proba(frame["text"].tolist())[:, 1]
        pred = pipe.predict(frame["text"].tolist())
        report = classification_report(frame["target"], pred, proba)
        return proba, pred, report

    proba_train, pred_train, train_metrics = bundle(train)
    proba_val, pred_val, val_metrics = bundle(val)
    proba_test, pred_test, test_metrics = bundle(test)
    infer = time_predict_one(pipe, inference_text)

    out_dir = C.MODEL_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "pipeline.joblib"
    joblib.dump(pipe, model_path)

    vocab = pipe.named_steps["tfidf"].vocabulary_
    svm_detail = {}
    if model_key == "linear_svc":
        calibrated = pipe.named_steps["clf"]
        svm_detail = {
            "calibration": C.SVM_CALIBRATION,
            "base_estimator": "LinearSVC",
            "base_params": C.SVM_PARAMS,
            "ensemble_flag": getattr(calibrated, "ensemble", None),
        }

    return {
        "model": model_key,
        "status": "measured",
        "display_name": C.DISPLAY_NAMES[model_key],
        "family": "classical",
        "probability_method": probability_method,
        "hyperparameters": {
            "tfidf": C.TFIDF,
            "nb_alpha": C.NB_ALPHA if model_key == "multinomial_nb" else None,
            "logistic_regression": C.LR_PARAMS if model_key == "logreg_tfidf" else None,
            "linear_svc": svm_detail or None,
        },
        "definitions": {
            "train_loss": "log_loss of predict_proba on the training split after fit",
            "train_accuracy": "accuracy of predict() on the training split after fit",
        },
        "train_loss": train_metrics["log_loss"],
        "train_accuracy": train_metrics["accuracy"],
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "train_seconds": float(train_seconds),
        "inference": infer,
        "model_size_bytes": path_size_bytes(model_path),
        "model_path": str(model_path),
        "rss_before_fit_bytes": int(rss_before),
        "peak_rss_bytes": int(peak_rss_bytes()),
        "gpu_vram": "not measured (classical model, CPU only)",
        "vocab_size": int(len(vocab)),
        "probabilities": {
            "train": proba_train,
            "validation": proba_val,
            "test": proba_test,
        },
        "predictions": {
            "train": pred_train.astype(int),
            "validation": pred_val.astype(int),
            "test": pred_test.astype(int),
        },
    }


def load_pipeline(model_key: str):
    path = C.MODEL_DIR / model_key / "pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)
