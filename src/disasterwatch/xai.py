"""LIME, SHAP, and logistic-regression coefficients on held-out tweets only."""

from __future__ import annotations

import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .common import set_seed, write_json

DISASTER_WORDS = (
    r"\b(?:earthquake|wildfire|flood|flooding|evacuat\w*|hurricane|tornado|tsunami|"
    r"fire|crash|disaster|emergency|bomb|attack|ablaze|storm|collapse|derail)\b"
)
SLANG = r"\b(?:lol|lmao|wtf|omg|gonna|wanna|idk|smh|ain't|aint|hahaha|haha)\b"
JOKE = r"\b(?:lol|lmao|haha|joke|movie|film|trailer)\b"


def _contains(series: pd.Series, pattern: str) -> pd.Series:
    return series.str.contains(pattern, case=False, regex=True, na=False)


def _score_words(text: str, weights: dict[str, int]) -> int:
    lowered = text.lower()
    return sum(points for word, points in weights.items() if word in lowered)


def select_examples(test_df: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """6–8 real held-out tweets. Selection never looks outside the test split."""
    notes: list[str] = []
    selected: list[dict] = []
    used: set[int] = set()

    def take(mask: pd.Series, reason: str, n: int, score_fn) -> int:
        pool = test_df.loc[mask & ~test_df["id"].isin(used)].copy()
        if pool.empty:
            notes.append(f"No held-out test tweet matched the rule for: {reason}")
            return 0
        pool = pool.assign(_score=pool["text"].map(score_fn), _len=pool["text"].str.len())
        pool = pool.sort_values(["_score", "_len", "id"], ascending=[False, False, True])
        got = 0
        for row in pool.itertuples(index=False):
            selected.append(
                {
                    "id": int(row.id),
                    "target": int(row.target),
                    "text": str(row.text),
                    "n_chars": len(str(row.text)),
                    "reason": reason,
                }
            )
            used.add(int(row.id))
            got += 1
            if got >= n:
                break
        return got

    text = test_df["text"]
    target = test_df["target"]
    disaster_weights = {
        "killed": 5,
        "wildfire": 4,
        "hurricane": 4,
        "earthquake": 4,
        "tornado": 4,
        "flood": 3,
        "derail": 3,
        "evacuat": 2,
        "collapse": 2,
        "hinata": -10,
        "kakarotto": -10,
    }
    take(
        (target == 1) & _contains(text, DISASTER_WORDS) & ~_contains(text, JOKE),
        "actual disaster description",
        2,
        lambda raw: _score_words(raw, disaster_weights),
    )
    take(
        (target == 0) & _contains(text, r"ablaze"),
        "figurative or non-disaster ablaze",
        1,
        lambda raw: _score_words(raw, {"sky": 5, "sunset": 5, "ablaze": 1, "wildfire": -3}),
    )
    take(
        _contains(text, SLANG),
        "slang",
        1,
        lambda raw: _score_words(raw, {"lol": 3, "lmao": 3, "omg": 2, "collapse": 2, "crash": 2, "wanna": 1}),
    )
    take(
        text.str.count("#") >= 2,
        "hashtags",
        1,
        lambda raw: min(raw.count("#"), 3) + (5 if re_bomb(raw) else 0),
    )
    take(
        (target == 0) & _contains(text, r"\b(?:fire|flood|crash|disaster|emergency|bomb|attack|ablaze)\b"),
        "misleading or ambiguous disaster wording",
        1,
        lambda raw: _score_words(raw, {"flood": 3, "fire": 2, "crash": 2, "bomb": 2, "disaster": 2, "ablaze": 2}),
    )
    earthquake_zero = take(
        (target == 0) & _contains(text, r"earthquake"),
        "non-disaster use of earthquake",
        1,
        lambda raw: len(raw),
    )
    if earthquake_zero == 0:
        take(
            (target == 1) & _contains(text, r"earthquake"),
            "earthquake wording (no not-disaster earthquake tweet is in this test split)",
            1,
            lambda raw: len(raw),
        )
    if len(selected) < 6:
        take(
            _contains(text, DISASTER_WORDS),
            "additional disaster-keyword test tweet",
            6 - len(selected),
            lambda raw: _score_words(raw, disaster_weights),
        )
    return selected[:8], notes


def re_bomb(raw: str) -> bool:
    return bool(re.search(r"bomb|fire|flood|crash", raw, flags=re.IGNORECASE))


def _lime_rows(explainer, texts_meta: list[dict], predict_fn, num_samples: int, stem: str) -> list[dict]:
    rows = []
    for meta in texts_meta:
        t0 = time.perf_counter()
        explanation = explainer.explain_instance(
            meta["text"],
            predict_fn,
            num_features=12,
            num_samples=num_samples,
            labels=(1,),
        )
        seconds = time.perf_counter() - t0
        weights = [{"token": tok, "weight": float(w)} for tok, w in explanation.as_list(label=1)]
        html_path = C.XAI_DIR / f"{stem}_{meta['id']}.html"
        png_path = C.XAI_DIR / f"{stem}_{meta['id']}.png"
        explanation.save_to_file(str(html_path))
        fig = explanation.as_pyplot_figure(label=1)
        fig.tight_layout()
        fig.savefig(png_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        pred = predict_fn([meta["text"]])[0]
        rows.append(
            {
                "id": meta["id"],
                "target": meta["target"],
                "reason": meta["reason"],
                "text": meta["text"],
                "seconds": float(seconds),
                "num_samples": num_samples,
                "predicted_positive_probability": float(pred[1]),
                "predicted_label": int(pred[1] >= C.THRESHOLD),
                "top_weights_for_disaster_class": weights,
                "html": str(html_path),
                "png": str(png_path),
            }
        )
        print(f"[xai] {stem} id={meta['id']} {seconds:.2f}s", flush=True)
    return rows


def lime_logistic(examples: list[dict]) -> dict:
    from lime.lime_text import LimeTextExplainer

    from .classical import load_pipeline

    set_seed(C.SEED)
    pipe = load_pipeline("logreg_tfidf")
    explainer = LimeTextExplainer(
        class_names=["not_disaster", "disaster"],
        random_state=C.SEED,
        bow=True,
    )

    def predict_fn(texts):
        return pipe.predict_proba(list(texts))

    t0 = time.perf_counter()
    rows = _lime_rows(explainer, examples, predict_fn, C.LIME_LR_SAMPLES, "lime_logreg")
    return {
        "status": "measured",
        "model": "logreg_tfidf",
        "num_samples": C.LIME_LR_SAMPLES,
        "total_seconds": float(time.perf_counter() - t0),
        "examples": rows,
    }


def lime_transformer(examples: list[dict], model_key: str = "distilbert") -> dict:
    import torch
    from lime.lime_text import LimeTextExplainer

    from .transformer import load_finetuned, positive_proba

    set_seed(C.SEED)
    model, tokenizer, device = load_finetuned(model_key, torch.device("cpu"))
    explainer = LimeTextExplainer(
        class_names=["not_disaster", "disaster"],
        random_state=C.SEED,
        bow=True,
    )

    def predict_fn(texts):
        positive = positive_proba(model, tokenizer, list(texts), device, batch_size=16)
        return np.column_stack([1.0 - positive, positive])

    t0 = time.perf_counter()
    rows = _lime_rows(explainer, examples, predict_fn, C.LIME_TRANSFORMER_SAMPLES, f"lime_{model_key}")
    return {
        "status": "measured",
        "model": model_key,
        "num_samples": C.LIME_TRANSFORMER_SAMPLES,
        "total_seconds": float(time.perf_counter() - t0),
        "examples": rows,
    }


def lime_ensemble(examples: list[dict], distilbert_weight: float) -> dict:
    import torch
    from lime.lime_text import LimeTextExplainer

    from .transformer import load_finetuned, positive_proba

    set_seed(C.SEED)
    model_a, tok_a, device = load_finetuned("distilbert", torch.device("cpu"))
    model_b, tok_b, _ = load_finetuned("bertweet", torch.device("cpu"))
    explainer = LimeTextExplainer(
        class_names=["not_disaster", "disaster"],
        random_state=C.SEED,
        bow=True,
    )

    def predict_fn(texts):
        p1 = positive_proba(model_a, tok_a, list(texts), device, batch_size=8)
        p2 = positive_proba(model_b, tok_b, list(texts), device, batch_size=8)
        positive = distilbert_weight * p1 + (1.0 - distilbert_weight) * p2
        return np.column_stack([1.0 - positive, positive])

    t0 = time.perf_counter()
    rows = _lime_rows(explainer, examples, predict_fn, C.LIME_ENSEMBLE_SAMPLES, "lime_ensemble")
    return {
        "status": "measured",
        "model": "ensemble",
        "distilbert_weight": distilbert_weight,
        "num_samples": C.LIME_ENSEMBLE_SAMPLES,
        "total_seconds": float(time.perf_counter() - t0),
        "examples": rows,
    }


def coefficients_and_shap(train_df: pd.DataFrame, examples: list[dict]) -> dict:
    import shap

    from .classical import load_pipeline

    set_seed(C.SEED)
    pipe = load_pipeline("logreg_tfidf")
    vectorizer = pipe.named_steps["tfidf"]
    classifier = pipe.named_steps["clf"]
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    coef = np.asarray(classifier.coef_).ravel()

    t0 = time.perf_counter()
    order = np.argsort(coef)
    negative_idx = order[:15]
    positive_idx = order[-15:][::-1]

    def pack(indices):
        return [
            {"ngram": str(feature_names[i]), "coefficient": float(coef[i])}
            for i in indices
        ]

    coefficient_seconds = time.perf_counter() - t0
    coefficient_payload = {
        "status": "measured",
        "model": "logreg_tfidf",
        "seconds": float(coefficient_seconds),
        "top_positive_disaster": pack(positive_idx),
        "top_negative_disaster": pack(negative_idx),
        "note": "Coefficients are in TF-IDF n-gram space (1-2 grams), not raw token space.",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, indices, title, color in (
        (axes[0], positive_idx[::-1], "Top positive coefficients", "#9b2226"),
        (axes[1], negative_idx[::-1], "Top negative coefficients", "#1d3557"),
    ):
        ax.barh([feature_names[i] for i in indices], coef[indices], color=color)
        ax.set_title(title)
        ax.set_xlabel("logistic coefficient")
    fig.tight_layout()
    coef_png = C.XAI_DIR / "logreg_coefficients.png"
    fig.savefig(coef_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    coefficient_payload["png"] = str(coef_png)

    shap_payload: dict
    try:
        background_text = train_df["text"].astype(str).tolist()[: C.SHAP_BACKGROUND]
        background = vectorizer.transform(background_text)
        if hasattr(background, "toarray"):
            background = background.toarray()
        t1 = time.perf_counter()
        masker = shap.maskers.Independent(background, max_samples=min(40, len(background)))
        explainer = shap.LinearExplainer(classifier, masker)
        per_example = []
        for meta in examples:
            row = vectorizer.transform([meta["text"]])
            if hasattr(row, "toarray"):
                row = row.toarray()
            t_ex = time.perf_counter()
            explanation = explainer(row)
            values = np.asarray(explanation.values)[0]
            nz = np.flatnonzero(values)
            if len(nz) == 0:
                top = []
            else:
                ranked = nz[np.argsort(np.abs(values[nz]))[::-1][:12]]
                top = [
                    {"ngram": str(feature_names[i]), "shap": float(values[i])}
                    for i in ranked
                ]
            per_example.append(
                {
                    "id": meta["id"],
                    "target": meta["target"],
                    "reason": meta["reason"],
                    "text": meta["text"],
                    "seconds": float(time.perf_counter() - t_ex),
                    "top_shap": top,
                }
            )
        shap_seconds = time.perf_counter() - t1
        if per_example and per_example[0]["top_shap"]:
            first = per_example[0]
            labels = [item["ngram"] for item in first["top_shap"]][::-1]
            vals = [item["shap"] for item in first["top_shap"]][::-1]
            fig, ax = plt.subplots(figsize=(8, 4.8))
            colors = ["#9b2226" if v > 0 else "#1d3557" for v in vals]
            ax.barh(labels, vals, color=colors)
            ax.set_xlabel("SHAP value (disaster class)")
            ax.set_title(f"SHAP LinearExplainer, test id {first['id']}")
            fig.tight_layout()
            shap_png = C.XAI_DIR / "shap_logreg_example.png"
            fig.savefig(shap_png, dpi=140, bbox_inches="tight")
            plt.close(fig)
        else:
            shap_png = None
        shap_payload = {
            "status": "measured",
            "model": "logreg_tfidf",
            "explainer": "shap.LinearExplainer",
            "shap_version": shap.__version__,
            "background_rows": int(len(background_text)),
            "total_seconds": float(shap_seconds),
            "png": str(shap_png) if shap_png else None,
            "examples": per_example,
            "note": "Local SHAP values are in the same TF-IDF n-gram space as the coefficients.",
        }
    except Exception as exc:
        shap_payload = {
            "status": "failed",
            "model": "logreg_tfidf",
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(f"[xai] SHAP failed: {shap_payload['error']}", flush=True)

    return {"coefficients": coefficient_payload, "shap": shap_payload}


def run_xai(train_df: pd.DataFrame, test_df: pd.DataFrame, ensemble_weight: float | None) -> dict:
    C.XAI_DIR.mkdir(parents=True, exist_ok=True)
    examples, notes = select_examples(test_df)
    payload: dict = {
        "split": "heldout_test only",
        "selection_notes": notes,
        "examples": examples,
        "methods": {},
    }
    write_json(C.XAI_DIR / "examples.json", {"examples": examples, "selection_notes": notes})
    try:
        payload["methods"]["lime_logreg"] = lime_logistic(examples)
    except Exception as exc:
        payload["methods"]["lime_logreg"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        print(f"[xai] LIME logistic failed: {exc}", flush=True)
    linear = coefficients_and_shap(train_df, examples)
    payload["methods"]["coefficients"] = linear["coefficients"]
    payload["methods"]["shap_logreg"] = linear["shap"]

    distil_ready = (C.MODEL_DIR / "distilbert" / "config.json").exists()
    bertweet_ready = (C.MODEL_DIR / "bertweet" / "config.json").exists()
    if distil_ready:
        try:
            payload["methods"]["lime_distilbert"] = lime_transformer(examples, "distilbert")
        except Exception as exc:
            payload["methods"]["lime_distilbert"] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    else:
        payload["methods"]["lime_distilbert"] = {
            "status": "not_run",
            "error": "DistilBERT was not fine-tuned, so LIME was not run on it.",
        }
    if distil_ready and bertweet_ready and ensemble_weight is not None:
        try:
            payload["methods"]["lime_ensemble"] = lime_ensemble(examples, ensemble_weight)
        except Exception as exc:
            payload["methods"]["lime_ensemble"] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    else:
        payload["methods"]["lime_ensemble"] = {
            "status": "not_run",
            "error": "Ensemble LIME needs both fine-tuned members and a frozen validation weight.",
        }
    # JSON copy without relying on numpy types. The method payloads are already plain Python.
    write_json(C.XAI_DIR / "xai.json", payload)
    return payload
