#!/usr/bin/env python3
"""Assemble results/metrics.json, charts, and the store report from finished runs."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.disasterwatch import config as C
from src.disasterwatch.common import gpu_status, read_json, resolve_store, write_json
from src.disasterwatch.plots import write_charts
from src.disasterwatch.reporting import render_report


def environment() -> dict:
    import psutil

    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "ram_total_bytes": int(psutil.virtual_memory().total),
        "cuda": gpu_status(),
    }
    for module_name in ("numpy", "pandas", "sklearn", "torch", "transformers", "shap", "lime"):
        try:
            module = __import__(module_name)
            env[module_name] = getattr(module, "__version__", "present")
        except Exception as exc:
            env[module_name] = f"not imported ({type(exc).__name__}: {exc})"
    return env


def load_models() -> list[dict]:
    models = []
    for key in C.MODEL_ORDER:
        path = C.PARTIAL_DIR / f"{key}.json"
        if path.exists():
            models.append(read_json(path))
        else:
            models.append(
                {
                    "model": key,
                    "status": "not_run",
                    "display_name": C.DISPLAY_NAMES[key],
                    "error": "No results file. The training process did not start or did not write a partial result.",
                }
            )
    return models


def main() -> None:
    split_payload = read_json(C.SPLIT_JSON) if C.SPLIT_JSON.exists() else {}
    models = load_models()
    xai = {}
    xai_path = C.XAI_DIR / "xai.json"
    if xai_path.exists():
        xai = read_json(xai_path)
    commentary_path = C.XAI_DIR / "commentary.md"
    commentary = commentary_path.read_text(encoding="utf-8") if commentary_path.exists() else ""
    recommendation_path = C.RESULTS_DIR / "recommendation.md"
    recommendation = (
        recommendation_path.read_text(encoding="utf-8").strip()
        if recommendation_path.exists()
        else "Recommendation was not written yet."
    )
    streamlit_path = C.RESULTS_DIR / "streamlit_check.json"
    streamlit = read_json(streamlit_path) if streamlit_path.exists() else {
        "summary": "not run",
    }
    metrics = {
        "dataset": {
            "raw": split_payload.get("raw", {}),
            "cleaning": split_payload.get("cleaning", {}),
            "split": split_payload.get("split", {}),
            "features": split_payload.get("features", {}),
        },
        "environment": environment(),
        "hyperparameters": {
            "seed": C.SEED,
            "practical_subset": C.USE_PRACTICAL_SUBSET,
            "train_n": C.TRAIN_N,
            "val_n": C.VAL_N,
            "test_n": C.TEST_N,
            "tfidf": C.TFIDF,
            "nb_alpha": C.NB_ALPHA,
            "logistic_regression": C.LR_PARAMS,
            "linear_svc": C.SVM_PARAMS,
            "svm_calibration": C.SVM_CALIBRATION,
            "transformer_models": C.TRANSFORMER_MODELS,
            "epochs": C.EPOCHS,
            "max_length": C.MAX_LEN,
            "batch_size": C.BATCH_SIZE,
            "learning_rate": C.LEARNING_RATE,
            "weight_decay": C.WEIGHT_DECAY,
            "warmup_ratio": C.WARMUP_RATIO,
            "max_grad_norm": C.MAX_GRAD_NORM,
            "mixed_precision": "fp16 autocast only when CUDA is available; otherwise fp32",
            "ensemble_grid_step": C.ENSEMBLE_GRID_STEP,
            "decision_threshold": C.THRESHOLD,
        },
        "models": models,
        "xai": xai,
        "streamlit": streamlit,
        "recommendation": recommendation,
    }
    write_json(C.METRICS_JSON, metrics)

    store = resolve_store()
    media = store / "media"
    docs = store / "docs"
    media.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    figure_paths = write_charts(models, C.FIG_DIR)
    copied = []
    for path in figure_paths:
        dest = media / path.name
        shutil.copy2(path, dest)
        copied.append(dest)

    extra = []
    for name in (
        "logreg_coefficients.png",
        "shap_logreg_example.png",
    ):
        src = C.XAI_DIR / name
        if src.exists() and src.stat().st_size > 0:
            dest = media / name
            shutil.copy2(src, dest)
            extra.append(dest)
    # A few LIME plots, if they exist, so the report is not only tables.
    lime_pngs = sorted(C.XAI_DIR.glob("lime_*.png"))[:4]
    for src in lime_pngs:
        if src.stat().st_size > 0:
            dest = media / src.name
            shutil.copy2(src, dest)
            extra.append(dest)

    report = render_report(metrics, copied, commentary=commentary, extra_images=extra)
    report_path = docs / "disasterwatch-benchmark.md"
    report_path.write_text(report, encoding="utf-8")
    repo_report = report
    for path in copied + extra:
        if path.name in {item.name for item in figure_paths}:
            relative = f"results/figures/{path.name}"
        else:
            relative = f"results/xai/{path.name}"
        repo_report = repo_report.replace(str(path), relative)
    if repo_report.startswith("---\n"):
        end = repo_report.find("\n---\n", 4)
        if end != -1:
            repo_report = repo_report[end + 5 :]
    (C.RESULTS_DIR / "BENCHMARK.md").write_text(repo_report, encoding="utf-8")
    print(f"wrote {C.METRICS_JSON}")
    print(f"wrote {report_path}")
    for path in copied + extra:
        print(f"chart {path} bytes={path.stat().st_size}")


if __name__ == "__main__":
    main()
