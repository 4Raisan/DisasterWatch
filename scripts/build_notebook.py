#!/usr/bin/env python3
"""Write notebooks/disasterwatch_benchmark.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "disasterwatch_benchmark.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


cells = [
    md(
        """
# DisasterWatch benchmark

Binary classification of disaster-related tweets (CCS3356). Positive class = disaster (`target` 1). Input = tweet text.

**Colab:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all. The first code cell installs libraries and does not replace Colab's CUDA build of PyTorch. The next cell clones this repository if `src/disasterwatch` is not already on disk.

**What this notebook does, top to bottom:** download the labelled Kaggle train file from a public mirror, clean it, make one stratified split (seed 42), train Naive Bayes, logistic regression, linear SVM, `bert-base-uncased`, `distilbert-base-uncased`, and `vinai/bertweet-base`, choose an ensemble weight on the validation split only, score the held-out test split, and run LIME and SHAP.

The Kaggle competition `test.csv` is unlabelled. This notebook never downloads it and never scores it.

Practical subset used by default: 1,800 train / 300 validation / 250 test, after cleaning. To train on every cleaned labelled row with a 65/15/20 split, set `USE_PRACTICAL_SUBSET = False` in `src/disasterwatch/config.py` before the training cells. That is slower. Do not mix the two protocols in one comparison.

Fine-tuning uses 2 epochs, max length 128, batch size 8, learning rate 2e-5. Mixed precision turns on only when CUDA is available. Weights are saved under `models/` (gitignored when they are large).
"""
    ),
    md("## 1. Install"),
    code(
        """
import importlib.util
import subprocess
import sys

def pip_install(args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])

if importlib.util.find_spec("torch") is None:
    # CPU wheel only when torch is missing. On Colab, keep the preinstalled CUDA torch.
    pip_install(["torch", "--index-url", "https://download.pytorch.org/whl/cpu"])

import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))

pip_install([
    "numpy>=1.26",
    "pandas>=2.2",
    "scikit-learn>=1.5",
    "matplotlib",
    "joblib",
    "psutil",
    "transformers>=4.44",
    "accelerate",
    "safetensors",
    "lime",
    "shap",
    "emoji",
])
print("installs finished")
"""
    ),
    md(
        """
## 2. Repository and seed

Local Jupyter: run this notebook with the working directory at the DisasterWatch root, or anywhere inside the clone.

Colab: this cell clones `https://github.com/4Raisan/DisasterWatch.git` (the benchmark branch, then `main` if the branch has already been merged).
"""
    ),
    code(
        """
import os
import subprocess
import sys
from pathlib import Path

def find_root() -> Path:
    here = Path.cwd().resolve()
    for cand in [here, *here.parents]:
        if (cand / "src" / "disasterwatch" / "config.py").exists():
            return cand
    if Path("/content").exists():
        dest = Path("/content/DisasterWatch")
        url = "https://github.com/4Raisan/DisasterWatch.git"
        branch = "cursor/disasterwatch-benchmark-0949"
        if not (dest / "src" / "disasterwatch" / "config.py").exists():
            cloned = subprocess.run(
                ["git", "clone", "--branch", branch, "--single-branch", url, str(dest)]
            )
            if cloned.returncode != 0:
                subprocess.check_call(["git", "clone", "--depth", "1", url, str(dest)])
        return dest
    raise SystemExit(
        "DisasterWatch sources not found. Clone the repo and open this notebook from it."
    )

ROOT = find_root()
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print("ROOT", ROOT)

from src.disasterwatch.common import set_seed
from src.disasterwatch import config as C

set_seed(C.SEED)
print("seed", C.SEED)
print("epochs", C.EPOCHS, "max_len", C.MAX_LEN, "batch", C.BATCH_SIZE, "lr", C.LEARNING_RATE)
print("subset", C.TRAIN_N, C.VAL_N, C.TEST_N, "enabled", C.USE_PRACTICAL_SUBSET)
"""
    ),
    md(
        """
## 3. Download, clean, split

The loader refuses to continue if the file is not the 7,613-row labelled training set (4,342 / 3,271). Cleaning drops empty text, drops texts whose labels disagree, and drops duplicate texts. URLs become the token `httpurl`. Hashtags, mentions, and slang stay. Keyword and location are not features.
"""
    ),
    code(
        """
from src.disasterwatch.data import load_splits, prepare

payload = prepare()
clean = payload["cleaning"]
split = payload["split"]
print("source", payload["raw"]["source_url"])
print("raw rows", payload["raw"]["rows"], "class counts", payload["raw"]["class_counts_raw"])
print("after clean", clean["rows_after_dedup"], clean["class_counts_after_clean"])
print("conflicts removed", clean["conflicting_label_texts"], "texts;", clean["rows_removed_for_label_conflict"], "rows")
print("duplicate rows removed", clean["rows_removed_as_duplicates"])
print(split["protocol"])
for name in ("train", "validation", "test"):
    print(name, split[name])

train_df, val_df, test_df = load_splits()
inference_text = split["inference_example"]["text"]
assert set(train_df["text"]).isdisjoint(val_df["text"])
assert set(train_df["text"]).isdisjoint(test_df["text"])
assert set(val_df["text"]).isdisjoint(test_df["text"])
print("overlap check passed; inference example id", split["inference_example"]["id"])
"""
    ),
    md(
        """
## 4. Classical models

TF-IDF unigrams and bigrams (hashtags and mentions kept as tokens, no stemming, no stop-word list).

- Multinomial Naive Bayes, alpha 1.0
- Logistic regression, sklearn 1.10 `alpha=1.0` (the old `C=1`), lbfgs
- Linear SVM (`LinearSVC`) with probabilities from `CalibratedClassifierCV` (sigmoid, 3-fold, `ensemble=False`) fit on the training split only
"""
    ),
    code(
        """
from src.disasterwatch.classical import train_classical

classical_keys = ["multinomial_nb", "logreg_tfidf", "linear_svc"]
results = {}
for key in classical_keys:
    results[key] = train_classical(key, train_df, val_df, test_df, inference_text)
    test = results[key]["test_metrics"]
    print(
        key,
        "test_acc", round(test["accuracy"], 4),
        "test_f1", round(test["f1_disaster"], 4),
        "macro_f1", round(test["f1_macro"], 4),
        "auc", round(test["roc_auc"], 4),
        "train_s", round(results[key]["train_seconds"], 2),
    )
"""
    ),
    md(
        """
## 5. Fine-tune the three transformers

Real `AutoModelForSequenceClassification` fine-tunes, not frozen embeddings. A failure is printed and the notebook continues. BERTweet uses its slow tokenizer with `normalization=True` (`@USER`, `HTTPURL`).

`vinai/bertweet-base` is a gated Hugging Face repo. Accept the terms on the model page and set `HF_TOKEN` (or run `huggingface-cli login`) before this cell. A 401 is a failed download, not a score. The notebook still trains the other models.
"""
    ),
    code(
        """
from src.disasterwatch.transformer import train_transformer

for key in ["distilbert", "bert_base", "bertweet"]:
    try:
        results[key] = train_transformer(key, train_df, val_df, test_df, inference_text)
        test = results[key]["test_metrics"]
        print(
            key,
            "test_acc", round(test["accuracy"], 4),
            "test_f1", round(test["f1_disaster"], 4),
            "train_loss", round(results[key]["train_loss"], 4),
            "train_s", round(results[key]["train_seconds"], 1),
            "device", results[key]["hyperparameters"]["device"],
            "amp", results[key]["hyperparameters"]["mixed_precision"],
        )
    except Exception as exc:
        results[key] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        print("FAILED", key, results[key]["error"])
"""
    ),
    md(
        """
## 6. Ensemble

DistilBERT and BERTweet soft vote. The weight grid (step 0.1) is scored on **validation macro-F1 only**. The chosen weight is then applied to the test set once.
"""
    ),
    code(
        """
import time
from src.disasterwatch.ensemble import blend, evaluate_frozen, save_weight_file, select_weights

if results.get("distilbert", {}).get("status") == "measured" and results.get("bertweet", {}).get("status") == "measured":
    t0 = time.perf_counter()
    chosen, grid = select_weights(
        val_df["target"].to_numpy(),
        results["distilbert"]["probabilities"]["validation"],
        results["bertweet"]["probabilities"]["validation"],
    )
    search_seconds = time.perf_counter() - t0
    blended = {
        split_name: blend(
            results["distilbert"]["probabilities"][split_name],
            results["bertweet"]["probabilities"][split_name],
            chosen["distilbert_weight"],
        )
        for split_name in ("train", "validation", "test")
    }
    results["ensemble"] = evaluate_frozen(
        train_df, val_df, test_df, blended, chosen, grid, search_seconds
    )
    save_weight_file(chosen)
    test = results["ensemble"]["test_metrics"]
    print("chosen", chosen)
    print(
        "ensemble test_acc", round(test["accuracy"], 4),
        "test_f1", round(test["f1_disaster"], 4),
        "macro_f1", round(test["f1_macro"], 4),
    )
else:
    print("Ensemble not run: both fine-tunes must finish. DistilBERT:", results.get("distilbert", {}).get("status") or results.get("distilbert", {}).get("error"))
    print("BERTweet:", results.get("bertweet", {}).get("status") or results.get("bertweet", {}).get("error"))
"""
    ),
    md("## 7. Held-out comparison"),
    code(
        """
import pandas as pd

rows = []
for key, result in results.items():
    test = result.get("test_metrics") or {}
    rows.append({
        "model": key,
        "status": result.get("status", "failed"),
        "train_accuracy": result.get("train_accuracy"),
        "train_loss": result.get("train_loss"),
        "val_accuracy": (result.get("validation_metrics") or {}).get("accuracy"),
        "test_accuracy": test.get("accuracy"),
        "test_f1_disaster": test.get("f1_disaster"),
        "test_f1_macro": test.get("f1_macro"),
        "test_roc_auc": test.get("roc_auc"),
        "fp": test.get("fp"),
        "fn": test.get("fn"),
        "train_seconds": result.get("train_seconds"),
        "infer_ms": None if not (result.get("inference") or {}).get("median_seconds") else 1000 * result["inference"]["median_seconds"],
    })
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv("results/colab_summary.csv", index=False)
print("wrote results/colab_summary.csv")
"""
    ),
    md(
        """
## 8. Explanations

LIME on logistic regression, LIME on DistilBERT if that fine-tune exists, LIME on the ensemble `predict_proba` if both members exist, plus SHAP `LinearExplainer` and the logistic coefficients. Tweets are chosen from the held-out test split only. If a transformer was not trained, that LIME block records the failure and does not invent weights.
"""
    ),
    code(
        """
from src.disasterwatch.xai import run_xai

weight = None
if results.get("ensemble", {}).get("status") == "measured":
    weight = results["ensemble"]["hyperparameters"]["chosen"]["distilbert_weight"]
xai = run_xai(train_df, test_df, weight)
for key, block in xai["methods"].items():
    print(key, block.get("status"), "seconds", block.get("total_seconds") or block.get("seconds"))
print("examples", [(ex["id"], ex["reason"]) for ex in xai["examples"]])
print("artifacts under results/xai/")
"""
    ),
    md(
        """
## 9. Artifacts

- `models/<name>/` — joblib pipelines or Hugging Face `save_pretrained` folders. These are gitignored. Reload them locally; do not commit multi-hundred-MB weight files.
- `results/split.json` — ids and text hashes for the shared split.
- `results/xai/` — LIME HTML/PNG, SHAP, coefficients.
- `results/colab_summary.csv` — the table printed above.

To rebuild the charts and the long report on a machine that has the project store mounted, run `python scripts/build_report.py`.
"""
    ),
]


def main() -> None:
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # Clear outputs so the file does not carry stale or fabricated execution results.
    nbf.write(notebook, OUT)
    print(OUT, "cells", len(cells))


if __name__ == "__main__":
    main()
