#!/usr/bin/env python3
"""Run the full local benchmark.

Finished models are skipped when results/partial/<model>.json has status measured,
unless --force is passed. Transformer failures are recorded and do not stop the
classical models. The Kaggle unlabelled test file is never used.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.disasterwatch import config as C
from src.disasterwatch.common import read_json, set_seed
from src.disasterwatch.data import load_splits, prepare


def _already_measured(model_key: str) -> bool:
    path = C.PARTIAL_DIR / f"{model_key}.json"
    if not path.exists():
        return False
    payload = read_json(path)
    return payload.get("status") == "measured"


def _run_model(model_key: str, force: bool) -> None:
    if not force and _already_measured(model_key):
        print(f"[skip] {model_key} already measured", flush=True)
        return
    cmd = [sys.executable, str(ROOT / "scripts" / "train_one.py"), "--model", model_key]
    print(f"[run] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=False)


def _run_xai() -> None:
    from src.disasterwatch.xai import run_xai

    train_df, _val, test_df = load_splits()
    weight = None
    ensemble_path = C.PARTIAL_DIR / "ensemble.json"
    if ensemble_path.exists():
        payload = read_json(ensemble_path)
        if payload.get("status") == "measured":
            chosen = (payload.get("hyperparameters") or {}).get("chosen") or {}
            weight = chosen.get("distilbert_weight")
    run_xai(train_df, test_df, weight)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Retrain even if a measured result exists")
    parser.add_argument("--skip-xai", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    set_seed(C.SEED)
    prepare()
    if not args.skip_train:
        for model_key in C.MODEL_ORDER:
            _run_model(model_key, force=args.force)
    if not args.skip_xai:
        _run_xai()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_report.py")], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
