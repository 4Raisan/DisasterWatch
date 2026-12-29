"""Fine-tune encoder classifiers. No frozen-embedding shortcut."""

from __future__ import annotations

import gc
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from .common import gpu_status, path_size_bytes, peak_rss_bytes, rss_bytes, set_seed
from .metrics import classification_report, predict_from_proba

os.environ.setdefault("HF_HOME", str(C.HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")


def _load_tokenizer(hf_name: str):
    from transformers import AutoTokenizer

    if hf_name == "vinai/bertweet-base":
        tokenizer = AutoTokenizer.from_pretrained(
            hf_name,
            use_fast=False,
            normalization=True,
        )
        meta = {
            "class": type(tokenizer).__name__,
            "use_fast": False,
            "normalization": True,
            "note": (
                "BERTweet slow tokenizer with normalization=True. Mentions become @USER. "
                "Tokens that start with 'http' (including the shared 'httpurl' replacement) "
                "become HTTPURL. Hashtags are kept."
            ),
        }
        return tokenizer, meta
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    meta = {
        "class": type(tokenizer).__name__,
        "use_fast": True,
        "normalization": False,
        "note": "AutoTokenizer defaults. Uncased models lowercase inside the tokenizer.",
    }
    return tokenizer, meta


def _param_groups(model):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith("bias") or "LayerNorm.weight" in name or "layer_norm.weight" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": C.WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@torch.inference_mode()
def positive_proba(model, tokenizer, texts, device, batch_size: int = 16) -> np.ndarray:
    model.eval()
    texts = [str(t) for t in texts]
    if not texts:
        return np.zeros((0,), dtype=np.float64)
    out = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            truncation=True,
            padding=True,
            max_length=C.MAX_LEN,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, 1]
        out.append(probs.detach().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def _time_one(model, tokenizer, text: str, device) -> dict:
    for _ in range(C.INFERENCE_WARMUP):
        positive_proba(model, tokenizer, [text], device, batch_size=1)
    samples = []
    for _ in range(C.INFERENCE_REPEATS):
        t0 = time.perf_counter()
        positive_proba(model, tokenizer, [text], device, batch_size=1)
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
        "note": "Timed on CPU after moving the trained model to CPU, even if training used CUDA.",
    }


def _train_once(model_key: str, hf_name: str, train, val, test, inference_text: str, batch_size: int) -> dict:
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    set_seed(C.SEED)
    torch.set_num_threads(os.cpu_count() or 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    rss_before = rss_bytes()

    tokenizer, tokenizer_meta = _load_tokenizer(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name,
        num_labels=2,
        id2label={0: "not_disaster", 1: "disaster"},
        label2id={"not_disaster": 0, "disaster": 1},
        low_cpu_mem_usage=True,
    )
    model.to(device)
    rss_after_load = rss_bytes()

    def encode(frame):
        encoded = tokenizer(
            frame["text"].astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=C.MAX_LEN,
            return_tensors="pt",
        )
        labels = torch.tensor(frame["target"].to_numpy(), dtype=torch.long)
        return TensorDataset(encoded["input_ids"], encoded["attention_mask"], labels)

    train_ds = encode(train)
    generator = torch.Generator()
    generator.manual_seed(C.SEED)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(_param_groups(model), lr=C.LEARNING_RATE)
    total_steps = C.EPOCHS * len(loader)
    warmup_steps = int(C.WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    t0 = time.perf_counter()
    for epoch in range(C.EPOCHS):
        model.train()
        loss_sum = 0.0
        correct = 0
        seen = 0
        for step, (input_ids, attention_mask, labels) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = output.loss
                if not math.isfinite(float(loss.item())):
                    raise RuntimeError(f"non-finite loss at epoch {epoch + 1} step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = output.loss
                if not math.isfinite(float(loss.item())):
                    raise RuntimeError(f"non-finite loss at epoch {epoch + 1} step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
                optimizer.step()
            scheduler.step()
            batch_n = int(labels.size(0))
            preds = output.logits.argmax(dim=-1)
            loss_sum += float(loss.item()) * batch_n
            correct += int((preds == labels).sum().item())
            seen += batch_n
            if step == 1 or step % 25 == 0:
                print(
                    f"[{model_key}] epoch {epoch + 1}/{C.EPOCHS} step {step}/{len(loader)} "
                    f"loss {loss.item():.4f}",
                    flush=True,
                )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(loss_sum / seen),
                "train_accuracy_dropout_on": float(correct / seen),
                "examples": int(seen),
            }
        )
        print(
            f"[{model_key}] finished epoch {epoch + 1}: "
            f"loss {history[-1]['train_loss']:.4f} "
            f"acc {history[-1]['train_accuracy_dropout_on']:.4f}",
            flush=True,
        )
    train_seconds = time.perf_counter() - t0
    if len(history) != C.EPOCHS:
        raise RuntimeError(f"Expected {C.EPOCHS} epochs, finished {len(history)}")

    # Free optimizer state before the eval passes.
    del optimizer, scheduler, scaler, loader, train_ds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def evaluate(frame):
        proba = positive_proba(model, tokenizer, frame["text"].tolist(), device, batch_size=16)
        pred = predict_from_proba(proba, C.THRESHOLD)
        return proba, pred, classification_report(frame["target"], pred, proba)

    proba_train, pred_train, train_eval = evaluate(train)
    proba_val, pred_val, val_metrics = evaluate(val)
    proba_test, pred_test, test_metrics = evaluate(test)

    # CPU inference, including when training was on GPU.
    model.to("cpu")
    infer = _time_one(model, tokenizer, inference_text, torch.device("cpu"))

    out_dir = C.MODEL_DIR / model_key
    if out_dir.exists():
        for child in out_dir.iterdir():
            if child.is_file():
                child.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    last = history[-1]
    return {
        "model": model_key,
        "status": "measured",
        "display_name": C.DISPLAY_NAMES[model_key],
        "family": "transformer",
        "hf_name": hf_name,
        "probability_method": "softmax over the two-class head; positive class is index 1",
        "hyperparameters": {
            "pretrained": hf_name,
            "epochs": C.EPOCHS,
            "max_length": C.MAX_LEN,
            "batch_size": batch_size,
            "learning_rate": C.LEARNING_RATE,
            "weight_decay": C.WEIGHT_DECAY,
            "warmup_ratio": C.WARMUP_RATIO,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "max_grad_norm": C.MAX_GRAD_NORM,
            "optimizer": "torch.optim.AdamW",
            "scheduler": "linear warmup then linear decay",
            "mixed_precision": bool(use_amp),
            "precision": "fp16 autocast" if use_amp else "fp32",
            "device": str(device),
            "threshold": C.THRESHOLD,
            "tokenizer": tokenizer_meta,
            "early_stopping": False,
            "weights_used": "final epoch (no epoch was selected on the test set)",
        },
        "definitions": {
            "train_loss": "mean cross-entropy over training examples in the last epoch, dropout on",
            "train_accuracy": "argmax accuracy over the same last-epoch forwards, dropout on",
            "train_accuracy_eval_mode": "full training-split pass after the last epoch, dropout off",
        },
        "epoch_history": history,
        "train_loss": last["train_loss"],
        "train_accuracy": last["train_accuracy_dropout_on"],
        "train_accuracy_eval_mode": train_eval["accuracy"],
        "train_metrics_eval_mode": train_eval,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "train_seconds": float(train_seconds),
        "train_seconds_scope": (
            "Wall clock of the fine-tuning loop only. Pretrained-weight download and the "
            "post-training eval/inference passes are excluded."
        ),
        "inference": infer,
        "model_size_bytes": path_size_bytes(out_dir),
        "model_path": str(out_dir),
        "rss_before_load_bytes": int(rss_before),
        "rss_after_load_bytes": int(rss_after_load),
        "peak_rss_bytes": int(peak_rss_bytes()),
        "gpu": gpu_status(),
        "finished_epochs": len(history),
        "probabilities": {"train": proba_train, "validation": proba_val, "test": proba_test},
        "predictions": {
            "train": pred_train.astype(int),
            "validation": pred_val.astype(int),
            "test": pred_test.astype(int),
        },
    }


def train_transformer(model_key: str, train, val, test, inference_text: str) -> dict:
    hf_name = C.TRANSFORMER_MODELS[model_key]
    attempts = []
    last_error: Exception | None = None
    for batch_size in (C.BATCH_SIZE, C.BATCH_SIZE_RETRY):
        try:
            result = _train_once(model_key, hf_name, train, val, test, inference_text, batch_size)
            if attempts:
                result["batch_size_retries"] = attempts
            return result
        except (RuntimeError, MemoryError) as exc:
            message = f"{type(exc).__name__}: {exc}"
            oom = isinstance(exc, MemoryError) or "out of memory" in message.lower()
            attempts.append({"batch_size": batch_size, "error": message, "oom": oom})
            last_error = exc
            gc.collect()
            if not oom:
                raise
            print(f"[{model_key}] OOM at batch size {batch_size}; retrying if another size remains", flush=True)
    assert last_error is not None
    raise last_error


def load_finetuned(model_key: str, device: torch.device | None = None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = C.MODEL_DIR / model_key
    if not (path / "config.json").exists():
        raise FileNotFoundError(path)
    device = device or torch.device("cpu")
    if model_key == "bertweet":
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False, normalization=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.to(device)
    model.eval()
    return model, tokenizer, device
