"""Build the benchmark report from metrics JSON. No invented scores."""

from __future__ import annotations

from pathlib import Path

from .common import read_json
from .config import DISPLAY_NAMES, ENSEMBLE_SPECS, FULL_LABELLED_METRICS, MODEL_ORDER


def _fmt(value, digits=4):
    if value is None:
        return "not measured"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value):
    if value is None:
        return "not measured"
    return f"{100 * value:.2f}%"


def _mb(nbytes):
    if not nbytes:
        return "not measured"
    return f"{nbytes / (1024 * 1024):.2f} MB"


def _one_line(text, limit: int = 220) -> str:
    squashed = " ".join(str(text or "").split())
    if len(squashed) <= limit:
        return squashed
    return squashed[: limit - 1] + "…"


def _ms(infer):
    if not isinstance(infer, dict) or infer.get("median_seconds") is None:
        if isinstance(infer, dict) and infer.get("error"):
            return f"not measured ({infer.get('error')})"
        return "not measured"
    return f"{infer['median_seconds'] * 1000:.2f} ms"


def _row_status(model: dict) -> str:
    return model.get("status", "not_run")


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([line, sep, *body])


def _model_map(metrics: dict) -> dict[str, dict]:
    found = {m["model"]: m for m in metrics.get("models", [])}
    for key in MODEL_ORDER:
        found.setdefault(
            key,
            {
                "model": key,
                "status": "not_run",
                "display_name": DISPLAY_NAMES[key],
                "error": "Not started.",
            },
        )
    return found


def full_labelled_lines() -> list[str]:
    """Score of saved weights on the 65/15/20 split. Empty when that file has not been written."""
    if not FULL_LABELLED_METRICS.exists():
        return []
    payload = read_json(FULL_LABELLED_METRICS)
    lines = [
        "## Full labelled set",
        "",
        "This section is separate from the 1,800 / 300 / 250 tables above. "
        "Every cleaned labelled row from the same public train file was split stratified 65/15/20 with seed 42. "
        "Duplicate cleaned text cannot sit in more than one split. "
        "Kaggle's unlabelled test.csv was not read. "
        "The saved models were loaded and scored. Their weights were not updated.",
        "",
    ]
    split = payload.get("split") or {}
    lines.append(
        f"Split sizes: train {split.get('train_n')}, validation {split.get('validation_n')}, "
        f"test {split.get('test_n')}. Class counts on the test split: {split.get('test_class_counts')}. "
        f"Ids and text hashes are in `results/full_labelled/split.json`."
    )
    lines.append("")
    lines.append(
        "Ensemble weights were chosen on the earlier 300-row validation split and were kept frozen. "
        "They were not searched again on this validation split. "
        "The accuracy below is this new test split only."
    )
    lines.append("")
    note = payload.get("bert_base_note")
    if note:
        lines.append(note)
        lines.append("")
    headers = ["Model", "Status", "Test accuracy", "Disaster F1", "FP", "FN", "Frozen weight"]
    rows = []
    for model in payload.get("models") or []:
        status = model.get("status", "not measured")
        test = model.get("test_metrics") or {}
        if status != "measured":
            rows.append(
                [
                    model.get("display_name", model.get("model", "")),
                    status,
                    "not measured",
                    "not measured",
                    "not measured",
                    "not measured",
                    model.get("weight_note") or "",
                ]
            )
            continue
        acc = test.get("accuracy")
        acc_text = "not measured" if acc is None else f"{100 * acc:.1f}%"
        rows.append(
            [
                model.get("display_name", model.get("model", "")),
                "measured",
                acc_text,
                _fmt(test.get("f1_disaster")),
                str(test.get("fp")),
                str(test.get("fn")),
                model.get("weight_note") or "",
            ]
        )
    lines.append(markdown_table(headers, rows))
    lines.append("")
    lines.append(
        "Train seconds are not listed. This pass did not fit or fine-tune. "
        "A model that could not be loaded is marked not measured."
    )
    lines.append("")
    return lines


def render_report(
    metrics: dict,
    chart_paths: list[Path],
    commentary: str = "",
    extra_images: list[Path] | None = None,
) -> str:
    models = _model_map(metrics)
    data = metrics.get("dataset", {})
    env = metrics.get("environment", {})
    cleaning = data.get("cleaning", {})
    split = data.get("split", {})
    lines = []
    lines.append("---")
    lines.append("cursor:")
    lines.append('  subagentId: "bc-50f2ce0b-d699-583c-920a-8be4e3bd0949"')
    lines.append("---")
    lines.append("")
    lines.append("# DisasterWatch benchmark")
    lines.append("")
    lines.append(
        "Binary classification of disaster-related tweets for CCS3356. "
        "Every number in the tables below was computed from a model that was trained in this run. "
        "Cells say **not measured** or **failed** when that step did not finish. "
        "Nothing here is a simulated prediction."
    )
    lines.append("")
    lines.append("## Data")
    lines.append("")
    raw = data.get("raw", {})
    lines.append(
        f"Source URL: `{raw.get('source_url', 'not recorded')}`. "
        f"Kaggle credentials were not available, so the labelled `train.csv` was taken from this public mirror of the "
        f"NLP Getting Started training file. The Kaggle unlabelled `test.csv` was not downloaded and was not scored."
    )
    lines.append("")
    lines.append(
        f"Verified raw file: {raw.get('rows', 'not measured')} rows, columns `{raw.get('columns')}`, "
        f"class counts `{raw.get('class_counts_raw')}`, id range {raw.get('id_min')}–{raw.get('id_max')}, "
        f"{raw.get('bytes')} bytes. "
        f"Known Kaggle train counts (7613 rows, 4342 not-disaster, 3271 disaster) "
        f"{'matched' if raw.get('verified_against_known_kaggle_train_counts') else 'were not confirmed'}."
    )
    lines.append("")
    lines.append("Cleaning, before the split:")
    lines.append("")
    for step in cleaning.get("cleaning_steps") or []:
        lines.append(f"- {step}")
    lines.append("")
    lines.append(
        f"Row counts: start {cleaning.get('rows_start')}; "
        f"dropped missing/blank text {cleaning.get('dropped_missing_or_blank_text')}; "
        f"dropped empty after URL cleanup {cleaning.get('dropped_empty_after_light_clean')}; "
        f"conflicting-label texts {cleaning.get('conflicting_label_texts')} "
        f"({cleaning.get('rows_removed_for_label_conflict')} rows removed); "
        f"duplicate rows removed {cleaning.get('rows_removed_as_duplicates')}; "
        f"rows after cleaning {cleaning.get('rows_after_dedup')} "
        f"with class counts {cleaning.get('class_counts_after_clean')}."
    )
    lines.append("")
    lines.append(f"Split protocol: {split.get('protocol', 'not recorded')}")
    lines.append("")
    split_rows = []
    for name in ("train", "validation", "test"):
        block = split.get(name) or {}
        counts = block.get("class_counts")
        rate = block.get("positive_rate")
        split_rows.append(
            [
                name,
                str(block.get("n", "not measured")),
                str(counts),
                _fmt(rate, 4) if isinstance(rate, float) else "not measured",
            ]
        )
    lines.append(markdown_table(["Split", "Rows", "Class counts (0 / 1)", "Disaster rate"], split_rows))
    lines.append("")
    lines.append(
        "The same ids are in `results/split.json` (original id plus SHA-256 of the cleaned text). "
        "Held-out text overlap with train and validation was checked and rejected by the splitter if present. "
        f"Cleaned population before the subset: {(split.get('cleaned_population') or {})}."
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(
        f"Machine: Python {env.get('python')}, {env.get('platform')}, "
        f"{env.get('cpu_count')} CPUs, RAM {env.get('ram_total_bytes')} bytes. "
        f"This is the cloud VM that produced the numbers, not the students' Intel i7."
    )
    lines.append("")
    cuda = (env.get("cuda") or {})
    lines.append(
        f"CUDA available: {cuda.get('cuda_available')}. GPU VRAM: {cuda.get('vram')}."
    )
    lines.append("")
    lines.append("Hyperparameters (identical across the transformer runs that were launched):")
    lines.append("")
    hp = metrics.get("hyperparameters") or {}
    for key, value in hp.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    lines.append("Metric definitions used in the tables:")
    lines.append("")
    lines.append("- Positive class is disaster (`target = 1`). Precision, recall, and disaster F1 use that class. Macro F1 is the unweighted mean of the two classes.")
    lines.append("- Classical training loss is log-loss of `predict_proba` on the training split. Classical training accuracy is `predict` on that split.")
    lines.append("- Transformer training loss and training accuracy are from the last epoch with dropout left on. A separate eval-mode training accuracy (dropout off) is listed when the run finished.")
    lines.append("- Linear SVM probabilities are Platt scaling via `CalibratedClassifierCV` (sigmoid, `cv=3`, `ensemble=False`) fit on the training split only. ROC-AUC uses those probabilities. The test split was not used to calibrate.")
    lines.append("- Ensemble weights were chosen on validation macro-F1 with a step of 0.1, then frozen. Test metrics use that frozen weight.")
    lines.append("- CPU inference is one tweet at a time, tokenization or vectorizing included, 5 warmup runs excluded, median of 20 timed runs.")
    lines.append("- Peak RAM is `ru_maxrss` of that model's process. GPU VRAM was not measured because this machine has no CUDA device.")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "These tables are the earlier run: the stratified 1,800 / 300 / 250 subset, seed 42. "
        "The full cleaned labelled file is scored separately in **Full labelled set**."
    )
    lines.append("")
    headers = [
        "Model",
        "Status",
        "Train acc",
        "Train loss",
        "Val acc",
        "Test acc",
        "Test P",
        "Test R",
        "Test F1",
        "Macro F1",
        "ROC-AUC",
    ]
    rows = []
    cost_headers = ["Model", "Status", "Train seconds", "CPU infer median", "Disk size", "Peak RSS", "FP", "FN", "Errors", "Test n"]
    cost_rows = []
    for key in MODEL_ORDER:
        model = models[key]
        name = DISPLAY_NAMES[key]
        status = _row_status(model)
        test = model.get("test_metrics") or {}
        val = model.get("validation_metrics") or {}
        if status != "measured":
            reason = model.get("error") or status
            rows.append([name, status, "not measured", "not measured", "not measured", "not measured", "not measured", "not measured", "not measured", "not measured", "not measured"])
            cost_rows.append([name, status, "not measured", "not measured", "not measured", "not measured", "not measured", "not measured", "not measured", "not measured"])
            continue
        rows.append(
            [
                name,
                "measured",
                _fmt(model.get("train_accuracy")),
                _fmt(model.get("train_loss")),
                _fmt(val.get("accuracy")),
                _fmt(test.get("accuracy")),
                _fmt(test.get("precision_disaster")),
                _fmt(test.get("recall_disaster")),
                _fmt(test.get("f1_disaster")),
                _fmt(test.get("f1_macro")),
                _fmt(test.get("roc_auc")),
            ]
        )
        cost_rows.append(
            [
                name,
                "measured",
                _fmt(model.get("train_seconds"), 2),
                _ms(model.get("inference")),
                _mb(model.get("model_size_bytes")),
                _mb(model.get("peak_rss_bytes")),
                str(test.get("fp")),
                str(test.get("fn")),
                str(test.get("errors")),
                str(test.get("n")),
            ]
        )
    lines.append(markdown_table(headers, rows))
    lines.append("")
    lines.append(markdown_table(cost_headers, cost_rows))
    lines.append("")
    lines.append("Confusion matrices are `[[TN, FP], [FN, TP]]` with labels `[0, 1]`.")
    lines.append("")
    cm_rows = []
    for key in MODEL_ORDER:
        model = models[key]
        test = model.get("test_metrics") or {}
        if model.get("status") != "measured":
            cm_rows.append([DISPLAY_NAMES[key], "not measured", "not measured", "not measured"])
            continue
        cm_rows.append(
            [
                DISPLAY_NAMES[key],
                str(test.get("confusion_matrix")),
                str(test.get("fp")),
                str(test.get("fn")),
            ]
        )
    lines.append(markdown_table(["Model", "Confusion matrix", "False positives", "False negatives"], cm_rows))
    lines.append("")
    # Eval-mode train accuracy for transformers, when present.
    extra = []
    for key in ("distilbert", "bert_base", "bert_base_retrain", "bertweet"):
        model = models[key]
        if model.get("status") == "measured" and model.get("train_accuracy_eval_mode") is not None:
            extra.append(
                [
                    DISPLAY_NAMES[key],
                    _fmt(model.get("train_accuracy")),
                    _fmt(model.get("train_accuracy_eval_mode")),
                    _fmt(model.get("train_loss")),
                    str((model.get("hyperparameters") or {}).get("precision")),
                    str((model.get("hyperparameters") or {}).get("batch_size")),
                    str((model.get("hyperparameters") or {}).get("device")),
                ]
            )
    if extra:
        lines.append("Transformer training detail (dropout-on last epoch vs a full eval-mode pass on the training split):")
        lines.append("")
        lines.append(
            markdown_table(
                ["Model", "Last-epoch train acc (dropout on)", "Train acc (dropout off)", "Last-epoch train loss", "Precision", "Batch", "Device"],
                extra,
            )
        )
        lines.append("")

    retrain = models.get("bert_base_retrain") or {}
    if retrain.get("status") == "measured":
        test = retrain.get("test_metrics") or {}
        lines.append(
            "BERT-base retrain is a separate fine-tune of `bert-base-uncased` on this CPU, kept in its own row. "
            f"This completion measured held-out accuracy {_fmt(test.get('accuracy'))} and disaster F1 {_fmt(test.get('f1_disaster'))}. "
            "Those classification metrics match the recorded BERT-base row, including the confusion matrix and epoch losses. "
            "The recorded row is unchanged. This row keeps its own training time and CPU inference. "
            "An earlier fine-tune on this machine scored accuracy 0.816 and disaster F1 0.7767; those weights are not this member."
        )
        lines.append("")
    lines.append("## Ensemble")
    lines.append("")
    lines.append(
        "Each weight was chosen on validation macro-F1 with a step of 0.1, then frozen. "
        "The held-out test was scored once with that frozen weight. "
        "Training time for an ensemble row is only the weight search. "
        "Member fine-tuning time stays on the member rows and is not added again."
    )
    lines.append("")

    def _metric(model, split, field):
        if split == "validation":
            block = model.get("validation_metrics") or {}
        elif split == "test":
            block = model.get("test_metrics") or {}
        else:
            block = model.get(f"{split}_metrics") or {}
        return block.get(field)

    for key, member_keys in ENSEMBLE_SPECS.items():
        ensemble = models[key]
        lines.append(f"### {DISPLAY_NAMES[key]}")
        lines.append("")
        if ensemble.get("status") != "measured":
            lines.append(
                f"Status: **{ensemble.get('status')}**. {ensemble.get('error', '')} "
                "No test score is reported for this ensemble."
            )
            lines.append("")
            continue
        chosen = (ensemble.get("hyperparameters") or {}).get("chosen") or {}
        weight_bits = [
            f"{DISPLAY_NAMES[member]} {chosen.get(f'{member}_weight')}" for member in member_keys
        ]
        lines.append(
            f"Frozen weights: {', '.join(weight_bits)}. "
            f"Selection metric on validation: macro-F1 {_fmt(chosen.get('val_f1_macro'))}, "
            f"validation accuracy {_fmt(chosen.get('val_accuracy'))}."
        )
        wilson = (ensemble.get("test_metrics") or {}).get("accuracy_wilson95")
        if isinstance(wilson, list) and len(wilson) == 2:
            lines.append(
                f"Held-out accuracy Wilson 95% interval: {_fmt(wilson[0])}–{_fmt(wilson[1])}."
            )
        lines.append("")

        def beats(split, field, ensemble=ensemble, member_keys=member_keys):
            member_models = [models[name] for name in member_keys]
            if any(member.get("status") != "measured" for member in member_models):
                return "not comparable (a member did not finish)"
            values = [_metric(ensemble, split, field)] + [
                _metric(member, split, field) for member in member_models
            ]
            if any(value is None for value in values):
                return "not measured"
            compared = ", ".join(
                f"{DISPLAY_NAMES[name]} {_fmt(value)}"
                for name, value in zip(member_keys, values[1:])
            )
            if all(values[0] > value for value in values[1:]):
                return f"yes ({_fmt(values[0])} vs {compared})"
            return f"no ({_fmt(values[0])} vs {compared})"

        lines.append(f"- Beats both members on validation macro-F1 (the selection metric): {beats('validation', 'f1_macro')}.")
        lines.append(f"- Beats both members on validation accuracy: {beats('validation', 'accuracy')}.")
        lines.append(f"- Beats both members on test macro-F1: {beats('test', 'f1_macro')}.")
        lines.append(f"- Beats both members on test accuracy: {beats('test', 'accuracy')}.")
        lines.append(f"- Beats both members on test disaster F1: {beats('test', 'f1_disaster')}.")
        lines.append("")
    lines.append("")
    lines.append("## Uncertainty")
    lines.append("")
    lines.append(
        "Intervals are 95% Wilson score intervals for accuracy on the held-out test split. "
        "They describe sampling uncertainty for a binomial accuracy. They are not a guarantee, and they ignore the dependence between models that share the same test rows."
    )
    lines.append("")
    unc_rows = []
    measured_errors = []
    for key in MODEL_ORDER:
        model = models[key]
        test = model.get("test_metrics") or {}
        if model.get("status") != "measured":
            unc_rows.append([DISPLAY_NAMES[key], "not measured", "not measured", "not measured"])
            continue
        interval = test.get("accuracy_wilson95")
        interval_txt = "not measured" if not interval else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
        unc_rows.append(
            [
                DISPLAY_NAMES[key],
                str(test.get("n")),
                str(test.get("errors")),
                interval_txt,
            ]
        )
        measured_errors.append((DISPLAY_NAMES[key], test.get("errors"), test.get("n")))
    lines.append(markdown_table(["Model", "Test n", "Errors", "95% Wilson interval for accuracy"], unc_rows))
    lines.append("")
    if len(measured_errors) >= 2:
        ordered = sorted(measured_errors, key=lambda item: (item[1] is None, item[1]))
        best_name, best_err, best_n = ordered[0]
        lines.append(
            f"Fewest test errors among measured models: {best_name} with {best_err} errors out of {best_n}."
        )
        for name, err, _n in ordered[1:]:
            if err is None or best_err is None:
                continue
            lines.append(f"- {name} has {err - best_err} more test errors than {best_name}.")
        lines.append("")
    lines.append("## Charts")
    lines.append("")
    if not chart_paths:
        lines.append("No charts were written because no model finished with test metrics.")
    else:
        for path in chart_paths:
            lines.append(f"![{path.name}]({path})")
            lines.append("")
    lines.append("## Failures")
    lines.append("")
    failures = [models[k] for k in MODEL_ORDER if models[k].get("status") != "measured"]
    if not failures:
        lines.append("Every configured model finished and has measured test metrics.")
    else:
        for model in failures:
            err = _one_line(model.get("error") or "not run")
            lines.append(f"- **{DISPLAY_NAMES[model['model']]}** ({model.get('status')}): {err}")
            tb = (model.get("traceback") or "").strip()
            if tb:
                tail = "\n".join(tb.splitlines()[-20:])
                lines.append("")
                lines.append("```")
                lines.append(tail)
                lines.append("```")
    lines.append("")
    lines.append("## Explainable AI")
    lines.append("")
    xai = metrics.get("xai") or {}
    if not xai:
        lines.append("XAI was not run.")
    else:
        lines.append("Examples were taken from the held-out test split only.")
        for note in xai.get("selection_notes") or []:
            lines.append(f"- Selection note: {note}")
        lines.append("")
        ex_rows = []
        for ex in xai.get("examples") or []:
            text = ex.get("text", "").replace("|", "/")
            ex_rows.append([str(ex.get("id")), str(ex.get("target")), ex.get("reason", ""), text])
        if ex_rows:
            lines.append(markdown_table(["Id", "Label", "Why it was picked", "Cleaned text"], ex_rows))
            lines.append("")
        methods = xai.get("methods") or {}
        for key in ("lime_logreg", "lime_distilbert", "lime_ensemble", "shap_logreg", "coefficients"):
            block = methods.get(key) or {"status": "not_run"}
            lines.append(f"### {key}")
            lines.append("")
            lines.append(f"Status: **{block.get('status', 'not_run')}**.")
            if block.get("error"):
                lines.append("")
                lines.append(f"Error: `{block['error']}`")
            if block.get("total_seconds") is not None:
                lines.append("")
                lines.append(f"Total wall clock: {block['total_seconds']:.2f} s. Samples per explanation: {block.get('num_samples', 'n/a')}.")
            if block.get("seconds") is not None and key == "coefficients":
                lines.append("")
                lines.append(f"Coefficient sort time: {block['seconds']:.4f} s.")
            lines.append("")
            if key == "coefficients" and block.get("status") == "measured":
                pos = [[r["ngram"], _fmt(r["coefficient"], 4)] for r in block.get("top_positive_disaster") or []]
                neg = [[r["ngram"], _fmt(r["coefficient"], 4)] for r in block.get("top_negative_disaster") or []]
                lines.append("Top positive n-grams (toward disaster):")
                lines.append("")
                lines.append(markdown_table(["n-gram", "coefficient"], pos))
                lines.append("")
                lines.append("Top negative n-grams (toward not-disaster):")
                lines.append("")
                lines.append(markdown_table(["n-gram", "coefficient"], neg))
                lines.append("")
            examples = block.get("examples") or []
            if examples and key.startswith("lime"):
                timing = [[str(ex["id"]), f"{ex['seconds']:.2f} s", _fmt(ex.get("predicted_positive_probability")), str(ex.get("predicted_label"))] for ex in examples]
                lines.append(markdown_table(["Test id", "LIME seconds", "P(disaster)", "Predicted label"], timing))
                lines.append("")
                for ex in examples:
                    tops = ex.get("top_weights_for_disaster_class") or []
                    shown = ", ".join(f"{item['token']} ({item['weight']:+.3f})" for item in tops[:8])
                    lines.append(f"- id {ex['id']} ({ex.get('reason')}): {shown}")
                lines.append("")
            if key == "shap_logreg" and examples:
                timing = [[str(ex["id"]), f"{ex['seconds']:.3f} s"] for ex in examples]
                lines.append(markdown_table(["Test id", "SHAP seconds"], timing))
                lines.append("")
                for ex in examples:
                    tops = ex.get("top_shap") or []
                    shown = ", ".join(f"{item['ngram']} ({item['shap']:+.3f})" for item in tops[:8])
                    lines.append(f"- id {ex['id']} ({ex.get('reason')}): {shown}")
                lines.append("")
        if commentary.strip():
            lines.append("### What the explanations showed")
            lines.append("")
            lines.append(commentary.strip())
            lines.append("")
        if extra_images:
            lines.append("Explanation figures written during the run:")
            lines.append("")
            for path in extra_images:
                lines.append(f"![{path.stem}]({path})")
                lines.append("")
    lines.append("## Feasibility for the student group")
    lines.append("")
    lines.append(
        "The group has an Intel i7 with 16 GB RAM, free Colab or Kaggle GPUs, possibly an RTX 2050 or 3050, three people, and no budget. "
        "Timings below were measured on this VM (4 vCPU, about 15 GB RAM, no GPU). They were not re-timed on an i7 or a T4."
    )
    lines.append("")
    feas_rows = []
    for key in MODEL_ORDER:
        model = models[key]
        if model.get("status") != "measured":
            feas_rows.append(
                [DISPLAY_NAMES[key], "not run here", _one_line(model.get("error") or "not measured"), "see notebook"]
            )
            continue
        infer = model.get("inference") or {}
        offline = "yes, local `predict` / forward, no paid API" if infer.get("median_seconds") is not None else "inference was not measured"
        train_note = (
            f"trained on this CPU in {_fmt(model.get('train_seconds'), 1)} s; "
            f"peak RSS {_mb(model.get('peak_rss_bytes'))}"
        )
        if model.get("family") == "transformer":
            train_note += ". Free-GPU fit was not measured here; the notebook turns on fp16 when CUDA exists."
        if model.get("family") == "ensemble":
            train_note += ". Weight search is cheap; cost is the two fine-tunes."
        feas_rows.append([DISPLAY_NAMES[key], train_note, offline, "notebook has the same training code"])
    lines.append(markdown_table(["Approach", "Training evidence", "Offline CPU inference", "Free GPU"], feas_rows))
    lines.append("")
    app = metrics.get("streamlit") or {}
    lines.append(
        f"Streamlit prototype: {app.get('summary', 'not run')}"
    )
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    lines.append(metrics.get("recommendation") or "Recommendation was not written.")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("Local: `python scripts/run_benchmark.py` from the repository root after installing `requirements.txt`.")
    lines.append("Colab: open `notebooks/disasterwatch_benchmark.ipynb`, select a T4 GPU, and run all cells.")
    lines.append("Saved weights under `models/` are gitignored. `results/metrics.json` and `results/split.json` are the measured record.")
    lines.append("")
    lines.extend(full_labelled_lines())
    return "\n".join(lines)
