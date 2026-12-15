"""Download, light-clean, and split the labelled disaster tweets.

The Kaggle unlabelled test.csv is never read. Held-out rows are a stratified
slice of the labelled training file.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .common import set_seed, write_json

_URL_RE = re.compile(C.URL_PATTERN, flags=re.IGNORECASE)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def light_clean(text: str) -> str:
    """Whitespace collapse and URL token only. Hashtags, mentions, and slang stay."""
    text = str(text).replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = _URL_RE.sub(f" {C.URL_TOKEN} ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def ensure_raw_csv(path=C.DATA_RAW) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    urllib.request.urlretrieve(C.SOURCE_URL, path)


def load_and_verify_raw(path=C.DATA_RAW) -> tuple[pd.DataFrame, dict]:
    ensure_raw_csv(path)
    df = pd.read_csv(path)
    audit = {
        "source_url": C.SOURCE_URL,
        "source_page": C.SOURCE_PAGE,
        "kaggle_page": C.KAGGLE_PAGE,
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "rows": int(len(df)),
        "columns": list(df.columns),
    }
    expected_cols = ["id", "keyword", "location", "text", "target"]
    if list(df.columns) != expected_cols:
        raise RuntimeError(
            f"Refusing to train: columns {list(df.columns)} != {expected_cols}. "
            "This is not the labelled Kaggle train file."
        )
    if len(df) != C.EXPECTED_ROWS:
        raise RuntimeError(
            f"Refusing to train: row count {len(df)} != {C.EXPECTED_ROWS}."
        )
    counts = {int(k): int(v) for k, v in df["target"].value_counts().to_dict().items()}
    if counts != C.EXPECTED_CLASS_COUNTS:
        raise RuntimeError(
            f"Refusing to train: class counts {counts} != {C.EXPECTED_CLASS_COUNTS}."
        )
    if int(df["id"].min()) != C.EXPECTED_ID_MIN or int(df["id"].max()) != C.EXPECTED_ID_MAX:
        raise RuntimeError(
            f"Refusing to train: id range {df['id'].min()}..{df['id'].max()} is unexpected."
        )
    first = str(df.iloc[0]["text"])
    if first != C.EXPECTED_FIRST_TEXT:
        raise RuntimeError("Refusing to train: first tweet text does not match the Kaggle train file.")
    audit["class_counts_raw"] = counts
    audit["id_min"] = int(df["id"].min())
    audit["id_max"] = int(df["id"].max())
    audit["null_text"] = int(df["text"].isna().sum())
    audit["null_keyword"] = int(df["keyword"].isna().sum())
    audit["null_location"] = int(df["location"].isna().sum())
    audit["verified_against_known_kaggle_train_counts"] = True
    audit["note"] = (
        "Labelled train.csv only. The Kaggle competition test.csv is unlabelled and is not used."
    )
    return df, audit


def clean_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop empty text, drop label conflicts, drop duplicate texts. Counts are exact."""
    audit: dict = {"rows_start": int(len(df))}
    work = df.copy()
    work["text"] = work["text"].astype("string")
    missing = work["text"].isna() | (work["text"].str.strip() == "")
    audit["dropped_missing_or_blank_text"] = int(missing.sum())
    work = work.loc[~missing].copy()

    work["text_clean"] = work["text"].map(light_clean)
    empty_after = work["text_clean"].str.len() == 0
    audit["dropped_empty_after_light_clean"] = int(empty_after.sum())
    work = work.loc[~empty_after].copy()

    bad_target = ~work["target"].isin([0, 1])
    audit["dropped_bad_target"] = int(bad_target.sum())
    work = work.loc[~bad_target].copy()
    work["target"] = work["target"].astype(int)
    work["id"] = work["id"].astype(int)

    # Lowest id wins, so the kept duplicate does not depend on file order.
    work = work.sort_values(["id"]).reset_index(drop=True)
    work["dedupe_key"] = work["text_clean"].str.casefold()

    raw_dup_rows = int(work["text"].duplicated().sum())
    audit["duplicate_raw_text_rows_before_conflict_filter"] = raw_dup_rows

    nunique = work.groupby("dedupe_key")["target"].nunique()
    conflict_keys = set(nunique[nunique > 1].index)
    conflict_mask = work["dedupe_key"].isin(conflict_keys)
    audit["conflicting_label_texts"] = int(len(conflict_keys))
    audit["rows_removed_for_label_conflict"] = int(conflict_mask.sum())
    work = work.loc[~conflict_mask].copy()

    before_dedup = int(len(work))
    dup_mask = work["dedupe_key"].duplicated(keep="first")
    audit["rows_removed_as_duplicates"] = int(dup_mask.sum())
    work = work.loc[~dup_mask].copy()
    audit["rows_after_dedup"] = int(len(work))
    audit["rows_removed_total"] = int(audit["rows_start"] - len(work))
    audit["class_counts_after_clean"] = {
        int(k): int(v) for k, v in work["target"].value_counts().sort_index().to_dict().items()
    }
    audit["cleaning_steps"] = [
        "Drop rows with missing or blank text.",
        "Replace http(s) and www URLs with the token 'httpurl'.",
        "Collapse whitespace. Do not lowercase, stem, lemmatize, or delete hashtags, mentions, emoji, or slang.",
        "Do not use keyword or location as model inputs.",
        "Build a dedupe key from the casefolded cleaned text so capitalization variants cannot cross the split.",
        "If one dedupe key has both labels, drop every row with that key.",
        "If one dedupe key remains more than once with the same label, keep the lowest id.",
    ]
    audit["dedup_check_before_minus_removed"] = before_dedup - audit["rows_removed_as_duplicates"]
    keep = work[["id", "text_clean", "target", "dedupe_key"]].rename(columns={"text_clean": "text"})
    return keep.reset_index(drop=True), audit


def _stratified_take(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Take n rows with class shares as close as possible to the full cleaned set."""
    if n > len(df):
        raise RuntimeError(f"Need {n} rows after cleaning, only have {len(df)}.")
    counts = df["target"].value_counts().to_dict()
    raw = {c: counts[c] / len(df) * n for c in sorted(counts)}
    alloc = {c: int(np.floor(raw[c])) for c in raw}
    leftover = n - sum(alloc.values())
    order = sorted(raw, key=lambda c: (raw[c] - alloc[c], c), reverse=True)
    for c in order[:leftover]:
        alloc[c] += 1
    rng = np.random.RandomState(seed)
    parts = []
    for label, k in alloc.items():
        pool = df.loc[df["target"] == label]
        if k > len(pool):
            raise RuntimeError(f"Class {label} has {len(pool)} rows, need {k}.")
        chosen = rng.choice(pool.index.to_numpy(), size=k, replace=False)
        parts.append(df.loc[chosen])
    out = pd.concat(parts, axis=0)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def _shares(df: pd.DataFrame) -> dict:
    n = len(df)
    counts = df["target"].value_counts().sort_index()
    return {
        "n": int(n),
        "class_counts": {int(k): int(v) for k, v in counts.to_dict().items()},
        "positive_rate": float(counts.get(1, 0) / n) if n else None,
    }


def make_split(
    cleaned: pd.DataFrame, practical: bool | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if practical is None:
        practical = C.USE_PRACTICAL_SUBSET
    set_seed(C.SEED)
    info: dict = {
        "seed": C.SEED,
        "use_practical_subset": practical,
        "positive_class": 1,
        "positive_class_name": "disaster",
        "cleaned_population": _shares(cleaned),
    }
    if practical:
        total = C.TRAIN_N + C.VAL_N + C.TEST_N
        pool = _stratified_take(cleaned, total, C.SEED)
        info["protocol"] = (
            f"Stratified practical subset of {total} cleaned rows "
            f"({C.TRAIN_N} train / {C.VAL_N} validation / {C.TEST_N} held-out test), seed {C.SEED}."
        )
        info["target_sizes"] = {"train": C.TRAIN_N, "validation": C.VAL_N, "test": C.TEST_N}
        rest, test = train_test_split(
            pool, test_size=C.TEST_N, stratify=pool["target"], random_state=C.SEED
        )
        train, val = train_test_split(
            rest, test_size=C.VAL_N, stratify=rest["target"], random_state=C.SEED
        )
    else:
        info["protocol"] = "Stratified 65/15/20 on the full cleaned labelled set, seed 42."
        train_val, test = train_test_split(
            cleaned,
            test_size=C.FULL_SPLIT[2],
            stratify=cleaned["target"],
            random_state=C.SEED,
        )
        relative_val = C.FULL_SPLIT[1] / (C.FULL_SPLIT[0] + C.FULL_SPLIT[1])
        train, val = train_test_split(
            train_val,
            test_size=relative_val,
            stratify=train_val["target"],
            random_state=C.SEED,
        )
    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)

    sets = {"train": set(train["text"]), "validation": set(val["text"]), "test": set(test["text"])}
    if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
        raise RuntimeError("Split leakage: the same cleaned text is in more than one split.")
    keys = {
        "train": set(train["dedupe_key"]),
        "validation": set(val["dedupe_key"]),
        "test": set(test["dedupe_key"]),
    }
    if keys["train"] & keys["validation"] or keys["train"] & keys["test"] or keys["validation"] & keys["test"]:
        raise RuntimeError("Split leakage on the casefolded dedupe key.")

    info["train"] = _shares(train)
    info["validation"] = _shares(val)
    info["test"] = _shares(test)
    info["inference_example"] = {
        "id": int(test.sort_values("id").iloc[0]["id"]),
        "text": str(test.sort_values("id").iloc[0]["text"]),
    }
    info["inference_example"]["n_chars"] = len(info["inference_example"]["text"])
    return train, val, test, info


def _records(df: pd.DataFrame) -> list[dict]:
    rows = []
    for row in df.itertuples(index=False):
        rows.append(
            {
                "id": int(row.id),
                "text_sha256": text_sha256(str(row.text)),
                "dedupe_key_sha256": text_sha256(str(row.dedupe_key)),
                "target": int(row.target),
            }
        )
    return rows


def prepare() -> dict:
    """Download if needed, clean, split, and write results/split.json plus split CSVs."""
    raw, raw_audit = load_and_verify_raw()
    cleaned, clean_audit = clean_frame(raw)
    train, val, test, split_info = make_split(cleaned)
    payload = {
        "raw": raw_audit,
        "cleaning": clean_audit,
        "split": split_info,
        "features": {
            "input": "cleaned tweet text only",
            "unused_columns": ["keyword", "location"],
            "target": "target (1 = disaster, 0 = not disaster)",
        },
        "ids": {
            "train": _records(train),
            "validation": _records(val),
            "test": _records(test),
        },
    }
    # The id list is enough to rebuild the split; the CSVs are the rows the models read.
    C.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in ("train", train), ("validation", val), ("heldout_test", test):
        out = frame[["id", "text", "target", "dedupe_key"]].copy()
        out.to_csv(C.SPLIT_DIR / f"{name}.csv", index=False)
    write_json(C.SPLIT_JSON, payload)
    return payload


def prepare_full_labelled() -> dict:
    """65/15/20 split of every cleaned labelled row. Does not touch the subset split files."""
    raw, raw_audit = load_and_verify_raw()
    cleaned, clean_audit = clean_frame(raw)
    train, val, test, split_info = make_split(cleaned, practical=False)
    payload = {
        "raw": raw_audit,
        "cleaning": clean_audit,
        "split": split_info,
        "note": (
            "Separate from results/split.json. The 1,800/300/250 subset files were not rewritten. "
            "Kaggle's unlabelled test.csv was not read."
        ),
        "features": {
            "input": "cleaned tweet text only",
            "unused_columns": ["keyword", "location"],
            "target": "target (1 = disaster, 0 = not disaster)",
        },
        "ids": {
            "train": _records(train),
            "validation": _records(val),
            "test": _records(test),
        },
    }
    C.FULL_LABELLED_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in ("train", train), ("validation", val), ("heldout_test", test):
        out = frame[["id", "text", "target", "dedupe_key"]].copy()
        out.to_csv(C.FULL_LABELLED_SPLIT_DIR / f"{name}.csv", index=False)
    write_json(C.FULL_LABELLED_SPLIT_JSON, payload)
    return payload


def load_full_labelled_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not C.FULL_LABELLED_SPLIT_JSON.exists():
        prepare_full_labelled()
    train = pd.read_csv(C.FULL_LABELLED_SPLIT_DIR / "train.csv")
    val = pd.read_csv(C.FULL_LABELLED_SPLIT_DIR / "validation.csv")
    test = pd.read_csv(C.FULL_LABELLED_SPLIT_DIR / "heldout_test.csv")
    for frame in (train, val, test):
        frame["text"] = frame["text"].astype(str)
        frame["target"] = frame["target"].astype(int)
        frame["id"] = frame["id"].astype(int)
    return train, val, test


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not C.SPLIT_JSON.exists():
        prepare()
    train = pd.read_csv(C.SPLIT_DIR / "train.csv")
    val = pd.read_csv(C.SPLIT_DIR / "validation.csv")
    test = pd.read_csv(C.SPLIT_DIR / "heldout_test.csv")
    for frame in (train, val, test):
        frame["text"] = frame["text"].astype(str)
        frame["target"] = frame["target"].astype(int)
        frame["id"] = frame["id"].astype(int)
    return train, val, test


def class_balance_line(info: dict) -> str:
    parts = []
    for name in ("train", "validation", "test"):
        block = info[name]
        counts = block["class_counts"]
        parts.append(f"{name} n={block['n']} counts={counts} pos_rate={block['positive_rate']:.4f}")
    return "; ".join(parts)
