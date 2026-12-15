# DisasterWatch

Binary classification of disaster-related tweets, with a fixed split, classical and transformer models, and local explanations. The positive class is disaster (`target = 1`). The model input is the tweet text.

The labelled file is the Kaggle [NLP Getting Started](https://www.kaggle.com/competitions/nlp-getting-started/data) training set (7,613 rows). The competition `test.csv` has no labels and is never scored. If Kaggle credentials are missing, the code downloads the same labelled file from:

`https://raw.githubusercontent.com/Krishnarohith10/nlp-getting-started/master/train.csv`

The loader stops if the row count or class counts do not match the published training file (7,613 rows, 4,342 not-disaster, 3,271 disaster).

Measured numbers from the run that produced this branch are in `results/BENCHMARK.md` after `scripts/build_report.py`. That file is generated from `results/metrics.json`. Do not treat a missing model row as a score.

## What is trained

Same split for every model (seed 42). Default protocol: stratified practical subset, 1,800 train / 300 validation / 250 held-out test, after cleaning.

1. Multinomial Naive Bayes + TF-IDF
2. Logistic regression + TF-IDF
3. Linear SVM (`LinearSVC`) + TF-IDF, with probabilities from `CalibratedClassifierCV` (sigmoid, 3-fold, `ensemble=False`) fit on the training split only
4. Fine-tune `distilbert-base-uncased`
5. Fine-tune `bert-base-uncased`
6. Fine-tune `vinai/bertweet-base` (slow tokenizer, `normalization=True`). This checkpoint is gated on Hugging Face: accept the model terms and set `HF_TOKEN` before training. A 401 means that model did not run.
7. Soft vote of DistilBERT and BERTweet. Weights are chosen on validation macro-F1 (step 0.1) and then frozen before the test split is scored.

Shared transformer settings: 2 epochs, max length 128, batch size 8, learning rate 2e-5, AdamW, linear warmup (10% of steps), grad clip 1.0. Mixed precision is used only when CUDA is available.

Cleaning (before the split): drop empty text, replace URLs with `httpurl`, drop texts that have conflicting labels, drop duplicate texts. Hashtags, mentions, and slang are kept. Keyword and location are not used as features.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/run_benchmark.py
```

`run_benchmark.py` skips a model that already has `status: measured` in `results/partial/`. Pass `--force` to train again. CPU fine-tunes of the three transformers are the slow part (on the order of minutes per epoch for this subset on a 4-core CPU; a GPU is much faster).

Charts and the long report:

```bash
python scripts/build_report.py
```

Saved weights go to `models/` and are gitignored. Small metric JSON and the split ids are written under `results/`.

## Run in Google Colab

1. Runtime → Change runtime type → T4 GPU.
2. Upload `notebooks/disasterwatch_benchmark.ipynb`, or open it from GitHub.
3. Run all cells. The notebook installs dependencies, clones the repo if `src/` is not present, downloads the labelled training file, and trains every model.
4. Do not reinstall PyTorch on Colab. The install cell keeps the CUDA build that Colab already has.
5. Weights are saved under `models/` in the Colab runtime. Download that folder if you want to keep it. It is not committed.

The notebook is `notebooks/disasterwatch_benchmark.ipynb`.

## Local prototype

After at least one classical pipeline exists:

```bash
streamlit run app/streamlit_app.py
```

The app loads joblib pipelines from `models/`, cleans the typed tweet the same way as training, and can run LIME on logistic regression on demand. It does not call a paid API. Transformer folders are not loaded by the app (they are large for a small demo).

## Layout

- `src/disasterwatch/` — data, models, metrics, explanations, charts, report
- `scripts/run_benchmark.py` — local entry point
- `scripts/train_one.py` — one model
- `notebooks/disasterwatch_benchmark.ipynb` — Colab entry point
- `results/split.json` — shared row ids and text hashes
- `app/streamlit_app.py` — local text box
