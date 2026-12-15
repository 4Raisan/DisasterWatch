"""Fixed experiment settings. Seed 42 everywhere."""

from __future__ import annotations

from pathlib import Path

SEED = 42

# Faithful public mirror of Kaggle "NLP Getting Started" train.csv.
# Official page: https://www.kaggle.com/competitions/nlp-getting-started/data
# Kaggle credentials were not available in this environment.
SOURCE_URL = (
    "https://raw.githubusercontent.com/Krishnarohith10/nlp-getting-started/master/train.csv"
)
SOURCE_PAGE = "https://github.com/Krishnarohith10/nlp-getting-started/blob/master/train.csv"
KAGGLE_PAGE = "https://www.kaggle.com/competitions/nlp-getting-started/data"

# Published size of the labelled training file. The loader refuses to train
# if a download does not match these counts.
EXPECTED_ROWS = 7613
EXPECTED_CLASS_COUNTS = {0: 4342, 1: 3271}
EXPECTED_ID_MIN = 1
EXPECTED_ID_MAX = 10873
EXPECTED_FIRST_TEXT = "Our Deeds are the Reason of this #earthquake May ALLAH Forgive us all"

# Practical subset. The same rows are used for every model.
# Full 65/15/20 is implemented but off, because this machine has no GPU.
USE_PRACTICAL_SUBSET = True
FULL_SPLIT = (0.65, 0.15, 0.20)  # train, val, test
TRAIN_N = 1800
VAL_N = 300
TEST_N = 250

URL_TOKEN = "httpurl"
URL_PATTERN = r"https?://\S+|www\.\S+"

TFIDF = {
    "lowercase": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 20000,
    "sublinear_tf": True,
    "strip_accents": None,
    # Hashtags and mentions stay as their own tokens. No stop-word list and no stemming.
    "token_pattern": r"[@#]?[A-Za-z0-9_]+",
    "dtype": "float64",
}
NB_ALPHA = 1.0
# sklearn 1.10 replaced C with alpha. alpha=1.0 matches the old default C=1
# (the library documents alpha = 1/C). C is not passed.
LR_PARAMS = {
    "alpha": 1.0,
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": SEED,
}
SVM_PARAMS = {
    "C": 1.0,
    "dual": "auto",
    "max_iter": 5000,
    "random_state": SEED,
}
# Probabilities for ROC-AUC. Fit on the training split only.
SVM_CALIBRATION = {
    "method": "sigmoid",
    "cv": 3,
    "ensemble": False,
}

TRANSFORMER_MODELS = {
    "distilbert": "distilbert-base-uncased",
    "bert_base": "bert-base-uncased",
    "bert_base_retrain": "bert-base-uncased",
    "bertweet": "vinai/bertweet-base",
}
EPOCHS = 2
MAX_LEN = 128
BATCH_SIZE = 8
BATCH_SIZE_RETRY = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
THRESHOLD = 0.5

# Ensemble weight on the first member; the second gets 1 - w. Chosen on validation macro-F1.
ENSEMBLE_GRID_STEP = 0.1
# "ensemble" is the already measured DistilBERT + BERTweet vote. Do not refit it.
ENSEMBLE_SPECS = {
    "ensemble": ("distilbert", "bertweet"),
    "ensemble_distilbert_bert_retrain": ("distilbert", "bert_base_retrain"),
    "ensemble_bert_retrain_bertweet": ("bert_base_retrain", "bertweet"),
}

INFERENCE_WARMUP = 5
INFERENCE_REPEATS = 20

LIME_LR_SAMPLES = 800
LIME_TRANSFORMER_SAMPLES = 100
LIME_ENSEMBLE_SAMPLES = 80
SHAP_BACKGROUND = 80

MODEL_ORDER = [
    "multinomial_nb",
    "logreg_tfidf",
    "linear_svc",
    "distilbert",
    "bert_base",
    "bert_base_retrain",
    "bertweet",
    "ensemble",
    "ensemble_distilbert_bert_retrain",
    "ensemble_bert_retrain_bertweet",
]
DISPLAY_NAMES = {
    "multinomial_nb": "Multinomial NB",
    "logreg_tfidf": "Logistic regression",
    "linear_svc": "Linear SVM",
    "distilbert": "DistilBERT",
    "bert_base": "BERT-base",
    "bert_base_retrain": "BERT-base retrain",
    "bertweet": "BERTweet",
    "ensemble": "Ensemble (DistilBERT+BERTweet)",
    "ensemble_distilbert_bert_retrain": "Ensemble (DistilBERT+BERT-base retrain)",
    "ensemble_bert_retrain_bertweet": "Ensemble (BERT-base retrain+BERTweet)",
}

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "train.csv"
SPLIT_DIR = ROOT / "results" / "splits"
SPLIT_JSON = ROOT / "results" / "split.json"
# Separate from the 1,800/300/250 subset. Scoring this split must not rewrite results/split.json.
FULL_LABELLED_DIR = ROOT / "results" / "full_labelled"
FULL_LABELLED_SPLIT_DIR = FULL_LABELLED_DIR / "splits"
FULL_LABELLED_SPLIT_JSON = FULL_LABELLED_DIR / "split.json"
FULL_LABELLED_METRICS = FULL_LABELLED_DIR / "metrics.json"
RESULTS_DIR = ROOT / "results"
PARTIAL_DIR = ROOT / "results" / "partial"
PROBS_DIR = ROOT / "results" / "probs"
LOG_DIR = ROOT / "results" / "logs"
XAI_DIR = ROOT / "results" / "xai"
FIG_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "models"
METRICS_JSON = ROOT / "results" / "metrics.json"
HF_HOME = ROOT / "data" / "hf_cache"
