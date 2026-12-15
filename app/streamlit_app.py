"""Local DisasterWatch prototype.

Text in, label and probability out, for whatever classical pipelines exist
under models/. Optional on-demand LIME for logistic regression.
No paid API and no network call at predict time.

This file is a skeleton the training script can populate. It is not a deployed app.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.disasterwatch.classical import load_pipeline
from src.disasterwatch.config import DISPLAY_NAMES
from src.disasterwatch.data import light_clean

CLASSICAL_KEYS = ("multinomial_nb", "logreg_tfidf", "linear_svc")


def available_pipelines() -> list[tuple[str, object]]:
    loaded = []
    for key in CLASSICAL_KEYS:
        path = ROOT / "models" / key / "pipeline.joblib"
        if path.exists():
            loaded.append((key, load_pipeline(key)))
    return loaded


def classify(text: str, pipelines: list[tuple[str, object]]) -> tuple[str, list[dict]]:
    cleaned = light_clean(text)
    rows = []
    if not cleaned:
        return cleaned, rows
    for key, pipe in pipelines:
        proba = pipe.predict_proba([cleaned])[0]
        positive = float(proba[1])
        label = int(positive >= 0.5)
        rows.append(
            {
                "model": key,
                "name": DISPLAY_NAMES.get(key, key),
                "label": label,
                "label_name": "disaster" if label == 1 else "not disaster",
                "p_disaster": positive,
            }
        )
    return cleaned, rows


def main() -> None:
    st.set_page_config(page_title="DisasterWatch", layout="centered")
    st.title("DisasterWatch")
    st.caption(
        "Local CPU prototype. Models are loaded from models/ after training. "
        "Input is passed through the same URL cleanup used before the split."
    )
    pipelines = available_pipelines()
    if not pipelines:
        st.error("No saved classical models in models/. Run python scripts/run_benchmark.py first.")
        return
    st.write("Loaded: " + ", ".join(name for name, _ in pipelines))
    text = st.text_area("Tweet text", height=140, placeholder="Type a tweet")
    if st.button("Classify", type="primary"):
        cleaned, rows = classify(text, pipelines)
        if not cleaned:
            st.warning("The text is empty after cleanup.")
        else:
            st.write("Text passed to the models:", cleaned)
            for row in rows:
                st.write(
                    f"**{row['name']}**: {row['label_name']} "
                    f"(P(disaster) = {row['p_disaster']:.3f})"
                )
            if st.checkbox("Run LIME on logistic regression (slower)"):
                if not any(key == "logreg_tfidf" for key, _ in pipelines):
                    st.info("Logistic regression pipeline is not saved, so LIME was not run.")
                else:
                    from lime.lime_text import LimeTextExplainer

                    pipe = dict(pipelines)["logreg_tfidf"]
                    explainer = LimeTextExplainer(
                        class_names=["not_disaster", "disaster"],
                        random_state=42,
                    )
                    explanation = explainer.explain_instance(
                        cleaned,
                        lambda batch: pipe.predict_proba(list(batch)),
                        num_features=10,
                        num_samples=400,
                        labels=(1,),
                    )
                    weights = explanation.as_list(label=1)
                    st.write("LIME weights for the disaster class (logistic regression):")
                    st.table([{"token": tok, "weight": round(weight, 4)} for tok, weight in weights])


if __name__ == "__main__":
    main()
else:
    # `streamlit run` executes the file as __main__. Importing for tests calls main via AppTest.
    main()
