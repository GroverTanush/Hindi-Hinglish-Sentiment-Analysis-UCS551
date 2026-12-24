"""Interactive Streamlit Demo for Hindi–Hinglish Sentiment Analysis (UCS551).

Loads REAL trained artifacts saved by main.py:
- Complete leakage-safe Scikit-learn Pipelines (accept cleaned text directly;
  zero independent vectorizer fitting or refitting at inference time).
- Pure-NumPy Scratch Deep Neural Networks (YouTube-only & Combined Hindi+Hinglish).

Supports both Romanized Hinglish and Devanagari Hindi input with zero hardcoded outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.neural_network import ScratchDNN
from src.preprocessing import clean_text, detect_script
from src.utils import CLASS_NAMES, MODELS_DIR

st.set_page_config(
    page_title="Hindi–Hinglish Sentiment Analysis (UCS551)",
    page_icon="💬",
    layout="centered",
)

EXAMPLES = [
    "Bhai ye video bahut mast tha, maza aa gaya! 🔥",
    "Bilkul bakwas content hai, pura time waste nahi dekhna chahiye 😡",
    "Recipe mein jeera kab dalna hai? Koi batayega?",
    "आज का मौसम बहुत सुहाना है और मुझे यह गाना बेहद पसंद आया।",
    "यह खाना बिल्कुल अच्छा नहीं था, बहुत निराशा हुई।",
    "वीडियो की लंबाई लगभग दस मिनट है।",
]


@st.cache_resource
def load_artifacts():
    artifacts = {}
    # Complete leakage-safe raw-text ML Pipelines (preferred)
    for key, label in (
        ("yt_pipeline_logistic_regression.joblib", "YouTube — Logistic Regression (Pipeline)"),
        ("yt_pipeline_svm.joblib", "YouTube — SVM Calibrated (Pipeline)"),
        ("yt_pipeline_naive_bayes.joblib", "YouTube — Naive Bayes (Pipeline)"),
        ("yt_pipeline_complement_nb.joblib", "YouTube — Complement NB (Pipeline)"),
        ("yt_pipeline_random_forest.joblib", "YouTube — Random Forest (Pipeline)"),
        ("combined_pipeline_logistic_regression.joblib", "Combined (HI+Hinglish) — Logistic Regression (Pipeline)"),
        ("combined_pipeline_svm.joblib", "Combined (HI+Hinglish) — SVM Calibrated (Pipeline)"),
    ):
        p = MODELS_DIR / key
        if p.exists():
            artifacts[label] = ("pipeline", joblib.load(p))

    # Pure-NumPy Scratch DNNs + fitted TF-IDF & SVD+Scaler transform bundles
    if (MODELS_DIR / "yt_best_dnn.npz").exists() and (MODELS_DIR / "yt_tfidf_vectorizer.joblib").exists():
        artifacts["yt_vec"] = joblib.load(MODELS_DIR / "yt_tfidf_vectorizer.joblib")
        artifacts["yt_svd"] = joblib.load(MODELS_DIR / "yt_svd_scaler_250.joblib")
        artifacts["YouTube — Scratch NumPy DNN (Best Val)"] = ("yt_dnn", ScratchDNN.load(MODELS_DIR / "yt_best_dnn"))

    if (MODELS_DIR / "combined_best_dnn.npz").exists() and (MODELS_DIR / "combined_tfidf_vectorizer.joblib").exists():
        artifacts["comb_vec"] = joblib.load(MODELS_DIR / "combined_tfidf_vectorizer.joblib")
        artifacts["comb_svd"] = joblib.load(MODELS_DIR / "combined_svd_scaler_250.joblib")
        artifacts["Combined (HI+Hinglish) — Scratch NumPy DNN"] = ("comb_dnn", ScratchDNN.load(MODELS_DIR / "combined_best_dnn"))

    return artifacts


st.title("💬 Hindi–Hinglish Sentiment Analysis")
st.caption("UCS551 Mini Project — Traditional ML Pipelines & Pure-NumPy Deep Neural Network from Scratch")

artifacts = load_artifacts()
model_choices = [k for k in artifacts.keys() if not k.endswith(("_vec", "_svd"))]

if not model_choices:
    st.error("No trained models found in `models/`. Run `python main.py` first.")
    st.stop()

col1, col2 = st.columns([2, 1])
with col1:
    selected_model = st.selectbox("Select trained model:", model_choices, index=0)
with col2:
    chosen_example = st.selectbox("Try an example:", ["(Custom input)"] + EXAMPLES)

default_text = "" if chosen_example == "(Custom input)" else chosen_example
user_text = st.text_area(
    "Enter a Hindi (Devanagari) or Hinglish (Roman) comment:",
    value=default_text,
    height=110,
    placeholder="Type a comment here...",
)

if st.button("Analyze Sentiment", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text before clicking Analyze.")
    else:
        script = detect_script(user_text)
        cleaned = clean_text(user_text, remove_stopwords=False, keep_emojis=True)
        mode, model = artifacts[selected_model]

        if mode == "pipeline":
            probs = model.predict_proba([cleaned])[0]
        elif mode == "yt_dnn":
            svd, scaler = artifacts["yt_svd"]
            X = scaler.transform(svd.transform(artifacts["yt_vec"].transform([cleaned])))
            probs = model.predict_proba(X)[0]
        else:
            svd, scaler = artifacts["comb_svd"]
            X = scaler.transform(svd.transform(artifacts["comb_vec"].transform([cleaned])))
            probs = model.predict_proba(X)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]

        emoji_map = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
        st.subheader(f"{emoji_map[pred_label]} Predicted Sentiment: **{pred_label}** ({probs[pred_idx]*100:.1f}%)")
        st.write(f"**Detected Script:** `{script}` | **Cleaned Text:** `{cleaned}`")

        if script == "Devanagari" and selected_model.startswith("YouTube"):
            st.info("Tip: YouTube-only models were trained on Roman-script Hinglish. Select a **Combined (HI+Hinglish)** model for Devanagari Hindi!")

        prob_dict = {cls: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)}
        for cls in CLASS_NAMES:
            st.write(f"{cls}: {prob_dict[cls]*100:.2f}%")
            st.progress(min(1.0, max(0.0, prob_dict[cls])))
