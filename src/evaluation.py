"""Evaluation metrics, comparison tables, and error analysis utilities."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from .utils import CLASS_NAMES


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    training_time: float = 0.0,
    inference_time: float = 0.0,
    model_name: str = "",
) -> dict[str, Any]:
    """Compute full suite of classification metrics for 3-class sentiment."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_t, y_p))
    prec_macro = float(precision_score(y_t, y_p, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_t, y_p, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_t, y_p, average="weighted", zero_division=0))
    prec_weighted = float(precision_score(y_t, y_p, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_t, y_p, average="weighted", zero_division=0))

    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
    report = classification_report(
        y_t,
        y_p,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    roc_auc = None
    if y_proba is not None:
        try:
            probs = np.asarray(y_proba, dtype=np.float64)
            if probs.shape[1] == 3 and len(np.unique(y_t)) == 3:
                y_bin = label_binarize(y_t, classes=[0, 1, 2])
                roc_auc = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
        except Exception:
            roc_auc = None

    return {
        "model": model_name,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "weighted_f1": round(f1_weighted, 4),
        "roc_auc_ovr": round(roc_auc, 4) if roc_auc is not None else None,
        "training_time_sec": round(float(training_time), 4),
        "inference_time_sec": round(float(inference_time), 6),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            c: {
                "precision": round(float(report[c]["precision"]), 4),
                "recall": round(float(report[c]["recall"]), 4),
                "f1": round(float(report[c]["f1-score"]), 4),
                "support": int(report[c]["support"]),
            }
            for c in CLASS_NAMES
        },
    }


def timed_predict(model: Any, X: Any) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Run prediction and optional predict_proba while timing inference."""
    t0 = time.perf_counter()
    y_pred = model.predict(X)
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X)
        except Exception:
            y_proba = None
    elapsed = time.perf_counter() - t0
    return np.asarray(y_pred), y_proba, elapsed


def categorize_error_reason(text: str, true_label: str, pred_label: str) -> str:
    """Assign heuristic linguistic tag(s) to help categorize actual misclassifications."""
    t = str(text)
    tl = t.lower()
    reasons: list[str] = []

    words = tl.split()
    if len(words) <= 3:
        reasons.append("short_comment")
    neg_markers = ("nahi", "nhi", "na ", "mat ", "not ", "no ", "never", "नहीं", "ना", "मत")
    if any(m in tl for m in neg_markers):
        reasons.append("negation")
    sarcasm_markers = ("waah", "wah ", "great job", "shabash", "kamal kar diya", "kya baat", "😂", "🤣", "🙄")
    if any(m in tl for m in sarcasm_markers) and (
        (true_label == "Negative" and pred_label == "Positive")
        or (true_label == "Positive" and pred_label == "Negative")
    ):
        reasons.append("possible_sarcasm")
    if any(ch in t for ch in "😀😃😄😁😆😅🤣😂😊😍🥰😘😎🔥❤️👍👎😡😠😢😭💔🙄👏🙏"):
        reasons.append("emoji_present")
    if true_label == "Neutral" or pred_label == "Neutral":
        reasons.append("neutral_ambiguity")
    if any(c.isalpha() and ord(c) < 128 for c in t) and any(
        w in tl for w in ("hai", "hain", "kya", "bhai", "bahut", "bohot", "accha", "bekar", "bakwas", "mast", "thk", "theek")
    ):
        reasons.append("hinglish_code_mixed")
    if not reasons:
        reasons.append("context_or_spelling_variation")
    return "; ".join(reasons)


def build_error_analysis_df(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    id_to_label: dict[int, str] | None = None,
    model_name: str = "model",
) -> pd.DataFrame:
    """Create a DataFrame of actual misclassified test samples with reasons."""
    if id_to_label is None:
        id_to_label = {0: "Negative", 1: "Neutral", 2: "Positive"}

    err_mask = np.asarray(y_true) != np.asarray(y_pred)
    err_df = df_test.iloc[np.where(err_mask)[0]].copy()
    err_true = np.asarray(y_true)[err_mask]
    err_pred = np.asarray(y_pred)[err_mask]

    err_df["model"] = model_name
    err_df["true_label"] = [id_to_label[int(c)] for c in err_true]
    err_df["pred_label"] = [id_to_label[int(c)] for c in err_pred]
    if y_proba is not None:
        p = np.asarray(y_proba)[err_mask]
        err_df["pred_confidence"] = np.round(np.max(p, axis=1), 4)
        err_df["true_class_prob"] = np.round(p[np.arange(len(p)), err_true], 4)

    text_col = "original_text" if "original_text" in err_df.columns else err_df.columns[0]
    err_df["error_tags"] = [
        categorize_error_reason(txt, tl, pl)
        for txt, tl, pl in zip(err_df[text_col], err_df["true_label"], err_df["pred_label"])
    ]
    return err_df.reset_index(drop=True)
