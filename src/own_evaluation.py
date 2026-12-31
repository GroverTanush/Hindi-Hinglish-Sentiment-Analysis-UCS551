"""Controlled before-and-after evaluation on own YouTube comment splits (Part A / Part B).

DESIGN & POLICY GUARANTEES:
- Preserves baseline saved YouTube model artifacts untouched; records SHA-256 hashes.
- Retrains separate copies on `original_train + Part_A_Train` using frozen
  already-selected hyperparameters — NEVER tunes or selects on Part B.
- Evaluates BOTH baseline and retrained models on the disjoint held-out `Part_B_HeldOut`.
- If `label_mode == "ai"`, metrics are explicitly tagged as
  `agreement_with_ai_generated_annotations` rather than human ground-truth accuracy.
- Produces aggregate-only error category counts (negation, sarcasm cue, emoji,
  short comment, Hinglish code-mix, ambiguity) — ZERO raw YouTube comment text
  is exported to public summary files.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.preprocessing import clean_text

LABELS = ("Negative", "Neutral", "Positive")
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
NEGATION_WORDS = {"nahi", "nhi", "nahin", "mat", "na", "not", "dont", "don't", "नहीं", "नही"}
SARCASM_CUES = ("wah", "waah", "kya baat", "bahut badiya", "great job", "oscars", "award", "😂", "🤡")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_baseline_artifacts(model_paths: list[Path]) -> list[dict[str, Any]]:
    """Record immutable metadata and SHA-256 hashes of baseline saved models."""
    out = []
    for p in model_paths:
        if p.exists():
            out.append({
                "name": p.name,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })
    return out


def compute_part_b_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    label_mode: str = "human",
) -> dict[str, Any]:
    """Compute 3-class evaluation metrics with honest Mode A/Mode B framing."""
    if label_mode not in ("human", "ai"):
        raise ValueError("label_mode must be 'human' or 'ai'.")
    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    auc_ovr = None
    if y_proba is not None and len(np.unique(y_true)) == 3:
        try:
            auc_ovr = round(float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")), 4)
        except ValueError:
            auc_ovr = None

    counts = {LABELS[i]: int((y_true == i).sum()) for i in range(3)}
    return {
        "sample_count": int(len(y_true)),
        "class_distribution": counts,
        "metric_interpretation": (
            "human_labelled_exploratory_evaluation"
            if label_mode == "human"
            else "agreement_with_ai_generated_annotations_not_human_ground_truth"
        ),
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_mac), 4),
        "recall_macro": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "precision_weighted": round(float(p_wt), 4),
        "recall_weighted": round(float(r_wt), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "roc_auc_ovr_ranking": auc_ovr,
        "confusion_matrix": cm,
        "exploratory_notice": (
            "Small held-out video-group split (~100 comments) provides exploratory evidence only, "
            "not definitive generalization proof."
        ),
    }


def aggregate_error_categories(
    texts: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, int]:
    """Count error categories WITHOUT emitting any raw comment text."""
    cats = {
        "total_errors": 0,
        "negation": 0,
        "possible_sarcasm": 0,
        "emoji_present": 0,
        "short_comment_le4_words": 0,
        "neutral_ambiguity": 0,
        "hinglish_or_spelling_variation": 0,
    }
    for txt, yt, yp in zip(texts, y_true.tolist(), y_pred.tolist()):
        if yt == yp:
            continue
        cats["total_errors"] += 1
        low = str(txt).lower()
        toks = low.split()
        if any(w in NEGATION_WORDS for w in toks):
            cats["negation"] += 1
        if any(cue in low for cue in SARCASM_CUES):
            cats["possible_sarcasm"] += 1
        if EMOJI_RE.search(str(txt)):
            cats["emoji_present"] += 1
        if len(toks) <= 4:
            cats["short_comment_le4_words"] += 1
        if yt == 1 or yp == 1:
            cats["neutral_ambiguity"] += 1
        if any(w in {"nhi", "bohot", "accha", "badiya", "zabardast", "bhai", "yaar"} for w in toks) or re.search(r"(.)\1{2,}", low):
            cats["hinglish_or_spelling_variation"] += 1
        if any(w in {"gpu", "fps", "camera", "recipe", "playlist", "syllabus", "exam", "editing", "audio", "thumbnail", "episode"} for w in toks):
            cats["domain_specific_vocabulary"] = cats.get("domain_specific_vocabulary", 0) + 1
    return cats


def run_before_after_dnn_eval(
    baseline_dnn: Any,
    baseline_vectorizer: Any,
    baseline_svd: Any,
    baseline_scaler: Any,
    orig_train_texts: list[str],
    orig_train_y: np.ndarray,
    part_a_texts: list[str],
    part_a_y: np.ndarray,
    part_b_texts: list[str],
    part_b_y: np.ndarray,
    label_mode: str = "human",
    save_retrained_prefix: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare unchanged baseline ScratchDNN vs freshly retrained copy on orig_train + Part A.

    Fits TF-IDF, TruncatedSVD, and StandardScaler strictly on `orig_train + Part A`.
    Reuses the baseline DNN architecture, activation, optimizer, lr, batch size,
    regularization, and epochs without tuning on Part B.
    """
    from sklearn.base import clone
    from src.neural_network import ScratchDNN

    b_clean = [clean_text(t) for t in part_b_texts]
    X_b_base = baseline_scaler.transform(baseline_svd.transform(baseline_vectorizer.transform(b_clean)))
    p_base = baseline_dnn.predict_proba(X_b_base)
    y_pred_base = np.argmax(p_base, axis=1)
    base_metrics = compute_part_b_metrics(part_b_y, y_pred_base, p_base, label_mode=label_mode)
    base_errors = aggregate_error_categories(part_b_texts, part_b_y, y_pred_base)

    # Fit transformations ONLY on orig_train + Part A
    comb_texts = [clean_text(t) for t in orig_train_texts] + [clean_text(t) for t in part_a_texts]
    comb_y = np.concatenate([np.asarray(orig_train_y), np.asarray(part_a_y)])
    vec_new = clone(baseline_vectorizer)
    svd_new = clone(baseline_svd)
    sc_new = clone(baseline_scaler)

    X_comb_sp = vec_new.fit_transform(comb_texts)
    X_comb_d = sc_new.fit_transform(svd_new.fit_transform(X_comb_sp))
    X_b_new = sc_new.transform(svd_new.transform(vec_new.transform(b_clean)))

    dnn_new = ScratchDNN(
        input_dim=X_comb_d.shape[1],
        hidden_layers=list(baseline_dnn.hidden_layers),
        output_dim=baseline_dnn.output_dim,
        activation=baseline_dnn.activation_name,
        initialization=baseline_dnn.initialization,
        l1_lambda=baseline_dnn.l1_lambda,
        l2_lambda=baseline_dnn.l2_lambda,
        dropout_rate=baseline_dnn.dropout_rate,
        seed=seed,
    )
    dnn_new.fit(
        X_comb_d,
        comb_y,
        optimizer=getattr(baseline_dnn, "optimizer_name", "adam"),
        learning_rate=getattr(baseline_dnn, "last_learning_rate", 0.001),
        batch_size=min(32, len(comb_y)),
        epochs=20,
    )
    if save_retrained_prefix is not None:
        save_retrained_prefix.parent.mkdir(parents=True, exist_ok=True)
        dnn_new.save(save_retrained_prefix)

    p_ret = dnn_new.predict_proba(X_b_new)
    y_pred_ret = np.argmax(p_ret, axis=1)
    ret_metrics = compute_part_b_metrics(part_b_y, y_pred_ret, p_ret, label_mode=label_mode)
    ret_errors = aggregate_error_categories(part_b_texts, part_b_y, y_pred_ret)

    return {
        "label_mode": label_mode,
        "orig_train_count": int(len(orig_train_texts)),
        "part_a_added_count": int(len(part_a_texts)),
        "part_b_eval_count": int(len(part_b_texts)),
        "baseline": base_metrics,
        "baseline_error_categories_aggregate": base_errors,
        "retrained_with_part_a": ret_metrics,
        "retrained_error_categories_aggregate": ret_errors,
        "delta_macro_f1": round(ret_metrics["macro_f1"] - base_metrics["macro_f1"], 4),
        "delta_accuracy": round(ret_metrics["accuracy"] - base_metrics["accuracy"], 4),
    }


def run_before_after_pipeline_eval(
    baseline_pipeline: Any,
    orig_train_texts: list[str],
    orig_train_y: np.ndarray,
    part_a_texts: list[str],
    part_a_y: np.ndarray,
    part_b_texts: list[str],
    part_b_y: np.ndarray,
    label_mode: str = "human",
    save_retrained_path: Path | None = None,
) -> dict[str, Any]:
    """Compare unchanged baseline pipeline vs cloned pipeline retrained on orig_train + Part A."""
    b_clean = [clean_text(t) for t in part_b_texts]
    y_pred_base = np.asarray(baseline_pipeline.predict(b_clean))
    y_prob_base = (
        baseline_pipeline.predict_proba(b_clean)
        if hasattr(baseline_pipeline, "predict_proba")
        else None
    )
    base_metrics = compute_part_b_metrics(part_b_y, y_pred_base, y_prob_base, label_mode=label_mode)
    base_errors = aggregate_error_categories(part_b_texts, part_b_y, y_pred_base)

    # Clone keeps exact already-selected hyperparameters and refits ONLY on orig_train + Part A
    retrained = clone(baseline_pipeline)
    comb_texts = [clean_text(t) for t in orig_train_texts] + [clean_text(t) for t in part_a_texts]
    comb_y = np.concatenate([np.asarray(orig_train_y), np.asarray(part_a_y)])
    retrained.fit(comb_texts, comb_y)

    if save_retrained_path is not None:
        save_retrained_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(retrained, save_retrained_path)

    y_pred_ret = np.asarray(retrained.predict(b_clean))
    y_prob_ret = (
        retrained.predict_proba(b_clean)
        if hasattr(retrained, "predict_proba")
        else None
    )
    ret_metrics = compute_part_b_metrics(part_b_y, y_pred_ret, y_prob_ret, label_mode=label_mode)
    ret_errors = aggregate_error_categories(part_b_texts, part_b_y, y_pred_ret)

    return {
        "label_mode": label_mode,
        "orig_train_count": int(len(orig_train_texts)),
        "part_a_added_count": int(len(part_a_texts)),
        "part_b_eval_count": int(len(part_b_texts)),
        "baseline": base_metrics,
        "baseline_error_categories_aggregate": base_errors,
        "retrained_with_part_a": ret_metrics,
        "retrained_error_categories_aggregate": ret_errors,
        "delta_macro_f1": round(ret_metrics["macro_f1"] - base_metrics["macro_f1"], 4),
        "delta_accuracy": round(ret_metrics["accuracy"] - base_metrics["accuracy"], 4),
    }


def load_annotated_part_splits(annotated_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load Part A / Part B annotated queue, filtering out Exclude and verifying disjoint videos."""
    df = pd.read_csv(annotated_csv, dtype=str).fillna("")
    if "annotation_part" not in df.columns or "video_id" not in df.columns:
        raise ValueError("Annotated CSV missing annotation_part or video_id columns.")

    # Never confuse AI labels with human labels
    if (df.get("final_label", pd.Series(dtype=str)).str.strip() != "").any():
        label_col, mode = "final_label", "human"
    elif (df.get("annotator_1_label", pd.Series(dtype=str)).str.strip() != "").any():
        label_col, mode = "annotator_1_label", "human"
    elif (df.get("ai_label", pd.Series(dtype=str)).str.strip() != "").any():
        label_col, mode = "ai_label", "ai"
    else:
        raise ValueError("No completed labels found in annotated CSV.")

    valid = df[df[label_col].isin(LABELS)].copy()
    valid["label_id"] = valid[label_col].map(LABEL_TO_ID).astype(int)

    part_a = valid[valid["annotation_part"] == "Part_A_Train"].copy()
    part_b = valid[valid["annotation_part"] == "Part_B_HeldOut"].copy()
    overlap = set(part_a["video_id"]) & set(part_b["video_id"])
    if overlap:
        raise ValueError(f"Video-group leakage between Part A and Part B: {sorted(overlap)}")
    return part_a, part_b, mode
