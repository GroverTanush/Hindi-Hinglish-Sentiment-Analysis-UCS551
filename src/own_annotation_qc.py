"""Annotation quality checks, Mode B two-pass AI adjudication & blinded 50-sample review.

STRICT ACADEMIC INTEGRITY RULES:
- AI-generated labels NEVER populate human annotator fields (`annotator_1_label`, `annotator_2_label`).
- Cohen's Kappa between two AI passes is reported strictly as `ai_to_ai_consistency`,
  NOT human inter-annotator agreement or accuracy.
- Always discloses when no human ground truth exists.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.annotation import cohens_kappa

ALLOWED_4_LABELS = ("Negative", "Neutral", "Positive", "Exclude")
AI_DISCLOSURE_STATEMENT = (
    "No human ground truth was established for these AI-annotated comments. "
    "Results against these labels measure model agreement with AI annotations, "
    "not verified human sentiment accuracy."
)

TWO_PASS_AI_COLUMNS = [
    "sample_id",
    "pass_1_label",
    "pass_1_provider",
    "pass_1_model",
    "pass_2_label",
    "pass_2_provider",
    "pass_2_model",
    "consistency_type",
    "disagreement_flag",
    "third_review_label",
    "adjudication_reason",
    "confidence",
    "final_ai_label",
    "annotation_origin",
]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\u0900-\u097F\s]", "", str(s).lower())).strip()


def merge_two_pass_ai_annotations(
    pass1_df: pd.DataFrame,
    pass2_df: pd.DataFrame,
    third_review_df: pd.DataFrame | None = None,
    pass1_provider: str = "",
    pass1_model: str = "",
    pass2_provider: str = "",
    pass2_model: str = "",
) -> pd.DataFrame:
    """Combine Pass 1, Pass 2 (fresh shuffled context), and optional Third Review.

    Refuses to hide disagreements. Labels same-model reruns honestly as
    `repeated_pass_consistency` rather than `independent_model_annotation`.
    """
    p1 = pass1_df[["sample_id", "label"]].rename(columns={"label": "pass_1_label"}).copy()
    p2 = pass2_df[["sample_id", "label"]].rename(columns={"label": "pass_2_label"}).copy()
    merged = p1.merge(p2, on="sample_id", how="outer").fillna("")

    same_model = (pass1_provider == pass2_provider and pass1_model == pass2_model)
    consistency_type = "repeated_pass_consistency" if same_model else "independent_model_annotation"

    merged["pass_1_provider"] = pass1_provider
    merged["pass_1_model"] = pass1_model
    merged["pass_2_provider"] = pass2_provider
    merged["pass_2_model"] = pass2_model
    merged["consistency_type"] = consistency_type
    merged["disagreement_flag"] = (
        (merged["pass_1_label"] != "") & (merged["pass_2_label"] != "") & (merged["pass_1_label"] != merged["pass_2_label"])
    )

    if third_review_df is not None and not third_review_df.empty:
        tr = third_review_df[["sample_id", "third_review_label", "adjudication_reason", "confidence"]].copy()
        merged = merged.merge(tr, on="sample_id", how="left")
    else:
        merged["third_review_label"] = ""
        merged["adjudication_reason"] = ""
        merged["confidence"] = "medium"

    merged["third_review_label"] = merged["third_review_label"].fillna("")
    merged["adjudication_reason"] = merged["adjudication_reason"].fillna("")
    merged["confidence"] = merged["confidence"].fillna("low")

    finals = []
    for _, r in merged.iterrows():
        l1, l2, l3 = r["pass_1_label"], r["pass_2_label"], r["third_review_label"]
        if l1 and l2 and l1 == l2:
            finals.append(l1)
        elif l3 in ALLOWED_4_LABELS:
            finals.append(l3)
        else:
            finals.append("Exclude")  # uncertain unresolved disagreement — never fabricate consensus
    merged["final_ai_label"] = finals
    merged["annotation_origin"] = "ai_generated_not_human"
    return merged[TWO_PASS_AI_COLUMNS]


def run_annotation_quality_checks(
    df: pd.DataFrame,
    label_col: str,
    text_col: str = "text_masked",
    mode: str = "human",
    second_label_col: str | None = None,
) -> dict[str, Any]:
    """Run all 10 annotation quality checks with truthful Kappa terminology."""
    if mode not in ("human", "ai"):
        raise ValueError("mode must be 'human' or 'ai'.")
    allowed = set(ALLOWED_4_LABELS)
    labels = df[label_col].fillna("").astype(str).str.strip()
    texts = df[text_col].fillna("").astype(str)

    missing_count = int((labels == "").sum())
    invalid_vals = sorted(set(labels) - allowed - {""})
    invalid_count = int(labels.isin(invalid_vals).sum()) if invalid_vals else 0
    exact_dup_count = int(texts.duplicated().sum())
    norms = texts.map(_norm_text)
    norm_dup_count = int(norms.duplicated().sum())

    # Flag identical normalized texts that received conflicting labels
    non_empty = df.assign(_norm=norms, _lbl=labels)
    non_empty = non_empty[(non_empty["_norm"] != "") & (non_empty["_lbl"].isin(allowed))]
    inconsistent_texts = int(
        (non_empty.groupby("_norm")["_lbl"].nunique() > 1).sum()
    )

    low_conf = 0
    if "low_confidence" in df.columns:
        low_conf = int(df["low_confidence"].astype(str).str.lower().isin(["true", "1", "yes"]).sum())
    elif "confidence" in df.columns:
        low_conf = int(df["confidence"].astype(str).str.lower().eq("low").sum())

    kappa_val = None
    kappa_3class = None
    disagreements = 0
    disagreements_3class = 0
    if second_label_col and second_label_col in df.columns:
        l2 = df[second_label_col].fillna("").astype(str).str.strip()
        paired = labels.isin(allowed) & l2.isin(allowed)
        disagreements = int((paired & (labels != l2)).sum())
        if int(paired.sum()) > 0:
            kappa_val = round(
                cohens_kappa(labels[paired].tolist(), l2[paired].tolist(), categories=ALLOWED_4_LABELS),
                4,
            )
        sent3 = ("Negative", "Neutral", "Positive")
        paired3 = labels.isin(sent3) & l2.isin(sent3)
        disagreements_3class = int((paired3 & (labels != l2)).sum())
        if int(paired3.sum()) > 0:
            kappa_3class = round(
                cohens_kappa(labels[paired3].tolist(), l2[paired3].tolist(), categories=sent3),
                4,
            )

    result: dict[str, Any] = {
        "total_rows": int(len(df)),
        "label_mode": mode,
        "all_labels_valid": (missing_count == 0 and invalid_count == 0),
        "missing_labels": missing_count,
        "invalid_labels": invalid_count,
        "invalid_label_values": invalid_vals,
        "exact_duplicate_texts": exact_dup_count,
        "normalized_duplicate_texts": norm_dup_count,
        "inconsistent_repeated_texts": inconsistent_texts,
        "class_counts": {c: int((labels == c).sum()) for c in ALLOWED_4_LABELS},
        "excluded_count": int((labels == "Exclude").sum()),
        "low_confidence_count": low_conf,
        "disagreements_count": disagreements,
        "disagreements_3class_count": disagreements_3class,
        "cohens_kappa": kappa_val,
        "cohens_kappa_4class": kappa_val,
        "cohens_kappa_3class_sentiment_only": kappa_3class,
        "kappa_metric_type": (
            "inter_annotator_agreement" if mode == "human" else "ai_to_ai_consistency"
        ),
    }
    if mode == "ai":
        result["disclosure"] = AI_DISCLOSURE_STATEMENT
    return result


def select_blinded_quality_review(
    df: pd.DataFrame,
    n_samples: int = 50,
    seed: int = 77,
    text_col: str = "text_masked",
) -> pd.DataFrame:
    """Select up to 50 samples for blinded quality review (no model predictions exposed)."""
    k = min(n_samples, len(df))
    if k == 0:
        return pd.DataFrame(columns=["sample_id", "text_for_review", "review_label", "correction_reason"])
    sampled = df.sample(n=k, random_state=seed).reset_index(drop=True)
    return pd.DataFrame({
        "sample_id": sampled["sample_id"].astype(str),
        "text_for_review": sampled[text_col].astype(str),
        "review_label": "",
        "correction_reason": "",
    })
