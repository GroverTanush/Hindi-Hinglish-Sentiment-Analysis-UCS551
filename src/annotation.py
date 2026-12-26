"""Human annotation workflow, schema validation, rating mapping, and Cohen's Kappa.

IMPORTANT:
- No LLM or automated classifier may generate final human ground-truth labels.
- Rating-derived labels (e.g., 1-5 stars -> Neg/Neu/Pos) are explicitly tagged
  ``rating_derived``, never ``human_annotated``.
- Cohen's Kappa is computed strictly from real paired human annotations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

VALID_SENTIMENT_LABELS = ("Negative", "Neutral", "Positive")
VALID_LABEL_SOURCES = (
    "original_dataset_label",
    "human_annotated",
    "rating_derived",
)

ANNOTATION_COLUMNS = [
    "sample_id",
    "text_raw",
    "annotator_1_label",
    "annotator_2_label",
    "final_adjudicated_label",
    "disagreement_status",
    "notes",
]


def map_five_point_rating(rating: float | int | None) -> str | None:
    """Map a genuine 5-point numerical rating to sentiment polarity.

    1-2 -> Negative, 3 -> Neutral, 4-5 -> Positive.
    Returns None for missing or out-of-range values.
    """
    if rating is None or (isinstance(rating, float) and np.isnan(rating)):
        return None
    try:
        val = float(rating)
    except (TypeError, ValueError):
        return None
    if val in (1.0, 2.0):
        return "Negative"
    if val == 3.0:
        return "Neutral"
    if val in (4.0, 5.0):
        return "Positive"
    return None


def cohens_kappa(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    categories: Sequence[str] = VALID_SENTIMENT_LABELS,
) -> float:
    """Compute exact Cohen's Kappa between two annotators on paired items.

    Formula:
        kappa = (p_o - p_e) / (1 - p_e)
    where p_o is observed agreement and p_e is chance agreement from marginals.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("Annotator label sequences must have equal length.")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's Kappa on zero paired annotations.")

    cat_set = set(categories)
    for a, b in zip(labels_a, labels_b):
        if a not in cat_set or b not in cat_set:
            raise ValueError(f"Invalid label pair ({a!r}, {b!r}); expected values in {categories}.")

    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / float(n)
    expected = 0.0
    for c in categories:
        pa = sum(1 for a in labels_a if a == c) / float(n)
        pb = sum(1 for b in labels_b if b == c) / float(n)
        expected += pa * pb

    if np.isclose(1.0 - expected, 0.0):
        return 1.0 if np.isclose(observed, 1.0) else 0.0
    return float((observed - expected) / (1.0 - expected))


def validate_annotation_df(df: pd.DataFrame) -> list[str]:
    """Validate annotation table schema, unique IDs, and allowed label values."""
    issues: list[str] = []
    missing_cols = [c for c in ANNOTATION_COLUMNS if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")
        return issues

    if df["sample_id"].isna().any():
        issues.append("Found null values in sample_id.")
    if df["sample_id"].duplicated().any():
        issues.append("Found duplicate sample_id entries.")
    if df["text_raw"].isna().any():
        issues.append("Found null values in text_raw.")

    allowed = set(VALID_SENTIMENT_LABELS) | {""}
    for col in ("annotator_1_label", "annotator_2_label", "final_adjudicated_label"):
        vals = df[col].fillna("").astype(str).str.strip()
        bad = sorted(set(vals) - allowed)
        if bad:
            issues.append(f"Invalid labels in {col}: {bad}")
    return issues


def compute_disagreement_status(df: pd.DataFrame) -> pd.DataFrame:
    """Annotate each row with 'agree', 'disagree', or 'pending'."""
    out = df.copy()
    statuses = []
    for a1, a2 in zip(
        out["annotator_1_label"].fillna("").astype(str).str.strip(),
        out["annotator_2_label"].fillna("").astype(str).str.strip(),
    ):
        if not a1 or not a2:
            statuses.append("pending")
        elif a1 == a2:
            statuses.append("agree")
        else:
            statuses.append("disagree")
    out["disagreement_status"] = statuses
    return out


def summarize_annotations(df: pd.DataFrame) -> dict[str, object]:
    """Return completion counts, disagreement count, and Cohen's Kappa if paired."""
    checked = compute_disagreement_status(df)
    a1 = checked["annotator_1_label"].fillna("").astype(str).str.strip()
    a2 = checked["annotator_2_label"].fillna("").astype(str).str.strip()
    both_mask = (a1 != "") & (a2 != "")
    n_both = int(both_mask.sum())

    kappa = None
    if n_both > 0:
        kappa = round(cohens_kappa(a1[both_mask].tolist(), a2[both_mask].tolist()), 4)

    return {
        "total_items": int(len(checked)),
        "annotator_1_completed": int((a1 != "").sum()),
        "annotator_2_completed": int((a2 != "").sum()),
        "paired_completed": n_both,
        "agreements": int((checked["disagreement_status"] == "agree").sum()),
        "disagreements": int((checked["disagreement_status"] == "disagree").sum()),
        "pending": int((checked["disagreement_status"] == "pending").sum()),
        "cohens_kappa": kappa,
        "human_annotation_status": (
            "complete" if n_both == len(checked) and len(checked) > 0
            else ("in_progress" if (a1 != "").any() or (a2 != "").any() else "pending_human_input")
        ),
    }


def build_blind_annotation_template(
    samples: Iterable[tuple[str, str]],
    out_path: Path | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a shuffled blind annotation template with no pre-filled labels."""
    rows = [
        {
            "sample_id": str(sid),
            "text_raw": str(txt),
            "annotator_1_label": "",
            "annotator_2_label": "",
            "final_adjudicated_label": "",
            "disagreement_status": "pending",
            "notes": "",
        }
        for sid, txt in samples
    ]
    df = pd.DataFrame(rows, columns=ANNOTATION_COLUMNS)
    if len(df) > 1:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8")
    return df
