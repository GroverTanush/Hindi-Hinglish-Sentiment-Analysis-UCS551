"""Streamlit Blind Annotation Tool for UCS551 (Tasks 1 & Own YouTube Collection).

Supports TWO cleanly separated queues:
1. Public Zenodo 2841848 ODC-BY queue (`data/annotation_template.csv`, 100 rows, 3 classes).
2. Private own-collection YouTube API queue (`data/own_collection/private/annotation_queue_300.csv`,
   ~200 Part A + ~100 disjoint Part B video-group comments, 4 classes incl. Exclude).

STRICT INTEGRITY GUARANTEES:
- Never displays existing model predictions or AI-generated labels during annotation.
- Never writes AI labels into human annotator fields (`annotator_1_label` / `annotator_2_label`).
- Records explicit `annotator_type`, anonymized `annotator_code`, and UTC `annotation_date`.
- Supports independent 100-comment human overlap and exact Cohen's Kappa calculation.
- Saves progress incrementally locally (gitignored) and supports CSV export.
"""

from __future__ import annotations

import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation import (
    ANNOTATION_COLUMNS,
    VALID_SENTIMENT_LABELS,
    cohens_kappa,
    compute_disagreement_status,
    summarize_annotations,
)
from src.utils import DATA_DIR

ZENODO_TEMPLATE_PATH = DATA_DIR / "annotation_template.csv"
OWN_QUEUE_500_PATH = DATA_DIR / "own_collection" / "private" / "annotation_queue_500.csv"
OWN_QUEUE_300_PATH = DATA_DIR / "own_collection" / "private" / "annotation_queue_300.csv"
PROG_DIR = DATA_DIR / "annotation_progress"

st.set_page_config(page_title="Blind Annotation Tool (UCS551)", page_icon="📝", layout="centered")
st.title("📝 Blind Sentiment Annotation Tool")
st.caption("UCS551 — Authors: Tanush Grover (1024030666), Krish Agrawal (1024031155) | Group: 3C51 (COE)")

queue_options = {}
if ZENODO_TEMPLATE_PATH.exists():
    queue_options["Public Zenodo 2841848 (100 rows, 3 classes)"] = ("zenodo", ZENODO_TEMPLATE_PATH)
if OWN_QUEUE_500_PATH.exists():
    queue_options["Own YouTube API Queue (500 rows, 70/30 Part A/B, 4 classes incl. Exclude)"] = ("own_yt", OWN_QUEUE_500_PATH)
elif OWN_QUEUE_300_PATH.exists():
    queue_options["Own YouTube API Queue (300 rows, Part A/B, 4 classes incl. Exclude)"] = ("own_yt", OWN_QUEUE_300_PATH)

if not queue_options:
    st.warning("No annotation queue found. Run `python data_collection/build_task1_artifacts.py` or complete authorized collection first.")
    st.stop()

choice_label = st.selectbox("Select annotation queue:", list(queue_options.keys()))
queue_mode, template_path = queue_options[choice_label]
is_own = queue_mode == "own_yt"
allowed_labels = ("Negative", "Neutral", "Positive", "Exclude") if is_own else VALID_SENTIMENT_LABELS

base_df = pd.read_csv(template_path, dtype=str).fillna("")
text_col = "text_masked" if (is_own and "text_masked" in base_df.columns) else "text_raw"
PROG_DIR.mkdir(parents=True, exist_ok=True)
save_prefix = "own_yt" if is_own else "zenodo"

tab_annotate, tab_adjudicate = st.tabs(["Blind Annotation", "Adjudication & Cohen's Kappa"])

with tab_annotate:
    col_a, col_b = st.columns(2)
    annotator_role = col_a.radio("Annotator slot (blind):", ["annotator_1", "annotator_2"], horizontal=True)
    annotator_code = col_b.text_input(
        "Anonymized annotator code (e.g., H1, H2):",
        value="H1" if annotator_role == "annotator_1" else "H2",
    )
    st.info(
        "Model predictions and any other annotator/AI labels are **completely hidden**. "
        "Annotator identity is recorded separately from project authorship."
    )

    prog_path = PROG_DIR / f"{save_prefix}_{annotator_role}_labels.csv"
    if prog_path.exists():
        saved = pd.read_csv(prog_path, dtype=str).fillna("")
        label_map = dict(zip(saved["sample_id"], saved["label"]))
        note_map = dict(zip(saved["sample_id"], saved.get("notes", [""] * len(saved))))
        date_map = dict(zip(saved["sample_id"], saved.get("annotation_date", [""] * len(saved))))
        code_map = dict(zip(saved["sample_id"], saved.get("annotator_code", [""] * len(saved))))
    else:
        label_map, note_map, date_map, code_map = {}, {}, {}, {}

    ids = base_df["sample_id"].tolist()
    rng = random.Random(101 if annotator_role == "annotator_1" else 202)
    rng.shuffle(ids)
    # For own_yt annotator_2, support a deterministic 100-comment independent overlap
    if is_own and annotator_role == "annotator_2" and len(ids) > 100:
        ids = ids[:100]
        st.caption("Second annotator mode: showing an independent **100-comment overlap** (first annotator hidden).")

    text_lookup = dict(zip(base_df["sample_id"], base_df[text_col]))
    pending_ids = [sid for sid in ids if not label_map.get(sid)]
    st.progress(1.0 - (len(pending_ids) / max(len(ids), 1)))
    st.write(f"Completed: **{len(ids) - len(pending_ids)} / {len(ids)}**")

    if not pending_ids:
        st.success("All items in your queue are labelled! Export your CSV below or open Adjudication.")
    else:
        sid = pending_ids[0]
        st.markdown(f"**Sample ID:** `{sid}`")
        st.info(text_lookup[sid])
        note = st.text_input("Optional note (sarcasm, negation, ambiguity, code-mixing):", key=f"note_{save_prefix}_{sid}")
        low_conf = st.checkbox("Low confidence / ambiguous case", key=f"lc_{save_prefix}_{sid}")

        btn_cols = st.columns(len(allowed_labels))
        chosen = None
        icons = {"Negative": "🔴", "Neutral": "🟡", "Positive": "🟢", "Exclude": "⚪"}
        for idx, lbl in enumerate(allowed_labels):
            if btn_cols[idx].button(f"{icons[lbl]} {lbl}", use_container_width=True):
                chosen = lbl

        if chosen:
            label_map[sid] = chosen
            note_map[sid] = note + (" [low_confidence]" if low_conf else "")
            date_map[sid] = datetime.now(timezone.utc).date().isoformat()
            code_map[sid] = annotator_code.strip() or ("H1" if annotator_role == "annotator_1" else "H2")
            out_df = pd.DataFrame([
                {
                    "sample_id": k,
                    "label": v,
                    "annotator_type": "human",
                    "annotator_code": code_map.get(k, ""),
                    "annotation_date": date_map.get(k, ""),
                    "notes": note_map.get(k, ""),
                }
                for k, v in label_map.items()
            ])
            out_df.to_csv(prog_path, index=False, encoding="utf-8")
            st.rerun()

    if label_map:
        export_df = pd.DataFrame([
            {
                "sample_id": k,
                "label": v,
                "annotator_type": "human",
                "annotator_code": code_map.get(k, ""),
                "annotation_date": date_map.get(k, ""),
                "notes": note_map.get(k, ""),
            }
            for k, v in label_map.items()
        ])
        st.download_button(
            f"Export {annotator_role} CSV",
            export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{save_prefix}_{annotator_role}_labels.csv",
            mime="text/csv",
        )

with tab_adjudicate:
    merged = base_df.copy()
    if "text_raw" not in merged.columns:
        merged["text_raw"] = merged[text_col]
    for role, col in (("annotator_1", "annotator_1_label"), ("annotator_2", "annotator_2_label")):
        p = PROG_DIR / f"{save_prefix}_{role}_labels.csv"
        if p.exists():
            sdf = pd.read_csv(p, dtype=str).fillna("")
            merged[col] = merged["sample_id"].map(dict(zip(sdf["sample_id"], sdf["label"]))).fillna("")
        elif col not in merged.columns:
            merged[col] = ""
    for col in ("final_adjudicated_label", "notes"):
        if col not in merged.columns:
            merged[col] = ""

    if is_own:
        a1 = merged["annotator_1_label"].fillna("").astype(str).str.strip()
        a2 = merged["annotator_2_label"].fillna("").astype(str).str.strip()
        both_mask = (a1 != "") & (a2 != "")
        paired_valid = both_mask & a1.isin(allowed_labels) & a2.isin(allowed_labels)
        kappa_val = None
        if int(paired_valid.sum()) > 0:
            kappa_val = round(
                cohens_kappa(a1[paired_valid].tolist(), a2[paired_valid].tolist(), categories=allowed_labels), 4
            )
        st.json({
            "queue_mode": "own_youtube_api_4class",
            "total_items": int(len(merged)),
            "annotator_1_completed": int((a1 != "").sum()),
            "annotator_2_completed": int((a2 != "").sum()),
            "paired_completed": int(paired_valid.sum()),
            "excluded_by_a1": int((a1 == "Exclude").sum()),
            "cohens_kappa_4class_human_only": kappa_val,
            "note": "AI labels (if any) are stored strictly in ai_label and never included in human Cohen's Kappa.",
        })
        if "ai_label" in merged.columns and (merged["ai_label"].str.strip() != "").any():
            st.warning("AI-generated labels exist in the separate `ai_label` column. Agreement with AI labels is NOT human ground-truth accuracy.")
    else:
        merged = compute_disagreement_status(merged)
        summary = summarize_annotations(merged)
        st.json(summary)
        disagreements = merged[merged["disagreement_status"] == "disagree"]
        if len(disagreements) > 0:
            st.subheader(f"Disagreements ({len(disagreements)})")
            st.dataframe(disagreements[["sample_id", "text_raw", "annotator_1_label", "annotator_2_label"]])

    export_cols = [c for c in ANNOTATION_COLUMNS if c in merged.columns]
    if is_own:
        for extra_c in ("video_id", "video_topic", "annotation_part", "ai_label"):
            if extra_c in merged.columns and extra_c not in export_cols:
                export_cols.append(extra_c)
    st.download_button(
        "Export Merged Annotation CSV (Local Only)",
        merged[export_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"{save_prefix}_merged_annotations.csv",
        mime="text/csv",
    )
