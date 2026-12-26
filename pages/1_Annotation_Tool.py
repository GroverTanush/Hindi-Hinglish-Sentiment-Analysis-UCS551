"""Streamlit Blind Dual-Annotator Tool for Hindi–Hinglish Sentiment Annotation.

Features:
- Presents original raw text (`text_raw`) with randomized order per annotator.
- Completely hides the other annotator's labels during blind annotation.
- Allows Positive, Negative, or Neutral selection plus optional note.
- Saves progress incrementally to CSV and supports CSV export.
- Adjudication view detects disagreements and computes real Cohen's Kappa
  strictly from paired human labels (zero automated/LLM ground-truth labeling).
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation import (
    ANNOTATION_COLUMNS,
    VALID_SENTIMENT_LABELS,
    compute_disagreement_status,
    summarize_annotations,
)
from src.utils import DATA_DIR

TEMPLATE_PATH = DATA_DIR / "annotation_template.csv"
PROG_DIR = DATA_DIR / "annotation_progress"

st.set_page_config(page_title="Blind Annotation Tool (UCS551)", page_icon="📝", layout="centered")
st.title("📝 Blind Human Annotation Tool")
st.caption("Dual-annotator 3-class sentiment workflow with disagreement detection & Cohen's Kappa")

if not TEMPLATE_PATH.exists():
    st.warning("`data/annotation_template.csv` not found. Run `python -m src.data_loader` first.")
    st.stop()

base_df = pd.read_csv(TEMPLATE_PATH, dtype=str).fillna("")
PROG_DIR.mkdir(parents=True, exist_ok=True)

tab_annotate, tab_adjudicate = st.tabs(["Blind Annotation", "Adjudication & Cohen's Kappa"])

with tab_annotate:
    annotator = st.radio("Select your annotator role (blind mode):", ["annotator_1", "annotator_2"], horizontal=True)
    prog_path = PROG_DIR / f"{annotator}_labels.csv"

    if prog_path.exists():
        saved = pd.read_csv(prog_path, dtype=str).fillna("")
        label_map = dict(zip(saved["sample_id"], saved["label"]))
        note_map = dict(zip(saved["sample_id"], saved.get("notes", [""] * len(saved))))
    else:
        label_map, note_map = {}, {}

    # Deterministic randomized order unique to each annotator
    ids = base_df["sample_id"].tolist()
    rng = random.Random(101 if annotator == "annotator_1" else 202)
    rng.shuffle(ids)
    text_lookup = dict(zip(base_df["sample_id"], base_df["text_raw"]))

    pending_ids = [sid for sid in ids if not label_map.get(sid)]
    st.progress(1.0 - (len(pending_ids) / max(len(ids), 1)))
    st.write(f"Completed: **{len(ids) - len(pending_ids)} / {len(ids)}** (other annotator's labels are hidden)")

    if not pending_ids:
        st.success("All items annotated by you! Switch to the Adjudication tab or download your CSV below.")
    else:
        sid = pending_ids[0]
        st.markdown(f"**Sample ID:** `{sid}`")
        st.info(text_lookup[sid])
        note = st.text_input("Optional note (sarcasm, ambiguity, code-mixing):", key=f"note_{sid}")
        c1, c2, c3 = st.columns(3)
        chosen = None
        if c1.button("🔴 Negative", use_container_width=True):
            chosen = "Negative"
        if c2.button("🟡 Neutral", use_container_width=True):
            chosen = "Neutral"
        if c3.button("🟢 Positive", use_container_width=True):
            chosen = "Positive"
        if chosen:
            label_map[sid] = chosen
            note_map[sid] = note
            out_df = pd.DataFrame(
                [{"sample_id": k, "label": v, "notes": note_map.get(k, "")} for k, v in label_map.items()]
            )
            out_df.to_csv(prog_path, index=False, encoding="utf-8")
            st.rerun()

    if label_map:
        export_df = pd.DataFrame(
            [{"sample_id": k, "label": v, "notes": note_map.get(k, "")} for k, v in label_map.items()]
        )
        st.download_button(
            f"Export {annotator} CSV",
            export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{annotator}_labels.csv",
            mime="text/csv",
        )

with tab_adjudicate:
    merged = base_df.copy()
    for role, col in (("annotator_1", "annotator_1_label"), ("annotator_2", "annotator_2_label")):
        p = PROG_DIR / f"{role}_labels.csv"
        if p.exists():
            sdf = pd.read_csv(p, dtype=str).fillna("")
            mp = dict(zip(sdf["sample_id"], sdf["label"]))
            merged[col] = merged["sample_id"].map(mp).fillna("")

    merged = compute_disagreement_status(merged)
    summary = summarize_annotations(merged)
    st.json(summary)

    disagreements = merged[merged["disagreement_status"] == "disagree"]
    if len(disagreements) > 0:
        st.subheader(f"Disagreements ({len(disagreements)})")
        st.dataframe(disagreements[["sample_id", "text_raw", "annotator_1_label", "annotator_2_label"]])

    st.download_button(
        "Export Merged Annotation Table CSV",
        merged[ANNOTATION_COLUMNS].to_csv(index=False).encode("utf-8"),
        file_name="merged_annotations.csv",
        mime="text/csv",
    )
