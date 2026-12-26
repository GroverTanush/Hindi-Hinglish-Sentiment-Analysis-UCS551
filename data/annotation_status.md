# Human Annotation Status

**Current Status:** **PENDING HUMAN INPUT** (for optional newly collected unlabeled samples)

## Pre-Labelled Public Datasets (Labels Preserved As Published)

- `shae2977/hinglish-youtube-sentiments-dataset` (3,170 clean rows): `label_source = original_dataset_label` (manually annotated by the original dataset creator using Label Studio, single annotator, no IAA score). **Not personally annotated by the student.**
- `MLap/SentiHin-2500` (2,496 clean rows): `label_source = original_dataset_label` (generated via GPT-4o & Claude 4 Sonnet and reported as author-verified). **Not naturally collected YouTube comments.**
- `iam-tsr/hindi-sentiments` (2,999 clean sample): `label_source = original_dataset_label` (English-to-Hindi machine-translated corpus).
- `RTT1/SentiMix` (optional external benchmark): `label_source = original_dataset_label` (SemEval-2020 crowdsourced Twitter labels).

## New Project Human-Annotation Queue (`data/annotation_template.csv`)

- **Purpose:** Provides a ready-to-use blind dual-annotator queue (100 unlabelled sample texts drawn for calibration/verification practice — original labels stripped in the template).
- **Annotator 1 Completed:** `0 / 100`
- **Annotator 2 Completed:** `0 / 100`
- **Cohen's Kappa:** **N/A (not yet computed — awaiting real human labels)**
- **Tool:** `pages/1_Annotation_Tool.py` (Streamlit blind dual-annotator interface)
- **Guidelines:** `data/annotation_guidelines.md`

No automated model or LLM has been used to populate human annotation columns.
