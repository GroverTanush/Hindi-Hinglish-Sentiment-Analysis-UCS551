# Tasks 1, 2 & 3 Baseline Audit (`feat/ucs551-task1-2-3-data-pipeline`)

**Date:** 2026-12-26  
**Base Branch / Commit:** `fix/ucs551-audit-remediation` (`d7f485f`; working tree contains identical-metric rerun timings from 2026-12-24)  
**Working Branch:** `feat/ucs551-task1-2-3-data-pipeline`

---

## 1. Current State Summary

| Task | Already Implemented | Missing / Gaps Identified |
|---|---|---|
| **Task 1: Data Collection & Annotation** | Public HF discovery/download/verify/inspect scripts; 6 downloaded datasets (17 files verified); `dataset_manifest.csv`, `DATASET_CATALOG.md`, `LICENSES_AND_ATTRIBUTION.md`; `.gitattributes` (`data/raw/** -text`); POSIX paths & path-traversal guard. | Pin exact HF **commit revision SHAs** in `download_datasets.py`; retry/backoff logic; structured **`data/data_sources.csv`** (>=8 inspected sources including Zenodo/GitHub/HF); unified 15-field schema (`sample_id, text_raw, text_normalized, sentiment_label, label_source, dataset_name, original_source, source_type, source_revision, language, script_type, domain, rating, annotation_status, license`); human annotation workflow (**`src/annotation.py`**, **`data/annotation_guidelines.md`**, **`data/annotation_status.md`**, **`data/collection_methodology.md`**, **`data/annotation_template.csv`**, Streamlit blind annotation tool page **`pages/1_Annotation_Tool.py`** with Cohen's Kappa). |
| **Task 2: EDA & Preprocessing** | `src/preprocessing.py` (Unicode NFC, HTML/URL/mention cleaning, negation & emoji preservation, script detection); `src/data_loader.py` (70/15/15 stratified + video-level grouped splits, deduplication); 4 EDA plots in `results/plots/`; validation-only preprocessing ablation. | Dedicated **`results/eda/`** folder containing all **10 mandatory visualizations** (missing values, duplicate stats, character+token lengths, overall words & bigrams, sentiment-specific words, language distribution, script distribution, emojis, dataset-wise distribution, class distribution); **`results/eda/data_cleaning_report.md` & `.json`**; **`results/eda/eda_summary_table.csv`**; explicit **3-way stopword ablation** (no removal vs Hindi-only vs language-aware, on validation only); explicit stopword provenance & version; conjunct/nukta/matra tokenization test coverage. |
| **Task 3: Feature Extraction & DR** | `src/feature_extraction.py` with Devanagari-safe `TOKEN_PATTERN_MULTILINGUAL`, BoW/TF-IDF word/ngram/char/word+char, Chi2, MI, TruncatedSVD (150, 250), PCA (on SVD-250); leakage-safe `Pipeline` inside `src/traditional_models.py`. | Feature diagnostics table (**vocab size, dims, sparsity %, memory MB, example tokens/vectors**); full **TruncatedSVD sweep `[50, 100, 200, 300]`** (variance, memory, time, val Macro F1/Acc/Weighted F1); standalone **PCA** experiment on feasible dense top-k representation (top-500 Chi2 float32); dedicated **leakage-safe Task 3 Pipeline comparison** (`results/tables/task3_feature_comparison.csv`) covering all 7 mandatory comparisons with fixed lightweight baseline (`LogisticRegression` + `MultinomialNB` on non-negative features); dedicated Task 3 plots in `results/eda/`. |

## 2. Baseline Dataset Counts (Unchanged Raw Originals)

| Dataset | Raw Rows | Clean Usable | Class Distribution (Neg / Neu / Pos) | Origin Type |
|---|---:|---:|---|---|
| `shae2977/hinglish-youtube-sentiments-dataset` | 3,190 | 3,170 | 1,420 / 767 / 983 | Scraped & single-annotator-labelled YouTube comments (CC-BY-4.0) |
| `MLap/SentiHin-2500` | 2,500 | 2,496 | 846 / 695 / 955 | LLM-generated (GPT-4o/Claude 4 Sonnet) + author-verified Hindi (CC-BY-4.0) |
| `iam-tsr/hindi-sentiments` (stratified sample) | 126,640 | 2,999 | 1,000 / 1,000 / 999 | EN→HI translated Hindi with EN pairs (MIT) |
| `RTT1/SentiMix` (optional external, not in Git/ZIP) | 20,000 | 19,657 | Test: 897 / 1,097 / 997 | SemEval-2020 Twitter Hinglish (OpenRAIL mirror) |
| `satyapal2240/Hindi-Sentiment-30K` | 30,000 | 0 | Excluded | 100% overlap with `iam-tsr/hindi-sentiments` |
| `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` | 498 | 0 | Rejected | 468/498 exact duplicates (only 30 unique tweets) |

## 3. Baseline Results Potentially Affected

- Tasks 4–9 (`traditional_models.py`, `neural_network.py`, `optimizers.py`, `regularization.py`, `hyperparameter_tuning.py`, `evaluation.py`, `models/`, `app.py`) remain **100% intact and backwards compatible**.
- All new unified-schema files, annotation files, `results/eda/` artifacts, and Task 3 comparison tables are **additive**, preserving every existing CSV/split schema so Tasks 4–9 continue running unchanged.
- `youtube_test.csv` (`n=476`) remains explicitly documented as **development-exposed / exploratory** — no new tuning or feature selection touches it.
