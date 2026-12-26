# Tasks 1–3 Preservation & Baseline Verification

**Branch:** `feat/ucs551-task1-2-3-data-pipeline`  
**Verified Base Commit:** `56f1a1e19a68be807b9e82db53ad7f48e14f2ae3`  
**Date:** 2026-12-26

All completed Tasks 1–3 scripts, data artifacts, EDA visualizations, Task 3 feature benchmarks, annotation tooling, and tests are preserved untouched during Tasks 4–9 verification.

| Task | Preserved Key Assets | Verified Status |
|---|---|---|
| **Task 1: Data Collection & Annotation** | `data_collection/{discover_datasets,download_datasets,verify_downloads,inspect_datasets,build_task1_artifacts}.py`, `data/{data_sources.csv,dataset_manifest.csv,DATASET_CATALOG.md,collection_methodology.md,annotation_guidelines.md,annotation_status.md,annotation_template.csv}`, `data/processed/unified_hindi_hinglish_dataset.csv` (`8,665 × 15`), `src/annotation.py`, `pages/1_Annotation_Tool.py`, `.gitattributes` (`data/raw/** -text`) | Verified (21/21 SHA-256 verified; exact raw CRLF bytes preserved in Git; 100-row Zenodo queue remains `pending_human_input`) |
| **Task 2: EDA & Preprocessing** | `src/preprocessing.py`, `src/data_loader.py`, `src/eda_pipeline.py`, `results/eda/eda_01_*.png` through `eda_10_*.png`, `results/eda/{eda_summary_table.csv,data_cleaning_report.json,data_cleaning_report.md}`, `results/tables/stopword_ablation_validation.csv` | Verified (10 mandatory EDA plots, NFC Devanagari matra/conjunct/nukta tokenization, 3-way val stopword ablation) |
| **Task 3: Feature Extraction & DR** | `src/feature_extraction.py`, `src/task3_features.py`, `results/tables/task3_feature_comparison.csv` (20 configs), `results/metrics/task3_diagnostics.json`, `results/eda/task3_feature_dr_comparison.png` | Verified (BoW, TF-IDF, word/char N-grams, Chi2, MI, TruncatedSVD `[50,100,200,300]`, dense PCA, leakage-safe MNB 5-fold CV `0.5993`) |
| **Existing Automated Tests** | `tests/test_all.py` (31 tests), `tests/test_task1_2_3.py` (12 tests) | **43/43 PASSED** on both local `.venv` and clean clone `C:\Users\tanus\cln_t123` |
