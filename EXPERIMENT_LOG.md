# Experiment Log — UCS551 Audit Remediation

## Baseline Snapshot (Before Remediation)
- Preserved in `audit/baseline/` (58 files with SHA-256 hashes in `audit/baseline/baseline_manifest.json`) from commit `0d7a79d`.
- Confirmed issues: mini-batch L1/L2 gradient divided by `m` instead of `n_train`; Devanagari regex split matras; LR/BS sweeps overwrote He init with Xavier weights; incomparable train/val loss; Windows-only path join in `verify_downloads.py`; TF-IDF pre-fitted outside CV folds; per-optimizer tuned LRs; test-based ML selection and preprocessing ablation; hard-coded report metrics; SentiMix missing-file crash.

## Remediated Runs (Isolated `.venv`, Python 3.14.1, `RANDOM_SEED = 42`)

| Stage | Result | Key Verified Observations |
|---|---|---|
| Download & Verify | `17/17 verified, 0 failed` | POSIX paths in `download_receipt.json`; `.gitattributes` `data/raw/** -text`; path-traversal guard tested |
| `python -m src.data_loader` | `15/15 exact split match` | `audit/split_comparison.json`: 0 added/removed samples across all 15 splits vs baseline |
| `pytest tests/test_all.py -v` | `31/31 PASSED` | Incl. L1/L2/combo uneven mini-batch weighted-average gradient tests, Hindi `"बहुत बढ़िया"`, comparable loss, traversal guard, raw-text Pipeline, search-space checks |
| Run 1 (`main.py`, 504.0s) | `EXIT=0` | `audit/run1/` snapshot saved |
| Run 2 (`main.py`, 498.0s) | `EXIT=0` | **`audit/reproducibility_check.json`: `all_non_time_identical = True`** across all CSV tables and JSON metrics |

## Key Before → After Highlights (Development-Exposed YouTube Split, n=476)

- **Logistic Regression (Pipeline vs old pre-fitted):** Macro F1 `0.6611 → 0.6859` (Acc `0.6870 → 0.7017`)
- **SVM (Pipeline, CV-selected best ML):** Macro F1 `0.6646 → 0.6646` (ROC-AUC OvR `0.8581`)
- **Random Forest (Pipeline):** Macro F1 `0.6623 → 0.6486`
- **Combined Core (8,665, Hindi tokenization fix):** SVM Macro F1 `0.6923 → 0.7073`; LR `0.6895 → 0.7022`
- **SentiHin-2500 (Devanagari fix):** SVM `0.9460 → 0.9492`; LR `0.9388 → 0.9414`
- **DNN Optimizers (fixed `lr=0.001` vs old per-opt LR):** Batch GD `0.5354 → 0.2903`, Mini-Batch GD `0.6543 → 0.5158`, SGD `0.6541 → 0.6575`, Momentum `0.6611 → 0.6624`, RMSProp `0.6429 → 0.6429`, Adam `0.6686 → 0.6686` (best on validation Macro F1)
- **DNN – Best Val Config (24-trial Random Search incl. L2 & dropout):** `0.6193 → 0.6444` (layers `[128, 64]`, ReLU, Random, RMSProp, `lr=0.01`, `bs=128`, `l2=7.0`, `dropout=0.3`)
- **Regularization Ablation (corrected `reg_samples=n_train`):** Baseline gap `+0.3663` (min val CE `0.8482`) → `L2(3.0) + Dropout(0.5) + ES` gap **`+0.2365`** (min val CE **`0.7798`**)
- **Preprocessing Ablation (moved to validation split):** Removing stopwords (keeping negations + emojis) `0.6783` val Macro F1 > default `0.6712` > stripping emojis `0.6489`
- **SentiMix status:** `executed` (local files present; excluded from Git/ZIP; pipeline skips cleanly if absent)
- **Phase 6 (Own YouTube API collection):** NOT performed (awaiting explicit user approval)

## Tasks 1, 2 & 3 Expansion (`feat/ucs551-task1-2-3-data-pipeline`, 2026-12-26)

- **Task 1:** Pinned exact HF commit SHAs across all specs; added retry/backoff to `download_datasets.py`; expanded discovery to 11 HF + 3 GitHub + Zenodo records (`data/data_sources.csv`: 14 screened sources). Acquired `Process-Venue/Movie_Review_Sentiment_Hindi` (Apache-2.0, published ref κ=`0.5262`, 3rd class `Mixed != Neutral`) and Zenodo `2841848` (ODC-BY, 9,800 YouTube cookery Hinglish comments; 100 unlabelled comments placed in `data/annotation_template.csv` — human labels `0/100`, pending). Built 15-field `unified_hindi_hinglish_dataset.csv` (`8,665 × 15`). `verify_downloads.py`: **21/21 verified, 0 failed**.
- **Task 2:** Generated all 10 mandatory EDA plots + `eda_summary_table.csv` + `data_cleaning_report.{json,md}` under `results/eda/`. 3-way validation stopword ablation: No removal `0.6712` | Hindi-only `0.6712` | Language-aware HI+Hinglish+EN (negations kept) **`0.6783`** (`9,511` dims).
- **Task 3:** Full 20-config validation benchmark (`results/tables/task3_feature_comparison.csv`): BoW Word `(1,1)` `0.6551` vs TF-IDF Word `(1,1)` `0.6471`; TF-IDF Char `(3,5)` `0.6608`; TF-IDF W+C `0.6712`; **`TF-IDF W+C + Chi2 k=2500` `0.6816`** (`0.82 MB`, `98.73%` sparse); MI k=2500 `0.6703`; TruncatedSVD `[50,100,200,300]` = `[0.6180, 0.6310, 0.6447, 0.6512]` (var `0.178–0.523`); PCA on Chi2-500 `[50,100,200]` = `[0.5922, 0.6326, 0.6366]` (var `0.687–0.962`); leakage-safe `MultinomialNB` Pipeline 5-fold CV `0.5993`.
- **Verification:** `compileall OK`, `data_loader EXIT=0`, **`43/43 pytest PASSED`**, Notebooks `01`/`02` executed under `ucs551-venv`, all 7 ML pipelines + Scratch DNN + 6 optimizers + 4 regularizers verified, Streamlit health check `ok`.

## Tasks 4–9 Final Acceptance, Canonical Outputs & Release Packaging (`feat/ucs551-task1-2-3-data-pipeline`, 2026-12-26)

- Added `audit/TASK1_3_PRESERVATION.md`, `audit/REQUIREMENTS_TASK4_9.md`, and `FINAL_ACCEPTANCE_REPORT.md`.
- Added `plot_optimizer_metrics_summary()` and `plot_hyperparameter_search()` in `src/visualization.py` and wired them plus canonical `results/tables/dnn_hyperparameter_search.csv` and `results/error_analysis/misclassified_samples.csv` in `main.py`.
- Generated directly from the verified coherent run (identical non-time metrics to Run 1/Run 2): `results/plots/optimizer_metrics_summary.png`, `results/plots/hyperparameter_search_results.png`, `results/tables/dnn_hyperparameter_search.csv` (24 rows), and `results/error_analysis/misclassified_samples.csv` (311 rows: 147 `SVM` + 164 `DNN – Best Val Config`).
- Added `tests/test_task4_9_outputs.py` (7 acceptance tests) bringing suite total to **50/50 tests**.
- Updated `package_submission.py` to build `dist/UCS551_Final_Submission.zip` checking 45 mandatory deliverable paths (published via GitHub Release asset).

## Authors Finalized & Compliant Own YouTube API Workflow (`feat/ucs551-task1-2-3-data-pipeline`, 2026-12-26)

- Finalized project authors across docs and reports: **Tanush Grover (`1024030666`)**, **Krish Agrawal (`1024031155`)**, **Group: `3C51 (COE)`**.
- Added `.env.example` and expanded `.gitignore` & `package_submission.py` exclusions for `.env`, `data/own_collection/private/`, `data/annotation_progress/`, and `models/retrained_with_part_a/`.
- Implemented `data_collection/collect_youtube_comments.py` (official `commentThreads.list`, permission/key gate, PII masking, Hindi/Hinglish filter, duplicate/overlap checks, video-group disjoint Part A/B queue).
- Implemented `data_collection/refresh_or_delete_api_data.py` (30-day deadline warning & deletion, sanitized audit log).
- Upgraded `pages/1_Annotation_Tool.py` (supports both public Zenodo 100-row 3-class queue and private own-collection 300-row 4-class queue incl. `Exclude`, 100-row independent overlap Cohen's Kappa, strict Mode A/B separation).
- Implemented `src/own_evaluation.py` (baseline SHA-256 snapshotting, frozen hyperparameter retraining on `orig_train + Part A`, disjoint Part B eval, aggregate-only error categories, honest Mode B AI-agreement labeling).
- Created `data/own_collection/{collection_methodology,annotation_guidelines,annotation_status,data_retention}.md`, `dataset_manifest.csv`, and `video_selection_template.json`.
- Added `tests/test_own_collection.py` (7 mocked unit tests — zero API quota used).
- **Live collection status:** `0` comments collected, `0/500` labelled — pending `YOUTUBE_API_KEY` and explicit Derived Metrics policy approval (Mode A selected: Tanush / `H1`).

## Final Enhancement Pass: 500-Row 70/30 Split, Two-Pass AI QC & DNN Retraining (`feat/ucs551-task1-2-3-data-pipeline`, 2026-12-31)

- Preserved baseline snapshot in `audit/pre_enhancement_baseline_2026_12_31/baseline_manifest.json` (42 files hashed at commit `0ff5d0a`).
- Updated `data_collection/collect_youtube_comments.py` with `check_external_ai_processing_gate()`, default 500-comment queue (`annotation_queue_500.csv`), 70/30 video-group disjoint split, and explicit `spam`/`empty`/`missing_data` counters.
- Added `src/own_annotation_qc.py` (Mode B two-pass AI + Third Review adjudication, AI-to-AI consistency disclosure, 10-point annotation quality checks, 50-sample blinded quality review).
- Extended `src/own_evaluation.py` with `run_before_after_dnn_eval()` (pure-NumPy `ScratchDNN` baseline vs retrained without overwriting baselines) and `domain_specific_vocabulary` error counting.
- Enhanced `data/own_collection/annotation_guidelines.md` with 9 illustrative edge-case examples and updated `generate_reports.py` with matching Section 30 + Transparent AI-Use Declaration in both `.md` and `.docx`.
