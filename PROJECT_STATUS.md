# Project Status — UCS551 Audit Remediation

**Branch:** `feat/ucs551-task1-2-3-data-pipeline`  
**Last Updated:** 2026-12-26  
**Status Legend:** `Verified` · `Partially verified` · `Pending` · `Not applicable` · `Unable to verify`

| Area | Status | Notes / Evidence |
|---|---|---|
| Task 1: Source discovery (>=8 sources), pinned SHAs, downloads | **Verified** | 11 HF (exact SHAs), 3 GitHub, Zenodo queries; 21/21 files SHA-256 verified (`data/data_sources.csv` lists 14 screened sources) |
| Task 1: Unified 15-field schema & zero PII | **Verified** | `data/processed/unified_hindi_hinglish_dataset.csv` (`8,665 x 15`), tested by `tests/test_task1_2_3.py` |
| Task 1: Blind dual-annotator tool & Cohen's Kappa | **Verified** | `src/annotation.py`, `pages/1_Annotation_Tool.py`, `data/annotation_guidelines.md`, exact κ verified vs sklearn; Process-Venue ref κ = `0.5262` |
| Task 1: New 100-row Zenodo human annotation labels | **Pending** | `data/annotation_template.csv` has `0/100` human labels (`pending_human_input`); no LLM/model labels substituted |
| Task 1: Optional YouTube Data API v3 collection | **Not applicable** | Gated / policy retention (30-day rule) — not performed |
| Task 2: 10 mandatory EDA plots & cleaning report | **Verified** | All 10 PNGs + `eda_summary_table.csv` + `data_cleaning_report.{json,md}` in `results/eda/` |
| Task 2: Devanagari matras/conjuncts/nukta tokenization & 3-way stopword ablation | **Verified** | NFC `"बहुत बढ़िया"` → `["बहुत","बढ़िया"]`; `स्वागत/प्रकृति/ज़िंदगी` tested; language-aware stopword removal `0.6783` val Macro F1 |
| Task 3: BoW/TF-IDF/N-grams/Chi2/MI/SVD `[50-300]`/PCA benchmarks | **Verified** | 20 configs + sparsity % + memory MB + leakage-safe MNB 5-fold CV `0.5993` (`results/tables/task3_feature_comparison.csv`) |
| Notebooks 01 & 02 executed under `.venv` | **Verified** | Both executed cleanly via `ucs551-venv`; `03`–`07` preserved from verified HEAD |
| Tests & Regression (Tasks 1–9) | **Verified** | `compileall OK`, `data_loader EXIT=0`, **50/50 pytest passed** (31 regression + 12 Task 1–3 + 7 Task 4–9 outputs), all 7 ML pipelines + Scratch DNN + Streamlit health `ok` |
| Phase 0: Baseline backup & branch setup | **Verified** | 58 files hashed in `audit/baseline/baseline_manifest.json`; branch `fix/ucs551-audit-remediation` created |
| Phase 1A: Mini-batch regularization scaling (`reg_samples=n_train`) | **Verified** | `test_minibatch_weighted_gradient_equals_full_batch` (4 configs incl. L1, L2, uneven batches) passed |
| Phase 1B: Devanagari/Hindi tokenization | **Verified** | NFC `"बहुत बढ़िया"` → `["बहुत", "बढ़िया"]` passed; improved Devanagari/combined F1 |
| Phase 1C: LR & batch-size sweeps genuine He init | **Verified** | Removed `set_parameters` overwrite in `main.py` |
| Phase 1D: Comparable unweighted train/val CE loss | **Verified** | `train_objective_loss` separated from unweighted `train_loss`/`val_loss`; tested |
| Phase 1E: Cross-platform `verify_downloads.py` & `.gitattributes` | **Verified** | Path traversal rejected, POSIX paths saved, `data/raw/** -text` added, 17/17 verified locally |
| Phase 2A: Fixed-LR 6-optimizer comparison (val selection) | **Verified** | Fixed `lr=0.001`, deep-copied init weights, unequal update budgets disclosed; Adam best on val F1 |
| Phase 2B–D: Leakage-safe TF-IDF `Pipeline` CV & train-only selection | **Verified** | `yt_pipeline_*.joblib` saved; SVM selected by mean CV Macro F1; `app.py` passes raw cleaned text |
| Phase 2E: Validation-based L1/L2/Dropout sweeps & search | **Verified** | Swept L2 `{0.1,1,3,7,10}`, L1 `{0.01,0.1,0.7,1}`, Dropout `{0.1..0.5}`; added L2 & dropout to 24-trial Random Search |
| Phase 3: Clean `.venv`, exact pinned `requirements.txt`, double-run reproducibility | **Verified** | Python 3.14.1 `.venv`; `audit/split_comparison.json` 15/15 exact match; `audit/reproducibility_check.json` all non-time identical = `True` |
| Phase 3D: Untouched final holdout | **Partially verified** | `youtube_test.csv` (n=476) was exposed earlier; explicitly documented as development-exposed/exploratory |
| Phase 4: All 7 notebooks execute real work from `src/` | **Verified** | All 7 executed cleanly inside `.venv` kernel (`ucs551-venv`) |
| Phase 5: Dynamic report generator (zero hard-coded metrics) | **Verified** | `generate_reports.py` reads 100% live CSV/JSON outputs into `.md` and `.docx` |
| Phase 5: Student title page details | **Verified** | **Tanush Grover** (`1024030666`), **Krish Agrawal** (`1024031155`), **Group: `3C51 (COE)`** |
| Phase 5: PDF report export | **Unable to verify** | No `reportlab`/`fpdf`/LibreOffice installed in environment; `.md` and `.docx` delivered |
| Phase 6: Own YouTube Data API v3 workflow (code & mocked tests) | **Verified** | `collect_youtube_comments.py` (500-row 70/30 split + external AI gate), `refresh_or_delete_api_data.py`, `pages/1_Annotation_Tool.py`, `src/own_annotation_qc.py`, `src/own_evaluation.py` (ML + DNN), `audit/pre_enhancement_baseline_2026_12_31/` |
| Phase 6: Live YouTube API collection & annotation run | **Pending** | Mode A selected (primary human annotator: Tanush / `H1`); `0` comments collected, `0/500` labelled — blocked pending `YOUTUBE_API_KEY` & Derived Metrics policy approval |
| Phase 7: Final ZIP extraction & clean-venv verification | **Verified** | `dist/UCS551_Final_Submission.zip` (65.70 MB, 229 entries, 45/45 mandatory paths, `testzip()` OK, extracted clean-venv test + GitHub Release asset) |
| Phase 8: Push `feat/ucs551-task1-2-3-data-pipeline`, release & clean-clone verification | **Verified** | See `FINAL_ACCEPTANCE_REPORT.md` for final commit SHA, release URL, and clean-clone results |
