# Final Acceptance Report — UCS551 Mini Project (Tasks 1–9)

**Project:** Hindi–Hinglish YouTube Comment Sentiment Analysis Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch  
**Course:** UCS551 — Conversational AI: Accelerated Data Science  
**GitHub Repository:** https://github.com/GroverTanush/Hindi-Hinglish-Sentiment-Analysis-UCS551  
**Target Branch:** `feat/ucs551-task1-2-3-data-pipeline`  
**Base Verified Commit (Tasks 1–3):** `56f1a1e19a68be807b9e82db53ad7f48e14f2ae3`  
**Status Date:** 2026-12-26  
**Status Vocabulary:** `Verified` · `Partially verified` · `Pending` · `Blocked` · `Not applicable` · `Unable to verify`

> **Authors & Academic Integrity Notice:**
> - **Submitted by:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`. Project authorship is kept strictly distinct from annotation identities.
> - `youtube_test.csv` (`n=476`) was examined during earlier development iterations prior to audit remediation. All evaluation scores on that split are explicitly reported as **development-exposed / exploratory**, not as a statistically untouched final holdout.
> - No metrics, labels, graphs, annotations, or test results were fabricated. No TensorFlow, Keras, PyTorch, JAX, `MLPClassifier`, or autograd is used anywhere in the scratch DNN.

---

## 1. Tasks 1–3 Preservation Summary

| Task | Key Preserved Assets | Status | Evidence |
|---|---|---|---|
| **Task 1: Discovery, Downloads & Provenance** | `data_collection/{discover_datasets,download_datasets,verify_downloads,inspect_datasets,build_task1_artifacts}.py`, `data/{data_sources.csv,dataset_manifest.csv,DATASET_CATALOG.md,collection_methodology.md}`, `.gitattributes` (`data/raw/** -text`) | **Verified** | 14 screened sources (11 HF pinned SHAs, 3 GitHub, Zenodo); 21/21 files SHA-256 verified; exact raw bytes preserved in Git |
| **Task 1: Unified Schema & Annotation Tooling** | `data/processed/unified_hindi_hinglish_dataset.csv` (`8,665 × 15`), `src/annotation.py`, `pages/1_Annotation_Tool.py`, `data/annotation_guidelines.md`, `data/annotation_status.md` | **Verified** | Zero PII; exact Cohen's Kappa verified against scikit-learn; `Process-Venue` published ref κ = `0.5262` (`Mixed != Neutral`) |
| **Task 1: New 100-Row Human Annotation Queue** | `data/annotation_template.csv` (100 unlabelled Zenodo `2841848` ODC-BY comments) | **Pending** | `0/100` human labels provided (`pending_human_input`); no LLM/model labels substituted |
| **Task 1: Optional YouTube Data API v3 Collection** | — | **Not applicable** | Gated on policy/30-day retention & user approval; not performed |
| **Task 2: EDA, Cleaning, Tokenization & Stopwords** | `src/preprocessing.py`, `src/eda_pipeline.py`, `src/data_loader.py`, `results/eda/eda_01_*.png`–`eda_10_*.png`, `eda_summary_table.csv`, `data_cleaning_report.{json,md}`, `results/tables/stopword_ablation_validation.csv` | **Verified** | 10 mandatory EDA plots; NFC `"बहुत बढ़िया"` → `["बहुत", "बढ़िया"]`; 3-way val stopword ablation (`0.6783` language-aware) |
| **Task 3: Features, Selection & Dimensionality Reduction** | `src/feature_extraction.py`, `src/task3_features.py`, `results/tables/task3_feature_comparison.csv` (20 configs), `results/metrics/task3_diagnostics.json`, `results/eda/task3_feature_dr_comparison.png` | **Verified** | BoW vs TF-IDF, word/char N-grams, Chi2 (`0.6816` best val F1), MI, TruncatedSVD `[50,100,200,300]`, dense PCA, leakage-safe MNB 5-fold CV `0.5993` |

---

## 2. Tasks 4–9 & Deliverable Acceptance Matrix

| Assignment Requirement | Source File(s) | Verification Command / Basis | Output Artifact(s) | Status | Notes / Limitations |
|---|---|---|---|---|---|
| **Task 4:** 4 mandatory ML models (KNN, DT, RF, NB) + LR & SVM (+ Complement NB) | `src/traditional_models.py` | `pytest tests/test_task4_9_outputs.py` + `models/yt_pipeline_*.joblib` | `models/yt_pipeline_*.joblib`, `results/tables/master_model_comparison_youtube.csv` | **Verified** | All 7 models tuned via 5-fold `StratifiedKFold` `GridSearchCV` inside raw-text `Pipeline`s; best ML (`SVM`) selected by mean CV Macro F1 on training folds only |
| **Task 4:** Leakage-safe TF-IDF pipelines & Streamlit compatibility | `src/traditional_models.py`, `app.py` | `pytest -v` (pipeline roundtrip & leakage tests) | `models/yt_pipeline_*.joblib`, `models/combined_pipeline_*.joblib` | **Verified** | Vectorizers fit inside each CV fold; `app.py` passes raw cleaned text directly |
| **Task 5:** Pure-NumPy Scratch DNN (configurable, Random/Xavier/He, Sigmoid/Tanh/ReLU/LReLU, Softmax, CCE, manual backprop) | `src/neural_network.py` | Import audit + unit tests + finite-diff grad checks | `reports/DNN_IMPLEMENTATION_VERIFICATION.md`, `results/metrics/gradient_check_results.json`, `models/yt_best_dnn.{npz,json}` | **Verified** | Zero DL library imports; grad check relative errors `3.65e-10`–`1.62e-09` (all < `1e-5`) |
| **Task 5:** Regularization scaling fix (`reg_samples=n_train`) & comparable unweighted CE curves | `src/neural_network.py` | `pytest tests/test_all.py` (uneven mini-batch weighted-avg gradient tests) | `results/plots/mandatory_02_overfitting_loss_curve.png` | **Verified** | `train_objective_loss` separated from unweighted data-only `train_loss`/`val_loss` |
| **Task 6:** 6 scratch optimizers (Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, Adam) | `src/optimizers.py` | Controlled fixed `lr=0.001`, deep-copied identical init, `test_task6_*` | `results/tables/optimizer_comparison.csv`, `mandatory_01_optimizer_comparison.png`, `all_six_optimizers_comparison.png`, `optimizer_metrics_summary.png` | **Verified** | Val-selected best: `DNN – Adam` (`val_macro_f1=0.6431`); unequal update counts (`60` / `4,200` / `44,380`) explicitly disclosed |
| **Task 7:** Manual hyperparameter search (layers, neurons, lr, bs, epochs, act, init, opt, momentum, L2, dropout) | `src/hyperparameter_tuning.py` | 24-trial limited Random Search on validation only; `test_task7_*` | `results/tables/dnn_hyperparameter_search.csv`, `dnn_random_search_results.csv`, `results/metrics/dnn_best_hyperparams.json`, `results/plots/hyperparameter_search_results.png` | **Verified** | Selected Trial 23 (`[128, 64]`, ReLU, Random, RMSProp, `lr=0.01`, `bs=128`, `l2=7.0`, `drop=0.3`, `val_macro_f1=0.6534`); limited search, not exhaustive |
| **Task 8:** L1, L2, Inverted Dropout, Early Stopping (pure NumPy) + sweeps & ablation | `src/regularization.py` | Sweeps L2 `{0.1,1,3,7,10}`, L1 `{0.01,0.1,0.7,1}`, Dropout `{0.1..0.5}` | `results/tables/regularization_sweeps.csv`, `regularization_ablation.csv`, `results/plots/regularization_comparison.png` | **Verified** | Train–val gap reduced from `+0.3663` (min val CE `0.8482`) to `+0.2365` (min val CE `0.7798`) with `L2+Drop+ES` |
| **Task 9:** Full metrics (Acc, Prec, Rec, Macro/Weighted F1, CM, ROC-AUC OvR ranking, train/inf time) | `src/evaluation.py` | `results/tables/master_model_comparison_youtube.csv` (14 models) | `results/tables/master_model_comparison_youtube.csv`, `results/metrics/master_model_metrics_youtube.json`, `results/plots/confusion_matrices_youtube.png` | **Partially verified** | All metrics computed from real predictions; ROC-AUC framed strictly as ranking metric. Marked partially verified because `youtube_test.csv` is **development-exposed** |
| **Task 9:** Error analysis on actual misclassified samples | `src/evaluation.py`, `main.py` | `test_task9_master_table_and_misclassified_samples` | `results/error_analysis/misclassified_samples.csv` (311 rows), `error_analysis_summary.json` | **Verified** | CV-selected `SVM` (147/476 errors, 30.9%) + val-selected DNN (164/476 errors, 34.5%); zero fabricated errors |
| **Mandatory Plots (4) + Supplementary (14)** | `src/visualization.py` | Visual inspection + file presence checks | `results/plots/*.png` (18 PNGs total) | **Verified** | All 4 mandatory plots + `optimizer_metrics_summary.png` + `hyperparameter_search_results.png` visually inspected |
| **Executable Notebooks (`01`–`07`)** | `notebooks/01_EDA.ipynb`–`07_Final_Evaluation.ipynb` | Executed under `.venv` (`ucs551-venv`) kernel | Saved notebooks with live outputs | **Verified** | All 7 import reusable modules from `src/` |
| **Demo Application (Streamlit)** | `app.py`, `pages/1_Annotation_Tool.py` | Headless server + `/_stcore/health` + real Hindi/Hinglish predictions | `app.py` | **Verified** | Borderline Devanagari prediction (`'यह फिल्म बहुत बढ़िया थी।'` → `Negative [0.4951, 0.0166, 0.4883]`) reported honestly |
| **Dynamic Academic Reports (`.md`, `.docx`)** | `generate_reports.py` | Executed cleanly against live CSV/JSON outputs | `reports/final_report.md`, `reports/final_report.docx` | **Verified** | Zero hard-coded metrics; `[NAME]`/`[ROLL]`/`[GROUP]` placeholders preserved |
| **Report PDF Export** | — | No `reportlab`/`fpdf`/LibreOffice installed | — | **Unable to verify** | `.md` and `.docx` delivered cleanly |
| **Reproducibility Double Run** | `main.py` | Run 1 (`504.0s`) vs Run 2 (`498.0s`) | `audit/reproducibility_check.json`, `audit/split_comparison.json` | **Verified** | `all_non_time_identical = True`; 15/15 exact split membership match |
| **Final Submission ZIP & GitHub Release** | `package_submission.py` | Integrity check + extracted clean-venv verification + GitHub Release | `dist/UCS551_Final_Submission.zip` | **Verified** (65.70 MB, 229 entries, 45/45 checks) | Non-redistributable SentiMix, 58 MB raw `iam-tsr`, and raw Zenodo/Process-Venue folders excluded; reproducible via `download_datasets.py` |

---

## 3. Known Remaining Items / Honest Limitations

1. **Pending human input (Task 1):** `data/annotation_template.csv` contains 100 clean unlabelled Zenodo `2841848` comments with `0/100` human annotations (`pending_human_input`).
2. **Evaluation split exposure (Task 9):** `youtube_test.csv` (`n=476`) was examined during earlier development iterations and must be treated as **development-exposed / exploratory**.
3. **PDF report export:** Not available in the current environment (`reportlab`/`fpdf`/LibreOffice absent).
4. **Student details:** Updated across reports and docs (**Tanush Grover – `1024030666`**, **Krish Agrawal – `1024031155`**, **Group: `3C51 (COE)`**).
5. **Minor upstream warning:** Scikit-learn `1.10.0` emits benign `FutureWarning`s regarding `LogisticRegression`'s `C` parameter deprecation (removal in 1.14).
6. **Own YouTube Data API v3 collection:** Compliant collector (500-row 70/30 video-group split + external-AI gate), 30-day retention tool, upgraded 4-class annotation UI, `src/own_annotation_qc.py` (two-pass AI fallback, 10-point QC, 50-sample blinded review), `src/own_evaluation.py` (ML + pure-NumPy `ScratchDNN`), baseline manifest (`audit/pre_enhancement_baseline_2026_12_31/`), and mocked tests are implemented and verified. Mode A selected (primary human annotator: Tanush / `H1`). Live collection (`0` comments, `0/500` labelled) is **pending** `YOUTUBE_API_KEY` and explicit Derived Metrics policy approval.

## Preserved vs Modified Files (Enhancement Pass, 2026-12-31)
- **Preserved untouched:** `src/preprocessing.py`, `src/feature_extraction.py`, `src/data_loader.py`, `src/traditional_models.py`, `src/neural_network.py`, `src/optimizers.py`, `src/regularization.py`, `src/hyperparameter_tuning.py`, `src/evaluation.py`, `src/annotation.py`, all 7 notebooks (`01`–`07`), all baseline saved models (`models/*`), and all existing result CSVs/plots.
- **Added:** `audit/pre_enhancement_baseline_2026_12_31/baseline_manifest.json`, `src/own_annotation_qc.py`.
- **Targeted edits:** `data_collection/collect_youtube_comments.py`, `pages/1_Annotation_Tool.py`, `src/own_evaluation.py`, `tests/test_own_collection.py`, `data/own_collection/{annotation_guidelines,collection_methodology,annotation_status,data_retention}.md`, `generate_reports.py`, `package_submission.py`, and top-level docs.
