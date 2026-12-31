# Hindi–Hinglish YouTube Comment Sentiment Analysis (UCS551 Mini Project)

**Submitted by:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`  
**Course:** UCS551 — Conversational AI: Accelerated Data Science

Three-class sentiment classification (`Negative`, `Neutral`, `Positive`) comparing leakage-safe traditional Machine Learning `Pipeline`s (Scikit-learn) with a fully connected **Deep Neural Network implemented 100% from scratch in pure NumPy** (corrected full-dataset regularization scaling, comparable unweighted cross-entropy loss monitoring, six optimizers, and four regularizers).

## Evaluation Notice

`youtube_test.csv` (`n=476`) was examined during earlier development iterations before this audit remediation pass. All metrics on that split are reported as **development-exposed / exploratory** rather than a statistically untouched final holdout. No new hyperparameter tuning or model selection used `youtube_test.csv`.

## Remediated Results (YouTube Hinglish Split, n=476 — Development-Exposed)

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR, ranking) | Train Time |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Pipeline) | **0.7017** | **0.6859** | **0.7016** | 0.8562 | 14.87s |
| DNN – Adam (Scratch, fixed lr=0.001) | 0.6849 | 0.6686 | 0.6819 | 0.8131 | 1.58s |
| SVM Calibrated (Pipeline, **CV-selected best ML**) | 0.6912 | 0.6646 | 0.6835 | **0.8581** | 9.96s |
| DNN – Momentum (Scratch, fixed lr=0.001) | 0.6786 | 0.6624 | 0.6769 | 0.8146 | 1.12s |
| DNN – SGD (Scratch, fixed lr=0.001) | 0.6765 | 0.6575 | 0.6732 | 0.8135 | 4.54s |
| Complement NB (Pipeline) | 0.6807 | 0.6569 | 0.6765 | 0.8303 | 3.44s |
| Random Forest (Pipeline) | 0.6660 | 0.6486 | 0.6645 | 0.8314 | 58.71s |
| Naive Bayes (Pipeline) | 0.6723 | 0.6473 | 0.6666 | 0.8375 | 4.23s |
| DNN – Best Val Config (24-trial Random Search) | 0.6555 | 0.6444 | 0.6565 | 0.8154 | 0.38s |
| DNN – RMSProp (Scratch, fixed lr=0.001) | 0.6618 | 0.6429 | 0.6592 | 0.8047 | 1.35s |
| KNN (Pipeline) | 0.6471 | 0.6123 | 0.6352 | 0.8127 | 18.57s |
| Decision Tree (Pipeline) | 0.5336 | 0.5300 | 0.5357 | 0.6787 | 49.82s |
| DNN – Mini-Batch GD (Scratch, fixed lr=0.001) | 0.5273 | 0.5158 | 0.5305 | 0.6991 | 1.04s |
| DNN – Batch GD (Scratch, fixed lr=0.001) | 0.3004 | 0.2903 | 0.3059 | 0.4742 | 0.71s |

*(Exact timings vary slightly across runs; all non-time metrics matched 100% between Run 1 and Run 2 — see `audit/reproducibility_check.json`.)*

## Datasets & Provenance

- **Primary:** `shae2977/hinglish-youtube-sentiments-dataset` (CC-BY-4.0) — 3,170 clean Hinglish YouTube comments (scraped & single-annotator-labelled by the original creator, **not** by the student).
- **Secondary (generated-origin):** `MLap/SentiHin-2500` (CC-BY-4.0) — 2,496 Devanagari Hindi sentences (LLM-generated via GPT-4o/Claude 4 Sonnet, author-verified).
- **Secondary (translated-origin):** `iam-tsr/hindi-sentiments` (MIT) — 2,999-row balanced Devanagari sample (58 MB raw excluded from Git/ZIP; reproducible via `download_datasets.py`).
- **Optional External Benchmark:** SemEval-2020 Task 9 SentiMix (`RTT1/SentiMix`, OpenRAIL mirror) — excluded from Git/ZIP; pipeline skips cleanly if absent.

## Task 1–3 Pipeline Quickstart (Latest Branch: `feat/ucs551-task1-2-3-data-pipeline`)

- **Task 1 (Data Collection & Annotation):** `data_collection/discover_datasets.py` (11 HF w/ pinned SHAs + 3 GitHub + Zenodo), `download_datasets.py` (retries/backoff), `verify_downloads.py` (21/21 SHA-256 verified), `build_task1_artifacts.py` (`data/data_sources.csv`, 15-field `unified_hindi_hinglish_dataset.csv`, 100-row unlabelled Zenodo `2841848` queue `data/annotation_template.csv`), plus blind dual-annotator UI (`pages/1_Annotation_Tool.py`) & Cohen's Kappa (`src/annotation.py`). *Human labels on the new 100-row queue remain pending.*
- **Task 2 (EDA & Preprocessing):** `python -m src.eda_pipeline` generates all 10 mandatory plots + `eda_summary_table.csv` + `data_cleaning_report.{json,md}` under `results/eda/`, plus 3-way validation stopword ablation (`results/tables/stopword_ablation_validation.csv`).
- **Task 3 (Feature Extraction & DR):** `python -m src.task3_features` evaluates 20 configs (BoW, TF-IDF, word/char N-grams, Chi2, MI, TruncatedSVD `[50,100,200,300]`, dense PCA on Chi2-500, sparsity %, memory MB) on validation data only (`results/tables/task3_feature_comparison.csv`).

## Reproducible Setup & Execution Order

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe data_collection/download_datasets.py
.\.venv\Scripts\python.exe data_collection/verify_downloads.py
.\.venv\Scripts\python.exe -m src.data_loader
.\.venv\Scripts\python.exe data_collection/build_task1_artifacts.py
.\.venv\Scripts\python.exe -m src.eda_pipeline
.\.venv\Scripts\python.exe -m src.task3_features
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\streamlit.exe run app.py
```

## Final Acceptance & Submission Package

- Full Tasks 1–9 acceptance audit: `FINAL_ACCEPTANCE_REPORT.md`
- Canonical Task 6–9 artifacts: `results/tables/dnn_hyperparameter_search.csv`, `results/error_analysis/misclassified_samples.csv`, `results/plots/optimizer_metrics_summary.png`, `results/plots/hyperparameter_search_results.png`
- Final ZIP archive builder: `python package_submission.py` → `dist/UCS551_Final_Submission.zip` (also published as a downloadable **GitHub Release** asset on branch `feat/ucs551-task1-2-3-data-pipeline`)

## Own YouTube Data API v3 Collection & Annotation Workflow

- Compliant collector: `data_collection/collect_youtube_comments.py` (official `commentThreads.list`, permission/key + external-AI gates, PII masking, Hindi/Hinglish filter, disjoint 70/30 video-group queue up to 500 comments).
- 30-day retention tool: `data_collection/refresh_or_delete_api_data.py` (dry-run, delete-expired, purge-all-private).
- Blind annotation tool & QC: `pages/1_Annotation_Tool.py` + `src/own_annotation_qc.py` (500-row 4-class queue incl. `Exclude`, `low_confidence`, 100-row overlap Cohen's Kappa, optional Mode B two-pass AI + Third Review adjudication, 10-point QC, 50-sample blinded review).
- Part A/B evaluation framework: `src/own_evaluation.py` (artifact hashing, frozen hyperparameter retraining for BOTH ML pipelines and pure-NumPy `ScratchDNN`, aggregate-only error categories, honest Mode B AI-agreement framing).
- **Status:** Infrastructure implemented & mocked-tested; **Mode A selected (primary human annotator: Tanush / `H1`)**; **live API collection pending** `YOUTUBE_API_KEY` & policy approval. Restricted API comment text and `.env` are gitignored and excluded from the ZIP.
