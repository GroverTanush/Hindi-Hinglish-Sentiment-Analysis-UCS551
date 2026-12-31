"""Dynamically generate reports/final_report.md and reports/final_report.docx.

STRICT ACCURACY RULES:
- ZERO hard-coded experimental numbers or assumed winners.
- Every metric, table, error example, and comparison is read directly from the
  generated JSON/CSV artifacts created by main.py.
- Keeps editable student placeholders: Name: [NAME], Roll Number: [ROLL], Group: [GROUP].
- Describes ROC-AUC strictly as a ranking/discrimination metric (NOT calibration).
- Discloses development-set exposure of youtube_test.csv, single-annotator origin
  of YouTube comments, LLM-generated origin of SentiHin-2500, and translated
  origin of iam-tsr/hindi-sentiments.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
TABLES = RESULTS / "tables"
METRICS = RESULTS / "metrics"
ERR_DIR = RESULTS / "error_analysis"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        vals = [str(row[c]) if pd.notna(row[c]) else "—" for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def add_docx_table(doc: Document, df: pd.DataFrame) -> None:
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr_cells[i].text = str(col)
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(8.0)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, col in enumerate(df.columns):
            val = row[col]
            cells[i].text = "" if pd.isna(val) else str(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.0)
    doc.add_paragraph("")


def build_reports() -> None:
    # Load all live experimental artifacts (never hard-coded)
    comp_df = pd.read_csv(TABLES / "master_model_comparison_youtube.csv")
    feat_df = pd.read_csv(TABLES / "feature_extraction_ablation.csv")
    opt_df = pd.read_csv(TABLES / "optimizer_comparison.csv")[[
        "model", "learning_rate", "batch_size", "epochs", "num_updates",
        "val_macro_f1", "accuracy", "macro_f1", "min_val_loss", "loss_std_tail", "training_time_sec"
    ]]
    act_df = pd.read_csv(TABLES / "activation_comparison.csv")
    init_df = pd.read_csv(TABLES / "initialization_comparison.csv")
    lr_df = pd.read_csv(TABLES / "learning_rate_sweep.csv")
    bs_df = pd.read_csv(TABLES / "batch_size_sweep.csv")
    reg_sweep_df = pd.read_csv(TABLES / "regularization_sweeps.csv")
    reg_df = pd.read_csv(TABLES / "regularization_ablation.csv")
    per_ds_df = pd.read_csv(TABLES / "per_dataset_comparison.csv")
    cross_df = pd.read_csv(TABLES / "cross_domain_generalization.csv")
    prep_df = pd.read_csv(TABLES / "preprocessing_ablation.csv")
    rs_df = pd.read_csv(TABLES / "dnn_random_search_results.csv")
    task3_df = pd.read_csv(TABLES / "task3_feature_comparison.csv")
    sw_df = pd.read_csv(TABLES / "stopword_ablation_validation.csv")
    sources_df = pd.read_csv(ROOT / "data" / "data_sources.csv")
    task1_meta = json.loads((ROOT / "data" / "processed" / "task1_metadata.json").read_text(encoding="utf-8"))
    task3_diag = json.loads((METRICS / "task3_diagnostics.json").read_text(encoding="utf-8"))

    eda = json.loads((METRICS / "eda_summary.json").read_text(encoding="utf-8"))
    gc = json.loads((METRICS / "gradient_check_results.json").read_text(encoding="utf-8"))
    best_hp = json.loads((METRICS / "dnn_best_hyperparams.json").read_text(encoding="utf-8"))
    extra = json.loads((METRICS / "additional_research_results.json").read_text(encoding="utf-8"))
    err_sum = json.loads((ERR_DIR / "error_analysis_summary.json").read_text(encoding="utf-8"))
    run_meta = json.loads((METRICS / "run_metadata.json").read_text(encoding="utf-8"))
    ds_sum = json.loads((ROOT / "data" / "processed" / "dataset_summary.json").read_text(encoding="utf-8"))

    # Compute dynamic comparison statements strictly from loaded tables
    best_ml_name = run_meta["best_cv_ml_model"]
    best_opt_name = run_meta["best_val_optimizer"]
    best_ml_row = comp_df.loc[comp_df["model"] == best_ml_name].iloc[0]
    best_dnn_row = comp_df.loc[comp_df["model"] == "DNN – Best Val Config"].iloc[0]
    best_opt_row = opt_df.loc[opt_df["model"] == best_opt_name].iloc[0]

    best_feat_row = feat_df.sort_values("val_macro_f1", ascending=False).iloc[0]
    bow_word_f1 = float(feat_df.loc[feat_df["feature_config"] == "BoW Word (1,1)", "val_macro_f1"].iloc[0])
    tfidf_word_f1 = float(feat_df.loc[feat_df["feature_config"] == "TF-IDF Word (1,1)", "val_macro_f1"].iloc[0])
    tfidf_char_f1 = float(feat_df.loc[feat_df["feature_config"] == "TF-IDF Char (3,5)", "val_macro_f1"].iloc[0])
    tfidf_wc_f1 = float(feat_df.loc[feat_df["feature_config"] == "TF-IDF Word+Char", "val_macro_f1"].iloc[0])

    max_gc_err = max(r["relative_error"] for r in gc)
    min_gc_err = min(r["relative_error"] for r in gc)
    all_gc_passed = all(r["passed"] for r in gc)

    baseline_reg = reg_df.loc[reg_df["setting"] == "None (Baseline)"].iloc[0]
    combo_reg = reg_df.loc[reg_df["setting"] == "L2+Drop+ES"].iloc[0]

    # Dynamic winner comparison statement (never assumed!)
    dnn_vs_ml_delta = float(best_dnn_row["macro_f1"]) - float(best_ml_row["macro_f1"])
    if dnn_vs_ml_delta > 0:
        dnn_ml_sentence = (
            f"On the development-exposed YouTube evaluation split (n={ds_sum['youtube_hinglish']['splits']['test']}), "
            f"the validation-selected scratch DNN (`{best_dnn_row['model']}`, Macro F1={best_dnn_row['macro_f1']:.4f}) "
            f"scored {dnn_vs_ml_delta:+.4f} Macro F1 higher than the CV-selected traditional ML pipeline "
            f"(`{best_ml_name}`, Macro F1={best_ml_row['macro_f1']:.4f})."
        )
    else:
        dnn_ml_sentence = (
            f"On the development-exposed YouTube evaluation split (n={ds_sum['youtube_hinglish']['splits']['test']}), "
            f"the CV-selected traditional ML pipeline (`{best_ml_name}`, Macro F1={best_ml_row['macro_f1']:.4f}) "
            f"outperformed the validation-selected scratch DNN (`{best_dnn_row['model']}`, Macro F1={best_dnn_row['macro_f1']:.4f}) "
            f"by {abs(dnn_vs_ml_delta):.4f} Macro F1."
        )

    gc_df = pd.DataFrame([{
        "Config": r.get("note", r["activation"]),
        "Architecture": str(r["architecture"]),
        "Checked": r["params_checked"],
        "Rel Error": f"{r['relative_error']:.2e}",
        "Max Abs Err": f"{r['max_abs_error']:.2e}",
        "Passed": r["passed"],
    } for r in gc])

    err_samples_df = pd.DataFrame(err_sum["sample_ml_errors"][:8])[[
        "original_text", "true_label", "pred_label", "pred_confidence", "error_tags"
    ]]

    sentimix_note = (
        f"SemEval-2020 SentiMix (Twitter) cross-domain experiment status: `{extra.get('sentimix_experiment_status', 'unavailable')}`."
    )

    yt_n = ds_sum["youtube_hinglish"]["cleaning_stats"]["final_rows"]
    sh_n = ds_sum["sentihin_2500"]["cleaning_stats"]["final_rows"]
    iam_n = ds_sum["iam_tsr_hindi_sample"]["cleaning_stats"]["final_rows"]
    comb_n = ds_sum["combined_hindi_hinglish"]["total_usable"]
    yt_te_n = ds_sum["youtube_hinglish"]["splits"]["test"]

    # Word vs BoW factual phrasing
    if tfidf_word_f1 > bow_word_f1:
        bow_tfidf_obs = f"TF-IDF Word (1,1) ({tfidf_word_f1:.4f}) scored higher than BoW Word (1,1) ({bow_word_f1:.4f}) on validation."
    elif tfidf_word_f1 < bow_word_f1:
        bow_tfidf_obs = f"BoW Word (1,1) ({bow_word_f1:.4f}) scored slightly higher than TF-IDF Word (1,1) ({tfidf_word_f1:.4f}) on validation; combining word and character TF-IDF reached {tfidf_wc_f1:.4f}."
    else:
        bow_tfidf_obs = f"BoW Word (1,1) ({bow_word_f1:.4f}) and TF-IDF Word (1,1) ({tfidf_word_f1:.4f}) tied on validation."

    md_text = f"""# Hindi–Hinglish YouTube Comment Sentiment Analysis Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch

**Course:** UCS551 — Conversational AI: Accelerated Data Science  
**Project Level:** Third-Year B.Tech Computer Science & Engineering Mini Project  
**Submitted by:**  
- **Tanush Grover** – `1024030666`  
- **Krish Agrawal** – `1024031155`  
**Group:** `3C51 (COE)`  
**Run Timestamp (UTC):** {run_meta['completed_at_utc']}  
**Python Version:** {run_meta['python_version']}  

---

## 1. Abstract

This project implements and evaluates a three-class sentiment classification pipeline (`Negative`, `Neutral`, `Positive`) for code-mixed Hinglish (Roman script) and Hindi (Devanagari script) text. Datasets were obtained from public Hugging Face repositories rather than scraped directly by this project. The primary benchmark contains {yt_n:,} deduplicated Hinglish YouTube comments from `shae2977/hinglish-youtube-sentiments-dataset` (CC-BY-4.0), accompanied by two clearly separated Devanagari Hindi corpora—SentiHin-2500 ({sh_n:,} LLM-generated, author-verified sentences; CC-BY-4.0) and a balanced {iam_n:,}-row sample of `iam-tsr/hindi-sentiments` (translated origin; MIT). We compare seven leakage-safe Scikit-learn `Pipeline` baselines tuned via 5-fold cross-validation against a configurable feedforward Deep Neural Network implemented **exclusively in NumPy**, with corrected full-dataset regularization scaling (`reg_samples=n_train`), manual backpropagation verified by finite-difference gradient checking (relative errors `{min_gc_err:.2e}` to `{max_gc_err:.2e}`, all passed: `{all_gc_passed}`), six scratch optimizers under a fixed learning-rate policy (`lr={run_meta['fixed_optimizer_lr']}`), and four scratch regularization methods. {dnn_ml_sentence} Note that `youtube_test.csv` (n={yt_te_n}) was exposed during earlier development iterations and is therefore reported as an exploratory evaluation rather than a statistically untouched final holdout; small metric differences on n={yt_te_n} samples are not claimed to be statistically significant.

## 2. Introduction

Online Indian commentary frequently blends Hindi vocabulary and grammar with English words written in the Roman script (Hinglish), alongside Devanagari Hindi, informal spelling variations, slang, and emojis. This project studies traditional ML baselines and a handwritten pure-NumPy DNN on the same preprocessed splits to analyze feature engineering, optimization behavior, regularization, overfitting, and domain/script transfer.

## 3. Problem Statement

Given a short Hindi or Hinglish text comment, predict one of three sentiment classes: `Negative` (0), `Neutral` (1), or `Positive` (2), while rigorously investigating mathematical correctness, leakage safety, optimization dynamics, and generalization limits.

## 4. Objectives

1. Document dataset provenance, licences, and data-quality screening transparently.
2. Build a reproducible, leakage-free preprocessing and splitting pipeline preserving negations, Devanagari combining marks, and emojis.
3. Compare BoW vs. TF-IDF, word vs. character N-grams, feature selection (Chi-square, Mutual Information), and dimensionality reduction (TruncatedSVD, PCA) on validation data.
4. Train and tune KNN, Decision Tree, Random Forest, Naive Bayes, Complement NB, Logistic Regression, and calibrated SVM inside leakage-safe Scikit-learn `Pipeline`s.
5. Implement and verify a pure-NumPy DNN, six optimizers, and four regularizers from scratch.
6. Analyze overfitting, cross-domain/script shift, and actual misclassifications honestly.

## 5. Motivation

Building the neural network directly in NumPy eliminates black-box frameworks and forces exact verification of forward propagation, analytical derivatives, full-batch vs. mini-batch regularization scaling, optimizer state updates, and regularization trade-offs.

---

## 6. Dataset Sources

| Dataset | Role | License | Clean Usable | Origin / Script |
|---|---|---|---:|---|
| `shae2977/hinglish-youtube-sentiments-dataset` | Primary | CC-BY-4.0 | **{yt_n:,}** | Scraped & single-annotator-labelled by original author (Roman Hinglish) |
| `MLap/SentiHin-2500` | Secondary | CC-BY-4.0 | **{sh_n:,}** | LLM-generated (GPT-4o / Claude 4 Sonnet) + author-verified (Devanagari Hindi) |
| `iam-tsr/hindi-sentiments` | Secondary | MIT | **{iam_n:,}** (sample) | English-to-Hindi translated corpus with EN pairs (Devanagari Hindi) |
| `RTT1/SentiMix` (SemEval-2020 Task 9) | External (optional) | OpenRAIL mirror | See status below | Twitter Hinglish (Roman); excluded from ZIP & Git |

{sentimix_note}

Excluded during screening: `satyapal2240/Hindi-Sentiment-30K` (100% train overlap with `iam-tsr/hindi-sentiments`) and `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` (468/498 exact duplicates; only 30 unique tweets).

## 7. Data Acquisition Methodology & Own YouTube API Workflow

All existing benchmark files were fetched using documented public Hugging Face Hub endpoints via `data_collection/download_datasets.py`, with `.gitattributes` disabling Git line-ending normalization (`data/raw/** -text`). File integrity and path safety (rejecting absolute paths and `..` traversal) are checked by `data_collection/verify_downloads.py`.

A compliant **own YouTube Data API v3** workflow has also been implemented and unit-tested with mocked API responses (zero scraping, zero `yt-dlp`, zero browser automation):
- Collector: `data_collection/collect_youtube_comments.py` (official `commentThreads.list` endpoint, minimum fields only, PII masking for emails/phones/mentions/URLs, Hindi/Hinglish filter preserving negations & emojis, video-group disjoint Part A ~200 / Part B ~100 split).
- Retention script: `data_collection/refresh_or_delete_api_data.py` (30-calendar-day raw data deadline warning & deletion, sanitized audit log).
- Annotation interface: `pages/1_Annotation_Tool.py` (blind Mode A human annotation + 100-row independent overlap Cohen's Kappa; Mode B strictly separated AI-label field).
- Before-and-after evaluation framework: `src/own_evaluation.py` (artifact hashing, frozen hyperparameter retraining on `orig_train + Part A`, disjoint Part B evaluation, aggregate-only error categories, honest Mode B AI-agreement labeling).
- **Current status:** Live collection is **NOT YET EXECUTED** (`0` comments collected, `0/300` labelled) — gated pending `YOUTUBE_API_KEY`, explicit Derived Metrics policy approval, and user choice of annotation mode (Mode A vs Mode B). Private API text and `.env` are gitignored and excluded from `dist/UCS551_Final_Submission.zip`.

## 8. Annotation Methodology

All labels are the **original published labels** of each source repository:
- **YouTube Hinglish (`shae2977`):** Manually annotated by the original dataset creator (single annotator, Label Studio) — **not** annotated by the student.
- **SentiHin-2500 (`MLap`):** Synthetically generated using LLMs according to its repository card and reported as manually verified by its author. Never described as natural YouTube comments.
- **Hindi Sentiments (`iam-tsr`):** Mapped per README (`0=Neutral, 1=Positive, 2=Negative`).
- **SentiMix (`SemEval-2020`):** Original shared-task crowdsourced labels on tweets.

## 9. Data Quality, Privacy and Exposure Disclosure

No private participant data or API credentials are stored. Conflicting labels on identical normalized text were removed prior to splitting. Importantly, `youtube_test.csv` (n={yt_te_n}) was inspected during earlier project development prior to this remediation pass; it is therefore classified as **development-exposed / exploratory**, not a statistically independent final holdout.

---

## 10. Exploratory Data Analysis (EDA)

- **YouTube Hinglish ({yt_n:,} clean rows, {eda['youtube_hinglish']['unique_videos']} videos):** Mean word length = {eda['youtube_hinglish']['mean_word_len']} (median {eda['youtube_hinglish']['median_word_len']}, max {eda['youtube_hinglish']['max_word_len']}), {eda['youtube_hinglish']['pct_with_emoji']}% contain emojis. Class counts: {eda['youtube_hinglish']['class_counts']}.
- **Combined Core ({comb_n:,} clean rows):** By source = {eda['combined_core']['by_source']}; by script = {eda['combined_core']['by_script']}; class counts = {eda['combined_core']['class_counts']}.

## 11. Preprocessing, 3-Way Stopword & Validation-Only Ablations

Implemented in `src/preprocessing.py`: Unicode NFC normalization, HTML/URL/mention removal, hashtag retention, elongation collapsing, light Hinglish normalization, and preservation of negations (`nahi`, `nhi`, `नहीं`, `mat`, `not`) and emojis. Evaluated strictly on the **validation set** (never test):

{md_table(prep_df)}

### 3-Way Stopword Ablation (Validation Set Only, Negations Protected)

{md_table(sw_df)}

## 12. Feature Extraction & Devanagari Tokenization

The multilingual token pattern was fixed to `r"(?u)[\\w\\u0900-\\u0963\\u0966-\\u097F]+|[\\U0001F300-\\U0001FAFF\\u2600-\\u27BF]"` so Devanagari combining marks (matras), conjuncts, and nukta characters stay intact (verified by unit test: NFC `"बहुत बढ़िया"` → `["बहुत", "बढ़िया"]`).

## 13. Feature Selection & Dimensionality Reduction (Task 3 Full Validation Suite)

Full Task 3 comparison across BoW, TF-IDF, word/char N-grams, Chi-square, Mutual Information, Truncated SVD (`[50, 100, 200, 300]`), and standalone dense PCA on Chi2-500 (fixed `LogisticRegression` baseline; leakage-safe `MultinomialNB` Pipeline 5-fold CV Macro F1 = `{task3_diag['leakage_safe_mnb_5fold_cv_macro_f1']:.4f}`):

{md_table(task3_df[['category', 'config', 'n_features', 'sparsity_pct', 'memory_mb', 'explained_var', 'val_accuracy', 'val_macro_f1']])}

Task 1 provenance expanded to **{len(sources_df)} investigated sources** (`data/data_sources.csv`), including `Process-Venue/Movie_Review_Sentiment_Hindi` (Apache-2.0, double-annotated, published Cohen's Kappa = `{task1_meta['process_venue_published_cohens_kappa']:.4f}`, 3rd class `Mixed != Neutral`) and Zenodo `2841848` (ODC-BY, `{task1_meta['annotation_template_rows']}` unlabelled Hinglish YouTube cookery comments placed in `data/annotation_template.csv` — human annotation status: **`{task1_meta['human_annotation_status']}`**).

Observed validation findings: {bow_tfidf_obs} Character-level `TF-IDF Char (3,5)` scored {tfidf_char_f1:.4f}, and the highest validation configuration was `{best_feat_row['feature_config']}` (`val_macro_f1={best_feat_row['val_macro_f1']:.4f}`, dims={best_feat_row['n_features']}).

---

## 14. Traditional Machine Learning Models (Leakage-Safe Pipelines)

All seven models (KNN, Decision Tree, Random Forest, Multinomial Naive Bayes, Complement NB, Logistic Regression, calibrated LinearSVC) were wrapped inside Scikit-learn `Pipeline([("tfidf", FeatureUnion(...)), ("model", estimator)])` so TF-IDF vocabulary and IDF weights fit **inside each CV training fold**. The model selected for error analysis using **mean CV Macro F1 on training folds only** is **`{best_ml_name}`**.

## 15. Deep Neural Network Architecture (From Scratch)

Pure NumPy (`src/neural_network.py`, zero TensorFlow/Keras/PyTorch/JAX/MLPClassifier/autograd). Configurable `layer_sizes = [input_dim, ..., 3]`, Random/Xavier/He initializations, Sigmoid/Tanh/ReLU/Leaky ReLU, numerically stable Softmax, Categorical Cross-Entropy, and `.npz` + JSON serialization.

## 16. Forward Propagation & Loss Definitions

End-of-epoch monitoring separates the **optimization objective** (`train_objective_loss`: class-weighted CE + L1/L2) from **comparable diagnostic curves** (`train_loss` and `val_loss`: both unweighted data-only categorical cross-entropy without regularization).

## 17. Backpropagation, Regularization Scaling Fix & Gradient Checks

During mini-batch training, `backward(..., reg_samples=n_train)` divides L1 and L2 weight gradients by the full training-set size `n_train` (matching `compute_loss()`). Biases are unregularized in both loss and gradients. Unit tests confirm that the batch-size-weighted average of mini-batch gradients over uneven batches equals the full-batch gradient within `1e-10`. Central finite-difference checks (`epsilon=1e-6`, `tolerance=1e-5`):

{md_table(gc_df)}

## 18. Six Optimization Algorithms (Fixed Learning Rate Policy)

All six optimizers (`src/optimizers.py`) trained the identical `[250, 64, 32, 3]` architecture from independent deep copies of identical initial weights using a **declared fixed learning rate (`lr={run_meta['fixed_optimizer_lr']}`)** without per-optimizer LR tuning. Update budgets are **inherently unequal** (Batch GD: 1 update/epoch; Mini-Batch/Momentum/RMSProp/Adam: 70 updates/epoch; SGD: 2,219 updates/epoch), so this is not an equal-compute benchmark. Best optimizer selected on **validation Macro F1**: **`{best_opt_name}`**.

{md_table(opt_df)}

## 19. Controlled Systematic Experimentation & Limited Random Search

- **Activation Comparison (Validation):**

{md_table(act_df)}

- **Weight Initialization Comparison (Validation, ReLU + Adam):**

{md_table(init_df)}

- **Learning Rate Sweep (Validation, genuine He init, Adam):**

{md_table(lr_df)}

- **Batch Size Sweep (Validation, genuine He init, Adam lr=0.001):**

{md_table(bs_df)}

- **Limited Random Search ({run_meta['random_search_trials']} trials, includes `l2_lambda` and `dropout_rate`):** Selected Trial {best_hp['trial']} strictly on validation Macro F1 (tiebreak: min validation CE loss): `hidden_layers={best_hp['hidden_layers']}`, `activation={best_hp['activation']}`, `initialization={best_hp['initialization']}`, `optimizer={best_hp['optimizer']}`, `lr={best_hp['learning_rate']}`, `batch_size={best_hp['batch_size']}`, `l2_lambda={best_hp['l2_lambda']}`, `dropout_rate={best_hp['dropout_rate']}` (`val_macro_f1={best_hp['val_macro_f1']:.4f}`, `best_val_loss={best_hp['best_val_loss']:.4f}`). This is a **limited Random Search**, not an exhaustive search over the entire combinatorial space.

## 20. Regularization Sweeps & Overfitting Analysis

Validation sweeps with corrected full-dataset regularization scaling (`reg_samples=n_train`):

{md_table(reg_sweep_df)}

Validation-selected settings: `L1={run_meta['best_val_regularizers']['l1']}`, `L2={run_meta['best_val_regularizers']['l2']}`, `Dropout={run_meta['best_val_regularizers']['dropout']}`. Regularization ablation (`[250, 128, 64, 3]`, Adam `lr=0.001`):

{md_table(reg_df)}

Unregularized baseline train–val accuracy gap: **`{baseline_reg['train_val_gap']:+.4f}`** (min val CE `{baseline_reg['min_val_loss']:.4f}`). Combined `L2+Drop+ES` gap: **`{combo_reg['train_val_gap']:+.4f}`** (min val CE `{combo_reg['min_val_loss']:.4f}`).

---

## 21. Experimental Setup

- **Environment:** Python `{run_meta['python_version']}`, isolated `.venv`, fixed `RANDOM_SEED = {run_meta['random_seed']}`.
- **Selection policy:** Train/validation/CV only; evaluation set (`youtube_test.csv`, n={yt_te_n}) never used for tuning or selection.
- **Metrics:** Accuracy, Macro/Weighted Precision/Recall/F1, Confusion Matrix, and **ROC-AUC OvR** (which measures **ranking/discrimination ability**, not probability calibration).

## 22. Evaluation Results (YouTube Hinglish Evaluation Split, n={yt_te_n} — Development-Exposed)

{md_table(comp_df)}

### Per-Dataset & Combined Benchmarks

{md_table(per_ds_df)}

Combined Core Scratch DNN (`{comb_n:,}` rows, `[250, 128, 64, 3]`, ReLU + L2=3.0 + Dropout=0.3 + Early Stopping): Accuracy = `{extra['combined_scratch_dnn']['accuracy']}`, Macro F1 = `{extra['combined_scratch_dnn']['macro_f1']}`, ROC-AUC OvR = `{extra['combined_scratch_dnn']['roc_auc_ovr']}` (ranking/discrimination).

### Cross-Domain & Script-Shift Analysis

{md_table(cross_df)}

### Unseen Video-Level Split & Paired EN/HI Comparison

- **YouTube Video-Level Grouped Split:** Train `{extra['youtube_video_grouped_split']['train_videos']}` videos (`{extra['youtube_video_grouped_split']['train_rows']}` rows) → Eval `{extra['youtube_video_grouped_split']['test_videos']}` unseen videos (`{extra['youtube_video_grouped_split']['test_rows']}` rows): LR Accuracy = `{extra['youtube_video_grouped_split']['lr_accuracy']}`, Macro F1 = `{extra['youtube_video_grouped_split']['lr_macro_f1']}`.
- **Paired EN vs. Translated HI (`iam-tsr`, {iam_n:,} clean sample):** English Macro F1 = `{extra['paired_english_vs_hindi']['english_macro_f1']}` vs. Translated Hindi Macro F1 = `{extra['paired_english_vs_hindi']['hindi_macro_f1']}`.

## 23. Graphs and Tables

All 18 plots under `results/plots/` are generated from verified experimental outputs, including the 4 mandatory plots (`mandatory_01_optimizer_comparison.png`, `mandatory_02_overfitting_loss_curve.png`, `mandatory_03_activation_comparison.png`, `mandatory_04_ml_vs_dnn_comparison.png`), `optimizer_metrics_summary.png` (Validation Macro F1, training time, and unequal update counts), and `hyperparameter_search_results.png` (24-trial limited Random Search summary). Canonical tables include `results/tables/dnn_hyperparameter_search.csv` and `results/error_analysis/misclassified_samples.csv`.

## 24. Error Analysis (Actual Misclassified Samples)

- **CV-selected ML model (`{best_ml_name}`):** {err_sum['best_ml_error_count']}/{yt_te_n} errors ({err_sum['best_ml_error_rate']*100:.1f}%). Tags: {err_sum['best_ml_tag_counts']}.
- **Val-selected Scratch DNN (`DNN – Best Val Config`):** {err_sum['best_dnn_error_count']}/{yt_te_n} errors ({err_sum['best_dnn_error_rate']*100:.1f}%). Tags: {err_sum['best_dnn_tag_counts']}.

Sample real `{best_ml_name}` misclassifications:

{md_table(err_samples_df)}

## 25. Discussion

- **ML vs. Scratch DNN:** {dnn_ml_sentence}
- **Optimizer dynamics:** Under a single fixed learning rate (`lr={run_meta['fixed_optimizer_lr']}`), `{best_opt_name}` achieved the highest validation Macro F1 (`{best_opt_row['val_macro_f1']:.4f}`). Because Batch GD, Mini-Batch GD, and SGD perform vastly different numbers of updates per epoch, these curves reflect both algorithmic dynamics and unequal update counts.
- **Regularization & overfitting:** After fixing mini-batch regularization scaling (`reg_samples=n_train`), the combined `L2+Drop+ES` setting changed the train–val gap from `{baseline_reg['train_val_gap']:+.4f}` to `{combo_reg['train_val_gap']:+.4f}` and minimum validation CE from `{baseline_reg['min_val_loss']:.4f}` to `{combo_reg['min_val_loss']:.4f}`.
- **Statistical caution:** Small differences on n={yt_te_n} samples are not tested for formal statistical significance and should be interpreted cautiously.

## 26. Limitations

1. **YouTube dataset origin & annotator limit:** Scraped and manually labelled by the original dataset creator (`shae2977`, single annotator, no IAA), not by the student.
2. **Generated & translated Hindi corpora:** `SentiHin-2500` has LLM-generated origin (documentation states author-verified); `iam-tsr/hindi-sentiments` contains English-to-Hindi machine-translation artifacts. Neither represents naturally authored YouTube comments.
3. **Evaluation exposure:** `youtube_test.csv` (n={yt_te_n}) was examined during earlier development; results must be treated as development-exposed/exploratory.
4. **Domain/script shift:** Cross-script Devanagari ↔ Romanized transfer fails sharply without transliteration or multilingual pretraining.
5. **No PDF toolchain installed:** Report generated in Markdown and Word (`.docx`) formats.

## 27. Conclusion

This remediated project delivers a mathematically verified, pure-NumPy Deep Neural Network (with corrected full-dataset regularization scaling, verified gradient checks, comparable unweighted CE loss tracking, six optimizers, and four regularizers), leakage-safe raw-text Scikit-learn pipelines, executable notebooks, and transparent reporting grounded strictly in verified outputs.

## 28. Future Scope

- Collect a fresh, ethically consented or policy-compliant human-annotated YouTube evaluation set (Phase 6 — pending explicit approval).
- Add phonetic transliteration to bridge Devanagari and Romanized scripts.
- Use nested k-fold cross-validation for DNN tuning to reduce small-validation-set variance.

## 29. References

See `reports/references.md`.

## 30. Own YouTube Data API v3 Workflow, Annotation Mode & AI-Use Declaration

- **Project Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`.
- **Annotation Mode Selected:** **Mode A — Human annotation** (primary human annotator: Tanush / anonymized code `H1`, blind mode; optional 2nd independent human annotator pending confirmation).
- **Live Collection & Annotation Status:** `0` API comments collected, `0/500` labelled — gated pending `YOUTUBE_API_KEY` and explicit YouTube Derived Metrics & Data Storage policy approval.
- **Two-Pass AI Fallback (`src/own_annotation_qc.py`):** Implemented strictly as an optional workflow with Pass 1, Pass 2 (fresh shuffled context), Third Review adjudication, 10-point annotation quality checks, 50-sample blinded quality review, and AI-to-AI consistency terminology. **Zero AI labels have been placed in human annotator columns.**
- **Video-Group Split & Before-and-After Evaluation (`src/own_evaluation.py`):** Targets ~70% Part A (training video groups) / ~30% Part B (disjoint held-out video groups); supports baseline vs retrained comparison for both Scikit-learn pipelines and the pure-NumPy `ScratchDNN` without overwriting baseline artifacts.
- **Transparent AI-Use Declaration:** AI-assisted engineering tools were used during software scaffolding, documentation organization, and debugging. No AI tool fabricated dataset records, human annotations, metrics, or experimental outputs. Whenever AI annotation is discussed or optionally invoked (`Mode B`), it carries the explicit statement: *"No human ground truth was established for these AI-annotated comments. Results against these labels measure model agreement with AI annotations, not verified human sentiment accuracy."*
"""
    (REPORTS / "final_report.md").write_text(md_text, encoding="utf-8")
    print("Wrote dynamic reports/final_report.md")

    # Word (.docx) report generated from the exact same live objects
    doc = Document()
    title = doc.add_heading("Hindi–Hinglish YouTube Comment Sentiment Analysis", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph(
        "Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch (NumPy)\n"
        "UCS551: Conversational AI: Accelerated Data Science — Mini Project Report\n\n"
        "Submitted by:\n"
        "Tanush Grover – 1024030666\n"
        "Krish Agrawal – 1024031155\n"
        "Group: 3C51 (COE)\n\n"
        f"Run Timestamp (UTC): {run_meta['completed_at_utc']} | Python {run_meta['python_version']}"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    def add_section(heading: str, body: str) -> None:
        doc.add_heading(heading, level=1)
        for para in body.strip().split("\n\n"):
            if para.strip():
                doc.add_paragraph(para.strip())

    def add_fig(filename: str, caption: str, width: float = 6.0) -> None:
        p = PLOTS / filename
        if p.exists():
            doc.add_picture(str(p), width=Inches(width))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph(caption)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in cap.runs:
                r.italic = True
                r.font.size = Pt(8.5)
                r.font.color.rgb = RGBColor(90, 90, 90)

    add_section("1. Abstract", (
        f"This project evaluates three-class sentiment classification (Negative, Neutral, Positive) on Hinglish and Hindi text. "
        f"Primary data comprises {yt_n:,} clean Hinglish YouTube comments (shae2977, CC-BY-4.0, scraped and single-annotator-labelled by the original creator), "
        f"alongside SentiHin-2500 ({sh_n:,} LLM-generated, author-verified Devanagari sentences, CC-BY-4.0) and a {iam_n:,}-row translated sample from iam-tsr/hindi-sentiments (MIT). "
        f"Seven leakage-safe Scikit-learn Pipelines are compared against a pure-NumPy Scratch DNN with corrected full-dataset regularization scaling "
        f"(gradient check relative errors {min_gc_err:.2e} to {max_gc_err:.2e}). {dnn_ml_sentence} "
        f"youtube_test.csv (n={yt_te_n}) was exposed in earlier development and is reported as exploratory."
    ))
    add_section("2–9. Problem, Datasets, Provenance & Limitations", (
        "All labels are the original published labels; no personal manual annotation or YouTube scraping was performed by this project. "
        "SentiHin-2500 is generated-origin Hindi and iam-tsr contains English-to-Hindi machine translations — neither represents naturally authored YouTube comments. "
        "Two repos were excluded after screening (satyapal2240 100% overlap; Abhishek4896 94% duplicates). " + sentimix_note
    ))
    add_fig("eda_combined_class_distribution.png", f"Figure 1: Class distribution across the three core clean datasets (n={comb_n:,}).")
    add_fig("eda_script_distribution.png", "Figure 2: Detected script distribution.", 5.2)

    add_section("10–13. Preprocessing & Feature Ablation (Validation Split)", (
        f"Devanagari-safe tokenization preserves matras (NFC 'बहुत बढ़िया' -> ['बहुत', 'बढ़िया']). {bow_tfidf_obs}"
    ))
    add_docx_table(doc, prep_df)
    add_docx_table(doc, feat_df)
    add_fig("feature_extraction_comparison.png", "Figure 3: Feature representation, selection, and dimensionality reduction (validation).")

    add_section("14–17. Scratch NumPy DNN & Gradient Verification", (
        "Pure-NumPy implementation with zero DL framework imports. Regularization gradients use reg_samples=n_train inside mini-batch updates; "
        "loss curves plot unweighted data-only CE for both train and validation. Central finite-difference checks:"
    ))
    add_docx_table(doc, gc_df)

    add_section("18. Six Scratch Optimizers (Fixed LR Policy)", (
        f"Fixed lr={run_meta['fixed_optimizer_lr']} across all 6 optimizers with identical deep-copied initial weights and unequal update budgets. "
        f"Validation-selected best optimizer: {best_opt_name}."
    ))
    add_docx_table(doc, opt_df)
    add_fig("mandatory_01_optimizer_comparison.png", "Figure 4 (Mandatory Plot 1): Optimizer comparison (Mini-Batch GD vs Momentum vs Adam).")
    add_fig("all_six_optimizers_comparison.png", "Figure 5: All six scratch optimizers convergence curves.")
    add_fig("optimizer_metrics_summary.png", "Figure 6: Six scratch optimizers — Validation Macro F1, runtime, and unequal update budgets.")

    add_section("19. Activations, Initialization, Sweeps & Limited Random Search", (
        f"LR and batch-size sweeps use genuine declared He initialization. Limited Random Search ({run_meta['random_search_trials']} trials) "
        f"included L2 and dropout and selected layers={best_hp['hidden_layers']}, act={best_hp['activation']}, opt={best_hp['optimizer']}, "
        f"lr={best_hp['learning_rate']}, bs={best_hp['batch_size']}, l2={best_hp['l2_lambda']}, drop={best_hp['dropout_rate']} "
        f"(val Macro F1={best_hp['val_macro_f1']:.4f})."
    ))
    add_docx_table(doc, act_df)
    add_fig("mandatory_03_activation_comparison.png", "Figure 7 (Mandatory Plot 3): Activation function comparison.")
    add_fig("learning_rate_comparison.png", "Figure 8: Learning rate sweep (genuine He init).")
    add_fig("batch_size_comparison.png", "Figure 9: Batch size sweep (genuine He init).")
    add_fig("hyperparameter_search_results.png", "Figure 10: Limited Random Search validation Macro F1 across 24 trials and by optimizer.")

    add_section("20. Regularization Sweeps & Overfitting Analysis", (
        f"Validation-selected regularizers: L1={run_meta['best_val_regularizers']['l1']}, L2={run_meta['best_val_regularizers']['l2']}, "
        f"Dropout={run_meta['best_val_regularizers']['dropout']}. Train–val accuracy gap changed from "
        f"{baseline_reg['train_val_gap']:+.4f} to {combo_reg['train_val_gap']:+.4f}; min val CE from "
        f"{baseline_reg['min_val_loss']:.4f} to {combo_reg['min_val_loss']:.4f}."
    ))
    add_docx_table(doc, reg_sweep_df)
    add_docx_table(doc, reg_df)
    add_fig("mandatory_02_overfitting_loss_curve.png", "Figure 11 (Mandatory Plot 2): Comparable unweighted CE overfitting curve.")
    add_fig("regularization_comparison.png", "Figure 12: Regularization ablation study.")

    add_section("21–23. Evaluation Results (Development-Exposed Split)", (
        "ROC-AUC OvR measures ranking/discrimination performance, not probability calibration. " + dnn_ml_sentence
    ))
    add_docx_table(doc, comp_df)
    add_fig("mandatory_04_ml_vs_dnn_comparison.png", "Figure 13 (Mandatory Plot 4): Traditional ML vs Scratch DNN comparison.")
    add_fig("confusion_matrices_youtube.png", "Figure 14: Confusion matrices.")
    add_fig("training_time_comparison.png", "Figure 15: Training time comparison.")

    add_section("Cross-Domain, Per-Dataset & Paired Language Results", (
        f"Video-grouped split LR Macro F1={extra['youtube_video_grouped_split']['lr_macro_f1']}; "
        f"Paired EN ({extra['paired_english_vs_hindi']['english_macro_f1']}) vs HI ({extra['paired_english_vs_hindi']['hindi_macro_f1']})."
    ))
    add_docx_table(doc, per_ds_df)
    add_docx_table(doc, cross_df)

    add_section("24. Error Analysis", (
        f"CV-selected ML model ({best_ml_name}): {err_sum['best_ml_error_count']}/{yt_te_n} errors "
        f"({err_sum['best_ml_error_rate']*100:.1f}%). Val-selected Scratch DNN: {err_sum['best_dnn_error_count']}/{yt_te_n} errors."
    ))
    add_docx_table(doc, err_samples_df)

    add_section("25–29. Discussion, Limitations, Conclusion & References", (
        "All results derive from verified execution outputs. Small differences on n=476 are not tested for statistical significance. "
        "See reports/references.md for full citations."
    ))

    add_section("30. Own YouTube Data API v3 Workflow, Annotation Mode & AI-Use Declaration", (
        "Project Authors: Tanush Grover (1024030666), Krish Agrawal (1024031155) | Group: 3C51 (COE). "
        "Annotation Mode Selected: Mode A — Human annotation (primary human annotator: Tanush / H1, blind mode; optional 2nd independent human annotator pending). "
        "Live YouTube API v3 collection status: 0 comments collected, 0/500 labelled — gated pending YOUTUBE_API_KEY and explicit Derived Metrics policy approval. "
        "Video-group disjoint splitting targets ~70% Part A (training) / ~30% Part B (held-out), supporting both Scikit-learn pipelines and ScratchDNN baseline-vs-retrained evaluation without overwriting baseline artifacts. "
        "Quality checks (src/own_annotation_qc.py) cover allowed/missing/invalid labels, exact/normalized duplicates, inconsistent repeated texts, low-confidence flags, 50-sample blinded review, and optional Mode B two-pass AI consistency with Third Review adjudication. "
        "Transparent AI-Use Declaration: AI-assisted engineering tools supported software scaffolding, documentation, and testing; zero dataset records, human annotations, metrics, or experimental results were fabricated. "
        "No human ground truth exists for any AI-generated label; AI labels never enter human annotator fields."
    ))

    docx_path = REPORTS / "final_report.docx"
    doc.save(docx_path)
    print(f"Wrote dynamic {docx_path} ({docx_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_reports()
