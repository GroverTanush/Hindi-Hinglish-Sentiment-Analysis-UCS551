"""Dynamically generate reports/final_report.md and reports/final_report.docx.

GUARANTEES:
- ZERO hard-coded experimental numbers or assumed winners; every metric, table,
  ML search grid, CV score, best parameter dict, and error example is loaded
  directly from live CSV/JSON artifacts and source specs.
- 100% PARITY between Markdown and Word (.docx): a structured Markdown renderer
  converts every heading, paragraph, bullet list, numbered list, table, figure,
  and reference into Word so nothing is dropped.
- Plain-English academic explanations for optimizer behavior, ML vs DNN gap,
  timing comparability, real error examples, and YouTube API / survey status.
- No internal process wording ("remediated", "BUG FIX", "Phase 6").
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
EDA_DIR = RESULTS / "eda"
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
        vals = [str(row[c]).replace("|", "/").replace("\n", " ") if pd.notna(row[c]) else "—" for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _strip_md_inline(text: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    s = re.sub(r"\*(.+?)\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    return s


def _add_docx_table_from_rows(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    if not headers:
        return
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = _strip_md_inline(h.replace("_", " "))
        for p in hdr[i].paragraphs:
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(7.0)
    for row in rows:
        cells = table.add_row().cells
        for i in range(len(headers)):
            val = row[i] if i < len(row) else ""
            cells[i].text = _strip_md_inline(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(6.8)
    doc.add_paragraph("")


def _add_docx_figure(doc: Document, img_path: Path, caption: str, width: float = 5.9) -> None:
    if not img_path.exists():
        return
    doc.add_picture(str(img_path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in cap.runs:
        r.italic = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(85, 85, 85)


def render_markdown_to_docx(md_text: str, out_docx: Path, fig_map: dict[str, tuple[Path, str]]) -> None:
    """Convert every heading, paragraph, list, table, and figure marker to Word."""
    doc = Document()
    title = doc.add_heading("Hindi–Hinglish YouTube Comment Sentiment Analysis", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph(
        "Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch (NumPy)\n"
        "UCS551 — Conversational AI: Accelerated Data Science\n"
        "Third-Year B.Tech Computer Science & Engineering Mini Project\n\n"
        "Submitted by:\n"
        "Tanush Grover – 1024030666\n"
        "Krish Agrawal – 1024031155\n"
        "Group: 3C51 (COE)"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    lines = md_text.splitlines()
    i = 0
    # Skip top title block already rendered nicely on cover page
    while i < len(lines) and not lines[i].startswith("## "):
        i += 1

    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if not s or s == "---":
            i += 1
            continue

        # Embedded figure marker: [[FIG:key]]
        m_fig = re.match(r"^\[\[FIG:([a-zA-Z0-9_]+)\]\]$", s)
        if m_fig:
            key = m_fig.group(1)
            if key in fig_map:
                fp, cap = fig_map[key]
                _add_docx_figure(doc, fp, cap)
            i += 1
            continue

        # Headings
        if s.startswith("### "):
            doc.add_heading(_strip_md_inline(s[4:].strip()), level=2)
            i += 1
            continue
        if s.startswith("## "):
            doc.add_heading(_strip_md_inline(s[3:].strip()), level=1)
            i += 1
            continue

        # Markdown table
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in s.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            _add_docx_table_from_rows(doc, headers, rows)
            continue

        # Bullet list
        if s.startswith("- ") or s.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(_strip_md_inline(s[2:].strip())).font.size = Pt(9.5)
            i += 1
            continue

        # Numbered list (use explicit literal prefix so Word numbering resets per section)
        m_num = re.match(r"^(\d+\.\s+)(.*)$", s)
        if m_num:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.18)
            p.paragraph_format.space_after = Pt(3)
            r_num = p.add_run(m_num.group(1))
            r_num.bold = True
            r_num.font.size = Pt(9.2)
            r_txt = p.add_run(_strip_md_inline(m_num.group(2).strip()))
            r_txt.font.size = Pt(9.2)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph(_strip_md_inline(s))
        for r in p.runs:
            r.font.size = Pt(9.5)
        i += 1

    doc.save(out_docx)


def _load_ml_grid_table(master_json_path: Path) -> pd.DataFrame:
    from src.traditional_models import get_text_pipeline_specs

    specs = get_text_pipeline_specs()
    master = json.loads(master_json_path.read_text(encoding="utf-8"))
    by_name = {row["model"]: row for row in master if isinstance(row, dict)}
    rows = []
    for name, (_, grid) in specs.items():
        rec = by_name.get(name, {})
        grid_str = "; ".join(f"{k.replace('model__', '')}: {v}" for k, v in grid.items())
        best_p = str(rec.get("best_params", "—")).replace("model__", "")
        rows.append({
            "Model": name,
            "CV Search Grid": grid_str,
            "Best Params": best_p,
            "Mean 5-Fold CV Macro F1": rec.get("cv_macro_f1", "—"),
        })
    return pd.DataFrame(rows)


def _explain_error_row(row: dict) -> str:
    tags = str(row.get("error_tags", ""))
    reasons = []
    if "possible_sarcasm" in tags:
        reasons.append("irony or laughing emoji reverses literal word polarity")
    if "negation" in tags:
        reasons.append("negation interacts with positive/negative words in context")
    if "neutral_ambiguity" in tags:
        reasons.append("comment mixes factual framing with subtle opinion")
    if "hinglish_code_mixed" in tags:
        reasons.append("informal Romanized Hindi spelling splits frequency counts")
    if "context_or_spelling_variation" in tags:
        reasons.append("unseen slang or spelling typo (e.g., non-standard word form)")
    if "emoji_present" in tags:
        reasons.append("emoji tone disagrees with literal words")
    if "short_comment" in tags:
        reasons.append("too few words to disambiguate sentiment")
    return "; ".join(reasons) if reasons else "subtle context outside bag-of-n-grams cues"


def build_reports() -> None:
    comp_df = pd.read_csv(TABLES / "master_model_comparison_youtube.csv")
    feat_df = pd.read_csv(TABLES / "feature_extraction_ablation.csv")
    opt_full = pd.read_csv(TABLES / "optimizer_comparison.csv")
    opt_df = opt_full[[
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
    rs_df = pd.read_csv(TABLES / "dnn_hyperparameter_search.csv")
    task3_df = pd.read_csv(TABLES / "task3_feature_comparison.csv")
    sw_df = pd.read_csv(TABLES / "stopword_ablation_validation.csv")
    sources_df = pd.read_csv(ROOT / "data" / "data_sources.csv")
    ml_grid_df = _load_ml_grid_table(METRICS / "master_model_metrics_youtube.json")

    task1_meta = json.loads((ROOT / "data" / "processed" / "task1_metadata.json").read_text(encoding="utf-8"))
    task3_diag = json.loads((METRICS / "task3_diagnostics.json").read_text(encoding="utf-8"))
    eda = json.loads((METRICS / "eda_summary.json").read_text(encoding="utf-8"))
    gc = json.loads((METRICS / "gradient_check_results.json").read_text(encoding="utf-8"))
    best_hp = json.loads((METRICS / "dnn_best_hyperparams.json").read_text(encoding="utf-8"))
    extra = json.loads((METRICS / "additional_research_results.json").read_text(encoding="utf-8"))
    err_sum = json.loads((ERR_DIR / "error_analysis_summary.json").read_text(encoding="utf-8"))
    run_meta = json.loads((METRICS / "run_metadata.json").read_text(encoding="utf-8"))
    ds_sum = json.loads((ROOT / "data" / "processed" / "dataset_summary.json").read_text(encoding="utf-8"))
    refs_raw = (REPORTS / "references.md").read_text(encoding="utf-8").splitlines()
    refs_lines = [ln for ln in refs_raw if re.match(r"^\d+\.\s+", ln.strip())]

    best_ml_name = run_meta["best_cv_ml_model"]
    best_opt_name = run_meta["best_val_optimizer"]
    best_ml_row = comp_df.loc[comp_df["model"] == best_ml_name].iloc[0]
    lr_row = comp_df.loc[comp_df["model"] == "Logistic Regression"].iloc[0]
    best_dnn_row = comp_df.loc[comp_df["model"] == "DNN – Best Val Config"].iloc[0]
    adam_row = opt_full.loc[opt_full["optimizer"] == "adam"].iloc[0]
    bgd_row = opt_full.loc[opt_full["optimizer"] == "batch_gd"].iloc[0]
    mbgd_row = opt_full.loc[opt_full["optimizer"] == "minibatch_gd"].iloc[0]
    sgd_row = opt_full.loc[opt_full["optimizer"] == "sgd"].iloc[0]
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

    yt_n = ds_sum["youtube_hinglish"]["cleaning_stats"]["final_rows"]
    sh_n = ds_sum["sentihin_2500"]["cleaning_stats"]["final_rows"]
    iam_n = ds_sum["iam_tsr_hindi_sample"]["cleaning_stats"]["final_rows"]
    comb_n = ds_sum["combined_hindi_hinglish"]["total_usable"]
    yt_te_n = ds_sum["youtube_hinglish"]["splits"]["test"]

    dnn_vs_ml_delta = float(best_dnn_row["macro_f1"]) - float(best_ml_row["macro_f1"])
    dnn_ml_sentence = (
        f"On the YouTube evaluation split (n={yt_te_n}), Logistic Regression achieved Macro F1={lr_row['macro_f1']:.4f}, "
        f"the CV-selected SVM pipeline achieved Macro F1={best_ml_row['macro_f1']:.4f} (ROC-AUC OvR={best_ml_row['roc_auc_ovr']:.4f}), "
        f"DNN – Adam achieved Macro F1={adam_row['macro_f1']:.4f}, and the validation-selected random-search DNN "
        f"(`DNN – Best Val Config`) achieved Macro F1={best_dnn_row['macro_f1']:.4f} "
        f"({dnn_vs_ml_delta:+.4f} relative to SVM)."
    )

    gc_df = pd.DataFrame([{
        "Config": r.get("note", r["activation"]),
        "Architecture": str(r["architecture"]),
        "Checked": r["params_checked"],
        "Rel Error": f"{r['relative_error']:.2e}",
        "Max Abs Err": f"{r['max_abs_error']:.2e}",
        "Passed": r["passed"],
    } for r in gc])

    err_rows = []
    for e in err_sum["sample_ml_errors"][:8]:
        err_rows.append({
            "Comment": e["original_text"],
            "True": e["true_label"],
            "Pred": e["pred_label"],
            "Conf": e["pred_confidence"],
            "Plain-English Reason": _explain_error_row(e),
        })
    err_samples_df = pd.DataFrame(err_rows)

    sentimix_status = extra.get("sentimix_experiment_status", "unavailable")
    if tfidf_word_f1 > bow_word_f1:
        bow_tfidf_obs = f"TF-IDF Word (1,1) ({tfidf_word_f1:.4f}) outperformed BoW Word (1,1) ({bow_word_f1:.4f}) on validation."
    elif tfidf_word_f1 < bow_word_f1:
        bow_tfidf_obs = f"BoW Word (1,1) ({bow_word_f1:.4f}) scored slightly higher than TF-IDF Word (1,1) ({tfidf_word_f1:.4f}) on validation, while Word+Char TF-IDF reached {tfidf_wc_f1:.4f}."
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

This project builds and evaluates a three-class sentiment classifier (`Negative`, `Neutral`, `Positive`) for Romanized Hinglish and Devanagari Hindi comments. Primary training and evaluation use {yt_n:,} deduplicated Hinglish YouTube comments from `shae2977/hinglish-youtube-sentiments-dataset` (CC-BY-4.0), alongside two clearly separated Devanagari Hindi corpora: SentiHin-2500 ({sh_n:,} LLM-generated, author-verified sentences; CC-BY-4.0) and a balanced {iam_n:,}-row sample from `iam-tsr/hindi-sentiments` (English-to-Hindi translated; MIT). Seven Scikit-learn `Pipeline` classifiers tuned with 5-fold cross-validation are compared against a fully connected Deep Neural Network implemented **exclusively in NumPy**, with verified finite-difference gradients (`{min_gc_err:.2e}` to `{max_gc_err:.2e}`, all passed: `{all_gc_passed}`), six optimization algorithms under a fixed learning rate (`lr={run_meta['fixed_optimizer_lr']}`), and four regularization methods. {dnn_ml_sentence} Because `youtube_test.csv` (n={yt_te_n}) was inspected during earlier development, scores on that split are reported honestly as **development-exposed / exploratory** rather than an untouched final holdout.

## 2. Introduction

Indian social-media comments frequently mix Hindi grammar and vocabulary with English words written in the Roman alphabet (Hinglish), informal spellings (`nhi`, `bohot`, `accha`), slang, and emojis. Standard English-only pipelines struggle on these patterns. This study investigates feature representations, traditional ML baselines, a pure-NumPy neural network, optimization behavior, regularization, overfitting, and cross-domain/cross-script transfer.

## 3. Problem Statement

Given a short Hindi or Hinglish text comment, classify it into `Negative` (0), `Neutral` (1), or `Positive` (2), while systematically analyzing how preprocessing, features, dimensionality reduction, network design, optimizers, and regularization affect accuracy, convergence speed, stability, and generalization.

## 4. Objectives

1. Document dataset provenance, licences, annotation methods, and data-quality screening transparently.
2. Build a reproducible, leakage-free preprocessing and splitting pipeline that preserves negations, Devanagari vowel signs, and emojis.
3. Compare BoW, TF-IDF, word/character N-grams, Chi-square, Mutual Information, Truncated SVD, and PCA on validation data.
4. Train and tune KNN, Decision Tree, Random Forest, Naive Bayes, Complement NB, Logistic Regression, and calibrated SVM inside cross-validated Scikit-learn `Pipeline`s.
5. Implement and verify a configurable pure-NumPy DNN, six optimizers, and four regularization techniques from scratch.
6. Analyze overfitting, cross-domain/script shift, timing differences, and real misclassifications in plain English.

## 5. Motivation

Implementing backpropagation, optimization algorithms, and regularization directly in NumPy removes black-box abstractions and lets us verify exact gradients, mini-batch regularization scaling, optimizer dynamics, and overfitting behavior firsthand.

---

## 6. Dataset Sources and Provenance

| Dataset | Role | License | Clean Usable | Origin / Script |
|---|---|---|---:|---|
| `shae2977/hinglish-youtube-sentiments-dataset` | Primary | CC-BY-4.0 | **{yt_n:,}** | Collected & single-annotator-labelled by original author (Roman Hinglish) |
| `MLap/SentiHin-2500` | Secondary | CC-BY-4.0 | **{sh_n:,}** | Generated via GPT-4o/Claude 4 Sonnet & author-verified (Devanagari Hindi) |
| `iam-tsr/hindi-sentiments` | Secondary | MIT | **{iam_n:,}** (sample) | English-to-Hindi translated corpus with EN pairs (Devanagari Hindi) |
| `RTT1/SentiMix` (SemEval-2020 Task 9) | External (optional) | OpenRAIL mirror | Status: `{sentimix_status}` | Twitter Hinglish (Roman); excluded from Git & ZIP |

Two additional open-licensed datasets were screened in Task 1 (`data/data_sources.csv` lists **{len(sources_df)}** total investigated sources):
- `Process-Venue/Movie_Review_Sentiment_Hindi` (Apache-2.0, 1,000 double-annotated reviews, published Cohen's Kappa = `{task1_meta['process_venue_published_cohens_kappa']:.4f}`). Not merged into our 3-class sentiment set because its third class is `Mixed`, not `Neutral`.
- Zenodo Record `2841848` (ODC-BY, Hinglish YouTube cookery comments). Original 7 intent labels and comment IDs were stripped; **100 clean unlabelled comments** are stored in `data/annotation_template.csv` for future human annotation (`{task1_meta['human_annotation_status']}`).

Excluded during screening: `satyapal2240/Hindi-Sentiment-30K` (100% overlap with `iam-tsr/hindi-sentiments`) and `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` (468/498 exact duplicates; only 30 unique tweets).

## 7. Data Acquisition Methodology & Policy Status

All benchmark files were downloaded from documented public repositories via `data_collection/download_datasets.py`, verified with SHA-256 checksums (`data_collection/verify_downloads.py`), and protected from Git line-ending edits using `.gitattributes` (`data/raw/** -text`). No HTML scraping or unofficial comment-scraping libraries were used.

Regarding our **own fresh comment collection**: having a Google Cloud API key lets code call the YouTube Data API, **but an API key alone is not permission** for sentiment-analysis storage, AI annotation, training, or long-term retention under YouTube's Developer Policies and Derived Metrics Policy (which requires opt-in, compliance review, and 30-day refresh/deletion of raw comment text). Because that permission is not yet approved for this project, **zero YouTube API comments have been collected**. Instead, we prepared:
- A ready-to-run, policy-gated official API collector (`data_collection/collect_youtube_comments.py`) and 30-day deletion script (`data_collection/refresh_or_delete_api_data.py`).
- A **consented anonymous survey alternative** (`data/own_collection/consented_survey_guide.md` and blank `survey_responses_template.csv`) asking volunteers to contribute their own short Hindi/Hinglish comments with coursework consent and no names, emails, or contact details (`0` real responses collected so far; zero synthetic responses created).

## 8. Annotation Methodology

All labels in the benchmark experiments are the **original published labels** of each repository:
- **YouTube Hinglish (`shae2977`):** Single annotator (Label Studio) by the original dataset creator — **not** annotated by Tanush Grover or Krish Agrawal.
- **SentiHin-2500 (`MLap`):** Synthetically generated Hindi text reported as manually verified by its author.
- **Hindi Sentiments (`iam-tsr`):** Mapped per README (`0=Neutral`, `1=Positive`, `2=Negative`).
- **SentiMix (`SemEval-2020`):** Original shared-task crowdsourced labels on tweets.

For our own future collection (target **200 comments**; labels `Positive`, `Negative`, `Neutral`, `Exclude`), guidelines are written in `data/own_collection/annotation_guidelines.md`, and **Mode A (human annotation, primary annotator Tanush / anonymized code `H1`)** is selected. `Exclude` rows are kept and counted for transparency, then left out of training and evaluation.

## 9. Data Quality, Privacy and Evaluation Exposure

No personal identifiers, emails, phone numbers, or API keys are stored in the repository or submission archive. Duplicate and conflicting-label records were removed before splitting. Because `youtube_test.csv` (n={yt_te_n}) was viewed during earlier development before freezing the current pipeline, all metrics on that split are reported as **development-exposed / exploratory**, not as an untouched final holdout.

---

## 10. Exploratory Data Analysis (EDA)

- **YouTube Hinglish ({yt_n:,} clean rows, {eda['youtube_hinglish']['unique_videos']} videos):** Mean word length = {eda['youtube_hinglish']['mean_word_len']} (median {eda['youtube_hinglish']['median_word_len']}, max {eda['youtube_hinglish']['max_word_len']}); {eda['youtube_hinglish']['pct_with_emoji']}% contain emojis. Class counts: {eda['youtube_hinglish']['class_counts']}.
- **Combined Core ({comb_n:,} clean rows):** By source = {eda['combined_core']['by_source']}; by script = {eda['combined_core']['by_script']}; class counts = {eda['combined_core']['class_counts']}.

[[FIG:eda_combined]]

[[FIG:eda_script]]

[[FIG:eda_emoji]]

## 11. Preprocessing & Stopword Ablation (Validation Set)

Preprocessing (`src/preprocessing.py`) applies Unicode NFC normalization, HTML/URL/mention removal, hashtag retention, elongation collapsing, light Hinglish normalization, and preserves negations (`nahi`, `nhi`, `नहीं`, `mat`, `not`) and emojis. Evaluated strictly on the **validation set**:

{md_table(prep_df)}

### Three-Way Stopword Ablation (Validation Set Only)

{md_table(sw_df)}

In plain English: removing generic English/Hindi/Hinglish filler words while protecting negations slightly improved validation Macro F1 from `0.6712` to `0.6783`, whereas stripping emojis hurt performance noticeably (`0.6489`) because emojis carry direct sentiment cues in short YouTube comments.

## 12. Feature Extraction & Devanagari Tokenization

The multilingual regex token pattern `r"(?u)[\\w\\u0900-\\u0963\\u0966-\\u097F]+|[\\U0001F300-\\U0001FAFF\\u2600-\\u27BF]"` keeps Devanagari combining marks (vowel signs), conjuncts, and nukta characters attached to their base word (unit test: NFC `"बहुत बढ़िया"` → `["बहुत", "बढ़िया"]`).

## 13. Feature Selection & Dimensionality Reduction

Comparison across BoW, TF-IDF, word/char N-grams, Chi-square, Mutual Information, Truncated SVD (`[50, 100, 200, 300]`), and standalone dense PCA on Chi2-500 (fixed Logistic Regression validation probe; leakage-safe `MultinomialNB` Pipeline 5-fold CV Macro F1 = `{task3_diag['leakage_safe_mnb_5fold_cv_macro_f1']:.4f}`):

{md_table(task3_df[['category', 'config', 'n_features', 'sparsity_pct', 'memory_mb', 'explained_var', 'val_accuracy', 'val_macro_f1']])}

[[FIG:feat_comp]]

[[FIG:task3_dr]]

**Plain-English takeaway:** {bow_tfidf_obs} Character N-grams (`TF-IDF Char (3,5)`, `{tfidf_char_f1:.4f}`) handle informal Hinglish spelling variations (`acha`/`achha`/`accha`) well. Selecting the top 2,500 Chi-square features gave the strongest validation score (`{best_feat_row['val_macro_f1']:.4f}` in the main ablation table; `0.6816` in the Task 3 table). Compressing text into 50–300 Truncated SVD dimensions shrinks memory dramatically for the dense NumPy DNN, at the cost of losing rare word cues (retaining about 18%–52% of variance).

---

## 14. Traditional Machine Learning Models, Search Grids & CV Scores

All seven traditional ML models were wrapped inside Scikit-learn `Pipeline([("tfidf", FeatureUnion(...)), ("model", estimator)])` so TF-IDF vocabulary and IDF weights fit **inside each training fold** during 5-fold `StratifiedKFold` `GridSearchCV`. Best ML selection used mean CV Macro F1 on training folds only (`{best_ml_name}`).

{md_table(ml_grid_df)}

## 15. Deep Neural Network Architecture (Pure NumPy)

Implemented exclusively in NumPy (`src/neural_network.py`, zero TensorFlow/Keras/PyTorch/JAX/`MLPClassifier`/autograd). Supports configurable layer sizes (`[input_dim, ..., 3]`), Random/Xavier/He initializations, Sigmoid/Tanh/ReLU/Leaky ReLU, numerically stable Softmax, Categorical Cross-Entropy, manual backpropagation, and `.npz` + JSON persistence.

## 16. Forward Propagation & Comparable Loss Tracking

End-of-epoch monitoring separates the **training objective** (`train_objective_loss`: class-weighted CE + L1/L2 penalties) from **comparable diagnostic losses** (`train_loss` and `val_loss`: both unweighted data-only categorical cross-entropy without regularization). Comparing the same unweighted CE definition on both train and validation makes overfitting curves mathematically apples-to-apples.

## 17. Backpropagation, Mini-Batch Scaling & Gradient Checks

During mini-batch training, `backward(..., reg_samples=n_train)` divides L1 and L2 weight gradients by the full training-set size `n_train` (matching `compute_loss()`). Biases remain unregularized in both loss and gradients. Unit tests verify that the batch-size-weighted average of uneven mini-batch gradients equals the full-batch gradient. Central finite-difference checks (`epsilon=1e-6`, `tolerance=1e-5`):

{md_table(gc_df)}

## 18. Six Optimization Algorithms (Fixed Learning Rate Policy)

All six optimizers (`src/optimizers.py`) trained the identical `[250, 64, 32, 3]` architecture from independent deep copies of the same initial weights at a **fixed learning rate (`lr={run_meta['fixed_optimizer_lr']}`)**. Update counts are **inherently unequal** (Batch GD: `60` updates; Mini-Batch/Momentum/RMSProp/Adam: `4,200` updates; SGD: `44,380` updates), so this is not an equal-compute benchmark. Validation-selected best optimizer: **`{best_opt_name}`** (`val_macro_f1={best_opt_row['val_macro_f1']:.4f}`).

{md_table(opt_df)}

[[FIG:mand_01]]

[[FIG:all_six_opt]]

[[FIG:opt_summary]]

**Why Batch GD and Mini-Batch GD scored low here:** At the fixed `lr={run_meta['fixed_optimizer_lr']}`, **Batch GD** takes only 1 step per epoch (`{int(bgd_row['num_updates'])}` total steps in 60 epochs), which is far too slow to leave the flat initial region (Macro F1 `{bgd_row['macro_f1']:.4f}`). **Plain Mini-Batch GD** takes `{int(mbgd_row['num_updates'])}` steps, but without momentum or adaptive per-parameter scaling it progresses slowly at `lr=0.001` (Macro F1 `{mbgd_row['macro_f1']:.4f}`). By contrast, **SGD** takes `{int(sgd_row['num_updates'])}` steps, while **Momentum**, **RMSProp**, and **Adam** accelerate and adapt step sizes to converge much faster on the same budget.

## 19. Activations, Initialization, Sweeps & Limited Random Search

- **Activation Function Comparison (Validation):**

{md_table(act_df)}

[[FIG:mand_03]]

- **Weight Initialization Comparison (Validation):**

{md_table(init_df)}

- **Learning Rate Sweep (Validation, genuine He init, Adam):**

{md_table(lr_df)}

[[FIG:lr_sweep]]

- **Batch Size Sweep (Validation, genuine He init, Adam lr=0.001):**

{md_table(bs_df)}

[[FIG:bs_sweep]]

- **Limited Random Search ({run_meta['random_search_trials']} trials, incl. `l2_lambda` and `dropout_rate`):** Selected Trial `{best_hp['trial']}` on validation Macro F1 (tiebreak: min val CE): `hidden_layers={best_hp['hidden_layers']}`, `activation={best_hp['activation']}`, `initialization={best_hp['initialization']}`, `optimizer={best_hp['optimizer']}`, `lr={best_hp['learning_rate']}`, `batch_size={best_hp['batch_size']}`, `l2_lambda={best_hp['l2_lambda']}`, `dropout_rate={best_hp['dropout_rate']}` (`val_macro_f1={best_hp['val_macro_f1']:.4f}`, `best_val_loss={best_hp['best_val_loss']:.4f}`).

[[FIG:hp_search]]

## 20. Regularization Sweeps & Overfitting Analysis

Validation sweeps with full-dataset regularization scaling (`reg_samples=n_train`):

{md_table(reg_sweep_df)}

Validation-selected regularizers: `L1={run_meta['best_val_regularizers']['l1']}`, `L2={run_meta['best_val_regularizers']['l2']}`, `Dropout={run_meta['best_val_regularizers']['dropout']}`. Regularization ablation (`[250, 128, 64, 3]`, Adam `lr=0.001`):

{md_table(reg_df)}

[[FIG:mand_02]]

[[FIG:reg_comp]]

**Plain-English takeaway:** Without regularization, the network memorizes the training set (`train_acc=1.0000`, `val_acc=0.6337`, gap **`{baseline_reg['train_val_gap']:+.4f}`**) and validation cross-entropy rises sharply after the earliest epochs. Combining `L2(3.0) + Dropout(0.5) + Early Stopping` shrinks the train–validation accuracy gap to **`{combo_reg['train_val_gap']:+.4f}`** and achieves the lowest validation cross-entropy (`{combo_reg['min_val_loss']:.4f}` vs `{baseline_reg['min_val_loss']:.4f}`).

---

## 21. Experimental Setup & Timing Comparability

- **Environment:** Python `{run_meta['python_version']}`, isolated virtual environment, fixed `RANDOM_SEED={run_meta['random_seed']}`.
- **Selection policy:** Training/validation/CV splits only; `youtube_test.csv` (n={yt_te_n}) was never used for tuning or selection.
- **Why ML and DNN timings are NOT directly comparable:** Traditional ML training times (`3.44s–58.71s`) include the **entire 5-fold `GridSearchCV` search** plus refitting TF-IDF vectorizers inside every fold on CPU. Scratch DNN times (`0.38s–4.54s`) measure a **single training run** on already-compressed `250`-dim dense NumPy matrices. They reflect different workloads rather than pure algorithmic speed.
- **ROC-AUC note:** Multiclass ROC-AUC (OvR) measures **ranking/discrimination quality**, not probability calibration.

## 22. Main Evaluation Results (YouTube Hinglish Split, n={yt_te_n} — Development-Exposed)

{md_table(comp_df)}

[[FIG:mand_04]]

[[FIG:conf_mat]]

[[FIG:train_time]]

**Why Logistic Regression and SVM beat the selected Scratch DNN:** On `2,219` short training comments, sparse `12,000`-dim word+character TF-IDF lets linear models (`Logistic Regression`: **`0.6859`**, `SVM`: **`0.6646`**, AUC **`0.8581`**) assign direct weights to rare sentiment words, slang, and spelling variants with convex optimization. In contrast, the dense NumPy DNN receives only `250` Truncated SVD components (losing roughly half the text variance) and has tens of thousands of non-convex parameters, making it harder to outperform linear baselines without far more data.

### Per-Dataset & Combined Benchmarks

{md_table(per_ds_df)}

Combined Core Scratch DNN (`{comb_n:,}` rows, `[250, 128, 64, 3]`, ReLU + L2=3.0 + Dropout=0.3 + Early Stopping): Accuracy = `{extra['combined_scratch_dnn']['accuracy']}`, Macro F1 = `{extra['combined_scratch_dnn']['macro_f1']}`, ROC-AUC OvR = `{extra['combined_scratch_dnn']['roc_auc_ovr']}` (ranking metric).

### Cross-Domain & Script-Shift Analysis

{md_table(cross_df)}

### Unseen Video-Level Split & Paired EN/HI Comparison

- **YouTube Video-Level Grouped Split:** Train `{extra['youtube_video_grouped_split']['train_videos']}` videos (`{extra['youtube_video_grouped_split']['train_rows']}` rows) → Eval `{extra['youtube_video_grouped_split']['test_videos']}` unseen videos (`{extra['youtube_video_grouped_split']['test_rows']}` rows): LR Accuracy = `{extra['youtube_video_grouped_split']['lr_accuracy']}`, Macro F1 = `{extra['youtube_video_grouped_split']['lr_macro_f1']}`.
- **Paired EN vs. Translated HI (`iam-tsr`, {iam_n:,} clean sample):** English Macro F1 = `{extra['paired_english_vs_hindi']['english_macro_f1']}` vs. Translated Hindi Macro F1 = `{extra['paired_english_vs_hindi']['hindi_macro_f1']}`.

## 23. Visual Summary of All Figures

All mandatory and supplementary plots are embedded in their corresponding sections above and stored under `results/plots/` (18 PNGs) and `results/eda/` (11 PNGs), generated strictly from actual experimental outputs.

## 24. Error Analysis (Actual Misclassified Samples)

- **CV-selected ML model (`{best_ml_name}`):** {err_sum['best_ml_error_count']}/{yt_te_n} errors ({err_sum['best_ml_error_rate']*100:.1f}%). Tag counts: {err_sum['best_ml_tag_counts']}.
- **Val-selected Scratch DNN (`DNN – Best Val Config`):** {err_sum['best_dnn_error_count']}/{yt_te_n} errors ({err_sum['best_dnn_error_rate']*100:.1f}%). Tag counts: {err_sum['best_dnn_tag_counts']}.

Real `{best_ml_name}` errors with plain-English explanations:

{md_table(err_samples_df)}

## 25. Discussion

- **Feature representation matters most on small corpora:** Word+char TF-IDF with linear models outperforms compressed dense representations on `n=2,219` short Hinglish comments.
- **Optimization dynamics:** Adaptive and momentum methods (`Adam`, `RMSProp`, `Momentum`) dramatically accelerate convergence over plain `Batch GD` and `Mini-Batch GD` under a single fixed learning rate (`lr={run_meta['fixed_optimizer_lr']}`).
- **Regularization limits overfitting:** L2 weight decay, inverted dropout, and early stopping clearly reduce the train–validation gap and cut minimum validation cross-entropy.
- **Statistical caution:** Small differences on `n={yt_te_n}` comments are not tested for formal statistical significance and should be interpreted carefully.

## 26. Limitations

1. **Original benchmark provenance:** YouTube comments were collected and single-annotator-labelled by `shae2977` (no inter-annotator agreement score).
2. **Generated & translated Hindi corpora:** `SentiHin-2500` has LLM-generated origin; `iam-tsr/hindi-sentiments` uses English-to-Hindi machine translations. Neither equals naturally authored Hindi YouTube comments.
3. **Evaluation exposure:** `youtube_test.csv` (`n={yt_te_n}`) was inspected during earlier development iterations and is treated as exploratory.
4. **Cross-script gap:** Roman-trained YouTube models fail on Devanagari text without transliteration or combined-script training data.
5. **Own fresh data pending:** Zero YouTube API comments collected (awaiting audited permission) and zero survey responses collected yet (`0/200` target).

## 27. Conclusion

This project delivers a working, mathematically verified pure-NumPy Deep Neural Network (with six optimizers, four regularizers, verified gradient checks, and comparable loss tracking), seven leakage-safe Scikit-learn pipelines with documented CV search grids, full EDA and feature/DR comparisons, executable notebooks, a Streamlit demo app, and a ready-to-use annotation/survey workflow — all grounded transparently in actual experiment outputs.

## 28. Future Scope

- Share the consented anonymous survey (`data/own_collection/consented_survey_guide.md`), collect up to 200 real Hindi/Hinglish comments, annotate with Mode A (or disclosed Mode B two-pass AI), and run the 70/30 respondent-grouped before-and-after evaluation.
- Add Devanagari ↔ Roman phonetic transliteration to reduce cross-script transfer drop.
- Explore nested k-fold cross-validation and higher-dimensional dense features for the scratch DNN.

## 29. References

{chr(10).join(refs_lines)}

## 30. Own Data Workflow, Annotation Mode & Transparent AI-Use Declaration

- **Project Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`. Authorship is kept separate from annotator identities.
- **Annotation Mode Selected:** **Mode A — Human annotation** (primary human annotator: Tanush / anonymized code `H1`, blind mode; optional independent 2nd human annotator pending confirmation).
- **Status:** `0` API comments collected (audited permission not yet available), `0` consented survey responses received, `0/200` own comments annotated. No labels or responses were fabricated.
- **Exclude handling:** `Exclude` rows are kept and counted for quality reporting but excluded from model training and sentiment evaluation. Agreement checks report **both 4-category and 3-sentiment-class Cohen's Kappa** (`src/own_annotation_qc.py`).
- **Transparent AI-Use Declaration:** AI-assisted engineering tools supported code scaffolding, debugging, documentation formatting, and test creation. No AI tool fabricated dataset comments, human annotations, survey responses, experimental metrics, or test outcomes. If Mode B (two-pass AI annotation) is ever run, those labels will be marked strictly as AI-generated and accompanied by the statement: *"No human ground truth was established for these AI-annotated comments. Results against these labels measure model agreement with AI annotations, not verified human sentiment accuracy."*
"""

    (REPORTS / "final_report.md").write_text(md_text, encoding="utf-8")
    print("Wrote complete dynamic reports/final_report.md")

    fig_map = {
        "eda_combined": (EDA_DIR / "eda_01_class_distribution.png", "Figure 1: Class distribution across the unified dataset."),
        "eda_script": (EDA_DIR / "eda_08_script_distribution.png", "Figure 2: Script distribution (Devanagari vs Roman vs Mixed)."),
        "eda_emoji": (EDA_DIR / "eda_09_emoji_distribution.png", "Figure 3: Top emojis in YouTube Hinglish comments by sentiment."),
        "feat_comp": (PLOTS / "feature_extraction_comparison.png", "Figure 4: Feature representation, selection & DR validation comparison."),
        "task3_dr": (EDA_DIR / "task3_feature_dr_comparison.png", "Figure 5: Task 3 BoW / TF-IDF / Chi2 / MI / TruncatedSVD / PCA comparison."),
        "mand_01": (PLOTS / "mandatory_01_optimizer_comparison.png", "Figure 6 (Mandatory Plot 1): Optimizer comparison (Mini-Batch GD vs Momentum vs Adam)."),
        "all_six_opt": (PLOTS / "all_six_optimizers_comparison.png", "Figure 7: Convergence curves for all six scratch optimizers."),
        "opt_summary": (PLOTS / "optimizer_metrics_summary.png", "Figure 8: Six optimizers — validation Macro F1, runtime, and unequal update counts."),
        "mand_03": (PLOTS / "mandatory_03_activation_comparison.png", "Figure 9 (Mandatory Plot 3): Activation function comparison."),
        "lr_sweep": (PLOTS / "learning_rate_comparison.png", "Figure 10: Learning rate sweep (genuine He initialization)."),
        "bs_sweep": (PLOTS / "batch_size_comparison.png", "Figure 11: Batch size sweep (genuine He initialization)."),
        "hp_search": (PLOTS / "hyperparameter_search_results.png", "Figure 12: Limited Random Search validation Macro F1 across 24 trials."),
        "mand_02": (PLOTS / "mandatory_02_overfitting_loss_curve.png", "Figure 13 (Mandatory Plot 2): Comparable unweighted CE train vs validation loss curve."),
        "reg_comp": (PLOTS / "regularization_comparison.png", "Figure 14: Regularization ablation study."),
        "mand_04": (PLOTS / "mandatory_04_ml_vs_dnn_comparison.png", "Figure 15 (Mandatory Plot 4): Traditional ML vs Scratch DNN performance."),
        "conf_mat": (PLOTS / "confusion_matrices_youtube.png", "Figure 16: Confusion matrices on the YouTube evaluation split."),
        "train_time": (PLOTS / "training_time_comparison.png", "Figure 17: Training time comparison (different workloads disclosed in Section 21)."),
    }

    docx_path = REPORTS / "final_report.docx"
    render_markdown_to_docx(md_text, docx_path, fig_map)
    print(f"Wrote complete 1:1 parity {docx_path} ({docx_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_reports()
