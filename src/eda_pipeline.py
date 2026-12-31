"""Comprehensive Task 2 EDA & Data Cleaning Report pipeline.

Generates ALL 10 mandatory visualizations under results/eda/:
1. eda_01_class_distribution.png
2. eda_02_missing_values.png
3. eda_03_duplicate_statistics.png
4. eda_04_comment_length_distribution.png
5. eda_05_word_and_bigram_frequency.png
6. eda_06_sentiment_specific_words.png
7. eda_07_language_distribution.png
8. eda_08_script_distribution.png
9. eda_09_emoji_distribution.png
10. eda_10_dataset_sample_distribution.png

Plus:
- results/eda/eda_summary_table.csv
- results/eda/data_cleaning_report.json & .md
- results/tables/stopword_ablation_validation.csv (3-way: none vs Hindi-only vs language-aware)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import build_vectorizer
from src.preprocessing import (
    ALL_STOPWORDS,
    NEGATION_WORDS,
    STOPWORDS_HINDI,
    clean_text,
    extract_emojis,
    normalize_for_dedup,
)
from src.utils import CLASS_NAMES, PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR, RESULTS_DIR, TABLES_DIR, save_json

EDA_DIR = RESULTS_DIR / "eda"
PALETTE = ["#D9534F", "#F0AD4E", "#5CB85C"]
sns.set_theme(style="whitegrid", context="notebook", font_scale=0.98)

STOPWORD_SOURCE_INFO = {
    "source": "Curated project stopword lists (src/preprocessing.py v1.0) — Hindi, Hinglish, and English function words",
    "version": "1.0",
    "hindi_stopwords_count": len(STOPWORDS_HINDI),
    "all_stopwords_count_excl_negations": len(ALL_STOPWORDS),
    "negations_protected_count": len(NEGATION_WORDS),
}


def _save(fig: plt.Figure, name: str) -> Path:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    out = EDA_DIR / name
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def compute_raw_quality_stats() -> list[dict[str, Any]]:
    """Inspect untouched raw files for missing values, empty texts, and duplicates."""
    stats = []
    specs = [
        ("shae2977_hinglish_youtube", RAW_DATA_DIR / "youtube_hinglish" / "yt_hinglish_comments_dataset.csv", "comment", "sentiment"),
        ("mlap_sentihin_2500", RAW_DATA_DIR / "hindi_sentiment" / "sentihin_2500" / "train.csv", "sentence", "sentiment"),
        ("iam_tsr_hindi_sentiments_full", RAW_DATA_DIR / "hindi_sentiment" / "iam_tsr" / "indic_sentiment_data.csv", "hindi_text", "label"),
    ]
    for name, path, tcol, lcol in specs:
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8", low_memory=False)
        miss_text = int(df[tcol].isna().sum())
        miss_lbl = int(df[lcol].isna().sum())
        empty_text = int((df[tcol].fillna("").astype(str).str.strip() == "").sum())
        exact_dup = int(df.duplicated(subset=[tcol]).sum())
        if len(df) <= 10000:
            norm_k = df[tcol].fillna("").astype(str).apply(normalize_for_dedup)
            norm_dup = int(norm_k.duplicated().sum())
            conflicts = int((df.assign(_k=norm_k).groupby("_k")[lcol].nunique() > 1).sum())
        else:
            # Fast lower-case stripped check on 126k rows
            low_k = df[tcol].fillna("").astype(str).str.lower().str.strip()
            norm_dup = int(low_k.duplicated().sum())
            conflicts = int((df.assign(_k=low_k).groupby("_k")[lcol].nunique() > 1).sum())
        stats.append({
            "dataset": name,
            "raw_rows": int(len(df)),
            "missing_text": miss_text,
            "missing_label": miss_lbl,
            "empty_text": empty_text,
            "exact_duplicates": exact_dup,
            "normalized_duplicates": norm_dup,
            "conflicting_label_keys": conflicts,
        })
    return stats


def run_stopword_ablation_validation() -> pd.DataFrame:
    """3-way stopword ablation strictly on YouTube train -> val split (negations protected)."""
    splits_dir = PROCESSED_DATA_DIR / "splits"
    tr = pd.read_csv(splits_dir / "youtube_train.csv")
    va = pd.read_csv(splits_dir / "youtube_val.csv")
    y_tr, y_va = tr["label_id"].to_numpy(), va["label_id"].to_numpy()

    def apply_mode(texts: list[str], mode: str) -> list[str]:
        out = []
        for t in texts:
            s = clean_text(t, remove_stopwords=False, keep_emojis=True)
            if mode == "hindi_only":
                toks = [w for w in s.split() if (w not in STOPWORDS_HINDI) or (w in NEGATION_WORDS)]
                s = " ".join(toks)
            elif mode == "language_aware":
                toks = [w for w in s.split() if (w not in ALL_STOPWORDS) or (w in NEGATION_WORDS)]
                s = " ".join(toks)
            out.append(s)
        return out

    rows = []
    for mode, label in (
        ("none", "No stopword removal (negations kept)"),
        ("hindi_only", "Hindi-only stopwords (negations kept)"),
        ("language_aware", "Language-aware HI+Hinglish+EN (negations kept)"),
    ):
        tr_t = apply_mode(tr["original_text"].astype(str).tolist(), mode)
        va_t = apply_mode(va["original_text"].astype(str).tolist(), mode)
        vec = build_vectorizer("tfidf_word_char", max_features=12000, min_df=2)
        Xtr, Xva = vec.fit_transform(tr_t), vec.transform(va_t)
        clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        clf.fit(Xtr, y_tr)
        p = clf.predict(Xva)
        rows.append({
            "stopword_mode": label,
            "vocab_features": int(Xtr.shape[1]),
            "val_accuracy": round(float(np.mean(p == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, p, average="macro")), 4),
            "val_weighted_f1": round(float(f1_score(y_va, p, average="weighted")), 4),
        })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "stopword_ablation_validation.csv", index=False)
    return df


def run_eda_suite() -> dict[str, Any]:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    unified = pd.read_csv(PROCESSED_DATA_DIR / "unified_hindi_hinglish_dataset.csv")
    yt = pd.read_csv(PROCESSED_DATA_DIR / "youtube_hinglish_clean.csv")
    ds_sum = json.loads((PROCESSED_DATA_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    raw_stats = compute_raw_quality_stats()

    # 1. Class distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    yt_c = yt["sentiment"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    b1 = axes[0].bar(CLASS_NAMES, yt_c.values, color=PALETTE)
    axes[0].bar_label(b1, fmt="%d", padding=2)
    axes[0].set_title(f"Primary YouTube Hinglish (n={len(yt):,})", fontweight="bold")
    axes[0].set_ylabel("Samples")

    ct = pd.crosstab(unified["dataset_name"], unified["sentiment_label"])[CLASS_NAMES]
    ct.plot(kind="bar", ax=axes[1], color=PALETTE, width=0.72)
    axes[1].set_title(f"All Core Datasets (n={len(unified):,})", fontweight="bold")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=18, ha="right")
    axes[1].set_ylabel("Samples")
    _save(fig, "eda_01_class_distribution.png")

    # 2. Missing-value analysis
    raw_df = pd.DataFrame(raw_stats)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    miss_cols = raw_df.set_index("dataset")[["missing_text", "missing_label", "empty_text"]]
    miss_cols.plot(kind="bar", ax=ax, color=["#E74C3C", "#F39C12", "#8E44AD"])
    ax.set_title("Missing & Empty Value Audit (Untouched Raw Datasets)", fontweight="bold")
    ax.set_ylabel("Row Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", fontsize=8, padding=2)
    _save(fig, "eda_02_missing_values.png")

    # 3. Duplicate statistics
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    dup_plot = raw_df.set_index("dataset")[["exact_duplicates", "normalized_duplicates", "conflicting_label_keys"]]
    dup_plot.plot(kind="bar", ax=ax, color=["#3498DB", "#E67E22", "#C0392B"])
    ax.set_title("Duplicate & Conflicting-Label Statistics (Raw Datasets)", fontweight="bold")
    ax.set_ylabel("Count (log scale + 1 if skewed)")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", fontsize=8, padding=2)
    _save(fig, "eda_03_duplicate_statistics.png")

    # 4. Comment length distribution (characters & tokens)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    char_lens = unified["text_raw"].astype(str).str.len().clip(upper=300)
    tok_lens = unified["text_normalized"].fillna("").astype(str).apply(lambda s: len(s.split())).clip(upper=60)
    for cls, col in zip(CLASS_NAMES, PALETTE):
        m = unified["sentiment_label"] == cls
        axes[0].hist(char_lens[m], bins=30, alpha=0.45, color=col, label=cls, density=True)
        axes[1].hist(tok_lens[m], bins=30, alpha=0.45, color=col, label=cls, density=True)
    axes[0].set_title("Character Length (capped at 300)", fontweight="bold")
    axes[0].set_xlabel("Characters"); axes[0].set_ylabel("Density"); axes[0].legend()
    axes[1].set_title("Token Length (capped at 60)", fontweight="bold")
    axes[1].set_xlabel("Tokens"); axes[1].set_ylabel("Density"); axes[1].legend()
    _save(fig, "eda_04_comment_length_distribution.png")

    # 5. Overall word & bigram frequency (YouTube Hinglish)
    unigrams: Counter[str] = Counter()
    bigrams: Counter[str] = Counter()
    for t in yt["cleaned_text"].fillna("").astype(str):
        toks = [w for w in t.split() if len(w) > 1]
        unigrams.update(toks)
        bigrams.update([" ".join(toks[i : i + 2]) for i in range(len(toks) - 1)])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    u_items = unigrams.most_common(15)[::-1]
    b_items = bigrams.most_common(15)[::-1]
    axes[0].barh([x[0] for x in u_items], [x[1] for x in u_items], color="#2980B9")
    axes[0].set_title("Top 15 Words (YouTube Hinglish)", fontweight="bold")
    axes[1].barh([x[0] for x in b_items], [x[1] for x in b_items], color="#16A085")
    axes[1].set_title("Top 15 Bigrams (YouTube Hinglish)", fontweight="bold")
    _save(fig, "eda_05_word_and_bigram_frequency.png")

    # 6. Sentiment-specific word frequency
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    for ax, cls, col in zip(axes, CLASS_NAMES, PALETTE):
        cnt = Counter(w for t in yt.loc[yt["sentiment"] == cls, "cleaned_text"].fillna("").astype(str) for w in t.split() if len(w) > 2)
        items = cnt.most_common(12)[::-1]
        ax.barh([x[0] for x in items], [x[1] for x in items], color=col)
        ax.set_title(f"{cls} — Top 12 Words", fontweight="bold")
    _save(fig, "eda_06_sentiment_specific_words.png")

    # 7. Language distribution
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    lc = unified["language"].value_counts()
    bars = ax.bar(lc.index, lc.values, color=sns.color_palette("Set2", len(lc)))
    ax.bar_label(bars, fmt="%d", padding=2)
    ax.set_title("Language Distribution Across Unified Core Dataset", fontweight="bold")
    ax.set_ylabel("Samples")
    ax.set_xticks(range(len(lc)))
    ax.set_xticklabels(lc.index, rotation=12, ha="right")
    _save(fig, "eda_07_language_distribution.png")

    # 8. Script distribution
    fig, ax = plt.subplots(figsize=(8, 4.3))
    sc = unified["script_type"].value_counts()
    bars = ax.bar(sc.index, sc.values, color=["#3498DB", "#9B59B6", "#1ABC9C"][: len(sc)])
    ax.bar_label(bars, fmt="%d", padding=2)
    ax.set_title("Script Distribution (Devanagari vs Roman vs Mixed)", fontweight="bold")
    ax.set_ylabel("Samples")
    _save(fig, "eda_08_script_distribution.png")

    # 9. Emoji distribution (overall + per-class stacked)
    em_all: Counter[str] = Counter()
    for t in yt["original_text"].astype(str):
        em_all.update(extract_emojis(t))
    top_em = [e for e, _ in em_all.most_common(12)]
    em_rows = []
    for e in top_em:
        r = {"emoji": e}
        for cls in CLASS_NAMES:
            r[cls] = sum(extract_emojis(t).count(e) for t in yt.loc[yt["sentiment"] == cls, "original_text"].astype(str))
        em_rows.append(r)
    em_df = pd.DataFrame(em_rows).set_index("emoji")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    em_df.plot(kind="bar", stacked=True, color=PALETTE, ax=ax)
    ax.set_title("Top 12 Emojis in YouTube Hinglish Comments (by Sentiment)", fontweight="bold")
    ax.set_ylabel("Occurrences")
    ax.set_xticks(range(len(em_df.index)))
    ax.set_xticklabels([f"U+{ord(e[0]):X}" for e in em_df.index], rotation=25, ha="right")
    _save(fig, "eda_09_emoji_distribution.png")

    # 10. Dataset-wise sample distribution
    fig, ax = plt.subplots(figsize=(9, 4.3))
    dc = unified["dataset_name"].value_counts()
    bars = ax.bar(dc.index, dc.values, color=sns.color_palette("viridis", len(dc)))
    ax.bar_label(bars, fmt="%d", padding=2)
    ax.set_title("Dataset-Wise Clean Sample Distribution (Unified Core)", fontweight="bold")
    ax.set_ylabel("Usable Clean Samples")
    ax.set_xticks(range(len(dc)))
    ax.set_xticklabels(dc.index, rotation=15, ha="right")
    _save(fig, "eda_10_dataset_sample_distribution.png")

    # Summary table
    summary_rows = []
    for ds_name, grp in unified.groupby("dataset_name"):
        c_len = grp["text_raw"].astype(str).str.len()
        t_len = grp["text_normalized"].fillna("").astype(str).apply(lambda s: len(s.split()))
        summary_rows.append({
            "dataset_name": ds_name,
            "clean_rows": int(len(grp)),
            "neg": int((grp["sentiment_label"] == "Negative").sum()),
            "neu": int((grp["sentiment_label"] == "Neutral").sum()),
            "pos": int((grp["sentiment_label"] == "Positive").sum()),
            "mean_chars": round(float(c_len.mean()), 2),
            "median_chars": round(float(c_len.median()), 2),
            "mean_tokens": round(float(t_len.mean()), 2),
            "median_tokens": round(float(t_len.median()), 2),
            "pct_with_emoji": round(float(100.0 * grp["text_raw"].astype(str).apply(lambda x: len(extract_emojis(x)) > 0).mean()), 2),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(EDA_DIR / "eda_summary_table.csv", index=False)

    # Stopword 3-way validation ablation
    sw_df = run_stopword_ablation_validation()

    # Data cleaning report
    cleaning_report = {
        "raw_audit": raw_stats,
        "cleaning_decisions": {
            "missing_and_empty": "Rows with null/empty raw or cleaned text dropped from processed copies; raw files untouched.",
            "duplicates": "Exact & normalized duplicate keys removed; conflicting labels on identical normalized keys dropped before splitting.",
            "cross_dataset_duplicates_removed": int(ds_sum["combined_hindi_hinglish"]["cross_dataset_duplicates_removed"]),
            "youtube_duplicates_removed": int(ds_sum["youtube_hinglish"]["cleaning_stats"]["duplicates_removed"]),
            "sentihin_duplicates_removed": int(ds_sum["sentihin_2500"]["cleaning_stats"]["duplicates_removed"]),
            "iam_tsr_sample_duplicates_removed": int(ds_sum["iam_tsr_hindi_sample"]["cleaning_stats"]["duplicates_removed"]),
        },
        "stopword_provenance": STOPWORD_SOURCE_INFO,
        "stopword_ablation_validation": sw_df.to_dict(orient="records"),
        "top_10_emojis_youtube": em_all.most_common(10),
        "plots_generated": sorted(p.name for p in EDA_DIR.glob("eda_*.png")),
    }
    save_json(cleaning_report, EDA_DIR / "data_cleaning_report.json")

    md_lines = [
        "# Task 2 — Data Cleaning & EDA Report",
        "",
        "## Raw Data Quality Audit",
        "",
        "| Dataset | Raw Rows | Missing Text | Missing Label | Empty Text | Exact Dups | Norm Dups | Conflicting Keys |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in raw_stats:
        md_lines.append(
            f"| `{r['dataset']}` | {r['raw_rows']:,} | {r['missing_text']} | {r['missing_label']} | "
            f"{r['empty_text']} | {r['exact_duplicates']:,} | {r['normalized_duplicates']:,} | {r['conflicting_label_keys']:,} |"
        )
    md_lines += [
        "",
        "## Cleaning Decisions",
        f"- Cross-dataset duplicates removed in unified core: **{cleaning_report['cleaning_decisions']['cross_dataset_duplicates_removed']}**",
        f"- YouTube Hinglish duplicates removed (incl. 1 conflicting key): **{cleaning_report['cleaning_decisions']['youtube_duplicates_removed']}**",
        f"- SentiHin-2500 duplicates removed (incl. 2 conflicting keys): **{cleaning_report['cleaning_decisions']['sentihin_duplicates_removed']}**",
        f"- `iam-tsr` 3k sample duplicates removed: **{cleaning_report['cleaning_decisions']['iam_tsr_sample_duplicates_removed']}**",
        "- All raw datasets under `data/raw/` remain untouched.",
        "",
        "## 3-Way Stopword Ablation (Validation Set Only)",
        f"- Source: {STOPWORD_SOURCE_INFO['source']} (protected negations: {STOPWORD_SOURCE_INFO['negations_protected_count']})",
        "",
        "| Mode | Features | Val Acc | Val Macro F1 | Val Weighted F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in sw_df.iterrows():
        md_lines.append(f"| {r['stopword_mode']} | {r['vocab_features']} | {r['val_accuracy']:.4f} | {r['val_macro_f1']:.4f} | {r['val_weighted_f1']:.4f} |")
    md_lines += ["", "## 10 Mandatory EDA Plots Generated (`results/eda/`)", ""]
    for p in cleaning_report["plots_generated"]:
        md_lines.append(f"- `{p}`")
    (EDA_DIR / "data_cleaning_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Generated {len(cleaning_report['plots_generated'])} EDA plots + summary + cleaning report in results/eda")
    print("\n3-Way Stopword Ablation (VALIDATION split):")
    print(sw_df.to_string(index=False))
    return cleaning_report


if __name__ == "__main__":
    run_eda_suite()
