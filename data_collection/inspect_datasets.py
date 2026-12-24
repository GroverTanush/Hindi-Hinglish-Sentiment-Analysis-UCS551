"""Inspect schemas, row counts, class distributions, duplicates, and scripts of raw datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import detect_script, normalize_for_dedup


def parse_sentimix_conll(path: Path) -> pd.DataFrame:
    """Parse SemEval-2020 Task 9 SentiMix CoNLL-format file into (uid, text, sentiment)."""
    rows = []
    uid, sentiment, tokens = None, None, []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if uid is not None and tokens:
                    rows.append({"uid": uid, "text": " ".join(tokens), "sentiment": sentiment})
                uid, sentiment, tokens = None, None, []
                continue
            if line.startswith("meta"):
                parts = line.split("\t")
                if len(parts) >= 2:
                    uid = parts[1].strip()
                if len(parts) >= 3:
                    sentiment = parts[2].strip().capitalize()
            else:
                parts = line.split("\t")
                if parts:
                    tokens.append(parts[0])
        if uid is not None and tokens:
            rows.append({"uid": uid, "text": " ".join(tokens), "sentiment": sentiment})
    return pd.DataFrame(rows)


def inspect_csv(path: Path, name: str, text_col_guess: list[str], label_col_guess: list[str]) -> dict:
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    text_col = next((c for c in text_col_guess if c in df.columns), df.columns[0])
    label_col = next((c for c in label_col_guess if c in df.columns), df.columns[-1])

    missing = df.isna().sum().to_dict()
    dup_exact = int(df.duplicated(subset=[text_col]).sum())
    norm_keys = df[text_col].astype(str).apply(normalize_for_dedup)
    dup_norm = int(norm_keys.duplicated().sum())
    scripts = df[text_col].astype(str).head(5000).apply(detect_script).value_counts().to_dict()
    label_dist = df[label_col].astype(str).value_counts(dropna=False).to_dict()
    samples = df[[text_col, label_col]].head(5).to_dict(orient="records")

    summary = {
        "name": name,
        "file": str(path.relative_to(PROJECT_ROOT)),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "text_col_candidate": text_col,
        "label_col_candidate": label_col,
        "missing_values": {k: int(v) for k, v in missing.items()},
        "exact_text_duplicates": dup_exact,
        "normalized_text_duplicates": dup_norm,
        "label_distribution": {str(k): int(v) for k, v in label_dist.items()},
        "script_sample_distribution": {str(k): int(v) for k, v in scripts.items()},
        "sample_rows": samples,
    }
    print(f"\n--- {name} ({summary['rows']:,} rows) ---")
    print(f"  Columns: {summary['columns']}")
    print(f"  Missing: {summary['missing_values']}")
    print(f"  Exact dupes: {dup_exact:,} | Norm dupes: {dup_norm:,}")
    print(f"  Labels: {summary['label_distribution']}")
    print(f"  Scripts (up to 5k): {summary['script_sample_distribution']}")
    for s in samples[:3]:
        print(f"    Sample: {str(s[text_col])[:90]}  ==>  {s[label_col]}")
    return summary


def main() -> int:
    report = {}
    raw = PROJECT_ROOT / "data" / "raw"

    # 1. Hinglish YouTube Comments
    p1 = raw / "youtube_hinglish" / "yt_hinglish_comments_dataset.csv"
    if p1.exists():
        report["shae2977_hinglish_youtube"] = inspect_csv(
            p1,
            "Hinglish YouTube Comments (shae2977)",
            ["comment", "text", "Comment", "Text"],
            ["sentiment", "label", "Sentiment", "Label"],
        )

    # 2. SentiHin-2500
    p2 = raw / "hindi_sentiment" / "sentihin_2500" / "train.csv"
    if p2.exists():
        report["mlap_sentihin_2500"] = inspect_csv(
            p2,
            "SentiHin-2500 (MLap)",
            ["text", "sentence", "hindi", "comment", "Text"],
            ["label", "sentiment", "Sentiment", "Label"],
        )

    # 3. iam-tsr/hindi-sentiments
    p3 = raw / "hindi_sentiment" / "iam_tsr" / "indic_sentiment_data.csv"
    if p3.exists():
        report["iam_tsr_hindi_sentiments"] = inspect_csv(
            p3,
            "Hindi Sentiments (iam-tsr)",
            ["hindi_text", "hindi", "text", "INDIC REVIEW", "Text"],
            ["label", "sentiment", "Label", "Sentiment"],
        )

    # 4. SentiMix 2020 (CoNLL)
    sm_dir = raw / "additional_sources" / "sentimix_2020"
    sm_train = sm_dir / "train_14k_split_conll.txt"
    sm_dev = sm_dir / "dev_3k_split_conll.txt"
    sm_test = sm_dir / "Hindi_test_unalbelled_conll_updated.txt"
    sm_test_lbl = sm_dir / "test_labels_hinglish.txt"
    if sm_dev.exists():
        df_dev = parse_sentimix_conll(sm_dev)
        df_tr = parse_sentimix_conll(sm_train) if sm_train.exists() else pd.DataFrame()
        df_te = pd.DataFrame()
        if sm_test.exists() and sm_test_lbl.exists():
            te_x = parse_sentimix_conll(sm_test)
            te_y = pd.read_csv(sm_test_lbl)
            # Match uid columns robustly
            te_y.columns = [c.strip().lower() for c in te_y.columns]
            if "uid" in te_y.columns and "sentiment" in te_y.columns:
                te_y["uid"] = te_y["uid"].astype(str).str.strip()
                te_x["uid"] = te_x["uid"].astype(str).str.strip()
                df_te = te_x.drop(columns=["sentiment"]).merge(te_y[["uid", "sentiment"]], on="uid", how="inner")
                df_te["sentiment"] = df_te["sentiment"].astype(str).str.strip().str.capitalize()
        sm_info = {
            "train_rows": int(len(df_tr)),
            "train_labels": df_tr["sentiment"].value_counts().to_dict() if len(df_tr) else {},
            "dev_rows": int(len(df_dev)),
            "dev_labels": df_dev["sentiment"].value_counts().to_dict() if len(df_dev) else {},
            "test_rows": int(len(df_te)),
            "test_labels": df_te["sentiment"].value_counts().to_dict() if len(df_te) else {},
            "sample_dev": df_dev.head(3).to_dict(orient="records"),
        }
        report["semeval2020_sentimix_hinglish"] = sm_info
        print(f"\n--- SemEval-2020 Task 9 SentiMix Hinglish (RTT1/SentiMix) ---")
        print(f"  Train: {sm_info['train_rows']:,} {sm_info['train_labels']}")
        print(f"  Dev:   {sm_info['dev_rows']:,} {sm_info['dev_labels']}")
        print(f"  Test:  {sm_info['test_rows']:,} {sm_info['test_labels']}")
        for s in sm_info["sample_dev"][:3]:
            print(f"    Sample: {s['text'][:90]}  ==>  {s['sentiment']}")

    # 5. Abhishek tweets
    p5 = raw / "additional_sources" / "abhishek_tweets" / "hindi_english_code_mixed_tweets_sentiment.csv"
    if p5.exists():
        report["abhishek_hinglish_tweets"] = inspect_csv(
            p5,
            "Hindi-English Code-Mixed Tweets (Abhishek4896)",
            ["text", "tweet", "comment", "Text"],
            ["sentiment", "label", "Sentiment", "Label"],
        )

    # 6. satyapal2240/Hindi-Sentiment-30K
    s30_dir = raw / "additional_sources" / "hindi_sentiment_30k"
    s30_tr = s30_dir / "hindi_sentiment_train.csv"
    if s30_tr.exists():
        report["satyapal_hindi_sentiment_30k_train"] = inspect_csv(
            s30_tr,
            "Hindi-Sentiment-30K train (satyapal2240)",
            ["text", "sentence", "hindi", "Text"],
            ["label", "sentiment", "Label", "Sentiment"],
        )

    out_path = PROJECT_ROOT / "data_collection" / "raw_inspection_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved inspection report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
