"""Dataset loaders, harmonization, processed dataset builder, and leakage-free splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .preprocessing import preprocess_dataframe
from .utils import (
    EXTERNAL_TEST_DIR,
    LABEL_TO_ID,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    save_json,
)


def parse_sentimix_conll(path: Path) -> pd.DataFrame:
    """Parse SemEval-2020 Task 9 SentiMix CoNLL file into (uid, original_text, sentiment)."""
    rows: list[dict[str, Any]] = []
    uid, sentiment, tokens = None, None, []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if uid is not None and tokens:
                    rows.append({"uid": uid, "original_text": " ".join(tokens), "sentiment": sentiment})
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
            rows.append({"uid": uid, "original_text": " ".join(tokens), "sentiment": sentiment})
    return pd.DataFrame(rows)


def load_youtube_hinglish_raw() -> pd.DataFrame:
    path = RAW_DATA_DIR / "youtube_hinglish" / "yt_hinglish_comments_dataset.csv"
    df = pd.read_csv(path, encoding="utf-8")
    out = pd.DataFrame(
        {
            "original_text": df["comment"].astype(str),
            "sentiment": df["sentiment"].astype(str).str.strip().str.capitalize(),
            "label_original": df["sentiment"].astype(str),
            "video_id": df["video_id"].astype(str),
            "likes": df["likes"],
            "source_dataset": "shae2977_hinglish_youtube",
            "origin_type": "real_youtube_hinglish",
        }
    )
    return out


def load_sentihin_2500_raw() -> pd.DataFrame:
    path = RAW_DATA_DIR / "hindi_sentiment" / "sentihin_2500" / "train.csv"
    df = pd.read_csv(path, encoding="utf-8")
    out = pd.DataFrame(
        {
            "original_text": df["sentence"].astype(str),
            "sentiment": df["sentiment"].astype(str).str.strip().str.capitalize(),
            "label_original": df["sentiment"].astype(str),
            "video_id": "sentihin_na",
            "likes": np.nan,
            "source_dataset": "mlap_sentihin_2500",
            "origin_type": "llm_generated_verified_hindi",
        }
    )
    return out


def load_iam_tsr_hindi_raw(sample_per_class: int = 1000, seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, int]:
    """Load iam-tsr/hindi-sentiments, map labels per official card, sample balanced clean Hindi subset."""
    path = RAW_DATA_DIR / "hindi_sentiment" / "iam_tsr" / "indic_sentiment_data.csv"
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    total_raw = len(df)
    # README documented mapping: {'Neutral': 0, 'Positive': 1, 'Negative': 2}
    label_map = {0: "Neutral", 1: "Positive", 2: "Negative"}
    df = df.dropna(subset=["hindi_text", "label"]).copy()
    df["sentiment"] = df["label"].map(label_map)
    df = df.dropna(subset=["sentiment"]).copy()

    # Keep reasonable comment-like length (3 to 45 words) in Devanagari script to avoid essay/empty noise
    hi_str = df["hindi_text"].astype(str)
    word_counts = hi_str.str.split().str.len()
    has_dev = hi_str.str.contains("[\u0900-\u097F]", regex=True)
    # Exclude obvious URL-only or ultra-long translated essays
    filt = (word_counts >= 3) & (word_counts <= 45) & has_dev
    df = df[filt].copy()
    df = df.drop_duplicates(subset=["hindi_text"], keep="first").copy()

    sampled_parts = []
    for cls in ["Negative", "Neutral", "Positive"]:
        sub = df[df["sentiment"] == cls]
        n = min(sample_per_class, len(sub))
        sampled_parts.append(sub.sample(n=n, random_state=seed))
    sampled = pd.concat(sampled_parts, ignore_index=True)

    out = pd.DataFrame(
        {
            "original_text": sampled["hindi_text"].astype(str),
            "eng_text": sampled["eng_text"].astype(str),
            "sentiment": sampled["sentiment"].astype(str),
            "label_original": sampled["label"].astype(str),
            "video_id": "iam_tsr_na",
            "likes": np.nan,
            "source_dataset": "iam_tsr_hindi_sentiments",
            "origin_type": "translated_hindi",
        }
    )
    return out, total_raw


def load_sentimix_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sm_dir = RAW_DATA_DIR / "additional_sources" / "sentimix_2020"
    tr = parse_sentimix_conll(sm_dir / "train_14k_split_conll.txt")
    dv = parse_sentimix_conll(sm_dir / "dev_3k_split_conll.txt")
    te_x = parse_sentimix_conll(sm_dir / "Hindi_test_unalbelled_conll_updated.txt")
    te_y = pd.read_csv(sm_dir / "test_labels_hinglish.txt")
    te_y.columns = [c.strip().lower() for c in te_y.columns]
    te_y["uid"] = te_y["uid"].astype(str).str.strip()
    te_x["uid"] = te_x["uid"].astype(str).str.strip()
    te = te_x.drop(columns=["sentiment"]).merge(te_y[["uid", "sentiment"]], on="uid", how="inner")
    te["sentiment"] = te["sentiment"].astype(str).str.strip().str.capitalize()

    for d in (tr, dv, te):
        d["source_dataset"] = "semeval2020_sentimix_hinglish"
        d["origin_type"] = "semeval2020_twitter_hinglish"
        d["label_original"] = d["sentiment"]
        d["video_id"] = d["uid"].astype(str)
    return tr, dv, te


def stratified_split_70_15_15(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    label_col: str = "sentiment",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split with fixed seed and leak check on dedup_key."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df[label_col],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df[label_col],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Assert zero duplicate text leakage across splits
    if "dedup_key" in df.columns:
        tr_k = set(train_df["dedup_key"])
        va_k = set(val_df["dedup_key"])
        te_k = set(test_df["dedup_key"])
        assert tr_k.isdisjoint(va_k), "Leakage detected between train and val!"
        assert tr_k.isdisjoint(te_k), "Leakage detected between train and test!"
        assert va_k.isdisjoint(te_k), "Leakage detected between val and test!"

    return train_df, val_df, test_df


def grouped_video_split(
    df: pd.DataFrame,
    group_col: str = "video_id",
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ensuring no video_id appears in more than one split (strict video-level isolation)."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, temp_idx = next(gss1.split(df, df["sentiment"], groups=df[group_col]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_idx, te_idx = next(gss2.split(temp_df, temp_df["sentiment"], groups=temp_df[group_col]))
    val_df = temp_df.iloc[va_idx].reset_index(drop=True)
    test_df = temp_df.iloc[te_idx].reset_index(drop=True)

    assert set(train_df[group_col]).isdisjoint(set(val_df[group_col]))
    assert set(train_df[group_col]).isdisjoint(set(test_df[group_col]))
    assert set(val_df[group_col]).isdisjoint(set(test_df[group_col]))
    return train_df, val_df, test_df


def add_label_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["label_id"] = out["sentiment"].map(LABEL_TO_ID).astype(int)
    return out


def build_all_processed_datasets(seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Clean, deduplicate, harmonize, and split all acquired datasets."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    splits_dir = PROCESSED_DATA_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}

    # 1. Primary: Hinglish YouTube Comments (shae2977)
    yt_raw = load_youtube_hinglish_raw()
    yt_clean, yt_stats = preprocess_dataframe(yt_raw, drop_duplicates=True, keep_emojis=True)
    yt_clean = add_label_id(yt_clean)
    yt_clean.to_csv(PROCESSED_DATA_DIR / "youtube_hinglish_clean.csv", index=False, encoding="utf-8")

    yt_tr, yt_va, yt_te = stratified_split_70_15_15(yt_clean, seed=seed)
    yt_tr.to_csv(splits_dir / "youtube_train.csv", index=False, encoding="utf-8")
    yt_va.to_csv(splits_dir / "youtube_val.csv", index=False, encoding="utf-8")
    yt_te.to_csv(splits_dir / "youtube_test.csv", index=False, encoding="utf-8")

    # Video-level grouped split for strict unseen-video generalization check
    yt_gtr, yt_gva, yt_gte = grouped_video_split(yt_clean, group_col="video_id", seed=seed)
    yt_gtr.to_csv(splits_dir / "youtube_group_train.csv", index=False, encoding="utf-8")
    yt_gva.to_csv(splits_dir / "youtube_group_val.csv", index=False, encoding="utf-8")
    yt_gte.to_csv(splits_dir / "youtube_group_test.csv", index=False, encoding="utf-8")

    summary["youtube_hinglish"] = {
        "cleaning_stats": yt_stats,
        "class_distribution": yt_clean["sentiment"].value_counts().to_dict(),
        "splits": {"train": len(yt_tr), "val": len(yt_va), "test": len(yt_te)},
        "group_splits": {
            "train": len(yt_gtr), "train_videos": int(yt_gtr["video_id"].nunique()),
            "val": len(yt_gva), "val_videos": int(yt_gva["video_id"].nunique()),
            "test": len(yt_gte), "test_videos": int(yt_gte["video_id"].nunique()),
        },
    }

    # 2. SentiHin-2500 (Devanagari Hindi, LLM-generated + manually verified)
    sh_raw = load_sentihin_2500_raw()
    sh_clean, sh_stats = preprocess_dataframe(sh_raw, drop_duplicates=True, keep_emojis=True)
    sh_clean = add_label_id(sh_clean)
    sh_clean.to_csv(PROCESSED_DATA_DIR / "sentihin_2500_clean.csv", index=False, encoding="utf-8")
    sh_tr, sh_va, sh_te = stratified_split_70_15_15(sh_clean, seed=seed)
    sh_tr.to_csv(splits_dir / "sentihin_train.csv", index=False, encoding="utf-8")
    sh_va.to_csv(splits_dir / "sentihin_val.csv", index=False, encoding="utf-8")
    sh_te.to_csv(splits_dir / "sentihin_test.csv", index=False, encoding="utf-8")

    summary["sentihin_2500"] = {
        "cleaning_stats": sh_stats,
        "class_distribution": sh_clean["sentiment"].value_counts().to_dict(),
        "splits": {"train": len(sh_tr), "val": len(sh_va), "test": len(sh_te)},
    }

    # 3. iam-tsr Hindi Sentiments (clean stratified 3,000-row sample, translated-origin)
    iam_sample_raw, iam_total_raw = load_iam_tsr_hindi_raw(sample_per_class=1000, seed=seed)
    iam_clean, iam_stats = preprocess_dataframe(iam_sample_raw, drop_duplicates=True, keep_emojis=True)
    iam_clean = add_label_id(iam_clean)
    iam_clean.to_csv(PROCESSED_DATA_DIR / "iam_tsr_hindi_sample_clean.csv", index=False, encoding="utf-8")
    iam_tr, iam_va, iam_te = stratified_split_70_15_15(iam_clean, seed=seed)
    iam_tr.to_csv(splits_dir / "iam_tsr_train.csv", index=False, encoding="utf-8")
    iam_va.to_csv(splits_dir / "iam_tsr_val.csv", index=False, encoding="utf-8")
    iam_te.to_csv(splits_dir / "iam_tsr_test.csv", index=False, encoding="utf-8")

    summary["iam_tsr_hindi_sample"] = {
        "full_raw_rows": iam_total_raw,
        "cleaning_stats": iam_stats,
        "class_distribution": iam_clean["sentiment"].value_counts().to_dict(),
        "splits": {"train": len(iam_tr), "val": len(iam_va), "test": len(iam_te)},
    }

    # 4. Combined Hindi + Hinglish Core Dataset (union of the 3 clean, deduplicated datasets)
    keep_cols = [
        "original_text", "cleaned_text", "dedup_key", "sentiment", "label_id",
        "label_original", "source_dataset", "origin_type", "video_id",
        "script", "char_len", "word_len", "emoji_count",
    ]
    combined = pd.concat(
        [yt_clean[keep_cols], sh_clean[keep_cols], iam_clean[keep_cols]],
        ignore_index=True,
    )
    # Remove any cross-dataset duplicates on dedup_key (preserving priority order: YouTube > SentiHin > iam-tsr)
    before_xdup = len(combined)
    combined = combined.drop_duplicates(subset=["dedup_key"], keep="first").reset_index(drop=True)
    xdup_removed = before_xdup - len(combined)
    combined.to_csv(PROCESSED_DATA_DIR / "combined_hindi_hinglish_clean.csv", index=False, encoding="utf-8")

    # Preserve per-source stratification when splitting combined dataset
    comb_strat_key = combined["source_dataset"] + "__" + combined["sentiment"]
    c_tr_idx, c_tmp_idx = train_test_split(
        combined.index, test_size=0.30, random_state=seed, stratify=comb_strat_key
    )
    tmp_strat = comb_strat_key.loc[c_tmp_idx]
    c_va_idx, c_te_idx = train_test_split(
        c_tmp_idx, test_size=0.50, random_state=seed, stratify=tmp_strat
    )
    c_tr = combined.loc[c_tr_idx].reset_index(drop=True)
    c_va = combined.loc[c_va_idx].reset_index(drop=True)
    c_te = combined.loc[c_te_idx].reset_index(drop=True)

    assert set(c_tr["dedup_key"]).isdisjoint(set(c_va["dedup_key"]))
    assert set(c_tr["dedup_key"]).isdisjoint(set(c_te["dedup_key"]))
    assert set(c_va["dedup_key"]).isdisjoint(set(c_te["dedup_key"]))

    c_tr.to_csv(splits_dir / "combined_train.csv", index=False, encoding="utf-8")
    c_va.to_csv(splits_dir / "combined_val.csv", index=False, encoding="utf-8")
    c_te.to_csv(splits_dir / "combined_test.csv", index=False, encoding="utf-8")

    summary["combined_hindi_hinglish"] = {
        "cross_dataset_duplicates_removed": int(xdup_removed),
        "total_usable": int(len(combined)),
        "by_source": combined["source_dataset"].value_counts().to_dict(),
        "class_distribution": combined["sentiment"].value_counts().to_dict(),
        "script_distribution": combined["script"].value_counts().to_dict(),
        "splits": {"train": len(c_tr), "val": len(c_va), "test": len(c_te)},
    }

    # 5. External Benchmark (optional): SemEval-2020 Task 9 SentiMix Hinglish (Twitter domain)
    sm_dir = RAW_DATA_DIR / "additional_sources" / "sentimix_2020"
    sm_required = [
        sm_dir / "train_14k_split_conll.txt",
        sm_dir / "dev_3k_split_conll.txt",
        sm_dir / "Hindi_test_unalbelled_conll_updated.txt",
        sm_dir / "test_labels_hinglish.txt",
    ]
    sentimix_manifest_row: dict[str, Any]
    if all(p.exists() for p in sm_required):
        sm_tr_raw, sm_dv_raw, sm_te_raw = load_sentimix_splits()
        sm_tr, sm_tr_stats = preprocess_dataframe(sm_tr_raw, drop_duplicates=True, keep_emojis=True)
        sm_te, sm_te_stats = preprocess_dataframe(sm_te_raw, drop_duplicates=True, keep_emojis=True)
        sm_dv, sm_dv_stats = preprocess_dataframe(sm_dv_raw, drop_duplicates=True, keep_emojis=True)

        sm_tr = add_label_id(sm_tr)
        sm_dv = add_label_id(sm_dv)
        sm_te = add_label_id(sm_te)

        # Ensure zero overlap between SentiMix test and YouTube clean
        yt_keys = set(yt_clean["dedup_key"])
        sm_te = sm_te[~sm_te["dedup_key"].isin(yt_keys)].reset_index(drop=True)

        sm_tr.to_csv(EXTERNAL_TEST_DIR / "sentimix_2020_train_clean.csv", index=False, encoding="utf-8")
        sm_dv.to_csv(EXTERNAL_TEST_DIR / "sentimix_2020_dev_clean.csv", index=False, encoding="utf-8")
        sm_te.to_csv(EXTERNAL_TEST_DIR / "sentimix_2020_test_clean.csv", index=False, encoding="utf-8")

        summary["sentimix_2020_external"] = {
            "available": True,
            "train_clean": len(sm_tr),
            "dev_clean": len(sm_dv),
            "test_clean": len(sm_te),
            "train_stats": sm_tr_stats,
            "test_stats": sm_te_stats,
            "test_class_distribution": sm_te["sentiment"].value_counts().to_dict(),
        }
        sentimix_manifest_row = {
            "dataset_id": "semeval2020_sentimix_hinglish",
            "name": "SemEval-2020 Task 9 SentiMix Hinglish (RTT1 mirror)",
            "source_url": "https://huggingface.co/datasets/RTT1/SentiMix",
            "origin_type": "Real code-mixed tweets (Twitter domain)",
            "language": "Hinglish (hi-en, Roman)",
            "raw_rows": len(sm_tr_raw) + len(sm_dv_raw) + len(sm_te_raw),
            "usable_rows": len(sm_tr) + len(sm_dv) + len(sm_te),
            "duplicates_removed": sm_tr_stats["duplicates_removed"] + sm_dv_stats["duplicates_removed"] + sm_te_stats["duplicates_removed"],
            "neg_count": int((sm_te["sentiment"] == "Negative").sum()),
            "neu_count": int((sm_te["sentiment"] == "Neutral").sum()),
            "pos_count": int((sm_te["sentiment"] == "Positive").sum()),
            "license": "OpenRAIL (benchmark mirror)",
            "redistributable": False,
            "role": "External cross-domain evaluation (test counts shown)",
        }
    else:
        print("  [WARN] Optional SemEval-2020 SentiMix files not found; skipping SentiMix processing.")
        summary["sentimix_2020_external"] = {
            "available": False,
            "reason": "Optional external mirror files absent (download via data_collection/download_datasets.py)",
        }
        sentimix_manifest_row = {
            "dataset_id": "semeval2020_sentimix_hinglish",
            "name": "SemEval-2020 Task 9 SentiMix Hinglish (RTT1 mirror)",
            "source_url": "https://huggingface.co/datasets/RTT1/SentiMix",
            "origin_type": "Real code-mixed tweets (Twitter domain)",
            "language": "Hinglish (hi-en, Roman)",
            "raw_rows": 0,
            "usable_rows": 0,
            "duplicates_removed": 0,
            "neg_count": 0,
            "neu_count": 0,
            "pos_count": 0,
            "license": "OpenRAIL (benchmark mirror)",
            "redistributable": False,
            "role": "Skipped (files not present in this checkout)",
        }

    # Save manifest CSV
    manifest_rows = [
        {
            "dataset_id": "shae2977_hinglish_youtube",
            "name": "Hinglish YouTube Comments Sentiment Dataset",
            "source_url": "https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset",
            "origin_type": "Real YouTube comments (Hinglish, Roman)",
            "language": "Hinglish (hi-en)",
            "raw_rows": yt_stats["initial_rows"],
            "usable_rows": len(yt_clean),
            "duplicates_removed": yt_stats["duplicates_removed"],
            "neg_count": int((yt_clean["sentiment"] == "Negative").sum()),
            "neu_count": int((yt_clean["sentiment"] == "Neutral").sum()),
            "pos_count": int((yt_clean["sentiment"] == "Positive").sum()),
            "license": "CC-BY-4.0",
            "redistributable": True,
            "role": "Primary dataset (YouTube comments)",
        },
        {
            "dataset_id": "mlap_sentihin_2500",
            "name": "SentiHin-2500",
            "source_url": "https://huggingface.co/datasets/MLap/SentiHin-2500",
            "origin_type": "LLM-generated (GPT-4o/Claude 4 Sonnet) + manually verified",
            "language": "Hindi (Devanagari)",
            "raw_rows": sh_stats["initial_rows"],
            "usable_rows": len(sh_clean),
            "duplicates_removed": sh_stats["duplicates_removed"],
            "neg_count": int((sh_clean["sentiment"] == "Negative").sum()),
            "neu_count": int((sh_clean["sentiment"] == "Neutral").sum()),
            "pos_count": int((sh_clean["sentiment"] == "Positive").sum()),
            "license": "CC-BY-4.0",
            "redistributable": True,
            "role": "Secondary Hindi dataset + script comparison",
        },
        {
            "dataset_id": "iam_tsr_hindi_sentiments",
            "name": "Hindi Sentiments (iam-tsr, stratified 3k sample)",
            "source_url": "https://huggingface.co/datasets/iam-tsr/hindi-sentiments",
            "origin_type": "English-to-Hindi translated corpus (with EN pairs)",
            "language": "Hindi (Devanagari)",
            "raw_rows": iam_total_raw,
            "usable_rows": len(iam_clean),
            "duplicates_removed": iam_stats["duplicates_removed"],
            "neg_count": int((iam_clean["sentiment"] == "Negative").sum()),
            "neu_count": int((iam_clean["sentiment"] == "Neutral").sum()),
            "pos_count": int((iam_clean["sentiment"] == "Positive").sum()),
            "license": "MIT",
            "redistributable": True,
            "role": "Secondary Hindi dataset + paired EN/HI research",
        },
        sentimix_manifest_row,
        {
            "dataset_id": "satyapal_hindi_sentiment_30k",
            "name": "Hindi-Sentiment-30K (satyapal2240)",
            "source_url": "https://huggingface.co/datasets/satyapal2240/Hindi-Sentiment-30K",
            "origin_type": "100% overlapping subset of iam-tsr/hindi-sentiments",
            "language": "Hindi (Devanagari)",
            "raw_rows": 30000,
            "usable_rows": 0,
            "duplicates_removed": 30000,
            "neg_count": 0,
            "neu_count": 0,
            "pos_count": 0,
            "license": "MIT",
            "redistributable": True,
            "role": "Excluded (100% duplicate overlap with iam-tsr)",
        },
        {
            "dataset_id": "abhishek_hinglish_tweets",
            "name": "Hindi-English Code-Mixed Tweets (Abhishek4896)",
            "source_url": "https://huggingface.co/datasets/Abhishek4896/hindi-english-code-mixed-tweets-sentiment",
            "origin_type": "Small repeated synthetic-looking tweet set",
            "language": "Hinglish (hi-en, Roman)",
            "raw_rows": 498,
            "usable_rows": 0,
            "duplicates_removed": 468,
            "neg_count": 0,
            "neu_count": 0,
            "pos_count": 0,
            "license": "MIT",
            "redistributable": True,
            "role": "Rejected after inspection (only 30 unique tweets)",
        },
    ]
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(PROCESSED_DATA_DIR.parent / "dataset_manifest.csv", index=False, encoding="utf-8")

    save_json(summary, PROCESSED_DATA_DIR / "dataset_summary.json")
    return summary


if __name__ == "__main__":
    import json
    res = build_all_processed_datasets()
    print(json.dumps(res, indent=2, ensure_ascii=False))
