"""Build Task 1 provenance registry, unified 15-field dataset, and blind annotation queue.

Creates:
- data/data_sources.csv (all >=14 inspected sources w/ pinned revisions, licenses, decisions)
- data/processed/unified_hindi_hinglish_dataset.csv (exact 15-field schema, zero PII)
- data/annotation_template.csv (100 real unlabelled Hinglish YouTube comments from
  Zenodo 2841848 [ODC-BY], original comment IDs & incompatible 7-class labels stripped)

Does NOT overwrite any raw dataset file or any existing Tasks 4-9 split CSV.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation import build_blind_annotation_template, cohens_kappa
from src.preprocessing import clean_text, detect_script, normalize_for_dedup
from src.utils import DATA_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR, save_json

UNIFIED_COLUMNS = [
    "sample_id",
    "text_raw",
    "text_normalized",
    "sentiment_label",
    "label_source",
    "dataset_name",
    "original_source",
    "source_type",
    "source_revision",
    "language",
    "script_type",
    "domain",
    "rating",
    "annotation_status",
    "license",
]


def _infer_language(script: str, dataset_name: str) -> str:
    if dataset_name in ("shae2977_hinglish_youtube", "semeval2020_sentimix_hinglish", "zenodo_2841848_cookery_hinglish"):
        return "hi-en (Hinglish)"
    if script == "Devanagari":
        return "hi (Hindi)"
    if script == "Mixed":
        return "hi-en (Mixed Script)"
    return "hi (Hindi/Other)"


def build_data_sources_csv() -> pd.DataFrame:
    disc = json.loads((PROJECT_ROOT / "data_collection" / "discovery_results.json").read_text(encoding="utf-8"))
    hf_map = {h["repo_id"]: h for h in disc.get("hf_candidates", [])}

    def rev(repo: str) -> str:
        return (hf_map.get(repo, {}).get("revision_sha") or "unavailable")

    rows = [
        {"source_id": "shae2977_hinglish_youtube", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset", "revision": rev("shae2977/hinglish-youtube-sentiments-dataset"), "license": "CC-BY-4.0", "redistributable": True, "language": "hi-en (Hinglish)", "domain": "YouTube entertainment comments", "label_schema": "Negative / Neutral / Positive", "annotation_method": "Single annotator (Label Studio), original author", "decision": "SELECTED_PRIMARY", "reason": "Best match for Hinglish YouTube 3-class sentiment"},
        {"source_id": "mlap_sentihin_2500", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/MLap/SentiHin-2500", "revision": rev("MLap/SentiHin-2500"), "license": "CC-BY-4.0", "redistributable": True, "language": "hi (Devanagari)", "domain": "General sentences (LLM-generated)", "label_schema": "negative / neutral / positive", "annotation_method": "GPT-4o & Claude 4 Sonnet generated, author-verified", "decision": "SELECTED_SECONDARY", "reason": "Clean Devanagari Hindi; kept tagged as generated-origin"},
        {"source_id": "iam_tsr_hindi_sentiments", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/iam-tsr/hindi-sentiments", "revision": rev("iam-tsr/hindi-sentiments"), "license": "MIT", "redistributable": True, "language": "hi (Devanagari) + en", "domain": "Translated reviews/social text", "label_schema": "0=Neutral, 1=Positive, 2=Negative", "annotation_method": "EN-to-HI machine translated", "decision": "SELECTED_SECONDARY_SAMPLED", "reason": "Stratified 3k balanced sample; paired EN/HI research"},
        {"source_id": "zenodo_2841848_cookery_hinglish", "platform": "Zenodo", "url": "https://zenodo.org/records/2841848", "revision": "record-2841848", "license": "ODC-BY", "redistributable": True, "language": "hi-en (Hinglish)", "domain": "YouTube cookery comments", "label_schema": "7 intent/topic labels (incompatible w/ sentiment)", "annotation_method": "Original topic labels stripped for new human queue", "decision": "SELECTED_UNLABELLED_QUEUE", "reason": "100 real comments placed in blind dual-annotator queue"},
        {"source_id": "process_venue_movie_reviews_hi", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/Process-Venue/Movie_Review_Sentiment_Hindi", "revision": rev("Process-Venue/Movie_Review_Sentiment_Hindi"), "license": "Apache-2.0", "redistributable": True, "language": "hi (Devanagari)", "domain": "Movie reviews", "label_schema": "Positive / Negative / Mixed (NOT Neutral)", "annotation_method": "Double-pass human annotation (published kappa=0.5262)", "decision": "REFERENCE_ONLY", "reason": "Incompatible 3rd class (Mixed != Neutral); used for IAA reference"},
        {"source_id": "semeval2020_sentimix_hinglish", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/RTT1/SentiMix", "revision": rev("RTT1/SentiMix"), "license": "OpenRAIL", "redistributable": False, "language": "hi-en (Hinglish)", "domain": "Twitter code-mixed tweets", "label_schema": "negative / neutral / positive", "annotation_method": "SemEval-2020 crowdsourced", "decision": "EXTERNAL_BENCHMARK_EXCLUDED_FROM_GIT", "reason": "Cross-domain Twitter test; OpenRAIL mirror not bundled"},
        {"source_id": "satyapal_hindi_sentiment_30k", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/satyapal2240/Hindi-Sentiment-30K", "revision": rev("satyapal2240/Hindi-Sentiment-30K"), "license": "MIT", "redistributable": True, "language": "hi (Devanagari)", "domain": "Translated sentences", "label_schema": "0 / 1 / 2", "annotation_method": "Subset of iam-tsr/hindi-sentiments", "decision": "EXCLUDED_OVERLAP", "reason": "100% overlap (24k/24k train) with iam-tsr"},
        {"source_id": "abhishek_hinglish_tweets", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/Abhishek4896/hindi-english-code-mixed-tweets-sentiment", "revision": rev("Abhishek4896/hindi-english-code-mixed-tweets-sentiment"), "license": "MIT", "redistributable": True, "language": "hi-en (Hinglish)", "domain": "Tweets", "label_schema": "positive / negative / neutral", "annotation_method": "Unspecified", "decision": "REJECTED_LOW_QUALITY", "reason": "468/498 exact duplicates (only 30 unique tweets)"},
        {"source_id": "ai4bharat_indicsentiment", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/ai4bharat/IndicSentiment", "revision": rev("ai4bharat/IndicSentiment"), "license": "Unspecified on HF card", "redistributable": False, "language": "Multilingual Indic (incl. hi)", "domain": "Product reviews", "label_schema": "positive / negative / neutral", "annotation_method": "Translated reviews", "decision": "SKIPPED_LICENSE_UNCLEAR", "reason": "Missing explicit license metadata on HF card"},
        {"source_id": "odiagenai_hindi_sentiment", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/OdiaGenAI/sentiment_analysis_hindi", "revision": rev("OdiaGenAI/sentiment_analysis_hindi"), "license": "Unspecified on HF card", "redistributable": False, "language": "hi", "domain": "Term-level sentiment", "label_schema": "Term polarity", "annotation_method": "Unspecified", "decision": "SKIPPED_LICENSE_UNCLEAR", "reason": "Missing explicit license & term-level schema"},
        {"source_id": "sepidmnorozy_hindi_sentiment", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/sepidmnorozy/Hindi_sentiment", "revision": rev("sepidmnorozy/Hindi_sentiment"), "license": "Unspecified on HF card", "redistributable": False, "language": "hi", "domain": "Unspecified", "label_schema": "Unspecified", "annotation_method": "Unspecified", "decision": "SKIPPED_LICENSE_UNCLEAR", "reason": "No license or dataset card"},
        {"source_id": "airzipm_en_hi_hinglish_v2", "platform": "Hugging Face", "url": "https://huggingface.co/datasets/airzipm/sentiment-dataset-en-hi-hinglish-v2", "revision": rev("airzipm/sentiment-dataset-en-hi-hinglish-v2"), "license": "Unspecified on HF card", "redistributable": False, "language": "en / hi / hi-en", "domain": "Mixed corpus", "label_schema": "int64 (0/1/2)", "annotation_method": "Unspecified", "decision": "SKIPPED_LICENSE_UNCLEAR", "reason": "No license metadata or provenance documentation"},
        {"source_id": "singhnivedita_semeval2020_gh", "platform": "GitHub", "url": "https://github.com/singhnivedita/SemEval2020-Task9", "revision": "default", "license": "Unspecified", "redistributable": False, "language": "hi-en", "domain": "Twitter (SemEval mirror)", "label_schema": "negative / neutral / positive", "annotation_method": "SemEval-2020 mirror", "decision": "SKIPPED_NO_LICENSE", "reason": "Repository lacks explicit SPDX license"},
        {"source_id": "vipul_khatana_hinglish_gh", "platform": "GitHub", "url": "https://github.com/vipul-khatana/Hinglish-Sentiment-Analysis", "revision": "default", "license": "MIT", "redistributable": True, "language": "hi-en", "domain": "Lexicon/code repo", "label_schema": "HSWN lexicon", "annotation_method": "Lexicon resource", "decision": "SKIPPED_LEXICON_ONLY", "reason": "Code + lexicon rather than annotated comment corpus"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "data_sources.csv", index=False, encoding="utf-8")
    return df


def build_unified_dataset() -> pd.DataFrame:
    disc = json.loads((PROJECT_ROOT / "data_collection" / "discovery_results.json").read_text(encoding="utf-8"))
    hf_rev = {h["repo_id"]: h.get("revision_sha") for h in disc.get("hf_candidates", [])}

    comb = pd.read_csv(PROCESSED_DATA_DIR / "combined_hindi_hinglish_clean.csv")
    meta_map = {
        "shae2977_hinglish_youtube": (
            "https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset",
            "youtube_hinglish_comments",
            hf_rev.get("shae2977/hinglish-youtube-sentiments-dataset", "pinned"),
            "youtube_entertainment",
            "CC-BY-4.0",
        ),
        "mlap_sentihin_2500": (
            "https://huggingface.co/datasets/MLap/SentiHin-2500",
            "llm_generated_author_verified_hindi",
            hf_rev.get("MLap/SentiHin-2500", "pinned"),
            "general_synthetic_hindi",
            "CC-BY-4.0",
        ),
        "iam_tsr_hindi_sentiments": (
            "https://huggingface.co/datasets/iam-tsr/hindi-sentiments",
            "machine_translated_hindi",
            hf_rev.get("iam-tsr/hindi-sentiments", "pinned"),
            "translated_reviews_social",
            "MIT",
        ),
    }

    rows = []
    for idx, r in comb.iterrows():
        ds_name = str(r["source_dataset"])
        orig_src, src_type, src_rev, domain, lic = meta_map[ds_name]
        script = str(r["script"])
        rows.append({
            "sample_id": f"{ds_name[:6]}_{idx:05d}",
            "text_raw": str(r["original_text"]),
            "text_normalized": str(r["cleaned_text"]),
            "sentiment_label": str(r["sentiment"]),
            "label_source": "original_dataset_label",
            "dataset_name": ds_name,
            "original_source": orig_src,
            "source_type": src_type,
            "source_revision": src_rev,
            "language": _infer_language(script, ds_name),
            "script_type": script,
            "domain": domain,
            "rating": None,
            "annotation_status": "published_original_label",
            "license": lic,
        })

    unified = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    unified.to_csv(PROCESSED_DATA_DIR / "unified_hindi_hinglish_dataset.csv", index=False, encoding="utf-8")
    return unified


def build_zenodo_annotation_queue(n_samples: int = 100) -> dict[str, object]:
    zdir = RAW_DATA_DIR / "additional_sources" / "zenodo_cookery_hinglish"
    nisha = pd.read_csv(zdir / "Nishafin.csv", encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
    kabita = pd.read_csv(zdir / "kabitakitchen.csv", encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
    texts = pd.concat([nisha["commentText"], kabita["commentText"]], ignore_index=True).dropna().astype(str)
    # Exclude malformed encoding-replacement comments so human annotators get clean text
    texts = texts[~texts.str.contains("\ufffd", regex=False)]
    # Strip YouTube comment IDs and incompatible 7-category labels; keep only clean unique text
    clean_df = pd.DataFrame({"text_raw": texts})
    clean_df["norm_key"] = clean_df["text_raw"].apply(normalize_for_dedup)
    clean_df["word_len"] = clean_df["text_raw"].str.split().str.len()
    clean_df = clean_df[(clean_df["word_len"] >= 3) & (clean_df["word_len"] <= 40) & (clean_df["norm_key"] != "")]
    clean_df = clean_df.drop_duplicates(subset=["norm_key"]).reset_index(drop=True)

    # Also ensure zero overlap with shae2977 primary YouTube comments
    yt = pd.read_csv(PROCESSED_DATA_DIR / "youtube_hinglish_clean.csv")
    yt_keys = set(yt["dedup_key"].astype(str))
    clean_df = clean_df[~clean_df["norm_key"].isin(yt_keys)].reset_index(drop=True)

    sample = clean_df.sample(n=min(n_samples, len(clean_df)), random_state=RANDOM_SEED).reset_index(drop=True)
    pairs = [(f"zen_{i:04d}", r["text_raw"].strip()) for i, r in sample.iterrows()]
    tmpl_path = DATA_DIR / "annotation_template.csv"
    build_blind_annotation_template(pairs, out_path=tmpl_path, seed=RANDOM_SEED)

    # Compute Process-Venue published IAA reference (strictly credited to original authors)
    pv_path = RAW_DATA_DIR / "additional_sources" / "process_venue_hindi" / "PROJ_MOVIE_REVIEW'S_SENTIMENT_1000_V1_0004.csv"
    pv_df = pd.read_csv(pv_path)
    pv_kappa = cohens_kappa(
        pv_df["Annotator_1"].tolist(),
        pv_df["Annotator_2"].tolist(),
        categories=["सकारात्मक", "नकारात्मक", "मिश्रित"],
    )

    info = {
        "zenodo_raw_rows": int(len(nisha) + len(kabita)),
        "zenodo_unique_eligible_rows": int(len(clean_df)),
        "annotation_template_rows": int(len(sample)),
        "annotation_template_path": "data/annotation_template.csv",
        "human_annotation_status": "pending_human_input",
        "process_venue_reference_rows": int(len(pv_df)),
        "process_venue_published_labels": pv_df["Answer"].value_counts().to_dict(),
        "process_venue_published_cohens_kappa": round(float(pv_kappa), 4),
    }
    save_json(info, PROCESSED_DATA_DIR / "task1_metadata.json")
    return info


def main() -> int:
    sources_df = build_data_sources_csv()
    unified_df = build_unified_dataset()
    ann_info = build_zenodo_annotation_queue(n_samples=100)
    print(f"data_sources.csv: {len(sources_df)} investigated sources recorded.")
    print(f"unified_hindi_hinglish_dataset.csv: {len(unified_df)} rows x {len(unified_df.columns)} fields.")
    print(f"annotation_template.csv: {ann_info['annotation_template_rows']} unlabelled Zenodo Hinglish YouTube comments (status: pending_human_input).")
    print(f"Process-Venue published IAA reference kappa = {ann_info['process_venue_published_cohens_kappa']:.4f} (n={ann_info['process_venue_reference_rows']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
