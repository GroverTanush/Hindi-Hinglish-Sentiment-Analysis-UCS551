"""Dedicated automated tests for UCS551 Tasks 1, 2, and 3.

Does NOT modify or weaken any existing Tasks 4-9 tests in tests/test_all.py.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.build_task1_artifacts import UNIFIED_COLUMNS
from data_collection.verify_downloads import resolve_safe_relative_path, sha256_file
from src.annotation import (
    ANNOTATION_COLUMNS,
    build_blind_annotation_template,
    cohens_kappa,
    compute_disagreement_status,
    map_five_point_rating,
    summarize_annotations,
    validate_annotation_df,
)
from src.feature_extraction import (
    apply_feature_selection,
    apply_pca_reduction,
    apply_svd_reduction,
    build_vectorizer,
)
from src.preprocessing import (
    NEGATION_WORDS,
    clean_text,
    detect_script,
    extract_emojis,
    preprocess_dataframe,
)
from src.task3_features import matrix_memory_mb, matrix_sparsity_pct


# ---------------------------------------------------------------------------
# TASK 1 TESTS: Provenance, SHA-256, Licences, Schema & Human Annotation
# ---------------------------------------------------------------------------
def test_task1_data_sources_and_manifest_schema():
    sources = pd.read_csv(PROJECT_ROOT / "data" / "data_sources.csv")
    assert len(sources) >= 8, "Must document at least 8 candidate sources."
    for col in ("source_id", "platform", "url", "revision", "license", "decision"):
        assert col in sources.columns
    assert not sources["url"].isna().any()

    manifest = pd.read_csv(PROJECT_ROOT / "data" / "dataset_manifest.csv")
    for col in ("dataset_id", "source_url", "raw_rows", "usable_rows", "license", "redistributable"):
        assert col in manifest.columns
    assert int(manifest.loc[manifest["dataset_id"] == "shae2977_hinglish_youtube", "usable_rows"].iloc[0]) == 3170


def test_task1_unified_dataset_15_fields_and_no_pii():
    unified = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "unified_hindi_hinglish_dataset.csv")
    assert list(unified.columns) == UNIFIED_COLUMNS
    assert len(unified) == 8665
    assert unified["sample_id"].nunique() == len(unified)
    assert set(unified["sentiment_label"].unique()) == {"Negative", "Neutral", "Positive"}
    assert set(unified["label_source"].unique()).issubset({"original_dataset_label", "human_annotated", "rating_derived"})
    for pii_col in ("username", "author", "channel_id", "email", "user_id"):
        assert pii_col not in unified.columns


def test_task1_download_receipt_sha256_and_raw_preservation():
    receipt = json.loads((PROJECT_ROOT / "data_collection" / "download_receipt.json").read_text(encoding="utf-8"))
    redistributed_checked = 0
    for rec in receipt["files"]:
        if not rec.get("success") or not rec.get("redistributable"):
            continue
        p = resolve_safe_relative_path(PROJECT_ROOT, rec["local_path"])
        if p.exists():
            assert p.stat().st_size == rec["bytes"]
            assert sha256_file(p) == rec["sha256"]
            redistributed_checked += 1
    assert redistributed_checked >= 4


def test_task1_download_failure_handling(tmp_path: Path):
    from unittest.mock import patch
    from data_collection.download_datasets import download_url_with_retry

    class _FakeResp:
        status_code = 404
        def __enter__(self): return self
        def __exit__(self, *args): return False

    with patch("data_collection.download_datasets.requests.get", return_value=_FakeResp()):
        rec = download_url_with_retry("https://example.invalid/missing.csv", tmp_path / "m.csv", max_retries=1)
        assert rec["success"] is False
        assert rec["http_status"] == 404


def test_task1_rating_mapping_and_annotation_template():
    assert map_five_point_rating(1) == "Negative"
    assert map_five_point_rating(2) == "Negative"
    assert map_five_point_rating(3) == "Neutral"
    assert map_five_point_rating(4) == "Positive"
    assert map_five_point_rating(5) == "Positive"
    assert map_five_point_rating(None) is None

    tmpl = pd.read_csv(PROJECT_ROOT / "data" / "annotation_template.csv", dtype=str).fillna("")
    assert list(tmpl.columns) == ANNOTATION_COLUMNS
    assert len(tmpl) == 100
    assert validate_annotation_df(tmpl) == []
    # Confirm template has NO fabricated pre-filled human labels
    assert (tmpl["annotator_1_label"] == "").all()
    assert (tmpl["annotator_2_label"] == "").all()
    summary = summarize_annotations(tmpl)
    assert summary["cohens_kappa"] is None
    assert summary["human_annotation_status"] == "pending_human_input"


def test_task1_cohens_kappa_matches_sklearn():
    a = ["Positive", "Negative", "Neutral", "Positive", "Negative", "Neutral", "Positive", "Neutral"]
    b = ["Positive", "Negative", "Positive", "Positive", "Neutral", "Neutral", "Positive", "Neutral"]
    ours = cohens_kappa(a, b)
    skl = cohen_kappa_score(a, b, labels=["Negative", "Neutral", "Positive"])
    assert np.isclose(ours, skl, atol=1e-12)

    df = build_blind_annotation_template([(f"s{i}", f"txt {i}") for i in range(len(a))])
    df["annotator_1_label"] = a
    df["annotator_2_label"] = b
    df = compute_disagreement_status(df)
    assert (df["disagreement_status"] == "disagree").sum() == 2
    assert np.isclose(summarize_annotations(df)["cohens_kappa"], round(skl, 4), atol=1e-4)


# ---------------------------------------------------------------------------
# TASK 2 TESTS: Normalization, Hindi Tokenization, Negation, Emoji & EDA
# ---------------------------------------------------------------------------
def test_task2_hindi_tokenization_matras_conjuncts_nukta():
    vec = build_vectorizer("tfidf_word", max_features=200, min_df=1)
    analyze = vec.build_analyzer()

    assert analyze(unicodedata.normalize("NFC", "बहुत बढ़िया")) == ["बहुत", "बढ़िया"]
    toks = analyze(unicodedata.normalize("NFC", "स्वागत है! प्रकृति और ज़िंदगी बहुत सुंदर हैं 🔥"))
    for expected in ("स्वागत", "प्रकृति", "ज़िंदगी", "बहुत", "सुंदर", "🔥"):
        assert expected in toks, f"Missing expected Hindi/emoji token '{expected}' in {toks}"

    hinglish = analyze(clean_text("Bhai ye video accha nahi tha! 😢"))
    assert "nahi" in hinglish and "😢" in hinglish


def test_task2_negations_protected_and_script_detection():
    for neg in ("नहीं", "नही", "nahi", "nhi", "na", "not"):
        assert neg in NEGATION_WORDS
    assert "nahi" in clean_text("ye accha nahi hai", remove_stopwords=True)
    assert "नहीं" in clean_text("यह अच्छा नहीं है", remove_stopwords=True)
    assert detect_script("मुझे यह पसंद है") == "Devanagari"
    assert detect_script("Mast video hai bhai") == "Roman"
    assert detect_script("बहुत बढ़िया awesome video") == "Mixed"
    assert len(extract_emojis("Nice 😍🔥")) == 2


def test_task2_eda_artifacts_exist():
    eda_dir = PROJECT_ROOT / "results" / "eda"
    plots = sorted(eda_dir.glob("eda_*.png"))
    assert len(plots) == 10, f"Expected 10 mandatory EDA plots, found {len(plots)}"
    assert (eda_dir / "eda_summary_table.csv").exists()
    assert (eda_dir / "data_cleaning_report.json").exists()
    assert (eda_dir / "data_cleaning_report.md").exists()


def test_task2_missing_and_duplicate_cleaning():
    df = pd.DataFrame({
        "original_text": ["Mast video", "mast video!", "", None, "Bakwas", "Bakwas"],
        "sentiment": ["Positive", "Positive", "Neutral", "Negative", "Positive", "Negative"],
    })
    cleaned, stats = preprocess_dataframe(df, drop_duplicates=True)
    assert stats["initial_rows"] == 6
    assert stats["conflicting_label_keys"] == 1
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["sentiment"] == "Positive"


# ---------------------------------------------------------------------------
# TASK 3 TESTS: BoW, TF-IDF, Chi2, MI, SVD, PCA & Leakage-Safe Pipeline
# ---------------------------------------------------------------------------
def test_task3_feature_representations_and_selection_and_dr():
    tr = ["mast video hai bahut accha", "superb content loved it", "bekar bakwas time waste", "worst audio hated it", "normal recipe video", "jeera kab dalna hai"] * 3
    va = ["accha video hai", "bakwas time waste", "normal recipe"]
    te = ["mast superb", "bekar worst", "jeera video"]
    y_tr = np.array([2, 2, 0, 0, 1, 1] * 3)

    for kind in ("bow_word", "bow_word_ngram", "bow_char", "tfidf_word", "tfidf_word_ngram", "tfidf_char", "tfidf_word_char"):
        vec = build_vectorizer(kind, max_features=300, min_df=1)
        Xtr = vec.fit_transform(tr)
        Xva = vec.transform(va)
        assert Xtr.shape[0] == len(tr) and Xva.shape[0] == len(va)
        assert Xtr.shape[1] == Xva.shape[1]
        assert 0.0 <= matrix_sparsity_pct(Xtr) <= 100.0
        assert matrix_memory_mb(Xtr) >= 0.0

    wc = build_vectorizer("tfidf_word_char", max_features=300, min_df=1)
    Xtr_w, Xva_w, Xte_w = wc.fit_transform(tr), wc.transform(va), wc.transform(te)

    # Chi-square (non-negative verified) & MI
    assert float(Xtr_w.min()) >= 0.0
    _, Xtr_c, Xva_c, Xte_c = apply_feature_selection(Xtr_w, y_tr, Xva_w, Xte_w, method="chi2", k=15)
    assert Xtr_c.shape[1] == 15 and Xva_c.shape[1] == 15 and Xte_c.shape[1] == 15

    _, Xtr_m, Xva_m, _ = apply_feature_selection(Xtr_w, y_tr, Xva_w, Xte_w, method="mutual_info", k=12)
    assert Xtr_m.shape[1] == 12 and Xva_m.shape[1] == 12

    # TruncatedSVD & PCA
    _, Xtr_s, Xva_s, Xte_s = apply_svd_reduction(Xtr_w, Xva_w, Xte_w, n_components=8)
    assert Xtr_s.shape == (len(tr), 8) and Xva_s.shape == (len(va), 8)
    _, Xtr_p, Xva_p, _ = apply_pca_reduction(Xtr_s, Xva_s, Xte_s, n_components=4)
    assert Xtr_p.shape == (len(tr), 4) and Xva_p.shape == (len(va), 4)

    # Pipeline compatibility (train-only fit)
    pipe = Pipeline([("vec", build_vectorizer("tfidf_word_ngram", max_features=200, min_df=1)), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(tr, y_tr)
    assert pipe.predict(va).shape == (len(va),)


def test_task3_comparison_table_generated():
    p = PROJECT_ROOT / "results" / "tables" / "task3_feature_comparison.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) >= 18
    for col in ("category", "config", "n_features", "sparsity_pct", "memory_mb", "val_macro_f1"):
        assert col in df.columns
    # Verify all four SVD dims [50, 100, 200, 300] and PCA exist
    cfgs = set(df["config"].tolist())
    for d in (50, 100, 200, 300):
        assert f"TruncatedSVD ({d}d)" in cfgs
    assert any(c.startswith("PCA on Chi2-500") for c in cfgs)
