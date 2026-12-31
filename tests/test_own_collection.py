"""Mocked tests for YouTube API collection, retention, annotation & Part A/B evaluation.

ZERO real API quota is consumed; all HTTP responses are mocked locally.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.collect_youtube_comments import (
    build_video_group_annotation_queue,
    check_api_permission_gate,
    check_external_ai_processing_gate,
    fetch_comments_for_videos,
    is_hindi_hinglish_candidate,
    mask_pii,
    parse_comment_threads_response,
)
from data_collection.refresh_or_delete_api_data import audit_and_enforce_retention
from src.annotation import cohens_kappa
from src.own_annotation_qc import (
    AI_DISCLOSURE_STATEMENT,
    merge_two_pass_ai_annotations,
    run_annotation_quality_checks,
    select_blinded_quality_review,
)
from src.own_evaluation import (
    aggregate_error_categories,
    compute_part_b_metrics,
    load_annotated_part_splits,
    run_before_after_dnn_eval,
    run_before_after_pipeline_eval,
    snapshot_baseline_artifacts,
)


def _mock_page(items: list[tuple[str, str]], next_token: str | None = None) -> dict:
    payload = {
        "items": [
            {
                "id": cid,
                "snippet": {
                    "topLevelComment": {
                        "snippet": {
                            "textOriginal": txt,
                            "publishedAt": "2026-12-20T10:00:00Z",
                            "authorDisplayName": "SHOULD_NOT_BE_STORED",
                            "authorChannelId": {"value": "UC_PRIVATE_SHOULD_NOT_BE_STORED"},
                        }
                    }
                },
            }
            for cid, txt in items
        ]
    }
    if next_token:
        payload["nextPageToken"] = next_token
    return payload


def test_permission_gate_blocks_without_key_and_approval():
    ok, msg = check_api_permission_gate(api_key="", policy_approved=False)
    assert not ok and "YOUTUBE_API_KEY" in msg
    ok2, msg2 = check_api_permission_gate(api_key="dummy_test_only", policy_approved=False)
    assert not ok2 and "policy approval" in msg2.lower()
    ok3, msg3 = check_api_permission_gate(api_key="dummy_test_only", policy_approved=True)
    assert ok3 and msg3 == "APPROVED"


def test_parse_response_omits_pii_and_validates_errors():
    recs, tok = parse_comment_threads_response(
        _mock_page([("c1", "Bhai mast video hai @user1 test@example.com 9876543210 https://example.com 🔥")]),
        "vid1",
        "Education",
        "2026-12-26T00:00:00+00:00",
    )
    assert len(recs) == 1 and tok is None
    assert "authorDisplayName" not in recs[0] and "authorChannelId" not in recs[0]
    masked = recs[0]["comment_text_masked"]
    assert "[MENTION]" in masked and "[EMAIL]" in masked and "[PHONE]" in masked and "[URL]" in masked
    assert "🔥" in masked
    with pytest.raises(RuntimeError):
        parse_comment_threads_response({"error": {"message": "quotaExceeded"}}, "vid1", "Education", "2026-12-26T00:00:00+00:00")


def test_hindi_hinglish_filter_and_pii_masking_preserve_negation():
    assert is_hindi_hinglish_candidate("यह वीडियो बहुत अच्छा नहीं था 👎")[0]
    assert is_hindi_hinglish_candidate("bhai ye video bilkul accha nahi laga")[0]
    assert is_hindi_hinglish_candidate("mast")[0]
    assert not is_hindi_hinglish_candidate("")[0]
    assert not is_hindi_hinglish_candidate("Sub 4 sub free followers check my channel")[0]
    assert not is_hindi_hinglish_candidate("The quarterly earnings exceeded market consensus forecasts")[0]
    assert "nahi" in mask_pii("nahi bhai test@foo.com https://a.com")


def test_mocked_pagination_per_video_cap_and_dedup(tmp_path: Path):
    calls = []

    def fake_get(url, params=None, timeout=20):
        calls.append(dict(params or {}))
        tok = (params or {}).get("pageToken")
        if not tok:
            return SimpleNamespace(
                status_code=200,
                json=lambda: _mock_page([
                    ("c1", "bhai bahut accha video hai"),
                    ("c2", "bhai bahut accha video hai"),  # duplicate text
                    ("c3", "ekdum bakwas tha ye video"),
                    ("c4", "Sub for sub check my channel"),  # spam
                ], next_token="PAGE2"),
            )
        return SimpleNamespace(
            status_code=200,
            json=lambda: _mock_page([
                ("c5", "samajh nahi aaya bhai kya hua"),
                ("c6", "extra comment beyond cap bhai"),
            ], next_token=None),
        )

    df, stats = fetch_comments_for_videos(
        videos=[{"video_id": "v1", "topic": "Education"}],
        api_key="DUMMY_NOT_REAL",
        per_video_cap=3,
        target_total=10,
        request_fn=fake_get,
        existing_csv=tmp_path / "none.csv",
    )
    assert len(calls) == 2
    assert len(df) == 3
    assert stats["comments_retained"] == 3
    assert stats["duplicates_removed"] == 1
    assert stats["excluded_by_reason"]["spam"] == 1
    assert "bhai bahut accha" not in json.dumps(stats)  # no raw text in logs


def test_retention_warns_and_deletes_expired_records(tmp_path: Path):
    now = datetime(2026, 12, 26, tzinfo=timezone.utc)
    csv_p = tmp_path / "comments.csv"
    derived_p = tmp_path / "queue.csv"
    derived_p.write_text("sample_id,text_masked\n1,test\n", encoding="utf-8")
    pd.DataFrame([
        {"comment_id": "fresh", "retrieved_at": (now - timedelta(days=5)).isoformat()},
        {"comment_id": "warn", "retrieved_at": (now - timedelta(days=27)).isoformat()},
        {"comment_id": "old", "retrieved_at": (now - timedelta(days=32)).isoformat()},
    ]).to_csv(csv_p, index=False)

    dry = audit_and_enforce_retention(csv_p, now_utc=now, delete_expired=False)
    assert dry["approaching_expiry"] == 1 and dry["expired_records"] == 1 and dry["deleted_records"] == 0

    enforced = audit_and_enforce_retention(
        csv_p, now_utc=now, delete_expired=True, row_level_derived_paths=[derived_p], purge_derived=True
    )
    assert enforced["deleted_records"] == 1 and enforced["retained_records"] == 2
    assert enforced["derived_files_deleted"] == 1 and not derived_p.exists()


def test_video_group_disjoint_split_and_cohens_kappa_4class(tmp_path: Path):
    rows = []
    for v_idx in range(6):
        for c_idx in range(10):
            rows.append({
                "comment_id": f"c_{v_idx}_{c_idx}",
                "video_id": f"vid_{v_idx}",
                "video_topic": "Tech",
                "comment_text_masked": f"bhai video {v_idx} comment {c_idx} mast hai",
                "script_type": "Roman",
            })
    q = build_video_group_annotation_queue(pd.DataFrame(rows), part_a_target=40, part_b_target=20, seed=42)
    a_vids = set(q.loc[q["annotation_part"] == "Part_A_Train", "video_id"])
    b_vids = set(q.loc[q["annotation_part"] == "Part_B_HeldOut", "video_id"])
    assert a_vids and b_vids and not (a_vids & b_vids)

    # 4-class Cohen's Kappa with Exclude
    k = cohens_kappa(
        ["Positive", "Negative", "Neutral", "Exclude", "Positive", "Negative"],
        ["Positive", "Negative", "Positive", "Exclude", "Positive", "Negative"],
        categories=("Negative", "Neutral", "Positive", "Exclude"),
    )
    assert 0.6 < k < 1.0

    # Verify load_annotated_part_splits drops Exclude and flags AI mode honestly
    q["ai_label"] = ["Positive" if i % 3 == 0 else ("Negative" if i % 3 == 1 else ("Neutral" if i % 5 else "Exclude")) for i in range(len(q))]
    q_path = tmp_path / "ann.csv"
    q.to_csv(q_path, index=False)
    pa, pb, mode = load_annotated_part_splits(q_path)
    assert mode == "ai" and len(pa) > 0 and len(pb) > 0
    assert "Exclude" not in pa["ai_label"].values


def test_before_after_eval_and_artifact_snapshot(tmp_path: Path):
    base_pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500))])
    orig_x = ["accha mast video", "badhiya hai", "bakwas ganda", "bekar time waste", "timestamp info", "part 2 kab"]
    orig_y = np.array([2, 2, 0, 0, 1, 1])
    base_pipe.fit(orig_x, orig_y)

    part_a_x = ["zabardast explanation bhai", "ghatiya editing bilkul", "date kya hai"]
    part_a_y = np.array([2, 0, 1])
    part_b_x = ["bahut accha nahi 😂", "mast video hai", "kab aayega"]
    part_b_y = np.array([0, 2, 1])

    res = run_before_after_pipeline_eval(
        base_pipe, orig_x, orig_y, part_a_x, part_a_y, part_b_x, part_b_y,
        label_mode="ai", save_retrained_path=tmp_path / "retrained.joblib",
    )
    assert (tmp_path / "retrained.joblib").exists()
    assert res["baseline"]["metric_interpretation"] == "agreement_with_ai_generated_annotations_not_human_ground_truth"
    assert res["retrained_with_part_a"]["sample_count"] == 3
    assert "nahi" not in json.dumps(res["baseline_error_categories_aggregate"])

    # Snapshot hash check & direct helper check
    snaps = snapshot_baseline_artifacts([tmp_path / "retrained.joblib"])
    assert len(snaps) == 1 and len(snaps[0]["sha256"]) == 64
    m = compute_part_b_metrics(np.array([0, 1, 2]), np.array([0, 1, 2]), label_mode="human")
    assert m["macro_f1"] == 1.0
    errs = aggregate_error_categories(["nhi accha 😂"], np.array([0]), np.array([2]))
    assert errs["total_errors"] == 1 and errs["negation"] == 1 and errs["emoji_present"] == 1


def test_external_ai_gate_and_70_30_split():
    ok, msg = check_external_ai_processing_gate(ai_processing_approved=False)
    assert not ok and "BLOCKED" in msg
    ok2, _ = check_external_ai_processing_gate(ai_processing_approved=True)
    assert ok2

    rows = [
        {"comment_id": f"c_{v}_{i}", "video_id": f"v{v}", "video_topic": "Tech",
         "comment_text_masked": f"bhai video {v} text {i} accha", "script_type": "Roman"}
        for v in range(10) for i in range(6)
    ]
    q = build_video_group_annotation_queue(pd.DataFrame(rows), queue_size=500, part_a_ratio=0.70, seed=42)
    assert len(q) == 60
    a_vids = set(q.loc[q["annotation_part"] == "Part_A_Train", "video_id"])
    b_vids = set(q.loc[q["annotation_part"] == "Part_B_HeldOut", "video_id"])
    assert a_vids and b_vids and not (a_vids & b_vids)


def test_two_pass_ai_adjudication_qc_and_blinded_review():
    p1 = pd.DataFrame([
        {"sample_id": "s1", "label": "Positive"},
        {"sample_id": "s2", "label": "Negative"},
        {"sample_id": "s3", "label": "Neutral"},
    ])
    p2 = pd.DataFrame([
        {"sample_id": "s1", "label": "Positive"},
        {"sample_id": "s2", "label": "Neutral"},  # disagreement
        {"sample_id": "s3", "label": "Positive"},  # unresolved disagreement
    ])
    tr = pd.DataFrame([
        {"sample_id": "s2", "third_review_label": "Negative", "adjudication_reason": "negation cue", "confidence": "high"},
    ])
    merged = merge_two_pass_ai_annotations(
        p1, p2, third_review_df=tr,
        pass1_provider="provA", pass1_model="m1",
        pass2_provider="provA", pass2_model="m1",
    )
    assert (merged["consistency_type"] == "repeated_pass_consistency").all()
    assert (merged["annotation_origin"] == "ai_generated_not_human").all()
    assert merged.loc[merged["sample_id"] == "s2", "final_ai_label"].iloc[0] == "Negative"
    assert merged.loc[merged["sample_id"] == "s3", "final_ai_label"].iloc[0] == "Exclude"

    # 10-point QC incl. inconsistent repeated text & low-confidence
    qc_df = pd.DataFrame([
        {"sample_id": "1", "text_masked": "bahut accha", "label": "Positive", "label2": "Positive", "low_confidence": "false"},
        {"sample_id": "2", "text_masked": "bahut accha!", "label": "Negative", "label2": "Positive", "low_confidence": "true"},
        {"sample_id": "3", "text_masked": "spam link", "label": "Exclude", "label2": "Exclude", "low_confidence": "false"},
    ])
    qc = run_annotation_quality_checks(qc_df, "label", mode="ai", second_label_col="label2")
    assert qc["kappa_metric_type"] == "ai_to_ai_consistency"
    assert qc["disclosure"] == AI_DISCLOSURE_STATEMENT
    assert qc["inconsistent_repeated_texts"] == 1
    assert qc["low_confidence_count"] == 1
    assert qc["excluded_count"] == 1

    rev = select_blinded_quality_review(qc_df, n_samples=50, seed=77)
    assert len(rev) == 3 and "label" not in rev.columns and "pred" not in rev.columns


def test_before_after_dnn_eval_preserves_baseline(tmp_path: Path):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import StandardScaler
    from src.neural_network import ScratchDNN

    orig_x = ["accha mast video", "badhiya hai", "superb explanation", "bakwas ganda", "bekar time waste", "ghatiya audio", "timestamp info", "part 2 kab", "date batao"]
    orig_y = np.array([2, 2, 2, 0, 0, 0, 1, 1, 1])
    vec = TfidfVectorizer(max_features=30)
    svd = TruncatedSVD(n_components=4, random_state=42)
    sc = StandardScaler()
    X_d = sc.fit_transform(svd.fit_transform(vec.fit_transform(orig_x)))

    dnn = ScratchDNN(input_dim=4, hidden_layers=[6], output_dim=3, activation="relu", initialization="he", seed=42)
    dnn.fit(X_d, orig_y, optimizer="adam", learning_rate=0.01, batch_size=3, epochs=5)
    w_before = [w.copy() for w in dnn.weights]

    res = run_before_after_dnn_eval(
        dnn, vec, svd, sc,
        orig_x, orig_y,
        ["zabardast lecture", "bakwas audio", "kab aayega"], np.array([2, 0, 1]),
        ["mast hai bhai", "bekar laga", "link info"], np.array([2, 0, 1]),
        label_mode="human",
        save_retrained_prefix=tmp_path / "dnn_retrained",
    )
    assert res["retrained_with_part_a"]["sample_count"] == 3
    assert (tmp_path / "dnn_retrained.npz").exists()
    # Baseline weights strictly unmodified
    assert all(np.array_equal(a, b) for a, b in zip(w_before, dnn.weights))
