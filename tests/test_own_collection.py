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
    fetch_comments_for_videos,
    is_hindi_hinglish_candidate,
    mask_pii,
    parse_comment_threads_response,
)
from data_collection.refresh_or_delete_api_data import audit_and_enforce_retention
from src.annotation import cohens_kappa
from src.own_evaluation import (
    aggregate_error_categories,
    compute_part_b_metrics,
    load_annotated_part_splits,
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
