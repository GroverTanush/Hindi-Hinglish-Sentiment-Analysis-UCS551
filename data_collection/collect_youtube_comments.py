"""Compliant YouTube Data API v3 comment collector for UCS551.

POLICY & SAFETY GATES:
- Uses ONLY the official YouTube Data API v3 `commentThreads.list` endpoint.
- NO HTML scraping, NO browser automation, NO yt-dlp, NO undocumented APIs.
- Refuses live network collection unless BOTH:
  1. `YOUTUBE_API_KEY` is configured in the environment or ignored local `.env`, AND
  2. Explicit policy acceptance is confirmed (`--policy-approved` or
     `YOUTUBE_DERIVED_METRICS_APPROVED=true`).
- Stores ONLY minimum required fields (no usernames, channel IDs, profile URLs).
- Masks visible emails, phone numbers, @mentions, and URLs before annotation.
- Writes raw comment text strictly to `data/own_collection/private/` (gitignored).
- Writes aggregate-only counts to `data/own_collection/collection_summary.json`
  and sanitized operational logs (ZERO raw comment text, PII, or secrets).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OWN_DIR = PROJECT_ROOT / "data" / "own_collection"
PRIVATE_DIR = OWN_DIR / "private"
SUMMARY_PATH = OWN_DIR / "collection_summary.json"
LOG_PATH = OWN_DIR / "collection_audit_log.json"
DEFAULT_RAW_OUT = PRIVATE_DIR / "youtube_api_comments.csv"
DEFAULT_QUEUE_OUT = PRIVATE_DIR / "annotation_queue_500.csv"
EXISTING_YT_CLEAN = PROJECT_ROOT / "data" / "processed" / "youtube_hinglish_clean.csv"

YOUTUBE_COMMENT_THREADS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"

REQUIRED_PRIVATE_COLUMNS = [
    "comment_id",
    "video_id",
    "video_topic",
    "comment_text",
    "comment_text_masked",
    "published_at",
    "retrieved_at",
    "script_type",
]

# Distinctively Romanized Hindi/Hinglish indicators (avoids pure-English words like "the", "to", "me").
HINGLISH_MARKERS = {
    "hai", "hain", "nhi", "nahi", "nahin", "kya", "kyu", "kyun", "mera", "meri",
    "mere", "bhai", "yaar", "bahut", "bohot", "accha", "acha", "achha", "bura", "mast",
    "bakwas", "ganda", "badiya", "badhiya", "zabardast", "jabardast", "karo", "kr", "kar",
    "raha", "rahi", "rahe", "thoda", "zyada", "jyada", "samajh", "dekh", "dekho", "sun",
    "lag", "laga", "lagi", "gaya", "gayi", "gaye", "tha", "thi", "aur", "par",
    "lekin", "matlab", "bilkul", "sach", "jhoot", "kaise", "kaisa", "kaisi", "yeh", "ye",
    "woh", "wo", "aap", "tum", "hum", "mein", "mai", "ko", "ke", "ki", "ka",
    "se", "pe", "bhi", "toh", "ab", "phir", "fir", "sab", "kuch",
    "sirf", "wala", "wali", "wale", "baat", "waqt", "gana", "gaana",
    "shandaar", "dhansu", "osm", "nyc", "paisa", "vasool",
    "ekdum", "kamaal", "kamal", "behtareen", "ghatiya", "bekar", "bekaar", "padhai",
    "bhaijaan", "dost", "sahi", "galat", "plz", "ji",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_.\-]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-().]{7,}\d)(?!\d)")
SPAM_RE = re.compile(r"(?:sub(?:scribe)?\s*(?:4|for)\s*sub|whatsapp\s*(?:me|no|number)|telegram\s*link|earn\s*money|free\s*followers|check\s*my\s*channel)", re.IGNORECASE)
ALPHA_OR_DEVA_RE = re.compile(r"[A-Za-z\u0900-\u097F]")
WORD_LATIN_RE = re.compile(r"[a-z]+")
WHITESPACE_RE = re.compile(r"\s+")


def load_dotenv_key(key_name: str, env_path: Path | None = None) -> str:
    """Safely read a key from env or local `.env` without logging its value."""
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip() == key_name:
            return v.strip().strip('"').strip("'")
    return ""


def check_api_permission_gate(
    api_key: str | None = None,
    policy_approved: bool | None = None,
) -> tuple[bool, str]:
    """Verify credentials and explicit derived-metrics policy acceptance."""
    resolved_key = api_key if api_key is not None else load_dotenv_key("YOUTUBE_API_KEY")
    if not resolved_key:
        return False, "BLOCKED: YOUTUBE_API_KEY is not configured in environment or local .env."
    approved = (
        policy_approved
        if policy_approved is not None
        else load_dotenv_key("YOUTUBE_DERIVED_METRICS_APPROVED").lower() in ("true", "1", "yes")
    )
    if not approved:
        return (
            False,
            "BLOCKED: Explicit YouTube Derived Metrics & Data Storage policy approval "
            "has not been confirmed (set YOUTUBE_DERIVED_METRICS_APPROVED=true or pass "
            "--policy-approved only after verifying eligibility).",
        )
    return True, "APPROVED"


def check_external_ai_processing_gate(
    ai_processing_approved: bool | None = None,
) -> tuple[bool, str]:
    """Verify explicit permission before transmitting API-derived text to an external LLM."""
    approved = (
        ai_processing_approved
        if ai_processing_approved is not None
        else load_dotenv_key("YOUTUBE_EXTERNAL_AI_ALLOWED").lower() in ("true", "1", "yes")
    )
    if not approved:
        return (
            False,
            "BLOCKED: Sending YouTube API comment text to an external AI provider requires "
            "explicit policy verification (set YOUTUBE_EXTERNAL_AI_ALLOWED=true only if "
            "permitted; otherwise use local/approved or human annotation).",
        )
    return True, "APPROVED"


def mask_pii(text: str) -> str:
    """Mask visible emails, URLs, phone numbers, and @mentions while keeping emojis & negations."""
    if not isinstance(text, str):
        return ""
    out = URL_RE.sub("[URL]", text)
    out = EMAIL_RE.sub("[EMAIL]", out)
    out = MENTION_RE.sub("[MENTION]", out)
    out = PHONE_RE.sub("[PHONE]", out)
    out = WHITESPACE_RE.sub(" ", out).strip()
    return out


def normalize_for_dedup(text: str) -> str:
    """Canonical lowercase alphanumeric/Devanagari string for duplicate detection."""
    cleaned = mask_pii(text).lower()
    cleaned = re.sub(r"[^\w\u0900-\u097F\s]", "", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def detect_script_label(text: str) -> str:
    has_deva = bool(DEVANAGARI_RE.search(text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    if has_deva and has_latin:
        return "Mixed"
    if has_deva:
        return "Devanagari"
    if has_latin:
        return "Roman"
    return "Other"


def is_hindi_hinglish_candidate(text: str) -> tuple[bool, str]:
    """Keep Devanagari Hindi, Romanized Hinglish, and Hindi-English mixed comments.

    Never relies solely on Devanagari script because Romanized Hinglish uses Latin letters.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False, "empty"
    if len(stripped) < 3 or not ALPHA_OR_DEVA_RE.search(stripped):
        return False, "unusable_text"
    if SPAM_RE.search(stripped):
        return False, "spam"

    masked = mask_pii(stripped)
    if masked in ("[URL]", "[EMAIL]", "[MENTION]", "[PHONE]"):
        return False, "unusable_link_or_mention"

    has_deva = bool(DEVANAGARI_RE.search(masked))
    latin_tokens = WORD_LATIN_RE.findall(masked.lower())
    hinglish_hits = sum(1 for tok in latin_tokens if tok in HINGLISH_MARKERS)

    if has_deva:
        return True, "devanagari_or_mixed"
    if hinglish_hits >= 1 and len(latin_tokens) >= 2:
        return True, "roman_hinglish"
    if hinglish_hits >= 1 and any(tok in {"accha", "acha", "achha", "mast", "bakwas", "badiya", "badhiya", "zabardast", "ghatiya", "bekar", "bekaar", "shandaar", "dhansu"} for tok in latin_tokens):
        return True, "roman_hinglish_short"
    return False, "non_hindi_hinglish"


def parse_comment_threads_response(
    payload: dict[str, Any],
    video_id: str,
    video_topic: str,
    retrieved_at: str,
) -> tuple[list[dict[str, str]], str | None]:
    """Extract minimum required fields from a `commentThreads.list` JSON payload.

    Explicitly omits commenter usernames, channel IDs, profile images, and URLs.
    """
    if not isinstance(payload, dict):
        raise ValueError("Invalid API response: expected JSON object.")
    if "error" in payload:
        err = payload["error"]
        msg = err.get("message", "Unknown YouTube API error") if isinstance(err, dict) else str(err)
        raise RuntimeError(f"YouTube API error: {msg}")
    items = payload.get("items", [])
    if not isinstance(items, list):
        raise ValueError("Invalid API response: 'items' must be a list.")

    records: list[dict[str, str]] = []
    for item in items:
        cid = str(item.get("id", "")).strip()
        snippet = (
            item.get("snippet", {})
            .get("topLevelComment", {})
            .get("snippet", {})
        )
        raw_text = str(snippet.get("textOriginal") or snippet.get("textDisplay") or "").strip()
        pub_at = str(snippet.get("publishedAt", "")).strip()
        if not cid or not raw_text:
            continue
        records.append({
            "comment_id": cid,
            "video_id": video_id,
            "video_topic": video_topic,
            "comment_text": raw_text,
            "comment_text_masked": mask_pii(raw_text),
            "published_at": pub_at,
            "retrieved_at": retrieved_at,
            "script_type": detect_script_label(raw_text),
        })
    next_token = payload.get("nextPageToken")
    return records, (str(next_token) if next_token else None)


def load_existing_overlap_sets(existing_csv: Path = EXISTING_YT_CLEAN) -> tuple[set[str], bool]:
    """Load normalized existing texts and report whether video IDs exist for overlap check."""
    if not existing_csv.exists():
        return set(), False
    df = pd.read_csv(existing_csv)
    text_col = "text_original" if "text_original" in df.columns else (
        "original_text" if "original_text" in df.columns else df.columns[0]
    )
    texts = {normalize_for_dedup(str(t)) for t in df[text_col].dropna().tolist()}
    texts.discard("")
    has_video_ids = "video_id" in df.columns and df["video_id"].notna().any()
    return texts, bool(has_video_ids)


def fetch_comments_for_videos(
    videos: list[dict[str, str]],
    api_key: str,
    per_video_cap: int = 50,
    target_total: int = 1000,
    request_fn: Callable[..., Any] | None = None,
    existing_csv: Path = EXISTING_YT_CLEAN,
    retrieved_at: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch, filter, mask, and deduplicate top-level comments across videos."""
    if not api_key:
        raise ValueError("Missing YouTube API key.")
    http_get = request_fn or requests.get
    now_iso = retrieved_at or datetime.now(timezone.utc).isoformat()
    existing_texts, existing_has_video_ids = load_existing_overlap_sets(existing_csv)

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    retained: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []

    stats: dict[str, Any] = {
        "retrieved_at": now_iso,
        "videos_configured": len(videos),
        "videos_fetched": 0,
        "topics": sorted({str(v.get("topic", "unknown")) for v in videos}),
        "api_requests": 0,
        "estimated_quota_units": 0,
        "comments_retrieved": 0,
        "comments_retained": 0,
        "duplicates_removed": 0,
        "existing_dataset_overlap_removed": 0,
        "existing_dataset_has_video_ids": existing_has_video_ids,
        "overlap_disclosure": (
            "Existing dataset includes video identifiers; text and video overlap checked."
            if existing_has_video_ids
            else "Existing YouTube dataset checked for text overlap; video-level overlap check "
                 "may be incomplete if anonymized/hashed video IDs differ from raw YouTube video IDs."
        ),
        "excluded_by_reason": {"empty": 0, "spam": 0, "non_hindi_hinglish": 0, "unusable_text": 0, "unusable_link_or_mention": 0},
        "missing_data_count": 0,
        "per_video_cap": int(per_video_cap),
        "target_total": int(target_total),
        "error_count": 0,
    }

    for v in videos:
        if len(retained) >= target_total:
            break
        vid = str(v["video_id"]).strip()
        topic = str(v.get("topic", "general")).strip()
        video_kept = 0
        page_token: str | None = None
        stats["videos_fetched"] += 1

        while video_kept < per_video_cap and len(retained) < target_total:
            params: dict[str, Any] = {
                "part": "snippet",
                "videoId": vid,
                "maxResults": min(100, max(20, per_video_cap)),
                "textFormat": "plainText",
                "order": "relevance",
                "key": api_key,
            }
            if page_token:
                params["pageToken"] = page_token
            try:
                resp = http_get(YOUTUBE_COMMENT_THREADS_URL, params=params, timeout=20)
                stats["api_requests"] += 1
                stats["estimated_quota_units"] += 1  # commentThreads.list costs 1 quota unit per call
                if getattr(resp, "status_code", 200) >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code} for video_id={vid}")
                payload = resp.json()
                batch, page_token = parse_comment_threads_response(payload, vid, topic, now_iso)
            except Exception as exc:
                # Never log raw URL (contains API key) or raw comment text.
                safe_msg = str(exc).replace(api_key, "[REDACTED]")
                errors.append({"video_id": vid, "error": safe_msg[:200]})
                break

            stats["comments_retrieved"] += len(batch)
            for rec in batch:
                if video_kept >= per_video_cap or len(retained) >= target_total:
                    break
                if not rec.get("published_at") or not rec.get("video_id"):
                    stats["missing_data_count"] += 1
                cid = rec["comment_id"]
                if cid in seen_ids:
                    stats["duplicates_removed"] += 1
                    continue
                ok, reason = is_hindi_hinglish_candidate(rec["comment_text"])
                if not ok:
                    stats["excluded_by_reason"][reason] = stats["excluded_by_reason"].get(reason, 0) + 1
                    continue
                norm_t = normalize_for_dedup(rec["comment_text"])
                if norm_t in existing_texts:
                    stats["existing_dataset_overlap_removed"] += 1
                    continue
                if norm_t in seen_texts:
                    stats["duplicates_removed"] += 1
                    continue

                seen_ids.add(cid)
                seen_texts.add(norm_t)
                retained.append(rec)
                video_kept += 1

            if not page_token:
                break

    stats["comments_retained"] = len(retained)
    stats["error_count"] = len(errors)
    stats["errors"] = errors
    df = pd.DataFrame(retained, columns=REQUIRED_PRIVATE_COLUMNS)
    return df, stats


def build_video_group_annotation_queue(
    comments_df: pd.DataFrame,
    queue_size: int = 500,
    part_a_ratio: float = 0.70,
    part_a_target: int | None = None,
    part_b_target: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a reproducible, video-group disjoint annotation queue (Part A / Part B).

    Default: selects up to ``queue_size`` (500) random eligible comments (or all
    available if fewer than ``queue_size``) and splits strictly by disjoint
    ``video_id`` groups targeting ~70% Part A (train) and ~30% Part B (held-out).
    Explicit ``part_a_target`` / ``part_b_target`` overrides are supported for
    backwards compatibility.
    """
    if comments_df.empty:
        return pd.DataFrame(columns=[
            "sample_id", "comment_id", "video_id", "video_topic", "annotation_part",
            "text_masked", "script_type", "annotator_1_label", "annotator_2_label",
            "ai_label", "low_confidence", "final_label", "disagreement_status", "notes",
        ])

    rng = random.Random(seed)
    video_ids = sorted(comments_df["video_id"].astype(str).unique().tolist())
    rng.shuffle(video_ids)

    pool_df = comments_df.copy()
    if part_a_target is None and part_b_target is None:
        total_avail = len(pool_df)
        target_pool = min(queue_size, total_avail)
        target_b = int(round(target_pool * (1.0 - part_a_ratio))) if len(video_ids) >= 2 else 0
        target_a = target_pool - target_b
    else:
        target_a = int(part_a_target or 200)
        target_b = int(part_b_target or 100)

    part_b_vids: set[str] = set()
    part_a_vids: set[str] = set()
    b_count = 0
    for vid in video_ids:
        n_v = int((pool_df["video_id"] == vid).sum())
        if len(video_ids) >= 2 and b_count < target_b and len(part_b_vids) < len(video_ids) - 1:
            part_b_vids.add(vid)
            b_count += n_v
        else:
            part_a_vids.add(vid)

    # Guarantee zero overlap between Part A and Part B video groups
    assert not (part_a_vids & part_b_vids), "Video group leakage detected!"

    df_b = pool_df[pool_df["video_id"].isin(part_b_vids)].sample(
        frac=1.0, random_state=seed
    ).head(target_b).copy()
    df_b["annotation_part"] = "Part_B_HeldOut"

    df_a = pool_df[pool_df["video_id"].isin(part_a_vids)].sample(
        frac=1.0, random_state=seed + 1
    ).head(target_a).copy()
    df_a["annotation_part"] = "Part_A_Train"

    combined = pd.concat([df_a, df_b], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)

    rows = []
    for i, r in combined.iterrows():
        h = hashlib.sha256(str(r["comment_id"]).encode("utf-8")).hexdigest()[:10]
        rows.append({
            "sample_id": f"yt_own_{i + 1:03d}_{h}",
            "comment_id": str(r["comment_id"]),
            "video_id": str(r["video_id"]),
            "video_topic": str(r["video_topic"]),
            "annotation_part": str(r["annotation_part"]),
            "text_masked": str(r["comment_text_masked"]),
            "script_type": str(r["script_type"]),
            "annotator_1_label": "",
            "annotator_2_label": "",
            "ai_label": "",
            "low_confidence": "",
            "final_label": "",
            "disagreement_status": "pending",
            "notes": "",
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compliant YouTube Data API v3 comment collector.")
    parser.add_argument("--videos-file", type=Path, help="JSON list of {video_id, topic} objects.")
    parser.add_argument("--per-video-cap", type=int, default=50)
    parser.add_argument("--target-total", type=int, default=1000)
    parser.add_argument("--policy-approved", action="store_true", help="Confirm Derived Metrics policy approval.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    allowed, reason = check_api_permission_gate(policy_approved=True if args.policy_approved else None)
    if not allowed:
        print(reason)
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(json.dumps({
            "status": "blocked_pending_permission_and_key",
            "reason": reason,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "comments_retrieved": 0,
            "comments_retained": 0,
        }, indent=2), encoding="utf-8")
        return 2

    if not args.videos_file or not args.videos_file.exists():
        print("Provide --videos-file pointing to a JSON array of {video_id, topic} objects (15-25 Indian videos).")
        return 2

    videos = json.loads(args.videos_file.read_text(encoding="utf-8"))
    api_key = load_dotenv_key("YOUTUBE_API_KEY")
    df, stats = fetch_comments_for_videos(
        videos=videos,
        api_key=api_key,
        per_video_cap=args.per_video_cap,
        target_total=args.target_total,
    )

    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFAULT_RAW_OUT, index=False, encoding="utf-8")

    queue_df = build_video_group_annotation_queue(df, queue_size=500, part_a_ratio=0.70, seed=args.seed)
    queue_df.to_csv(DEFAULT_QUEUE_OUT, index=False, encoding="utf-8")

    stats["status"] = "collected"
    stats["selection_procedure"] = f"random_video_group_disjoint_70_30_cap_500_seed_{args.seed}"
    stats["queue_total"] = int(len(queue_df))
    stats["part_a_count"] = int((queue_df["annotation_part"] == "Part_A_Train").sum()) if len(queue_df) else 0
    stats["part_b_count"] = int((queue_df["annotation_part"] == "Part_B_HeldOut").sum()) if len(queue_df) else 0
    stats["part_a_videos"] = int(queue_df.loc[queue_df["annotation_part"] == "Part_A_Train", "video_id"].nunique()) if len(queue_df) else 0
    stats["part_b_videos"] = int(queue_df.loc[queue_df["annotation_part"] == "Part_B_HeldOut", "video_id"].nunique()) if len(queue_df) else 0

    SUMMARY_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    LOG_PATH.write_text(json.dumps({
        "last_run_utc": stats["retrieved_at"],
        "api_requests": stats["api_requests"],
        "estimated_quota_units": stats["estimated_quota_units"],
        "comments_retained": stats["comments_retained"],
        "error_count": stats["error_count"],
    }, indent=2), encoding="utf-8")
    print(f"Collected {stats['comments_retained']} usable comments across {stats['videos_fetched']} videos.")
    print(f"Private queue written to {DEFAULT_QUEUE_OUT} (Part A={stats['part_a_count']}, Part B={stats['part_b_count']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
