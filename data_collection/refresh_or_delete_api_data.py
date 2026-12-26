"""30-day retention enforcement for YouTube Data API v3 comment records.

Checks `retrieved_at` timestamps inside `data/own_collection/private/`:
- Warns for records approaching the 30-calendar-day limit (>= 25 days).
- Deletes expired records (>= 30 days) or purges row-level derived files if requested.
- Writes a sanitized audit log (`data/own_collection/retention_audit_log.json`)
  containing ONLY counts and timestamps — ZERO raw comment text or PII.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIVATE_DIR = PROJECT_ROOT / "data" / "own_collection" / "private"
AUDIT_LOG_PATH = PROJECT_ROOT / "data" / "own_collection" / "retention_audit_log.json"

DEFAULT_WARN_DAYS = 25
DEFAULT_EXPIRE_DAYS = 30


def _parse_iso_utc(val: str) -> datetime | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def audit_and_enforce_retention(
    comments_csv: Path,
    now_utc: datetime | None = None,
    warn_days: int = DEFAULT_WARN_DAYS,
    expire_days: int = DEFAULT_EXPIRE_DAYS,
    delete_expired: bool = False,
    row_level_derived_paths: list[Path] | None = None,
    purge_derived: bool = False,
) -> dict[str, Any]:
    """Identify approaching/expired records and optionally delete expired data."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    report: dict[str, Any] = {
        "checked_at_utc": now.isoformat(),
        "comments_file_present": comments_csv.exists(),
        "total_records": 0,
        "approaching_expiry": 0,
        "expired_records": 0,
        "deleted_records": 0,
        "retained_records": 0,
        "derived_files_deleted": 0,
        "warn_days": warn_days,
        "expire_days": expire_days,
        "mode": "delete_expired" if delete_expired else "dry_run",
    }

    if comments_csv.exists():
        df = pd.read_csv(comments_csv, dtype=str).fillna("")
        report["total_records"] = int(len(df))
        if "retrieved_at" in df.columns and len(df) > 0:
            ages = []
            for ts in df["retrieved_at"].tolist():
                dt = _parse_iso_utc(ts)
                ages.append((now - dt).total_seconds() / 86400.0 if dt else float(expire_days))
            approaching_mask = [warn_days <= a < expire_days for a in ages]
            expired_mask = [a >= expire_days for a in ages]
            report["approaching_expiry"] = int(sum(approaching_mask))
            report["expired_records"] = int(sum(expired_mask))

            if delete_expired and report["expired_records"] > 0:
                keep_df = df.loc[[not e for e in expired_mask]].copy()
                keep_df.to_csv(comments_csv, index=False, encoding="utf-8")
                report["deleted_records"] = report["expired_records"]
                report["retained_records"] = int(len(keep_df))
            else:
                report["retained_records"] = int(len(df))
        else:
            report["retained_records"] = int(len(df))

    if purge_derived and row_level_derived_paths:
        deleted_files = 0
        for p in row_level_derived_paths:
            if p.exists() and p.is_file():
                p.unlink()
                deleted_files += 1
        report["derived_files_deleted"] = deleted_files

    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_LOG_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Enforce YouTube API 30-day data retention.")
    parser.add_argument("--comments-csv", type=Path, default=PRIVATE_DIR / "youtube_api_comments.csv")
    parser.add_argument("--mode", choices=["dry-run", "delete-expired", "purge-all-private"], default="dry-run")
    args = parser.parse_args()

    derived = [
        PRIVATE_DIR / "annotation_queue_300.csv",
        PRIVATE_DIR / "part_a_annotated.csv",
        PRIVATE_DIR / "part_b_annotated.csv",
        PRIVATE_DIR / "ai_annotations.csv",
    ]
    report = audit_and_enforce_retention(
        comments_csv=args.comments_csv,
        delete_expired=(args.mode in ("delete-expired", "purge-all-private")),
        row_level_derived_paths=derived,
        purge_derived=(args.mode == "purge-all-private"),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
