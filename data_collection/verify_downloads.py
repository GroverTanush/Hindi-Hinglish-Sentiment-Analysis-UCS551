"""Verify integrity and SHA-256 checksums of all downloaded raw dataset files.

Cross-platform safe: normalizes Windows/POSIX path separators and rejects any
absolute paths or path-traversal attempts escaping the repository root.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path, PurePosixPath


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_safe_relative_path(project_root: Path, raw_rel_path: str) -> Path:
    """Normalize a receipt path and ensure it stays strictly inside project_root."""
    if not raw_rel_path or not isinstance(raw_rel_path, str):
        raise ValueError(f"Invalid empty path in receipt: {raw_rel_path!r}")

    # Normalize Windows backslashes to POSIX forward slashes
    normalized = raw_rel_path.replace("\\", "/")

    # Reject Windows drive-letter absolute paths (e.g. C:/...) or leading slashes
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"Absolute path forbidden in receipt: {raw_rel_path!r}")

    parts = PurePosixPath(normalized).parts
    if any(p == ".." for p in parts):
        raise ValueError(f"Path traversal forbidden in receipt: {raw_rel_path!r}")

    root_resolved = project_root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Resolved path escapes repository root: {raw_rel_path!r}") from exc
    return candidate


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    receipt_path = project_root / "data_collection" / "download_receipt.json"
    if not receipt_path.exists():
        print("ERROR: download_receipt.json not found. Run download_datasets.py first.")
        return 1

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok_count = 0
    fail_count = 0

    print(f"Verifying {len(receipt['files'])} files from {receipt_path.name}...")
    for rec in receipt["files"]:
        if not rec.get("success"):
            print(f"  [WARN-SKIP] {rec['dataset_id']}/{rec['filename']} was not downloaded successfully.")
            continue
        try:
            p = resolve_safe_relative_path(project_root, rec["local_path"])
        except ValueError as exc:
            print(f"  [REJECTED-PATH] {exc}")
            fail_count += 1
            continue
        if not p.exists():
            print(f"  [MISSING] {rec['local_path']}")
            fail_count += 1
            continue
        actual_size = p.stat().st_size
        actual_hash = sha256_file(p)
        if actual_size != rec["bytes"] or actual_hash != rec["sha256"]:
            print(f"  [MISMATCH] {rec['local_path']} (size {actual_size} vs {rec['bytes']})")
            fail_count += 1
        else:
            print(f"  [VERIFIED] {rec['local_path']} ({actual_size:,} bytes)")
            ok_count += 1

    print(f"\nVerification summary: {ok_count} verified, {fail_count} failed.")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
