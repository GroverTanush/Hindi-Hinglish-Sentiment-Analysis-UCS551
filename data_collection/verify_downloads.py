"""Verify integrity and SHA-256 checksums of all downloaded raw dataset files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
        p = project_root / rec["local_path"]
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
