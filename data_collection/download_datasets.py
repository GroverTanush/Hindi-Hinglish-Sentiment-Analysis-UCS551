"""Reproducible downloader for verified public Hindi & Hinglish sentiment datasets.

Uses only documented public Hugging Face Hub raw file endpoints (no authentication,
no scraping, no unofficial workarounds). Preserves original downloaded files
untouched under data/raw/ and records SHA-256 checksums + metadata.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

TIMEOUT = 60
HEADERS = {"User-Agent": "UCS551-MiniProject-Downloader/1.0"}

# Dataset download specifications
DOWNLOAD_SPECS = [
    {
        "dataset_id": "shae2977_hinglish_youtube",
        "repo_id": "shae2977/hinglish-youtube-sentiments-dataset",
        "license": "CC-BY-4.0",
        "redistributable": True,
        "dest_dir": "data/raw/youtube_hinglish",
        "files": ["README.md", "yt_hinglish_comments_dataset.csv"],
    },
    {
        "dataset_id": "mlap_sentihin_2500",
        "repo_id": "MLap/SentiHin-2500",
        "license": "CC-BY-4.0",
        "redistributable": True,
        "dest_dir": "data/raw/hindi_sentiment/sentihin_2500",
        "files": ["README.md", "train.csv"],
    },
    {
        "dataset_id": "iam_tsr_hindi_sentiments",
        "repo_id": "iam-tsr/hindi-sentiments",
        "license": "MIT",
        "redistributable": True,
        "dest_dir": "data/raw/hindi_sentiment/iam_tsr",
        "files": ["README.md", "indic_sentiment_data.csv"],
    },
    {
        "dataset_id": "semeval2020_sentimix_hinglish",
        "repo_id": "RTT1/SentiMix",
        "license": "OpenRAIL",
        "redistributable": False,  # Academic benchmark mirror; verify redistribution before bundling
        "dest_dir": "data/raw/additional_sources/sentimix_2020",
        "files": [
            "README.md",
            "dev_3k_split_conll.txt",
            "Hindi_test_unalbelled_conll_updated.txt",
            "test_labels_hinglish.txt",
            "train_14k_split_conll.txt",
        ],
    },
    {
        "dataset_id": "abhishek_hinglish_tweets",
        "repo_id": "Abhishek4896/hindi-english-code-mixed-tweets-sentiment",
        "license": "MIT",
        "redistributable": True,
        "dest_dir": "data/raw/additional_sources/abhishek_tweets",
        "files": ["README.md", "hindi_english_code_mixed_tweets_sentiment.csv"],
    },
    {
        "dataset_id": "satyapal_hindi_sentiment_30k",
        "repo_id": "satyapal2240/Hindi-Sentiment-30K",
        "license": "MIT",
        "redistributable": True,
        "dest_dir": "data/raw/additional_sources/hindi_sentiment_30k",
        "files": [
            "README.md",
            "hindi_sentiment_train.csv",
            "hindi_sentiment_valid.csv",
            "hindi_sentiment_test.csv",
        ],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_hf_file(repo_id: str, filename: str, dest: Path) -> dict:
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "repo_id": repo_id,
        "filename": filename,
        "url": url,
        "local_path": str(dest),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=TIMEOUT) as resp:
            record["http_status"] = resp.status_code
            if resp.status_code != 200:
                record["success"] = False
                return record
            total = 0
            with dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        total += len(chunk)
        record["success"] = True
        record["bytes"] = total
        record["sha256"] = sha256_file(dest)
        return record
    except Exception as exc:
        record["success"] = False
        record["error"] = str(exc)
        return record


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    receipt_path = project_root / "data_collection" / "download_receipt.json"
    all_records: list[dict] = []

    for spec in DOWNLOAD_SPECS:
        print(f"\n=== Downloading {spec['dataset_id']} ({spec['repo_id']}) ===")
        for fname in spec["files"]:
            dest = project_root / spec["dest_dir"] / fname
            if dest.exists() and dest.stat().st_size > 0:
                print(f"  [SKIP exists] {fname} ({dest.stat().st_size:,} bytes)")
                all_records.append(
                    {
                        "dataset_id": spec["dataset_id"],
                        "repo_id": spec["repo_id"],
                        "license": spec["license"],
                        "redistributable": spec["redistributable"],
                        "filename": fname,
                        "url": f"https://huggingface.co/datasets/{spec['repo_id']}/resolve/main/{fname}",
                        "local_path": dest.relative_to(project_root).as_posix(),
                        "http_status": 200,
                        "success": True,
                        "bytes": dest.stat().st_size,
                        "sha256": sha256_file(dest),
                        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                continue
            rec = download_hf_file(spec["repo_id"], fname, dest)
            rec["dataset_id"] = spec["dataset_id"]
            rec["license"] = spec["license"]
            rec["redistributable"] = spec["redistributable"]
            if rec.get("success"):
                rec["local_path"] = dest.relative_to(project_root).as_posix()
                print(f"  [OK] {fname} ({rec['bytes']:,} bytes) sha256={rec['sha256'][:12]}...")
            else:
                print(f"  [FAIL] {fname}: status={rec.get('http_status')} err={rec.get('error')}")
            all_records.append(rec)

    receipt = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_files_attempted": len(all_records),
        "total_files_succeeded": sum(1 for r in all_records if r.get("success")),
        "files": all_records,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved receipt to {receipt_path}")
    return 0 if receipt["total_files_succeeded"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
