"""Reproducible downloader for verified public Hindi & Hinglish datasets.

Features:
- Exact pinned Hugging Face commit revision SHAs (`revision`).
- Retry loop with exponential backoff and clean timeout/error handling.
- Preserves original downloaded files unchanged under data/raw/.
- Records POSIX forward-slash relative paths, byte sizes, HTTP status,
  download timestamps, source revisions, and SHA-256 checksums.
- Zero web scraping, zero API keys, zero authentication bypass.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

TIMEOUT = 60
MAX_RETRIES = 3
HEADERS = {"User-Agent": "UCS551-MiniProject-Downloader/2.0"}

# Pinned revisions retrieved directly from Hugging Face Hub API (discovery_results.json)
DOWNLOAD_SPECS: list[dict[str, Any]] = [
    {
        "dataset_id": "shae2977_hinglish_youtube",
        "source_type": "huggingface",
        "repo_id": "shae2977/hinglish-youtube-sentiments-dataset",
        "revision": "84abda5e30d082a66c251fc46513cb89ce866cbb",
        "license": "CC-BY-4.0",
        "redistributable": True,
        "dest_dir": "data/raw/youtube_hinglish",
        "files": ["README.md", "yt_hinglish_comments_dataset.csv"],
    },
    {
        "dataset_id": "mlap_sentihin_2500",
        "source_type": "huggingface",
        "repo_id": "MLap/SentiHin-2500",
        "revision": "e9689e24b7f0e9fa15792fc35598e4464f887219",
        "license": "CC-BY-4.0",
        "redistributable": True,
        "dest_dir": "data/raw/hindi_sentiment/sentihin_2500",
        "files": ["README.md", "train.csv"],
    },
    {
        "dataset_id": "iam_tsr_hindi_sentiments",
        "source_type": "huggingface",
        "repo_id": "iam-tsr/hindi-sentiments",
        "revision": "42b522fa119028b6eacc7f0da85872938c1af6df",
        "license": "MIT",
        "redistributable": True,
        "dest_dir": "data/raw/hindi_sentiment/iam_tsr",
        "files": ["README.md", "indic_sentiment_data.csv"],
    },
    {
        "dataset_id": "process_venue_movie_reviews_hi",
        "source_type": "huggingface",
        "repo_id": "Process-Venue/Movie_Review_Sentiment_Hindi",
        "revision": "995ac397eabfb61f2063adff94a6036976b15b60",
        "license": "Apache-2.0",
        "redistributable": True,
        "dest_dir": "data/raw/additional_sources/process_venue_hindi",
        "files": ["README.md", "PROJ_MOVIE_REVIEW'S_SENTIMENT_1000_V1_0004.csv"],
    },
    {
        "dataset_id": "zenodo_2841848_cookery_hinglish",
        "source_type": "zenodo",
        "repo_id": "zenodo:2841848",
        "revision": "record-2841848",
        "license": "ODC-BY",
        "redistributable": True,
        "dest_dir": "data/raw/additional_sources/zenodo_cookery_hinglish",
        "direct_files": [
            ("Nishafin.csv", "https://zenodo.org/api/records/2841848/files/Nishafin.csv/content"),
            ("kabitakitchen.csv", "https://zenodo.org/api/records/2841848/files/kabitakitchen.csv/content"),
        ],
    },
    {
        "dataset_id": "semeval2020_sentimix_hinglish",
        "source_type": "huggingface",
        "repo_id": "RTT1/SentiMix",
        "revision": "205f0391fc1f10320ec3c10708eaa27e88db04c7",
        "license": "OpenRAIL",
        "redistributable": False,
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
        "source_type": "huggingface",
        "repo_id": "Abhishek4896/hindi-english-code-mixed-tweets-sentiment",
        "revision": "b1770242a5e80c2f98376d6358b8761d6f5a3c27",
        "license": "MIT",
        "redistributable": True,
        "dest_dir": "data/raw/additional_sources/abhishek_tweets",
        "files": ["README.md", "hindi_english_code_mixed_tweets_sentiment.csv"],
    },
    {
        "dataset_id": "satyapal_hindi_sentiment_30k",
        "source_type": "huggingface",
        "repo_id": "satyapal2240/Hindi-Sentiment-30K",
        "revision": "752e49617ffa307028b9c571214d89dd82583edd",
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


def download_url_with_retry(
    url: str,
    dest: Path,
    max_retries: int = MAX_RETRIES,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=TIMEOUT) as resp:
                record["http_status"] = resp.status_code
                if resp.status_code == 200:
                    total = 0
                    with dest.open("wb") as f:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                                total += len(chunk)
                    record["success"] = True
                    record["bytes"] = total
                    record["sha256"] = sha256_file(dest)
                    record["attempts"] = attempt
                    return record
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(1.5 * attempt)
                    continue
                record["success"] = False
                record["attempts"] = attempt
                return record
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
    record["success"] = False
    record["error"] = str(last_exc)
    record["attempts"] = max_retries
    return record


def _record_entry(
    spec: dict[str, Any],
    filename: str,
    url: str,
    dest: Path,
    project_root: Path,
) -> dict[str, Any]:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [SKIP exists] {filename} ({dest.stat().st_size:,} bytes)")
        return {
            "dataset_id": spec["dataset_id"],
            "repo_id": spec["repo_id"],
            "source_revision": spec["revision"],
            "license": spec["license"],
            "redistributable": spec["redistributable"],
            "filename": filename,
            "url": url,
            "local_path": dest.relative_to(project_root).as_posix(),
            "http_status": 200,
            "success": True,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "skipped_existing": True,
        }

    rec = download_url_with_retry(url, dest)
    rec["dataset_id"] = spec["dataset_id"]
    rec["repo_id"] = spec["repo_id"]
    rec["source_revision"] = spec["revision"]
    rec["license"] = spec["license"]
    rec["redistributable"] = spec["redistributable"]
    rec["filename"] = filename
    if rec.get("success"):
        rec["local_path"] = dest.relative_to(project_root).as_posix()
        print(f"  [OK] {filename} ({rec['bytes']:,} bytes) sha256={rec['sha256'][:12]}...")
    else:
        print(f"  [FAIL] {filename}: status={rec.get('http_status')} err={rec.get('error')}")
    return rec


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    receipt_path = project_root / "data_collection" / "download_receipt.json"
    all_records: list[dict[str, Any]] = []

    for spec in DOWNLOAD_SPECS:
        print(f"\n=== {spec['dataset_id']} ({spec['repo_id']} @ {spec['revision'][:12]}) ===")
        if spec["source_type"] == "huggingface":
            for fname in spec["files"]:
                dest = project_root / spec["dest_dir"] / fname
                encoded_name = requests.utils.quote(fname, safe="/")
                url = f"https://huggingface.co/datasets/{spec['repo_id']}/resolve/{spec['revision']}/{encoded_name}"
                all_records.append(_record_entry(spec, fname, url, dest, project_root))
        else:
            for fname, url in spec["direct_files"]:
                dest = project_root / spec["dest_dir"] / fname
                all_records.append(_record_entry(spec, fname, url, dest, project_root))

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
