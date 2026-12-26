"""Discover and inspect public Hindi/Hinglish sentiment datasets via official APIs.

Queries Hugging Face Hub API, GitHub REST API, and Zenodo REST API.
Records exact commit revision SHAs (`sha`), gating status, license metadata,
file lists, and accessibility status for >= 8 candidate sources.
Does NOT scrape YouTube or bypass any authentication/API restrictions.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

TIMEOUT = 20
MAX_RETRIES = 3
HEADERS = {"User-Agent": "UCS551-MiniProject-DatasetDiscovery/2.0"}

HF_CANDIDATES = [
    "shae2977/hinglish-youtube-sentiments-dataset",
    "MLap/SentiHin-2500",
    "iam-tsr/hindi-sentiments",
    "RTT1/SentiMix",
    "satyapal2240/Hindi-Sentiment-30K",
    "Abhishek4896/hindi-english-code-mixed-tweets-sentiment",
    "ai4bharat/IndicSentiment",
    "OdiaGenAI/sentiment_analysis_hindi",
    "sepidmnorozy/Hindi_sentiment",
    "Process-Venue/Movie_Review_Sentiment_Hindi",
    "airzipm/sentiment-dataset-en-hi-hinglish-v2",
]

GITHUB_CANDIDATES = [
    "singhnivedita/SemEval2020-Task9",
    "asking28/sentimix2020",
    "vipul-khatana/Hinglish-Sentiment-Analysis",
]

ZENODO_QUERIES = [
    "hindi sentiment analysis",
    "hinglish sentiment",
]


def _get_json(url: str, params: dict[str, Any] | None = None) -> tuple[int, Any]:
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            if resp.status_code == 200:
                return resp.status_code, resp.json()
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)
                continue
            return resp.status_code, None
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"GET failed for {url}: {last_exc}")


def inspect_hf_dataset(repo_id: str) -> dict[str, Any]:
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    try:
        status, data = _get_json(url)
        if status != 200 or data is None:
            return {"repo_id": repo_id, "platform": "Hugging Face", "status": f"HTTP {status}", "accessible": False}
        card = data.get("cardData") or {}
        siblings = [
            {"rfilename": s.get("rfilename"), "size": s.get("size")}
            for s in data.get("siblings", [])
        ]
        readme_excerpt = ""
        try:
            r2 = requests.get(
                f"https://huggingface.co/datasets/{repo_id}/raw/{data.get('sha', 'main')}/README.md",
                headers=HEADERS,
                timeout=TIMEOUT,
            )
            if r2.status_code == 200:
                readme_excerpt = r2.text[:2500]
        except Exception:
            pass
        return {
            "repo_id": repo_id,
            "platform": "Hugging Face",
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "accessible": True,
            "status": "OK",
            "revision_sha": data.get("sha"),
            "last_modified": data.get("lastModified"),
            "author": data.get("author"),
            "downloads": data.get("downloads"),
            "likes": data.get("likes"),
            "gated": data.get("gated", False),
            "card_license": card.get("license"),
            "language": card.get("language"),
            "tags": data.get("tags", [])[:20],
            "files": siblings,
            "readme_excerpt": readme_excerpt,
        }
    except Exception as exc:
        return {"repo_id": repo_id, "platform": "Hugging Face", "accessible": False, "status": f"ERROR: {exc}"}


def inspect_github_repo(full_name: str) -> dict[str, Any]:
    try:
        status, data = _get_json(f"https://api.github.com/repos/{full_name}")
        if status != 200 or data is None:
            return {"repo": full_name, "platform": "GitHub", "accessible": False, "status": f"HTTP {status}"}
        return {
            "repo": full_name,
            "platform": "GitHub",
            "url": data.get("html_url"),
            "accessible": True,
            "status": "OK",
            "description": data.get("description"),
            "license": (data.get("license") or {}).get("spdx_id"),
            "stars": data.get("stargazers_count"),
            "default_branch": data.get("default_branch"),
            "pushed_at": data.get("pushed_at"),
        }
    except Exception as exc:
        return {"repo": full_name, "platform": "GitHub", "accessible": False, "status": f"ERROR: {exc}"}


def search_zenodo(query: str, size: int = 5) -> list[dict[str, Any]]:
    try:
        status, data = _get_json("https://zenodo.org/api/records", params={"q": query, "size": size, "type": "dataset"})
        if status != 200 or not data:
            return []
        hits = []
        for item in data.get("hits", {}).get("hits", []):
            meta = item.get("metadata") or {}
            lic = (meta.get("license") or {}).get("id")
            hits.append({
                "id": item.get("id"),
                "title": meta.get("title"),
                "doi": item.get("doi"),
                "license": lic,
                "access_right": meta.get("access_right"),
                "url": item.get("links", {}).get("self_html") or f"https://zenodo.org/records/{item.get('id')}",
            })
        return hits
    except Exception:
        return []


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "data_collection" / "discovery_results.json"

    print("=== Inspecting Hugging Face candidate datasets (with exact revision SHAs) ===")
    hf_results = []
    for repo_id in HF_CANDIDATES:
        info = inspect_hf_dataset(repo_id)
        hf_results.append(info)
        sha_short = (info.get("revision_sha") or "none")[:10]
        print(f"  [{info['status']}] {repo_id} | sha={sha_short} | lic={info.get('card_license')} | gated={info.get('gated')}")

    print("\n=== Inspecting GitHub candidate repositories ===")
    gh_results = []
    for repo in GITHUB_CANDIDATES:
        info = inspect_github_repo(repo)
        gh_results.append(info)
        print(f"  [{info['status']}] {repo} | lic={info.get('license')} | stars={info.get('stars')}")

    print("\n=== Searching Zenodo open dataset records ===")
    zenodo_hits: dict[str, list[dict[str, Any]]] = {}
    for q in ZENODO_QUERIES:
        hits = search_zenodo(q, size=5)
        zenodo_hits[q] = hits
        print(f"  Query '{q}': {len(hits)} records")

    payload = {
        "discovered_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_hf_inspected": len(hf_results),
        "total_github_inspected": len(gh_results),
        "total_zenodo_queries": len(zenodo_hits),
        "hf_candidates": hf_results,
        "github_candidates": gh_results,
        "zenodo_search_hits": zenodo_hits,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved discovery report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
