"""Discover and inspect public Hindi/Hinglish sentiment datasets via official APIs.

Uses only documented public APIs (Hugging Face Hub API and GitHub REST API).
Does NOT scrape YouTube or bypass any authentication/API restrictions.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

TIMEOUT = 20
USER_AGENT = "UCS551-MiniProject-DatasetDiscovery/1.0"
HEADERS = {"User-Agent": USER_AGENT}

HF_CANDIDATES = [
    "shae2977/hinglish-youtube-sentiments-dataset",
    "shae2977/hinglish-youtube-comments-dataset",
    "MLap/SentiHin-2500",
    "iam-tsr/hindi-sentiments",
    "yj2773/hinglish11k-sentiment-analysis",
    "ai4bharat/IndicSentiment",
    "Seethal/sentiment_analysis_generic_dataset",
]

HF_SEARCH_QUERIES = [
    "hinglish sentiment",
    "hindi sentiment",
    "sentimix",
    "hinglish youtube",
]

GITHUB_CANDIDATES = [
    "DianaHoefels/SemEval-2020-Task-9",
    "singhnivedita/SemEval2020-Task9",
    "asking28/sentimix2020",
    "vipul-khatana/Hinglish-Sentiment-Analysis",
    "nirantk/hindi2vec",
]


def inspect_hf_dataset(repo_id: str) -> dict[str, Any]:
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code != 200:
            return {"repo_id": repo_id, "status": f"HTTP {resp.status_code}", "accessible": False}
        data = resp.json()
        card = data.get("cardData") or {}
        siblings = [
            {"rfilename": s.get("rfilename"), "size": s.get("size")}
            for s in data.get("siblings", [])
        ]
        # Fetch README snippet if available
        readme_text = ""
        try:
            r2 = requests.get(
                f"https://huggingface.co/datasets/{repo_id}/raw/main/README.md",
                headers=HEADERS,
                timeout=TIMEOUT,
            )
            if r2.status_code == 200:
                readme_text = r2.text[:2500]
        except Exception:
            pass
        return {
            "repo_id": repo_id,
            "accessible": True,
            "status": "OK",
            "author": data.get("author"),
            "downloads": data.get("downloads"),
            "likes": data.get("likes"),
            "gated": data.get("gated", False),
            "license": card.get("license") or data.get("tags", []),
            "card_license": card.get("license"),
            "language": card.get("language"),
            "tags": data.get("tags", [])[:20],
            "files": siblings,
            "readme_excerpt": readme_text,
        }
    except Exception as exc:
        return {"repo_id": repo_id, "accessible": False, "status": f"ERROR: {exc}"}


def search_hf_datasets(query: str, limit: int = 8) -> list[dict[str, Any]]:
    url = "https://huggingface.co/api/datasets"
    params = {"search": query, "limit": limit, "sort": "downloads", "direction": -1}
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code != 200:
            return []
        items = resp.json()
        return [
            {
                "id": it.get("id"),
                "downloads": it.get("downloads"),
                "likes": it.get("likes"),
                "gated": it.get("gated", False),
            }
            for it in items
        ]
    except Exception:
        return []


def inspect_github_repo(full_name: str) -> dict[str, Any]:
    url = f"https://api.github.com/repos/{full_name}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code != 200:
            return {"repo": full_name, "accessible": False, "status": f"HTTP {resp.status_code}"}
        data = resp.json()
        # List top-level contents
        contents_resp = requests.get(
            f"https://api.github.com/repos/{full_name}/contents",
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        top_files = []
        if contents_resp.status_code == 200:
            top_files = [
                {"name": c.get("name"), "type": c.get("type"), "size": c.get("size")}
                for c in contents_resp.json()
            ]
        return {
            "repo": full_name,
            "accessible": True,
            "status": "OK",
            "description": data.get("description"),
            "license": (data.get("license") or {}).get("spdx_id"),
            "stars": data.get("stargazers_count"),
            "default_branch": data.get("default_branch"),
            "top_contents": top_files,
        }
    except Exception as exc:
        return {"repo": full_name, "accessible": False, "status": f"ERROR: {exc}"}


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "data_collection" / "discovery_results.json"

    print("=== Inspecting Hugging Face candidate datasets ===")
    hf_results = []
    for repo_id in HF_CANDIDATES:
        info = inspect_hf_dataset(repo_id)
        hf_results.append(info)
        print(f"  [{info['status']}] {repo_id} | license={info.get('card_license')} | gated={info.get('gated')} | files={len(info.get('files', []))}")

    print("\n=== Searching Hugging Face for additional datasets ===")
    hf_search = {}
    for q in HF_SEARCH_QUERIES:
        hits = search_hf_datasets(q, limit=10)
        hf_search[q] = hits
        print(f"  Query '{q}': {len(hits)} results -> {[h['id'] for h in hits[:6]]}")

    print("\n=== Inspecting GitHub candidate repositories ===")
    gh_results = []
    for repo in GITHUB_CANDIDATES:
        info = inspect_github_repo(repo)
        gh_results.append(info)
        print(f"  [{info['status']}] {repo} | license={info.get('license')} | stars={info.get('stars')} | items={len(info.get('top_contents', []))}")

    payload = {
        "discovered_at_utc": datetime.now(timezone.utc).isoformat(),
        "hf_candidates": hf_results,
        "hf_search_hits": hf_search,
        "github_candidates": gh_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved discovery report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
