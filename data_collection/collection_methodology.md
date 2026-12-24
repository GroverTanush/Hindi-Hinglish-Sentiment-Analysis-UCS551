# Data Collection Methodology

## 1. Ethical & Policy-Compliant Acquisition

This project follows strict academic and platform-compliance rules:

- **No YouTube scraping**: Neither YouTube web pages nor unofficial YouTube scraping libraries were used.
- **No browser automation or API bypassing**: All data were acquired exclusively through documented, public, unauthenticated Hugging Face Hub API endpoints and raw repository URLs.
- **No fabricated data**: Zero synthetic comments were generated or presented as real user comments.
- **No false authorship claims**: None of the external datasets are claimed as personally collected or manually annotated by the student. Original authors, annotation tools, and licenses are explicitly credited.
- **Provenance separation**: Real YouTube comments (`shae2977`), LLM-generated & manually verified Hindi sentences (`MLap/SentiHin-2500`), English-to-Hindi translated text (`iam-tsr/hindi-sentiments`), and Twitter Hinglish (`SemEval-2020 Task 9 SentiMix`) are strictly tagged with `source_dataset` and `origin_type` columns and evaluated separately before any combined experiment.

## 2. Reproducible Pipeline Scripts

All scripts reside in `data_collection/` and can be re-executed from scratch:

1. `discover_datasets.py`: Queries the Hugging Face Hub REST API and GitHub REST API to discover and inspect candidate Hindi/Hinglish sentiment datasets, checking accessibility, gating status, license cards, and README metadata. Output saved to `data_collection/discovery_results.json`.
2. `download_datasets.py`: Streams raw files directly from public Hugging Face `resolve/main` endpoints into `data/raw/` without modifying any original file, computing SHA-256 hashes and byte sizes in `data_collection/download_receipt.json`.
3. `verify_downloads.py`: Recomputes SHA-256 checksums and file sizes on disk and verifies 17/17 files match `download_receipt.json`.
4. `inspect_datasets.py`: Inspects actual CSV/CoNLL schemas, row counts, missing values, exact & normalized duplicates, label mappings, and detected scripts (Devanagari vs Roman vs Mixed), writing `data_collection/raw_inspection_report.json`.

## 3. Dataset Screening Criteria

Before accepting any source, we verified:
- Publicly downloadable without API keys, subscriptions, or gating (`HTTP 200`, `gated=False`).
- Explicit, compatible three-class sentiment labels (`Positive`, `Negative`, `Neutral`) — never mixing emotion labels as sentiment.
- Low duplicate inflation (rejected `Abhishek4896` because 468/498 rows were duplicates — only 30 unique tweets).
- Zero silent cross-dataset overlap (detected that `satyapal2240/Hindi-Sentiment-30K` is a 100.0% overlapping subset of `iam-tsr/hindi-sentiments` and excluded it to prevent leakage).
- Clear license and redistribution status (`CC-BY-4.0` and `MIT` datasets marked redistributable; `OpenRAIL` mirror `RTT1/SentiMix` kept as external benchmark reference only, not bundled in the ZIP).

## 4. Failed / Inaccessible Candidates Logged

During API discovery (2026-12-24), the following candidate repo IDs returned `HTTP 401` (not publicly accessible without authentication / renamed / deleted):
- `shae2977/hinglish-youtube-comments-dataset` (HTTP 401 — README typo; actual active repo is `shae2977/hinglish-youtube-sentiments-dataset`)
- `yj2773/hinglish11k-sentiment-analysis` (HTTP 401 — skipped)
- `Seethal/sentiment_analysis_generic_dataset` (HTTP 401 — skipped)

## 5. Processing & Anti-Leakage Controls

Raw files under `data/raw/` remain untouched. Cleaning, Unicode NFC normalization, URL/HTML stripping (preserving negations and emojis), duplicate & conflicting-label removal, and deterministic 70/15/15 stratified splitting are executed by `src/data_loader.py` (`RANDOM_SEED = 42`). Both exact normalized-text disjointness and YouTube `video_id`-level grouped isolation are asserted automatically.
