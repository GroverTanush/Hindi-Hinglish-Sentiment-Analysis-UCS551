# Data Collection Methodology

## 1. Ethical & Policy-Compliant Acquisition

- **No YouTube scraping performed by this project.** Neither YouTube web pages nor unofficial scraping libraries were used.
- **Optional Phase 6 (Own YouTube Data API v3 Collection):** **NOT performed** — gated pending explicit student approval and policy review (30-day retention/derived-metrics policy).
- **Public repository acquisition:** All datasets were fetched via documented, unauthenticated Hugging Face Hub endpoints (`data_collection/download_datasets.py`).
- **Honest provenance:** The primary YouTube dataset (`shae2977`) documents in its own dataset card that its creator scraped and single-annotator-labelled those comments; this project uses its published CC-BY-4.0 release with full attribution and makes no claim of personal collection or annotation.

## 2. Reproducible Scripts & Cross-Platform Integrity

1. `data_collection/discover_datasets.py`: Queries Hugging Face Hub & GitHub REST APIs (`discovery_results.json`).
2. `data_collection/download_datasets.py`: Streams raw files directly into `data/raw/`, records SHA-256 hashes, byte counts, and **POSIX forward-slash relative paths** in `download_receipt.json`.
3. `data_collection/verify_downloads.py`: Normalizes both Windows (`\`) and POSIX (`/`) separators, rejects absolute paths and `..` path traversal escaping the repository root, and verifies byte lengths + SHA-256 hashes.
4. `.gitattributes`: Sets `data/raw/** -text` so Git never mutates raw dataset line endings on checkout.
5. `data_collection/inspect_datasets.py`: Reports actual schemas, missing values, duplicates, scripts, and sample rows (`raw_inspection_report.json`).

## 3. Graceful Optional Benchmark Handling

Because `RTT1/SentiMix` (`OpenRAIL` mirror) is excluded from Git and the final ZIP, both `src/data_loader.py` and `main.py` detect missing SentiMix files, emit an explicit `[WARN]` message, skip only SentiMix-dependent cross-domain pairs, record `"skipped_missing_files"`, and complete the rest of the pipeline cleanly.
