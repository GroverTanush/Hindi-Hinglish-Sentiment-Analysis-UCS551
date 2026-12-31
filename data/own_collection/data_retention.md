# Data Retention, Privacy & YouTube API Policy Compliance

**Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`  
**Official Policy References:**
- https://developers.google.com/youtube/terms/developer-policies
- https://developers.google.com/youtube/terms/derived-metrics-policy
- https://developers.google.com/youtube/data/v3/docs/commentThreads/list
- https://support.google.com/youtube/contact/yt_api_form

## 1. Core Retention & External AI Processing Rules
- **Default 30-Calendar-Day Rule:** Raw YouTube Data API v3 data (including comment text and comment identifiers) must be **refreshed or deleted within 30 calendar days** of retrieval.
- **Derived Metrics Exception (Up to 36 Calendar Months):** Viewer Sentiment Analysis is a recognized analytics category under the *Additional Policies for Derived Metrics and Data Storage* amendment — **only** after explicitly opting in via Google Cloud / Developer Policy configuration ("Analytics & Reporting" use case) and complying with periodic audit rules. Derived metrics must be clearly separated and labeled from raw YouTube API data.
- **External AI Processing Gate:** Sending YouTube API comment text to an external AI provider requires explicit permission (`YOUTUBE_EXTERNAL_AI_ALLOWED=true` checked by `check_external_ai_processing_gate()`). Do not transmit API text to disallowed providers.
- **Conservative Treatment of Row-Level Derived Data & Models:** This project does **not** assume that row-level comment annotations, comment-linked predictions, or model weights trained on API comment text qualify for 36-month retention. Unless explicitly authorized, they are kept private locally and purged alongside expired raw comments.

## 2. Hard Exclusion from GitHub & Submission ZIP
The following paths are **gitignored** and **excluded** from `dist/UCS551_Final_Submission.zip`:
- `.env` / `.env.local` (API keys & secrets)
- `data/own_collection/private/` (raw API comments, masked queues, row-level annotations)
- `data/annotation_progress/` (local annotator progress CSVs)
- `models/retrained_with_part_a/` (model artifacts derived from API comments, unless retention approval explicitly covers them)

## 3. Refresh & Deletion Procedure
Run regularly (and before the 30-day deadline):
```powershell
python data_collection/refresh_or_delete_api_data.py --mode dry-run
python data_collection/refresh_or_delete_api_data.py --mode delete-expired
python data_collection/refresh_or_delete_api_data.py --mode purge-all-private
```
The audit log `data/own_collection/retention_audit_log.json` records counts and UTC timestamps only — zero raw comment text or PII.
