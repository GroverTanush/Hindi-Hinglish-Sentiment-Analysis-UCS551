# Dataset Catalog & Provenance Registry

**Last Verified:** 2026-12-24 (via `.venv` + cross-platform `data_collection/verify_downloads.py`)  
**Machine-readable manifest:** `data/dataset_manifest.csv`  
**Raw integrity protection:** `.gitattributes` sets `data/raw/** -text` so Git never alters line endings in raw data files.

> **Disclosure on Evaluation Split Exposure:** `youtube_test.csv` (n=476) was examined in an earlier development session prior to the audit remediation pass. It is therefore documented as **development-exposed / exploratory**, not a statistically untouched final holdout. No new tuning or model selection used `youtube_test.csv`.

---

## 1. Selected Core Datasets (Combined Core = 8,665 Unique Clean Samples)

### A. Hinglish YouTube Comments Sentiment Dataset (`shae2977_hinglish_youtube`) — **PRIMARY**
- **Original Author:** `shae2977` (Hugging Face Hub)
- **Source URL:** https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset
- **Original File:** `yt_hinglish_comments_dataset.csv` (320,623 bytes)
- **Original / Usable Count:** 3,190 raw → **3,170 clean** (20 duplicates removed, incl. 1 conflicting-label key; 0 missing; 23 unique `video_id`s)
- **Language / Script:** Hinglish (Hindi–English code-mixed), Roman script
- **Clean Class Distribution:** Negative: 1,420 (44.8%), Positive: 983 (31.0%), Neutral: 767 (24.2%)
- **Original Collection & Annotation:** Per the published dataset card, comments were **scraped by the original dataset author** from Indian general-entertainment YouTube videos and **manually labelled by a single annotator** using Label Studio (no inter-annotator agreement score). **Neither collected nor annotated by the student.**
- **Licence:** `CC-BY-4.0`
- **Redistributable in ZIP / Git:** **Yes** (with attribution)

### B. SentiHin-2500 (`mlap_sentihin_2500`) — **SECONDARY (Generated-Origin Hindi)**
- **Original Author:** Aman Prakash (`MLap`, Hugging Face Hub)
- **Source URL:** https://huggingface.co/datasets/MLap/SentiHin-2500
- **Original File:** `train.csv` (247,676 bytes)
- **Original / Usable Count:** 2,500 raw → **2,496 clean** (4 duplicates removed, incl. 2 conflicting-label keys; 0 missing)
- **Language / Script:** Hindi, Devanagari script
- **Clean Class Distribution:** Positive: 955 (38.3%), Negative: 846 (33.9%), Neutral: 695 (27.8%)
- **Original Collection & Annotation:** Per repository documentation, text was **synthetically generated using OpenAI GPT-4o and Claude 4 Sonnet** and reported as manually verified by the author. **NOT naturally collected YouTube comments.**
- **Licence:** `CC-BY-4.0`
- **Redistributable in ZIP / Git:** **Yes** (with attribution)

### C. Hindi Sentiments (`iam_tsr_hindi_sentiments`, Stratified 3k Sample) — **SECONDARY (Translated-Origin Hindi)**
- **Original Author:** `iam-tsr` (Hugging Face Hub)
- **Source URL:** https://huggingface.co/datasets/iam-tsr/hindi-sentiments
- **Original File:** `indic_sentiment_data.csv` (58,039,757 bytes; 126,640 rows)
- **Label Mapping (README verified):** `0 = Neutral`, `1 = Positive`, `2 = Negative`
- **Clean Sample Used:** **2,999 rows** (balanced 1,000/class stratified sample, 3–45 words, Devanagari, deduplicated)
- **Origin Caveat:** English-to-Hindi **machine-translated text** with occasional transliteration artifacts; **NOT naturally authored Hindi YouTube comments.**
- **Licence:** `MIT`
- **Redistributable in ZIP / Git:** Cleaned 2,999-row sample included; full 58 MB raw file excluded (reproducible via `data_collection/download_datasets.py`).

---

### D. Newly Acquired Additional Open-Licensed Sources (Task 1 Expansion)

#### D1. Zenodo 2841848 — YouTube Cookery Channels Viewers Comments in Hinglish (`odc-by`)
- **URL:** https://zenodo.org/records/2841848 (`record-2841848`)
- **Files:** `Nishafin.csv` (4,900 rows), `kabitakitchen.csv` (4,900 rows) — 9,800 raw Hinglish YouTube comments (zero usernames/channel IDs).
- **Original Labels:** 7 intent/topic categories (*Gratitude, About recipe, About video, Praising, Hybrid, Undefined, Suggestions/queries*) — **incompatible** with 3-class sentiment.
- **Project Role:** Original labels and comment IDs stripped; **100 clean unique comments** exported to `data/annotation_template.csv` for **blind dual human annotation** (`pages/1_Annotation_Tool.py`). Status: **`pending_human_input`**.
- **Licence / Redistribution:** `ODC-BY` (open access; excluded from default `data/raw/additional_sources` Git rule while clean 100-row template IS tracked).

#### D2. `Process-Venue/Movie_Review_Sentiment_Hindi` (`apache-2.0`)
- **URL:** https://huggingface.co/datasets/Process-Venue/Movie_Review_Sentiment_Hindi (pinned SHA `995ac397eabfb61f2063adff94a6036976b15b60`)
- **Count:** 1,000 double-annotated Hindi movie reviews (`Annotator_1`, `Annotator_2`, `IAA`, `Answer`).
- **Labels:** `सकारात्मक` (Positive: 444), `नकारात्मक` (Negative: 382), **`मिश्रित` (Mixed: 174 — NOT Neutral!)**.
- **Published Cohen's Kappa (computed from original annotator columns):** `0.5262` (credited strictly to `Process-Venue`, never to the student).
- **Project Role:** Reference-only corpus demonstrating real dual-annotator IAA; NOT merged into the `Neg/Neu/Pos` sentiment set because `Mixed != Neutral`.

---

## 2. Optional External Cross-Domain Benchmark

### D. SemEval-2020 Task 9 SentiMix Hinglish (`RTT1/SentiMix`)
- **Original Shared Task Authors:** Patwa et al. (2020)
- **Mirror Source URL:** https://huggingface.co/datasets/RTT1/SentiMix
- **Domain:** Twitter (code-mixed Roman Hinglish) — different platform and collection methodology from YouTube.
- **Clean Counts (when downloaded locally):** Train 13,679 | Dev 2,987 | Test 2,991 (0 overlap with YouTube clean).
- **Licence:** `OpenRAIL` (Hugging Face community mirror)
- **Redistributable in ZIP / Git:** **No** (excluded via `.gitignore` and `package_submission.py`). `src/data_loader.py` and `main.py` warn and skip SentiMix-dependent stages cleanly when these files are absent.

---

## 3. Inspected & Excluded Datasets

| Dataset | License | Raw Rows | Reason Excluded |
|---|---|---:|---|
| `satyapal2240/Hindi-Sentiment-30K` | MIT | 30,000 | 100.0% train overlap (24,000/24,000 rows identical to `iam-tsr/hindi-sentiments`). |
| `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` | MIT | 498 | 468 exact duplicates (only 30 unique tweets). |
| `ai4bharat/IndicSentiment` | Unspecified on card | — | Lacked explicit licence metadata on HF card. |
| `shae2977/hinglish-youtube-comments-dataset` | — | — | HTTP 401 (typoname; active repo is `shae2977/hinglish-youtube-sentiments-dataset`). |
| `yj2773/hinglish11k-sentiment-analysis` | — | — | HTTP 401. |
| `Seethal/sentiment_analysis_generic_dataset` | — | — | HTTP 401. |

---

## 4. Own YouTube Data API v3 Collection (Pending Permission & Key)

- **Registry:** `data/own_collection/dataset_manifest.csv` and `data/own_collection/{collection_methodology,annotation_guidelines,annotation_status,data_retention}.md`
- **Status:** `pending_policy_approval` — `YOUTUBE_API_KEY` not configured locally (`0` comments collected, `0/300` annotated).
- **Redistribution:** Raw YouTube API comments, `.env`, private annotation progress, and API-derived model copies are **strictly excluded** from GitHub and `dist/UCS551_Final_Submission.zip`.
