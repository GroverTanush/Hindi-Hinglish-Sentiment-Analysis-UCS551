# Dataset Catalog & Provenance Registry

**Discovery & Download Date:** 2026-12-24  
**Verification:** 17/17 downloaded files verified by SHA-256 (`data_collection/verify_downloads.py`).  
**Machine-readable manifest:** `data/dataset_manifest.csv`

---

## 1. Selected Core Datasets (Combined Core = 8,665 Unique Clean Samples)

### A. Hinglish YouTube Comments Sentiment Dataset (`shae2977_hinglish_youtube`) — **PRIMARY**
- **Original Author:** `shae2977` (Hugging Face Hub)
- **Source URL:** https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset
- **Original File:** `yt_hinglish_comments_dataset.csv` (320,623 bytes)
- **Original Sample Count:** 3,190 rows across 23 unique YouTube `video_id`s
- **Usable Clean Count:** **3,170 rows** (20 duplicates removed, incl. 1 conflicting-label key; 0 missing)
- **Language / Script:** Hinglish (Hindi–English code-mixed), 100% Roman script
- **Classes & Clean Distribution:** Negative: 1,420 (44.8%), Positive: 983 (31.0%), Neutral: 767 (24.2%)
- **Original Collection Methodology:** Collected by the dataset author from Indian general-entertainment YouTube videos (Bollywood, music, comedy, cooking), filtered to Roman-script Hinglish.
- **Original Annotation Methodology:** Manually annotated by a single annotator using Label Studio (no inter-annotator agreement score reported).
- **Licence:** `CC-BY-4.0`
- **Redistributable in ZIP:** **Yes** (with attribution)
- **Limitations:** Single annotator; entertainment domain bias; Neutral class underrepresented; no collection timestamps.
- **Project Role:** Primary benchmark for EDA, feature ablations, traditional ML tuning, all 6 scratch DNN optimizers, activation/LR/batch sweeps, hyperparameter tuning, regularization ablation, error analysis, and video-level grouped split check.

### B. SentiHin-2500 (`mlap_sentihin_2500`) — **SECONDARY (Generated-Origin Hindi)**
- **Original Author:** Aman Prakash (`MLap`, Hugging Face Hub)
- **Source URL:** https://huggingface.co/datasets/MLap/SentiHin-2500
- **Original File:** `train.csv` (247,676 bytes)
- **Original Sample Count:** 2,500 rows
- **Usable Clean Count:** **2,496 rows** (4 duplicates removed, incl. 2 conflicting-label keys; 0 missing)
- **Language / Script:** Hindi, 100% Devanagari script
- **Classes & Clean Distribution:** Positive: 955 (38.3%), Negative: 846 (33.9%), Neutral: 695 (27.8%)
- **Original Collection & Annotation Methodology:** **Synthetically generated** by the author using OpenAI GPT-4o and Claude 4 Sonnet via structured prompts; publisher reports all 2,500 rows were manually verified for correctness.
- **Licence:** `CC-BY-4.0`
- **Redistributable in ZIP:** **Yes** (with attribution)
- **Important Caveat:** **NOT naturally collected YouTube comments.** Kept explicitly tagged as `origin_type = llm_generated_verified_hindi`.
- **Project Role:** Independent Devanagari Hindi benchmark, Devanagari-vs-Roman script-shift experiment, and combined multilingual training.

### C. Hindi Sentiments (`iam_tsr_hindi_sentiments`, Stratified 3k Sample) — **SECONDARY (Translated-Origin Hindi)**
- **Original Author:** `iam-tsr` (Hugging Face Hub)
- **Source URL:** https://huggingface.co/datasets/iam-tsr/hindi-sentiments
- **Original File:** `indic_sentiment_data.csv` (58,039,757 bytes)
- **Original Sample Count:** 126,640 rows (columns: `eng_text`, `label`, `hindi_text`; 4,208 exact / 4,833 normalized duplicates in full corpus)
- **Label Mapping (verified from README + row inspection):** `0 = Neutral`, `1 = Positive`, `2 = Negative`
- **Usable Clean Sample Used:** **2,999 rows** (stratified 1,000/class sample filtered to 3–45 words with Devanagari script, deduplicated; 1 normalized duplicate removed)
- **Language / Script:** Hindi (Devanagari, paired with source `eng_text`)
- **Classes & Clean Sample Distribution:** Negative: 1,000, Neutral: 1,000, Positive: 999
- **Original Collection & Annotation Methodology:** English sentiment text paired with machine-translated Hindi text (note: translation artifacts exist — e.g., occasional Tagalog/non-English phrases transliterated phonetically into Devanagari).
- **Licence:** `MIT`
- **Redistributable in ZIP:** **Yes** (raw 58 MB CSV excluded from ZIP to keep submission compact; full download script included, cleaned 2,999-row sample bundled).
- **Project Role:** Independent translated-Hindi benchmark, paired English-vs-translated-Hindi experiment, and combined core dataset.

---

## 2. External Cross-Domain Evaluation Benchmark

### D. SemEval-2020 Task 9 SentiMix Hinglish (`RTT1/SentiMix`)
- **Original Shared Task Authors:** Patwa et al. (SemEval-2020 Task 9: SentiMix)
- **Mirror Source URL:** https://huggingface.co/datasets/RTT1/SentiMix
- **Files:** `train_14k_split_conll.txt`, `dev_3k_split_conll.txt`, `Hindi_test_unalbelled_conll_updated.txt`, `test_labels_hinglish.txt`
- **Original Counts:** Train 14,000 | Dev 3,000 | Test 3,000 (total 20,000 tweets)
- **Usable Clean Counts:** Train 13,679 | Dev 2,987 | Test **2,991** (0 overlap with YouTube Hinglish)
- **Test Class Distribution:** Neutral: 1,097 | Positive: 997 | Negative: 897
- **Language / Script:** Hinglish (code-mixed Hindi–English), Roman script (Twitter domain)
- **Licence:** `OpenRAIL` (Hugging Face community mirror of SemEval-2020 benchmark)
- **Redistributable in ZIP:** **No** (excluded from ZIP as conservative licensing precaution; exact reproducible acquisition script `data_collection/download_datasets.py` and source URL provided).
- **Project Role:** Strict external cross-domain evaluation (YouTube Hinglish ↔ Twitter Hinglish domain shift).

---

## 3. Inspected & Excluded Datasets

| Dataset | URL | License | Raw Rows | Reason Excluded |
|---|---|---|---:|---|
| `satyapal2240/Hindi-Sentiment-30K` | https://huggingface.co/datasets/satyapal2240/Hindi-Sentiment-30K | MIT | 30,000 (24k train) | **100.0% overlap** (24,000/24,000 train rows identical to `iam-tsr/hindi-sentiments`); excluding prevents silent train/test leakage. |
| `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` | https://huggingface.co/datasets/Abhishek4896/hindi-english-code-mixed-tweets-sentiment | MIT | 498 | **94% duplicate inflation** (468 exact duplicates; only 30 unique tweets repeated ~16×). |
| `ai4bharat/IndicSentiment` | https://huggingface.co/datasets/ai4bharat/IndicSentiment | Unspecified on HF card | Product reviews | Card lacked explicit license; already had well-licensed Hindi paired corpus (`iam-tsr`, MIT). |
| `shae2977/hinglish-youtube-comments-dataset` | HF API | — | — | Returned HTTP 401 (typoname referenced in README; active repo is `shae2977/hinglish-youtube-sentiments-dataset`). |
| `yj2773/hinglish11k-sentiment-analysis` | HF API | — | — | Returned HTTP 401 (requires auth/inaccessible). |
| `Seethal/sentiment_analysis_generic_dataset` | HF API | — | — | Returned HTTP 401 (requires auth/inaccessible). |
