# Own YouTube Comment Collection Methodology (UCS551)

**Project:** Hindi–Hinglish YouTube Comment Sentiment Analysis Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch  
**Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`)  
**Group:** `3C51 (COE)`  
**Collection Status:** **NOT YET EXECUTED — blocked pending `YOUTUBE_API_KEY` and explicit policy approval.**

## 1. Authorized Acquisition Method
- Collector script: `data_collection/collect_youtube_comments.py`
- Endpoint: Official **YouTube Data API v3** `commentThreads.list` (`https://developers.google.com/youtube/v3/docs/commentThreads/list`)
- Strictly prohibited: HTML scraping, browser automation, `yt-dlp` comment extraction, undocumented APIs, CAPTCHA/login-wall bypasses.

## 2. Target Video & Sample Design
- **Videos:** 15–25 publicly available Indian videos spanning Entertainment, Music, Gaming, Education, Technology, Comedy, and Indian lifestyle (`data/own_collection/video_selection_template.json`).
- **Target size:** ~1,000 usable top-level comments (cap of 40–70 comments/video, configurable). Actual collected counts will be recorded honestly in `collection_summary.json` once run.
- **Overlap checking:** Normalized text is checked against `data/processed/youtube_hinglish_clean.csv`. Note: video-level overlap may be incomplete if the external dataset uses anonymized/different video IDs.

## 3. Minimum Required Fields & PII Masking
Collected strictly into `data/own_collection/private/` (gitignored):
`comment_id`, `video_id`, `video_topic`, `comment_text`, `comment_text_masked`, `published_at`, `retrieved_at`, `script_type`.
Commenter usernames, channel IDs, profile images, and URLs are **never** collected or stored. Emails, phone numbers, `@mentions`, and links are masked with `[EMAIL]`, `[PHONE]`, `[MENTION]`, and `[URL]` while preserving sentiment-bearing emojis and negations.

## 4. Filtering & Video-Group Disjoint Split
- Keeps Devanagari Hindi, Romanized Hinglish (lexicon-assisted so Latin-script Hindi is not dropped), and Hindi–English code-mixed text.
- Removes empty text, spam, exact/normalized duplicates, unusable link-only comments, and detectable overlap with existing datasets.
- Selects up to **500 random eligible comments** (fixed seed `42`) partitioned by **disjoint `video_id` groups**:
  - **Part A (`Part_A_Train`):** ~70% of usable samples from training video groups.
  - **Part B (`Part_B_HeldOut`):** ~30% of usable samples from completely separate held-out video groups (never used for training, feature selection, dimensionality reduction, or tuning).

## 5. Logging & Privacy
Operational logs (`collection_audit_log.json`, `collection_summary.json`) store aggregate counts, API request/quota counts, dates, and redacted error summaries only — zero raw comment text, zero PII, zero secrets.
