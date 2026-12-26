# Task 1 — Problem Definition & Data Collection Methodology

## 1. Problem Definition

This project solves **three-class sentiment classification** (`Negative`, `Neutral`, `Positive`) for **Hindi and Hinglish user comments**. Online Indian comments frequently blend Hindi vocabulary and grammar with English words in Roman script (*Hinglish*), alongside Devanagari Hindi, informal phonetic spellings (*accha/achha/acha*, *bohot/bht/bahut*, *nahi/nhi*), slang, code-switching, and sentiment-bearing emojis. Standard English sentiment tools and naive whitespace tokenizers miss Romanized Hindi vocabulary, negations, and Devanagari vowel signs (matras).

This motivates comparing:
1. Both **Devanagari** and **Romanized Hinglish** representations without translating everything into English.
2. **Bag of Words** vs. **TF-IDF**, and **word N-grams** vs. **character N-grams** (to test spelling-variation robustness).
3. **Feature selection** (Chi-square, Mutual Information) and **dimensionality reduction** (Truncated SVD, PCA) before feeding features into traditional ML models and a pure-NumPy Deep Neural Network.

Scope note: This project covers Hindi and Hindi–English code-mixed text (primarily entertainment YouTube comments, plus clearly separated Devanagari Hindi and optional Twitter Hinglish corpora). It does not claim to cover all Indian regional languages or dialects.

## 2. Ethical Collection, Web Scraping & YouTube API Policy

- **No YouTube website scraping**, browser automation, or unofficial scraping libraries were used.
- **Public repository downloads only:** Data were acquired through official, documented public REST APIs (Hugging Face Hub API, GitHub REST API, Zenodo REST API) via `data_collection/discover_datasets.py` and `data_collection/download_datasets.py`.
- **Web scraping policy:** Automated scraping is permitted only when `robots.txt`, Terms of Service, copyright, and academic redistribution permissions allow it, with honest User-Agent identification and rate limits. Login walls, CAPTCHAs, and anti-bot systems are never bypassed.
- **YouTube Data API v3 policy check:** Official documentation reviewed (`developer-policies`, `derived-metrics-policy`, `commentThreads/list`). While viewer sentiment analysis is a conditionally permitted derived-metric use case, raw API comment text remains subject to the **30-day refresh/deletion rule** and policy acceptance requirements. Because those permissions and retention terms have not been established for permanent GitHub/ZIP archival, **no YouTube Data API collection was performed**.
- **Privacy:** No commenter usernames, channel IDs, profile images, API keys, or personal identifiers are retained in processed datasets or committed to Git.

## 3. Reproducible Acquisition & Verification

1. `data_collection/discover_datasets.py` inspects >=11 Hugging Face repos, 3 GitHub repos, and Zenodo dataset queries, recording exact **commit revision SHAs** (`revision_sha`).
2. `data_collection/download_datasets.py` downloads files using **pinned source revisions** with retry/backoff and timeout handling, computes SHA-256 checksums, and records **POSIX relative paths** in `data_collection/download_receipt.json`.
3. `data_collection/verify_downloads.py` normalizes Windows/POSIX separators, blocks absolute paths and `..` traversal, and verifies file sizes + SHA-256 hashes.
4. `.gitattributes` sets `data/raw/** -text` so Git never modifies line endings inside raw datasets.
5. `data_collection/inspect_datasets.py` audits schemas, row counts, missing values, duplicates, scripts, and labels before building processed datasets.
