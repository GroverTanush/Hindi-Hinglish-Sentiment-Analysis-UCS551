# Task 2 — Data Cleaning & EDA Report

## Raw Data Quality Audit

| Dataset | Raw Rows | Missing Text | Missing Label | Empty Text | Exact Dups | Norm Dups | Conflicting Keys |
|---|---:|---:|---:|---:|---:|---:|---:|
| `shae2977_hinglish_youtube` | 3,190 | 0 | 0 | 0 | 9 | 19 | 1 |
| `mlap_sentihin_2500` | 2,500 | 0 | 0 | 0 | 2 | 2 | 2 |
| `iam_tsr_hindi_sentiments_full` | 126,640 | 0 | 0 | 0 | 4,208 | 4,208 | 129 |

## Cleaning Decisions
- Cross-dataset duplicates removed in unified core: **0**
- YouTube Hinglish duplicates removed (incl. 1 conflicting key): **20**
- SentiHin-2500 duplicates removed (incl. 2 conflicting keys): **4**
- `iam-tsr` 3k sample duplicates removed: **1**
- All raw datasets under `data/raw/` remain untouched.

## 3-Way Stopword Ablation (Validation Set Only)
- Source: Curated project stopword lists (src/preprocessing.py v1.0) — Hindi, Hinglish, and English function words (protected negations: 50)

| Mode | Features | Val Acc | Val Macro F1 | Val Weighted F1 |
|---|---:|---:|---:|---:|
| No stopword removal (negations kept) | 11294 | 0.6800 | 0.6712 | 0.6811 |
| Hindi-only stopwords (negations kept) | 11294 | 0.6800 | 0.6712 | 0.6811 |
| Language-aware HI+Hinglish+EN (negations kept) | 9511 | 0.6884 | 0.6783 | 0.6888 |

## 10 Mandatory EDA Plots Generated (`results/eda/`)

- `eda_01_class_distribution.png`
- `eda_02_missing_values.png`
- `eda_03_duplicate_statistics.png`
- `eda_04_comment_length_distribution.png`
- `eda_05_word_and_bigram_frequency.png`
- `eda_06_sentiment_specific_words.png`
- `eda_07_language_distribution.png`
- `eda_08_script_distribution.png`
- `eda_09_emoji_distribution.png`
- `eda_10_dataset_sample_distribution.png`
