---
license: cc-by-4.0
language:
- hi
- en
tags:
- hinglish
- youtube
- sentiment-analysis
pretty_name: b
size_categories:
- 1K<n<10K
---
# Hinglish YouTube Comments Sentiment Dataset

A manually annotated dataset of 3,190 Hinglish YouTube comments for 3-class sentiment classification. Hinglish is the code-mixed Hindi-English language used by hundreds of millions of Indians online — written in Roman script, mixing Hindi and English words fluidly within the same sentence.

This dataset was created because no sufficiently large, cleanly annotated Hinglish sentiment dataset existed for YouTube comment data specifically.

## Dataset details

| Property | Value |
|---|---|
| Total samples | 3,190 |
| Classes | Negative, Neutral, Positive |
| Language | Hinglish (code-mixed Hindi-English, Roman script) |
| Source | YouTube comments |
| Domain | Indian general entertainment (Bollywood, music, comedy, cooking) |
| Annotation tool | Label Studio |

## Class distribution

| Class | Count | Percentage |
|---|---|---|
| Negative | 1,427 | 44.73% |
| Neutral | 770 | 24.14% |
| Positive | 993 | 31.13% |


## Data collection

- Comments were scraped from YouTube videos in the Indian general entertainment space, including Bollywood, music, comedy, and cooking content.
- Comments were filtered to include only those written primarily in Roman script Hinglish. Pure English and pure Devanagari Hindi comments were excluded.

## Annotation

Annotation was done manually using [Label Studio](https://labelstud.io/). Each comment was labeled either Positive, Negative or Neutral.

## Usage

```python
from datasets import load_dataset

dataset = load_dataset("shae2977/hinglish-youtube-comments-dataset")
```

## Related model

A fine-tuned XLM-RoBERTa model trained on this dataset is available at:
[shae2977/xlm-roberta-hinglish-sentiment-analysis](https://huggingface.co/shae2977/xlm-roberta-hinglish-sentiment-analysis)

| Model | Weighted F1 |
|---|---|
| VADER (baseline) | 0.39 |
| XLM-RoBERTa (fine-tuned on this dataset) | 0.67 |

## Limitations

- Annotated by a single annotator — no inter-annotator agreement score available
- Domain is limited to general entertainment; may not generalize to sports, news, or politics
- Neutral class is underrepresented and harder to classify consistently
- No specific time period recorded for scraped comments

## Author

Created by [shae2977](https://huggingface.co/shae2977)