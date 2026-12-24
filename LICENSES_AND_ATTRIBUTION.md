# Licenses, Attribution, and Redistribution Policy

| Dataset | Creator / Source | Licence | Included in Git / ZIP? |
|---|---|---|---|
| **Hinglish YouTube Comments Sentiment Dataset** | `shae2977` — https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset | **CC-BY-4.0** | Yes (raw + processed) |
| **SentiHin-2500** | Aman Prakash (`MLap`, 2025) — https://huggingface.co/datasets/MLap/SentiHin-2500 | **CC-BY-4.0** | Yes (raw + processed) |
| **Hindi Sentiments (`iam-tsr`)** | `iam-tsr` — https://huggingface.co/datasets/iam-tsr/hindi-sentiments | **MIT** | Processed 2,999-row sample only (58 MB raw omitted; reproducible via `download_datasets.py`) |
| **SemEval-2020 Task 9 SentiMix (Hinglish)** | Patwa et al. (2020), ACL Anthology; mirror https://huggingface.co/datasets/RTT1/SentiMix | **OpenRAIL** (mirror) | **No** (excluded from Git & ZIP) |
| **Hindi-Sentiment-30K** | `satyapal2240` | **MIT** | Excluded (100% overlap with `iam-tsr`) |
| **Hindi-English Code-Mixed Tweets** | `Abhishek4896` | **MIT** | Rejected (only 30 unique tweets) |

## Software Libraries

- **NumPy** (BSD-3-Clause): exclusive backend for `src/neural_network.py`, `src/optimizers.py`, and `src/regularization.py`.
- **Scikit-learn** (BSD-3-Clause): used strictly for traditional ML Pipelines, TF-IDF/BoW vectorizers, feature selection, SVD/PCA, and metrics.
- Exact pinned versions recorded in `requirements.txt` from the isolated `.venv`.
