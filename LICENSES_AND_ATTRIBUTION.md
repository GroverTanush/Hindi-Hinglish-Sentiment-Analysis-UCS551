# Licenses, Attribution, and Redistribution Policy

This project strictly respects dataset licensing and gives full attribution to original creators. No external dataset is claimed to be personally collected or annotated by the student.

## Dataset Attributions

| Dataset | Creator / Citation | License | Included in ZIP? |
|---|---|---|---|
| **Hinglish YouTube Comments Sentiment Dataset** | `shae2977` — https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset | **CC-BY-4.0** | Yes (raw + processed) |
| **SentiHin-2500** | Aman Prakash (`MLap`, 2025) — https://huggingface.co/datasets/MLap/SentiHin-2500 | **CC-BY-4.0** | Yes (raw + processed) |
| **Hindi Sentiments (`iam-tsr`)** | `iam-tsr` — https://huggingface.co/datasets/iam-tsr/hindi-sentiments | **MIT** | Processed 2,999-row sample only (full 58 MB raw file omitted for ZIP size; reproducible download via `data_collection/download_datasets.py`) |
| **SemEval-2020 Task 9 SentiMix (Hinglish)** | Patwa et al. (2020), *SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets*, ACL Anthology; accessed via https://huggingface.co/datasets/RTT1/SentiMix | **OpenRAIL** (mirror) | **No** (not bundled; acquisition script & URL documented) |
| **Hindi-Sentiment-30K** | `satyapal2240` — https://huggingface.co/datasets/satyapal2240/Hindi-Sentiment-30K | **MIT** | Excluded (100% overlap with `iam-tsr`) |
| **Hindi-English Code-Mixed Tweets** | `Abhishek4896` — https://huggingface.co/datasets/Abhishek4896/hindi-english-code-mixed-tweets-sentiment | **MIT** | Rejected (only 30 unique rows) |

## Software Libraries

- **NumPy** (BSD-3-Clause) — exclusive backend for the scratch Deep Neural Network, backpropagation, all six optimizers, and all four regularization methods.
- **Scikit-learn** (BSD-3-Clause) — used **only** for traditional ML baselines (KNN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression, SVM), TF-IDF/BoW vectorizers, Chi-square/MI selection, SVD/PCA, and evaluation metrics.
- **SciPy**, **Pandas**, **Matplotlib**, **Seaborn**, **PyArrow**, **Joblib**, **Streamlit**, **pytest**, **python-docx**, **Requests**, **Jupyter/nbformat/nbconvert** — under their respective open-source licenses.

## Ethics Statement

All data come from publicly released research/open-data repositories. No user accounts were scraped, no private data or API credentials are stored in this project, and synthetic/translated provenance is transparently disclosed throughout the code and report.
