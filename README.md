# Hindi–Hinglish YouTube Comment Sentiment Analysis (UCS551 Mini Project)

Three-class sentiment classification (`Negative`, `Neutral`, `Positive`) comparing leakage-safe traditional Machine Learning `Pipeline`s (Scikit-learn) with a fully connected **Deep Neural Network implemented 100% from scratch in pure NumPy** (corrected full-dataset regularization scaling, comparable unweighted cross-entropy loss monitoring, six optimizers, and four regularizers).

## Evaluation Notice

`youtube_test.csv` (`n=476`) was examined during earlier development iterations before this audit remediation pass. All metrics on that split are reported as **development-exposed / exploratory** rather than a statistically untouched final holdout. No new hyperparameter tuning or model selection used `youtube_test.csv`.

## Remediated Results (YouTube Hinglish Split, n=476 — Development-Exposed)

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR, ranking) | Train Time |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Pipeline) | **0.7017** | **0.6859** | **0.7016** | 0.8562 | 22.42s |
| DNN – Adam (Scratch, fixed lr=0.001) | 0.6849 | 0.6686 | 0.6819 | 0.8131 | 2.53s |
| SVM Calibrated (Pipeline, **CV-selected best ML**) | 0.6912 | 0.6646 | 0.6835 | **0.8581** | 15.50s |
| DNN – Momentum (Scratch, fixed lr=0.001) | 0.6786 | 0.6624 | 0.6769 | 0.8146 | 1.65s |
| DNN – SGD (Scratch, fixed lr=0.001) | 0.6765 | 0.6575 | 0.6732 | 0.8135 | 7.66s |
| Complement NB (Pipeline) | 0.6807 | 0.6569 | 0.6765 | 0.8303 | 5.44s |
| Random Forest (Pipeline) | 0.6660 | 0.6486 | 0.6645 | 0.8314 | 98.39s |
| Naive Bayes (Pipeline) | 0.6723 | 0.6473 | 0.6666 | 0.8375 | 6.72s |
| DNN – Best Val Config (24-trial Random Search) | 0.6555 | 0.6444 | 0.6565 | 0.8154 | 0.64s |
| DNN – RMSProp (Scratch, fixed lr=0.001) | 0.6618 | 0.6429 | 0.6592 | 0.8047 | 2.03s |
| KNN (Pipeline) | 0.6471 | 0.6123 | 0.6352 | 0.8127 | 28.61s |
| Decision Tree (Pipeline) | 0.5336 | 0.5300 | 0.5357 | 0.6787 | 77.05s |
| DNN – Mini-Batch GD (Scratch, fixed lr=0.001) | 0.5273 | 0.5158 | 0.5305 | 0.6991 | 1.61s |
| DNN – Batch GD (Scratch, fixed lr=0.001) | 0.3004 | 0.2903 | 0.3059 | 0.4742 | 1.02s |

*(Exact timings vary slightly across runs; all non-time metrics matched 100% between Run 1 and Run 2 — see `audit/reproducibility_check.json`.)*

## Datasets & Provenance

- **Primary:** `shae2977/hinglish-youtube-sentiments-dataset` (CC-BY-4.0) — 3,170 clean Hinglish YouTube comments (scraped & single-annotator-labelled by the original creator, **not** by the student).
- **Secondary (generated-origin):** `MLap/SentiHin-2500` (CC-BY-4.0) — 2,496 Devanagari Hindi sentences (LLM-generated via GPT-4o/Claude 4 Sonnet, author-verified).
- **Secondary (translated-origin):** `iam-tsr/hindi-sentiments` (MIT) — 2,999-row balanced Devanagari sample (58 MB raw excluded from Git/ZIP; reproducible via `download_datasets.py`).
- **Optional External Benchmark:** SemEval-2020 Task 9 SentiMix (`RTT1/SentiMix`, OpenRAIL mirror) — excluded from Git/ZIP; pipeline skips cleanly if absent.

## Reproducible Setup & Execution Order

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe data_collection/download_datasets.py
.\.venv\Scripts\python.exe data_collection/verify_downloads.py
.\.venv\Scripts\python.exe -m src.data_loader
.\.venv\Scripts\python.exe -m pytest tests/test_all.py -v
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\streamlit.exe run app.py
```
