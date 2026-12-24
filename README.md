# Hindi–Hinglish YouTube Comment Sentiment Analysis (UCS551 Mini Project)

Three-class sentiment classification (`Negative`, `Neutral`, `Positive`) comparing traditional Machine Learning algorithms (Scikit-learn) with a fully connected **Deep Neural Network implemented 100% from scratch in pure NumPy** (including manual backpropagation, six optimizers, and four regularization methods).

## Key Verified Results (YouTube Hinglish Test Set, n=476)

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Train Time |
|---|---:|---:|---:|---:|---:|
| **DNN – Adam (Pure NumPy Scratch)** | **0.6849** | **0.6686** | **0.6819** | 0.8131 | 1.62s |
| SVM (Calibrated LinearSVC) | 0.6912 | 0.6646 | 0.6835 | 0.8581 | 1.48s |
| Random Forest | 0.6891 | 0.6623 | 0.6810 | 0.8325 | 23.19s |
| Logistic Regression | 0.6870 | 0.6611 | 0.6813 | 0.8563 | 2.99s |
| DNN – Momentum (Scratch) | 0.6786 | 0.6611 | 0.6751 | 0.8127 | 1.11s |
| Complement NB | 0.6786 | 0.6548 | 0.6737 | 0.8323 | 1.08s |
| DNN – Mini-Batch GD (Scratch) | 0.6723 | 0.6543 | 0.6692 | 0.8109 | 1.05s |
| DNN – SGD (Scratch) | 0.6723 | 0.6541 | 0.6684 | 0.8116 | 4.56s |
| Naive Bayes | 0.6723 | 0.6473 | 0.6666 | 0.8375 | 1.10s |
| DNN – RMSProp (Scratch) | 0.6618 | 0.6429 | 0.6592 | 0.8047 | 1.33s |
| KNN | 0.6513 | 0.6303 | 0.6459 | 0.8069 | 5.77s |
| DNN – Best Random-Search Config | 0.6324 | 0.6193 | 0.6331 | 0.8152 | 0.83s |
| DNN – Batch GD (Scratch) | 0.5441 | 0.5354 | 0.5476 | 0.7422 | 0.87s |
| Decision Tree | 0.5294 | 0.5167 | 0.5314 | 0.6472 | 8.21s |

## Datasets (8,665 Core Clean Samples + 2,991 External Test)

- **Primary:** `shae2977/hinglish-youtube-sentiments-dataset` (CC-BY-4.0) — 3,170 clean Hinglish YouTube comments across 23 videos.
- **Secondary Hindi (Generated-Origin):** `MLap/SentiHin-2500` (CC-BY-4.0) — 2,496 clean Devanagari Hindi sentences (GPT-4o / Claude 4 Sonnet, manually verified by author).
- **Secondary Hindi (Translated-Origin):** `iam-tsr/hindi-sentiments` (MIT) — 2,999-row balanced Devanagari sample (with English pairs).
- **External Cross-Domain Test:** SemEval-2020 Task 9 SentiMix Hinglish (`RTT1/SentiMix`, OpenRAIL mirror) — 2,991 Twitter test tweets (excluded from ZIP bundle; reproducible via `data_collection/download_datasets.py`).

See `data/DATASET_CATALOG.md` and `LICENSES_AND_ATTRIBUTION.md` for full provenance, exclusions (`satyapal2240` 100% overlap, `Abhishek4896` 94% dupes), and licenses.

## Quickstart / Reproducible Commands

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Discover, download, verify, and inspect datasets
python data_collection/discover_datasets.py
python data_collection/download_datasets.py
python data_collection/verify_downloads.py
python data_collection/inspect_datasets.py

# 3. Clean, deduplicate, and create leakage-free splits
python -m src.data_loader

# 4. Run full automated pytest suite (incl. gradient checks & pure-NumPy compliance)
python -m pytest tests/test_all.py -v

# 5. Execute all experiments, ablations, error analysis, and plots
python main.py

# 6. Launch interactive Streamlit demo (supports Devanagari & Romanized input)
streamlit run app.py
```

## Project Layout

- `data/` — raw (redistributable), processed, splits, manifest, and catalog.
- `data_collection/` — reproducible API discovery, download, checksum verification, and inspection scripts.
- `src/` — preprocessing, feature extraction, data loader, traditional ML, pure-NumPy `ScratchDNN`, 6 scratch optimizers, 4 scratch regularizers, random search tuner, evaluation, and plotting.
- `notebooks/` — 7 executed Jupyter notebooks (`01_EDA.ipynb` to `07_Final_Evaluation.ipynb`).
- `results/` — 16 high-res PNG plots, CSV comparison tables, JSON metrics, and misclassified error analysis.
- `reports/` — `final_report.md`, `final_report.docx`, `DNN_IMPLEMENTATION_VERIFICATION.md`, and `references.md`.
- `models/` — saved vectorizers, SVD scalers, trained ML models, and `.npz`/`.json` scratch DNNs.
- `tests/` — 22 automated tests verifying every core component.
