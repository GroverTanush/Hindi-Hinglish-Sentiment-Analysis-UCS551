# Experiment Log — UCS551 Audit Remediation

## Baseline Snapshot (Before Remediation)
- Preserved in `audit/baseline/` (58 files with SHA-256 hashes in `audit/baseline/baseline_manifest.json`) from commit `0d7a79d`.
- Confirmed issues: mini-batch L1/L2 gradient divided by `m` instead of `n_train`; Devanagari regex split matras; LR/BS sweeps overwrote He init with Xavier weights; incomparable train/val loss; Windows-only path join in `verify_downloads.py`; TF-IDF pre-fitted outside CV folds; per-optimizer tuned LRs; test-based ML selection and preprocessing ablation; hard-coded report metrics; SentiMix missing-file crash.

## Remediated Runs (Isolated `.venv`, Python 3.14.1, `RANDOM_SEED = 42`)

| Stage | Result | Key Verified Observations |
|---|---|---|
| Download & Verify | `17/17 verified, 0 failed` | POSIX paths in `download_receipt.json`; `.gitattributes` `data/raw/** -text`; path-traversal guard tested |
| `python -m src.data_loader` | `15/15 exact split match` | `audit/split_comparison.json`: 0 added/removed samples across all 15 splits vs baseline |
| `pytest tests/test_all.py -v` | `31/31 PASSED` | Incl. L1/L2/combo uneven mini-batch weighted-average gradient tests, Hindi `"बहुत बढ़िया"`, comparable loss, traversal guard, raw-text Pipeline, search-space checks |
| Run 1 (`main.py`, 504.0s) | `EXIT=0` | `audit/run1/` snapshot saved |
| Run 2 (`main.py`, 498.0s) | `EXIT=0` | **`audit/reproducibility_check.json`: `all_non_time_identical = True`** across all CSV tables and JSON metrics |

## Key Before → After Highlights (Development-Exposed YouTube Split, n=476)

- **Logistic Regression (Pipeline vs old pre-fitted):** Macro F1 `0.6611 → 0.6859` (Acc `0.6870 → 0.7017`)
- **SVM (Pipeline, CV-selected best ML):** Macro F1 `0.6646 → 0.6646` (ROC-AUC OvR `0.8581`)
- **Random Forest (Pipeline):** Macro F1 `0.6623 → 0.6486`
- **Combined Core (8,665, Hindi tokenization fix):** SVM Macro F1 `0.6923 → 0.7073`; LR `0.6895 → 0.7022`
- **SentiHin-2500 (Devanagari fix):** SVM `0.9460 → 0.9492`; LR `0.9388 → 0.9414`
- **DNN Optimizers (fixed `lr=0.001` vs old per-opt LR):** Batch GD `0.5354 → 0.2903`, Mini-Batch GD `0.6543 → 0.5158`, SGD `0.6541 → 0.6575`, Momentum `0.6611 → 0.6624`, RMSProp `0.6429 → 0.6429`, Adam `0.6686 → 0.6686` (best on validation Macro F1)
- **DNN – Best Val Config (24-trial Random Search incl. L2 & dropout):** `0.6193 → 0.6444` (layers `[128, 64]`, ReLU, Random, RMSProp, `lr=0.01`, `bs=128`, `l2=7.0`, `dropout=0.3`)
- **Regularization Ablation (corrected `reg_samples=n_train`):** Baseline gap `+0.3663` (min val CE `0.8482`) → `L2(3.0) + Dropout(0.5) + ES` gap **`+0.2365`** (min val CE **`0.7798`**)
- **Preprocessing Ablation (moved to validation split):** Removing stopwords (keeping negations + emojis) `0.6783` val Macro F1 > default `0.6712` > stripping emojis `0.6489`
- **SentiMix status:** `executed` (local files present; excluded from Git/ZIP; pipeline skips cleanly if absent)
- **Phase 6 (Own YouTube API collection):** NOT performed (awaiting explicit user approval)
