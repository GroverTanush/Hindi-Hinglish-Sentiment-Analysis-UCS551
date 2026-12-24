# Experiment Log — UCS551 Mini Project

All experiments executed on **2026-12-24** with fixed `RANDOM_SEED = 42` in Python 3.14.1 (`numpy 2.3.5`, `scikit-learn 1.8.0`, `pandas 3.0.0`).

| Exp ID | Experiment | Dataset / Split | Key Real Finding |
|---|---|---|---|
| E01 | Dataset Discovery & Screening | HF Hub + GitHub APIs | Inspected 10+ repos; selected `shae2977` (CC-BY-4.0), `MLap/SentiHin-2500` (CC-BY-4.0), `iam-tsr` (MIT), `RTT1/SentiMix` (OpenRAIL external). Rejected `Abhishek4896` (468/498 dupes) & excluded `satyapal2240` (100% overlap with `iam-tsr`). |
| E02 | Download & Checksum Verification | 17 raw files | 17/17 files downloaded and SHA-256 verified (`verify_downloads.py`). |
| E03 | Cleaning & Split Integrity | Core 8,665 + Ext 2,991 | 0 train/val/test duplicate leakage asserted; YouTube video-level split disjoint (16/3/4 videos). |
| E04 | Unit Tests & Gradient Checking | `tests/test_all.py` | 22/22 passed; relative errors `3.65e-10` to `1.62e-09` across Sigmoid, Tanh, ReLU, Leaky ReLU, L1+L2+Dropout. |
| E05 | Feature Extraction Ablation | YouTube Val (n=475) | Word+Char TF-IDF (`0.6712`) > Char TF-IDF (`0.6608`) > BoW Word (`0.6551`). Chi2 k=2500 reached `0.6816` (-78% dims). SVD 250d retained 47% variance (`0.6479`). |
| E06 | Preprocessing Ablation | YouTube Test (n=476) | Keeping negations + emojis (`0.6776`) > removing stopwords (`0.6639`) > stripping emojis (`0.6569`). |
| E07 | Traditional ML Benchmark (5-fold CV) | YouTube Test (n=476) | SVM `0.6646`, RF `0.6623`, LR `0.6611`, CNB `0.6548`, NB `0.6473`, KNN `0.6303`, DT `0.5167` Macro F1. |
| E08 | 6 Scratch DNN Optimizers (Controlled) | YouTube Test (n=476) | Identical `[250,64,32,3]` init weights: **Adam `0.6686`** > Momentum `0.6611` > Mini-Batch GD `0.6543` > SGD `0.6541` > RMSProp `0.6429` > Batch GD `0.5354`. |
| E09 | Activation Comparison | YouTube Val (n=475) | ReLU `0.6495` ≈ Leaky ReLU `0.6483` > Tanh `0.6398` > Sigmoid `0.6368` (best calibrated min val loss `0.7877` for Sigmoid). |
| E10 | Initialization / LR / Batch Sweeps | YouTube Val (n=475) | Optimal `lr=0.001` (`0.6312`), `lr=0.1` collapsed (`0.1299`); `bs=32` best (`0.6312`). |
| E11 | Manual Random Search (24 trials) | YouTube Val → Test | Best val config: `[16]`, Leaky ReLU, He, RMSProp, `lr=0.0001`, `bs=64` (val F1 `0.6515`, test F1 `0.6193`, illustrating small-val overfitting noise). |
| E12 | Regularization Ablation | YouTube Val (n=475) | Baseline gap `+0.3663` (`1.000` vs `0.634`); L2+Dropout(0.3)+ES cut gap to `+0.2631` and lowered min val loss `0.8482 → 0.8037`. |
| E13 | Video-Level Grouped Generalization | 16 train → 4 test videos | Unseen-video LR Acc `0.7222`, Macro F1 `0.6889` — no video-ID memorization collapse. |
| E14 | Individual vs Combined Datasets | 4 datasets | SentiHin-2500 (LLM-gen) `0.9460` SVM F1 vs YouTube `0.6695` vs iam-tsr `0.5297`; Combined (8,665) LR `0.6895`, Scratch DNN `0.6722` (AUC `0.8554`). |
| E15 | Cross-Domain & Script Shift | YouTube ↔ SentiMix ↔ Hindi | YouTube → SentiMix `0.5440`; SentiMix → YouTube `0.4602`; Devanagari → Roman collapsed to `0.1581`; Roman → Devanagari collapsed to `0.1447`. |
| E16 | Paired EN vs Translated HI | `iam-tsr` 3k sample | Original English `0.5886` F1 vs Translated Hindi `0.5316` F1 (-5.7 F1 translation loss). |
| E17 | Error Analysis | YouTube Test (n=476) | SVM: 147 errors (30.9%); DNN: 175 errors (36.8%). Dominant causes: neutral ambiguity, code-mixing, emoji ambiguity, negation, sarcasm. |
