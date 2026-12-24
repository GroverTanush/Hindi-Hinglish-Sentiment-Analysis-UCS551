# Project Status — UCS551 Mini Project

**Status:** Complete & Verified  
**Last Updated:** 2026-12-24

- [x] Read full 8-page UCS551 assignment PDF and extract every requirement
- [x] Discover public Hindi/Hinglish datasets via Hugging Face & GitHub APIs (10+ repos inspected)
- [x] Download & SHA-256 verify 17 files across 6 datasets
- [x] Screen data quality (rejected `Abhishek4896` 94% dupes; excluded `satyapal2240` 100% overlap with `iam-tsr`)
- [x] Build clean processed datasets (3,170 YouTube Hinglish, 2,496 SentiHin-2500, 2,999 iam-tsr Hindi, 8,665 combined) + SemEval-2020 SentiMix external test (2,991)
- [x] Create leakage-free 70/15/15 stratified splits + YouTube video-level grouped split (16/3/4 videos)
- [x] Implement reusable Hindi/Hinglish preprocessing preserving negations & emojis
- [x] Implement BoW/TF-IDF (word, ngram, char, word+char), Chi-square, Mutual Information, TruncatedSVD, and PCA
- [x] Tune & evaluate Traditional ML models (KNN, DT, RF, NB, Complement NB, LR, calibrated SVM) with 5-fold CV
- [x] Implement pure-NumPy `ScratchDNN` (Random/Xavier/He, Sigmoid/Tanh/ReLU/Leaky ReLU, stable Softmax, CCE, manual backprop, mini-batch training)
- [x] Implement all 6 scratch optimizers (Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, Adam with bias correction)
- [x] Implement all 4 scratch regularizers (L1, L2, Inverted Dropout, Early Stopping)
- [x] Verify finite-difference gradient checks (`3.65e-10` to `1.62e-09` relative error) — 22/22 pytest passed
- [x] Run controlled experiments, random search (24 trials), regularization ablation, cross-domain shift, paired EN-vs-HI, and error analysis
- [x] Generate all 4 mandatory plots + 12 supplementary plots (16 PNGs total)
- [x] Build & execute all 7 Jupyter notebooks with real outputs and inline images
- [x] Build Streamlit demo application (`app.py`) supporting Romanized Hinglish & Devanagari Hindi
- [x] Write `DNN_IMPLEMENTATION_VERIFICATION.md`, `final_report.md`, `final_report.docx`, `references.md`, `DATASET_CATALOG.md`, `LICENSES_AND_ATTRIBUTION.md`, `REQUIREMENTS_TRACEABILITY.md`, `EXPERIMENT_LOG.md`
- [x] Create and verify `UCS551_Final_Submission.zip`
