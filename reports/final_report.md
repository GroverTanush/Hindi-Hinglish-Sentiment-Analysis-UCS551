# Hindi–Hinglish YouTube Comment Sentiment Analysis Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch

**Course:** UCS551 — Conversational AI: Accelerated Data Science  
**Project Level:** Third-Year B.Tech Computer Science & Engineering Mini Project  
**Submitted by:**  
- **Tanush Grover** – `1024030666`  
- **Krish Agrawal** – `1024031155`  
**Group:** `3C51 (COE)`  
**Run Timestamp (UTC):** 2026-12-24T10:21:05.710569+00:00  
**Python Version:** 3.14.1  

---

## 1. Abstract

This project implements and evaluates a three-class sentiment classification pipeline (`Negative`, `Neutral`, `Positive`) for code-mixed Hinglish (Roman script) and Hindi (Devanagari script) text. Datasets were obtained from public Hugging Face repositories rather than scraped directly by this project. The primary benchmark contains 3,170 deduplicated Hinglish YouTube comments from `shae2977/hinglish-youtube-sentiments-dataset` (CC-BY-4.0), accompanied by two clearly separated Devanagari Hindi corpora—SentiHin-2500 (2,496 LLM-generated, author-verified sentences; CC-BY-4.0) and a balanced 2,999-row sample of `iam-tsr/hindi-sentiments` (translated origin; MIT). We compare seven leakage-safe Scikit-learn `Pipeline` baselines tuned via 5-fold cross-validation against a configurable feedforward Deep Neural Network implemented **exclusively in NumPy**, with corrected full-dataset regularization scaling (`reg_samples=n_train`), manual backpropagation verified by finite-difference gradient checking (relative errors `3.65e-10` to `1.62e-09`, all passed: `True`), six scratch optimizers under a fixed learning-rate policy (`lr=0.001`), and four scratch regularization methods. On the development-exposed YouTube evaluation split (n=476), the CV-selected traditional ML pipeline (`SVM`, Macro F1=0.6646) outperformed the validation-selected scratch DNN (`DNN – Best Val Config`, Macro F1=0.6444) by 0.0202 Macro F1. Note that `youtube_test.csv` (n=476) was exposed during earlier development iterations and is therefore reported as an exploratory evaluation rather than a statistically untouched final holdout; small metric differences on n=476 samples are not claimed to be statistically significant.

## 2. Introduction

Online Indian commentary frequently blends Hindi vocabulary and grammar with English words written in the Roman script (Hinglish), alongside Devanagari Hindi, informal spelling variations, slang, and emojis. This project studies traditional ML baselines and a handwritten pure-NumPy DNN on the same preprocessed splits to analyze feature engineering, optimization behavior, regularization, overfitting, and domain/script transfer.

## 3. Problem Statement

Given a short Hindi or Hinglish text comment, predict one of three sentiment classes: `Negative` (0), `Neutral` (1), or `Positive` (2), while rigorously investigating mathematical correctness, leakage safety, optimization dynamics, and generalization limits.

## 4. Objectives

1. Document dataset provenance, licences, and data-quality screening transparently.
2. Build a reproducible, leakage-free preprocessing and splitting pipeline preserving negations, Devanagari combining marks, and emojis.
3. Compare BoW vs. TF-IDF, word vs. character N-grams, feature selection (Chi-square, Mutual Information), and dimensionality reduction (TruncatedSVD, PCA) on validation data.
4. Train and tune KNN, Decision Tree, Random Forest, Naive Bayes, Complement NB, Logistic Regression, and calibrated SVM inside leakage-safe Scikit-learn `Pipeline`s.
5. Implement and verify a pure-NumPy DNN, six optimizers, and four regularizers from scratch.
6. Analyze overfitting, cross-domain/script shift, and actual misclassifications honestly.

## 5. Motivation

Building the neural network directly in NumPy eliminates black-box frameworks and forces exact verification of forward propagation, analytical derivatives, full-batch vs. mini-batch regularization scaling, optimizer state updates, and regularization trade-offs.

---

## 6. Dataset Sources

| Dataset | Role | License | Clean Usable | Origin / Script |
|---|---|---|---:|---|
| `shae2977/hinglish-youtube-sentiments-dataset` | Primary | CC-BY-4.0 | **3,170** | Scraped & single-annotator-labelled by original author (Roman Hinglish) |
| `MLap/SentiHin-2500` | Secondary | CC-BY-4.0 | **2,496** | LLM-generated (GPT-4o / Claude 4 Sonnet) + author-verified (Devanagari Hindi) |
| `iam-tsr/hindi-sentiments` | Secondary | MIT | **2,999** (sample) | English-to-Hindi translated corpus with EN pairs (Devanagari Hindi) |
| `RTT1/SentiMix` (SemEval-2020 Task 9) | External (optional) | OpenRAIL mirror | See status below | Twitter Hinglish (Roman); excluded from ZIP & Git |

SemEval-2020 SentiMix (Twitter) cross-domain experiment status: `executed`.

Excluded during screening: `satyapal2240/Hindi-Sentiment-30K` (100% train overlap with `iam-tsr/hindi-sentiments`) and `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` (468/498 exact duplicates; only 30 unique tweets).

## 7. Data Acquisition Methodology & Own YouTube API Workflow

All existing benchmark files were fetched using documented public Hugging Face Hub endpoints via `data_collection/download_datasets.py`, with `.gitattributes` disabling Git line-ending normalization (`data/raw/** -text`). File integrity and path safety (rejecting absolute paths and `..` traversal) are checked by `data_collection/verify_downloads.py`.

A compliant **own YouTube Data API v3** workflow has also been implemented and unit-tested with mocked API responses (zero scraping, zero `yt-dlp`, zero browser automation):
- Collector: `data_collection/collect_youtube_comments.py` (official `commentThreads.list` endpoint, minimum fields only, PII masking for emails/phones/mentions/URLs, Hindi/Hinglish filter preserving negations & emojis, video-group disjoint Part A ~200 / Part B ~100 split).
- Retention script: `data_collection/refresh_or_delete_api_data.py` (30-calendar-day raw data deadline warning & deletion, sanitized audit log).
- Annotation interface: `pages/1_Annotation_Tool.py` (blind Mode A human annotation + 100-row independent overlap Cohen's Kappa; Mode B strictly separated AI-label field).
- Before-and-after evaluation framework: `src/own_evaluation.py` (artifact hashing, frozen hyperparameter retraining on `orig_train + Part A`, disjoint Part B evaluation, aggregate-only error categories, honest Mode B AI-agreement labeling).
- **Current status:** Live collection is **NOT YET EXECUTED** (`0` comments collected, `0/300` labelled) — gated pending `YOUTUBE_API_KEY`, explicit Derived Metrics policy approval, and user choice of annotation mode (Mode A vs Mode B). Private API text and `.env` are gitignored and excluded from `dist/UCS551_Final_Submission.zip`.

## 8. Annotation Methodology

All labels are the **original published labels** of each source repository:
- **YouTube Hinglish (`shae2977`):** Manually annotated by the original dataset creator (single annotator, Label Studio) — **not** annotated by the student.
- **SentiHin-2500 (`MLap`):** Synthetically generated using LLMs according to its repository card and reported as manually verified by its author. Never described as natural YouTube comments.
- **Hindi Sentiments (`iam-tsr`):** Mapped per README (`0=Neutral, 1=Positive, 2=Negative`).
- **SentiMix (`SemEval-2020`):** Original shared-task crowdsourced labels on tweets.

## 9. Data Quality, Privacy and Exposure Disclosure

No private participant data or API credentials are stored. Conflicting labels on identical normalized text were removed prior to splitting. Importantly, `youtube_test.csv` (n=476) was inspected during earlier project development prior to this remediation pass; it is therefore classified as **development-exposed / exploratory**, not a statistically independent final holdout.

---

## 10. Exploratory Data Analysis (EDA)

- **YouTube Hinglish (3,170 clean rows, 23 videos):** Mean word length = 15.25 (median 11.0, max 279), 43.34% contain emojis. Class counts: {'Negative': 1420, 'Positive': 983, 'Neutral': 767}.
- **Combined Core (8,665 clean rows):** By source = {'shae2977_hinglish_youtube': 3170, 'iam_tsr_hindi_sentiments': 2999, 'mlap_sentihin_2500': 2496}; by script = {'Devanagari': 5419, 'Roman': 3172, 'Mixed': 74}; class counts = {'Negative': 3266, 'Positive': 2937, 'Neutral': 2462}.

## 11. Preprocessing, 3-Way Stopword & Validation-Only Ablations

Implemented in `src/preprocessing.py`: Unicode NFC normalization, HTML/URL/mention removal, hashtag retention, elongation collapsing, light Hinglish normalization, and preservation of negations (`nahi`, `nhi`, `नहीं`, `mat`, `not`) and emojis. Evaluated strictly on the **validation set** (never test):

| preprocessing_variant | val_acc | val_macro_f1 |
|---|---|---|
| Default (norm + keep neg + emojis, W+C) | 0.68 | 0.6712 |
| No Hinglish norm (keep neg + emojis, W+C) | 0.68 | 0.6714 |
| Remove stopwords (keep neg + emojis, W+C) | 0.6884 | 0.6783 |
| Strip emojis (keep stopwords, W+C) | 0.6568 | 0.6489 |
| Default + Word-only TF-IDF (1,2) | 0.6632 | 0.6526 |
| Default + Char-only TF-IDF (3,5) | 0.6674 | 0.6608 |

### 3-Way Stopword Ablation (Validation Set Only, Negations Protected)

| stopword_mode | vocab_features | val_accuracy | val_macro_f1 | val_weighted_f1 |
|---|---|---|---|---|
| No stopword removal (negations kept) | 11294 | 0.68 | 0.6712 | 0.6811 |
| Hindi-only stopwords (negations kept) | 11294 | 0.68 | 0.6712 | 0.6811 |
| Language-aware HI+Hinglish+EN (negations kept) | 9511 | 0.6884 | 0.6783 | 0.6888 |

## 12. Feature Extraction & Devanagari Tokenization

The multilingual token pattern was fixed to `r"(?u)[\w\u0900-\u0963\u0966-\u097F]+|[\U0001F300-\U0001FAFF\u2600-\u27BF]"` so Devanagari combining marks (matras), conjuncts, and nukta characters stay intact (verified by unit test: NFC `"बहुत बढ़िया"` → `["बहुत", "बढ़िया"]`).

## 13. Feature Selection & Dimensionality Reduction (Task 3 Full Validation Suite)

Full Task 3 comparison across BoW, TF-IDF, word/char N-grams, Chi-square, Mutual Information, Truncated SVD (`[50, 100, 200, 300]`), and standalone dense PCA on Chi2-500 (fixed `LogisticRegression` baseline; leakage-safe `MultinomialNB` Pipeline 5-fold CV Macro F1 = `0.5993`):

| category | config | n_features | sparsity_pct | memory_mb | explained_var | val_accuracy | val_macro_f1 |
|---|---|---|---|---|---|---|---|
| BoW vs TF-IDF | BoW Word (1,1) | 2433 | 99.52 | 0.307 | — | 0.6632 | 0.6551 |
| Word vs Char N-grams | BoW Word (1,2) | 5294 | 99.69 | 0.4217 | — | 0.6568 | 0.6455 |
| Word vs Char N-grams | BoW Char (3,5) | 12000 | 99.14 | 2.626 | — | 0.6442 | 0.6353 |
| BoW vs TF-IDF | TF-IDF Word (1,1) | 2433 | 99.52 | 0.307 | — | 0.6547 | 0.6471 |
| Word vs Char N-grams | TF-IDF Word (1,2) | 5294 | 99.69 | 0.4217 | — | 0.6632 | 0.6526 |
| Word vs Char N-grams | TF-IDF Char (3,5) | 12000 | 99.14 | 2.626 | — | 0.6674 | 0.6608 |
| Combined | TF-IDF Word (1,2) + Char (3,5) | 11294 | 99.04 | 2.7583 | — | 0.68 | 0.6712 |
| Feature Selection | TF-IDF W+C + Chi2 (k=500) | 500 | 97.53 | 0.3217 | — | 0.6421 | 0.6404 |
| Feature Selection | TF-IDF W+C + Chi2 (k=1000) | 1000 | 98.25 | 0.4538 | — | 0.6653 | 0.6624 |
| Feature Selection | TF-IDF W+C + Chi2 (k=2500) | 2500 | 98.73 | 0.8179 | — | 0.6863 | 0.6816 |
| Feature Selection | TF-IDF W+C + MI (k=500) | 500 | 95.48 | 0.5824 | — | 0.6379 | 0.6343 |
| Feature Selection | TF-IDF W+C + MI (k=1000) | 1000 | 96.77 | 0.829 | — | 0.6589 | 0.6554 |
| Feature Selection | TF-IDF W+C + MI (k=2500) | 2500 | 97.86 | 1.3656 | — | 0.6758 | 0.6703 |
| Dimensionality Reduction | TruncatedSVD (50d) | 50 | 0.0 | 0.8465 | 0.1781 | 0.6232 | 0.618 |
| Dimensionality Reduction | TruncatedSVD (100d) | 100 | 0.0 | 1.693 | 0.2782 | 0.6358 | 0.631 |
| Dimensionality Reduction | TruncatedSVD (200d) | 200 | 0.0 | 3.3859 | 0.4201 | 0.6484 | 0.6447 |
| Dimensionality Reduction | TruncatedSVD (300d) | 300 | 0.0 | 5.0789 | 0.5226 | 0.6547 | 0.6512 |
| Dimensionality Reduction | PCA on Chi2-500 (50d) | 50 | 0.0 | 0.4232 | 0.687 | 0.5916 | 0.5922 |
| Dimensionality Reduction | PCA on Chi2-500 (100d) | 100 | 0.0 | 0.8465 | 0.8381 | 0.6337 | 0.6326 |
| Dimensionality Reduction | PCA on Chi2-500 (200d) | 200 | 0.0 | 1.693 | 0.9618 | 0.6379 | 0.6366 |

Task 1 provenance expanded to **14 investigated sources** (`data/data_sources.csv`), including `Process-Venue/Movie_Review_Sentiment_Hindi` (Apache-2.0, double-annotated, published Cohen's Kappa = `0.5262`, 3rd class `Mixed != Neutral`) and Zenodo `2841848` (ODC-BY, `100` unlabelled Hinglish YouTube cookery comments placed in `data/annotation_template.csv` — human annotation status: **`pending_human_input`**).

Observed validation findings: BoW Word (1,1) (0.6551) scored slightly higher than TF-IDF Word (1,1) (0.6471) on validation; combining word and character TF-IDF reached 0.6712. Character-level `TF-IDF Char (3,5)` scored 0.6608, and the highest validation configuration was `TF-IDF W+C + Chi2 (k=2500)` (`val_macro_f1=0.6816`, dims=2500).

---

## 14. Traditional Machine Learning Models (Leakage-Safe Pipelines)

All seven models (KNN, Decision Tree, Random Forest, Multinomial Naive Bayes, Complement NB, Logistic Regression, calibrated LinearSVC) were wrapped inside Scikit-learn `Pipeline([("tfidf", FeatureUnion(...)), ("model", estimator)])` so TF-IDF vocabulary and IDF weights fit **inside each CV training fold**. The model selected for error analysis using **mean CV Macro F1 on training folds only** is **`SVM`**.

## 15. Deep Neural Network Architecture (From Scratch)

Pure NumPy (`src/neural_network.py`, zero TensorFlow/Keras/PyTorch/JAX/MLPClassifier/autograd). Configurable `layer_sizes = [input_dim, ..., 3]`, Random/Xavier/He initializations, Sigmoid/Tanh/ReLU/Leaky ReLU, numerically stable Softmax, Categorical Cross-Entropy, and `.npz` + JSON serialization.

## 16. Forward Propagation & Loss Definitions

End-of-epoch monitoring separates the **optimization objective** (`train_objective_loss`: class-weighted CE + L1/L2) from **comparable diagnostic curves** (`train_loss` and `val_loss`: both unweighted data-only categorical cross-entropy without regularization).

## 17. Backpropagation, Regularization Scaling Fix & Gradient Checks

During mini-batch training, `backward(..., reg_samples=n_train)` divides L1 and L2 weight gradients by the full training-set size `n_train` (matching `compute_loss()`). Biases are unregularized in both loss and gradients. Unit tests confirm that the batch-size-weighted average of mini-batch gradients over uneven batches equals the full-batch gradient within `1e-10`. Central finite-difference checks (`epsilon=1e-6`, `tolerance=1e-5`):

| Config | Architecture | Checked | Rel Error | Max Abs Err | Passed |
|---|---|---|---|---|---|
| sigmoid | [5, 6, 4, 3] | 79 | 1.62e-09 | 2.23e-10 | True |
| tanh | [5, 6, 4, 3] | 79 | 7.79e-10 | 2.35e-10 | True |
| relu | [5, 6, 4, 3] | 79 | 6.08e-10 | 2.54e-10 | True |
| leaky_relu | [5, 6, 4, 3] | 79 | 6.49e-10 | 2.07e-10 | True |
| tanh + L1(0.02) + L2(0.05) + InvertedDropout(0.25, fixed mask) | [5, 6, 4, 3] | 79 | 3.65e-10 | 3.00e-10 | True |

## 18. Six Optimization Algorithms (Fixed Learning Rate Policy)

All six optimizers (`src/optimizers.py`) trained the identical `[250, 64, 32, 3]` architecture from independent deep copies of identical initial weights using a **declared fixed learning rate (`lr=0.001`)** without per-optimizer LR tuning. Update budgets are **inherently unequal** (Batch GD: 1 update/epoch; Mini-Batch/Momentum/RMSProp/Adam: 70 updates/epoch; SGD: 2,219 updates/epoch), so this is not an equal-compute benchmark. Best optimizer selected on **validation Macro F1**: **`DNN – Adam`**.

| model | learning_rate | batch_size | epochs | num_updates | val_macro_f1 | accuracy | macro_f1 | min_val_loss | loss_std_tail | training_time_sec |
|---|---|---|---|---|---|---|---|---|---|---|
| DNN – Batch GD | 0.001 | 2219 | 60 | 60 | 0.3122 | 0.3004 | 0.2903 | 1.2568 | 0.0003 | 0.7079 |
| DNN – SGD | 0.001 | 1 | 20 | 44380 | 0.6306 | 0.6765 | 0.6575 | 0.8265 | 0.0442 | 4.5374 |
| DNN – Mini-Batch GD | 0.001 | 32 | 60 | 4200 | 0.5151 | 0.5273 | 0.5158 | 0.9671 | 0.0035 | 1.037 |
| DNN – Momentum | 0.001 | 32 | 60 | 4200 | 0.6263 | 0.6786 | 0.6624 | 0.8484 | 0.012 | 1.1186 |
| DNN – RMSProp | 0.001 | 32 | 60 | 4200 | 0.6346 | 0.6618 | 0.6429 | 0.8381 | 0.0601 | 1.3546 |
| DNN – Adam | 0.001 | 32 | 60 | 4200 | 0.6431 | 0.6849 | 0.6686 | 0.8351 | 0.0132 | 1.5837 |

## 19. Controlled Systematic Experimentation & Limited Random Search

- **Activation Comparison (Validation):**

| activation | accuracy | macro_f1 | best_val_loss | training_time_sec | init |
|---|---|---|---|---|---|
| sigmoid | 0.6463 | 0.6368 | 0.7877 | 1.1842 | xavier |
| tanh | 0.6568 | 0.6398 | 0.8351 | 1.1774 | xavier |
| relu | 0.6589 | 0.6495 | 0.8597 | 1.0356 | he |
| leaky_relu | 0.6568 | 0.6483 | 0.8586 | 1.0895 | he |

- **Weight Initialization Comparison (Validation, ReLU + Adam):**

| initialization | val_accuracy | val_macro_f1 | min_val_loss | training_time_sec |
|---|---|---|---|---|
| random | 0.6695 | 0.6603 | 0.8175 | 0.9573 |
| xavier | 0.6379 | 0.6312 | 0.8527 | 0.9332 |
| he | 0.6589 | 0.6492 | 0.8597 | 0.9252 |

- **Learning Rate Sweep (Validation, genuine He init, Adam):**

| learning_rate | initialization | val_accuracy | val_macro_f1 | min_val_loss |
|---|---|---|---|---|
| 0.1 | he | 0.2421 | 0.1299 | 1.0735 |
| 0.01 | he | 0.5958 | 0.588 | 0.9061 |
| 0.001 | he | 0.6589 | 0.6492 | 0.8597 |
| 0.0001 | he | 0.6253 | 0.6175 | 0.8812 |

- **Batch Size Sweep (Validation, genuine He init, Adam lr=0.001):**

| batch_size | initialization | num_updates | val_accuracy | val_macro_f1 | training_time_sec |
|---|---|---|---|---|---|
| 16 | he | 5560 | 0.6484 | 0.6417 | 1.5396 |
| 32 | he | 2800 | 0.6589 | 0.6492 | 0.9282 |
| 64 | he | 1400 | 0.6547 | 0.6451 | 0.6894 |
| 128 | he | 720 | 0.6632 | 0.6542 | 0.479 |

- **Limited Random Search (24 trials, includes `l2_lambda` and `dropout_rate`):** Selected Trial 23 strictly on validation Macro F1 (tiebreak: min validation CE loss): `hidden_layers=[128, 64]`, `activation=relu`, `initialization=random`, `optimizer=rmsprop`, `lr=0.01`, `batch_size=128`, `l2_lambda=7.0`, `dropout_rate=0.3` (`val_macro_f1=0.6534`, `best_val_loss=0.7949`). This is a **limited Random Search**, not an exhaustive search over the entire combinatorial space.

## 20. Regularization Sweeps & Overfitting Analysis

Validation sweeps with corrected full-dataset regularization scaling (`reg_samples=n_train`):

| family | value | train_acc | val_acc | train_val_gap | val_macro_f1 | min_val_loss |
|---|---|---|---|---|---|---|
| L2 | 0.1 | 1.0 | 0.6084 | 0.3916 | 0.5942 | 0.8443 |
| L2 | 1.0 | 1.0 | 0.6253 | 0.3747 | 0.6095 | 0.8452 |
| L2 | 3.0 | 1.0 | 0.6589 | 0.3411 | 0.6487 | 0.8416 |
| L2 | 7.0 | 1.0 | 0.6505 | 0.3495 | 0.6363 | 0.8282 |
| L2 | 10.0 | 0.9982 | 0.6295 | 0.3687 | 0.6185 | 0.8236 |
| L1 | 0.01 | 1.0 | 0.6379 | 0.3621 | 0.6249 | 0.8463 |
| L1 | 0.1 | 1.0 | 0.6274 | 0.3726 | 0.6168 | 0.8442 |
| L1 | 0.7 | 1.0 | 0.6379 | 0.3621 | 0.6231 | 0.8319 |
| L1 | 1.0 | 0.9995 | 0.6211 | 0.3785 | 0.6087 | 0.8256 |
| Dropout | 0.1 | 1.0 | 0.6337 | 0.3663 | 0.6263 | 0.8405 |
| Dropout | 0.2 | 1.0 | 0.6211 | 0.3789 | 0.6102 | 0.8276 |
| Dropout | 0.3 | 0.9991 | 0.6358 | 0.3633 | 0.6254 | 0.8136 |
| Dropout | 0.4 | 0.9991 | 0.6358 | 0.3633 | 0.6224 | 0.8039 |
| Dropout | 0.5 | 0.9982 | 0.6674 | 0.3308 | 0.6574 | 0.7803 |

Validation-selected settings: `L1=0.01`, `L2=3.0`, `Dropout=0.5`. Regularization ablation (`[250, 128, 64, 3]`, Adam `lr=0.001`):

| setting | train_acc | val_acc | train_val_gap | val_macro_f1 | min_val_loss | epochs_run | best_epoch |
|---|---|---|---|---|---|---|---|
| None (Baseline) | 1.0 | 0.6337 | 0.3663 | 0.6217 | 0.8482 | 60 | — |
| L1 (0.01) | 1.0 | 0.6379 | 0.3621 | 0.6249 | 0.8463 | 60 | — |
| L2 (3) | 1.0 | 0.6589 | 0.3411 | 0.6487 | 0.8416 | 60 | — |
| Dropout (0.5) | 0.9982 | 0.6674 | 0.3308 | 0.6574 | 0.7803 | 60 | — |
| Early Stop | 0.954 | 0.6189 | 0.3351 | 0.6143 | 0.8482 | 12 | 4.0 |
| L2+Drop+ES | 0.8828 | 0.6463 | 0.2365 | 0.6395 | 0.7798 | 25 | 17.0 |

Unregularized baseline train–val accuracy gap: **`+0.3663`** (min val CE `0.8482`). Combined `L2+Drop+ES` gap: **`+0.2365`** (min val CE `0.7798`).

---

## 21. Experimental Setup

- **Environment:** Python `3.14.1`, isolated `.venv`, fixed `RANDOM_SEED = 42`.
- **Selection policy:** Train/validation/CV only; evaluation set (`youtube_test.csv`, n=476) never used for tuning or selection.
- **Metrics:** Accuracy, Macro/Weighted Precision/Recall/F1, Confusion Matrix, and **ROC-AUC OvR** (which measures **ranking/discrimination ability**, not probability calibration).

## 22. Evaluation Results (YouTube Hinglish Evaluation Split, n=476 — Development-Exposed)

| model | accuracy | precision_macro | recall_macro | macro_f1 | weighted_f1 | roc_auc_ovr | training_time_sec | inference_time_sec |
|---|---|---|---|---|---|---|---|---|
| KNN | 0.6471 | 0.6488 | 0.6038 | 0.6123 | 0.6352 | 0.8127 | 18.5694 | 0.101283 |
| Decision Tree | 0.5336 | 0.5442 | 0.5523 | 0.53 | 0.5357 | 0.6787 | 49.8232 | 0.057086 |
| Random Forest | 0.666 | 0.6557 | 0.6511 | 0.6486 | 0.6645 | 0.8314 | 58.7142 | 0.132852 |
| Naive Bayes | 0.6723 | 0.665 | 0.6394 | 0.6473 | 0.6666 | 0.8375 | 4.2349 | 0.056606 |
| Complement NB | 0.6807 | 0.6657 | 0.6532 | 0.6569 | 0.6765 | 0.8303 | 3.438 | 0.057511 |
| Logistic Regression | 0.7017 | 0.6878 | 0.6848 | 0.6859 | 0.7016 | 0.8562 | 14.8651 | 0.056334 |
| SVM | 0.6912 | 0.6924 | 0.6541 | 0.6646 | 0.6835 | 0.8581 | 9.9622 | 0.059137 |
| DNN – Batch GD | 0.3004 | 0.2938 | 0.2913 | 0.2903 | 0.3059 | 0.4742 | 0.7079 | 0.001697 |
| DNN – SGD | 0.6765 | 0.6653 | 0.6537 | 0.6575 | 0.6732 | 0.8135 | 4.5374 | 0.001771 |
| DNN – Mini-Batch GD | 0.5273 | 0.5152 | 0.5197 | 0.5158 | 0.5305 | 0.6991 | 1.037 | 0.001631 |
| DNN – Momentum | 0.6786 | 0.6675 | 0.6606 | 0.6624 | 0.6769 | 0.8146 | 1.1186 | 0.00179 |
| DNN – RMSProp | 0.6618 | 0.6508 | 0.6382 | 0.6429 | 0.6592 | 0.8047 | 1.3546 | 0.00177 |
| DNN – Adam | 0.6849 | 0.6794 | 0.6621 | 0.6686 | 0.6819 | 0.8131 | 1.5837 | 0.001901 |
| DNN – Best Val Config | 0.6555 | 0.6426 | 0.6469 | 0.6444 | 0.6565 | 0.8154 | 0.3775 | 0.001644 |

### Per-Dataset & Combined Benchmarks

| dataset | train_n | test_n | lr_test_acc | lr_test_macro_f1 | svm_test_acc | svm_test_macro_f1 |
|---|---|---|---|---|---|---|
| YouTube Hinglish (3,170) | 2219 | 476 | 0.6954 | 0.6799 | 0.687 | 0.6695 |
| SentiHin-2500 (2,496) | 1747 | 375 | 0.9413 | 0.9414 | 0.9493 | 0.9492 |
| iam-tsr Hindi Sample (2,999) | 2099 | 450 | 0.5356 | 0.5362 | 0.5311 | 0.532 |
| Combined Core (8,665) | 6065 | 1300 | 0.7038 | 0.7022 | 0.7108 | 0.7073 |

Combined Core Scratch DNN (`8,665` rows, `[250, 128, 64, 3]`, ReLU + L2=3.0 + Dropout=0.3 + Early Stopping): Accuracy = `0.6723`, Macro F1 = `0.667`, ROC-AUC OvR = `0.8598` (ranking/discrimination).

### Cross-Domain & Script-Shift Analysis

| train_domain | test_domain | test_n | accuracy | macro_f1 |
|---|---|---|---|---|
| YouTube Hinglish | SemEval-2020 SentiMix (Twitter) | 2991 | 0.5446 | 0.544 |
| SemEval-2020 SentiMix (Twitter) | YouTube Hinglish | 476 | 0.4622 | 0.4658 |
| SemEval-2020 SentiMix (Twitter) | SemEval-2020 SentiMix (in-domain) | 2991 | 0.6764 | 0.6799 |
| SentiHin-2500 (Devanagari) | iam-tsr Hindi (Devanagari) | 450 | 0.4111 | 0.3975 |
| iam-tsr Hindi (Devanagari) | SentiHin-2500 (Devanagari) | 375 | 0.4373 | 0.4127 |
| SentiHin-2500 (Devanagari) | YouTube Hinglish (Roman) | 476 | 0.3109 | 0.1581 |
| YouTube Hinglish (Roman) | SentiHin-2500 (Devanagari) | 375 | 0.2773 | 0.1447 |

### Unseen Video-Level Split & Paired EN/HI Comparison

- **YouTube Video-Level Grouped Split:** Train `16` videos (`2626` rows) → Eval `4` unseen videos (`306` rows): LR Accuracy = `0.7222`, Macro F1 = `0.6889`.
- **Paired EN vs. Translated HI (`iam-tsr`, 2,999 clean sample):** English Macro F1 = `0.5886` vs. Translated Hindi Macro F1 = `0.5427`.

## 23. Graphs and Tables

All 18 plots under `results/plots/` are generated from verified experimental outputs, including the 4 mandatory plots (`mandatory_01_optimizer_comparison.png`, `mandatory_02_overfitting_loss_curve.png`, `mandatory_03_activation_comparison.png`, `mandatory_04_ml_vs_dnn_comparison.png`), `optimizer_metrics_summary.png` (Validation Macro F1, training time, and unequal update counts), and `hyperparameter_search_results.png` (24-trial limited Random Search summary). Canonical tables include `results/tables/dnn_hyperparameter_search.csv` and `results/error_analysis/misclassified_samples.csv`.

## 24. Error Analysis (Actual Misclassified Samples)

- **CV-selected ML model (`SVM`):** 147/476 errors (30.9%). Tags: {'neutral_ambiguity': 87, 'hinglish_code_mixed': 83, 'emoji_present': 53, 'negation': 44, 'possible_sarcasm': 21, 'context_or_spelling_variation': 12, 'short_comment': 8}.
- **Val-selected Scratch DNN (`DNN – Best Val Config`):** 164/476 errors (34.4%). Tags: {'neutral_ambiguity': 99, 'hinglish_code_mixed': 92, 'emoji_present': 56, 'negation': 50, 'possible_sarcasm': 23, 'context_or_spelling_variation': 17, 'short_comment': 5}.

Sample real `SVM` misclassifications:

| original_text | true_label | pred_label | pred_confidence | error_tags |
|---|---|---|---|---|
| 1:13 me jo 1e:17ber:02020 hai, iska kuchh matlab hai, ya sirf glich hai? | Neutral | Negative | 0.4691 | neutral_ambiguity; hinglish_code_mixed |
| Cashew skip ker sak te he | Neutral | Positive | 0.411 | neutral_ambiguity |
| 00:02 nhi bhai mere hath me ho hathiyar hai 🌚 | Neutral | Negative | 0.4775 | negation; neutral_ambiguity; hinglish_code_mixed |
| 10 me se 100 number | Positive | Negative | 0.575 | context_or_spelling_variation |
| Gana sunkar jis jis ko Goosebumps 😢A gaye sirf vah like Karega😮❤Gane Ne faad ke Rakh Diya😂 | Positive | Negative | 0.5079 | negation; possible_sarcasm; emoji_present |
| Ek beti jo aap ki khud ki hain india Hemsworth nepotism 😂😂 | Negative | Neutral | 0.3914 | emoji_present; neutral_ambiguity; hinglish_code_mixed |
| Ka thor bhai jbse baal chote krwaye h tbse rote hi rhwe ho | Negative | Neutral | 0.5832 | neutral_ambiguity; hinglish_code_mixed |
| Mam mera chena chasni m boil kete time bikhar jata | Negative | Neutral | 0.5356 | negation; neutral_ambiguity |

## 25. Discussion

- **ML vs. Scratch DNN:** On the development-exposed YouTube evaluation split (n=476), the CV-selected traditional ML pipeline (`SVM`, Macro F1=0.6646) outperformed the validation-selected scratch DNN (`DNN – Best Val Config`, Macro F1=0.6444) by 0.0202 Macro F1.
- **Optimizer dynamics:** Under a single fixed learning rate (`lr=0.001`), `DNN – Adam` achieved the highest validation Macro F1 (`0.6431`). Because Batch GD, Mini-Batch GD, and SGD perform vastly different numbers of updates per epoch, these curves reflect both algorithmic dynamics and unequal update counts.
- **Regularization & overfitting:** After fixing mini-batch regularization scaling (`reg_samples=n_train`), the combined `L2+Drop+ES` setting changed the train–val gap from `+0.3663` to `+0.2365` and minimum validation CE from `0.8482` to `0.7798`.
- **Statistical caution:** Small differences on n=476 samples are not tested for formal statistical significance and should be interpreted cautiously.

## 26. Limitations

1. **YouTube dataset origin & annotator limit:** Scraped and manually labelled by the original dataset creator (`shae2977`, single annotator, no IAA), not by the student.
2. **Generated & translated Hindi corpora:** `SentiHin-2500` has LLM-generated origin (documentation states author-verified); `iam-tsr/hindi-sentiments` contains English-to-Hindi machine-translation artifacts. Neither represents naturally authored YouTube comments.
3. **Evaluation exposure:** `youtube_test.csv` (n=476) was examined during earlier development; results must be treated as development-exposed/exploratory.
4. **Domain/script shift:** Cross-script Devanagari ↔ Romanized transfer fails sharply without transliteration or multilingual pretraining.
5. **No PDF toolchain installed:** Report generated in Markdown and Word (`.docx`) formats.

## 27. Conclusion

This remediated project delivers a mathematically verified, pure-NumPy Deep Neural Network (with corrected full-dataset regularization scaling, verified gradient checks, comparable unweighted CE loss tracking, six optimizers, and four regularizers), leakage-safe raw-text Scikit-learn pipelines, executable notebooks, and transparent reporting grounded strictly in verified outputs.

## 28. Future Scope

- Collect a fresh, ethically consented or policy-compliant human-annotated YouTube evaluation set (Phase 6 — pending explicit approval).
- Add phonetic transliteration to bridge Devanagari and Romanized scripts.
- Use nested k-fold cross-validation for DNN tuning to reduce small-validation-set variance.

## 29. References

See `reports/references.md`.

## 30. Own YouTube Data API v3 Workflow, Annotation Mode & AI-Use Declaration

- **Project Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`.
- **Annotation Mode Selected:** **Mode A — Human annotation** (primary human annotator: Tanush / anonymized code `H1`, blind mode; optional 2nd independent human annotator pending confirmation).
- **Live Collection & Annotation Status:** `0` API comments collected, `0/500` labelled — gated pending `YOUTUBE_API_KEY` and explicit YouTube Derived Metrics & Data Storage policy approval.
- **Two-Pass AI Fallback (`src/own_annotation_qc.py`):** Implemented strictly as an optional workflow with Pass 1, Pass 2 (fresh shuffled context), Third Review adjudication, 10-point annotation quality checks, 50-sample blinded quality review, and AI-to-AI consistency terminology. **Zero AI labels have been placed in human annotator columns.**
- **Video-Group Split & Before-and-After Evaluation (`src/own_evaluation.py`):** Targets ~70% Part A (training video groups) / ~30% Part B (disjoint held-out video groups); supports baseline vs retrained comparison for both Scikit-learn pipelines and the pure-NumPy `ScratchDNN` without overwriting baseline artifacts.
- **Transparent AI-Use Declaration:** AI-assisted engineering tools were used during software scaffolding, documentation organization, and debugging. No AI tool fabricated dataset records, human annotations, metrics, or experimental outputs. Whenever AI annotation is discussed or optionally invoked (`Mode B`), it carries the explicit statement: *"No human ground truth was established for these AI-annotated comments. Results against these labels measure model agreement with AI annotations, not verified human sentiment accuracy."*
