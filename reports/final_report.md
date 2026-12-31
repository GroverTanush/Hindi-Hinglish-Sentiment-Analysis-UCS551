# Hindi–Hinglish YouTube Comment Sentiment Analysis Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch

**Course:** UCS551 — Conversational AI: Accelerated Data Science  
**Project Level:** Third-Year B.Tech Computer Science & Engineering Mini Project  
**Submitted by:**  
- **Tanush Grover** – `1024030666`  
- **Krish Agrawal** – `1024031155`  
**Group:** `3C51 (COE)`  
**Run Timestamp (UTC):** 2026-12-31T11:46:28.461813+00:00  
**Python Version:** 3.14.1  

---

## 1. Abstract

This project builds and evaluates a three-class sentiment classifier (`Negative`, `Neutral`, `Positive`) for Romanized Hinglish and Devanagari Hindi comments. Primary training and evaluation use 3,170 deduplicated Hinglish YouTube comments from `shae2977/hinglish-youtube-sentiments-dataset` (CC-BY-4.0), alongside two clearly separated Devanagari Hindi corpora: SentiHin-2500 (2,496 LLM-generated, author-verified sentences; CC-BY-4.0) and a balanced 2,999-row sample from `iam-tsr/hindi-sentiments` (English-to-Hindi translated; MIT). Seven Scikit-learn `Pipeline` classifiers tuned with 5-fold cross-validation are compared against a fully connected Deep Neural Network implemented **exclusively in NumPy**, with verified finite-difference gradients (`3.65e-10` to `1.62e-09`, all passed: `True`), six optimization algorithms under a fixed learning rate (`lr=0.001`), and four regularization methods. On the YouTube evaluation split (n=476), Logistic Regression achieved Macro F1=0.6859, the CV-selected SVM pipeline achieved Macro F1=0.6646 (ROC-AUC OvR=0.8581), DNN – Adam achieved Macro F1=0.6686, and the validation-selected random-search DNN (`DNN – Best Val Config`) achieved Macro F1=0.6444 (-0.0202 relative to SVM). Because `youtube_test.csv` (n=476) was inspected during earlier development, scores on that split are reported honestly as **development-exposed / exploratory** rather than an untouched final holdout.

## 2. Introduction

Indian social-media comments frequently mix Hindi grammar and vocabulary with English words written in the Roman alphabet (Hinglish), informal spellings (`nhi`, `bohot`, `accha`), slang, and emojis. Standard English-only pipelines struggle on these patterns. This study investigates feature representations, traditional ML baselines, a pure-NumPy neural network, optimization behavior, regularization, overfitting, and cross-domain/cross-script transfer.

## 3. Problem Statement

Given a short Hindi or Hinglish text comment, classify it into `Negative` (0), `Neutral` (1), or `Positive` (2), while systematically analyzing how preprocessing, features, dimensionality reduction, network design, optimizers, and regularization affect accuracy, convergence speed, stability, and generalization.

## 4. Objectives

1. Document dataset provenance, licences, annotation methods, and data-quality screening transparently.
2. Build a reproducible, leakage-free preprocessing and splitting pipeline that preserves negations, Devanagari vowel signs, and emojis.
3. Compare BoW, TF-IDF, word/character N-grams, Chi-square, Mutual Information, Truncated SVD, and PCA on validation data.
4. Train and tune KNN, Decision Tree, Random Forest, Naive Bayes, Complement NB, Logistic Regression, and calibrated SVM inside cross-validated Scikit-learn `Pipeline`s.
5. Implement and verify a configurable pure-NumPy DNN, six optimizers, and four regularization techniques from scratch.
6. Analyze overfitting, cross-domain/script shift, timing differences, and real misclassifications in plain English.

## 5. Motivation

Implementing backpropagation, optimization algorithms, and regularization directly in NumPy removes black-box abstractions and lets us verify exact gradients, mini-batch regularization scaling, optimizer dynamics, and overfitting behavior firsthand.

---

## 6. Dataset Sources and Provenance

| Dataset | Role | License | Clean Usable | Origin / Script |
|---|---|---|---:|---|
| `shae2977/hinglish-youtube-sentiments-dataset` | Primary | CC-BY-4.0 | **3,170** | Collected & single-annotator-labelled by original author (Roman Hinglish) |
| `MLap/SentiHin-2500` | Secondary | CC-BY-4.0 | **2,496** | Generated via GPT-4o/Claude 4 Sonnet & author-verified (Devanagari Hindi) |
| `iam-tsr/hindi-sentiments` | Secondary | MIT | **2,999** (sample) | English-to-Hindi translated corpus with EN pairs (Devanagari Hindi) |
| `RTT1/SentiMix` (SemEval-2020 Task 9) | External (optional) | OpenRAIL mirror | Status: `executed` | Twitter Hinglish (Roman); excluded from Git & ZIP |

Two additional open-licensed datasets were screened in Task 1 (`data/data_sources.csv` lists **14** total investigated sources):
- `Process-Venue/Movie_Review_Sentiment_Hindi` (Apache-2.0, 1,000 double-annotated reviews, published Cohen's Kappa = `0.5262`). Not merged into our 3-class sentiment set because its third class is `Mixed`, not `Neutral`.
- Zenodo Record `2841848` (ODC-BY, Hinglish YouTube cookery comments). Original 7 intent labels and comment IDs were stripped; **100 clean unlabelled comments** are stored in `data/annotation_template.csv` for future human annotation (`pending_human_input`).

Excluded during screening: `satyapal2240/Hindi-Sentiment-30K` (100% overlap with `iam-tsr/hindi-sentiments`) and `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` (468/498 exact duplicates; only 30 unique tweets).

## 7. Data Acquisition Methodology & Policy Status

All benchmark files were downloaded from documented public repositories via `data_collection/download_datasets.py`, verified with SHA-256 checksums (`data_collection/verify_downloads.py`), and protected from Git line-ending edits using `.gitattributes` (`data/raw/** -text`). No HTML scraping or unofficial comment-scraping libraries were used.

Regarding our **own fresh comment collection**: having a Google Cloud API key lets code call the YouTube Data API, **but an API key alone is not permission** for sentiment-analysis storage, AI annotation, training, or long-term retention under YouTube's Developer Policies and Derived Metrics Policy (which requires opt-in, compliance review, and 30-day refresh/deletion of raw comment text). Because that permission is not yet approved for this project, **zero YouTube API comments have been collected**. Instead, we prepared:
- A ready-to-run, policy-gated official API collector (`data_collection/collect_youtube_comments.py`) and 30-day deletion script (`data_collection/refresh_or_delete_api_data.py`).
- A **consented anonymous survey alternative** (`data/own_collection/consented_survey_guide.md` and blank `survey_responses_template.csv`) asking volunteers to contribute their own short Hindi/Hinglish comments with coursework consent and no names, emails, or contact details (`0` real responses collected so far; zero synthetic responses created).

## 8. Annotation Methodology

All labels in the benchmark experiments are the **original published labels** of each repository:
- **YouTube Hinglish (`shae2977`):** Single annotator (Label Studio) by the original dataset creator — **not** annotated by Tanush Grover or Krish Agrawal.
- **SentiHin-2500 (`MLap`):** Synthetically generated Hindi text reported as manually verified by its author.
- **Hindi Sentiments (`iam-tsr`):** Mapped per README (`0=Neutral`, `1=Positive`, `2=Negative`).
- **SentiMix (`SemEval-2020`):** Original shared-task crowdsourced labels on tweets.

For our own future collection (target **200 comments**; labels `Positive`, `Negative`, `Neutral`, `Exclude`), guidelines are written in `data/own_collection/annotation_guidelines.md`, and **Mode A (human annotation, primary annotator Tanush / anonymized code `H1`)** is selected. `Exclude` rows are kept and counted for transparency, then left out of training and evaluation.

## 9. Data Quality, Privacy and Evaluation Exposure

No personal identifiers, emails, phone numbers, or API keys are stored in the repository or submission archive. Duplicate and conflicting-label records were removed before splitting. Because `youtube_test.csv` (n=476) was viewed during earlier development before freezing the current pipeline, all metrics on that split are reported as **development-exposed / exploratory**, not as an untouched final holdout.

---

## 10. Exploratory Data Analysis (EDA)

- **YouTube Hinglish (3,170 clean rows, 23 videos):** Mean word length = 15.25 (median 11.0, max 279); 43.34% contain emojis. Class counts: {'Negative': 1420, 'Positive': 983, 'Neutral': 767}.
- **Combined Core (8,665 clean rows):** By source = {'shae2977_hinglish_youtube': 3170, 'iam_tsr_hindi_sentiments': 2999, 'mlap_sentihin_2500': 2496}; by script = {'Devanagari': 5419, 'Roman': 3172, 'Mixed': 74}; class counts = {'Negative': 3266, 'Positive': 2937, 'Neutral': 2462}.

[[FIG:eda_combined]]

[[FIG:eda_script]]

[[FIG:eda_emoji]]

## 11. Preprocessing & Stopword Ablation (Validation Set)

Preprocessing (`src/preprocessing.py`) applies Unicode NFC normalization, HTML/URL/mention removal, hashtag retention, elongation collapsing, light Hinglish normalization, and preserves negations (`nahi`, `nhi`, `नहीं`, `mat`, `not`) and emojis. Evaluated strictly on the **validation set**:

| preprocessing_variant | val_acc | val_macro_f1 |
|---|---|---|
| Default (norm + keep neg + emojis, W+C) | 0.68 | 0.6712 |
| No Hinglish norm (keep neg + emojis, W+C) | 0.68 | 0.6714 |
| Remove stopwords (keep neg + emojis, W+C) | 0.6884 | 0.6783 |
| Strip emojis (keep stopwords, W+C) | 0.6568 | 0.6489 |
| Default + Word-only TF-IDF (1,2) | 0.6632 | 0.6526 |
| Default + Char-only TF-IDF (3,5) | 0.6674 | 0.6608 |

### Three-Way Stopword Ablation (Validation Set Only)

| stopword_mode | vocab_features | val_accuracy | val_macro_f1 | val_weighted_f1 |
|---|---|---|---|---|
| No stopword removal (negations kept) | 11294 | 0.68 | 0.6712 | 0.6811 |
| Hindi-only stopwords (negations kept) | 11294 | 0.68 | 0.6712 | 0.6811 |
| Language-aware HI+Hinglish+EN (negations kept) | 9511 | 0.6884 | 0.6783 | 0.6888 |

In plain English: removing generic English/Hindi/Hinglish filler words while protecting negations slightly improved validation Macro F1 from `0.6712` to `0.6783`, whereas stripping emojis hurt performance noticeably (`0.6489`) because emojis carry direct sentiment cues in short YouTube comments.

## 12. Feature Extraction & Devanagari Tokenization

The multilingual regex token pattern `r"(?u)[\w\u0900-\u0963\u0966-\u097F]+|[\U0001F300-\U0001FAFF\u2600-\u27BF]"` keeps Devanagari combining marks (vowel signs), conjuncts, and nukta characters attached to their base word (unit test: NFC `"बहुत बढ़िया"` → `["बहुत", "बढ़िया"]`).

## 13. Feature Selection & Dimensionality Reduction

Comparison across BoW, TF-IDF, word/char N-grams, Chi-square, Mutual Information, Truncated SVD (`[50, 100, 200, 300]`), and standalone dense PCA on Chi2-500 (fixed Logistic Regression validation probe; leakage-safe `MultinomialNB` Pipeline 5-fold CV Macro F1 = `0.5993`):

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

[[FIG:feat_comp]]

[[FIG:task3_dr]]

**Plain-English takeaway:** BoW Word (1,1) (0.6551) scored slightly higher than TF-IDF Word (1,1) (0.6471) on validation, while Word+Char TF-IDF reached 0.6712. Character N-grams (`TF-IDF Char (3,5)`, `0.6608`) handle informal Hinglish spelling variations (`acha`/`achha`/`accha`) well. Selecting the top 2,500 Chi-square features gave the strongest validation score (`0.6816` in the main ablation table; `0.6816` in the Task 3 table). Compressing text into 50–300 Truncated SVD dimensions shrinks memory dramatically for the dense NumPy DNN, at the cost of losing rare word cues (retaining about 18%–52% of variance).

---

## 14. Traditional Machine Learning Models, Search Grids & CV Scores

All seven traditional ML models were wrapped inside Scikit-learn `Pipeline([("tfidf", FeatureUnion(...)), ("model", estimator)])` so TF-IDF vocabulary and IDF weights fit **inside each training fold** during 5-fold `StratifiedKFold` `GridSearchCV`. Best ML selection used mean CV Macro F1 on training folds only (`SVM`).

| Model | CV Search Grid | Best Params | Mean 5-Fold CV Macro F1 |
|---|---|---|---|
| KNN | n_neighbors: [3, 5, 7, 11, 15]; weights: ['uniform', 'distance']; metric: ['cosine', 'euclidean'] | {'metric': 'cosine', 'n_neighbors': 15, 'weights': 'distance'} | 0.6152 |
| Decision Tree | max_depth: [10, 20, 40, None]; min_samples_split: [2, 5, 10]; class_weight: [None, 'balanced'] | {'class_weight': 'balanced', 'max_depth': 20, 'min_samples_split': 2} | 0.5185 |
| Random Forest | n_estimators: [100, 200]; max_depth: [20, 40, None]; min_samples_split: [2, 5]; class_weight: [None, 'balanced'] | {'class_weight': 'balanced', 'max_depth': None, 'min_samples_split': 5, 'n_estimators': 200} | 0.6269 |
| Naive Bayes | alpha: [0.1, 0.3, 0.5, 1.0, 2.0] | {'alpha': 0.1} | 0.6533 |
| Complement NB | alpha: [0.1, 0.5, 1.0, 2.0] | {'alpha': 0.1} | 0.6549 |
| Logistic Regression | C: [0.1, 0.5, 1.0, 2.0, 5.0]; class_weight: [None, 'balanced'] | {'C': 2.0, 'class_weight': 'balanced'} | 0.6572 |
| SVM | C: [0.05, 0.1, 0.5, 1.0, 2.0]; class_weight: [None, 'balanced'] | {'C': 0.1, 'class_weight': 'balanced'} | 0.6617 |

## 15. Deep Neural Network Architecture (Pure NumPy)

Implemented exclusively in NumPy (`src/neural_network.py`, zero TensorFlow/Keras/PyTorch/JAX/`MLPClassifier`/autograd). Supports configurable layer sizes (`[input_dim, ..., 3]`), Random/Xavier/He initializations, Sigmoid/Tanh/ReLU/Leaky ReLU, numerically stable Softmax, Categorical Cross-Entropy, manual backpropagation, and `.npz` + JSON persistence.

## 16. Forward Propagation & Comparable Loss Tracking

End-of-epoch monitoring separates the **training objective** (`train_objective_loss`: class-weighted CE + L1/L2 penalties) from **comparable diagnostic losses** (`train_loss` and `val_loss`: both unweighted data-only categorical cross-entropy without regularization). Comparing the same unweighted CE definition on both train and validation makes overfitting curves mathematically apples-to-apples.

## 17. Backpropagation, Mini-Batch Scaling & Gradient Checks

During mini-batch training, `backward(..., reg_samples=n_train)` divides L1 and L2 weight gradients by the full training-set size `n_train` (matching `compute_loss()`). Biases remain unregularized in both loss and gradients. Unit tests verify that the batch-size-weighted average of uneven mini-batch gradients equals the full-batch gradient. Central finite-difference checks (`epsilon=1e-6`, `tolerance=1e-5`):

| Config | Architecture | Checked | Rel Error | Max Abs Err | Passed |
|---|---|---|---|---|---|
| sigmoid | [5, 6, 4, 3] | 79 | 1.62e-09 | 2.23e-10 | True |
| tanh | [5, 6, 4, 3] | 79 | 7.79e-10 | 2.35e-10 | True |
| relu | [5, 6, 4, 3] | 79 | 6.08e-10 | 2.54e-10 | True |
| leaky_relu | [5, 6, 4, 3] | 79 | 6.49e-10 | 2.07e-10 | True |
| tanh + L1(0.02) + L2(0.05) + InvertedDropout(0.25, fixed mask) | [5, 6, 4, 3] | 79 | 3.65e-10 | 3.00e-10 | True |

## 18. Six Optimization Algorithms (Fixed Learning Rate Policy)

All six optimizers (`src/optimizers.py`) trained the identical `[250, 64, 32, 3]` architecture from independent deep copies of the same initial weights at a **fixed learning rate (`lr=0.001`)**. Update counts are **inherently unequal** (Batch GD: `60` updates; Mini-Batch/Momentum/RMSProp/Adam: `4,200` updates; SGD: `44,380` updates), so this is not an equal-compute benchmark. Validation-selected best optimizer: **`DNN – Adam`** (`val_macro_f1=0.6431`).

| model | learning_rate | batch_size | epochs | num_updates | val_macro_f1 | accuracy | macro_f1 | min_val_loss | loss_std_tail | training_time_sec |
|---|---|---|---|---|---|---|---|---|---|---|
| DNN – Batch GD | 0.001 | 2219 | 60 | 60 | 0.3122 | 0.3004 | 0.2903 | 1.2568 | 0.0003 | 1.5561 |
| DNN – SGD | 0.001 | 1 | 20 | 44380 | 0.6306 | 0.6765 | 0.6575 | 0.8265 | 0.0442 | 7.6792 |
| DNN – Mini-Batch GD | 0.001 | 32 | 60 | 4200 | 0.5151 | 0.5273 | 0.5158 | 0.9671 | 0.0035 | 1.5558 |
| DNN – Momentum | 0.001 | 32 | 60 | 4200 | 0.6263 | 0.6786 | 0.6624 | 0.8484 | 0.012 | 1.7452 |
| DNN – RMSProp | 0.001 | 32 | 60 | 4200 | 0.6346 | 0.6618 | 0.6429 | 0.8381 | 0.0601 | 2.1049 |
| DNN – Adam | 0.001 | 32 | 60 | 4200 | 0.6431 | 0.6849 | 0.6686 | 0.8351 | 0.0132 | 2.4433 |

[[FIG:mand_01]]

[[FIG:all_six_opt]]

[[FIG:opt_summary]]

**Why Batch GD and Mini-Batch GD scored low here:** At the fixed `lr=0.001`, **Batch GD** takes only 1 step per epoch (`60` total steps in 60 epochs), which is far too slow to leave the flat initial region (Macro F1 `0.2903`). **Plain Mini-Batch GD** takes `4200` steps, but without momentum or adaptive per-parameter scaling it progresses slowly at `lr=0.001` (Macro F1 `0.5158`). By contrast, **SGD** takes `44380` steps, while **Momentum**, **RMSProp**, and **Adam** accelerate and adapt step sizes to converge much faster on the same budget.

## 19. Activations, Initialization, Sweeps & Limited Random Search

- **Activation Function Comparison (Validation):**

| activation | accuracy | macro_f1 | best_val_loss | training_time_sec | init |
|---|---|---|---|---|---|
| sigmoid | 0.6463 | 0.6368 | 0.7877 | 2.0601 | xavier |
| tanh | 0.6568 | 0.6398 | 0.8351 | 1.8024 | xavier |
| relu | 0.6589 | 0.6495 | 0.8597 | 1.5523 | he |
| leaky_relu | 0.6568 | 0.6483 | 0.8586 | 1.6921 | he |

[[FIG:mand_03]]

- **Weight Initialization Comparison (Validation):**

| initialization | val_accuracy | val_macro_f1 | min_val_loss | training_time_sec |
|---|---|---|---|---|
| random | 0.6695 | 0.6603 | 0.8175 | 1.4601 |
| xavier | 0.6379 | 0.6312 | 0.8527 | 1.4364 |
| he | 0.6589 | 0.6492 | 0.8597 | 1.5674 |

- **Learning Rate Sweep (Validation, genuine He init, Adam):**

| learning_rate | initialization | val_accuracy | val_macro_f1 | min_val_loss |
|---|---|---|---|---|
| 0.1 | he | 0.2421 | 0.1299 | 1.0735 |
| 0.01 | he | 0.5958 | 0.588 | 0.9061 |
| 0.001 | he | 0.6589 | 0.6492 | 0.8597 |
| 0.0001 | he | 0.6253 | 0.6175 | 0.8812 |

[[FIG:lr_sweep]]

- **Batch Size Sweep (Validation, genuine He init, Adam lr=0.001):**

| batch_size | initialization | num_updates | val_accuracy | val_macro_f1 | training_time_sec |
|---|---|---|---|---|---|
| 16 | he | 5560 | 0.6484 | 0.6417 | 2.5784 |
| 32 | he | 2800 | 0.6589 | 0.6492 | 1.3939 |
| 64 | he | 1400 | 0.6547 | 0.6451 | 1.3566 |
| 128 | he | 720 | 0.6632 | 0.6542 | 0.9058 |

[[FIG:bs_sweep]]

- **Limited Random Search (24 trials, incl. `l2_lambda` and `dropout_rate`):** Selected Trial `23` on validation Macro F1 (tiebreak: min val CE): `hidden_layers=[128, 64]`, `activation=relu`, `initialization=random`, `optimizer=rmsprop`, `lr=0.01`, `batch_size=128`, `l2_lambda=7.0`, `dropout_rate=0.3` (`val_macro_f1=0.6534`, `best_val_loss=0.7949`).

[[FIG:hp_search]]

## 20. Regularization Sweeps & Overfitting Analysis

Validation sweeps with full-dataset regularization scaling (`reg_samples=n_train`):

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

Validation-selected regularizers: `L1=0.01`, `L2=3.0`, `Dropout=0.5`. Regularization ablation (`[250, 128, 64, 3]`, Adam `lr=0.001`):

| setting | train_acc | val_acc | train_val_gap | val_macro_f1 | min_val_loss | epochs_run | best_epoch |
|---|---|---|---|---|---|---|---|
| None (Baseline) | 1.0 | 0.6337 | 0.3663 | 0.6217 | 0.8482 | 60 | — |
| L1 (0.01) | 1.0 | 0.6379 | 0.3621 | 0.6249 | 0.8463 | 60 | — |
| L2 (3) | 1.0 | 0.6589 | 0.3411 | 0.6487 | 0.8416 | 60 | — |
| Dropout (0.5) | 0.9982 | 0.6674 | 0.3308 | 0.6574 | 0.7803 | 60 | — |
| Early Stop | 0.954 | 0.6189 | 0.3351 | 0.6143 | 0.8482 | 12 | 4.0 |
| L2+Drop+ES | 0.8828 | 0.6463 | 0.2365 | 0.6395 | 0.7798 | 25 | 17.0 |

[[FIG:mand_02]]

[[FIG:reg_comp]]

**Plain-English takeaway:** Without regularization, the network memorizes the training set (`train_acc=1.0000`, `val_acc=0.6337`, gap **`+0.3663`**) and validation cross-entropy rises sharply after the earliest epochs. Combining `L2(3.0) + Dropout(0.5) + Early Stopping` shrinks the train–validation accuracy gap to **`+0.2365`** and achieves the lowest validation cross-entropy (`0.7798` vs `0.8482`).

---

## 21. Experimental Setup & Timing Comparability

- **Environment:** Python `3.14.1`, isolated virtual environment, fixed `RANDOM_SEED=42`.
- **Selection policy:** Training/validation/CV splits only; `youtube_test.csv` (n=476) was never used for tuning or selection.
- **Why ML and DNN timings are NOT directly comparable:** Traditional ML training times (`3.44s–58.71s`) include the **entire 5-fold `GridSearchCV` search** plus refitting TF-IDF vectorizers inside every fold on CPU. Scratch DNN times (`0.38s–4.54s`) measure a **single training run** on already-compressed `250`-dim dense NumPy matrices. They reflect different workloads rather than pure algorithmic speed.
- **ROC-AUC note:** Multiclass ROC-AUC (OvR) measures **ranking/discrimination quality**, not probability calibration.

## 22. Main Evaluation Results (YouTube Hinglish Split, n=476 — Development-Exposed)

| model | accuracy | precision_macro | recall_macro | macro_f1 | weighted_f1 | roc_auc_ovr | training_time_sec | inference_time_sec |
|---|---|---|---|---|---|---|---|---|
| KNN | 0.6471 | 0.6488 | 0.6038 | 0.6123 | 0.6352 | 0.8127 | 28.5686 | 0.140335 |
| Decision Tree | 0.5336 | 0.5442 | 0.5523 | 0.53 | 0.5357 | 0.6787 | 79.7317 | 0.085451 |
| Random Forest | 0.666 | 0.6557 | 0.6511 | 0.6486 | 0.6645 | 0.8314 | 101.8471 | 0.218246 |
| Naive Bayes | 0.6723 | 0.665 | 0.6394 | 0.6473 | 0.6666 | 0.8375 | 6.7753 | 0.089954 |
| Complement NB | 0.6807 | 0.6657 | 0.6532 | 0.6569 | 0.6765 | 0.8303 | 5.5831 | 0.085833 |
| Logistic Regression | 0.7017 | 0.6878 | 0.6848 | 0.6859 | 0.7016 | 0.8562 | 24.943 | 0.094912 |
| SVM | 0.6912 | 0.6924 | 0.6541 | 0.6646 | 0.6835 | 0.8581 | 15.6731 | 0.100254 |
| DNN – Batch GD | 0.3004 | 0.2938 | 0.2913 | 0.2903 | 0.3059 | 0.4742 | 1.5561 | 0.003155 |
| DNN – SGD | 0.6765 | 0.6653 | 0.6537 | 0.6575 | 0.6732 | 0.8135 | 7.6792 | 0.002541 |
| DNN – Mini-Batch GD | 0.5273 | 0.5152 | 0.5197 | 0.5158 | 0.5305 | 0.6991 | 1.5558 | 0.002454 |
| DNN – Momentum | 0.6786 | 0.6675 | 0.6606 | 0.6624 | 0.6769 | 0.8146 | 1.7452 | 0.002558 |
| DNN – RMSProp | 0.6618 | 0.6508 | 0.6382 | 0.6429 | 0.6592 | 0.8047 | 2.1049 | 0.002867 |
| DNN – Adam | 0.6849 | 0.6794 | 0.6621 | 0.6686 | 0.6819 | 0.8131 | 2.4433 | 0.002414 |
| DNN – Best Val Config | 0.6555 | 0.6426 | 0.6469 | 0.6444 | 0.6565 | 0.8154 | 0.6897 | 0.002212 |

[[FIG:mand_04]]

[[FIG:conf_mat]]

[[FIG:train_time]]

**Why Logistic Regression and SVM beat the selected Scratch DNN:** On `2,219` short training comments, sparse `12,000`-dim word+character TF-IDF lets linear models (`Logistic Regression`: **`0.6859`**, `SVM`: **`0.6646`**, AUC **`0.8581`**) assign direct weights to rare sentiment words, slang, and spelling variants with convex optimization. In contrast, the dense NumPy DNN receives only `250` Truncated SVD components (losing roughly half the text variance) and has tens of thousands of non-convex parameters, making it harder to outperform linear baselines without far more data.

### Per-Dataset & Combined Benchmarks

| dataset | train_n | test_n | lr_test_acc | lr_test_macro_f1 | svm_test_acc | svm_test_macro_f1 |
|---|---|---|---|---|---|---|
| YouTube Hinglish (3,170) | 2219 | 476 | 0.6954 | 0.6799 | 0.687 | 0.6695 |
| SentiHin-2500 (2,496) | 1747 | 375 | 0.9413 | 0.9414 | 0.9493 | 0.9492 |
| iam-tsr Hindi Sample (2,999) | 2099 | 450 | 0.5356 | 0.5362 | 0.5311 | 0.532 |
| Combined Core (8,665) | 6065 | 1300 | 0.7038 | 0.7022 | 0.7108 | 0.7073 |

Combined Core Scratch DNN (`8,665` rows, `[250, 128, 64, 3]`, ReLU + L2=3.0 + Dropout=0.3 + Early Stopping): Accuracy = `0.6723`, Macro F1 = `0.667`, ROC-AUC OvR = `0.8598` (ranking metric).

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

## 23. Visual Summary of All Figures

All mandatory and supplementary plots are embedded in their corresponding sections above and stored under `results/plots/` (18 PNGs) and `results/eda/` (11 PNGs), generated strictly from actual experimental outputs.

## 24. Error Analysis (Actual Misclassified Samples)

- **CV-selected ML model (`SVM`):** 147/476 errors (30.9%). Tag counts: {'neutral_ambiguity': 87, 'hinglish_code_mixed': 83, 'emoji_present': 53, 'negation': 44, 'possible_sarcasm': 21, 'context_or_spelling_variation': 12, 'short_comment': 8}.
- **Val-selected Scratch DNN (`DNN – Best Val Config`):** 164/476 errors (34.4%). Tag counts: {'neutral_ambiguity': 99, 'hinglish_code_mixed': 92, 'emoji_present': 56, 'negation': 50, 'possible_sarcasm': 23, 'context_or_spelling_variation': 17, 'short_comment': 5}.

Real `SVM` errors with plain-English explanations:

| Comment | True | Pred | Conf | Plain-English Reason |
|---|---|---|---|---|
| 1:13 me jo 1e:17ber:02020 hai, iska kuchh matlab hai, ya sirf glich hai? | Neutral | Negative | 0.4691 | comment mixes factual framing with subtle opinion; informal Romanized Hindi spelling splits frequency counts |
| Cashew skip ker sak te he | Neutral | Positive | 0.411 | comment mixes factual framing with subtle opinion |
| 00:02 nhi bhai mere hath me ho hathiyar hai 🌚 | Neutral | Negative | 0.4775 | negation interacts with positive/negative words in context; comment mixes factual framing with subtle opinion; informal Romanized Hindi spelling splits frequency counts |
| 10 me se 100 number | Positive | Negative | 0.575 | unseen slang or spelling typo (e.g., non-standard word form) |
| Gana sunkar jis jis ko Goosebumps 😢A gaye sirf vah like Karega😮❤Gane Ne faad ke Rakh Diya😂 | Positive | Negative | 0.5079 | irony or laughing emoji reverses literal word polarity; negation interacts with positive/negative words in context; emoji tone disagrees with literal words |
| Ek beti jo aap ki khud ki hain india Hemsworth nepotism 😂😂 | Negative | Neutral | 0.3914 | comment mixes factual framing with subtle opinion; informal Romanized Hindi spelling splits frequency counts; emoji tone disagrees with literal words |
| Ka thor bhai jbse baal chote krwaye h tbse rote hi rhwe ho | Negative | Neutral | 0.5832 | comment mixes factual framing with subtle opinion; informal Romanized Hindi spelling splits frequency counts |
| Mam mera chena chasni m boil kete time bikhar jata | Negative | Neutral | 0.5356 | negation interacts with positive/negative words in context; comment mixes factual framing with subtle opinion |

## 25. Discussion

- **Feature representation matters most on small corpora:** Word+char TF-IDF with linear models outperforms compressed dense representations on `n=2,219` short Hinglish comments.
- **Optimization dynamics:** Adaptive and momentum methods (`Adam`, `RMSProp`, `Momentum`) dramatically accelerate convergence over plain `Batch GD` and `Mini-Batch GD` under a single fixed learning rate (`lr=0.001`).
- **Regularization limits overfitting:** L2 weight decay, inverted dropout, and early stopping clearly reduce the train–validation gap and cut minimum validation cross-entropy.
- **Statistical caution:** Small differences on `n=476` comments are not tested for formal statistical significance and should be interpreted carefully.

## 26. Limitations

1. **Original benchmark provenance:** YouTube comments were collected and single-annotator-labelled by `shae2977` (no inter-annotator agreement score).
2. **Generated & translated Hindi corpora:** `SentiHin-2500` has LLM-generated origin; `iam-tsr/hindi-sentiments` uses English-to-Hindi machine translations. Neither equals naturally authored Hindi YouTube comments.
3. **Evaluation exposure:** `youtube_test.csv` (`n=476`) was inspected during earlier development iterations and is treated as exploratory.
4. **Cross-script gap:** Roman-trained YouTube models fail on Devanagari text without transliteration or combined-script training data.
5. **Own fresh data pending:** Zero YouTube API comments collected (awaiting audited permission) and zero survey responses collected yet (`0/200` target).

## 27. Conclusion

This project delivers a working, mathematically verified pure-NumPy Deep Neural Network (with six optimizers, four regularizers, verified gradient checks, and comparable loss tracking), seven leakage-safe Scikit-learn pipelines with documented CV search grids, full EDA and feature/DR comparisons, executable notebooks, a Streamlit demo app, and a ready-to-use annotation/survey workflow — all grounded transparently in actual experiment outputs.

## 28. Future Scope

- Share the consented anonymous survey (`data/own_collection/consented_survey_guide.md`), collect up to 200 real Hindi/Hinglish comments, annotate with Mode A (or disclosed Mode B two-pass AI), and run the 70/30 respondent-grouped before-and-after evaluation.
- Add Devanagari ↔ Roman phonetic transliteration to reduce cross-script transfer drop.
- Explore nested k-fold cross-validation and higher-dimensional dense features for the scratch DNN.

## 29. References

1. Patwa, P., Aguilar, G., Kar, S., Pandey, S., Pykl, S., Gambäck, B., Chakraborty, T., Solorio, T., & Das, A. (2020). *SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets.* Proceedings of the Fourteenth Workshop on Semantic Evaluation (SemEval-2020), ACL Anthology.
2. `shae2977`. (2025). *Hinglish YouTube Comments Sentiment Dataset.* Hugging Face Datasets. https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset (CC-BY-4.0).
3. Prakash, A. (`MLap`). (2025). *SentiHin-2500: Hindi Sentiment Analysis Dataset.* Hugging Face Datasets. https://huggingface.co/datasets/MLap/SentiHin-2500 (CC-BY-4.0).
4. `iam-tsr`. *Hindi Sentiments Dataset (`indic_sentiment_data.csv`).* Hugging Face Datasets. https://huggingface.co/datasets/iam-tsr/hindi-sentiments (MIT License).
5. `RTT1`. *SentiMix Hinglish Mirror.* Hugging Face Datasets. https://huggingface.co/datasets/RTT1/SentiMix (OpenRAIL).
6. Glorot, X., & Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* Proceedings of AISTATS, pp. 249–256.
7. He, K., Zhang, X., Ren, S., & Sun, J. (2015). *Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification.* Proceedings of IEEE ICCV, pp. 1026–1034.
8. Kingma, D. P., & Ba, J. (2015). *Adam: A method for stochastic optimization.* Proceedings of ICLR.
9. Tieleman, T., & Hinton, G. (2012). *Lecture 6.5 — RMSProp: Divide the gradient by a running average of its recent magnitude.* COURSERA: Neural Networks for Machine Learning.
10. Polyak, B. T. (1964). *Some methods of speeding up the convergence of iteration methods.* USSR Computational Mathematics and Mathematical Physics, 4(5), 1–17.
11. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). *Dropout: A simple way to prevent neural networks from overfitting.* Journal of Machine Learning Research (JMLR), 15(56), 1929–1958.
12. Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python.* Journal of Machine Learning Research (JMLR), 12, 2825–2830.
13. Harris, C. R., et al. (2020). *Array programming with NumPy.* Nature, 585, 357–362.
14. Maas, A. L., Hannun, A. Y., & Ng, A. Y. (2013). *Rectifier nonlinearities improve neural network acoustic models.* Proceedings of ICML.

## 30. Own Data Workflow, Annotation Mode & Transparent AI-Use Declaration

- **Project Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`. Authorship is kept separate from annotator identities.
- **Annotation Mode Selected:** **Mode A — Human annotation** (primary human annotator: Tanush / anonymized code `H1`, blind mode; optional independent 2nd human annotator pending confirmation).
- **Status:** `0` API comments collected (audited permission not yet available), `0` consented survey responses received, `0/200` own comments annotated. No labels or responses were fabricated.
- **Exclude handling:** `Exclude` rows are kept and counted for quality reporting but excluded from model training and sentiment evaluation. Agreement checks report **both 4-category and 3-sentiment-class Cohen's Kappa** (`src/own_annotation_qc.py`).
- **Transparent AI-Use Declaration:** AI-assisted engineering tools supported code scaffolding, debugging, documentation formatting, and test creation. No AI tool fabricated dataset comments, human annotations, survey responses, experimental metrics, or test outcomes. If Mode B (two-pass AI annotation) is ever run, those labels will be marked strictly as AI-generated and accompanied by the statement: *"No human ground truth was established for these AI-annotated comments. Results against these labels measure model agreement with AI annotations, not verified human sentiment accuracy."*
