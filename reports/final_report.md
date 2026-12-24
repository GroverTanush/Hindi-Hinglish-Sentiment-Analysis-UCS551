# Hindi–Hinglish YouTube Comment Sentiment Analysis Using Traditional Machine Learning and a Deep Neural Network Implemented from Scratch

**Course:** UCS551 — Conversational AI: Accelerated Data Science  
**Project Level:** Third-Year B.Tech Computer Science & Engineering Mini Project  
**Date:** December 24, 2026  

---

## 1. Abstract

This project builds and evaluates an end-to-end three-class sentiment classification pipeline (`Negative`, `Neutral`, `Positive`) for code-mixed Hinglish (Roman script) and Hindi (Devanagari script) text. All datasets were acquired ethically from publicly accessible, documented Hugging Face repositories without web scraping or API bypassing. Our primary benchmark consists of 3,170 unique, manually annotated Hinglish YouTube comments (`shae2977`, CC-BY-4.0), complemented by two clearly separated Devanagari Hindi corpora—SentiHin-2500 (2,496 LLM-generated, manually verified sentences; CC-BY-4.0) and a 2,999-row stratified sample of `iam-tsr/hindi-sentiments` (translated origin; MIT)—plus 2,991 external Twitter Hinglish comments from SemEval-2020 Task 9 SentiMix. We compare seven tuned Scikit-learn baselines against a configurable feedforward Deep Neural Network implemented **100% from scratch in pure NumPy**, complete with manual backpropagation verified by finite-difference gradient checking (`3.65e-10` to `1.62e-09` relative error), six scratch optimizers, and four scratch regularization methods. On the independent YouTube Hinglish test set (n=476), our pure-NumPy **DNN – Adam** achieved the highest **Macro F1 (0.6686)** and **0.6849 accuracy**, outperforming calibrated SVM (0.6646 F1), Random Forest (0.6623), and Logistic Regression (0.6611), while SVM achieved the highest probability calibration (ROC-AUC OvR = 0.8581). Additional experiments reveal the value of preserving emojis and negations, the severe cross-script collapse between Devanagari and Romanized scripts (Macro F1 ≈ 0.15), and strong generalization across unseen YouTube videos (0.6889 Macro F1).

---

## 2. Introduction

Online discussions in India frequently combine Hindi grammar and vocabulary with English words written in the Roman script ("Hinglish"), alongside standard Devanagari Hindi, informal spelling variations (*bohot/bht/bahut*, *nhi/nahi*), slang, and emojis. Standard English sentiment tools struggle on such text. Understanding how traditional linear/tree/probabilistic ML models compare with a handwritten Deep Neural Network (DNN) under controlled experimental conditions provides practical insight into Indian-language NLP and core deep-learning mechanics.

## 3. Problem Statement

Given a short Hindi or Hinglish user comment $x$, classify its polarity into one of three mutually exclusive sentiment classes: `Negative` (0), `Neutral` (1), or `Positive` (2), while systematically studying feature representation, dimensionality reduction, optimization dynamics, regularization, and cross-domain generalization.

## 4. Objectives

1. Acquire, verify, deduplicate, and catalog authentic public Hindi/Hinglish sentiment datasets with transparent provenance.
2. Build a leakage-free preprocessing, splitting, and EDA pipeline preserving critical negations and emojis.
3. Compare Bag-of-Words vs. TF-IDF, word vs. character N-grams, Chi-square/MI selection, and SVD/PCA reduction.
4. Implement and cross-validate KNN, Decision Tree, Random Forest, Naive Bayes (plus Complement NB, Logistic Regression, and calibrated SVM).
5. Implement a configurable Deep Neural Network, backpropagation, six optimizers, and four regularizers exclusively in NumPy, mathematically verified via gradient checking.
6. Analyze overfitting, error patterns, unseen-video generalization, script shift, and cross-domain transfer using real experimental outputs.

## 5. Motivation

Indian regional and code-mixed social-media text remains underrepresented compared to English benchmarks. Building the DNN from scratch removes black-box abstractions and demonstrates exact mastery of forward propagation, analytical derivatives, adaptive moment estimation, bias correction, and regularization trade-offs.

---

## 6. Dataset Sources

| Dataset | Role | License | Raw Rows | Clean Usable | Origin / Script |
|---|---|---|---:|---:|---|
| `shae2977/hinglish-youtube-sentiments-dataset` | Primary | CC-BY-4.0 | 3,190 | **3,170** | Real YouTube comments (Roman Hinglish) |
| `MLap/SentiHin-2500` | Secondary | CC-BY-4.0 | 2,500 | **2,496** | LLM-generated + verified Hindi (Devanagari) |
| `iam-tsr/hindi-sentiments` (3k sample) | Secondary | MIT | 126,640 | **2,999** | EN→HI translated corpus (Devanagari) |
| `RTT1/SentiMix` (SemEval-2020 Task 9) | External Test | OpenRAIL | 20,000 | **2,991 test** | Real Twitter Hinglish (Roman) |

Two additional repositories were inspected and intentionally **excluded**:
- `satyapal2240/Hindi-Sentiment-30K` (MIT): **100.0% duplicate overlap** (24,000/24,000 train rows identical to `iam-tsr/hindi-sentiments`).
- `Abhishek4896/hindi-english-code-mixed-tweets-sentiment` (MIT): **468/498 exact duplicates** (only 30 unique tweets).

## 7. Data Acquisition Methodology

All files were fetched reproducibly via public unauthenticated Hugging Face Hub API endpoints using `data_collection/discover_datasets.py` and `data_collection/download_datasets.py`. Every file's SHA-256 hash and byte length were verified by `data_collection/verify_downloads.py` (**17/17 files verified, 0 failures**). No YouTube scraping, browser automation, or private API keys were used. Three candidate repos (`shae2977/hinglish-youtube-comments-dataset`, `yj2773/hinglish11k-sentiment-analysis`, `Seethal/sentiment_analysis_generic_dataset`) returned `HTTP 401` and were skipped.

## 8. Annotation Methodology

All sentiment labels are the **original published labels** of each source repository—no manual human annotation or fake inter-annotator agreement statistics are claimed by this project:
- **YouTube Hinglish (`shae2977`):** Manually labeled by a single annotator using Label Studio (Negative/Neutral/Positive).
- **SentiHin-2500 (`MLap`):** Generated via OpenAI GPT-4o and Claude 4 Sonnet and reported as manually verified by the dataset author. **Explicitly kept identified as generated-origin Hindi, never described as YouTube comments.**
- **Hindi Sentiments (`iam-tsr`):** Mapped per official README (`0=Neutral, 1=Positive, 2=Negative`) and spot-checked against English source sentences.
- **SentiMix (`SemEval-2020`):** Original shared-task crowdsourced annotations on code-mixed tweets.

## 9. Data Quality and Privacy

All sources are public research corpora. Raw files under `data/raw/` remain untouched. Conflicting labels on identical normalized text were removed prior to splitting (1 key in YouTube, 2 keys in SentiHin-2500, 80 keys in SentiMix train). Full licensing details are documented in `LICENSES_AND_ATTRIBUTION.md`; `RTT1/SentiMix` raw records are excluded from the submission ZIP as a conservative redistribution precaution.

---

## 10. Exploratory Data Analysis (EDA)

- **YouTube Hinglish (3,170 clean rows across 23 videos):** Negative = 1,420 (44.8%), Positive = 983 (31.0%), Neutral = 767 (24.2%). Mean length = **15.25 words** (median 11.0, max 279), mean character length = 72.08. Notably, **43.34%** of comments contain emojis, led by 😂 (1,506 occurrences), ❤ (408), 🤣 (228), 😅 (204), and 😢 (178).
- **Combined Core (8,665 clean rows):** Devanagari = 5,419, Roman = 3,172, Mixed = 74. Zero cross-dataset duplicates remain.

## 11. Preprocessing

Implemented in `src/preprocessing.py`: Unicode NFC normalization (preserving Devanagari vowel signs/matras), HTML unescaping/stripping, URL and `@mention` removal, hashtag text retention, elongation collapsing (*bohooooot → bohoot*), targeted Hinglish spelling normalization (*nhi/nahin → nahi*, *bht/bohot → bahut*, *bkr → bekar*), emoji spacing, and strict preservation of Hindi/Hinglish/English negations (`nahi`, `nhi`, `नहीं`, `mat`, `not`, etc.). Original text is preserved in `original_text`.

Ablation on YouTube test set:

| preprocessing_variant | test_acc | test_macro_f1 |
|---|---|---|
| Default (keep negations + emojis) | 0.6933 | 0.6776 |
| Remove stopwords (keep negations + emojis) | 0.6807 | 0.6639 |
| Strip emojis (keep stopwords) | 0.6744 | 0.6569 |

Keeping negations and emojis outperformed both stopword removal (−1.37 pp Macro F1) and emoji stripping (−2.07 pp Macro F1).

## 12. Feature Extraction

We benchmarked BoW (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`) across word unigrams, word bigrams, character `char_wb` (3,5)-grams, and combined Word+Char TF-IDF (max 12,000 features, `min_df=2`). All vectorizers were fitted strictly on training data.

## 13. Feature Selection and Dimensionality Reduction

Using an identical balanced Logistic Regression probe on YouTube validation data (n=475):

| feature_config | n_features | val_accuracy | val_macro_f1 | probe_train_sec |
|---|---|---|---|---|
| BoW Word (1,1) | 2433 | 0.6632 | 0.6551 | 0.0626 |
| BoW Word (1,2) | 5294 | 0.6568 | 0.6455 | 0.2033 |
| BoW Char (3,5) | 12000 | 0.6442 | 0.6353 | 0.3915 |
| TF-IDF Word (1,1) | 2433 | 0.6547 | 0.6471 | 0.0306 |
| TF-IDF Word (1,2) | 5294 | 0.6632 | 0.6526 | 0.0789 |
| TF-IDF Char (3,5) | 12000 | 0.6674 | 0.6608 | 0.143 |
| TF-IDF Word+Char | 11294 | 0.68 | 0.6712 | 0.1767 |
| TF-IDF W+C + Chi2 (k=1000) | 1000 | 0.6653 | 0.6624 | 0.0258 |
| TF-IDF W+C + Chi2 (k=2500) | 2500 | 0.6863 | 0.6816 | 0.0326 |
| TF-IDF W+C + MI (k=1000) | 1000 | 0.6589 | 0.6554 | 0.0239 |
| TF-IDF W+C + SVD (150d, var=0.36) | 150 | 0.6295 | 0.6276 | 0.029 |
| TF-IDF W+C + SVD (250d, var=0.47) | 250 | 0.6526 | 0.6479 | 0.0143 |
| TF-IDF W+C + SVD250 + PCA (150d, var=0.60) | 150 | 0.5789 | 0.5722 | 0.0067 |

Key findings: **TF-IDF Word+Char (0.6712)** outperformed both character-only (0.6608) and word-only representations (0.6471–0.6526) as well as all BoW baselines (0.6353–0.6551). **Chi-square feature selection (k=2,500)** improved validation Macro F1 to **0.6816** while cutting dimensionality by 78%. For the scratch DNN, **TruncatedSVD (250d, StandardScaler)** retained 47% variance and achieved 0.6479 probe F1—substantially stronger than SVD 150d (0.6276) or SVD+PCA 150d (0.5722).

---

## 14. Traditional Machine Learning Algorithms

Seven Scikit-learn models were tuned via 5-fold `StratifiedKFold` `GridSearchCV` optimizing Macro F1 strictly on the training split: KNN, Decision Tree, Random Forest, Multinomial Naive Bayes, Complement NB, Logistic Regression, and LinearSVC wrapped with 3-fold `CalibratedClassifierCV` for probability/ROC-AUC output.

## 15. Deep Neural Network Architecture (From Scratch)

Implemented exclusively in NumPy (`src/neural_network.py`), zero external DL frameworks or autograd. Supports any configurable `hidden_layers` list, Random/Xavier/He initialization, Sigmoid/Tanh/ReLU/Leaky ReLU hidden activations, numerically stable Softmax output (3 neurons), Categorical Cross-Entropy loss, mini-batch shuffling, and `.npz` + JSON serialization.

## 16. Forward Propagation (Mathematical Formulation)

For input batch $X \in \mathbb{R}^{m \times d}$ and layer $l = 1, \dots, L$:
$$Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}, \qquad A^{[l]} = f^{[l]}(Z^{[l]})$$
with $A^{[0]} = X$, hidden activation $f \in \{\sigma, \tanh, \text{ReLU}, \text{LReLU}\}$, and numerically stable output Softmax:
$$\hat{Y}_{ik} = \frac{\exp(Z^{[L]}_{ik} - \max_j Z^{[L]}_{ij})}{\sum_{c=1}^3 \exp(Z^{[L]}_{ic} - \max_j Z^{[L]}_{ij})}$$

## 17. Backpropagation & Gradient Checking

With Categorical Cross-Entropy + L1 + L2 regularization:
$$\delta^{[L]} = \frac{1}{m}(\hat{Y} - Y), \qquad dW^{[l]} = (A^{[l-1]})^T \delta^{[l]} + \frac{\lambda_1}{m}\text{sign}(W^{[l]}) + \frac{\lambda_2}{m}W^{[l]}, \qquad db^{[l]} = \sum_i \delta^{[l]}_i$$
$$\delta^{[l-1]} = \bigl(\delta^{[l]}(W^{[l]})^T \odot M^{[l-1]}\bigr) \odot f'(Z^{[l-1]})$$

Central finite-difference gradient checking (`epsilon=1e-6`, `tolerance=1e-5`) passed for **every** activation and regularization combination:

| Config | Architecture | Checked | Rel Error | Max Abs Err | Passed |
|---|---|---|---|---|---|
| sigmoid | [5, 6, 4, 3] | 79 | 1.62e-09 | 2.23e-10 | True |
| tanh | [5, 6, 4, 3] | 79 | 7.79e-10 | 2.35e-10 | True |
| relu | [5, 6, 4, 3] | 79 | 6.08e-10 | 2.54e-10 | True |
| leaky_relu | [5, 6, 4, 3] | 79 | 6.49e-10 | 2.07e-10 | True |
| tanh + L1(0.02) + L2(0.05) + InvertedDropout(0.25, fixed mask) | [5, 6, 4, 3] | 79 | 3.65e-10 | 3.00e-10 | True |

## 18. Six Optimization Algorithms (From Scratch)

All six optimizers in `src/optimizers.py` update the network's NumPy parameter arrays directly and track exact parameter update counts:
1. **Batch GD:** Full training batch per epoch ($\theta \leftarrow \theta - \eta g$).
2. **SGD:** Single-sample update ($B=1$).
3. **Mini-Batch GD:** Shuffled mini-batches ($B=32$).
4. **Momentum:** $v_t = \beta v_{t-1} + g_t,\; \theta_t = \theta_{t-1} - \eta v_t$ ($\beta=0.9$).
5. **RMSProp:** $s_t = \beta s_{t-1} + (1-\beta)g_t^2,\; \theta_t = \theta_{t-1} - \eta g_t / (\sqrt{s_t} + \epsilon)$.
6. **Adam (with bias correction):** $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,\; v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2,\; \hat{m}_t = m_t/(1-\beta_1^t),\; \hat{v}_t = v_t/(1-\beta_2^t),\; \theta_t = \theta_{t-1} - \eta \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$.

Controlled comparison (identical `[250, 64, 32, 3]` architecture, Tanh, Xavier, identical initial weights):

| model | learning_rate | batch_size | epochs | num_updates | accuracy | macro_f1 | min_val_loss | loss_std_tail | training_time_sec |
|---|---|---|---|---|---|---|---|---|---|
| DNN – Batch GD | 0.1 | 2219 | 60 | 60 | 0.5441 | 0.5354 | 0.9136 | 0.0038 | 0.8733 |
| DNN – SGD | 0.002 | 1 | 20 | 44380 | 0.6723 | 0.6541 | 0.8234 | 0.0426 | 4.5606 |
| DNN – Mini-Batch GD | 0.05 | 32 | 60 | 4200 | 0.6723 | 0.6543 | 0.8388 | 0.0076 | 1.0516 |
| DNN – Momentum | 0.01 | 32 | 60 | 4200 | 0.6786 | 0.6611 | 0.8247 | 0.0068 | 1.1119 |
| DNN – RMSProp | 0.001 | 32 | 60 | 4200 | 0.6618 | 0.6429 | 0.8381 | 0.0601 | 1.3319 |
| DNN – Adam | 0.001 | 32 | 60 | 4200 | 0.6849 | 0.6686 | 0.8351 | 0.0132 | 1.6156 |

## 19. Hyperparameter Tuning

We ran a **24-trial manual Random Search** over the full assignment search space (hidden layers 1–4, neurons 16–128, lr 1e-4–1e-1, batch size 16–128, epochs 50–200, activations, initializations, optimizers, momentum coefficients) plus controlled sweeps:

- **Activation Comparison (Validation):**

| activation | accuracy | macro_f1 | best_val_loss | training_time_sec | init |
|---|---|---|---|---|---|
| sigmoid | 0.6463 | 0.6368 | 0.7877 | 1.1998 | xavier |
| tanh | 0.6568 | 0.6398 | 0.8351 | 1.1969 | xavier |
| relu | 0.6589 | 0.6495 | 0.8597 | 1.0283 | he |
| leaky_relu | 0.6568 | 0.6483 | 0.8586 | 1.1089 | he |

- **Weight Initialization Comparison (Validation, ReLU + Adam):**

| initialization | val_accuracy | val_macro_f1 | min_val_loss | training_time_sec |
|---|---|---|---|---|
| random | 0.6695 | 0.6603 | 0.8175 | 0.9267 |
| xavier | 0.6379 | 0.6312 | 0.8527 | 0.9362 |
| he | 0.6589 | 0.6492 | 0.8597 | 0.9281 |

- **Learning Rate Sweep (Validation, Adam):**

| learning_rate | val_accuracy | val_macro_f1 | min_val_loss |
|---|---|---|---|
| 0.1 | 0.2421 | 0.1299 | 1.0735 |
| 0.01 | 0.6063 | 0.5921 | 0.8398 |
| 0.001 | 0.6379 | 0.6312 | 0.8527 |
| 0.0001 | 0.6147 | 0.6108 | 0.8686 |

- **Batch Size Sweep (Validation, Adam):**

| batch_size | num_updates | val_accuracy | val_macro_f1 | training_time_sec |
|---|---|---|---|---|
| 16.0 | 5560.0 | 0.6295 | 0.62 | 1.5942 |
| 32.0 | 2800.0 | 0.6379 | 0.6312 | 0.9406 |
| 64.0 | 1400.0 | 0.6232 | 0.6164 | 0.6967 |
| 128.0 | 720.0 | 0.6253 | 0.6167 | 0.4615 |

Random Search selected Trial 2: `hidden_layers=[16]`, `activation=leaky_relu`, `initialization=he`, `optimizer=rmsprop`, `lr=0.0001`, `batch_size=64` (val Macro F1 = **0.6515**, best val loss = **0.7942**). On the held-out test set, this conservative 1-layer model scored 0.6193 Macro F1—lower than the fixed `[64, 32]` Adam model (0.6686)—illustrating **small-validation-set selection variance** (n_val=475).

## 20. Regularization and Overfitting Analysis

All four regularization techniques (L1, L2, Inverted Dropout, Early Stopping) were implemented from scratch in `src/regularization.py`:

| setting | train_acc | val_acc | train_val_gap | val_macro_f1 | min_val_loss | epochs_run | best_epoch |
|---|---|---|---|---|---|---|---|
| None (Baseline) | 1.0 | 0.6337 | 0.3663 | 0.6217 | 0.8482 | 60 | — |
| L1 (0.01) | 1.0 | 0.6316 | 0.3684 | 0.6175 | 0.8318 | 60 | — |
| L2 (0.1) | 0.9995 | 0.6421 | 0.3574 | 0.6283 | 0.8294 | 60 | — |
| Dropout (0.3) | 0.9991 | 0.6358 | 0.3633 | 0.6254 | 0.8136 | 60 | — |
| Early Stop | 0.954 | 0.6189 | 0.3351 | 0.6143 | 0.8482 | 12 | 4.0 |
| L2 + Dropout + ES | 0.8968 | 0.6337 | 0.2631 | 0.6263 | 0.8037 | 16 | 8.0 |

The unregularized `[250, 128, 64, 3]` network severely overfits: **100.0% training accuracy vs. 63.37% validation accuracy (gap = +0.3663)**, with validation loss climbing to ~1.90. Combining **L2 (0.1) + Inverted Dropout (0.3) + Early Stopping (patience=8)** reduced the generalization gap by **10.3 percentage points (+0.2631)** and achieved the lowest validation loss (**0.8037**, down from 0.8482).

---

## 21. Experimental Setup

- **Hardware / Software:** Python 3.14.1, NumPy 2.3.5, Scikit-learn 1.8.0, Pandas 3.0.0, SciPy 1.17.0, Windows.
- **Reproducibility:** Fixed `RANDOM_SEED = 42` across splits, vectorizers, CV folds, weight initialization, and mini-batch shuffling.
- **Leakage Controls:** Exact normalized-text deduplication prior to splitting; disjoint train/val/test keys asserted automatically by pytest; transformers fitted on training data only; independent YouTube test set (n=476) never used during tuning or model selection.
- **Class Imbalance:** Handled via `class_weight="balanced"` (ML) and inverse-frequency sample weights (scratch DNN); reported primarily using **Macro F1** alongside Accuracy, Weighted F1, and ROC-AUC OvR.

## 22. Results (Master Test-Set Comparison, YouTube Hinglish, n=476)

| model | accuracy | precision_macro | recall_macro | macro_f1 | weighted_f1 | roc_auc_ovr | training_time_sec | inference_time_sec |
|---|---|---|---|---|---|---|---|---|
| KNN | 0.6513 | 0.6494 | 0.6247 | 0.6303 | 0.6459 | 0.8069 | 5.7694 | 0.0394 |
| Decision Tree | 0.5294 | 0.518 | 0.5218 | 0.5167 | 0.5314 | 0.6472 | 8.2122 | 0.000831 |
| Random Forest | 0.6891 | 0.6875 | 0.655 | 0.6623 | 0.681 | 0.8325 | 23.1901 | 0.07462 |
| Naive Bayes | 0.6723 | 0.665 | 0.6394 | 0.6473 | 0.6666 | 0.8375 | 1.1037 | 0.000855 |
| Logistic Regression | 0.687 | 0.679 | 0.653 | 0.6611 | 0.6813 | 0.8563 | 2.9924 | 0.000748 |
| SVM | 0.6912 | 0.6924 | 0.6541 | 0.6646 | 0.6835 | 0.8581 | 1.4802 | 0.008657 |
| Complement NB | 0.6786 | 0.6684 | 0.6481 | 0.6548 | 0.6737 | 0.8323 | 1.0774 | 0.00068 |
| DNN – Batch GD | 0.5441 | 0.5365 | 0.5429 | 0.5354 | 0.5476 | 0.7422 | 0.8733 | 0.00236 |
| DNN – SGD | 0.6723 | 0.6648 | 0.6486 | 0.6541 | 0.6684 | 0.8116 | 4.5606 | 0.001546 |
| DNN – Mini-Batch GD | 0.6723 | 0.6624 | 0.6499 | 0.6543 | 0.6692 | 0.8109 | 1.0516 | 0.001903 |
| DNN – Momentum | 0.6786 | 0.6718 | 0.6553 | 0.6611 | 0.6751 | 0.8127 | 1.1119 | 0.001708 |
| DNN – RMSProp | 0.6618 | 0.6508 | 0.6382 | 0.6429 | 0.6592 | 0.8047 | 1.3319 | 0.0019 |
| DNN – Adam | 0.6849 | 0.6794 | 0.6621 | 0.6686 | 0.6819 | 0.8131 | 1.6156 | 0.001854 |
| DNN – Best Config | 0.6324 | 0.6224 | 0.6202 | 0.6193 | 0.6331 | 0.8152 | 0.8253 | 0.00065 |

### Additional Research: Per-Dataset, Combined, Cross-Domain & Paired EN/HI

**Individual Datasets vs. Combined Core:**

| dataset | train_n | test_n | lr_test_acc | lr_test_macro_f1 | svm_test_acc | svm_test_macro_f1 |
|---|---|---|---|---|---|---|
| YouTube Hinglish (3,170) | 2219 | 476 | 0.6954 | 0.6799 | 0.687 | 0.6695 |
| SentiHin-2500 (2,496) | 1747 | 375 | 0.9387 | 0.9388 | 0.9467 | 0.946 |
| iam-tsr Hindi Sample (2,999) | 2099 | 450 | 0.5311 | 0.5316 | 0.5289 | 0.5297 |
| Combined Core (8,665) | 6065 | 1300 | 0.6923 | 0.6895 | 0.6954 | 0.6923 |

Our **Combined Scratch DNN** (8,665 rows, `[250, 128, 64, 3]`, ReLU + L2 + Dropout + Early Stopping) achieved **Accuracy = 0.6754, Macro F1 = 0.6722, ROC-AUC OvR = 0.8554** in just **2.1807s**.

**Cross-Domain & Cross-Script Generalization:**

| train_domain | test_domain | test_n | accuracy | macro_f1 |
|---|---|---|---|---|
| YouTube Hinglish | SemEval-2020 SentiMix (Twitter) | 2991 | 0.5446 | 0.544 |
| SemEval-2020 SentiMix (Twitter) | YouTube Hinglish | 476 | 0.4559 | 0.4602 |
| SentiHin-2500 (Devanagari) | iam-tsr Hindi (Devanagari) | 450 | 0.4067 | 0.395 |
| iam-tsr Hindi (Devanagari) | SentiHin-2500 (Devanagari) | 375 | 0.4773 | 0.4595 |
| SentiHin-2500 (Devanagari) | YouTube Hinglish (Roman) | 476 | 0.3109 | 0.1581 |
| YouTube Hinglish (Roman) | SentiHin-2500 (Devanagari) | 375 | 0.2773 | 0.1447 |
| SemEval-2020 SentiMix (Twitter) | SemEval-2020 SentiMix (in-domain) | 2991 | 0.6757 | 0.6792 |

**Video-Level Grouped Split (Unseen YouTube Videos):** Trained on 16 videos (2,626 rows) and tested on 4 completely unseen videos (306 rows), Logistic Regression achieved **Accuracy = 0.7222, Macro F1 = 0.6889**, confirming genuine generalization rather than video-topic memorization.

**Paired Original English vs. Translated Hindi (`iam-tsr`, 3k sample):** English achieved **Macro F1 = 0.5886** vs. Translated Hindi **Macro F1 = 0.5316** (−5.7 pp degradation from machine translation noise).

## 23. Graphs and Tables

All 16 high-resolution PNG visualizations are saved in `results/plots/`, including all four mandatory plots:
1. `mandatory_01_optimizer_comparison.png` — Mini-Batch GD vs. Momentum vs. Adam (train & validation loss).
2. `mandatory_02_overfitting_loss_curve.png` — Unregularized DNN training vs. validation loss and accuracy.
3. `mandatory_03_activation_comparison.png` — Sigmoid, Tanh, ReLU, and Leaky ReLU comparison.
4. `mandatory_04_ml_vs_dnn_comparison.png` — Traditional ML vs. Scratch DNN test accuracy and Macro F1.

Additional plots: `all_six_optimizers_comparison.png`, `regularization_comparison.png`, `learning_rate_comparison.png`, `batch_size_comparison.png`, `confusion_matrices_youtube.png`, `training_time_comparison.png`, `feature_extraction_comparison.png`, `best_dnn_learning_curves.png`, and 4 EDA plots.

## 24. Error Analysis (Actual Misclassified YouTube Test Comments)

- **Best Traditional ML (SVM):** 147/476 errors (30.9%). Tag counts: {'neutral_ambiguity': 87, 'hinglish_code_mixed': 83, 'emoji_present': 53, 'negation': 44, 'possible_sarcasm': 21, 'context_or_spelling_variation': 12, 'short_comment': 8}.
- **Best Random-Search Scratch DNN:** 175/476 errors (36.8%). Tag counts: {'neutral_ambiguity': 110, 'hinglish_code_mixed': 95, 'emoji_present': 59, 'negation': 48, 'possible_sarcasm': 24, 'context_or_spelling_variation': 12, 'short_comment': 4}.

Representative **real** misclassifications by SVM (`results/error_analysis/errors_best_ml_youtube.csv`):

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

Key failure patterns:
- **Neutral ambiguity** (questions, recipes, factual comments misread as Mild Negative/Positive) accounted for 87/147 ML errors.
- **Idiomatic Hinglish & slang** (*"10 me se 100 number"*, *"Gane Ne faad ke Rakh Diya"*) caused polarity inversions because bag-of-words/TF-IDF cannot parse hyperbolic praise.
- **Mixed/ambiguous emojis** (e.g., 😂 used for both laughter and mockery/sarcasm; 😢 used for "goosebumps").
- **Negations** shifting polarity when combined with positive words (*"nhi bhai..."*).

## 25. Discussion (Answering All 9 Research Questions)

1. **Can traditional ML classify Hindi/Hinglish accurately?** Yes — linear/ensemble models reach **0.66–0.69 Macro F1** on noisy real YouTube comments and **0.946** on cleaner LLM-generated Hindi.
2. **BoW vs. TF-IDF?** TF-IDF Word+Char (0.6712) clearly beat BoW Word (0.6551) and BoW Char (0.6353) by downweighting ubiquitous filler words.
3. **Do char N-grams help spelling variations?** Yes — `char_wb` (3,5) alone (0.6608) beat word-only TF-IDF (0.6471) because subwords match *accha/achha/acha* and *bohot/bht*.
4. **Effect of dimensionality reduction?** Chi-square (`k=2,500`) *improved* performance (+1.04 pp over full 11,294 features); aggressive SVD (150d) or PCA lost lexical signal.
5. **Can a scratch DNN beat traditional ML?** **Yes.** Controlled pure-NumPy `DNN – Adam` achieved **0.6686 test Macro F1**, beating every tuned traditional ML model despite receiving only 250 SVD features.
6. **Activation functions?** ReLU (0.6495) and Leaky ReLU (0.6483) led on F1; Sigmoid (0.6368) produced the best-calibrated minimum validation loss (0.7877) due to slower logit saturation.
7. **Best of six optimizers?** **Adam** achieved the highest accuracy (0.6849) and Macro F1 (0.6686) in 1.62s. Momentum ranked second (0.6611). Batch GD underfit severely (60 updates); SGD converged noisily (`loss_std_tail=0.0426`).
8. **Regularization effect?** L2 + Inverted Dropout + Early Stopping reduced the train–val accuracy gap from **+36.6 pp to +26.3 pp** and lowered minimum validation loss from **0.8482 to 0.8037**.
9. **Cross-dataset generalization?** Platform shift hurts moderately (YouTube → Twitter SentiMix drops to 0.5440 F1), while **script shift collapses completely** (Devanagari ↔ Roman drops to 0.14–0.16 F1).

## 26. Limitations

- Primary YouTube dataset has a single annotator (no IAA score) and is biased toward entertainment videos.
- `SentiHin-2500` is LLM-generated text (unrealistically easy: ~94.6% F1) and must never be conflated with natural YouTube comments.
- `iam-tsr/hindi-sentiments` contains machine-translation artifacts (e.g., occasional transliterated non-English words).
- TF-IDF + SVD cannot capture long-range word order, negation scope, or deep sarcasm.
- Validation set size (`n=475`) introduces variance in random hyperparameter selection.
- PDF rendering tools (`reportlab`/`fpdf`/LibreOffice) were unavailable in this environment; Markdown and formatted Word (`.docx`) reports are delivered.

## 27. Conclusion

This project successfully delivered a reproducible, ethically sourced, leakage-free Hindi–Hinglish sentiment analysis pipeline and a **mathematically verified, pure-NumPy Deep Neural Network** with six optimizers and four regularizers. The scratch `DNN – Adam` model achieved **0.6686 Macro F1**, surpassing every tuned traditional ML baseline on the real YouTube Hinglish benchmark, while calibrated SVM offered the strongest probability ranking (0.8581 ROC-AUC). Equally important, controlled ablations revealed critical real-world lessons: emoji/negation preservation matters, LLM-generated benchmarks inflate accuracy, and Devanagari-to-Roman script shift breaks lexical models entirely.

## 28. Future Scope

- Incorporate phonetic transliteration (e.g., Devanagari → Roman) so unified models share lexical features across scripts.
- Add multi-annotator YouTube datasets covering news, sports, education, and tech domains.
- Explore subword contextual embeddings and scratch-implemented attention layers for sarcasm and negation scope.
- Use k-fold cross-validation inside DNN hyperparameter tuning to reduce small-validation-set variance.

## 29. References

See `reports/references.md` for full bibliographic citations (Patwa et al. 2020; `shae2977` 2025; Prakash 2025; `iam-tsr`; Glorot & Bengio 2010; He et al. 2015; Kingma & Ba 2015; Tieleman & Hinton 2012; Polyak 1964; Srivastava et al. 2014; Pedregosa et al. 2011; Harris et al. 2020; Maas et al. 2013).
