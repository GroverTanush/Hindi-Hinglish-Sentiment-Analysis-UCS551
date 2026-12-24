"""Generate all 7 executable UCS551 Jupyter notebooks that perform real work via src/.

Every notebook imports reusable modules from src/, executes real loading,
training, verification, or frozen-model evaluation, and avoids duplicating
implementation logic or merely displaying precomputed CSV/PNG files.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(src: str):
    return nbf.v4.new_code_cell(src)


SETUP = """import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
plt.rcParams['figure.dpi'] = 120
print('Project root:', ROOT)
"""


def save_nb(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = NB_DIR / name
    nbf.write(nb, path)
    print(f"Wrote {path.name}")


def main() -> None:
    # 01_EDA.ipynb — Real dataset loading, quality checks, and live plots
    save_nb("01_EDA.ipynb", [
        md("# 01 — Exploratory Data Analysis (EDA)\n**UCS551 Mini Project — Hindi–Hinglish Sentiment Analysis**\n\nLoads actual cleaned datasets directly, verifies data quality, computes descriptive stats, and generates live plots."),
        code(SETUP + "\nfrom collections import Counter\nfrom src.preprocessing import extract_emojis, detect_script\nfrom src.utils import CLASS_NAMES, PROCESSED_DATA_DIR, DATA_DIR"),
        md("## 1. Load Datasets & Manifest"),
        code("""manifest = pd.read_csv(DATA_DIR / 'dataset_manifest.csv')
display(manifest[['dataset_id', 'origin_type', 'raw_rows', 'usable_rows', 'duplicates_removed', 'license', 'redistributable']])

yt = pd.read_csv(PROCESSED_DATA_DIR / 'youtube_hinglish_clean.csv')
sh = pd.read_csv(PROCESSED_DATA_DIR / 'sentihin_2500_clean.csv')
iam = pd.read_csv(PROCESSED_DATA_DIR / 'iam_tsr_hindi_sample_clean.csv')
comb = pd.read_csv(PROCESSED_DATA_DIR / 'combined_hindi_hinglish_clean.csv')

for name, df in [('YouTube Hinglish', yt), ('SentiHin-2500 (LLM-gen)', sh), ('iam-tsr Hindi (translated)', iam), ('Combined Core', comb)]:
    print(f'{name:28s} | rows={len(df):4d} | missing={int(df.isna().sum().sum())} | dup_keys={int(df[\"dedup_key\"].duplicated().sum())}')"""),
        md("## 2. Class, Script, Length & Emoji Analysis (Computed Live)"),
        code("""print('YouTube unique video_ids:', yt['video_id'].nunique())
print('YouTube word length stats:\\n', yt['word_len'].describe().round(2))
print('YouTube % containing emoji:', round(100 * (yt['emoji_count'] > 0).mean(), 2), '%')

emoji_counts = Counter(em for txt in yt['original_text'] for em in extract_emojis(txt))
print('Top 10 emojis in YouTube Hinglish:', emoji_counts.most_common(10))

for cls in CLASS_NAMES:
    toks = [w for t in yt.loc[yt['sentiment'] == cls, 'cleaned_text'].astype(str) for w in t.split() if len(w) > 1]
    print(f'Top 10 tokens ({cls:8s}):', Counter(toks).most_common(10))"""),
        md("## 3. Live Visualizations"),
        code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
counts = yt['sentiment'].value_counts().reindex(CLASS_NAMES, fill_value=0)
axes[0].bar(CLASS_NAMES, counts.values, color=['#D9534F', '#F0AD4E', '#5CB85C'])
axes[0].set_title(f'YouTube Class Distribution (n={len(yt)})')
axes[0].set_ylabel('Count')

sc = comb['script'].value_counts()
axes[1].bar(sc.index, sc.values, color=['#3498DB', '#9B59B6', '#1ABC9C'])
axes[1].set_title(f'Combined Script Distribution (n={len(comb)})')

for cls, c in zip(CLASS_NAMES, ['#D9534F', '#F0AD4E', '#5CB85C']):
    axes[2].hist(yt.loc[yt['sentiment'] == cls, 'word_len'].clip(upper=50), bins=25, alpha=0.5, label=cls, color=c, density=True)
axes[2].set_title('YouTube Word Length (<=50 words)')
axes[2].legend()
plt.tight_layout()
plt.show()"""),
    ])

    # 02_Preprocessing_Features.ipynb — Real tokenization, leakage check, BoW/TF-IDF/SVD runs
    save_nb("02_Preprocessing_Features.ipynb", [
        md("# 02 — Preprocessing, Hindi Tokenization & Feature Extraction\n\nRuns real cleaning, NFC Devanagari tokenization checks, split-leakage checks, and live validation-only BoW/TF-IDF/Chi2/SVD comparisons."),
        code(SETUP + """
import unicodedata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from src.preprocessing import clean_text, batch_clean_texts, detect_script
from src.feature_extraction import build_vectorizer, apply_feature_selection, apply_svd_reduction
from src.utils import PROCESSED_DATA_DIR, RANDOM_SEED"""),
        md("## 1. Cleaning & Devanagari Tokenization Check"),
        code("""samples = [
    'Bhai ye video bilkul accha nahi tha 😢 https://youtu.be/abc @creator',
    'BOHOOOOT mast recipe hai mam!! 🔥👍',
    unicodedata.normalize('NFC', 'बहुत बढ़िया'),
]
vec_check = build_vectorizer('tfidf_word', max_features=100, min_df=1)
analyzer = vec_check.build_analyzer()
for s in samples:
    c = clean_text(s, remove_stopwords=False, keep_emojis=True)
    print('RAW:    ', s)
    print('CLEAN:  ', c, '| SCRIPT:', detect_script(s))
    print('TOKENS: ', analyzer(c), '\\n')
assert analyzer(unicodedata.normalize('NFC', 'बहुत बढ़िया')) == ['बहुत', 'बढ़िया']
print('Verified exact Hindi tokenization: बहुत बढ़िया -> [\"बहुत\", \"बढ़िया\"]')"""),
        md("## 2. Leakage-Free Split Verification"),
        code("""splits_dir = PROCESSED_DATA_DIR / 'splits'
for prefix in ['youtube', 'sentihin', 'iam_tsr', 'combined']:
    tr = pd.read_csv(splits_dir / f'{prefix}_train.csv')
    va = pd.read_csv(splits_dir / f'{prefix}_val.csv')
    te = pd.read_csv(splits_dir / f'{prefix}_test.csv')
    ov = len(set(tr['dedup_key']) & set(va['dedup_key'])) + len(set(tr['dedup_key']) & set(te['dedup_key'])) + len(set(va['dedup_key']) & set(te['dedup_key']))
    print(f'{prefix:10s} | train={len(tr):4d} val={len(va):4d} test={len(te):4d} | dup_overlap={ov}')"""),
        md("## 3. Live Feature Extraction & Dimensionality Reduction (Validation Set Only)"),
        code("""yt_tr = pd.read_csv(splits_dir / 'youtube_train.csv')
yt_va = pd.read_csv(splits_dir / 'youtube_val.csv')
yt_te = pd.read_csv(splits_dir / 'youtube_test.csv')
tr_txt, va_txt, te_txt = yt_tr['cleaned_text'].astype(str).tolist(), yt_va['cleaned_text'].astype(str).tolist(), yt_te['cleaned_text'].astype(str).tolist()
y_tr, y_va = yt_tr['label_id'].to_numpy(), yt_va['label_id'].to_numpy()

rows = []
for kind, label in [('bow_word', 'BoW Word (1,1)'), ('bow_char', 'BoW Char (3,5)'), ('tfidf_word', 'TF-IDF Word (1,1)'), ('tfidf_char', 'TF-IDF Char (3,5)'), ('tfidf_word_char', 'TF-IDF Word+Char')]:
    vec = build_vectorizer(kind, max_features=12000, min_df=2)
    Xtr = vec.fit_transform(tr_txt)
    Xva = vec.transform(va_txt)
    clf = LogisticRegression(C=1.0, max_iter=1500, class_weight='balanced', random_state=RANDOM_SEED).fit(Xtr, y_tr)
    p = clf.predict(Xva)
    rows.append({'config': label, 'dims': Xtr.shape[1], 'val_acc': round(float(np.mean(p == y_va)), 4), 'val_macro_f1': round(float(f1_score(y_va, p, average='macro')), 4)})

wc = build_vectorizer('tfidf_word_char', max_features=12000, min_df=2)
Xtr_wc, Xva_wc, Xte_wc = wc.fit_transform(tr_txt), wc.transform(va_txt), wc.transform(te_txt)
_, Xtr_chi, Xva_chi, _ = apply_feature_selection(Xtr_wc, y_tr, Xva_wc, Xte_wc, method='chi2', k=2500, seed=RANDOM_SEED)
clf = LogisticRegression(C=1.0, max_iter=1500, class_weight='balanced', random_state=RANDOM_SEED).fit(Xtr_chi, y_tr)
p = clf.predict(Xva_chi)
rows.append({'config': 'TF-IDF W+C + Chi2 (2500)', 'dims': Xtr_chi.shape[1], 'val_acc': round(float(np.mean(p == y_va)), 4), 'val_macro_f1': round(float(f1_score(y_va, p, average='macro')), 4)})

(svd, scaler), Xtr_svd, Xva_svd, _ = apply_svd_reduction(Xtr_wc, Xva_wc, Xte_wc, n_components=250, scale_output=True, seed=RANDOM_SEED)
clf = LogisticRegression(C=0.5, max_iter=1500, class_weight='balanced', random_state=RANDOM_SEED).fit(Xtr_svd, y_tr)
p = clf.predict(Xva_svd)
rows.append({'config': f'TF-IDF W+C + SVD 250d (var={svd.explained_variance_ratio_.sum():.2f})', 'dims': 250, 'val_acc': round(float(np.mean(p == y_va)), 4), 'val_macro_f1': round(float(f1_score(y_va, p, average='macro')), 4)})

feat_live = pd.DataFrame(rows)
display(feat_live)
feat_live.set_index('config')['val_macro_f1'].sort_values().plot(kind='barh', figsize=(9, 4), color='#2980B9', title='Live Feature Comparison (Validation Macro F1)')
plt.xlabel('Validation Macro F1')
plt.tight_layout()
plt.show()"""),
    ])

    # 03_Traditional_ML.ipynb — Actually trains leakage-safe Pipelines via GridSearchCV!
    save_nb("03_Traditional_ML.ipynb", [
        md("# 03 — Traditional Machine Learning Models (Leakage-Safe Pipelines)\n\nTrains raw-text Scikit-learn `Pipeline([tfidf, model])` estimators with 5-fold `StratifiedKFold` `GridSearchCV` so TF-IDF fits strictly inside each training fold. Best model is selected by **mean CV Macro F1** (never test score)."),
        code(SETUP + """
from src.traditional_models import train_and_tune_text_pipelines
from src.evaluation import compute_classification_metrics, timed_predict
from src.utils import PROCESSED_DATA_DIR, RANDOM_SEED"""),
        md("## 1. Load Raw Cleaned Text Splits"),
        code("""splits_dir = PROCESSED_DATA_DIR / 'splits'
yt_tr = pd.read_csv(splits_dir / 'youtube_train.csv')
yt_te = pd.read_csv(splits_dir / 'youtube_test.csv')
tr_txt, te_txt = yt_tr['cleaned_text'].astype(str).tolist(), yt_te['cleaned_text'].astype(str).tolist()
y_tr, y_te = yt_tr['label_id'].to_numpy(), yt_te['label_id'].to_numpy()
print('Train:', len(tr_txt), '| Eval (development-exposed):', len(te_txt))"""),
        md("## 2. Live 5-Fold Leakage-Safe GridSearchCV (All 7 Models)"),
        code("""tuned = train_and_tune_text_pipelines(
    tr_txt, y_tr, max_features=12000, min_df=2, cv_folds=5, scoring='f1_macro', seed=RANDOM_SEED, verbose=True
)
rows = []
for name, info in tuned.items():
    yp, yprob, inf_t = timed_predict(info['estimator'], te_txt)
    m = compute_classification_metrics(y_te, yp, yprob, training_time=info['training_time_sec'], inference_time=inf_t, model_name=name)
    m['cv_macro_f1'] = round(info['best_cv_score'], 4)
    m['best_params'] = str(info['best_params'])
    rows.append(m)

ml_df = pd.DataFrame([{k: r[k] for k in ['model', 'cv_macro_f1', 'accuracy', 'macro_f1', 'weighted_f1', 'roc_auc_ovr', 'training_time_sec']} for r in rows])
display(ml_df.sort_values('cv_macro_f1', ascending=False))
best_cv_model = max(rows, key=lambda r: r['cv_macro_f1'])
print('Best ML model selected by mean CV Macro F1:', best_cv_model['model'], 'CV=', best_cv_model['cv_macro_f1'])"""),
    ])

    # 04_DNN_From_Scratch.ipynb — Actually checks gradients, tests reg scaling, trains pure-NumPy DNN!
    save_nb("04_DNN_From_Scratch.ipynb", [
        md("# 04 — Deep Neural Network Implemented 100% From Scratch (Pure NumPy)\n\nVerifies zero DL framework imports, runs live finite-difference gradient checking, checks mini-batch weighted-average gradient consistency with `reg_samples=n_train`, and trains the scratch DNN displaying **comparable unweighted data-only** training vs validation cross-entropy."),
        code(SETUP + """
import joblib
from sklearn.metrics import f1_score
from src.neural_network import ScratchDNN, one_hot_encode
from src.regularization import EarlyStopping
from src.utils import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED"""),
        md("## 1. Live Finite-Difference Gradient Check (All 4 Activations + L1/L2/Dropout)"),
        code("""rng = np.random.default_rng(7)
X_chk = rng.normal(0.0, 0.8, size=(6, 5))
y_chk = np.array([0, 1, 2, 1, 0, 2])
gc_rows = []
for act in ['sigmoid', 'tanh', 'relu', 'leaky_relu']:
    net = ScratchDNN(5, [6, 4], 3, activation=act, initialization='xavier' if act in ('sigmoid', 'tanh') else 'he', l2_lambda=0.05, seed=7)
    r = net.gradient_check(X_chk, y_chk, epsilon=1e-6, tolerance=1e-5)
    gc_rows.append({'config': act, 'rel_error': f\"{r['relative_error']:.2e}\", 'max_abs_err': f\"{r['max_abs_error']:.2e}\", 'passed': r['passed']})

net_reg = ScratchDNN(5, [6, 4], 3, activation='tanh', initialization='xavier', l1_lambda=0.02, l2_lambda=0.05, dropout_rate=0.25, seed=99)
for w in net_reg.weights:
    w[np.abs(w) < 0.02] = 0.05
r_reg = net_reg.gradient_check(X_chk, y_chk, epsilon=1e-6, tolerance=1e-5)
gc_rows.append({'config': 'tanh+L1+L2+Dropout', 'rel_error': f\"{r_reg['relative_error']:.2e}\", 'max_abs_err': f\"{r_reg['max_abs_error']:.2e}\", 'passed': r_reg['passed']})
display(pd.DataFrame(gc_rows))"""),
        md("## 2. Train Pure-NumPy Scratch DNN Live (Comparable Unweighted CE Loss)"),
        code("""splits_dir = PROCESSED_DATA_DIR / 'splits'
yt_tr = pd.read_csv(splits_dir / 'youtube_train.csv')
yt_va = pd.read_csv(splits_dir / 'youtube_val.csv')
vec = joblib.load(MODELS_DIR / 'yt_tfidf_vectorizer.joblib')
svd, scaler = joblib.load(MODELS_DIR / 'yt_svd_scaler_250.joblib')
X_tr = scaler.transform(svd.transform(vec.transform(yt_tr['cleaned_text'].astype(str).tolist())))
X_va = scaler.transform(svd.transform(vec.transform(yt_va['cleaned_text'].astype(str).tolist())))
y_tr, y_va = yt_tr['label_id'].to_numpy(), yt_va['label_id'].to_numpy()
cnt = np.bincount(y_tr, minlength=3).astype(np.float64)
cw = {i: float(len(y_tr) / (3.0 * cnt[i])) for i in range(3)}

dnn_base = ScratchDNN(X_tr.shape[1], [128, 64], 3, activation='relu', initialization='he', seed=RANDOM_SEED)
print('Architecture:', dnn_base.layer_sizes, '| Total parameters:', dnn_base.parameter_count())
h_base = dnn_base.fit(X_tr, y_tr, optimizer='adam', learning_rate=0.001, epochs=40, batch_size=32, X_val=X_va, y_val=y_va, class_weight=cw, seed=RANDOM_SEED, verbose=True, log_every=10)

ep = np.arange(1, len(h_base['train_loss']) + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].plot(ep, h_base['train_loss'], label='Train CE (unweighted, no reg)')
axes[0].plot(ep, h_base['val_loss'], '--', label='Val CE (unweighted, no reg)')
axes[0].set_title('Comparable Cross-Entropy Loss Curve')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('CE Loss'); axes[0].legend()
axes[1].plot(ep, h_base['train_acc'], label='Train Acc')
axes[1].plot(ep, h_base['val_acc'], '--', label='Val Acc')
axes[1].set_title('Accuracy Curve')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy'); axes[1].legend()
plt.tight_layout(); plt.show()"""),
        md("## 3. With Corrected Regularization (L2 + Inverted Dropout + Early Stopping)"),
        code("""dnn_reg = ScratchDNN(X_tr.shape[1], [128, 64], 3, activation='relu', initialization='he', l2_lambda=3.0, dropout_rate=0.3, seed=RANDOM_SEED)
es = EarlyStopping(patience=8, mode='min')
h_reg = dnn_reg.fit(X_tr, y_tr, optimizer='adam', learning_rate=0.001, epochs=60, batch_size=32, X_val=X_va, y_val=y_va, early_stopping=es, class_weight=cw, seed=RANDOM_SEED, verbose=True, log_every=10)
vp = dnn_reg.predict(X_va)
print(f'Best epoch: {dnn_reg.best_epoch} | Val Acc: {np.mean(vp==y_va):.4f} | Val Macro F1: {f1_score(y_va, vp, average=\"macro\"):.4f} | Min Val CE: {min(h_reg[\"val_loss\"]):.4f}')"""),
    ])

    # 05_Optimizer_Comparison.ipynb — Actually executes all 6 optimizers with fixed LR=0.001!
    save_nb("05_Optimizer_Comparison.ipynb", [
        md("# 05 — Six Optimization Algorithms from Scratch (Fixed LR = 0.001)\n\nRuns all six optimizers on the **identical `[250, 64, 32, 3]` architecture** starting from **independent deep copies of identical initial weights**. Update budgets are inherently unequal (`Batch GD=60`, `Mini-Batch=4,200`, `SGD=44,380`). Selects best optimizer by **validation Macro F1**."),
        code(SETUP + """
import joblib
from sklearn.metrics import f1_score
from src.neural_network import ScratchDNN
from src.utils import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED

splits_dir = PROCESSED_DATA_DIR / 'splits'
yt_tr = pd.read_csv(splits_dir / 'youtube_train.csv')
yt_va = pd.read_csv(splits_dir / 'youtube_val.csv')
vec = joblib.load(MODELS_DIR / 'yt_tfidf_vectorizer.joblib')
svd, scaler = joblib.load(MODELS_DIR / 'yt_svd_scaler_250.joblib')
X_tr = scaler.transform(svd.transform(vec.transform(yt_tr['cleaned_text'].astype(str).tolist())))
X_va = scaler.transform(svd.transform(vec.transform(yt_va['cleaned_text'].astype(str).tolist())))
y_tr, y_va = yt_tr['label_id'].to_numpy(), yt_va['label_id'].to_numpy()
cnt = np.bincount(y_tr, minlength=3).astype(np.float64)
cw = {i: float(len(y_tr) / (3.0 * cnt[i])) for i in range(3)}

ref = ScratchDNN(X_tr.shape[1], [64, 32], 3, activation='tanh', initialization='xavier', seed=RANDOM_SEED)
init_w, init_b = ref.get_parameters()"""),
        md("## 1. Run All 6 Scratch Optimizers Live (Fixed Learning Rate = 0.001)"),
        code("""FIXED_LR = 0.001
configs = [
    ('batch_gd', 'Batch GD', 60, None, {}),
    ('sgd', 'SGD', 20, 1, {}),
    ('minibatch_gd', 'Mini-Batch GD', 60, 32, {}),
    ('momentum', 'Momentum', 60, 32, {'beta': 0.9}),
    ('rmsprop', 'RMSProp', 60, 32, {}),
    ('adam', 'Adam', 60, 32, {}),
]
histories, rows = {}, []
for key, label, epochs, bs, extra in configs:
    dnn = ScratchDNN(X_tr.shape[1], [64, 32], 3, activation='tanh', initialization='xavier', seed=RANDOM_SEED)
    dnn.set_parameters([w.copy() for w in init_w], [b.copy() for b in init_b])
    h = dnn.fit(X_tr, y_tr, optimizer=key, learning_rate=FIXED_LR, epochs=epochs, batch_size=bs, X_val=X_va, y_val=y_va, class_weight=cw, seed=RANDOM_SEED, **extra)
    vp = dnn.predict(X_va)
    histories[label] = h
    rows.append({
        'optimizer': label, 'lr': FIXED_LR, 'epochs': epochs, 'updates': dnn.total_updates,
        'val_acc': round(float(np.mean(vp == y_va)), 4),
        'val_macro_f1': round(float(f1_score(y_va, vp, average='macro')), 4),
        'min_val_ce': round(float(min(h['val_loss'])), 4),
        'train_time_s': round(dnn.training_time, 2),
    })

opt_live = pd.DataFrame(rows)
display(opt_live)
print('Best optimizer on VALIDATION Macro F1:', opt_live.sort_values(['val_macro_f1', 'min_val_ce'], ascending=[False, True]).iloc[0]['optimizer'])"""),
        md("## 2. Live Convergence Plot (Comparable Unweighted Cross-Entropy)"),
        code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for label, h in histories.items():
    ep = np.arange(1, len(h['train_loss']) + 1)
    axes[0].plot(ep, h['train_loss'], label=label)
    axes[1].plot(ep, h['val_loss'], label=label)
axes[0].set_title('Train CE Loss (Unweighted, No Reg)'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('CE Loss'); axes[0].legend()
axes[1].set_title('Validation CE Loss (Unweighted, No Reg)'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('CE Loss'); axes[1].legend()
plt.tight_layout(); plt.show()"""),
    ])

    # 06_Hyperparameter_Tuning.ipynb — Runs live limited Random Search incl. L2 & dropout!
    save_nb("06_Hyperparameter_Tuning.ipynb", [
        md("# 06 — Limited Random Search Hyperparameter Tuning (Scratch DNN)\n\nExecutes a reproducible **limited Random Search** (12 live trials in notebook; 24 trials in `main.py`) over architecture, activation, initialization, optimizer, learning rate, batch size, **L2 coefficient**, and **inverted dropout rate**, selecting strictly on validation Macro F1 (tiebreak: validation CE loss)."),
        code(SETUP + """
import joblib
from src.hyperparameter_tuning import SEARCH_SPACE, run_random_search
from src.utils import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED

print('Search space:', json.dumps(SEARCH_SPACE, indent=2))
splits_dir = PROCESSED_DATA_DIR / 'splits'
yt_tr = pd.read_csv(splits_dir / 'youtube_train.csv')
yt_va = pd.read_csv(splits_dir / 'youtube_val.csv')
vec = joblib.load(MODELS_DIR / 'yt_tfidf_vectorizer.joblib')
svd, scaler = joblib.load(MODELS_DIR / 'yt_svd_scaler_250.joblib')
X_tr = scaler.transform(svd.transform(vec.transform(yt_tr['cleaned_text'].astype(str).tolist())))
X_va = scaler.transform(svd.transform(vec.transform(yt_va['cleaned_text'].astype(str).tolist())))
y_tr, y_va = yt_tr['label_id'].to_numpy(), yt_va['label_id'].to_numpy()
cnt = np.bincount(y_tr, minlength=3).astype(np.float64)
cw = {i: float(len(y_tr) / (3.0 * cnt[i])) for i in range(3)}"""),
        md("## 1. Execute Limited Random Search Live (12 Trials)"),
        code("""records, best_rec, best_model = run_random_search(
    X_tr, y_tr, X_va, y_va, n_trials=12, seed=RANDOM_SEED, early_stop_patience=10, class_weight=cw, verbose=True
)
rs_live = pd.DataFrame(records).sort_values(['val_macro_f1', 'best_val_loss'], ascending=[False, True])
display(rs_live[['trial', 'hidden_layers', 'activation', 'initialization', 'optimizer', 'learning_rate', 'batch_size', 'l2_lambda', 'dropout_rate', 'val_macro_f1', 'best_val_loss']])
print('\\nFull 24-trial main.py validation winner:')
print((ROOT / 'results' / 'metrics' / 'dnn_best_hyperparams.json').read_text(encoding='utf-8'))"""),
    ])

    # 07_Final_Evaluation.ipynb — Actually loads frozen pipelines + frozen DNN & runs evaluation!
    save_nb("07_Final_Evaluation.ipynb", [
        md("# 07 — Final Evaluation & Error Analysis (Frozen Models)\n\nLoads the frozen saved Scikit-learn raw-text Pipelines and pure-NumPy `ScratchDNN`, runs real predictions on `youtube_test.csv` (**explicitly noted as development-exposed / exploratory** from earlier iterations), computes all metrics from live predictions, and displays real misclassified examples."),
        code(SETUP + """
import joblib
from sklearn.metrics import ConfusionMatrixDisplay
from src.neural_network import ScratchDNN
from src.evaluation import compute_classification_metrics, timed_predict, build_error_analysis_df
from src.utils import CLASS_NAMES, ID_TO_LABEL, MODELS_DIR, PROCESSED_DATA_DIR"""),
        md("## 1. Load Frozen Models & Evaluate on `youtube_test.csv` (Development-Exposed)"),
        code("""splits_dir = PROCESSED_DATA_DIR / 'splits'
yt_te = pd.read_csv(splits_dir / 'youtube_test.csv')
te_txt = yt_te['cleaned_text'].astype(str).tolist()
y_te = yt_te['label_id'].to_numpy()

vec = joblib.load(MODELS_DIR / 'yt_tfidf_vectorizer.joblib')
svd, scaler = joblib.load(MODELS_DIR / 'yt_svd_scaler_250.joblib')
X_te_dnn = scaler.transform(svd.transform(vec.transform(te_txt)))

rows, preds_map = [], {}
for key, label in [
    ('yt_pipeline_knn.joblib', 'KNN'),
    ('yt_pipeline_decision_tree.joblib', 'Decision Tree'),
    ('yt_pipeline_random_forest.joblib', 'Random Forest'),
    ('yt_pipeline_naive_bayes.joblib', 'Naive Bayes'),
    ('yt_pipeline_complement_nb.joblib', 'Complement NB'),
    ('yt_pipeline_logistic_regression.joblib', 'Logistic Regression'),
    ('yt_pipeline_svm.joblib', 'SVM'),
]:
    pipe = joblib.load(MODELS_DIR / key)
    yp, yprob, inf_t = timed_predict(pipe, te_txt)
    preds_map[label] = (yp, yprob)
    rows.append(compute_classification_metrics(y_te, yp, yprob, inference_time=inf_t, model_name=label))

dnn = ScratchDNN.load(MODELS_DIR / 'yt_best_dnn')
yp_d, yprob_d, inf_d = timed_predict(dnn, X_te_dnn)
preds_map['DNN – Best Val Config'] = (yp_d, yprob_d)
rows.append(compute_classification_metrics(y_te, yp_d, yprob_d, inference_time=inf_d, model_name='DNN – Best Val Config'))

eval_df = pd.DataFrame([{k: r[k] for k in ['model', 'accuracy', 'precision_macro', 'recall_macro', 'macro_f1', 'weighted_f1', 'roc_auc_ovr', 'inference_time_sec']} for r in rows])
display(eval_df.sort_values('macro_f1', ascending=False))"""),
        md("## 2. Confusion Matrices & Live Error Analysis"),
        code("""run_meta = json.loads((ROOT / 'results' / 'metrics' / 'run_metadata.json').read_text(encoding='utf-8'))
best_ml_name = run_meta['best_cv_ml_model']
print('CV-selected ML model (train folds only):', best_ml_name)
print('Evaluation split exposure status:', run_meta['test_set_exposure_status'])

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, mname in zip(axes, [best_ml_name, 'DNN – Best Val Config']):
    yp, _ = preds_map[mname]
    ConfusionMatrixDisplay.from_predictions(y_te, yp, display_labels=CLASS_NAMES, cmap='Blues', ax=ax, colorbar=False)
    ax.set_title(mname)
plt.tight_layout(); plt.show()

err_ml = build_error_analysis_df(yt_te, y_te, preds_map[best_ml_name][0], preds_map[best_ml_name][1], ID_TO_LABEL, model_name=best_ml_name)
print(f'{best_ml_name} errors: {len(err_ml)}/{len(yt_te)} ({100*len(err_ml)/len(yt_te):.1f}%)')
display(err_ml[['original_text', 'true_label', 'pred_label', 'pred_confidence', 'error_tags']].head(12))"""),
    ])


if __name__ == "__main__":
    main()
