"""Generate all 7 structured UCS551 Jupyter notebooks using nbformat."""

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


SETUP_SNIPPET = """import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print('Project root:', ROOT)
"""


def save_nb(name: str, cells: list):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = NB_DIR / name
    nbf.write(nb, path)
    print(f"Wrote {path.name}")


def main():
    # 01_EDA.ipynb
    save_nb("01_EDA.ipynb", [
        md("# 01 — Exploratory Data Analysis (EDA)\n**UCS551 Mini Project: Hindi–Hinglish YouTube Comment Sentiment Analysis**"),
        code(SETUP_SNIPPET),
        md("## 1. Dataset Manifest & Provenance"),
        code("manifest = pd.read_csv(ROOT / 'data' / 'dataset_manifest.csv')\nmanifest"),
        md("## 2. Primary Dataset: Hinglish YouTube Comments (`shae2977`)"),
        code("""yt = pd.read_csv(ROOT / 'data' / 'processed' / 'youtube_hinglish_clean.csv')
comb = pd.read_csv(ROOT / 'data' / 'processed' / 'combined_hindi_hinglish_clean.csv')
print('YouTube clean shape:', yt.shape, '| Unique videos:', yt['video_id'].nunique())
print('Class distribution:\\n', yt['sentiment'].value_counts())
print('\\nCombined clean shape:', comb.shape)
print('By source:\\n', comb['source_dataset'].value_counts())
yt[['original_text', 'cleaned_text', 'sentiment', 'script', 'word_len', 'emoji_count']].head(8)"""),
        md("## 3. Statistical Properties, Top Words & Emojis"),
        code("""eda = json.loads((ROOT / 'results' / 'metrics' / 'eda_summary.json').read_text(encoding='utf-8'))
print(json.dumps(eda, indent=2, ensure_ascii=False))
display(pd.read_csv(ROOT / 'results' / 'tables' / 'top_words_youtube_by_sentiment.csv').head(15))
display(pd.read_csv(ROOT / 'results' / 'tables' / 'top_emojis_youtube.csv').head(15))"""),
        md("## 4. EDA Visualizations"),
        code("""for p in ['eda_youtube_class_distribution.png', 'eda_combined_class_distribution.png', 'eda_youtube_length_distribution.png', 'eda_script_distribution.png']:
    img_path = ROOT / 'results' / 'plots' / p
    if img_path.exists():
        print(p)
        display(Image(filename=str(img_path)))"""),
    ])

    # 02_Preprocessing_Features.ipynb
    save_nb("02_Preprocessing_Features.ipynb", [
        md("# 02 — Preprocessing, Leakage-Free Splits & Feature Extraction"),
        code(SETUP_SNIPPET + "\nfrom src.preprocessing import clean_text, detect_script, NEGATION_WORDS"),
        md("## 1. Reusable Hindi/Hinglish Cleaning Examples"),
        code("""samples = [
    'Bhai ye video bilkul accha nahi tha 😢 https://youtu.be/abc @creator',
    'BOHOOOOT mast recipe hai mam!! 🔥👍',
    'यह फिल्म बिल्कुल पसंद नहीं आई।',
]
for s in samples:
    print('RAW:    ', s)
    print('CLEAN:  ', clean_text(s, remove_stopwords=False, keep_emojis=True))
    print('NO-SW:  ', clean_text(s, remove_stopwords=True, keep_emojis=True))
    print('SCRIPT: ', detect_script(s), '\\n')"""),
        md("## 2. Leakage-Free 70/15/15 Splits & Video-Level Group Check"),
        code("""splits_dir = ROOT / 'data' / 'processed' / 'splits'
for prefix in ['youtube', 'sentihin', 'iam_tsr', 'combined']:
    tr = pd.read_csv(splits_dir / f'{prefix}_train.csv')
    va = pd.read_csv(splits_dir / f'{prefix}_val.csv')
    te = pd.read_csv(splits_dir / f'{prefix}_test.csv')
    overlap = len(set(tr['dedup_key']) & set(te['dedup_key']))
    print(f'{prefix:10s} | train={len(tr):4d} val={len(va):4d} test={len(te):4d} | train-test overlap={overlap}')"""),
        md("## 3. Feature Extraction, Selection (Chi2/MI) & DR (SVD/PCA) Results"),
        code("""feat_df = pd.read_csv(ROOT / 'results' / 'tables' / 'feature_extraction_ablation.csv')
display(feat_df)
display(pd.read_csv(ROOT / 'results' / 'tables' / 'preprocessing_ablation.csv'))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'feature_extraction_comparison.png')))"""),
    ])

    # 03_Traditional_ML.ipynb
    save_nb("03_Traditional_ML.ipynb", [
        md("# 03 — Traditional Machine Learning Models & Hyperparameter Tuning (Scikit-learn)"),
        code(SETUP_SNIPPET),
        md("## 1. Tuned Traditional ML Results (YouTube Hinglish Test Set, n=476)\nModels: KNN, Decision Tree, Random Forest, Naive Bayes, Complement NB, Logistic Regression, SVM (Calibrated LinearSVC)."),
        code("""comp = pd.read_csv(ROOT / 'results' / 'tables' / 'master_model_comparison_youtube.csv')
ml_only = comp[~comp['model'].str.contains('DNN')]
display(ml_only.sort_values('macro_f1', ascending=False))"""),
        md("## 2. Best Cross-Validation Hyperparameters"),
        code("""all_m = json.loads((ROOT / 'results' / 'metrics' / 'master_model_metrics_youtube.json').read_text(encoding='utf-8'))
for r in all_m:
    if 'DNN' not in r['model']:
        print(f"{r['model']:20s} | CV_F1={r.get('cv_macro_f1')} | Test_F1={r['macro_f1']:.4f} | params={r.get('best_params')}")"""),
        md("## 3. Per-Dataset Comparison (YouTube, SentiHin-2500, iam-tsr, Combined)"),
        code("""display(pd.read_csv(ROOT / 'results' / 'tables' / 'per_dataset_comparison.csv'))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'confusion_matrices_youtube.png')))"""),
    ])

    # 04_DNN_From_Scratch.ipynb
    save_nb("04_DNN_From_Scratch.ipynb", [
        md("# 04 — Deep Neural Network Implemented 100% From Scratch (Pure NumPy)\nZero TensorFlow, Keras, PyTorch, JAX, or MLPClassifier used."),
        code(SETUP_SNIPPET + "\nfrom src.neural_network import ScratchDNN"),
        md("## 1. Mathematical Finite-Difference Gradient Check Verification"),
        code("""gc = json.loads((ROOT / 'results' / 'metrics' / 'gradient_check_results.json').read_text(encoding='utf-8'))
pd.DataFrame([{k: r[k] for k in ['activation', 'architecture', 'relative_error', 'max_abs_error', 'params_checked', 'passed']} for r in gc])"""),
        md("## 2. Live Pure-NumPy Gradient Check Demonstration"),
        code("""rng = np.random.default_rng(7)
X_chk = rng.normal(0, 0.8, size=(6, 5))
y_chk = np.array([0, 1, 2, 1, 0, 2])
net = ScratchDNN(input_dim=5, hidden_layers=[6, 4], output_dim=3, activation='relu', initialization='he', l2_lambda=0.05, seed=7)
res = net.gradient_check(X_chk, y_chk)
print('Passed:', res['passed'], '| Relative Error:', f"{res['relative_error']:.2e}")
pd.DataFrame(res['per_layer'])"""),
        md("## 3. Activation Function & Weight Initialization Comparisons"),
        code("""display(pd.read_csv(ROOT / 'results' / 'tables' / 'activation_comparison.csv'))
display(pd.read_csv(ROOT / 'results' / 'tables' / 'initialization_comparison.csv'))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'mandatory_03_activation_comparison.png')))"""),
        md("## 4. Regularization Ablation (L1, L2, Inverted Dropout, Early Stopping)"),
        code("""display(pd.read_csv(ROOT / 'results' / 'tables' / 'regularization_ablation.csv'))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'regularization_comparison.png')))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'mandatory_02_overfitting_loss_curve.png')))"""),
    ])

    # 05_Optimizer_Comparison.ipynb
    save_nb("05_Optimizer_Comparison.ipynb", [
        md("# 05 — Six Optimization Algorithms from Scratch (Controlled Comparison)\nBatch GD, SGD, Mini-Batch GD, Momentum, RMSProp, and Adam — identical architecture `[250, 64, 32, 3]`, identical initial weights, and identical dataset splits."),
        code(SETUP_SNIPPET),
        md("## 1. Quantitative Optimizer Comparison Table"),
        code("""opt_df = pd.read_csv(ROOT / 'results' / 'tables' / 'optimizer_comparison.csv')
display(opt_df[['model', 'learning_rate', 'batch_size', 'epochs', 'num_updates', 'accuracy', 'macro_f1', 'min_val_loss', 'loss_std_tail', 'training_time_sec']])"""),
        md("## 2. Mandatory Plot 1: Mini-Batch GD vs Momentum vs Adam"),
        code("display(Image(filename=str(ROOT / 'results' / 'plots' / 'mandatory_01_optimizer_comparison.png')))"),
        md("## 3. All Six Scratch Optimizers Convergence"),
        code("display(Image(filename=str(ROOT / 'results' / 'plots' / 'all_six_optimizers_comparison.png')))"),
    ])

    # 06_Hyperparameter_Tuning.ipynb
    save_nb("06_Hyperparameter_Tuning.ipynb", [
        md("# 06 — Scratch DNN Hyperparameter Tuning (Manual Random Search)"),
        code(SETUP_SNIPPET),
        md("## 1. Best Hyperparameters Selected on Validation Set"),
        code("""best_hp = json.loads((ROOT / 'results' / 'metrics' / 'dnn_best_hyperparams.json').read_text(encoding='utf-8'))
print(json.dumps(best_hp, indent=2))"""),
        md("## 2. All 24 Random Search Trials (Sorted by Validation Macro F1)"),
        code("""rs_df = pd.read_csv(ROOT / 'results' / 'tables' / 'dnn_random_search_results.csv')
display(rs_df.sort_values('val_macro_f1', ascending=False))"""),
        md("## 3. Learning Rate & Batch Size Sweeps"),
        code("""display(pd.read_csv(ROOT / 'results' / 'tables' / 'learning_rate_sweep.csv'))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'learning_rate_comparison.png')))
display(pd.read_csv(ROOT / 'results' / 'tables' / 'batch_size_sweep.csv'))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'batch_size_comparison.png')))"""),
        md("## 4. Best Tuned Scratch DNN Learning Curves"),
        code("display(Image(filename=str(ROOT / 'results' / 'plots' / 'best_dnn_learning_curves.png')))"),
    ])

    # 07_Final_Evaluation.ipynb
    save_nb("07_Final_Evaluation.ipynb", [
        md("# 07 — Final Evaluation, Cross-Domain Shift & Error Analysis"),
        code(SETUP_SNIPPET),
        md("## 1. Master Comparison Table (YouTube Hinglish Independent Test Set, n=476)"),
        code("""comp = pd.read_csv(ROOT / 'results' / 'tables' / 'master_model_comparison_youtube.csv')
display(comp.sort_values('macro_f1', ascending=False))"""),
        md("## 2. Mandatory Plot 4: Traditional ML vs Scratch DNN"),
        code("""display(Image(filename=str(ROOT / 'results' / 'plots' / 'mandatory_04_ml_vs_dnn_comparison.png')))
display(Image(filename=str(ROOT / 'results' / 'plots' / 'training_time_comparison.png')))"""),
        md("## 3. Cross-Domain Generalization & Additional Research"),
        code("""display(pd.read_csv(ROOT / 'results' / 'tables' / 'cross_domain_generalization.csv'))
extra = json.loads((ROOT / 'results' / 'metrics' / 'additional_research_results.json').read_text(encoding='utf-8'))
print(json.dumps(extra, indent=2, ensure_ascii=False))"""),
        md("## 4. Error Analysis on Actual Misclassified Comments"),
        code("""err_sum = json.loads((ROOT / 'results' / 'error_analysis' / 'error_analysis_summary.json').read_text(encoding='utf-8'))
print('Best ML:', err_sum['best_ml_model'], '| Errors:', err_sum['best_ml_error_count'], '| Tags:', err_sum['best_ml_tag_counts'])
print('Best DNN Errors:', err_sum['best_dnn_error_count'], '| Tags:', err_sum['best_dnn_tag_counts'])
display(pd.read_csv(ROOT / 'results' / 'error_analysis' / 'errors_best_ml_youtube.csv')[['original_text', 'true_label', 'pred_label', 'pred_confidence', 'error_tags']].head(12))
display(pd.read_csv(ROOT / 'results' / 'error_analysis' / 'errors_best_dnn_youtube.csv')[['original_text', 'true_label', 'pred_label', 'pred_confidence', 'error_tags']].head(12))"""),
    ])


if __name__ == "__main__":
    main()
