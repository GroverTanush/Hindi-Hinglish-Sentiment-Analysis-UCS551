"""Comprehensive Task 3 Feature Extraction & Dimensionality Reduction benchmark.

Evaluates ALL 7 mandatory Task 3 comparisons strictly on training -> validation
using a fixed lightweight baseline (LogisticRegression, C=1.0, balanced; plus
MultinomialNB sanity row on non-negative sparse matrices):
1. BoW vs TF-IDF
2. Word TF-IDF vs Character TF-IDF
3. Word N-grams vs Character N-grams
4. Chi-square vs no feature selection
5. Mutual Information vs no feature selection
6. Original sparse feature space vs Truncated SVD across [50, 100, 200, 300]
7. Dimensionality-reduced (Truncated SVD & standalone dense PCA) vs original

Also records exact vocabulary size, feature dimensions, sparsity %, memory (MB),
explained variance ratio, fit/train timing, and sample feature tokens.
All transformations fit strictly on training data (or inside CV folds).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import issparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import build_vectorizer
from src.utils import PROCESSED_DATA_DIR, RANDOM_SEED, RESULTS_DIR, TABLES_DIR, save_json

EDA_DIR = RESULTS_DIR / "eda"


def matrix_memory_mb(X) -> float:
    if issparse(X):
        nbytes = int(X.data.nbytes + X.indices.nbytes + X.indptr.nbytes)
    else:
        nbytes = int(X.nbytes)
    return round(nbytes / (1024 * 1024), 4)


def matrix_sparsity_pct(X) -> float:
    total = int(X.shape[0] * X.shape[1])
    if total == 0:
        return 0.0
    if issparse(X):
        nnz = int(X.nnz)
    else:
        nnz = int(np.count_nonzero(X))
    return round(100.0 * (1.0 - nnz / total), 2)


def run_task3_benchmark() -> dict[str, Any]:
    splits_dir = PROCESSED_DATA_DIR / "splits"
    tr = pd.read_csv(splits_dir / "youtube_train.csv")
    va = pd.read_csv(splits_dir / "youtube_val.csv")

    tr_txt = tr["cleaned_text"].fillna("").astype(str).tolist()
    va_txt = va["cleaned_text"].fillna("").astype(str).tolist()
    y_tr = tr["label_id"].to_numpy()
    y_va = va["label_id"].to_numpy()

    def eval_lr(Xtr, Xva, name: str, category: str, exp_var: float | None = None, note: str = "") -> dict[str, Any]:
        clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        t0 = time.perf_counter()
        clf.fit(Xtr, y_tr)
        tt = time.perf_counter() - t0
        preds = clf.predict(Xva)
        return {
            "category": category,
            "config": name,
            "orig_dims": int(Xtr.shape[1]) if category != "Dimensionality Reduction" else orig_wc_dims,
            "n_features": int(Xtr.shape[1]),
            "sparsity_pct": matrix_sparsity_pct(Xtr),
            "memory_mb": matrix_memory_mb(Xtr),
            "explained_var": round(exp_var, 4) if exp_var is not None else None,
            "train_sec": round(tt, 4),
            "val_accuracy": round(float(np.mean(preds == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, preds, average="macro")), 4),
            "val_weighted_f1": round(float(f1_score(y_va, preds, average="weighted")), 4),
            "note": note,
        }

    # 1. BoW vs TF-IDF & Word vs Char & N-grams
    rows: list[dict[str, Any]] = []
    vec_specs = [
        ("bow_word", "BoW Word (1,1)", "BoW vs TF-IDF"),
        ("bow_word_ngram", "BoW Word (1,2)", "Word vs Char N-grams"),
        ("bow_char", "BoW Char (3,5)", "Word vs Char N-grams"),
        ("tfidf_word", "TF-IDF Word (1,1)", "BoW vs TF-IDF"),
        ("tfidf_word_ngram", "TF-IDF Word (1,2)", "Word vs Char N-grams"),
        ("tfidf_char", "TF-IDF Char (3,5)", "Word vs Char N-grams"),
        ("tfidf_word_char", "TF-IDF Word (1,2) + Char (3,5)", "Combined"),
    ]
    sample_examples = {}
    base_Xtr, base_Xva = None, None
    orig_wc_dims = 0

    for kind, label, cat in vec_specs:
        vec = build_vectorizer(kind, max_features=12000, min_df=2)
        Xtr = vec.fit_transform(tr_txt)
        Xva = vec.transform(va_txt)
        if kind == "tfidf_word_char":
            base_Xtr, base_Xva = Xtr, Xva
            orig_wc_dims = int(Xtr.shape[1])
            sample_examples["tfidf_word_sample_terms"] = list(vec.word_vec.get_feature_names_out()[:15])
            sample_examples["tfidf_char_sample_terms"] = list(vec.char_vec.get_feature_names_out()[:15])
        if kind == "bow_word":
            sample_examples["bow_word_sample_terms"] = list(vec.get_feature_names_out()[:15])
            sample_examples["bow_row0_nonzero"] = int(Xtr[0].nnz)
        rows.append(eval_lr(Xtr, Xva, label, cat))

    # Leakage-safe MultinomialNB baseline on TF-IDF Word (1,2) via 5-fold CV Pipeline
    nb_pipe = Pipeline([
        ("vec", build_vectorizer("tfidf_word_ngram", max_features=12000, min_df=2)),
        ("nb", MultinomialNB(alpha=0.5)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_nb_f1 = float(np.mean(cross_val_score(nb_pipe, tr_txt, y_tr, cv=cv, scoring="f1_macro")))

    # 2. Feature selection (Chi-square & Mutual Information, train-only fit)
    assert base_Xtr is not None and base_Xva is not None
    # Non-negativity verification for chi2
    assert float(base_Xtr.min()) >= 0.0, "Chi-square requires non-negative features!"

    for k in (500, 1000, 2500):
        sel_chi = SelectKBest(score_func=chi2, k=min(k, orig_wc_dims))
        Xtr_c = sel_chi.fit_transform(base_Xtr, y_tr)
        Xva_c = sel_chi.transform(base_Xva)
        rows.append(eval_lr(Xtr_c, Xva_c, f"TF-IDF W+C + Chi2 (k={k})", "Feature Selection", note="non-negative verified"))

    def mi_binary(X, y):
        return mutual_info_classif((X > 0).astype(np.int32), y, random_state=RANDOM_SEED, discrete_features=True)

    for k in (500, 1000, 2500):
        sel_mi = SelectKBest(score_func=mi_binary, k=min(k, orig_wc_dims))
        Xtr_m = sel_mi.fit_transform(base_Xtr, y_tr)
        Xva_m = sel_mi.transform(base_Xva)
        rows.append(eval_lr(Xtr_m, Xva_m, f"TF-IDF W+C + MI (k={k})", "Feature Selection", note="discrete binary presence MI"))

    # 3. Truncated SVD sweep across [50, 100, 200, 300]
    svd_rows = []
    for n_comp in (50, 100, 200, 300):
        t0 = time.perf_counter()
        svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_SEED)
        Xtr_s = svd.fit_transform(base_Xtr)
        Xva_s = svd.transform(base_Xva)
        svd_fit_s = time.perf_counter() - t0
        ev = float(svd.explained_variance_ratio_.sum())
        r = eval_lr(Xtr_s, Xva_s, f"TruncatedSVD ({n_comp}d)", "Dimensionality Reduction", exp_var=ev, note=f"svd_fit={svd_fit_s:.2f}s")
        rows.append(r)
        svd_rows.append(r)

    # 4. Standalone PCA on feasible dense Chi2-selected top-500 features (avoids huge 11k dense blowup!)
    sel500 = SelectKBest(score_func=chi2, k=500)
    Xtr_500 = sel500.fit_transform(base_Xtr, y_tr).toarray().astype(np.float32)
    Xva_500 = sel500.transform(base_Xva).toarray().astype(np.float32)
    for n_comp in (50, 100, 200):
        t0 = time.perf_counter()
        pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
        Xtr_p = pca.fit_transform(Xtr_500)
        Xva_p = pca.transform(Xva_500)
        pca_fit_s = time.perf_counter() - t0
        ev = float(pca.explained_variance_ratio_.sum())
        rows.append(eval_lr(Xtr_p, Xva_p, f"PCA on Chi2-500 ({n_comp}d)", "Dimensionality Reduction", exp_var=ev, note=f"dense_input_mb={matrix_memory_mb(Xtr_500)}; pca_fit={pca_fit_s:.2f}s"))

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(TABLES_DIR / "task3_feature_comparison.csv", index=False)

    # Plot SVD & PCA dimensionality curves + full Task 3 bar comparison
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    df_s = pd.DataFrame(svd_rows)
    axes[0].plot(df_s["n_features"], df_s["val_macro_f1"], marker="o", linewidth=2.2, color="#2980B9", label="Val Macro F1")
    ax_r = axes[0].twinx()
    ax_r.plot(df_s["n_features"], df_s["explained_var"], marker="s", linestyle="--", linewidth=2.0, color="#E67E22", label="Explained Variance")
    axes[0].set_title("Truncated SVD Sweep (50 → 300 dims)", fontweight="bold")
    axes[0].set_xlabel("Reduced Dimensions")
    axes[0].set_ylabel("Validation Macro F1", color="#2980B9")
    ax_r.set_ylabel("Explained Variance Ratio", color="#E67E22")

    df_plot = comp_df.sort_values("val_macro_f1", ascending=True)
    axes[1].barh(df_plot["config"], df_plot["val_macro_f1"], color=sns.color_palette("viridis", len(df_plot)))
    axes[1].set_title("Task 3 Feature & DR Comparison (Val Macro F1)", fontweight="bold")
    axes[1].set_xlabel("Validation Macro F1 (Fixed LR Baseline)")
    axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "task3_feature_dr_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    diagnostics = {
        "baseline_classifier": "LogisticRegression(C=1.0, max_iter=1500, class_weight='balanced', random_state=42)",
        "leakage_safe_mnb_5fold_cv_macro_f1": round(cv_nb_f1, 4),
        "tfidf_word_char_orig_dims": orig_wc_dims,
        "pca_dense_input_shape": list(Xtr_500.shape),
        "pca_dense_input_mb": matrix_memory_mb(Xtr_500),
        "sample_features": sample_examples,
        "best_validation_config": comp_df.sort_values("val_macro_f1", ascending=False).iloc[0].to_dict(),
    }
    save_json(diagnostics, RESULTS_DIR / "metrics" / "task3_diagnostics.json")
    print(comp_df[["config", "n_features", "sparsity_pct", "memory_mb", "explained_var", "val_accuracy", "val_macro_f1"]].to_string(index=False))
    print(f"\nLeakage-safe MultinomialNB Pipeline 5-fold CV Macro F1 (train only): {cv_nb_f1:.4f}")
    return diagnostics


if __name__ == "__main__":
    import seaborn as sns
    run_task3_benchmark()
