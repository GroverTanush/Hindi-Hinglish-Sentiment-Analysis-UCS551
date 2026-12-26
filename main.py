"""Master end-to-end experiment pipeline (Audited & Remediated — UCS551).

Key methodological guarantees enforced after audit:
1. Pure-NumPy Scratch DNN with corrected full-dataset regularization gradient
   scaling (``reg_samples=n_train``) and comparable unweighted data-only
   training vs. validation cross-entropy loss curves.
2. Hindi/Devanagari-safe multilingual tokenization across BoW/TF-IDF pipelines.
3. Leakage-safe Scikit-learn ``Pipeline`` inside ``GridSearchCV`` so TF-IDF
   vocabulary and IDF fit strictly inside each CV training fold.
4. ALL model/optimizer/hyperparameter/regularization/preprocessing selections
   use training and validation data ONLY — NEVER the evaluation set.
5. Controlled 6-optimizer comparison uses identical architecture, identical
   deep-copied initial weights, and a declared FIXED learning rate (0.001)
   with explicit disclosure of unequal parameter-update budgets.
6. Learning-rate and batch-size sweeps use genuine declared initialization
   (no cross-scheme parameter overwrite).
7. Optional SemEval-2020 SentiMix benchmark handled gracefully when absent.
8. Explicit disclosure that the YouTube evaluation split (n=476) was exposed
   during earlier project development (exploratory/development-exposed).
"""

from __future__ import annotations

import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import build_all_processed_datasets
from src.evaluation import build_error_analysis_df, compute_classification_metrics, timed_predict
from src.feature_extraction import (
    apply_feature_selection,
    apply_pca_reduction,
    apply_svd_reduction,
    build_vectorizer,
)
from src.hyperparameter_tuning import run_random_search
from src.neural_network import ScratchDNN
from src.preprocessing import batch_clean_texts, clean_text, extract_emojis
from src.regularization import EarlyStopping
from src.traditional_models import build_tfidf_word_char_union, train_and_tune_text_pipelines
from src.utils import (
    CLASS_NAMES,
    ERROR_ANALYSIS_DIR,
    EXTERNAL_TEST_DIR,
    ID_TO_LABEL,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TABLES_DIR,
    ensure_directories,
    save_json,
    set_global_seed,
)
from src.visualization import (
    plot_activation_comparison,
    plot_all_six_optimizers,
    plot_class_distribution,
    plot_confusion_matrix_grid,
    plot_feature_comparison,
    plot_hyperparameter_search,
    plot_ml_vs_dnn,
    plot_optimizer_comparison_mandatory,
    plot_optimizer_metrics_summary,
    plot_overfitting_curves,
    plot_regularization_comparison,
    plot_script_distribution,
    plot_simple_sweep,
    plot_text_length_distribution,
    plot_training_time,
)

FIXED_OPTIMIZER_LR = 0.001
L2_SWEEP_VALUES = [0.1, 1.0, 3.0, 7.0, 10.0]
L1_SWEEP_VALUES = [0.01, 0.1, 0.7, 1.0]
DROPOUT_SWEEP_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5]
RANDOM_SEARCH_TRIALS = 24


def compute_class_weights_dict(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y, minlength=3).astype(np.float64)
    total = float(len(y))
    return {i: float(total / (3.0 * max(counts[i], 1.0))) for i in range(3)}


def run_gradient_checks() -> list[dict[str, Any]]:
    print("\n[1/8] Running mathematical finite-difference gradient checks...")
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 0.8, size=(6, 5))
    y = np.array([0, 1, 2, 1, 0, 2])
    checks = []

    for act in ("sigmoid", "tanh", "relu", "leaky_relu"):
        dnn = ScratchDNN(
            input_dim=5,
            hidden_layers=[6, 4],
            output_dim=3,
            activation=act,
            initialization="xavier" if act in ("sigmoid", "tanh") else "he",
            l2_lambda=0.05,
            seed=7,
        )
        res = dnn.gradient_check(X, y, epsilon=1e-6, tolerance=1e-5, include_regularization=True)
        checks.append(res)
        print(f"  {act:11s} | rel_err={res['relative_error']:.2e} | max_abs={res['max_abs_error']:.2e} | passed={res['passed']}")

    dnn_reg = ScratchDNN(
        input_dim=5,
        hidden_layers=[6, 4],
        output_dim=3,
        activation="tanh",
        initialization="xavier",
        l1_lambda=0.02,
        l2_lambda=0.05,
        dropout_rate=0.25,
        seed=99,
    )
    for w in dnn_reg.weights:
        w[np.abs(w) < 0.02] = 0.05
    res_reg = dnn_reg.gradient_check(X, y, epsilon=1e-6, tolerance=1e-5, include_regularization=True)
    res_reg["note"] = "tanh + L1(0.02) + L2(0.05) + InvertedDropout(0.25, fixed mask)"
    checks.append(res_reg)
    print(f"  {'reg_combo':11s} | rel_err={res_reg['relative_error']:.2e} | max_abs={res_reg['max_abs_error']:.2e} | passed={res_reg['passed']}")

    save_json(checks, METRICS_DIR / "gradient_check_results.json")
    return checks


def run_eda(yt_clean: pd.DataFrame, comb_clean: pd.DataFrame) -> dict[str, Any]:
    print("\n[2/8] Running Exploratory Data Analysis (EDA) & generating EDA plots...")
    plot_class_distribution(
        yt_clean,
        PLOTS_DIR / "eda_youtube_class_distribution.png",
        title=f"YouTube Hinglish Comments: Class Distribution (n={len(yt_clean):,})",
        group_col=None,
    )
    plot_class_distribution(
        comb_clean,
        PLOTS_DIR / "eda_combined_class_distribution.png",
        title=f"Class Distribution Across All Three Core Datasets (n={len(comb_clean):,})",
        group_col="source_dataset",
    )
    plot_text_length_distribution(
        yt_clean,
        PLOTS_DIR / "eda_youtube_length_distribution.png",
        title="YouTube Hinglish Comment Length Distribution",
    )
    plot_script_distribution(comb_clean, PLOTS_DIR / "eda_script_distribution.png")

    top_words_rows = []
    for cls in CLASS_NAMES:
        texts = yt_clean.loc[yt_clean["sentiment"] == cls, "cleaned_text"].astype(str)
        cnt = Counter(w for t in texts for w in t.split() if len(w) > 1)
        for rank, (w, freq) in enumerate(cnt.most_common(20), start=1):
            top_words_rows.append({"sentiment": cls, "rank": rank, "token": w, "count": freq})
    pd.DataFrame(top_words_rows).to_csv(TABLES_DIR / "top_words_youtube_by_sentiment.csv", index=False, encoding="utf-8")

    emoji_rows = []
    all_emojis: Counter[str] = Counter()
    for cls in CLASS_NAMES:
        em_cnt: Counter[str] = Counter()
        for t in yt_clean.loc[yt_clean["sentiment"] == cls, "original_text"]:
            ems = extract_emojis(t)
            em_cnt.update(ems)
            all_emojis.update(ems)
        for em, c in em_cnt.most_common(12):
            emoji_rows.append({"sentiment": cls, "emoji": em, "count": c})
    pd.DataFrame(emoji_rows).to_csv(TABLES_DIR / "top_emojis_youtube.csv", index=False, encoding="utf-8")

    eda_summary = {
        "youtube_hinglish": {
            "rows": int(len(yt_clean)),
            "mean_word_len": round(float(yt_clean["word_len"].mean()), 2),
            "median_word_len": round(float(yt_clean["word_len"].median()), 2),
            "max_word_len": int(yt_clean["word_len"].max()),
            "mean_char_len": round(float(yt_clean["char_len"].mean()), 2),
            "pct_with_emoji": round(float(100.0 * (yt_clean["emoji_count"] > 0).mean()), 2),
            "unique_videos": int(yt_clean["video_id"].nunique()),
            "class_counts": {k: int(v) for k, v in yt_clean["sentiment"].value_counts().items()},
            "top_10_emojis": all_emojis.most_common(10),
        },
        "combined_core": {
            "rows": int(len(comb_clean)),
            "by_source": {k: int(v) for k, v in comb_clean["source_dataset"].value_counts().items()},
            "by_script": {k: int(v) for k, v in comb_clean["script"].value_counts().items()},
            "class_counts": {k: int(v) for k, v in comb_clean["sentiment"].value_counts().items()},
            "mean_word_len": round(float(comb_clean["word_len"].mean()), 2),
            "pct_with_emoji": round(float(100.0 * (comb_clean["emoji_count"] > 0).mean()), 2),
        },
    }
    save_json(eda_summary, METRICS_DIR / "eda_summary.json")
    return eda_summary


def run_preprocessing_and_feature_ablation(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("\n[3/8] Running validation-only preprocessing & feature ablations (YouTube)...")
    y_tr = tr["label_id"].to_numpy()
    y_va = va["label_id"].to_numpy()

    # Preprocessing ablation STRICTLY on training -> validation split
    prep_rows = []
    for lbl, rm_sw, keep_em, norm_hi, vec_kind in (
        ("Default (norm + keep neg + emojis, W+C)", False, True, True, "tfidf_word_char"),
        ("No Hinglish norm (keep neg + emojis, W+C)", False, True, False, "tfidf_word_char"),
        ("Remove stopwords (keep neg + emojis, W+C)", True, True, True, "tfidf_word_char"),
        ("Strip emojis (keep stopwords, W+C)", False, False, True, "tfidf_word_char"),
        ("Default + Word-only TF-IDF (1,2)", False, True, True, "tfidf_word_ngram"),
        ("Default + Char-only TF-IDF (3,5)", False, True, True, "tfidf_char"),
    ):
        tr_t = batch_clean_texts(tr["original_text"].tolist(), remove_stopwords=rm_sw, keep_emojis=keep_em, normalize_hinglish=norm_hi)
        va_t = batch_clean_texts(va["original_text"].tolist(), remove_stopwords=rm_sw, keep_emojis=keep_em, normalize_hinglish=norm_hi)
        v = build_vectorizer(vec_kind, max_features=12000, min_df=2)
        clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        clf.fit(v.fit_transform(tr_t), y_tr)
        p = clf.predict(v.transform(va_t))
        prep_rows.append({
            "preprocessing_variant": lbl,
            "val_acc": round(float(np.mean(p == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, p, average="macro")), 4),
        })
    prep_df = pd.DataFrame(prep_rows)
    prep_df.to_csv(TABLES_DIR / "preprocessing_ablation.csv", index=False)
    print("  Preprocessing ablation (VALIDATION split):")
    for _, r in prep_df.iterrows():
        print(f"    {r['preprocessing_variant']:44s} | val_acc={r['val_acc']:.4f} | val_F1={r['val_macro_f1']:.4f}")

    # Feature representation, selection & DR comparison on validation split
    texts_tr = tr["cleaned_text"].astype(str).tolist()
    texts_va = va["cleaned_text"].astype(str).tolist()
    texts_te = te["cleaned_text"].astype(str).tolist()

    rows = []
    for kind, label in (
        ("bow_word", "BoW Word (1,1)"),
        ("bow_word_ngram", "BoW Word (1,2)"),
        ("bow_char", "BoW Char (3,5)"),
        ("tfidf_word", "TF-IDF Word (1,1)"),
        ("tfidf_word_ngram", "TF-IDF Word (1,2)"),
        ("tfidf_char", "TF-IDF Char (3,5)"),
        ("tfidf_word_char", "TF-IDF Word+Char"),
    ):
        vec = build_vectorizer(kind, max_features=12000, min_df=2)
        X_tr = vec.fit_transform(texts_tr)
        X_va = vec.transform(texts_va)
        clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        tt = time.perf_counter() - t0
        preds = clf.predict(X_va)
        rows.append({
            "feature_config": label,
            "n_features": int(X_tr.shape[1]),
            "val_accuracy": round(float(np.mean(preds == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, preds, average="macro")), 4),
            "probe_train_sec": round(tt, 4),
        })

    base_vec = build_vectorizer("tfidf_word_char", max_features=12000, min_df=2)
    X_tr_wc = base_vec.fit_transform(texts_tr)
    X_va_wc = base_vec.transform(texts_va)
    X_te_wc = base_vec.transform(texts_te)

    for method, k, label in (
        ("chi2", 1000, "TF-IDF W+C + Chi2 (k=1000)"),
        ("chi2", 2500, "TF-IDF W+C + Chi2 (k=2500)"),
        ("mutual_info", 1000, "TF-IDF W+C + MI (k=1000)"),
    ):
        _, X_trs, X_vas, _ = apply_feature_selection(X_tr_wc, y_tr, X_va_wc, X_te_wc, method=method, k=k, seed=RANDOM_SEED)
        clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        t0 = time.perf_counter()
        clf.fit(X_trs, y_tr)
        tt = time.perf_counter() - t0
        preds = clf.predict(X_vas)
        rows.append({
            "feature_config": label,
            "n_features": int(X_trs.shape[1]),
            "val_accuracy": round(float(np.mean(preds == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, preds, average="macro")), 4),
            "probe_train_sec": round(tt, 4),
        })

    svd_cache = {}
    for n_comp in (150, 250):
        bundle, X_tr_d, X_va_d, X_te_d = apply_svd_reduction(X_tr_wc, X_va_wc, X_te_wc, n_components=n_comp, scale_output=True, seed=RANDOM_SEED)
        exp_var = float(np.sum(bundle[0].explained_variance_ratio_))
        clf = LogisticRegression(C=0.5, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        t0 = time.perf_counter()
        clf.fit(X_tr_d, y_tr)
        tt = time.perf_counter() - t0
        preds = clf.predict(X_va_d)
        rows.append({
            "feature_config": f"TF-IDF W+C + SVD ({n_comp}d, var={exp_var:.2f})",
            "n_features": n_comp,
            "val_accuracy": round(float(np.mean(preds == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, preds, average="macro")), 4),
            "probe_train_sec": round(tt, 4),
        })
        svd_cache[n_comp] = (bundle, X_tr_d, X_va_d, X_te_d, exp_var)

    _, X_tr_250, X_va_250, X_te_250, _ = svd_cache[250]
    pca_obj, X_tr_p, X_va_p, _ = apply_pca_reduction(X_tr_250, X_va_250, X_te_250, n_components=150, seed=RANDOM_SEED)
    clf = LogisticRegression(C=0.5, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
    t0 = time.perf_counter()
    clf.fit(X_tr_p, y_tr)
    tt = time.perf_counter() - t0
    preds = clf.predict(X_va_p)
    rows.append({
        "feature_config": f"TF-IDF W+C + SVD250 + PCA (150d, var={np.sum(pca_obj.explained_variance_ratio_):.2f})",
        "n_features": 150,
        "val_accuracy": round(float(np.mean(preds == y_va)), 4),
        "val_macro_f1": round(float(f1_score(y_va, preds, average="macro")), 4),
        "probe_train_sec": round(tt, 4),
    })

    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(TABLES_DIR / "feature_extraction_ablation.csv", index=False)
    plot_feature_comparison(feat_df, PLOTS_DIR / "feature_extraction_comparison.png")

    print("  Feature extraction ablation (VALIDATION split):")
    for _, r in feat_df.iterrows():
        print(f"    {r['feature_config']:48s} | dim={r['n_features']:5d} | val_acc={r['val_accuracy']:.4f} | val_F1={r['val_macro_f1']:.4f}")

    # Persist fitted transformers for the Scratch DNN feature pipeline
    joblib.dump(base_vec, MODELS_DIR / "yt_tfidf_vectorizer.joblib")
    joblib.dump(svd_cache[250][0], MODELS_DIR / "yt_svd_scaler_250.joblib")

    bundle_250, X_tr_dnn, X_va_dnn, X_te_dnn, exp_var_250 = svd_cache[250]
    features = {
        "vec": base_vec,
        "svd_bundle": bundle_250,
        "X_tr_dnn": X_tr_dnn,
        "X_va_dnn": X_va_dnn,
        "X_te_dnn": X_te_dnn,
        "svd_explained_variance": exp_var_250,
    }
    return prep_df, feat_df, features


def run_traditional_ml_benchmark(
    texts_tr: list[str],
    y_tr: np.ndarray,
    texts_te: list[str],
    y_te: np.ndarray,
    prefix: str = "yt",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], str]:
    print(f"\n[4/8] Tuning leakage-safe raw-text Traditional ML Pipelines ({prefix})...")
    tuned = train_and_tune_text_pipelines(
        texts_tr, y_tr, max_features=12000, min_df=2, cv_folds=5, scoring="f1_macro", seed=RANDOM_SEED, verbose=True
    )
    metrics_list = []
    cms = {}
    best_estimators = {}

    for name, info in tuned.items():
        pipe = info["estimator"]
        best_estimators[name] = pipe
        y_pred, y_proba, inf_t = timed_predict(pipe, texts_te)
        m = compute_classification_metrics(
            y_te, y_pred, y_proba,
            training_time=info["training_time_sec"],
            inference_time=inf_t,
            model_name=name,
        )
        m["cv_macro_f1"] = round(info["best_cv_score"], 4)
        m["best_params"] = str(info["best_params"])
        metrics_list.append(m)
        cms[name] = m["confusion_matrix"]
        joblib.dump(pipe, MODELS_DIR / f"{prefix}_pipeline_{name.lower().replace(' ', '_')}.joblib")
        print(f"    EVAL {name:20s} | CV_F1={m['cv_macro_f1']:.4f} | eval_acc={m['accuracy']:.4f} | eval_F1={m['macro_f1']:.4f} | auc={m['roc_auc_ovr']}")

    # Model selection STRICTLY by mean CV Macro F1 on training data
    best_ml_name = max(metrics_list, key=lambda r: r["cv_macro_f1"])["model"]
    print(f"  ==> Selected best Traditional ML model via mean CV Macro F1 (train folds only): {best_ml_name}")
    return metrics_list, cms, best_estimators, best_ml_name


def run_scratch_dnn_experiments(
    X_tr_d: np.ndarray,
    y_tr: np.ndarray,
    X_va_d: np.ndarray,
    y_va: np.ndarray,
    X_te_d: np.ndarray,
    y_te: np.ndarray,
) -> dict[str, Any]:
    print("\n[5/8] Running controlled Scratch NumPy DNN experiments (YouTube, 250-d SVD)...")
    input_dim = X_tr_d.shape[1]
    cw = compute_class_weights_dict(y_tr)

    base_arch = [64, 32]
    ref_net = ScratchDNN(
        input_dim=input_dim,
        hidden_layers=base_arch,
        output_dim=3,
        activation="tanh",
        initialization="xavier",
        seed=RANDOM_SEED,
    )
    init_w, init_b = ref_net.get_parameters()

    # A. Controlled 6-Optimizer Comparison (FIXED LR POLICY = 0.001 for all 6, identical init weights!)
    print(f"  -- A. Six Optimizers Controlled Comparison (arch=[250,64,32,3], tanh, xavier, FIXED lr={FIXED_OPTIMIZER_LR}) --")
    print("     NOTE: Update budgets are inherently unequal (Batch GD=60, Mini-Batch=4,200, SGD=44,380).")
    opt_configs = [
        ("batch_gd", "DNN – Batch GD", {"epochs": 60, "batch_size": None}),
        ("sgd", "DNN – SGD", {"epochs": 20, "batch_size": 1}),
        ("minibatch_gd", "DNN – Mini-Batch GD", {"epochs": 60, "batch_size": 32}),
        ("momentum", "DNN – Momentum", {"epochs": 60, "batch_size": 32, "beta": 0.9}),
        ("rmsprop", "DNN – RMSProp", {"epochs": 60, "batch_size": 32}),
        ("adam", "DNN – Adam", {"epochs": 60, "batch_size": 32}),
    ]
    opt_histories: dict[str, dict[str, list[float]]] = {}
    opt_rows: list[dict[str, Any]] = []
    opt_test_metrics: list[dict[str, Any]] = []

    for opt_key, display_name, cfg in opt_configs:
        dnn = ScratchDNN(
            input_dim=input_dim,
            hidden_layers=base_arch,
            output_dim=3,
            activation="tanh",
            initialization="xavier",
            seed=RANDOM_SEED,
        )
        # Independent deep copies of identical initial weights for fair optimizer comparison
        dnn.set_parameters([w.copy() for w in init_w], [b.copy() for b in init_b])
        extra = {k: v for k, v in cfg.items() if k not in ("epochs", "batch_size")}
        hist = dnn.fit(
            X_tr_d, y_tr,
            optimizer=opt_key,
            learning_rate=FIXED_OPTIMIZER_LR,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            X_val=X_va_d, y_val=y_va,
            class_weight=cw,
            seed=RANDOM_SEED,
            verbose=False,
            **extra,
        )
        opt_histories[opt_key] = hist

        # Validation selection metrics
        val_pred = dnn.predict(X_va_d)
        val_acc = float(np.mean(val_pred == y_va))
        val_f1 = float(f1_score(y_va, val_pred, average="macro", zero_division=0))

        # Evaluation metrics (logged for reporting only, never used to select optimizer)
        y_pred, y_proba, inf_t = timed_predict(dnn, X_te_d)
        m = compute_classification_metrics(
            y_te, y_pred, y_proba,
            training_time=dnn.training_time,
            inference_time=inf_t,
            model_name=display_name,
        )
        m["optimizer"] = opt_key
        m["learning_rate"] = FIXED_OPTIMIZER_LR
        m["batch_size"] = len(X_tr_d) if opt_key == "batch_gd" else (1 if opt_key == "sgd" else cfg["batch_size"])
        m["epochs"] = cfg["epochs"]
        m["num_updates"] = dnn.total_updates
        m["val_accuracy"] = round(val_acc, 4)
        m["val_macro_f1"] = round(val_f1, 4)
        m["final_train_data_loss"] = round(hist["train_loss"][-1], 4)
        m["final_train_objective_loss"] = round(hist["train_objective_loss"][-1], 4)
        m["final_val_loss"] = round(hist["val_loss"][-1], 4)
        m["min_val_loss"] = round(min(hist["val_loss"]), 4)
        m["loss_std_tail"] = round(float(np.std(hist["val_loss"][-5:])), 4)
        opt_test_metrics.append(m)
        opt_rows.append(m)
        print(
            f"    {display_name:22s} | upd={dnn.total_updates:5d} | val_F1={val_f1:.4f} | "
            f"eval_F1={m['macro_f1']:.4f} | min_vce={m['min_val_loss']:.4f} | t={dnn.training_time:.2f}s"
        )

    best_opt_row = max(opt_rows, key=lambda r: (r["val_macro_f1"], -r["min_val_loss"]))
    best_opt_name = best_opt_row["model"]
    print(f"  ==> Best optimizer selected via VALIDATION Macro F1: {best_opt_name} (val_F1={best_opt_row['val_macro_f1']:.4f})")

    opt_df_out = pd.DataFrame(opt_rows).drop(columns=["confusion_matrix", "per_class"])
    opt_df_out.to_csv(TABLES_DIR / "optimizer_comparison.csv", index=False)
    plot_optimizer_comparison_mandatory(opt_histories, PLOTS_DIR / "mandatory_01_optimizer_comparison.png")
    plot_all_six_optimizers(opt_histories, PLOTS_DIR / "all_six_optimizers_comparison.png")
    plot_optimizer_metrics_summary(opt_df_out, PLOTS_DIR / "optimizer_metrics_summary.png")

    # B. Activation Function Comparison (validation only)
    print("  -- B. Activation Function Comparison (Sigmoid, Tanh, ReLU, Leaky ReLU) --")
    act_histories, act_metrics = {}, {}
    for act in ("sigmoid", "tanh", "relu", "leaky_relu"):
        init_m = "xavier" if act in ("sigmoid", "tanh") else "he"
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=base_arch, output_dim=3, activation=act, initialization=init_m, seed=RANDOM_SEED)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=0.001, epochs=45, batch_size=32, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        vp = dnn.predict(X_va_d)
        act_histories[act] = hist
        act_metrics[act] = {
            "accuracy": round(float(np.mean(vp == y_va)), 4),
            "macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "best_val_loss": round(float(min(hist["val_loss"])), 4),
            "training_time_sec": round(dnn.training_time, 4),
            "init": init_m,
        }
        print(f"    {act:11s} (init={init_m:6s}) | val_acc={act_metrics[act]['accuracy']:.4f} | val_F1={act_metrics[act]['macro_f1']:.4f} | min_vce={act_metrics[act]['best_val_loss']:.4f}")
    pd.DataFrame.from_dict(act_metrics, orient="index").reset_index(names="activation").to_csv(TABLES_DIR / "activation_comparison.csv", index=False)
    plot_activation_comparison(act_histories, act_metrics, PLOTS_DIR / "mandatory_03_activation_comparison.png")

    # C. Weight Initialization Comparison (validation only)
    print("  -- C. Weight Initialization Comparison (Random, Xavier, He — ReLU + Adam) --")
    init_rows = []
    for init_m in ("random", "xavier", "he"):
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=base_arch, output_dim=3, activation="relu", initialization=init_m, seed=RANDOM_SEED)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=0.001, epochs=40, batch_size=32, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        vp = dnn.predict(X_va_d)
        init_rows.append({
            "initialization": init_m,
            "val_accuracy": round(float(np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "min_val_loss": round(float(min(hist["val_loss"])), 4),
            "training_time_sec": round(dnn.training_time, 4),
        })
        print(f"    {init_m:8s} | val_acc={init_rows[-1]['val_accuracy']:.4f} | val_F1={init_rows[-1]['val_macro_f1']:.4f} | min_vce={init_rows[-1]['min_val_loss']:.4f}")
    pd.DataFrame(init_rows).to_csv(TABLES_DIR / "initialization_comparison.csv", index=False)

    # D. Learning Rate Sweep — genuine declared He init (BUG FIX: removed set_parameters overwrite!)
    print("  -- D. Learning Rate Sweep (ReLU, genuine He init, Adam) --")
    lr_histories, lr_rows = {}, []
    for lr in (0.1, 0.01, 0.001, 0.0001):
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=base_arch, output_dim=3, activation="relu", initialization="he", seed=RANDOM_SEED)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=lr, epochs=40, batch_size=32, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        vp = dnn.predict(X_va_d)
        lr_histories[f"lr={lr}"] = hist
        lr_rows.append({
            "learning_rate": lr,
            "initialization": "he",
            "val_accuracy": round(float(np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "min_val_loss": round(float(min(hist["val_loss"])), 4),
        })
    lr_df = pd.DataFrame(lr_rows)
    lr_df.to_csv(TABLES_DIR / "learning_rate_sweep.csv", index=False)
    plot_simple_sweep(lr_histories, lr_df, "learning_rate", "Learning Rate Sweep (Adam, ReLU, Genuine He Init)", PLOTS_DIR / "learning_rate_comparison.png")

    # E. Batch Size Sweep — genuine declared He init (BUG FIX: removed set_parameters overwrite!)
    print("  -- E. Batch Size Sweep (ReLU, genuine He init, Adam lr=0.001) --")
    bs_histories, bs_rows = {}, []
    for bs in (16, 32, 64, 128):
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=base_arch, output_dim=3, activation="relu", initialization="he", seed=RANDOM_SEED)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=0.001, epochs=40, batch_size=bs, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        vp = dnn.predict(X_va_d)
        bs_histories[f"bs={bs}"] = hist
        bs_rows.append({
            "batch_size": bs,
            "initialization": "he",
            "num_updates": dnn.total_updates,
            "val_accuracy": round(float(np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "training_time_sec": round(dnn.training_time, 4),
        })
    bs_df = pd.DataFrame(bs_rows)
    bs_df.to_csv(TABLES_DIR / "batch_size_sweep.csv", index=False)
    plot_simple_sweep(bs_histories, bs_df, "batch_size", "Batch Size Sweep (Adam, ReLU, Genuine He Init)", PLOTS_DIR / "batch_size_comparison.png")

    # F. Validation-based L2, L1, and Dropout Sweeps (with corrected reg_samples=n_train!)
    print("  -- F. Validation-based Regularization Sweeps (L2, L1, Dropout — corrected scaling) --")
    reg_sweep_rows = []
    for l2_val in L2_SWEEP_VALUES:
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=[128, 64], output_dim=3, activation="relu", initialization="he", l2_lambda=l2_val, seed=RANDOM_SEED)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=0.001, epochs=60, batch_size=32, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        tp, vp = dnn.predict(X_tr_d), dnn.predict(X_va_d)
        reg_sweep_rows.append({
            "family": "L2",
            "value": l2_val,
            "train_acc": round(float(np.mean(tp == y_tr)), 4),
            "val_acc": round(float(np.mean(vp == y_va)), 4),
            "train_val_gap": round(float(np.mean(tp == y_tr) - np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "min_val_loss": round(float(min(hist["val_loss"])), 4),
        })
    for l1_val in L1_SWEEP_VALUES:
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=[128, 64], output_dim=3, activation="relu", initialization="he", l1_lambda=l1_val, seed=RANDOM_SEED)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=0.001, epochs=60, batch_size=32, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        tp, vp = dnn.predict(X_tr_d), dnn.predict(X_va_d)
        reg_sweep_rows.append({
            "family": "L1",
            "value": l1_val,
            "train_acc": round(float(np.mean(tp == y_tr)), 4),
            "val_acc": round(float(np.mean(vp == y_va)), 4),
            "train_val_gap": round(float(np.mean(tp == y_tr) - np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "min_val_loss": round(float(min(hist["val_loss"])), 4),
        })
    for drop_val in DROPOUT_SWEEP_VALUES:
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=[128, 64], output_dim=3, activation="relu", initialization="he", dropout_rate=drop_val, seed=RANDOM_SEED)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=0.001, epochs=60, batch_size=32, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        tp, vp = dnn.predict(X_tr_d), dnn.predict(X_va_d)
        reg_sweep_rows.append({
            "family": "Dropout",
            "value": drop_val,
            "train_acc": round(float(np.mean(tp == y_tr)), 4),
            "val_acc": round(float(np.mean(vp == y_va)), 4),
            "train_val_gap": round(float(np.mean(tp == y_tr) - np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "min_val_loss": round(float(min(hist["val_loss"])), 4),
        })
    reg_sweep_df = pd.DataFrame(reg_sweep_rows)
    reg_sweep_df.to_csv(TABLES_DIR / "regularization_sweeps.csv", index=False)

    best_l2 = float(reg_sweep_df[reg_sweep_df["family"] == "L2"].sort_values(["val_macro_f1", "min_val_loss"], ascending=[False, True]).iloc[0]["value"])
    best_l1 = float(reg_sweep_df[reg_sweep_df["family"] == "L1"].sort_values(["val_macro_f1", "min_val_loss"], ascending=[False, True]).iloc[0]["value"])
    best_drop = float(reg_sweep_df[reg_sweep_df["family"] == "Dropout"].sort_values(["val_macro_f1", "min_val_loss"], ascending=[False, True]).iloc[0]["value"])
    print(f"    Validation-selected best regularizers: L1={best_l1}, L2={best_l2}, Dropout={best_drop}")

    reg_specs = [
        ("None (Baseline)", {"l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0, "es": False}),
        (f"L1 ({best_l1:g})", {"l1_lambda": best_l1, "l2_lambda": 0.0, "dropout_rate": 0.0, "es": False}),
        (f"L2 ({best_l2:g})", {"l1_lambda": 0.0, "l2_lambda": best_l2, "dropout_rate": 0.0, "es": False}),
        (f"Dropout ({best_drop:g})", {"l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": best_drop, "es": False}),
        ("Early Stop", {"l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0, "es": True}),
        ("L2+Drop+ES", {"l1_lambda": 0.0, "l2_lambda": best_l2, "dropout_rate": best_drop, "es": True}),
    ]
    reg_rows, reg_histories = [], {}
    for label, rcfg in reg_specs:
        dnn = ScratchDNN(
            input_dim=input_dim,
            hidden_layers=[128, 64],
            output_dim=3,
            activation="relu",
            initialization="he",
            l1_lambda=rcfg["l1_lambda"],
            l2_lambda=rcfg["l2_lambda"],
            dropout_rate=rcfg["dropout_rate"],
            seed=RANDOM_SEED,
        )
        es = EarlyStopping(patience=8, mode="min") if rcfg["es"] else None
        hist = dnn.fit(
            X_tr_d, y_tr,
            optimizer="adam",
            learning_rate=0.001,
            epochs=60,
            batch_size=32,
            X_val=X_va_d, y_val=y_va,
            early_stopping=es,
            class_weight=cw,
            seed=RANDOM_SEED,
        )
        tr_acc = float(np.mean(dnn.predict(X_tr_d) == y_tr))
        va_pred = dnn.predict(X_va_d)
        va_acc = float(np.mean(va_pred == y_va))
        va_f1 = float(f1_score(y_va, va_pred, average="macro"))
        reg_histories[label] = hist
        reg_rows.append({
            "setting": label,
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
            "train_val_gap": round(tr_acc - va_acc, 4),
            "val_macro_f1": round(va_f1, 4),
            "min_val_loss": round(float(min(hist["val_loss"])), 4),
            "epochs_run": len(hist["train_loss"]),
            "best_epoch": dnn.best_epoch,
        })
        print(f"    {label:18s} | tr_acc={tr_acc:.4f} | val_acc={va_acc:.4f} | gap={tr_acc-va_acc:+.4f} | val_F1={va_f1:.4f} | min_vce={min(hist['val_loss']):.4f}")
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(TABLES_DIR / "regularization_ablation.csv", index=False)
    plot_regularization_comparison(reg_df, reg_histories, PLOTS_DIR / "regularization_comparison.png")
    plot_overfitting_curves(
        reg_histories["None (Baseline)"],
        PLOTS_DIR / "mandatory_02_overfitting_loss_curve.png",
        title="Mandatory Plot 2: Overfitting Analysis (Unregularized DNN [250-128-64-3], Unweighted CE)",
    )

    # G. Limited Manual Random Search (includes L2 & dropout in search space!)
    print(f"  -- G. Limited Random Search Hyperparameter Tuning ({RANDOM_SEARCH_TRIALS} trials, includes L2 & dropout) --")
    rs_records, rs_best, best_dnn_rs = run_random_search(
        X_tr_d, y_tr, X_va_d, y_va,
        n_trials=RANDOM_SEARCH_TRIALS,
        seed=RANDOM_SEED,
        early_stop_patience=10,
        class_weight=cw,
        verbose=True,
    )
    rs_df_out = pd.DataFrame(rs_records)
    rs_df_out.to_csv(TABLES_DIR / "dnn_random_search_results.csv", index=False)
    rs_df_out.to_csv(TABLES_DIR / "dnn_hyperparameter_search.csv", index=False)
    plot_hyperparameter_search(rs_df_out, PLOTS_DIR / "hyperparameter_search_results.png")
    save_json(rs_best, METRICS_DIR / "dnn_best_hyperparams.json")

    y_pred_b, y_proba_b, inf_t_b = timed_predict(best_dnn_rs, X_te_d)
    best_dnn_test = compute_classification_metrics(
        y_te, y_pred_b, y_proba_b,
        training_time=best_dnn_rs.training_time,
        inference_time=inf_t_b,
        model_name="DNN – Best Val Config",
    )
    best_dnn_test["config"] = rs_best
    best_dnn_rs.save(MODELS_DIR / "yt_best_dnn")
    print(
        f"\n  ==> BEST VAL-SELECTED SCRATCH DNN EVAL: acc={best_dnn_test['accuracy']:.4f} | "
        f"macro_F1={best_dnn_test['macro_f1']:.4f} | auc={best_dnn_test['roc_auc_ovr']}"
    )

    plot_overfitting_curves(
        best_dnn_rs.history,
        PLOTS_DIR / "best_dnn_learning_curves.png",
        title=f"Best Val-Selected DNN Learning Curves (layers={rs_best['hidden_layers']}, {rs_best['optimizer']}, l2={rs_best['l2_lambda']}, drop={rs_best['dropout_rate']})",
    )

    return {
        "optimizer_test_metrics": opt_test_metrics,
        "best_optimizer_name": best_opt_name,
        "best_dnn_test_metrics": best_dnn_test,
        "best_dnn_model": best_dnn_rs,
        "activation_metrics": act_metrics,
        "reg_df": reg_df,
        "best_regularizers": {"l1": best_l1, "l2": best_l2, "dropout": best_drop},
    }


def run_additional_research() -> dict[str, Any]:
    print("\n[6/8] Running additional research experiments (cross-domain, scripts, grouped split, combined)...")
    splits_dir = PROCESSED_DATA_DIR / "splits"
    results: dict[str, Any] = {}

    # 1. Video-level grouped split on YouTube Hinglish
    gtr = pd.read_csv(splits_dir / "youtube_group_train.csv")
    gte = pd.read_csv(splits_dir / "youtube_group_test.csv")
    pipe_g = Pipeline([
        ("tfidf", build_tfidf_word_char_union(12000, 2)),
        ("model", LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    pipe_g.fit(gtr["cleaned_text"].astype(str).tolist(), gtr["label_id"].to_numpy())
    gp = pipe_g.predict(gte["cleaned_text"].astype(str).tolist())
    results["youtube_video_grouped_split"] = {
        "train_videos": int(gtr["video_id"].nunique()),
        "test_videos": int(gte["video_id"].nunique()),
        "train_rows": int(len(gtr)),
        "test_rows": int(len(gte)),
        "lr_accuracy": round(float(np.mean(gp == gte["label_id"].to_numpy())), 4),
        "lr_macro_f1": round(float(f1_score(gte["label_id"].to_numpy(), gp, average="macro")), 4),
    }

    # 2. Individual dataset benchmarks + Combined Core (8,665 rows)
    ds_rows = []
    for ds_key, label in (
        ("youtube", "YouTube Hinglish (3,170)"),
        ("sentihin", "SentiHin-2500 (2,496)"),
        ("iam_tsr", "iam-tsr Hindi Sample (2,999)"),
        ("combined", "Combined Core (8,665)"),
    ):
        tr = pd.read_csv(splits_dir / f"{ds_key}_train.csv")
        va = pd.read_csv(splits_dir / f"{ds_key}_val.csv")
        te = pd.read_csv(splits_dir / f"{ds_key}_test.csv")
        tr_txt = tr["cleaned_text"].astype(str).tolist()
        va_txt = va["cleaned_text"].astype(str).tolist()
        te_txt = te["cleaned_text"].astype(str).tolist()
        ytr, yva, yte = tr["label_id"].to_numpy(), va["label_id"].to_numpy(), te["label_id"].to_numpy()

        lr_pipe = Pipeline([
            ("tfidf", build_tfidf_word_char_union(15000, 2)),
            ("model", LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)),
        ])
        lr_pipe.fit(tr_txt, ytr)
        lr_p = lr_pipe.predict(te_txt)

        svm_pipe = Pipeline([
            ("tfidf", build_tfidf_word_char_union(15000, 2)),
            ("model", LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_SEED, max_iter=3000)),
        ])
        svm_pipe.fit(tr_txt, ytr)
        svm_p = svm_pipe.predict(te_txt)

        if ds_key == "combined":
            joblib.dump(lr_pipe, MODELS_DIR / "combined_pipeline_logistic_regression.joblib")
            cal_svm_pipe = Pipeline([
                ("tfidf", build_tfidf_word_char_union(15000, 2)),
                ("model", CalibratedClassifierCV(
                    LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_SEED, max_iter=3000),
                    cv=3, method="sigmoid",
                )),
            ])
            cal_svm_pipe.fit(tr_txt, ytr)
            joblib.dump(cal_svm_pipe, MODELS_DIR / "combined_pipeline_svm.joblib")

            vec = build_vectorizer("tfidf_word_char", max_features=15000, min_df=2)
            Xtr = vec.fit_transform(tr_txt)
            Xva = vec.transform(va_txt)
            Xte = vec.transform(te_txt)
            joblib.dump(vec, MODELS_DIR / "combined_tfidf_vectorizer.joblib")

            svd_b, Xtr_d, Xva_d, Xte_d = apply_svd_reduction(Xtr, Xva, Xte, n_components=250, scale_output=True, seed=RANDOM_SEED)
            joblib.dump(svd_b, MODELS_DIR / "combined_svd_scaler_250.joblib")
            cw_c = compute_class_weights_dict(ytr)
            comb_dnn = ScratchDNN(
                input_dim=Xtr_d.shape[1],
                hidden_layers=[128, 64],
                output_dim=3,
                activation="relu",
                initialization="he",
                dropout_rate=0.3,
                l2_lambda=3.0,
                seed=RANDOM_SEED,
            )
            es_c = EarlyStopping(patience=8, mode="min")
            comb_dnn.fit(Xtr_d, ytr, optimizer="adam", learning_rate=0.001, epochs=60, batch_size=64, X_val=Xva_d, y_val=yva, early_stopping=es_c, class_weight=cw_c, seed=RANDOM_SEED)
            comb_dnn.save(MODELS_DIR / "combined_best_dnn")
            c_pred, c_proba, c_inf = timed_predict(comb_dnn, Xte_d)
            results["combined_scratch_dnn"] = compute_classification_metrics(
                yte, c_pred, c_proba,
                training_time=comb_dnn.training_time,
                inference_time=c_inf,
                model_name="Combined Scratch DNN",
            )
            per_src = {}
            for src_name in te["source_dataset"].unique():
                mask = (te["source_dataset"] == src_name).to_numpy()
                per_src[src_name] = {
                    "n": int(mask.sum()),
                    "lr_acc": round(float(np.mean(lr_p[mask] == yte[mask])), 4),
                    "lr_macro_f1": round(float(f1_score(yte[mask], lr_p[mask], average="macro")), 4),
                    "dnn_acc": round(float(np.mean(c_pred[mask] == yte[mask])), 4),
                    "dnn_macro_f1": round(float(f1_score(yte[mask], c_pred[mask], average="macro")), 4),
                }
            results["combined_per_source_test"] = per_src

        ds_rows.append({
            "dataset": label,
            "train_n": int(len(tr)),
            "test_n": int(len(te)),
            "lr_test_acc": round(float(np.mean(lr_p == yte)), 4),
            "lr_test_macro_f1": round(float(f1_score(yte, lr_p, average="macro")), 4),
            "svm_test_acc": round(float(np.mean(svm_p == yte)), 4),
            "svm_test_macro_f1": round(float(f1_score(yte, svm_p, average="macro")), 4),
        })
    ds_df = pd.DataFrame(ds_rows)
    ds_df.to_csv(TABLES_DIR / "per_dataset_comparison.csv", index=False)
    print(ds_df.to_string(index=False))

    # 3. Cross-domain generalization (graceful handling when optional SentiMix files are absent!)
    yt_tr = pd.read_csv(splits_dir / "youtube_train.csv")
    yt_te = pd.read_csv(splits_dir / "youtube_test.csv")
    sh_tr = pd.read_csv(splits_dir / "sentihin_train.csv")
    sh_te = pd.read_csv(splits_dir / "sentihin_test.csv")
    iam_tr = pd.read_csv(splits_dir / "iam_tsr_train.csv")
    iam_te = pd.read_csv(splits_dir / "iam_tsr_test.csv")

    cross_pairs: list[tuple[str, pd.DataFrame, str, pd.DataFrame]] = [
        ("SentiHin-2500 (Devanagari)", sh_tr, "iam-tsr Hindi (Devanagari)", iam_te),
        ("iam-tsr Hindi (Devanagari)", iam_tr, "SentiHin-2500 (Devanagari)", sh_te),
        ("SentiHin-2500 (Devanagari)", sh_tr, "YouTube Hinglish (Roman)", yt_te),
        ("YouTube Hinglish (Roman)", yt_tr, "SentiHin-2500 (Devanagari)", sh_te),
    ]

    sm_tr_path = EXTERNAL_TEST_DIR / "sentimix_2020_train_clean.csv"
    sm_te_path = EXTERNAL_TEST_DIR / "sentimix_2020_test_clean.csv"
    if sm_tr_path.exists() and sm_te_path.exists():
        sm_tr = pd.read_csv(sm_tr_path)
        sm_te = pd.read_csv(sm_te_path)
        cross_pairs = [
            ("YouTube Hinglish", yt_tr, "SemEval-2020 SentiMix (Twitter)", sm_te),
            ("SemEval-2020 SentiMix (Twitter)", sm_tr, "YouTube Hinglish", yt_te),
            ("SemEval-2020 SentiMix (Twitter)", sm_tr, "SemEval-2020 SentiMix (in-domain)", sm_te),
        ] + cross_pairs
        results["sentimix_experiment_status"] = "executed"
    else:
        print("  [WARN] Optional SemEval-2020 SentiMix clean CSVs not found; skipping SentiMix cross-domain pairs.")
        results["sentimix_experiment_status"] = "skipped_missing_files"

    cross_rows = []
    for tr_name, tr_df, te_name, te_df in cross_pairs:
        pipe = Pipeline([
            ("tfidf", build_tfidf_word_char_union(15000, 2)),
            ("model", LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)),
        ])
        pipe.fit(tr_df["cleaned_text"].astype(str).tolist(), tr_df["label_id"].to_numpy())
        p = pipe.predict(te_df["cleaned_text"].astype(str).tolist())
        yt_arr = te_df["label_id"].to_numpy()
        cross_rows.append({
            "train_domain": tr_name,
            "test_domain": te_name,
            "test_n": int(len(te_df)),
            "accuracy": round(float(np.mean(p == yt_arr)), 4),
            "macro_f1": round(float(f1_score(yt_arr, p, average="macro")), 4),
        })
    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(TABLES_DIR / "cross_domain_generalization.csv", index=False)
    print("\n  Cross-Domain Generalization:")
    print(cross_df.to_string(index=False))

    # 4. Paired English vs Translated Hindi (iam-tsr 3k sample)
    en_pipe = Pipeline([
        ("tfidf", build_tfidf_word_char_union(12000, 2)),
        ("model", LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    en_pipe.fit(iam_tr["eng_text"].astype(str).apply(clean_text).tolist(), iam_tr["label_id"].to_numpy())
    en_p = en_pipe.predict(iam_te["eng_text"].astype(str).apply(clean_text).tolist())

    hi_pipe = Pipeline([
        ("tfidf", build_tfidf_word_char_union(12000, 2)),
        ("model", LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    hi_pipe.fit(iam_tr["cleaned_text"].astype(str).tolist(), iam_tr["label_id"].to_numpy())
    hi_p = hi_pipe.predict(iam_te["cleaned_text"].astype(str).tolist())

    results["paired_english_vs_hindi"] = {
        "dataset": "iam-tsr/hindi-sentiments (2,999 paired clean sample)",
        "english_acc": round(float(np.mean(en_p == iam_te["label_id"].to_numpy())), 4),
        "english_macro_f1": round(float(f1_score(iam_te["label_id"].to_numpy(), en_p, average="macro")), 4),
        "hindi_acc": round(float(np.mean(hi_p == iam_te["label_id"].to_numpy())), 4),
        "hindi_macro_f1": round(float(f1_score(iam_te["label_id"].to_numpy(), hi_p, average="macro")), 4),
    }

    save_json(results, METRICS_DIR / "additional_research_results.json")
    return results


def main() -> int:
    t_all = time.perf_counter()
    set_global_seed(RANDOM_SEED)
    ensure_directories()

    splits_dir = PROCESSED_DATA_DIR / "splits"
    if not (splits_dir / "youtube_train.csv").exists():
        build_all_processed_datasets(seed=RANDOM_SEED)

    yt_clean = pd.read_csv(PROCESSED_DATA_DIR / "youtube_hinglish_clean.csv")
    comb_clean = pd.read_csv(PROCESSED_DATA_DIR / "combined_hindi_hinglish_clean.csv")
    yt_tr = pd.read_csv(splits_dir / "youtube_train.csv")
    yt_va = pd.read_csv(splits_dir / "youtube_val.csv")
    yt_te = pd.read_csv(splits_dir / "youtube_test.csv")

    run_gradient_checks()
    run_eda(yt_clean, comb_clean)
    _, _, feat = run_preprocessing_and_feature_ablation(yt_tr, yt_va, yt_te)

    ml_metrics, ml_cms, ml_models, best_ml_name = run_traditional_ml_benchmark(
        yt_tr["cleaned_text"].astype(str).tolist(), yt_tr["label_id"].to_numpy(),
        yt_te["cleaned_text"].astype(str).tolist(), yt_te["label_id"].to_numpy(),
        prefix="yt",
    )

    dnn_res = run_scratch_dnn_experiments(
        feat["X_tr_dnn"], yt_tr["label_id"].to_numpy(),
        feat["X_va_dnn"], yt_va["label_id"].to_numpy(),
        feat["X_te_dnn"], yt_te["label_id"].to_numpy(),
    )

    all_rows = ml_metrics + dnn_res["optimizer_test_metrics"] + [dnn_res["best_dnn_test_metrics"]]
    compact_cols = [
        "model", "accuracy", "precision_macro", "recall_macro", "macro_f1",
        "weighted_f1", "roc_auc_ovr", "training_time_sec", "inference_time_sec",
    ]
    comp_df = pd.DataFrame([{c: r.get(c) for c in compact_cols} for r in all_rows])
    comp_df.to_csv(TABLES_DIR / "master_model_comparison_youtube.csv", index=False)
    save_json(all_rows, METRICS_DIR / "master_model_metrics_youtube.json")

    plot_ml_vs_dnn(comp_df, PLOTS_DIR / "mandatory_04_ml_vs_dnn_comparison.png")
    plot_training_time(comp_df, PLOTS_DIR / "training_time_comparison.png")

    cm_grid = {
        "Logistic Regression": ml_cms["Logistic Regression"],
        "SVM": ml_cms["SVM"],
        "Naive Bayes": ml_cms["Naive Bayes"],
        "Random Forest": ml_cms["Random Forest"],
        "DNN – Adam": next(r["confusion_matrix"] for r in dnn_res["optimizer_test_metrics"] if r["optimizer"] == "adam"),
        "DNN – Best Val Config": dnn_res["best_dnn_test_metrics"]["confusion_matrix"],
    }
    plot_confusion_matrix_grid(cm_grid, PLOTS_DIR / "confusion_matrices_youtube.png")

    add_res = run_additional_research()

    # Error analysis using CV-selected ML model (NEVER test-selected!)
    print("\n[7/8] Running Error Analysis (CV-selected best ML & val-selected best DNN)...")
    best_ml = ml_models[best_ml_name]
    ml_pred, ml_proba, _ = timed_predict(best_ml, yt_te["cleaned_text"].astype(str).tolist())
    err_ml = build_error_analysis_df(yt_te, yt_te["label_id"].to_numpy(), ml_pred, ml_proba, ID_TO_LABEL, model_name=best_ml_name)
    err_ml.to_csv(ERROR_ANALYSIS_DIR / "errors_best_ml_youtube.csv", index=False, encoding="utf-8")

    best_dnn = dnn_res["best_dnn_model"]
    dnn_pred, dnn_proba, _ = timed_predict(best_dnn, feat["X_te_dnn"])
    err_dnn = build_error_analysis_df(yt_te, yt_te["label_id"].to_numpy(), dnn_pred, dnn_proba, ID_TO_LABEL, model_name="DNN – Best Val Config")
    err_dnn.to_csv(ERROR_ANALYSIS_DIR / "errors_best_dnn_youtube.csv", index=False, encoding="utf-8")
    pd.concat([err_ml, err_dnn], ignore_index=True).to_csv(ERROR_ANALYSIS_DIR / "misclassified_samples.csv", index=False, encoding="utf-8")

    def summarize_tags(df_err: pd.DataFrame) -> dict[str, int]:
        c: Counter[str] = Counter()
        for t in df_err["error_tags"]:
            for part in str(t).split("; "):
                c[part] += 1
        return dict(c.most_common())

    err_summary = {
        "best_ml_model": best_ml_name,
        "best_ml_selection_criterion": "mean_cv_macro_f1_train_folds_only",
        "best_ml_error_count": int(len(err_ml)),
        "best_ml_error_rate": round(float(len(err_ml) / len(yt_te)), 4),
        "best_ml_tag_counts": summarize_tags(err_ml),
        "best_dnn_selection_criterion": "val_macro_f1_then_min_val_ce",
        "best_dnn_error_count": int(len(err_dnn)),
        "best_dnn_error_rate": round(float(len(err_dnn) / len(yt_te)), 4),
        "best_dnn_tag_counts": summarize_tags(err_dnn),
        "sample_ml_errors": err_ml[["original_text", "true_label", "pred_label", "pred_confidence", "error_tags"]].head(15).to_dict(orient="records"),
        "sample_dnn_errors": err_dnn[["original_text", "true_label", "pred_label", "pred_confidence", "error_tags"]].head(15).to_dict(orient="records"),
    }
    save_json(err_summary, ERROR_ANALYSIS_DIR / "error_analysis_summary.json")

    run_meta = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "random_seed": RANDOM_SEED,
        "fixed_optimizer_lr": FIXED_OPTIMIZER_LR,
        "optimizer_selection_criterion": "val_macro_f1_then_min_val_loss",
        "best_val_optimizer": dnn_res["best_optimizer_name"],
        "best_cv_ml_model": best_ml_name,
        "best_val_regularizers": dnn_res["best_regularizers"],
        "random_search_trials": RANDOM_SEARCH_TRIALS,
        "test_set_exposure_status": "development_exposed_exploratory",
        "test_set_note": "youtube_test.csv (n=476) was examined in an earlier development session and is treated as exploratory rather than a statistically untouched final holdout.",
        "sentimix_status": add_res.get("sentimix_experiment_status"),
        "total_runtime_sec": round(time.perf_counter() - t_all, 2),
    }
    save_json(run_meta, METRICS_DIR / "run_metadata.json")

    print("\n[8/8] Master Comparison Table (YouTube Hinglish Evaluation Split, n=476 — development-exposed):")
    print(comp_df.to_string(index=False))
    print(f"\nALL EXPERIMENTS COMPLETED in {run_meta['total_runtime_sec']:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
