"""Master end-to-end experiment pipeline for the UCS551 mini-project.

Runs every real experiment on verified downloaded datasets:
1. Mathematical verification export (finite-difference gradient checks)
2. Full Exploratory Data Analysis (EDA) stats & plots
3. Feature extraction, feature selection & dimensionality reduction ablations
4. Traditional ML models (KNN, DT, RF, NB, Complement NB, LR, SVM) w/ CV tuning
5. Scratch NumPy DNN experiments:
   - Controlled 6-optimizer comparison (identical init weights & splits)
   - Activation function comparison (Sigmoid, Tanh, ReLU, Leaky ReLU)
   - Weight initialization comparison (Random, Xavier, He)
   - Learning-rate & batch-size sweeps
   - Manual Random Search hyperparameter tuning (24 trials)
   - Regularization ablation (Baseline, L1, L2, Dropout, Early Stopping, Combined)
6. Additional research:
   - Video-level grouped split (unseen YouTube videos)
   - Individual datasets (SentiHin-2500, iam-tsr) vs Combined (8,665 rows)
   - Cross-domain shift (YouTube Hinglish <-> SemEval-2020 SentiMix Twitter, Devanagari <-> Roman)
   - Paired English vs Translated Hindi (iam-tsr)
7. Error analysis on actual misclassified test comments
8. All 4 mandatory + supplementary high-resolution plots

Every metric, table, plot, and error example comes strictly from real runs.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent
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
from src.preprocessing import extract_emojis
from src.regularization import EarlyStopping
from src.traditional_models import train_and_tune_traditional_models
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
    plot_ml_vs_dnn,
    plot_optimizer_comparison_mandatory,
    plot_overfitting_curves,
    plot_regularization_comparison,
    plot_script_distribution,
    plot_simple_sweep,
    plot_text_length_distribution,
    plot_training_time,
)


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

    # Combined L1 + L2 + Inverted Dropout check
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
        title="YouTube Hinglish Comments: Class Distribution (n=3,170)",
        group_col=None,
    )
    plot_class_distribution(
        comb_clean,
        PLOTS_DIR / "eda_combined_class_distribution.png",
        title="Class Distribution Across All Three Core Datasets (n=8,665)",
        group_col="source_dataset",
    )
    plot_text_length_distribution(
        yt_clean,
        PLOTS_DIR / "eda_youtube_length_distribution.png",
        title="YouTube Hinglish Comment Length Distribution",
    )
    plot_script_distribution(comb_clean, PLOTS_DIR / "eda_script_distribution.png")

    # Top words per sentiment (YouTube Hinglish)
    top_words_rows = []
    for cls in CLASS_NAMES:
        texts = yt_clean.loc[yt_clean["sentiment"] == cls, "cleaned_text"].astype(str)
        cnt = Counter(w for t in texts for w in t.split() if len(w) > 1)
        for rank, (w, freq) in enumerate(cnt.most_common(20), start=1):
            top_words_rows.append({"sentiment": cls, "rank": rank, "token": w, "count": freq})
    pd.DataFrame(top_words_rows).to_csv(TABLES_DIR / "top_words_youtube_by_sentiment.csv", index=False, encoding="utf-8")

    # Emoji distribution (YouTube Hinglish)
    emoji_rows = []
    all_emojis = Counter()
    for cls in CLASS_NAMES:
        em_cnt = Counter()
        for t in yt_clean.loc[yt_clean["sentiment"] == cls, "original_text"]:
            ems = extract_emojis(t)
            em_cnt.update(ems)
            all_emojis.update(ems)
        for em, c in em_cnt.most_common(12):
            emoji_rows.append({"sentiment": cls, "emoji": em, "count": c})
    pd.DataFrame(emoji_rows).to_csv(TABLES_DIR / "top_emojis_youtube.csv", index=False, encoding="utf-8")

    # Summary stats table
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


def run_feature_ablation(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("\n[3/8] Running feature extraction, selection & dimensionality reduction ablation (YouTube)...")
    texts_tr = tr["cleaned_text"].astype(str).tolist()
    texts_va = va["cleaned_text"].astype(str).tolist()
    texts_te = te["cleaned_text"].astype(str).tolist()
    y_tr = tr["label_id"].to_numpy()
    y_va = va["label_id"].to_numpy()

    rows = []
    # Vectorizer representations probed with identical LogisticRegression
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

    # Feature selection & DR on TF-IDF Word+Char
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

    # TruncatedSVD dense reductions (used for Scratch DNN)
    svd_cache = {}
    for n_comp in (150, 250):
        bundle, X_tr_d, X_va_d, X_te_d = apply_svd_reduction(X_tr_wc, X_va_wc, X_te_wc, n_components=n_comp, scale_output=True, seed=RANDOM_SEED)
        svd_obj = bundle[0]
        exp_var = float(np.sum(svd_obj.explained_variance_ratio_))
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

    # PCA on top of SVD-250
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

    for _, r in feat_df.iterrows():
        print(f"  {r['feature_config']:48s} | dim={r['n_features']:5d} | val_acc={r['val_accuracy']:.4f} | val_F1={r['val_macro_f1']:.4f}")

    # Persist fitted transformers for downstream reuse & Streamlit app
    joblib.dump(base_vec, MODELS_DIR / "yt_tfidf_vectorizer.joblib")
    joblib.dump(svd_cache[250][0], MODELS_DIR / "yt_svd_scaler_250.joblib")

    bundle_250, X_tr_dnn, X_va_dnn, X_te_dnn, exp_var_250 = svd_cache[250]
    features = {
        "vec": base_vec,
        "X_tr_sparse": X_tr_wc,
        "X_va_sparse": X_va_wc,
        "X_te_sparse": X_te_wc,
        "svd_bundle": bundle_250,
        "X_tr_dnn": X_tr_dnn,
        "X_va_dnn": X_va_dnn,
        "X_te_dnn": X_te_dnn,
        "svd_explained_variance": exp_var_250,
    }
    return feat_df, features


def run_traditional_ml_benchmark(
    X_tr, y_tr, X_te, y_te, prefix: str = "yt", verbose: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    print(f"\n[4/8] Tuning & evaluating Traditional ML models ({prefix})...")
    tuned = train_and_tune_traditional_models(X_tr, y_tr, cv_folds=5, scoring="f1_macro", seed=RANDOM_SEED, verbose=verbose)
    metrics_list = []
    cms = {}
    best_estimators = {}

    for name, info in tuned.items():
        est = info["estimator"]
        best_estimators[name] = est
        y_pred, y_proba, inf_t = timed_predict(est, X_te)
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
        joblib.dump(est, MODELS_DIR / f"{prefix}_ml_{name.lower().replace(' ', '_')}.joblib")
        print(f"    TEST {name:20s} | acc={m['accuracy']:.4f} | macro_F1={m['macro_f1']:.4f} | auc={m['roc_auc_ovr']} | inf={inf_t*1000:.2f}ms")

    return metrics_list, cms, best_estimators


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

    # Create ONE shared initial weight snapshot for fair controlled comparisons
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

    # A. Controlled 6-Optimizer Comparison
    print("  -- A. Six Optimizers Controlled Comparison (arch=[250,64,32,3], tanh, xavier, identical init) --")
    opt_configs = [
        ("batch_gd", "DNN – Batch GD", {"learning_rate": 0.1, "epochs": 60, "batch_size": None}),
        ("sgd", "DNN – SGD", {"learning_rate": 0.002, "epochs": 20, "batch_size": 1}),
        ("minibatch_gd", "DNN – Mini-Batch GD", {"learning_rate": 0.05, "epochs": 60, "batch_size": 32}),
        ("momentum", "DNN – Momentum", {"learning_rate": 0.01, "epochs": 60, "batch_size": 32, "beta": 0.9}),
        ("rmsprop", "DNN – RMSProp", {"learning_rate": 0.001, "epochs": 60, "batch_size": 32}),
        ("adam", "DNN – Adam", {"learning_rate": 0.001, "epochs": 60, "batch_size": 32}),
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
        dnn.set_parameters(init_w, init_b)  # IDENTICAL starting weights
        extra = {k: v for k, v in cfg.items() if k not in ("learning_rate", "epochs", "batch_size")}
        hist = dnn.fit(
            X_tr_d, y_tr,
            optimizer=opt_key,
            learning_rate=cfg["learning_rate"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            X_val=X_va_d, y_val=y_va,
            class_weight=cw,
            seed=RANDOM_SEED,
            verbose=False,
            **extra,
        )
        opt_histories[opt_key] = hist
        y_pred, y_proba, inf_t = timed_predict(dnn, X_te_d)
        m = compute_classification_metrics(
            y_te, y_pred, y_proba,
            training_time=dnn.training_time,
            inference_time=inf_t,
            model_name=display_name,
        )
        m["optimizer"] = opt_key
        m["learning_rate"] = cfg["learning_rate"]
        m["batch_size"] = len(X_tr_d) if opt_key == "batch_gd" else (1 if opt_key == "sgd" else cfg["batch_size"])
        m["epochs"] = cfg["epochs"]
        m["num_updates"] = dnn.total_updates
        m["final_train_loss"] = round(hist["train_loss"][-1], 4)
        m["final_val_loss"] = round(hist["val_loss"][-1], 4)
        m["min_val_loss"] = round(min(hist["val_loss"]), 4)
        m["loss_std_tail"] = round(float(np.std(hist["val_loss"][-5:])), 4)
        opt_test_metrics.append(m)
        opt_rows.append(m)
        print(f"    {display_name:22s} | updates={dnn.total_updates:6d} | acc={m['accuracy']:.4f} | F1={m['macro_f1']:.4f} | min_vloss={m['min_val_loss']:.4f} | time={dnn.training_time:.2f}s")

    pd.DataFrame(opt_rows).drop(columns=["confusion_matrix", "per_class"]).to_csv(TABLES_DIR / "optimizer_comparison.csv", index=False)
    plot_optimizer_comparison_mandatory(opt_histories, PLOTS_DIR / "mandatory_01_optimizer_comparison.png")
    plot_all_six_optimizers(opt_histories, PLOTS_DIR / "all_six_optimizers_comparison.png")

    # B. Activation Function Comparison
    print("  -- B. Activation Function Comparison (Sigmoid, Tanh, ReLU, Leaky ReLU) --")
    act_histories = {}
    act_metrics = {}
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
        print(f"    {act:11s} (init={init_m:6s}) | val_acc={act_metrics[act]['accuracy']:.4f} | val_F1={act_metrics[act]['macro_f1']:.4f} | min_vloss={act_metrics[act]['best_val_loss']:.4f}")
    pd.DataFrame.from_dict(act_metrics, orient="index").reset_index(names="activation").to_csv(TABLES_DIR / "activation_comparison.csv", index=False)
    plot_activation_comparison(act_histories, act_metrics, PLOTS_DIR / "mandatory_03_activation_comparison.png")

    # C. Weight Initialization Comparison
    print("  -- C. Weight Initialization Comparison (Random, Xavier, He) --")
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
        print(f"    {init_m:8s} | val_acc={init_rows[-1]['val_accuracy']:.4f} | val_F1={init_rows[-1]['val_macro_f1']:.4f} | min_vloss={init_rows[-1]['min_val_loss']:.4f}")
    pd.DataFrame(init_rows).to_csv(TABLES_DIR / "initialization_comparison.csv", index=False)

    # D. Learning Rate Sweep
    print("  -- D. Learning Rate Sweep --")
    lr_histories, lr_rows = {}, []
    for lr in (0.1, 0.01, 0.001, 0.0001):
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=base_arch, output_dim=3, activation="relu", initialization="he", seed=RANDOM_SEED)
        dnn.set_parameters(init_w, init_b)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=lr, epochs=40, batch_size=32, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        vp = dnn.predict(X_va_d)
        lr_histories[f"lr={lr}"] = hist
        lr_rows.append({
            "learning_rate": lr,
            "val_accuracy": round(float(np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "min_val_loss": round(float(min(hist["val_loss"])), 4),
        })
    lr_df = pd.DataFrame(lr_rows)
    lr_df.to_csv(TABLES_DIR / "learning_rate_sweep.csv", index=False)
    plot_simple_sweep(lr_histories, lr_df, "learning_rate", "Learning Rate Sweep (Adam, Scratch DNN)", PLOTS_DIR / "learning_rate_comparison.png")

    # E. Batch Size Sweep
    print("  -- E. Batch Size Sweep --")
    bs_histories, bs_rows = {}, []
    for bs in (16, 32, 64, 128):
        dnn = ScratchDNN(input_dim=input_dim, hidden_layers=base_arch, output_dim=3, activation="relu", initialization="he", seed=RANDOM_SEED)
        dnn.set_parameters(init_w, init_b)
        hist = dnn.fit(X_tr_d, y_tr, optimizer="adam", learning_rate=0.001, epochs=40, batch_size=bs, X_val=X_va_d, y_val=y_va, class_weight=cw, seed=RANDOM_SEED)
        vp = dnn.predict(X_va_d)
        bs_histories[f"bs={bs}"] = hist
        bs_rows.append({
            "batch_size": bs,
            "num_updates": dnn.total_updates,
            "val_accuracy": round(float(np.mean(vp == y_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, vp, average="macro")), 4),
            "training_time_sec": round(dnn.training_time, 4),
        })
    bs_df = pd.DataFrame(bs_rows)
    bs_df.to_csv(TABLES_DIR / "batch_size_sweep.csv", index=False)
    plot_simple_sweep(bs_histories, bs_df, "batch_size", "Batch Size Sweep (Adam, Scratch DNN)", PLOTS_DIR / "batch_size_comparison.png")

    # F. Hyperparameter Tuning (Manual Random Search, 24 trials)
    print("  -- F. Manual Random Search Hyperparameter Tuning (24 trials) --")
    rs_records, rs_best, best_dnn_rs = run_random_search(
        X_tr_d, y_tr, X_va_d, y_va,
        n_trials=24,
        seed=RANDOM_SEED,
        early_stop_patience=10,
        l2_lambda=0.05,
        dropout_rate=0.2,
        class_weight=cw,
        verbose=True,
    )
    pd.DataFrame(rs_records).to_csv(TABLES_DIR / "dnn_random_search_results.csv", index=False)
    save_json(rs_best, METRICS_DIR / "dnn_best_hyperparams.json")

    # G. Regularization Ablation (Unregularized vs L1 vs L2 vs Dropout vs Early Stopping vs Combined)
    print("  -- G. Regularization Ablation Study --")
    reg_specs = [
        ("None (Baseline)", {"l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0, "es": False}),
        ("L1 (0.01)", {"l1_lambda": 0.01, "l2_lambda": 0.0, "dropout_rate": 0.0, "es": False}),
        ("L2 (0.1)", {"l1_lambda": 0.0, "l2_lambda": 0.1, "dropout_rate": 0.0, "es": False}),
        ("Dropout (0.3)", {"l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.3, "es": False}),
        ("Early Stop", {"l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0, "es": True}),
        ("L2 + Dropout + ES", {"l1_lambda": 0.0, "l2_lambda": 0.1, "dropout_rate": 0.3, "es": True}),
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
        tr_pred = dnn.predict(X_tr_d)
        va_pred = dnn.predict(X_va_d)
        tr_acc = float(np.mean(tr_pred == y_tr))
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
        print(f"    {label:20s} | tr_acc={tr_acc:.4f} | val_acc={va_acc:.4f} | gap={tr_acc-va_acc:+.4f} | val_F1={va_f1:.4f}")
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(TABLES_DIR / "regularization_ablation.csv", index=False)
    plot_regularization_comparison(reg_df, reg_histories, PLOTS_DIR / "regularization_comparison.png")
    # Mandatory Plot 2: Overfitting curve (unregularized baseline clearly shows train/val divergence!)
    plot_overfitting_curves(
        reg_histories["None (Baseline)"],
        PLOTS_DIR / "mandatory_02_overfitting_loss_curve.png",
        title="Mandatory Plot 2: Overfitting Analysis (Unregularized DNN [250-128-64-3])",
    )

    # Save & evaluate best tuned DNN on independent test set
    y_pred_b, y_proba_b, inf_t_b = timed_predict(best_dnn_rs, X_te_d)
    best_dnn_test = compute_classification_metrics(
        y_te, y_pred_b, y_proba_b,
        training_time=best_dnn_rs.training_time,
        inference_time=inf_t_b,
        model_name="DNN – Best Config",
    )
    best_dnn_test["config"] = rs_best
    best_dnn_rs.save(MODELS_DIR / "yt_best_dnn")
    print(f"\n  ==> BEST TUNED SCRATCH DNN TEST: acc={best_dnn_test['accuracy']:.4f} | macro_F1={best_dnn_test['macro_f1']:.4f} | auc={best_dnn_test['roc_auc_ovr']}")

    # Also plot learning curve of best tuned regularized DNN
    plot_overfitting_curves(
        best_dnn_rs.history,
        PLOTS_DIR / "best_dnn_learning_curves.png",
        title=f"Best Tuned Scratch DNN Learning Curves (layers={rs_best['hidden_layers']}, {rs_best['optimizer']}, {rs_best['activation']})",
    )

    return {
        "optimizer_test_metrics": opt_test_metrics,
        "best_dnn_test_metrics": best_dnn_test,
        "best_dnn_model": best_dnn_rs,
        "activation_metrics": act_metrics,
        "reg_df": reg_df,
    }


def run_additional_research() -> dict[str, Any]:
    print("\n[6/8] Running additional research experiments (cross-domain, scripts, grouped split, combined)...")
    splits_dir = PROCESSED_DATA_DIR / "splits"
    results: dict[str, Any] = {}

    # 1. Video-level grouped split on YouTube Hinglish
    gtr = pd.read_csv(splits_dir / "youtube_group_train.csv")
    gte = pd.read_csv(splits_dir / "youtube_group_test.csv")
    vec_g = build_vectorizer("tfidf_word_char", max_features=12000, min_df=2)
    Xg_tr = vec_g.fit_transform(gtr["cleaned_text"].astype(str).tolist())
    Xg_te = vec_g.transform(gte["cleaned_text"].astype(str).tolist())
    lr_g = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
    lr_g.fit(Xg_tr, gtr["label_id"].to_numpy())
    gp = lr_g.predict(Xg_te)
    results["youtube_video_grouped_split"] = {
        "train_videos": int(gtr["video_id"].nunique()),
        "test_videos": int(gte["video_id"].nunique()),
        "train_rows": int(len(gtr)),
        "test_rows": int(len(gte)),
        "lr_accuracy": round(float(np.mean(gp == gte["label_id"].to_numpy())), 4),
        "lr_macro_f1": round(float(f1_score(gte["label_id"].to_numpy(), gp, average="macro")), 4),
    }

    # 2. Individual dataset benchmarks (SentiHin-2500 & iam-tsr) + Combined (8,665 rows)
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
        vec = build_vectorizer("tfidf_word_char", max_features=15000, min_df=2)
        Xtr = vec.fit_transform(tr["cleaned_text"].astype(str).tolist())
        Xva = vec.transform(va["cleaned_text"].astype(str).tolist())
        Xte = vec.transform(te["cleaned_text"].astype(str).tolist())
        ytr, yva, yte = tr["label_id"].to_numpy(), va["label_id"].to_numpy(), te["label_id"].to_numpy()

        lr = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        lr.fit(Xtr, ytr)
        lr_p = lr.predict(Xte)

        svm = LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_SEED, max_iter=3000)
        svm.fit(Xtr, ytr)
        svm_p = svm.predict(Xte)

        # Save Combined models & Scratch DNN for multilingual Streamlit demo
        if ds_key == "combined":
            joblib.dump(vec, MODELS_DIR / "combined_tfidf_vectorizer.joblib")
            joblib.dump(lr, MODELS_DIR / "combined_ml_logistic_regression.joblib")
            from sklearn.calibration import CalibratedClassifierCV
            cal_svm = CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_SEED, max_iter=3000),
                cv=3, method="sigmoid",
            )
            cal_svm.fit(Xtr, ytr)
            joblib.dump(cal_svm, MODELS_DIR / "combined_ml_svm.joblib")

            svd_b, Xtr_d, Xva_d, Xte_d = apply_svd_reduction(Xtr, Xva, Xte, n_components=250, scale_output=True, seed=RANDOM_SEED)
            joblib.dump(svd_b, MODELS_DIR / "combined_svd_scaler_250.joblib")
            cw_c = compute_class_weights_dict(ytr)
            comb_dnn = ScratchDNN(
                input_dim=Xtr_d.shape[1],
                hidden_layers=[128, 64],
                output_dim=3,
                activation="relu",
                initialization="he",
                dropout_rate=0.25,
                l2_lambda=0.05,
                seed=RANDOM_SEED,
            )
            es_c = EarlyStopping(patience=8, mode="min")
            comb_dnn.fit(Xtr_d, ytr, optimizer="adam", learning_rate=0.001, epochs=60, batch_size=64, X_val=Xva_d, y_val=yva, early_stopping=es_c, class_weight=cw_c, seed=RANDOM_SEED)
            comb_dnn.save(MODELS_DIR / "combined_best_dnn")
            c_pred = comb_dnn.predict(Xte_d)
            results["combined_scratch_dnn"] = compute_classification_metrics(
                yte, c_pred, comb_dnn.predict_proba(Xte_d),
                training_time=comb_dnn.training_time,
                model_name="Combined Scratch DNN",
            )
            # Per-source breakdown inside Combined test set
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

    # 3. Cross-domain generalization matrix
    yt_tr = pd.read_csv(splits_dir / "youtube_train.csv")
    yt_te = pd.read_csv(splits_dir / "youtube_test.csv")
    sh_tr = pd.read_csv(splits_dir / "sentihin_train.csv")
    sh_te = pd.read_csv(splits_dir / "sentihin_test.csv")
    iam_tr = pd.read_csv(splits_dir / "iam_tsr_train.csv")
    iam_te = pd.read_csv(splits_dir / "iam_tsr_test.csv")
    sm_tr = pd.read_csv(EXTERNAL_TEST_DIR / "sentimix_2020_train_clean.csv")
    sm_te = pd.read_csv(EXTERNAL_TEST_DIR / "sentimix_2020_test_clean.csv")

    cross_pairs = [
        ("YouTube Hinglish", yt_tr, "SemEval-2020 SentiMix (Twitter)", sm_te),
        ("SemEval-2020 SentiMix (Twitter)", sm_tr, "YouTube Hinglish", yt_te),
        ("SentiHin-2500 (Devanagari)", sh_tr, "iam-tsr Hindi (Devanagari)", iam_te),
        ("iam-tsr Hindi (Devanagari)", iam_tr, "SentiHin-2500 (Devanagari)", sh_te),
        ("SentiHin-2500 (Devanagari)", sh_tr, "YouTube Hinglish (Roman)", yt_te),
        ("YouTube Hinglish (Roman)", yt_tr, "SentiHin-2500 (Devanagari)", sh_te),
        ("SemEval-2020 SentiMix (Twitter)", sm_tr, "SemEval-2020 SentiMix (in-domain)", sm_te),
    ]
    cross_rows = []
    for tr_name, tr_df, te_name, te_df in cross_pairs:
        vec = build_vectorizer("tfidf_word_char", max_features=15000, min_df=2)
        Xtr = vec.fit_transform(tr_df["cleaned_text"].astype(str).tolist())
        Xte = vec.transform(te_df["cleaned_text"].astype(str).tolist())
        clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        clf.fit(Xtr, tr_df["label_id"].to_numpy())
        p = clf.predict(Xte)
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

    # 4. Paired English vs Translated Hindi (same iam-tsr rows!)
    from src.preprocessing import clean_text
    vec_en = build_vectorizer("tfidf_word_char", max_features=12000, min_df=2)
    X_en_tr = vec_en.fit_transform(iam_tr["eng_text"].astype(str).apply(clean_text).tolist())
    X_en_te = vec_en.transform(iam_te["eng_text"].astype(str).apply(clean_text).tolist())
    lr_en = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
    lr_en.fit(X_en_tr, iam_tr["label_id"].to_numpy())
    en_p = lr_en.predict(X_en_te)

    vec_hi = build_vectorizer("tfidf_word_char", max_features=12000, min_df=2)
    X_hi_tr = vec_hi.fit_transform(iam_tr["cleaned_text"].astype(str).tolist())
    X_hi_te = vec_hi.transform(iam_te["cleaned_text"].astype(str).tolist())
    lr_hi = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
    lr_hi.fit(X_hi_tr, iam_tr["label_id"].to_numpy())
    hi_p = lr_hi.predict(X_hi_te)

    results["paired_english_vs_hindi"] = {
        "dataset": "iam-tsr/hindi-sentiments (3,000 paired sample)",
        "english_acc": round(float(np.mean(en_p == iam_te["label_id"].to_numpy())), 4),
        "english_macro_f1": round(float(f1_score(iam_te["label_id"].to_numpy(), en_p, average="macro")), 4),
        "hindi_acc": round(float(np.mean(hi_p == iam_te["label_id"].to_numpy())), 4),
        "hindi_macro_f1": round(float(f1_score(iam_te["label_id"].to_numpy(), hi_p, average="macro")), 4),
    }

    # 5. Stopword & Emoji Ablation on YouTube Hinglish
    from src.preprocessing import batch_clean_texts
    yt_ablation = []
    for lbl, rm_sw, keep_em in (
        ("Default (keep negations + emojis)", False, True),
        ("Remove stopwords (keep negations + emojis)", True, True),
        ("Strip emojis (keep stopwords)", False, False),
    ):
        tr_t = batch_clean_texts(yt_tr["original_text"].tolist(), remove_stopwords=rm_sw, keep_emojis=keep_em)
        te_t = batch_clean_texts(yt_te["original_text"].tolist(), remove_stopwords=rm_sw, keep_emojis=keep_em)
        v = build_vectorizer("tfidf_word_char", max_features=12000, min_df=2)
        clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        clf.fit(v.fit_transform(tr_t), yt_tr["label_id"].to_numpy())
        p = clf.predict(v.transform(te_t))
        yt_ablation.append({
            "preprocessing_variant": lbl,
            "test_acc": round(float(np.mean(p == yt_te["label_id"].to_numpy())), 4),
            "test_macro_f1": round(float(f1_score(yt_te["label_id"].to_numpy(), p, average="macro")), 4),
        })
    pd.DataFrame(yt_ablation).to_csv(TABLES_DIR / "preprocessing_ablation.csv", index=False)
    results["preprocessing_ablation"] = yt_ablation

    save_json(results, METRICS_DIR / "additional_research_results.json")
    return results


def main() -> int:
    t_all = time.perf_counter()
    set_global_seed(RANDOM_SEED)
    ensure_directories()

    # Load pre-built processed datasets (rebuild if missing)
    splits_dir = PROCESSED_DATA_DIR / "splits"
    if not (splits_dir / "youtube_train.csv").exists():
        build_all_processed_datasets(seed=RANDOM_SEED)

    yt_clean = pd.read_csv(PROCESSED_DATA_DIR / "youtube_hinglish_clean.csv")
    comb_clean = pd.read_csv(PROCESSED_DATA_DIR / "combined_hindi_hinglish_clean.csv")
    yt_tr = pd.read_csv(splits_dir / "youtube_train.csv")
    yt_va = pd.read_csv(splits_dir / "youtube_val.csv")
    yt_te = pd.read_csv(splits_dir / "youtube_test.csv")

    # 1. Gradient check verification
    run_gradient_checks()

    # 2. EDA
    run_eda(yt_clean, comb_clean)

    # 3. Feature extraction / selection / DR ablation
    _, feat = run_feature_ablation(yt_tr, yt_va, yt_te)

    # 4. Traditional ML benchmarks (YouTube Hinglish)
    ml_metrics, ml_cms, ml_models = run_traditional_ml_benchmark(
        feat["X_tr_sparse"], yt_tr["label_id"].to_numpy(),
        feat["X_te_sparse"], yt_te["label_id"].to_numpy(),
        prefix="yt",
    )

    # 5. Scratch NumPy DNN experiments (YouTube Hinglish)
    dnn_res = run_scratch_dnn_experiments(
        feat["X_tr_dnn"], yt_tr["label_id"].to_numpy(),
        feat["X_va_dnn"], yt_va["label_id"].to_numpy(),
        feat["X_te_dnn"], yt_te["label_id"].to_numpy(),
    )

    # Combine all YouTube benchmark rows into master table
    all_rows = ml_metrics + dnn_res["optimizer_test_metrics"] + [dnn_res["best_dnn_test_metrics"]]
    compact_cols = [
        "model", "accuracy", "precision_macro", "recall_macro", "macro_f1",
        "weighted_f1", "roc_auc_ovr", "training_time_sec", "inference_time_sec",
    ]
    comp_df = pd.DataFrame([{c: r.get(c) for c in compact_cols} for r in all_rows])
    comp_df.to_csv(TABLES_DIR / "master_model_comparison_youtube.csv", index=False)
    save_json(all_rows, METRICS_DIR / "master_model_metrics_youtube.json")

    # Mandatory Plot 4 & Training Time & Confusion Matrices
    plot_ml_vs_dnn(comp_df, PLOTS_DIR / "mandatory_04_ml_vs_dnn_comparison.png")
    plot_training_time(comp_df, PLOTS_DIR / "training_time_comparison.png")

    cm_grid = {
        "Logistic Regression": ml_cms["Logistic Regression"],
        "SVM": ml_cms["SVM"],
        "Naive Bayes": ml_cms["Naive Bayes"],
        "Random Forest": ml_cms["Random Forest"],
        "DNN – Adam": next(r["confusion_matrix"] for r in dnn_res["optimizer_test_metrics"] if r["optimizer"] == "adam"),
        "DNN – Best Config": dnn_res["best_dnn_test_metrics"]["confusion_matrix"],
    }
    plot_confusion_matrix_grid(cm_grid, PLOTS_DIR / "confusion_matrices_youtube.png")

    # 6. Additional research
    run_additional_research()

    # 7. Error Analysis on actual misclassified YouTube test comments
    print("\n[7/8] Running Error Analysis on actual misclassified test comments...")
    best_ml_name = max(ml_metrics, key=lambda r: r["macro_f1"])["model"]
    best_ml = ml_models[best_ml_name]
    ml_pred, ml_proba, _ = timed_predict(best_ml, feat["X_te_sparse"])
    err_ml = build_error_analysis_df(yt_te, yt_te["label_id"].to_numpy(), ml_pred, ml_proba, ID_TO_LABEL, model_name=best_ml_name)
    err_ml.to_csv(ERROR_ANALYSIS_DIR / "errors_best_ml_youtube.csv", index=False, encoding="utf-8")

    best_dnn = dnn_res["best_dnn_model"]
    dnn_pred, dnn_proba, _ = timed_predict(best_dnn, feat["X_te_dnn"])
    err_dnn = build_error_analysis_df(yt_te, yt_te["label_id"].to_numpy(), dnn_pred, dnn_proba, ID_TO_LABEL, model_name="DNN – Best Config")
    err_dnn.to_csv(ERROR_ANALYSIS_DIR / "errors_best_dnn_youtube.csv", index=False, encoding="utf-8")

    # Tag breakdown summary
    def summarize_tags(df_err: pd.DataFrame) -> dict[str, int]:
        c = Counter()
        for t in df_err["error_tags"]:
            for part in str(t).split("; "):
                c[part] += 1
        return dict(c.most_common())

    err_summary = {
        "best_ml_model": best_ml_name,
        "best_ml_error_count": int(len(err_ml)),
        "best_ml_error_rate": round(float(len(err_ml) / len(yt_te)), 4),
        "best_ml_tag_counts": summarize_tags(err_ml),
        "best_dnn_error_count": int(len(err_dnn)),
        "best_dnn_error_rate": round(float(len(err_dnn) / len(yt_te)), 4),
        "best_dnn_tag_counts": summarize_tags(err_dnn),
        "sample_ml_errors": err_ml[["original_text", "true_label", "pred_label", "pred_confidence", "error_tags"]].head(15).to_dict(orient="records"),
        "sample_dnn_errors": err_dnn[["original_text", "true_label", "pred_label", "pred_confidence", "error_tags"]].head(15).to_dict(orient="records"),
    }
    save_json(err_summary, ERROR_ANALYSIS_DIR / "error_analysis_summary.json")
    print(f"  Best ML ({best_ml_name}) errors: {len(err_ml)}/{len(yt_te)} | Best DNN errors: {len(err_dnn)}/{len(yt_te)}")

    print("\n[8/8] Master Comparison Table (YouTube Hinglish Test Set, n=476):")
    print(comp_df.to_string(index=False))
    print(f"\nALL EXPERIMENTS COMPLETED in {time.perf_counter() - t_all:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
