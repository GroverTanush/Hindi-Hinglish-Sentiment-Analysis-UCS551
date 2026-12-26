"""Verification tests for UCS551 Tasks 4-9 outputs, schemas, and integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.neural_network import ScratchDNN
from src.optimizers import OPTIMIZER_REGISTRY
from src.preprocessing import clean_text


def test_task4_all_ml_pipelines_load_and_predict_valid_probs():
    expected_models = [
        "yt_pipeline_knn.joblib",
        "yt_pipeline_decision_tree.joblib",
        "yt_pipeline_random_forest.joblib",
        "yt_pipeline_naive_bayes.joblib",
        "yt_pipeline_complement_nb.joblib",
        "yt_pipeline_logistic_regression.joblib",
        "yt_pipeline_svm.joblib",
    ]
    sample = [clean_text("Bhai ye video bahut mast tha!"), clean_text("यह फिल्म अच्छी नहीं थी।")]
    for fname in expected_models:
        pipe = joblib.load(PROJECT_ROOT / "models" / fname)
        probs = pipe.predict_proba(sample)
        assert probs.shape == (2, 3), f"Bad prob shape for {fname}"
        assert np.allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-6)


def test_task5_dnn_verification_doc_and_gradient_checks():
    assert (PROJECT_ROOT / "reports" / "DNN_IMPLEMENTATION_VERIFICATION.md").exists()
    gc = json.loads((PROJECT_ROOT / "results" / "metrics" / "gradient_check_results.json").read_text(encoding="utf-8"))
    assert len(gc) >= 5
    assert all(r["passed"] for r in gc)
    assert all(r["relative_error"] < 1e-5 for r in gc)


def test_task6_six_optimizers_table_and_unequal_updates():
    opt_df = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "optimizer_comparison.csv")
    assert set(opt_df["optimizer"]) == set(OPTIMIZER_REGISTRY.keys())
    for col in ("val_macro_f1", "min_val_loss", "learning_rate", "batch_size", "epochs", "num_updates", "training_time_sec"):
        assert col in opt_df.columns
    # Fixed LR policy verified
    assert opt_df["learning_rate"].nunique() == 1
    # Unequal update counts confirmed
    bgd_upd = int(opt_df.loc[opt_df["optimizer"] == "batch_gd", "num_updates"].iloc[0])
    sgd_upd = int(opt_df.loc[opt_df["optimizer"] == "sgd", "num_updates"].iloc[0])
    assert bgd_upd < sgd_upd
    assert (PROJECT_ROOT / "results" / "plots" / "optimizer_metrics_summary.png").exists()


def test_task7_hyperparameter_search_csv_and_plot():
    p = PROJECT_ROOT / "results" / "tables" / "dnn_hyperparameter_search.csv"
    assert p.exists()
    rs = pd.read_csv(p)
    assert len(rs) >= 24
    for col in ("trial", "hidden_layers", "activation", "initialization", "optimizer", "learning_rate", "batch_size", "l2_lambda", "dropout_rate", "val_macro_f1", "best_val_loss", "training_time_sec"):
        assert col in rs.columns
    assert (PROJECT_ROOT / "results" / "plots" / "hyperparameter_search_results.png").exists()


def test_task8_regularization_sweeps_and_ablation():
    sw = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "regularization_sweeps.csv")
    assert set(sw["family"]) == {"L2", "L1", "Dropout"}
    assert set(sw.loc[sw["family"] == "L2", "value"]) == {0.1, 1.0, 3.0, 7.0, 10.0}
    assert set(sw.loc[sw["family"] == "L1", "value"]) == {0.01, 0.1, 0.7, 1.0}
    assert set(sw.loc[sw["family"] == "Dropout", "value"]) == {0.1, 0.2, 0.3, 0.4, 0.5}
    ab = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "regularization_ablation.csv")
    assert len(ab) == 6


def test_task9_master_table_and_misclassified_samples():
    comp = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "master_model_comparison_youtube.csv")
    assert len(comp) == 14
    assert ((comp["roc_auc_ovr"] >= 0.0) & (comp["roc_auc_ovr"] <= 1.0)).all()
    misc = pd.read_csv(PROJECT_ROOT / "results" / "error_analysis" / "misclassified_samples.csv")
    assert len(misc) > 100
    assert (misc["true_label"] != misc["pred_label"]).all()
    for p_name in (
        "mandatory_01_optimizer_comparison.png",
        "mandatory_02_overfitting_loss_curve.png",
        "mandatory_03_activation_comparison.png",
        "mandatory_04_ml_vs_dnn_comparison.png",
    ):
        assert (PROJECT_ROOT / "results" / "plots" / p_name).exists()


def test_saved_scratch_dnn_roundtrip_prediction():
    vec = joblib.load(PROJECT_ROOT / "models" / "yt_tfidf_vectorizer.joblib")
    svd, sc = joblib.load(PROJECT_ROOT / "models" / "yt_svd_scaler_250.joblib")
    dnn = ScratchDNN.load(PROJECT_ROOT / "models" / "yt_best_dnn")
    X = sc.transform(svd.transform(vec.transform([clean_text("bhai bahut accha video hai")])))
    p = dnn.predict_proba(X)
    assert p.shape == (1, 3)
    assert np.isclose(p.sum(), 1.0, atol=1e-6)
