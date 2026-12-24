"""Automated test suite verifying preprocessing, features, ML, scratch DNN,
backpropagation gradients, all six optimizers, regularization, and evaluation.

Note: Tiny synthetic arrays are used strictly as software unit-test fixtures
and are never included in scientific experimental results.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import neural_network as nn_mod
from src.evaluation import compute_classification_metrics
from src.feature_extraction import apply_feature_selection, apply_svd_reduction, build_vectorizer
from src.neural_network import (
    ScratchDNN,
    categorical_cross_entropy,
    leaky_relu,
    leaky_relu_derivative,
    one_hot_encode,
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    softmax,
    tanh,
    tanh_derivative,
)
from src.optimizers import OPTIMIZER_REGISTRY, create_optimizer
from src.preprocessing import clean_text, detect_script, extract_emojis, preprocess_dataframe
from src.regularization import EarlyStopping, InvertedDropout, L1Regularizer, L2Regularizer
from src.traditional_models import train_and_tune_traditional_models


# ---------------------------------------------------------------------------
# Strict compliance check: no DL frameworks imported in scratch DNN modules
# ---------------------------------------------------------------------------
def test_scratch_modules_pure_numpy():
    banned = ["tensorflow", "keras", "torch", "jax", "MLPClassifier", "sklearn"]
    for mod_path in ("src/neural_network.py", "src/optimizers.py", "src/regularization.py"):
        src = (PROJECT_ROOT / mod_path).read_text(encoding="utf-8")
        # Ignore docstring mentions by checking only import lines
        import_lines = [
            ln.strip() for ln in src.splitlines()
            if ln.strip().startswith("import ") or ln.strip().startswith("from ")
        ]
        for ln in import_lines:
            for b in banned:
                assert b.lower() not in ln.lower(), f"Forbidden import '{b}' in {mod_path}: {ln}"


# ---------------------------------------------------------------------------
# Preprocessing & data integrity tests
# ---------------------------------------------------------------------------
def test_preprocessing_preserves_negation_and_emoji():
    txt = "Bhai ye video bilkul accha nahi tha 😢 https://example.com @user"
    cleaned = clean_text(txt, remove_stopwords=True, keep_emojis=True)
    assert "nahi" in cleaned
    assert "😢" in cleaned
    assert "http" not in cleaned
    assert "@user" not in cleaned


def test_script_detection_and_emoji_extraction():
    assert detect_script("मुझे यह वीडियो बहुत पसंद आया") == "Devanagari"
    assert detect_script("Bhai mast video hai") == "Roman"
    assert detect_script("बहुत बढ़िया awesome video") == "Mixed"
    assert extract_emojis("Awesome! 🔥👍") == ["🔥", "👍"]


def test_preprocess_dataframe_dedup():
    df = pd.DataFrame({
        "original_text": ["Bahut accha!", "bahut accha", "Bakwas video", None],
        "sentiment": ["positive", "Positive", "negative", "neutral"],
    })
    clean_df, stats = preprocess_dataframe(df, drop_duplicates=True)
    assert stats["initial_rows"] == 4
    assert len(clean_df) == 2
    assert "original_text" in clean_df.columns
    assert "cleaned_text" in clean_df.columns


def test_processed_datasets_exist_and_no_split_leakage():
    splits_dir = PROJECT_ROOT / "data" / "processed" / "splits"
    for prefix in ("youtube", "sentihin", "iam_tsr", "combined"):
        tr = pd.read_csv(splits_dir / f"{prefix}_train.csv")
        va = pd.read_csv(splits_dir / f"{prefix}_val.csv")
        te = pd.read_csv(splits_dir / f"{prefix}_test.csv")
        assert set(tr["dedup_key"]).isdisjoint(set(va["dedup_key"]))
        assert set(tr["dedup_key"]).isdisjoint(set(te["dedup_key"]))
        assert set(va["dedup_key"]).isdisjoint(set(te["dedup_key"]))

    # Video-level isolation check
    gtr = pd.read_csv(splits_dir / "youtube_group_train.csv")
    gva = pd.read_csv(splits_dir / "youtube_group_val.csv")
    gte = pd.read_csv(splits_dir / "youtube_group_test.csv")
    assert set(gtr["video_id"]).isdisjoint(set(gva["video_id"]))
    assert set(gtr["video_id"]).isdisjoint(set(gte["video_id"]))
    assert set(gva["video_id"]).isdisjoint(set(gte["video_id"]))


# ---------------------------------------------------------------------------
# Feature extraction tests
# ---------------------------------------------------------------------------
def test_feature_extraction_and_svd():
    texts_tr = ["mast video hai", "bahut bakwas", "normal video", "accha laga bhai", "bekar time waste", "ok average"]
    texts_va = ["mast laga", "bakwas content"]
    texts_te = ["normal bhai", "accha video"]
    y_tr = np.array([2, 0, 1, 2, 0, 1])

    vec = build_vectorizer("tfidf_word_char", max_features=100, min_df=1)
    X_tr = vec.fit_transform(texts_tr)
    X_va = vec.transform(texts_va)
    X_te = vec.transform(texts_te)
    assert X_tr.shape[0] == 6 and X_va.shape[0] == 2 and X_te.shape[0] == 2

    _, X_tr_s, X_va_s, X_te_s = apply_feature_selection(X_tr, y_tr, X_va, X_te, method="chi2", k=10)
    assert X_tr_s.shape[1] == min(10, X_tr.shape[1])

    _, X_tr_d, X_va_d, X_te_d = apply_svd_reduction(X_tr, X_va, X_te, n_components=4)
    assert X_tr_d.shape == (6, 4)


# ---------------------------------------------------------------------------
# Activation, Softmax, and Loss tests
# ---------------------------------------------------------------------------
def test_activations_and_derivatives():
    z = np.array([[-2.0, -0.5, 0.5, 2.0]])
    assert np.allclose(sigmoid(np.array([0.0])), [0.5])
    assert np.allclose(tanh(np.array([0.0])), [0.0])
    assert np.allclose(relu(z), [[0.0, 0.0, 0.5, 2.0]])
    assert np.allclose(leaky_relu(z, alpha=0.01), [[-0.02, -0.005, 0.5, 2.0]])
    assert np.allclose(relu_derivative(z), [[0.0, 0.0, 1.0, 1.0]])
    assert np.allclose(leaky_relu_derivative(z, alpha=0.01), [[0.01, 0.01, 1.0, 1.0]])

    eps = 1e-6
    for fn, dfn in ((sigmoid, sigmoid_derivative), (tanh, tanh_derivative)):
        num = (fn(z + eps) - fn(z - eps)) / (2 * eps)
        ana = dfn(z)
        assert np.allclose(ana, num, atol=1e-6)


def test_softmax_numerical_stability_and_cross_entropy():
    extreme = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -999.0, -998.0]])
    p = softmax(extreme)
    assert np.all(np.isfinite(p))
    assert np.allclose(np.sum(p, axis=1), [1.0, 1.0])

    y_oh = one_hot_encode(np.array([0, 2]), num_classes=3)
    loss = categorical_cross_entropy(y_oh, np.array([[0.9, 0.05, 0.05], [0.05, 0.05, 0.9]]))
    assert np.isclose(loss, -np.log(0.9), atol=1e-6)


# ---------------------------------------------------------------------------
# Backpropagation Finite-Difference Gradient Checking
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("activation", ["sigmoid", "tanh", "relu", "leaky_relu"])
def test_gradient_check_all_activations(activation: str):
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 0.8, size=(6, 5))
    y = np.array([0, 1, 2, 1, 0, 2])
    dnn = ScratchDNN(
        input_dim=5,
        hidden_layers=[6, 4],
        output_dim=3,
        activation=activation,
        initialization="xavier" if activation in ("sigmoid", "tanh") else "he",
        l2_lambda=0.05,
        seed=7,
    )
    res = dnn.gradient_check(X, y, epsilon=1e-6, tolerance=1e-5, include_regularization=True)
    assert res["passed"], f"Grad check failed for {activation}: rel_err={res['relative_error']}"


def test_gradient_check_with_l1_l2_and_inverted_dropout():
    rng = np.random.default_rng(99)
    X = rng.normal(0.0, 1.0, size=(8, 4))
    y = np.array([0, 2, 1, 0, 2, 1, 0, 2])
    dnn = ScratchDNN(
        input_dim=4,
        hidden_layers=[5, 4],
        output_dim=3,
        activation="tanh",
        initialization="xavier",
        l1_lambda=0.02,
        l2_lambda=0.05,
        dropout_rate=0.25,
        seed=99,
    )
    # Ensure no weight is exactly 0 so L1 subgradient is smooth
    for w in dnn.weights:
        w[np.abs(w) < 0.02] = 0.05
    res = dnn.gradient_check(X, y, epsilon=1e-6, tolerance=1e-5, include_regularization=True)
    assert res["passed"], f"Grad check w/ L1+L2+Dropout failed: rel_err={res['relative_error']}"


# ---------------------------------------------------------------------------
# All 6 Optimizers: exact state updates + loss reduction on toy data
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("opt_name", list(OPTIMIZER_REGISTRY.keys()))
def test_all_six_optimizers_update_and_converge(opt_name: str):
    rng = np.random.default_rng(42)
    # Simple linearly separable 3-class fixture (unit test only)
    centers = np.array([[2.0, -1.0, 0.0, 0.5], [-2.0, 1.5, 0.5, -0.5], [0.0, -1.5, 2.0, 1.0]])
    X = np.vstack([centers[i] + rng.normal(0, 0.3, size=(12, 4)) for i in range(3)])
    y = np.repeat([0, 1, 2], 12)

    dnn = ScratchDNN(input_dim=4, hidden_layers=[12], output_dim=3, activation="tanh", initialization="xavier", seed=42)
    w_before, _ = dnn.get_parameters()
    lr = 0.05 if opt_name in ("batch_gd", "minibatch_gd", "momentum") else 0.01
    hist = dnn.fit(X, y, optimizer=opt_name, learning_rate=lr, epochs=40, batch_size=12, seed=42)
    w_after, _ = dnn.get_parameters()

    assert dnn.total_updates > 0
    assert any(not np.allclose(a, b) for a, b in zip(w_before, w_after)), f"{opt_name} did not update weights!"
    assert hist["train_loss"][-1] < hist["train_loss"][0], f"{opt_name} failed to decrease loss!"


def test_adam_bias_correction_exact():
    w = [np.array([[1.0, -1.0]])]
    b = [np.array([[0.0, 0.0]])]
    dw = [np.array([[0.5, -0.5]])]
    db = [np.array([[0.1, -0.1]])]
    opt = create_optimizer("adam", learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8)
    opt.update(w, b, dw, db)
    # At step t=1, m_hat = g, v_hat = g^2, so step ≈ lr * sign(g)
    expected_w = np.array([[1.0 - 0.01 * (0.5 / (0.5 + 1e-8)), -1.0 - 0.01 * (-0.5 / (0.5 + 1e-8))]])
    assert np.allclose(w[0], expected_w, atol=1e-7)


# ---------------------------------------------------------------------------
# Regularization & Early Stopping & Serialization tests
# ---------------------------------------------------------------------------
def test_regularizers_and_early_stopping(tmp_path: Path):
    w = [np.array([[1.0, -2.0]])]
    b = [np.array([[0.0, 0.0]])]
    assert np.isclose(L1Regularizer(0.1).loss(w, m=2), 0.1 * 3.0 / 2.0)
    assert np.isclose(L2Regularizer(0.1).loss(w, m=2), 0.1 * 5.0 / 4.0)

    drop = InvertedDropout(drop_rate=0.5)
    a = np.ones((100, 100))
    a_train, mask = drop.forward(a, training=True, rng=np.random.default_rng(1))
    assert mask is not None
    assert np.isclose(np.mean(a_train), 1.0, atol=0.1)
    a_eval, mask_eval = drop.forward(a, training=False)
    assert mask_eval is None and np.allclose(a_eval, a)

    es = EarlyStopping(patience=2, mode="min")
    assert not es.step(1, 1.0, w, b)
    w[0][:] = 99.0
    assert not es.step(2, 1.2, w, b)
    assert es.step(3, 1.3, w, b)
    assert es.restore_best(w, b)
    assert np.allclose(w[0], [[1.0, -2.0]])

    # Save & load roundtrip
    dnn = ScratchDNN(input_dim=4, hidden_layers=[6, 4], output_dim=3, activation="relu", initialization="he", seed=1)
    prefix = tmp_path / "dnn_test"
    dnn.save(prefix)
    loaded = ScratchDNN.load(prefix)
    X_tmp = np.random.default_rng(0).normal(size=(3, 4))
    assert np.allclose(dnn.predict_proba(X_tmp), loaded.predict_proba(X_tmp))


def test_traditional_ml_and_metrics_smoke():
    rng = np.random.default_rng(3)
    X = np.abs(rng.normal(1.0, 0.5, size=(60, 8)))
    y = np.tile([0, 1, 2], 20)
    res = train_and_tune_traditional_models(X, y, cv_folds=3, verbose=False, models_subset=["Naive Bayes", "Logistic Regression"])
    assert "Naive Bayes" in res and "Logistic Regression" in res
    m = compute_classification_metrics(y, res["Logistic Regression"]["estimator"].predict(X), res["Logistic Regression"]["estimator"].predict_proba(X), model_name="LR")
    assert 0.0 <= m["accuracy"] <= 1.0
    assert m["roc_auc_ovr"] is not None


# ---------------------------------------------------------------------------
# Phase 1 Remediation Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("l1_lam,l2_lam", [(0.0, 0.0), (0.3, 0.0), (0.0, 0.7), (0.2, 0.5)])
def test_minibatch_weighted_gradient_equals_full_batch(l1_lam: float, l2_lam: float):
    """Weighted average of mini-batch gradients (reg_samples=n_train) must equal full-batch gradient."""
    rng = np.random.default_rng(1234)
    n_train = 10  # uneven final mini-batch with batch_size=4 -> sizes [4, 4, 2]
    X = rng.normal(0.0, 0.8, size=(n_train, 5))
    y = np.array([0, 1, 2, 0, 2, 1, 1, 2, 0, 1])
    y_oh = one_hot_encode(y, num_classes=3)

    dnn = ScratchDNN(
        input_dim=5,
        hidden_layers=[6, 4],
        output_dim=3,
        activation="tanh",
        initialization="xavier",
        l1_lambda=l1_lam,
        l2_lambda=l2_lam,
        seed=55,
    )
    # Keep weights away from 0 so L1 sign() is unambiguous
    for w in dnn.weights:
        w[np.abs(w) < 0.05] = 0.1

    include_reg = (l1_lam > 0.0) or (l2_lam > 0.0)

    # Full-batch reference gradient
    _, full_cache = dnn.forward(X, training=False)
    dW_full, db_full = dnn.backward(
        y_oh, full_cache, include_regularization=include_reg, reg_samples=n_train
    )

    # Accumulate batch-size-weighted average over mini-batches [4, 4, 2]
    dW_acc = [np.zeros_like(w) for w in dnn.weights]
    db_acc = [np.zeros_like(b) for b in dnn.biases]
    batch_sizes = []
    for start in range(0, n_train, 4):
        end = min(start + 4, n_train)
        bs = end - start
        batch_sizes.append(bs)
        _, b_cache = dnn.forward(X[start:end], training=False)
        dW_b, db_b = dnn.backward(
            y_oh[start:end], b_cache, include_regularization=include_reg, reg_samples=n_train
        )
        weight = bs / float(n_train)
        for i in range(len(dW_acc)):
            dW_acc[i] += weight * dW_b[i]
            db_acc[i] += weight * db_b[i]

    assert batch_sizes == [4, 4, 2]
    for i in range(len(dW_full)):
        assert np.allclose(dW_acc[i], dW_full[i], atol=1e-12, rtol=1e-10), f"dW mismatch at layer {i}"
        assert np.allclose(db_acc[i], db_full[i], atol=1e-12, rtol=1e-10), f"db mismatch at layer {i}"


def test_hindi_multilingual_tokenization():
    import unicodedata

    sample_hi = unicodedata.normalize("NFC", "बहुत बढ़िया")
    vec = build_vectorizer("tfidf_word", max_features=100, min_df=1)
    analyzer = vec.build_analyzer()
    tokens = analyzer(sample_hi)
    assert tokens == ["बहुत", "बढ़िया"], f"Unexpected Hindi tokens: {tokens}"

    mixed = unicodedata.normalize("NFC", "यह वीडियो awesome है 🔥")
    mixed_tokens = analyzer(mixed)
    assert "वीडियो" in mixed_tokens
    assert "awesome" in mixed_tokens
    assert "🔥" in mixed_tokens
    assert "यह" in mixed_tokens


def test_comparable_train_and_val_loss_history():
    """train_loss must be unweighted data-only CE (same definition as val_loss)."""
    rng = np.random.default_rng(11)
    X_tr = rng.normal(0.0, 1.0, size=(20, 4))
    y_tr = np.array([0] * 12 + [1] * 4 + [2] * 4)  # imbalanced
    X_va = rng.normal(0.0, 1.0, size=(9, 4))
    y_va = np.array([0, 1, 2] * 3)
    cw = {0: 0.5, 1: 1.5, 2: 1.5}

    dnn = ScratchDNN(input_dim=4, hidden_layers=[6], output_dim=3, activation="tanh", initialization="xavier", l2_lambda=3.0, seed=11)
    hist = dnn.fit(X_tr, y_tr, optimizer="adam", learning_rate=0.01, epochs=3, batch_size=10, X_val=X_va, y_val=y_va, class_weight=cw, seed=11)

    assert "train_objective_loss" in hist
    assert len(hist["train_objective_loss"]) == 3
    assert len(hist["train_loss"]) == 3
    assert len(hist["val_loss"]) == 3

    # Verify last epoch train_loss equals exact unweighted data-only CE
    probs_tr = dnn.predict_proba(X_tr)
    expected_unweighted = categorical_cross_entropy(one_hot_encode(y_tr, 3), probs_tr)
    assert np.isclose(hist["train_loss"][-1], expected_unweighted, atol=1e-12)
    # With strong L2=3.0, objective loss must exceed unweighted data-only CE
    assert hist["train_objective_loss"][-1] > hist["train_loss"][-1]


def test_verify_downloads_cross_platform_and_traversal_guard(tmp_path: Path):
    from data_collection.verify_downloads import resolve_safe_relative_path

    # Windows-style backslash relative path resolves cleanly
    p = resolve_safe_relative_path(tmp_path, r"data\raw\youtube_hinglish\file.csv")
    assert p == (tmp_path / "data" / "raw" / "youtube_hinglish" / "file.csv").resolve()

    # Path traversal and absolute paths rejected
    for bad in ("../secret.txt", r"data\..\..\escape.txt", "/etc/passwd", r"C:\Windows\system32"):
        with pytest.raises(ValueError):
            resolve_safe_relative_path(tmp_path, bad)


# ---------------------------------------------------------------------------
# Phase 2 Leakage-Safety & Search-Space Tests
# ---------------------------------------------------------------------------
def test_text_pipeline_leakage_safe_and_raw_inference():
    from src.traditional_models import train_and_tune_text_pipelines

    texts = [
        "bahut accha video hai mast",
        "superb content loved it",
        "bekar bakwas time waste",
        "worst video hated it",
        "normal video okay average",
        "recipe mein jeera kab dale",
        "awesome work bahut badhiya",
        "terrible audio bakwas",
        "information video hai",
        "mast gana hai bhai",
        "nahi accha laga bekar",
        "theek thak normal",
    ]
    y = np.array([2, 2, 0, 0, 1, 1, 2, 0, 1, 2, 0, 1])
    res = train_and_tune_text_pipelines(
        texts, y, max_features=200, min_df=1, cv_folds=2, verbose=False, models_subset=["Naive Bayes", "Logistic Regression"]
    )
    pipe = res["Logistic Regression"]["estimator"]
    # Complete Pipeline accepts raw text directly without external vectorizer fitting
    preds = pipe.predict(["mast video", "bakwas content"])
    probs = pipe.predict_proba(["mast video", "bakwas content"])
    assert len(preds) == 2 and probs.shape == (2, 3)
    assert np.allclose(probs.sum(axis=1), [1.0, 1.0])


def test_random_search_space_includes_l2_and_dropout():
    from src.hyperparameter_tuning import SEARCH_SPACE, sample_config

    assert "l2_lambda" in SEARCH_SPACE and 3.0 in SEARCH_SPACE["l2_lambda"]
    assert "dropout_rate" in SEARCH_SPACE and 0.3 in SEARCH_SPACE["dropout_rate"]
    cfg = sample_config(np.random.default_rng(7))
    assert "l2_lambda" in cfg and "dropout_rate" in cfg
