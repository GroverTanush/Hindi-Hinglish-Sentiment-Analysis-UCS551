"""Manual limited Random Search hyperparameter tuning for the scratch NumPy DNN.

Uses validation Macro F1 (primary) and validation unweighted cross-entropy loss
(secondary tiebreaker) ONLY — never touches the test set.
Includes L2 regularization coefficient and inverted dropout rate in the search space.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from .neural_network import ScratchDNN
from .regularization import EarlyStopping


SEARCH_SPACE: dict[str, list[Any]] = {
    "num_hidden_layers": [1, 2, 3, 4],
    "neurons": [16, 32, 64, 128],
    "learning_rate": [0.1, 0.01, 0.001, 0.0001],
    "batch_size": [16, 32, 64, 128],
    "epochs": [50, 100, 200],
    "activation": ["sigmoid", "tanh", "relu", "leaky_relu"],
    "initialization": ["random", "xavier", "he"],
    "optimizer": ["minibatch_gd", "momentum", "rmsprop", "adam"],
    "momentum_beta": [0.8, 0.9, 0.99],
    "l2_lambda": [0.0, 0.1, 1.0, 3.0, 7.0, 10.0],
    "dropout_rate": [0.1, 0.2, 0.3, 0.4, 0.5],
}


def sample_config(rng: np.random.Generator, space: dict[str, list[Any]] = SEARCH_SPACE) -> dict[str, Any]:
    """Sample a single valid DNN hyperparameter configuration."""
    n_layers = int(rng.choice(space["num_hidden_layers"]))
    base_neurons = int(rng.choice(space["neurons"]))
    hidden_layers = [
        max(16, base_neurons // (2 ** i)) if i > 0 and base_neurons >= 32 else base_neurons
        for i in range(n_layers)
    ]
    opt = str(rng.choice(space["optimizer"]))
    activation = str(rng.choice(space["activation"]))
    init = str(rng.choice(space["initialization"]))
    lr = float(rng.choice(space["learning_rate"]))
    batch_size = int(rng.choice(space["batch_size"]))
    epochs = int(rng.choice(space["epochs"]))
    beta = float(rng.choice(space["momentum_beta"])) if opt == "momentum" else None
    l2_lambda = float(rng.choice(space["l2_lambda"]))
    dropout_rate = float(rng.choice(space["dropout_rate"]))

    return {
        "hidden_layers": hidden_layers,
        "num_hidden_layers": n_layers,
        "neurons_base": base_neurons,
        "activation": activation,
        "initialization": init,
        "optimizer": opt,
        "learning_rate": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "momentum_beta": beta,
        "l2_lambda": l2_lambda,
        "dropout_rate": dropout_rate,
    }


def run_random_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 24,
    seed: int = 42,
    early_stop_patience: int = 12,
    class_weight: dict[int, float] | None = None,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], ScratchDNN]:
    """Execute limited manual Random Search over the scratch DNN search space.

    Returns (all_trial_records, best_record, best_trained_dnn).
    """
    rng = np.random.default_rng(seed)
    input_dim = X_train.shape[1]
    records: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    best_model: ScratchDNN | None = None
    best_key = (-1.0, -float("inf"))  # maximize (val_macro_f1, -best_val_loss)

    for trial in range(1, n_trials + 1):
        cfg = sample_config(rng)
        opt_kwargs: dict[str, Any] = {}
        if cfg["optimizer"] == "momentum" and cfg["momentum_beta"] is not None:
            opt_kwargs["beta"] = cfg["momentum_beta"]

        dnn = ScratchDNN(
            input_dim=input_dim,
            hidden_layers=cfg["hidden_layers"],
            output_dim=3,
            activation=cfg["activation"],
            initialization=cfg["initialization"],
            dropout_rate=cfg["dropout_rate"],
            l2_lambda=cfg["l2_lambda"],
            seed=seed + trial,
        )
        es = EarlyStopping(patience=early_stop_patience, min_delta=1e-4, mode="min")
        hist = dnn.fit(
            X_train,
            y_train,
            optimizer=cfg["optimizer"],
            learning_rate=cfg["learning_rate"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            X_val=X_val,
            y_val=y_val,
            early_stopping=es,
            class_weight=class_weight,
            seed=seed + trial,
            verbose=False,
            **opt_kwargs,
        )

        val_probs = dnn.predict_proba(X_val)
        val_pred = np.argmax(val_probs, axis=1)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_acc = float(np.mean(val_pred == y_val))
        best_val_loss = float(min(hist["val_loss"])) if hist["val_loss"] else float("nan")
        final_tr_data_loss = float(hist["train_loss"][-1]) if hist["train_loss"] else float("nan")
        final_tr_obj_loss = float(hist["train_objective_loss"][-1]) if hist.get("train_objective_loss") else float("nan")

        rec = {
            "trial": trial,
            **cfg,
            "val_macro_f1": round(val_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "best_val_loss": round(best_val_loss, 4),
            "final_train_data_loss": round(final_tr_data_loss, 4),
            "final_train_objective_loss": round(final_tr_obj_loss, 4),
            "epochs_run": len(hist["train_loss"]),
            "best_epoch": dnn.best_epoch,
            "total_updates": dnn.total_updates,
            "training_time_sec": round(dnn.training_time, 4),
            "params_count": dnn.parameter_count(),
        }
        records.append(rec)

        if verbose:
            print(
                f"  [Trial {trial:2d}/{n_trials}] layers={cfg['hidden_layers']} act={cfg['activation']} "
                f"init={cfg['initialization']} opt={cfg['optimizer']} lr={cfg['learning_rate']} bs={cfg['batch_size']} "
                f"l2={cfg['l2_lambda']} drop={cfg['dropout_rate']} "
                f"=> val_F1={val_f1:.4f}, val_ce={best_val_loss:.4f}, time={dnn.training_time:.2f}s"
            )

        key = (val_f1, -best_val_loss if np.isfinite(best_val_loss) else -1e9)
        if key > best_key:
            best_key = key
            best_record = rec
            best_model = dnn

    assert best_record is not None and best_model is not None
    return records, best_record, best_model
