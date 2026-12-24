"""Fully Connected Deep Neural Network implemented completely from scratch in NumPy.

STRICT COMPLIANCE:
- Uses ONLY NumPy and Python standard library (zero TensorFlow, Keras, PyTorch,
  JAX, Scikit-learn MLPClassifier, or automatic differentiation).
- Supports configurable hidden layers and neuron counts without code changes.
- Supports Random, Xavier (Glorot), and He (Kaiming) weight initialization.
- Supports Sigmoid, Tanh, ReLU, and Leaky ReLU hidden activations + derivatives.
- Numerically stable Softmax output and Categorical Cross-Entropy loss.
- Manual matrix-based forward and backward propagation.
- L1, L2, inverted dropout, and early stopping from src/regularization.py.
- Pluggable scratch optimizers from src/optimizers.py.
- Finite-difference numerical gradient checking.
- Pure-NumPy (.npz) + JSON model serialization.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .optimizers import BaseOptimizer, create_optimizer
from .regularization import EarlyStopping, InvertedDropout, L1Regularizer, L2Regularizer


# ---------------------------------------------------------------------------
# Activation functions and their analytical derivatives (pure NumPy)
# ---------------------------------------------------------------------------

def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def sigmoid_derivative(z: np.ndarray, a: np.ndarray | None = None) -> np.ndarray:
    s = a if a is not None else sigmoid(z)
    return s * (1.0 - s)


def tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def tanh_derivative(z: np.ndarray, a: np.ndarray | None = None) -> np.ndarray:
    t = a if a is not None else np.tanh(z)
    return 1.0 - (t * t)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray, a: np.ndarray | None = None) -> np.ndarray:
    return (z > 0.0).astype(z.dtype)


def leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(z > 0.0, z, alpha * z)


def leaky_relu_derivative(
    z: np.ndarray,
    a: np.ndarray | None = None,
    alpha: float = 0.01,
) -> np.ndarray:
    return np.where(z > 0.0, 1.0, alpha).astype(z.dtype)


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise Softmax."""
    z_shift = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def one_hot_encode(y: np.ndarray, num_classes: int = 3) -> np.ndarray:
    y_int = np.asarray(y, dtype=np.int64).reshape(-1)
    out = np.zeros((y_int.shape[0], num_classes), dtype=np.float64)
    out[np.arange(y_int.shape[0]), y_int] = 1.0
    return out


def categorical_cross_entropy(
    y_true_onehot: np.ndarray,
    y_pred_probs: np.ndarray,
    eps: float = 1e-12,
    sample_weights: np.ndarray | None = None,
) -> float:
    """Numerically stable categorical cross-entropy loss."""
    probs = np.clip(y_pred_probs, eps, 1.0 - eps)
    per_sample = -np.sum(y_true_onehot * np.log(probs), axis=1)
    if sample_weights is not None:
        return float(np.sum(per_sample * sample_weights) / np.sum(sample_weights))
    return float(np.mean(per_sample))


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "relu": (relu, relu_derivative),
    "leaky_relu": (leaky_relu, leaky_relu_derivative),
}


# ---------------------------------------------------------------------------
# Scratch Deep Neural Network
# ---------------------------------------------------------------------------

class ScratchDNN:
    """Configurable fully connected feedforward neural network in pure NumPy.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    hidden_layers : Sequence[int]
        Neuron counts for each hidden layer, e.g. [128, 64] or [64, 32, 16].
    output_dim : int
        Number of output classes (3 for Negative/Neutral/Positive).
    activation : str
        Hidden activation: 'sigmoid', 'tanh', 'relu', or 'leaky_relu'.
    initialization : str
        Weight init scheme: 'random', 'xavier', or 'he'.
    dropout_rate : float
        Inverted dropout probability applied after each hidden layer (0 = off).
    l1_lambda : float
        L1 regularization strength.
    l2_lambda : float
        L2 regularization strength.
    leaky_alpha : float
        Negative slope for Leaky ReLU.
    random_scale : float
        Standard deviation for 'random' weight initialization.
    seed : int
        Random seed for weight initialization and mini-batch shuffling.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layers: Sequence[int] = (128, 64),
        output_dim: int = 3,
        activation: str = "relu",
        initialization: str = "he",
        dropout_rate: float = 0.0,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        leaky_alpha: float = 0.01,
        random_scale: float = 0.05,
        seed: int = 42,
    ) -> None:
        if input_dim < 1 or output_dim < 2:
            raise ValueError("input_dim must be >= 1 and output_dim >= 2.")
        act_key = activation.lower().strip()
        if act_key not in ACTIVATIONS:
            raise ValueError(f"Unknown activation '{activation}'. Choose from {list(ACTIVATIONS)}.")
        init_key = initialization.lower().strip()
        if init_key not in ("random", "xavier", "he"):
            raise ValueError(f"Unknown initialization '{initialization}'. Choose from ['random', 'xavier', 'he'].")

        self.input_dim = int(input_dim)
        self.hidden_layers = [int(h) for h in hidden_layers]
        self.output_dim = int(output_dim)
        self.layer_sizes = [self.input_dim] + self.hidden_layers + [self.output_dim]
        self.activation_name = act_key
        self.initialization = init_key
        self.dropout_rate = float(dropout_rate)
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.leaky_alpha = float(leaky_alpha)
        self.random_scale = float(random_scale)
        self.seed = int(seed)

        self.l1_reg = L1Regularizer(self.l1_lambda)
        self.l2_reg = L2Regularizer(self.l2_lambda)
        self.dropout = InvertedDropout(self.dropout_rate)

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.history: dict[str, list[float]] = {
            "train_objective_loss": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "epoch_time": [],
        }
        self.total_updates: int = 0
        self.training_time: float = 0.0
        self.stopped_epoch: int | None = None
        self.best_epoch: int | None = None

        self._init_parameters()

    # ------------------------------------------------------------------
    # Parameter initialization and cloning
    # ------------------------------------------------------------------
    def _init_parameters(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            if self.initialization == "random":
                w = rng.normal(0.0, self.random_scale, size=(fan_in, fan_out))
            elif self.initialization == "xavier":
                # Glorot/Xavier uniform initialization
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                w = rng.uniform(-limit, limit, size=(fan_in, fan_out))
            else:  # 'he'
                std = np.sqrt(2.0 / fan_in)
                w = rng.normal(0.0, std, size=(fan_in, fan_out))
            b = np.zeros((1, fan_out), dtype=np.float64)
            self.weights.append(w.astype(np.float64))
            self.biases.append(b)

    def get_parameters(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return deep copies of all weight matrices and bias vectors."""
        return [w.copy() for w in self.weights], [b.copy() for b in self.biases]

    def set_parameters(
        self,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
    ) -> None:
        """Overwrite network weights and biases with copies of provided arrays."""
        if len(weights) != len(self.weights) or len(biases) != len(self.biases):
            raise ValueError("Parameter list lengths do not match network architecture.")
        self.weights = [np.array(w, dtype=np.float64, copy=True) for w in weights]
        self.biases = [np.array(b, dtype=np.float64, copy=True) for b in biases]

    def parameter_count(self) -> int:
        return sum(int(w.size + b.size) for w, b in zip(self.weights, self.biases))

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------
    def _activate(self, z: np.ndarray) -> np.ndarray:
        if self.activation_name == "leaky_relu":
            return leaky_relu(z, alpha=self.leaky_alpha)
        return ACTIVATIONS[self.activation_name][0](z)

    def _activate_derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.activation_name == "leaky_relu":
            return leaky_relu_derivative(z, a=a, alpha=self.leaky_alpha)
        return ACTIVATIONS[self.activation_name][1](z, a=a)

    # ------------------------------------------------------------------
    # Forward propagation (matrix operations)
    # ------------------------------------------------------------------
    def forward(
        self,
        X: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
        fixed_dropout_masks: Sequence[np.ndarray | None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run full forward pass and return (probabilities, cache)."""
        X_arr = np.asarray(X, dtype=np.float64)
        a_list: list[np.ndarray] = [X_arr]
        z_list: list[np.ndarray] = []
        a_pre_drop_list: list[np.ndarray] = []
        mask_list: list[np.ndarray | None] = []

        num_layers = len(self.weights)
        a_curr = X_arr

        for i in range(num_layers):
            z = a_curr @ self.weights[i] + self.biases[i]
            z_list.append(z)
            if i < num_layers - 1:
                a_act = self._activate(z)
                a_pre_drop_list.append(a_act)
                fmask = fixed_dropout_masks[i] if fixed_dropout_masks is not None else None
                a_curr, mask = self.dropout.forward(a_act, training=training, rng=rng, fixed_mask=fmask)
                mask_list.append(mask)
                a_list.append(a_curr)
            else:
                probs = softmax(z)
                a_list.append(probs)

        cache = {
            "A": a_list,
            "Z": z_list,
            "A_pre_drop": a_pre_drop_list,
            "dropout_masks": mask_list,
        }
        return a_list[-1], cache

    # ------------------------------------------------------------------
    # Loss calculation (data loss + L1/L2 regularization)
    # ------------------------------------------------------------------
    def compute_loss(
        self,
        y_onehot: np.ndarray,
        probs: np.ndarray,
        include_regularization: bool = True,
        sample_weights: np.ndarray | None = None,
    ) -> float:
        m = y_onehot.shape[0]
        ce_loss = categorical_cross_entropy(y_onehot, probs, sample_weights=sample_weights)
        if not include_regularization:
            return ce_loss
        reg_loss = self.l1_reg.loss(self.weights, m) + self.l2_reg.loss(self.weights, m)
        return float(ce_loss + reg_loss)

    # ------------------------------------------------------------------
    # Manual Backpropagation
    # ------------------------------------------------------------------
    def backward(
        self,
        y_onehot: np.ndarray,
        cache: dict[str, Any],
        include_regularization: bool = True,
        sample_weights: np.ndarray | None = None,
        reg_samples: int | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Manually compute exact gradients dW and db for all layers.

        Parameters
        ----------
        reg_samples : int | None
            Denominator for L1/L2 regularization gradients. When training with
            mini-batches, pass ``n_train`` so that the batch-size-weighted average
            of mini-batch regularization gradients equals the full-batch
            regularization gradient in ``compute_loss()``. Biases are not
            regularized in either loss or gradients.
        """
        m = y_onehot.shape[0]
        reg_denominator = int(reg_samples) if reg_samples is not None else m
        if reg_denominator < 1:
            raise ValueError("reg_samples must be >= 1.")
        num_layers = len(self.weights)
        a_list = cache["A"]
        z_list = cache["Z"]
        a_pre_drop_list = cache["A_pre_drop"]
        mask_list = cache["dropout_masks"]

        d_weights: list[np.ndarray] = [np.empty_like(w) for w in self.weights]
        d_biases: list[np.ndarray] = [np.empty_like(b) for b in self.biases]

        # Output layer gradient for Softmax + Categorical Cross-Entropy:
        # dL/dZ_L = (P - Y) / m (or normalized by sum(sample_weights))
        probs = a_list[-1]
        if sample_weights is not None:
            w_col = sample_weights.reshape(-1, 1)
            denom = float(np.sum(sample_weights))
            dZ = ((probs - y_onehot) * w_col) / denom
        else:
            dZ = (probs - y_onehot) / float(m)

        for i in reversed(range(num_layers)):
            a_prev = a_list[i]
            dW = a_prev.T @ dZ
            db = np.sum(dZ, axis=0, keepdims=True)

            if include_regularization:
                dW = (
                    dW
                    + self.l1_reg.gradient(self.weights[i], reg_denominator)
                    + self.l2_reg.gradient(self.weights[i], reg_denominator)
                )

            d_weights[i] = dW
            d_biases[i] = db

            if i > 0:
                dA_prev = dZ @ self.weights[i].T
                dA_prev = self.dropout.backward(dA_prev, mask_list[i - 1])
                dZ = dA_prev * self._activate_derivative(z_list[i - 1], a_pre_drop_list[i - 1])

        return d_weights, d_biases

    # ------------------------------------------------------------------
    # Mini-batch generation & training loop
    # ------------------------------------------------------------------
    def _resolve_batch_size(self, n_samples: int, batch_size: int | None, optimizer: BaseOptimizer) -> int:
        if optimizer.default_batch_mode == "full":
            return n_samples
        if optimizer.default_batch_mode == "single":
            return 1
        if batch_size is None:
            return min(32, n_samples)
        return max(1, min(int(batch_size), n_samples))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        optimizer: BaseOptimizer | str = "adam",
        learning_rate: float = 0.001,
        epochs: int = 100,
        batch_size: int | None = 32,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        early_stopping: EarlyStopping | None = None,
        shuffle: bool = True,
        class_weight: np.ndarray | dict[int, float] | None = None,
        seed: int | None = None,
        verbose: bool = False,
        log_every: int = 10,
        **optimizer_kwargs: Any,
    ) -> dict[str, list[float]]:
        """Train the scratch DNN using the specified scratch optimizer."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y_tr_oh = one_hot_encode(y_tr, self.output_dim)
        n_train = X_tr.shape[0]

        sample_w_tr: np.ndarray | None = None
        if class_weight is not None:
            if isinstance(class_weight, dict):
                sample_w_tr = np.array([class_weight[int(c)] for c in y_tr], dtype=np.float64)
            else:
                cw = np.asarray(class_weight, dtype=np.float64)
                sample_w_tr = cw[y_tr]

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_v = np.asarray(X_val, dtype=np.float64)
            y_v = np.asarray(y_val, dtype=np.int64).reshape(-1)
            y_v_oh = one_hot_encode(y_v, self.output_dim)

        if isinstance(optimizer, str):
            opt = create_optimizer(optimizer, learning_rate=learning_rate, **optimizer_kwargs)
        else:
            opt = optimizer
            opt.reset_state()

        eff_batch = self._resolve_batch_size(n_train, batch_size, opt)
        rng = np.random.default_rng(self.seed if seed is None else seed)

        self.history = {
            "train_objective_loss": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "epoch_time": [],
        }
        self.stopped_epoch = None
        self.best_epoch = None

        t_start_total = time.perf_counter()

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            indices = rng.permutation(n_train) if shuffle else np.arange(n_train)

            for start in range(0, n_train, eff_batch):
                batch_idx = indices[start : start + eff_batch]
                X_b = X_tr[batch_idx]
                y_b = y_tr_oh[batch_idx]
                sw_b = sample_w_tr[batch_idx] if sample_w_tr is not None else None

                _, cache = self.forward(X_b, training=True, rng=rng)
                dW, db = self.backward(
                    y_b,
                    cache,
                    include_regularization=True,
                    sample_weights=sw_b,
                    reg_samples=n_train,
                )
                opt.update(self.weights, self.biases, dW, db)

            # Evaluate end-of-epoch metrics without dropout:
            # 1) Optimization objective (class-weighted CE + L1/L2 regularization)
            # 2) Comparable train diagnostic CE (unweighted, no regularization)
            # 3) Comparable val diagnostic CE (unweighted, no regularization)
            tr_probs, _ = self.forward(X_tr, training=False)
            tr_obj_loss = self.compute_loss(
                y_tr_oh, tr_probs, include_regularization=True, sample_weights=sample_w_tr
            )
            tr_data_loss = self.compute_loss(
                y_tr_oh, tr_probs, include_regularization=False, sample_weights=None
            )
            tr_acc = float(np.mean(np.argmax(tr_probs, axis=1) == y_tr))

            self.history["train_objective_loss"].append(tr_obj_loss)
            self.history["train_loss"].append(tr_data_loss)
            self.history["train_acc"].append(tr_acc)

            if has_val:
                v_probs, _ = self.forward(X_v, training=False)
                v_loss = self.compute_loss(
                    y_v_oh, v_probs, include_regularization=False, sample_weights=None
                )
                v_acc = float(np.mean(np.argmax(v_probs, axis=1) == y_v))
                self.history["val_loss"].append(v_loss)
                self.history["val_acc"].append(v_acc)

                if early_stopping is not None:
                    score = v_loss if early_stopping.mode == "min" else v_acc
                    should_stop = early_stopping.step(epoch, score, self.weights, self.biases)
                    if should_stop:
                        self.stopped_epoch = epoch
                        self.history["epoch_time"].append(time.perf_counter() - t_ep)
                        if verbose:
                            print(
                                f"  [EarlyStop] epoch={epoch} val_loss={v_loss:.4f} "
                                f"best_epoch={early_stopping.state.best_epoch}"
                            )
                        break

            self.history["epoch_time"].append(time.perf_counter() - t_ep)
            if verbose and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
                msg = (
                    f"  Epoch {epoch:3d}/{epochs} | obj_loss={tr_obj_loss:.4f} "
                    f"tr_ce={tr_data_loss:.4f} tr_acc={tr_acc:.4f}"
                )
                if has_val:
                    msg += f" | val_ce={self.history['val_loss'][-1]:.4f} val_acc={self.history['val_acc'][-1]:.4f}"
                print(msg)

        if early_stopping is not None and early_stopping.restore_best(self.weights, self.biases):
            self.best_epoch = early_stopping.state.best_epoch

        self.total_updates = opt.num_updates
        self.training_time = time.perf_counter() - t_start_total
        return self.history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(X, training=False)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    # ------------------------------------------------------------------
    # Numerical Gradient Checking (finite central differences)
    # ------------------------------------------------------------------
    def gradient_check(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float = 1e-6,
        tolerance: float = 1e-5,
        include_regularization: bool = True,
        max_params_per_tensor: int | None = None,
        seed: int = 123,
    ) -> dict[str, Any]:
        """Verify analytical backpropagation gradients against central finite differences.

        For each scalar parameter p:
            grad_num = (L(p + eps) - L(p - eps)) / (2 * eps)
        Reports relative error:
            ||g_ana - g_num||_2 / (||g_ana||_2 + ||g_num||_2 + 1e-12)
        """
        X_arr = np.asarray(X, dtype=np.float64)
        y_oh = one_hot_encode(np.asarray(y, dtype=np.int64), self.output_dim)
        rng = np.random.default_rng(seed)

        # Fix dropout masks if dropout is active so objective is deterministic
        fixed_masks: list[np.ndarray | None] | None = None
        if self.dropout_rate > 0.0:
            _, tmp_cache = self.forward(X_arr, training=True, rng=rng)
            fixed_masks = tmp_cache["dropout_masks"]

        probs, cache = self.forward(X_arr, training=True, fixed_dropout_masks=fixed_masks)
        dW_ana, db_ana = self.backward(y_oh, cache, include_regularization=include_regularization)

        # Flatten selected coordinates for checking
        ana_vals: list[float] = []
        num_vals: list[float] = []
        per_layer_errors: list[dict[str, Any]] = []

        orig_w, orig_b = self.get_parameters()
        chk_rng = np.random.default_rng(seed + 1)

        def eval_loss() -> float:
            p, _ = self.forward(X_arr, training=True, fixed_dropout_masks=fixed_masks)
            return self.compute_loss(y_oh, p, include_regularization=include_regularization)

        for layer_idx in range(len(self.weights)):
            for kind, param_list, grad_list in (
                ("W", self.weights, dW_ana),
                ("b", self.biases, db_ana),
            ):
                arr = param_list[layer_idx]
                g_arr = grad_list[layer_idx]
                flat_indices = np.arange(arr.size)
                if max_params_per_tensor is not None and arr.size > max_params_per_tensor:
                    flat_indices = chk_rng.choice(flat_indices, size=max_params_per_tensor, replace=False)

                layer_ana = []
                layer_num = []
                for fidx in flat_indices:
                    coord = np.unravel_index(fidx, arr.shape)
                    orig_val = float(arr[coord])

                    arr[coord] = orig_val + epsilon
                    loss_plus = eval_loss()

                    arr[coord] = orig_val - epsilon
                    loss_minus = eval_loss()

                    arr[coord] = orig_val
                    g_num = (loss_plus - loss_minus) / (2.0 * epsilon)
                    g_a = float(g_arr[coord])
                    layer_ana.append(g_a)
                    layer_num.append(g_num)
                    ana_vals.append(g_a)
                    num_vals.append(g_num)

                la = np.asarray(layer_ana, dtype=np.float64)
                ln = np.asarray(layer_num, dtype=np.float64)
                rel = float(np.linalg.norm(la - ln) / (np.linalg.norm(la) + np.linalg.norm(ln) + 1e-12))
                max_abs = float(np.max(np.abs(la - ln))) if la.size else 0.0
                per_layer_errors.append(
                    {
                        "param": f"{kind}{layer_idx + 1}",
                        "checked": int(la.size),
                        "relative_error": rel,
                        "max_abs_error": max_abs,
                    }
                )

        # Guarantee original parameters untouched
        self.set_parameters(orig_w, orig_b)

        a_vec = np.asarray(ana_vals, dtype=np.float64)
        n_vec = np.asarray(num_vals, dtype=np.float64)
        global_rel_error = float(
            np.linalg.norm(a_vec - n_vec) / (np.linalg.norm(a_vec) + np.linalg.norm(n_vec) + 1e-12)
        )
        max_abs_error = float(np.max(np.abs(a_vec - n_vec))) if a_vec.size else 0.0

        return {
            "passed": bool(global_rel_error < tolerance),
            "tolerance": float(tolerance),
            "epsilon": float(epsilon),
            "relative_error": global_rel_error,
            "max_abs_error": max_abs_error,
            "params_checked": int(a_vec.size),
            "per_layer": per_layer_errors,
            "activation": self.activation_name,
            "architecture": self.layer_sizes,
            "l1_lambda": self.l1_lambda,
            "l2_lambda": self.l2_lambda,
            "dropout_rate": self.dropout_rate,
        }

    # ------------------------------------------------------------------
    # Pure NumPy serialization
    # ------------------------------------------------------------------
    def get_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_layers": self.hidden_layers,
            "output_dim": self.output_dim,
            "activation": self.activation_name,
            "initialization": self.initialization,
            "dropout_rate": self.dropout_rate,
            "l1_lambda": self.l1_lambda,
            "l2_lambda": self.l2_lambda,
            "leaky_alpha": self.leaky_alpha,
            "random_scale": self.random_scale,
            "seed": self.seed,
            "total_updates": self.total_updates,
            "training_time": self.training_time,
            "stopped_epoch": self.stopped_epoch,
            "best_epoch": self.best_epoch,
        }

    def save(self, prefix_path: str | Path) -> tuple[Path, Path]:
        """Save parameters to .npz and config/history to .json."""
        prefix = Path(prefix_path)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        weights_path = prefix.with_suffix(".npz")
        meta_path = prefix.with_suffix(".json")

        arrays: dict[str, np.ndarray] = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{i}"] = w
            arrays[f"b{i}"] = b
        np.savez_compressed(weights_path, **arrays)

        meta = {"config": self.get_config(), "history": self.history}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return weights_path, meta_path

    @classmethod
    def load(cls, prefix_path: str | Path) -> "ScratchDNN":
        """Load a ScratchDNN saved via .save()."""
        prefix = Path(prefix_path)
        meta = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        cfg = meta["config"]
        model = cls(
            input_dim=cfg["input_dim"],
            hidden_layers=cfg["hidden_layers"],
            output_dim=cfg["output_dim"],
            activation=cfg["activation"],
            initialization=cfg["initialization"],
            dropout_rate=cfg["dropout_rate"],
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            leaky_alpha=cfg["leaky_alpha"],
            random_scale=cfg["random_scale"],
            seed=cfg["seed"],
        )
        data = np.load(prefix.with_suffix(".npz"))
        n_layers = len(model.layer_sizes) - 1
        model.weights = [data[f"W{i}"].astype(np.float64) for i in range(n_layers)]
        model.biases = [data[f"b{i}"].astype(np.float64) for i in range(n_layers)]
        model.history = meta.get("history", {})
        model.total_updates = int(cfg.get("total_updates", 0))
        model.training_time = float(cfg.get("training_time", 0.0))
        model.stopped_epoch = cfg.get("stopped_epoch")
        model.best_epoch = cfg.get("best_epoch")
        return model
