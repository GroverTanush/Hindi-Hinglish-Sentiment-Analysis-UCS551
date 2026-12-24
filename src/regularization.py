"""Scratch NumPy regularization techniques for the Deep Neural Network.

Implements:
- L1 Regularization (Lasso penalty on weights)
- L2 Regularization (Ridge / weight decay penalty on weights)
- Inverted Dropout (active only during training)
- Early Stopping (monitors validation metric and restores best weights)

All implementations use only NumPy and Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


class L1Regularizer:
    """L1 (Lasso) weight regularization penalty and subgradient.

    Loss contribution:  (lambda_l1 / m) * sum(|W|)
    Grad contribution:  (lambda_l1 / m) * sign(W)
    """

    def __init__(self, lambda_l1: float = 0.0) -> None:
        if lambda_l1 < 0:
            raise ValueError("lambda_l1 must be non-negative.")
        self.lambda_l1 = float(lambda_l1)

    def loss(self, weights: Sequence[np.ndarray], m: int) -> float:
        if self.lambda_l1 == 0.0:
            return 0.0
        total = sum(float(np.sum(np.abs(w))) for w in weights)
        return (self.lambda_l1 / max(m, 1)) * total

    def gradient(self, w: np.ndarray, m: int) -> np.ndarray:
        if self.lambda_l1 == 0.0:
            return np.zeros_like(w)
        return (self.lambda_l1 / max(m, 1)) * np.sign(w)


class L2Regularizer:
    """L2 (Ridge) weight regularization penalty and gradient.

    Loss contribution:  (lambda_l2 / (2 * m)) * sum(W^2)
    Grad contribution:  (lambda_l2 / m) * W
    """

    def __init__(self, lambda_l2: float = 0.0) -> None:
        if lambda_l2 < 0:
            raise ValueError("lambda_l2 must be non-negative.")
        self.lambda_l2 = float(lambda_l2)

    def loss(self, weights: Sequence[np.ndarray], m: int) -> float:
        if self.lambda_l2 == 0.0:
            return 0.0
        total = sum(float(np.sum(w * w)) for w in weights)
        return (self.lambda_l2 / (2.0 * max(m, 1))) * total

    def gradient(self, w: np.ndarray, m: int) -> np.ndarray:
        if self.lambda_l2 == 0.0:
            return np.zeros_like(w)
        return (self.lambda_l2 / max(m, 1)) * w


class InvertedDropout:
    """Inverted dropout layer operating on activation matrices.

    During training with drop probability p (keep_prob = 1 - p):
        mask = (U >= p) / (1 - p)
        A_out = A * mask
    During inference (training=False):
        A_out = A  (identity, no scaling needed thanks to inverted scaling)
    """

    def __init__(self, drop_rate: float = 0.0) -> None:
        if not (0.0 <= drop_rate < 1.0):
            raise ValueError("drop_rate must be in [0.0, 1.0).")
        self.drop_rate = float(drop_rate)
        self.keep_prob = 1.0 - self.drop_rate

    def forward(
        self,
        a: np.ndarray,
        training: bool = True,
        rng: np.random.Generator | None = None,
        fixed_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if not training or self.drop_rate == 0.0:
            return a, None
        if fixed_mask is not None:
            mask = fixed_mask
        else:
            rand_vals = rng.random(a.shape) if rng is not None else np.random.random(a.shape)
            mask = (rand_vals >= self.drop_rate).astype(a.dtype) / self.keep_prob
        return a * mask, mask

    @staticmethod
    def backward(da: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        if mask is None:
            return da
        return da * mask


@dataclass
class EarlyStoppingState:
    best_score: float
    best_epoch: int
    wait: int
    stopped_epoch: int | None
    best_weights: list[np.ndarray] | None
    best_biases: list[np.ndarray] | None


class EarlyStopping:
    """Monitors a validation metric and stops training when it stops improving.

    Restores the best saved NumPy weights and biases when triggered or at end.
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 1e-4,
        mode: str = "min",
    ) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1.")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'.")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        init_score = float("inf") if mode == "min" else float("-inf")
        self.state = EarlyStoppingState(
            best_score=init_score,
            best_epoch=-1,
            wait=0,
            stopped_epoch=None,
            best_weights=None,
            best_biases=None,
        )

    def _is_improvement(self, score: float) -> bool:
        if self.mode == "min":
            return score < (self.state.best_score - self.min_delta)
        return score > (self.state.best_score + self.min_delta)

    def step(
        self,
        epoch: int,
        score: float,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
    ) -> bool:
        """Record epoch validation score. Returns True if training should stop."""
        if self._is_improvement(score):
            self.state.best_score = float(score)
            self.state.best_epoch = int(epoch)
            self.state.wait = 0
            self.state.best_weights = [w.copy() for w in weights]
            self.state.best_biases = [b.copy() for b in biases]
            return False

        self.state.wait += 1
        if self.state.wait >= self.patience:
            self.state.stopped_epoch = int(epoch)
            return True
        return False

    def restore_best(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
    ) -> bool:
        """Copy best stored parameters back in-place. Returns True if restored."""
        if self.state.best_weights is None or self.state.best_biases is None:
            return False
        for i in range(len(weights)):
            weights[i][:] = self.state.best_weights[i]
            biases[i][:] = self.state.best_biases[i]
        return True
