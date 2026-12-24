"""Six optimization algorithms implemented completely from scratch using NumPy.

Every optimizer operates directly on the Deep Neural Network's NumPy weight
matrices and bias vectors and maintains its own state and update counter.

Implemented optimizers:
1. Batch Gradient Descent        ('batch_gd')
2. Stochastic Gradient Descent   ('sgd')
3. Mini-Batch Gradient Descent   ('minibatch_gd')
4. Gradient Descent w/ Momentum  ('momentum')
5. RMSProp                       ('rmsprop')
6. Adam                          ('adam')
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseOptimizer(ABC):
    """Abstract base class for scratch NumPy optimizers."""

    name: str = "base"
    default_batch_mode: str = "minibatch"  # 'full', 'single', or 'minibatch'

    def __init__(self, learning_rate: float = 0.01) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        self.learning_rate = float(learning_rate)
        self.num_updates: int = 0
        self._initialized: bool = False

    def reset_state(self) -> None:
        self.num_updates = 0
        self._initialized = False

    @abstractmethod
    def _init_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        ...

    @abstractmethod
    def update(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        d_weights: list[np.ndarray],
        d_biases: list[np.ndarray],
    ) -> None:
        """Apply one parameter update step in-place."""
        ...

    def get_config(self) -> dict[str, Any]:
        return {"optimizer": self.name, "learning_rate": self.learning_rate}


class BatchGradientDescent(BaseOptimizer):
    """Batch Gradient Descent (full-dataset gradient step per epoch).

    Update rule:
        theta_{t} = theta_{t-1} - eta * g_t
    """

    name = "batch_gd"
    default_batch_mode = "full"

    def _init_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        self._initialized = True

    def update(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        d_weights: list[np.ndarray],
        d_biases: list[np.ndarray],
    ) -> None:
        if not self._initialized:
            self._init_state(weights, biases)
        lr = self.learning_rate
        for i in range(len(weights)):
            weights[i] -= lr * d_weights[i]
            biases[i] -= lr * d_biases[i]
        self.num_updates += 1


class StochasticGradientDescent(BaseOptimizer):
    """Stochastic Gradient Descent (single-sample gradient step).

    Update rule:
        theta_{t} = theta_{t-1} - eta * g_t   (computed on 1 sample)
    """

    name = "sgd"
    default_batch_mode = "single"

    def _init_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        self._initialized = True

    def update(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        d_weights: list[np.ndarray],
        d_biases: list[np.ndarray],
    ) -> None:
        if not self._initialized:
            self._init_state(weights, biases)
        lr = self.learning_rate
        for i in range(len(weights)):
            weights[i] -= lr * d_weights[i]
            biases[i] -= lr * d_biases[i]
        self.num_updates += 1


class MiniBatchGradientDescent(BaseOptimizer):
    """Mini-Batch Gradient Descent.

    Update rule:
        theta_{t} = theta_{t-1} - eta * g_t   (computed on a mini-batch of size B)
    """

    name = "minibatch_gd"
    default_batch_mode = "minibatch"

    def _init_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        self._initialized = True

    def update(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        d_weights: list[np.ndarray],
        d_biases: list[np.ndarray],
    ) -> None:
        if not self._initialized:
            self._init_state(weights, biases)
        lr = self.learning_rate
        for i in range(len(weights)):
            weights[i] -= lr * d_weights[i]
            biases[i] -= lr * d_biases[i]
        self.num_updates += 1


class MomentumOptimizer(BaseOptimizer):
    """Gradient Descent with Classical (Polyak) Momentum.

    Update rules:
        v_t     = beta * v_{t-1} + g_t
        theta_t = theta_{t-1} - eta * v_t
    """

    name = "momentum"
    default_batch_mode = "minibatch"

    def __init__(self, learning_rate: float = 0.01, beta: float = 0.9) -> None:
        super().__init__(learning_rate)
        if not (0.0 <= beta < 1.0):
            raise ValueError("Momentum beta must be in [0.0, 1.0).")
        self.beta = float(beta)
        self.v_w: list[np.ndarray] = []
        self.v_b: list[np.ndarray] = []

    def reset_state(self) -> None:
        super().reset_state()
        self.v_w = []
        self.v_b = []

    def _init_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        self.v_w = [np.zeros_like(w) for w in weights]
        self.v_b = [np.zeros_like(b) for b in biases]
        self._initialized = True

    def update(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        d_weights: list[np.ndarray],
        d_biases: list[np.ndarray],
    ) -> None:
        if not self._initialized:
            self._init_state(weights, biases)
        lr = self.learning_rate
        beta = self.beta
        for i in range(len(weights)):
            self.v_w[i] = beta * self.v_w[i] + d_weights[i]
            self.v_b[i] = beta * self.v_b[i] + d_biases[i]
            weights[i] -= lr * self.v_w[i]
            biases[i] -= lr * self.v_b[i]
        self.num_updates += 1

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["beta"] = self.beta
        return cfg


class RMSPropOptimizer(BaseOptimizer):
    """RMSProp adaptive learning rate optimizer.

    Update rules:
        s_t     = beta * s_{t-1} + (1 - beta) * (g_t ** 2)
        theta_t = theta_{t-1} - eta * g_t / (sqrt(s_t) + eps)
    """

    name = "rmsprop"
    default_batch_mode = "minibatch"

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta: float = 0.9,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate)
        if not (0.0 <= beta < 1.0):
            raise ValueError("RMSProp beta must be in [0.0, 1.0).")
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.s_w: list[np.ndarray] = []
        self.s_b: list[np.ndarray] = []

    def reset_state(self) -> None:
        super().reset_state()
        self.s_w = []
        self.s_b = []

    def _init_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        self.s_w = [np.zeros_like(w) for w in weights]
        self.s_b = [np.zeros_like(b) for b in biases]
        self._initialized = True

    def update(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        d_weights: list[np.ndarray],
        d_biases: list[np.ndarray],
    ) -> None:
        if not self._initialized:
            self._init_state(weights, biases)
        lr = self.learning_rate
        beta = self.beta
        eps = self.epsilon
        one_minus_beta = 1.0 - beta
        for i in range(len(weights)):
            self.s_w[i] = beta * self.s_w[i] + one_minus_beta * (d_weights[i] ** 2)
            self.s_b[i] = beta * self.s_b[i] + one_minus_beta * (d_biases[i] ** 2)
            weights[i] -= lr * d_weights[i] / (np.sqrt(self.s_w[i]) + eps)
            biases[i] -= lr * d_biases[i] / (np.sqrt(self.s_b[i]) + eps)
        self.num_updates += 1

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["beta"] = self.beta
        cfg["epsilon"] = self.epsilon
        return cfg


class AdamOptimizer(BaseOptimizer):
    """Adam (Adaptive Moment Estimation) optimizer with bias correction.

    Update rules (at step t >= 1):
        m_t     = beta1 * m_{t-1} + (1 - beta1) * g_t
        v_t     = beta2 * v_{t-1} + (1 - beta2) * (g_t ** 2)
        m_hat   = m_t / (1 - beta1 ** t)
        v_hat   = v_t / (1 - beta2 ** t)
        theta_t = theta_{t-1} - eta * m_hat / (sqrt(v_hat) + eps)
    """

    name = "adam"
    default_batch_mode = "minibatch"

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate)
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ValueError("Adam beta1 and beta2 must be in [0.0, 1.0).")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.m_w: list[np.ndarray] = []
        self.m_b: list[np.ndarray] = []
        self.v_w: list[np.ndarray] = []
        self.v_b: list[np.ndarray] = []

    def reset_state(self) -> None:
        super().reset_state()
        self.m_w = []
        self.m_b = []
        self.v_w = []
        self.v_b = []

    def _init_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        self.m_w = [np.zeros_like(w) for w in weights]
        self.m_b = [np.zeros_like(b) for b in biases]
        self.v_w = [np.zeros_like(w) for w in weights]
        self.v_b = [np.zeros_like(b) for b in biases]
        self._initialized = True

    def update(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        d_weights: list[np.ndarray],
        d_biases: list[np.ndarray],
    ) -> None:
        if not self._initialized:
            self._init_state(weights, biases)
        self.num_updates += 1
        t = self.num_updates
        lr = self.learning_rate
        b1, b2, eps = self.beta1, self.beta2, self.epsilon
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)
        one_minus_b1 = 1.0 - b1
        one_minus_b2 = 1.0 - b2

        for i in range(len(weights)):
            self.m_w[i] = b1 * self.m_w[i] + one_minus_b1 * d_weights[i]
            self.m_b[i] = b1 * self.m_b[i] + one_minus_b1 * d_biases[i]
            self.v_w[i] = b2 * self.v_w[i] + one_minus_b2 * (d_weights[i] ** 2)
            self.v_b[i] = b2 * self.v_b[i] + one_minus_b2 * (d_biases[i] ** 2)

            m_w_hat = self.m_w[i] / bc1
            m_b_hat = self.m_b[i] / bc1
            v_w_hat = self.v_w[i] / bc2
            v_b_hat = self.v_b[i] / bc2

            weights[i] -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            biases[i] -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"beta1": self.beta1, "beta2": self.beta2, "epsilon": self.epsilon})
        return cfg


OPTIMIZER_REGISTRY = {
    "batch_gd": BatchGradientDescent,
    "sgd": StochasticGradientDescent,
    "minibatch_gd": MiniBatchGradientDescent,
    "momentum": MomentumOptimizer,
    "rmsprop": RMSPropOptimizer,
    "adam": AdamOptimizer,
}


def create_optimizer(name: str, learning_rate: float = 0.01, **kwargs: Any) -> BaseOptimizer:
    """Instantiate one of the six scratch optimizers by name."""
    key = name.lower().strip()
    if key not in OPTIMIZER_REGISTRY:
        raise ValueError(f"Unknown optimizer '{name}'. Available: {list(OPTIMIZER_REGISTRY)}")
    cls = OPTIMIZER_REGISTRY[key]
    return cls(learning_rate=learning_rate, **kwargs)
