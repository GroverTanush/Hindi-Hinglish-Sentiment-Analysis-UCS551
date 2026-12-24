# Deep Neural Network — Pure NumPy Scratch Implementation Verification

**UCS551 Mini Project — Post-Audit Remediated Verification**  
**Files:** `src/neural_network.py`, `src/optimizers.py`, `src/regularization.py`  
**Automated Test Suite:** `tests/test_all.py` (**31/31 PASSED**)

## 1. Zero Deep-Learning Framework Proof

`tests/test_all.py::test_scratch_modules_pure_numpy` parses all import lines in `src/neural_network.py`, `src/optimizers.py`, and `src/regularization.py` and confirms zero imports from TensorFlow, Keras, PyTorch, JAX, Scikit-learn, or any automatic differentiation library.

## 2. Regularization Gradient Scaling Fix (Phase 1A)

Earlier code divided L1/L2 gradients by the mini-batch size `m` inside `backward()`, whereas `compute_loss()` normalized the regularization penalty by full training-set size `n_train`.

**Corrected behavior:**
- `backward(..., reg_samples=None)` uses `reg_denominator = reg_samples if reg_samples is not None else m` for both L1 and L2 weight gradients.
- `fit()` passes `reg_samples=n_train` to every mini-batch `backward()` call.
- Biases remain unregularized in both `compute_loss()` and `backward()`.
- Verified by `test_minibatch_weighted_gradient_equals_full_batch` across `(L1, L2) in [(0,0), (0.3,0), (0,0.7), (0.2,0.5)]` with uneven mini-batch sizes `[4, 4, 2]`: weighted-average mini-batch gradients match full-batch gradients within `1e-10`.

## 3. Comparable Loss Monitoring (Phase 1D)

At the end of each epoch (dropout disabled), `ScratchDNN.fit()` records three distinct series:
1. `train_objective_loss`: class-weighted CE + L1/L2 regularization (optimization objective).
2. `train_loss`: **unweighted data-only categorical cross-entropy** (no regularization).
3. `val_loss`: **unweighted data-only categorical cross-entropy** (no regularization).

Overfitting plots strictly compare `train_loss` vs. `val_loss`. Verified by `test_comparable_train_and_val_loss_history`.

## 4. Finite-Difference Gradient Check Results

Logged in `results/metrics/gradient_check_results.json` (`epsilon=1e-6`, `tolerance=1e-5`):

| Configuration | Relative Error | Max Abs Error | Status |
|---|---:|---:|:---:|
| Sigmoid + L2(0.05) | `1.62e-09` | `2.23e-10` | **PASS** |
| Tanh + L2(0.05) | `7.79e-10` | `2.35e-10` | **PASS** |
| ReLU + L2(0.05) | `6.08e-10` | `2.54e-10` | **PASS** |
| Leaky ReLU + L2(0.05) | `6.49e-10` | `2.07e-10` | **PASS** |
| Tanh + L1(0.02) + L2(0.05) + Dropout(0.25) | `3.65e-10` | `3.00e-10` | **PASS** |

## 5. Six Optimizers & Four Regularizers

- **Optimizers (`src/optimizers.py`):** Batch GD, SGD, Mini-Batch GD, Momentum (`beta=0.9`), RMSProp (`beta=0.9, eps=1e-8`), Adam (`beta1=0.9, beta2=0.999, eps=1e-8` with bias correction — exact step-1 check passes in `test_adam_bias_correction_exact`).
- **Controlled comparison policy:** Identical `[250, 64, 32, 3]` architecture, independent deep copies of identical initial weights, fixed `lr=0.001` for all six optimizers (no per-optimizer LR tuning), unequal update budgets explicitly disclosed, best optimizer selected via **validation Macro F1**.
- **Regularizers (`src/regularization.py`):** L1, L2, Inverted Dropout (training only), and Early Stopping (restores best weights).
