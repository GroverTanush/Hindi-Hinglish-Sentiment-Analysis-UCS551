# Deep Neural Network — Pure NumPy Scratch Implementation Verification

**UCS551: Conversational AI: Accelerated Data Science**  
**Module Files Verified:** `src/neural_network.py`, `src/optimizers.py`, `src/regularization.py`  
**Automated Compliance Test:** `tests/test_all.py::test_scratch_modules_pure_numpy` (**PASSED**)

---

## 1. Zero Deep-Learning Framework Proof

An automated import-line audit (`tests/test_all.py::test_scratch_modules_pure_numpy`) confirms that `src/neural_network.py`, `src/optimizers.py`, and `src/regularization.py` contain **zero imports** from:
- TensorFlow / Keras
- PyTorch
- JAX
- Scikit-learn (`MLPClassifier` or any sklearn helper)
- Any automatic differentiation library

Every forward pass, backward pass, loss computation, optimizer state update, regularization term, dropout mask, and early-stopping checkpoint uses **pure NumPy arrays** and Python standard library primitives. Model serialization uses pure NumPy `.npz` archives plus plain JSON metadata.

---

## 2. Architecture & Configurable Layer Design

`ScratchDNN` builds any depth/width configuration via `layer_sizes = [input_dim, h_1, ..., h_k, 3]`:
- For the YouTube Hinglish benchmark: `input_dim = 250` (TruncatedSVD + StandardScaler fitted on training data only), `output_dim = 3` (`Negative=0`, `Neutral=1`, `Positive=2`).
- Controlled six-optimizer architecture: `[250, 64, 32, 3]` (**18,243 trainable parameters**).
- Regularization ablation architecture: `[250, 128, 64, 3]` (**40,579 trainable parameters**).
- Random Search tuned architecture: `[250, 16, 3]` (**4,067 trainable parameters**).
- Combined Hindi+Hinglish demo architecture: `[250, 128, 64, 3]` (**40,579 trainable parameters**).

---

## 3. Mathematical Equations Implemented

### A. Weight Initialization
- **Random:** $W^{[l]} \sim \mathcal{N}(0, 0.05^2)$, $b^{[l]} = 0$
- **Xavier (Glorot Uniform):** $W^{[l]} \sim \mathcal{U}\!\left(-\sqrt{\frac{6}{n_{l-1}+n_l}},\, \sqrt{\frac{6}{n_{l-1}+n_l}}\right)$
- **He (Kaiming Normal):** $W^{[l]} \sim \mathcal{N}\!\left(0, \sqrt{\frac{2}{n_{l-1}}}\right)$

### B. Hidden Activation Functions & Derivatives
- **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-\text{clip}(z, -500, 500)}}$, $\quad \sigma'(z) = \sigma(z)(1 - \sigma(z))$
- **Tanh:** $\tanh(z)$, $\quad \tanh'(z) = 1 - \tanh^2(z)$
- **ReLU:** $\text{ReLU}(z) = \max(0, z)$, $\quad \text{ReLU}'(z) = \mathbb{1}[z > 0]$
- **Leaky ReLU ($\alpha=0.01$):** $\text{LReLU}(z) = z$ if $z > 0$ else $\alpha z$, $\quad \text{LReLU}'(z) = 1$ if $z > 0$ else $\alpha$

### C. Numerically Stable Softmax & Categorical Cross-Entropy
$$
\hat{y}_{ik} = \frac{\exp(z_{ik} - \max_j z_{ij})}{\sum_{c=1}^{3} \exp(z_{ic} - \max_j z_{ij})}
$$
$$
\mathcal{L}(\theta) = -\frac{1}{m}\sum_{i=1}^{m}\sum_{k=1}^{3} y_{ik}\log\bigl(\text{clip}(\hat{y}_{ik}, 10^{-12}, 1-10^{-12})\bigr)
+ \frac{\lambda_1}{m}\sum_{l}\|W^{[l]}\|_1 + \frac{\lambda_2}{2m}\sum_{l}\|W^{[l]}\|_F^2
$$

### D. Manual Backpropagation
- **Output layer ($L$):** $\delta^{[L]} = \frac{1}{m}(\hat{Y} - Y)$
- **Parameter gradients (each layer $l$):**
  $$dW^{[l]} = (A^{[l-1]})^T \delta^{[l]} + \frac{\lambda_1}{m}\text{sign}(W^{[l]}) + \frac{\lambda_2}{m}W^{[l]}, \qquad db^{[l]} = \sum_{i=1}^{m} \delta^{[l]}_i$$
- **Hidden layer propagation ($l < L$):**
  $$dA^{[l]} = \delta^{[l+1]} (W^{[l+1]})^T, \qquad \text{apply dropout mask } M^{[l]} \text{ if training}, \qquad \delta^{[l]} = dA^{[l]} \odot f'(Z^{[l]})$$

### E. Six Optimizers Implemented (`src/optimizers.py`)
1. **Batch Gradient Descent:** full-batch gradient ($B = N_{\text{train}}$), $\theta_t = \theta_{t-1} - \eta g_t$.
2. **Stochastic Gradient Descent:** single-sample gradient ($B = 1$), $\theta_t = \theta_{t-1} - \eta g_t$.
3. **Mini-Batch Gradient Descent:** batch size $B=32$, $\theta_t = \theta_{t-1} - \eta g_t$.
4. **Momentum (Polyak):** $v_t = \beta v_{t-1} + g_t$, $\quad \theta_t = \theta_{t-1} - \eta v_t$ ($\beta=0.9$).
5. **RMSProp:** $s_t = \beta s_{t-1} + (1-\beta)g_t^2$, $\quad \theta_t = \theta_{t-1} - \frac{\eta g_t}{\sqrt{s_t} + \epsilon}$ ($\beta=0.9, \epsilon=10^{-8}$).
6. **Adam (with bias correction):**
   $$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$
   $$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \quad \theta_t = \theta_{t-1} - \frac{\eta \hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$$

### F. Four Regularization Methods (`src/regularization.py`)
- **L1 regularization:** adds $(\lambda_1/m)\sum|W|$ to loss and $(\lambda_1/m)\,\text{sign}(W)$ to $dW$.
- **L2 regularization:** adds $(\lambda_2/2m)\sum W^2$ to loss and $(\lambda_2/m)W$ to $dW$.
- **Inverted dropout:** $M = \mathbb{1}[U \ge p]/(1-p)$ applied only during `training=True`; identity at evaluation/inference.
- **Early stopping:** monitors validation loss with `patience`, saves deep copies of NumPy weights/biases at best epoch, and restores best weights automatically.

---

## 4. Finite-Difference Gradient Check Results

Verified on real `float64` weights using central differences $\frac{\mathcal{L}(\theta+\epsilon)-\mathcal{L}(\theta-\epsilon)}{2\epsilon}$ with $\epsilon = 10^{-6}$ and tolerance $10^{-5}$ (logged in `results/metrics/gradient_check_results.json`):

| Configuration | Architecture | Params Checked | Relative Error | Max Abs Error | Status |
|---|---|---:|---:|---:|:---:|
| Sigmoid + L2(0.05) | `[5, 6, 4, 3]` | 79 | `1.62e-09` | `2.23e-10` | **PASS** |
| Tanh + L2(0.05) | `[5, 6, 4, 3]` | 79 | `7.79e-10` | `2.35e-10` | **PASS** |
| ReLU + L2(0.05) | `[5, 6, 4, 3]` | 79 | `6.08e-10` | `2.54e-10` | **PASS** |
| Leaky ReLU + L2(0.05) | `[5, 6, 4, 3]` | 79 | `6.49e-10` | `2.07e-10` | **PASS** |
| Tanh + L1(0.02) + L2(0.05) + Dropout(0.25) | `[5, 6, 4, 3]` | 79 | `3.65e-10` | `3.00e-10` | **PASS** |

All 22 automated pytest tests (`tests/test_all.py`) passed in 6.89s, including exact Adam bias-correction verification at step $t=1$.

---

## 5. Real Experimental Verification Summary (YouTube Hinglish Test Set, n=476)

All six optimizers trained the **exact same** `[250, 64, 32, 3]` scratch DNN from **identical initial weights**:

| Model | LR | Batch | Epochs | Updates | Test Acc | Macro F1 | Min Val Loss | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DNN – Batch GD | 0.1 | 2219 | 60 | 60 | 0.5441 | 0.5354 | 0.9136 | 0.87 |
| DNN – SGD | 0.002 | 1 | 20 | 44,380 | 0.6723 | 0.6541 | 0.8234 | 4.56 |
| DNN – Mini-Batch GD | 0.05 | 32 | 60 | 4,200 | 0.6723 | 0.6543 | 0.8388 | 1.05 |
| DNN – Momentum | 0.01 | 32 | 60 | 4,200 | 0.6786 | 0.6611 | 0.8247 | 1.11 |
| DNN – RMSProp | 0.001 | 32 | 60 | 4,200 | 0.6618 | 0.6429 | 0.8381 | 1.33 |
| **DNN – Adam** | **0.001** | **32** | **60** | **4,200** | **0.6849** | **0.6686** | **0.8351** | **1.62** |

*Best Scratch DNN (`DNN – Adam`, Macro F1 = 0.6686) outperforms every tuned traditional ML baseline on Macro F1 (`SVM` = 0.6646, `Random Forest` = 0.6623, `Logistic Regression` = 0.6611).*
