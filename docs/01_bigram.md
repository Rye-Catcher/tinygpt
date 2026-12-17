# Milestone 1: Foundations — Softmax, Cross-Entropy & a Character Bigram Model

## 1. Overview

This milestone implements the minimal end-to-end language modeling pipeline in pure C11: a **character-level Bigram model**.

It establishes all core primitives shared by later milestones:
1. Mapping raw text to integer token IDs (**tokenization**)
2. Converting raw scores (**logits**) into valid probabilities (**softmax**)
3. Measuring prediction error (**cross-entropy loss**)
4. Computing exact analytic gradients (**backpropagation**) and verifying them numerically
5. Updating parameters (**SGD**)
6. Generating text one token at a time (**autoregressive sampling**)

---

## 2. Theory & Mathematics

### 2.1 Language Modeling as Next-Token Prediction
Given a sequence of token IDs $x_0, x_1, \dots, x_{T-1}$ with $x_t \in \{0, 1, \dots, V-1\}$ (where $V$ is the vocabulary size), the model predicts the probability distribution of the **next token** at every position:
- Given $x_0$, predict $x_1$
- Given $x_1$, predict $x_2$
- ...
- Given $x_{T-2}$, predict $x_{T-1}$

A sequence of length $T$ produces $N = T - 1$ training pairs $(x_t, y_t)$ where $y_t = x_{t+1}$.

### 2.2 The Bigram Model
Unlike a full Transformer (which attends over all previous tokens $x_0 \dots x_t$), a **Bigram** model conditions only on the *single* current token $x_t$.

Its learnable parameters form a single 2D matrix $W \in \mathbb{R}^{V \times V}$:
- Row $x$ of $W$ is the **logits** vector predicting the next token:
  $$z = W[x, :] = (z_0, z_1, \dots, z_{V-1}) \in \mathbb{R}^V$$
- Intuitively, $z_j$ is the unnormalized log-score for token $j$ following token $x$.

In flat row-major C memory (`float *W` of length `V * V`), entry $(x, j)$ is stored at `W[x * V + j]`, and the logits vector for token `x` starts at `&W[x * V]`.

### 2.3 Numerically Stable Softmax
Logits $z_i \in (-\infty, +\infty)$ are mapped to a probability distribution $p \in [0, 1]^V$ summing to $1$ via **Softmax**:
$$p_i = \frac{e^{z_i}}{\sum_{j=0}^{V-1} e^{z_j}}$$

**Floating-point hazard:** In IEEE-754 32-bit `float`, `expf(89.0f)` overflows to `+inf`, causing `inf / inf = NaN`.

**Stability transform:** Factor out $e^m$ where $m = \max_j z_j$:
$$p_i = \frac{e^{z_i - m}}{\sum_{j=0}^{V-1} e^{z_j - m}}$$
Because $z_i - m \le 0$ for every $i$:
- Every $e^{z_i - m} \in (0, 1]$ — overflow cannot occur.
- At least one term equals $e^0 = 1$ — division by zero cannot occur.

### 2.4 Cross-Entropy Loss
Given true next token $y \in \{0, \dots, V-1\}$, the **Cross-Entropy (Negative Log-Likelihood) Loss** for one pair is:
$$L(z, y) = -\ln(p_y)$$

Key properties:
- Perfect prediction ($p_y = 1$): $L = 0$.
- Uniform random guess ($p_y = \frac{1}{V}$): $L = \ln(V)$.  
  *(Useful sanity check: at step 0 with tiny random weights, the loss should be very close to $\ln(V)$.)*
- Confidently wrong ($p_y \to 0^+$): $L \to +\infty$.

*(Implementation note: compute `-logf(p_y + 1e-12f)` to guard against `logf(0.0f) = -inf` on extreme underflow.)*

Across all $N = T - 1$ pairs in the sequence, the objective is the mean loss:
$$\mathcal{L} = \frac{1}{N} \sum_{t=0}^{N-1} L(z^{(t)}, y_t)$$

### 2.5 Exact Gradient Derivation
Starting from:
$$L = -\ln(p_y) = -\ln\left(\frac{e^{z_y}}{\sum_j e^{z_j}}\right) = -z_y + \ln\left(\sum_{j=0}^{V-1} e^{z_j}\right)$$

Differentiate with respect to any logit $z_i$:
$$\frac{\partial L}{\partial z_i} = -\frac{\partial z_y}{\partial z_i} + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - \mathbb{1}_{i=y}$$

where $\mathbb{1}_{i=y}$ is $1$ when $i = y$ and $0$ otherwise:
- At the **target** index ($i = y$): gradient is $p_y - 1 \le 0$ (gradient descent increases $z_y$).
- At every **non-target** index ($i \ne y$): gradient is $p_i \ge 0$ (gradient descent decreases $z_i$).

**Accumulating into $dW$:** Because $z^{(t)} = W[x_t, :]$ and the sequence loss is scaled by $\frac{1}{N}$:
$$dW[x_t, j] \mathrel{+}= \frac{1}{N} \left(p_j^{(t)} - \mathbb{1}_{j=y_t}\right)$$
Note that `dW` must be zeroed before each step and accumulated with `+=` (since the same character $x$ may appear multiple times in the sequence).

### 2.6 Stochastic Gradient Descent (SGD)
Update parameters in-place with learning rate $\eta > 0$:
$$W_k \leftarrow W_k - \eta \cdot dW_k \quad \text{for } k \in \{0, \dots, V^2 - 1\}$$

### 2.7 Autoregressive Sampling
Generate a sequence token-by-token:
1. Initialize `cur` to a seed token (e.g., `tokens[0]`).
2. Compute $p = \text{softmax}(W[\text{cur}, :])$.
3. Draw the next index from categorical distribution $p$:
   - Draw uniform $u \in [0, 1)$.
   - Accumulate `cdf += p[i]` for $i = 0 \dots V-1$, returning the first $i$ where `u < cdf`.
   - Return `V - 1` as fallback if floating-point rounding leaves `cdf < 1.0f`.
4. Emit `vocab[next]`, set `cur = next`, and repeat.

---

## 3. Specification

### 3.1 Build System (`Makefile`)
Provide a `Makefile` with:
- `make` — builds the main executable with `-std=c11 -Wall -Wextra -Wpedantic -g -fsanitize=address,undefined` and `-lm`.
- `make test` — builds and runs the unit test binary with the same flags and sanitizers.
- `make clean` — cleans build artifacts.

### 3.2 Deterministic PRNG
Implement a small seeded PRNG with explicit state (`uint64_t *state`, e.g., `xorshift64*` or LCG) providing:
- Uniform float in $[0.0, 1.0)$
- Weight initialization sampler: either normal $\mathcal{N}(0, 1)$ (via Box-Muller) or uniform $[-0.02, 0.02]$

Using an explicit state avoids global state and ensures reproducible runs across platforms.

### 3.3 Character Vocabulary (`Vocab`)
Given an input string `text`:
- Extract all unique characters and assign contiguous IDs in `0 .. V-1`.
- Encode a `const char *` into an `int *` token buffer and decode any ID back to its character.

### 3.4 Core Math Primitives
Implement reusable primitives (e.g., `src/nn.h`, `src/nn.c`) satisfying these contracts:
1. **Softmax:**
   - Converts `logits[0..n-1]` into `probs[0..n-1]`.
   - Numerically stable for arbitrary large positive/negative inputs (no `NaN` or `inf`).
   - Zero heap allocations.
2. **Cross-Entropy Loss & Gradient:**
   - Takes `logits[0..n-1]`, `target` (`0 <= target < n`), length `n`, and caller-owned scratch buffers `probs` and `dlogits`.
   - Returns $-\ln(p_{\text{target}} + 10^{-12})$, populates `probs`, and writes exact `dlogits[0..n-1]`.
   - Zero heap allocations.
3. **SGD Step:**
   - Updates `params[0..n-1]` in-place: `params[i] -= lr * grads[i]`.
4. **Categorical Sampler:**
   - Samples an index in `[0, n-1]` from `probs[0..n-1]` using the PRNG state.
   - Guaranteed in-bounds even under floating-point rounding.

### 3.5 Training & Sampling Driver (`src/main.c`)
1. Encode a short training string (e.g., `"hello world! hello tiny gpt!\n"`).
2. Allocate `W` (`V*V`), `dW` (`V*V`), and scratch buffers (`probs`, `dlogits`) **once** upfront.
3. Initialize `W` with small random values (scale `~0.02`).
4. Print `V`, sequence length, and expected initial random loss $\ln(V)$.
5. Train for ~500 steps (e.g., `lr = 1.0f`): zero `dW`, compute mean loss & accumulated gradients over all $N = T - 1$ pairs, update with `sgd_step`, and log loss periodically.
6. Sample and print 60–100 characters autoregressively after training.
7. Free all allocated buffers cleanly before exit.

---

## 4. Verification Criteria

Verify all items below via `make test` and `./tinygpt` before moving to Milestone 2:

1. **Softmax Correctness & Stability**
   - On `{1.0f, 2.0f, 3.0f}`, output sums to `1.0` ($\pm 10^{-5}$) and matches `[0.09003, 0.24473, 0.66524]`.
   - On `{1000.0f, 1001.0f, 1000.0f}`, produces finite probabilities (no `NaN`), with middle entry $\approx 0.57612$.
2. **Finite-Difference Gradient Check (Cross-Entropy)**
   - On arbitrary `logits` (e.g., `{0.5f, -1.2f, 2.0f, 0.3f}`, `target = 2`), perturb each `logits[i]` by $\pm\epsilon$ ($\epsilon = 10^{-3}$):
     $$g_{\text{num}}[i] = \frac{L(z + \epsilon e_i) - L(z - \epsilon e_i)}{2\epsilon}$$
   - Assert $|d\text{logits}[i] - g_{\text{num}}[i]| < 10^{-3}$ for every $i$.
3. **SGD Correctness**
   - Exact update check on a small known vector.
4. **Sampler Distribution Check**
   - Over `10,000` draws from `{0.1f, 0.7f, 0.2f}`, empirical frequencies match within `±0.02`.
   - Edge case `{0.0f, 0.0f, 1.0f}` always returns `2`.
5. **Training Behavior**
   - **Initial loss:** Step 0 loss is close to $\ln(V)$ (within `~0.05`).
   - **Deterministic string overfit:** On `"abcdefg\n"` (every character has a unique successor), loss drops below `0.05` and generation reproduces the sequence.
   - **Ambiguous string:** On `"hello world! hello tiny gpt!\n"`, loss drops from $\approx 2.64$ and plateaus around `~0.4–0.5`, producing recognizable fragments.
6. **Memory & Compiler Hygiene**
   - Zero warnings under `-Wall -Wextra -Wpedantic`.
   - Zero AddressSanitizer, UndefinedBehaviorSanitizer, or LeakSanitizer findings.

---

## 5. Experiments & Design Notes

- **Why the loss plateaus on `"hello world! hello tiny gpt!\n"`:** Characters like `'l'` (`l->l`, `l->o`, `l->d`) and `' '` (` ->w`, ` ->h`, ` ->t`, ` ->g`) have multiple valid successors. Because a Bigram model only conditions on 1 token, the Bayes-optimal loss equals the conditional entropy of single-character transitions—motivating wider context windows in Milestone 2 and Self-Attention in Milestone 4.
- **Learning rate sensitivity:** Try `lr = 100.0f` vs. `lr = 0.001f` to observe divergence/oscillation vs. slow convergence.
- **Mean vs. sum loss:** Dividing gradients by `N` keeps the gradient scale independent of sequence length, so a working `lr` transfers cleanly to longer texts.
