# Bigram math · Optional reference for Labs 1–5

[All labs](../../README.md) · [Training results](../labs/04.md#read-the-training-output) · [Gradient checks](../labs/05.md#read-the-results)

Use the question you're working on to find the relevant section.

| Lab | Question | Sections |
|---|---|---|
| [1 · Pairs](../labs/01.md) | What does a bigram remember? | [1–2](#1-language-modeling-as-next-token-prediction) |
| [2 · Generate](../labs/02.md) | How does a random draw pick a letter? | [8](#8-gradient-descent-and-sampling) |
| [3 · Score](../labs/03.md) | How do scores become probabilities and loss? | [3–4](#3-softmax--numerical-stability) |
| [4 · Train](../labs/04.md) | How do the weights change? Why does loss level off? | [5–6](#5-exact-gradient-derivation-backpropagation) and [9](#9-fundamental-limit-of-a-bigram-model-entropy-floor) |
| [5 · Verify](../labs/05.md) | How can I measure a gradient? | [7](#7-numerical-gradient-verification-finite-differences) |

In the formulas, $V$ counts distinct characters, $T$ counts positions and
$N = T - 1$ counts adjacent pairs. The C runner uses `v`, `len` and `pairs`
for these quantities. All logarithms are natural.

---

## 1. Language Modeling as Next-Token Prediction

A discrete language model operates over a finite vocabulary of size $V$, where every unique symbol (here, a character) is mapped to an integer token ID in $\{0, 1, \dots, V - 1\}$.

Given a token sequence $x_0, x_1, \dots, x_{T-1}$, autoregressive language modeling factors the joint probability of the sequence using the chain rule of probability:

$$P(x_0, x_1, \dots, x_{T-1}) = P(x_0) \prod_{t=0}^{T-2} P(x_{t+1} \mid x_0, \dots, x_t)$$

At each step $t \in \{0, \dots, T-2\}$, the model outputs a probability distribution over all $V$ possible next tokens, and the ground-truth target is $y_t = x_{t+1}$. A sequence of length $T$ therefore yields $N = T - 1$ training pairs $(x_t, y_t)$.

### Concrete Example: `"cat\n"`
Suppose our entire training text is `"cat\n"` ($T = 4$ characters):
- Vocabulary ($V = 4$): `'c' -> 0`, `'a' -> 1`, `'t' -> 2`, `'\n' -> 3`
- Encoded sequence: $x = [0, 1, 2, 3]$
- Training pairs ($N = 3$):
  - $t = 0$: input $x_0 = 0$ (`'c'`), target $y_0 = 1$ (`'a'`)
  - $t = 1$: input $x_1 = 1$ (`'a'`), target $y_1 = 2$ (`'t'`)
  - $t = 2$: input $x_2 = 2$ (`'t'`), target $y_2 = 3$ (`'\n'`)

The probability of generating `"cat\n"` given the first letter `'c'` is:
$$P(\text{"cat\textbackslash n"} \mid \text{'c'}) = P(\text{'a'} \mid \text{'c'}) \cdot P(\text{'t'} \mid \text{'c'}, \text{'a'}) \cdot P(\text{'\textbackslash n'} \mid \text{'c'}, \text{'a'}, \text{'t'})$$

---

## 2. The Bigram Simplification

A full GPT conditions on the available context $x_0, \dots, x_t$ via self-attention. A **Bigram** model makes a first-order Markov assumption—conditioning only on the single current token $x_t$:

$$P(x_{t+1} \mid x_0, \dots, x_t) \approx P(x_{t+1} \mid x_t)$$

We parameterize this distribution with a single learnable matrix $W \in \mathbb{R}^{V \times V}$:
- Row $x$ of $W$ is a vector of $V$ real-valued scores called **logits**:
  $$z = W[x, :] = (z_0, z_1, \dots, z_{V-1}) \in \mathbb{R}^V$$
- Logits are unconstrained: $z_j \in (-\infty, +\infty)$. Higher $z_j$ means the model assigns higher relative likelihood to token $j$ following token $x$.

### Concrete Example: What $W$ Looks Like
For `"cat\n"` ($V = 4$), $W$ is a $4 \times 4$ table. Starting from zeros, a trained table might look like this (illustrative scores).

| Input row $x$ | col 0 (`'c'`) | col 1 (`'a'`) | col 2 (`'t'`) | col 3 (`'\n'`) |
|---|---:|---:|---:|---:|
| **row 0 (`'c'`)** | `-1.4` | **`+4.2`** | `-1.4` | `-1.4` |
| **row 1 (`'a'`)** | `-1.4` | `-1.4` | **`+4.2`** | `-1.4` |
| **row 2 (`'t'`)** | `-1.4` | `-1.4` | `-1.4` | **`+4.2`** |
| **row 3 (`'\n'`)** | `0.00` | `0.00` | `0.00` | `0.00` |

- Looking up row `0` (`'c'`) gives logits $z = [-1.4, +4.2, -1.4, -1.4]$—strongly favoring column `1` (`'a'`).
- Row 3 stays exactly zero because `'\n'` only appears as a target. The training loop never updates its row.

---

## 3. Softmax & Numerical Stability

To convert unconstrained logits $z \in \mathbb{R}^V$ into a valid probability distribution $p \in (0, 1)^V$ with $\sum_{j=0}^{V-1} p_j = 1$, we apply the **Softmax** function:

$$p_i = \text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=0}^{V-1} e^{z_j}}$$

Why $e^{z_i}$? Two reasons:
1. $e^{z_i} > 0$ for **every** real number $z_i$ (even negative ones!), so probabilities are never negative.
2. Dividing by the sum forces all entries to sum to $1$.

### Concrete Intuition: Sharpness of Logits
- Equal logits $z = [0.0, 0.0, 0.0] \implies p \approx [0.3333,\ 0.3333,\ 0.3333]$ (uniform uncertainty).
- Moderate gap $z = [1.0, 2.0, 0.0] \implies p \approx [0.2447,\ 0.6652,\ 0.0900]$.
- Large gap $z = [0.0, 10.0, 0.0] \implies p \approx [0.00005,\ 0.99991,\ 0.00005]$ (almost deterministic).

### Shift Invariance & Overflow Prevention
Adding or subtracting any constant $c$ to every logit leaves Softmax mathematically identical:

$$\frac{e^{z_i - c}}{\sum_{j=0}^{V-1} e^{z_j - c}} = \frac{e^{-c} e^{z_i}}{e^{-c} \sum_{j=0}^{V-1} e^{z_j}} = \frac{e^{z_i}}{\sum_{j=0}^{V-1} e^{z_j}}$$

**Concrete failure in 32-bit `float`:** Suppose $z = [1001.0, 1002.0, 1000.0]$.
- **Naive formula:** `expf(1001.0f)` overflows to `+inf` (IEEE-754 `float` max is $\approx 3.4 \times 10^{38} \approx e^{88.7}$). Then `inf / inf` produces `NaN`!
- **Stabilized formula ($m = \max_j z_j = 1002.0$):**
  $$z - m = [-1.0,\ 0.0,\ -2.0]$$
  Every shifted exponent is nonpositive and at least one term is $e^0 = 1$. For these scores the probabilities are approximately $[0.2447,\ 0.6652,\ 0.0900]$. In C, very small terms can round to zero. The denominator stays positive.

---

## 4. Cross-Entropy Loss (Negative Log-Likelihood)

Given predicted probabilities $p = \text{softmax}(z)$ and true next token $y \in \{0, \dots, V-1\}$, we want $p_y$ to be as close to $1$ as possible. Maximizing the probability of the remaining sequence given the first character $\prod_{t=0}^{N-1} p_{y_t}^{(t)}$ is equivalent to minimizing the **average negative log-likelihood** (cross-entropy loss with a one-hot target):

$$L(z, y) = -\ln(p_y)$$

$$\mathcal{L}(W) = \frac{1}{N} \sum_{t=0}^{N-1} L(z^{(t)}, y_t)$$

### Concrete Comparison ($V = 4$, target $y = 1$ `'a'`)
Suppose the true next character after `'c'` is `'a'` (index `1`). Compare three models:

| Model state | Predicted $p$ | Probability on target $p_1$ | Loss $-\ln(p_1)$ |
|---|---|---:|---:|
| **Well-trained** | `[0.02, 0.95, 0.02, 0.01]` | `0.95` | **`0.0513`** (tiny) |
| **Untrained / random** | `[0.25, 0.25, 0.25, 0.25]` | `0.25` | **`1.3863`** ($= \ln 4$) |
| **Confidently wrong** | `[0.01, 0.01, 0.97, 0.01]` | `0.01` | **`4.6052`** (severe) |

**Why $-\ln(p_y)$ instead of $1 - p_y$?**
1. **No product underflow:** Multiplying $1000$ probabilities like $0.5^{1000} \approx 10^{-301}$ underflows to `0.0f` in `float`. Taking logarithms turns products into numerically safe sums: $\ln(\prod p_t) = \sum \ln(p_t)$.
2. **Harsh penalty for confident mistakes:** Dropping from $p_y = 0.01$ to $0.001$ adds $+2.30$ to the loss, whereas $1 - p_y$ barely changes (`0.99 -> 0.999`).
3. **Built-in sanity check.** With zero scores, every token has probability $1/V$. Initial loss equals $\ln(V)$. For the 16 characters in the longer training example, $\ln(16) \approx 2.77259$.

### Computing the loss safely in C

Let $m = \max_i z_i$ and $s = \sum_i e^{z_i-m}$. Substitute the shifted softmax into the loss.

$$L = -\ln(e^{z_y-m}/s) = (m-z_y)+\ln(s)$$

Use `(maximum - scores[target]) + logf(sum)` directly. For scores `[120, 0]` and target 1 the loss is about 120, even when the target probability rounds to zero. Adding a constant inside the logarithm would change the loss and invalidate the gradient below.

---

## 5. Exact Gradient Derivation (Backpropagation)

To minimize $\mathcal{L}(W)$ via gradient descent, we need the partial derivative $\frac{\partial L}{\partial z_i}$ telling us: *"if I nudge logit $z_i$ slightly upward, how fast does the loss $L$ go up or down?"*

Rewrite the per-token loss directly in terms of $z$:

$$L(z, y) = -\ln\left(\frac{e^{z_y}}{\sum_{j=0}^{V-1} e^{z_j}}\right) = -z_y + \ln\left(\sum_{j=0}^{V-1} e^{z_j}\right)$$

Differentiate with respect to any component $z_i$ (using $\frac{d}{du}\ln(u) = \frac{1}{u}$ and the chain rule):

$$\frac{\partial L}{\partial z_i} = -\frac{\partial z_y}{\partial z_i} + \frac{1}{\sum_{j=0}^{V-1} e^{z_j}} \cdot \frac{\partial}{\partial z_i}\left(\sum_{j=0}^{V-1} e^{z_j}\right) = -\mathbb{1}_{i=y} + \frac{e^{z_i}}{\sum_{j=0}^{V-1} e^{z_j}}$$

Since the second term is literally $p_i$, this collapses to one remarkably clean formula:

$$\frac{\partial L}{\partial z_i} = p_i - \mathbb{1}_{i=y}$$

where $\mathbb{1}_{i=y}$ is $1$ if $i = y$ and $0$ otherwise.

### Sign Intuition
- For the **correct** token ($i = y$): $p_y - 1 \le 0$. Subtracting a negative gradient *pushes $z_y$ up*.
- For every **incorrect** token ($i \ne y$): $p_i \ge 0$. Subtracting a positive gradient *pushes $z_i$ down*.
- Conservation law: $\sum_{i=0}^{V-1} \frac{\partial L}{\partial z_i} = \sum_i p_i - 1 = 0$. Total upward push on the target equals total downward push across all non-targets.

### Gradient with Respect to $W$ (Why We Accumulate with `+=`)
Because $z^{(t)} = W[x_t, :]$ and the full loss is averaged over $N$ pairs, by linearity of differentiation:

$$\frac{\partial \mathcal{L}}{\partial W[r, j]} = \frac{1}{N} \sum_{\substack{0 \le t < N \\ x_t = r}} \left(p_j^{(t)} - \mathbb{1}_{j=y_t}\right)$$

**Concrete example of accumulation (`"abac"`):**
Here $V = 3$ (`'a'=0, 'b'=1, 'c'=2`), and $N = 3$ pairs: `('a'->'b')`, `('b'->'a')`, `('a'->'c')`.
Notice `'a'` appears **twice** as an input—once followed by `'b'`, once followed by `'c'`. Suppose row `'a'` currently predicts uniform $p = [\frac{1}{3}, \frac{1}{3}, \frac{1}{3}]$:
- From pair 0 (`'a' -> 'b'`, target `1`): $dz^{(0)} = [+\frac{1}{3},\ -\frac{2}{3},\ +\frac{1}{3}]$
- From pair 2 (`'a' -> 'c'`, target `2`): $dz^{(2)} = [+\frac{1}{3},\ +\frac{1}{3},\ -\frac{2}{3}]$
- **Accumulated** into row `'a'` of $dW$ (divided by $N = 3$):
  $$dW[\text{'a'}, :] = \frac{1}{3}\left(dz^{(0)} + dz^{(2)}\right) = \frac{1}{3}\left[+\frac{2}{3},\ -\frac{1}{3},\ -\frac{1}{3}\right]$$

Look at what that gradient does: it pushes `'a'` **down** (since `'a'` never follows `'a'`), and pushes `'b'` and `'c'` **up equally**. In the limit as row `'a'` approaches $p = [0.0,\ 0.5,\ 0.5]$, check the sum:
$$dz^{(0)} + dz^{(2)} = [0, -0.5, +0.5] + [0, +0.5, -0.5] = [0,\ 0,\ 0]$$
These contributions cancel in the limit. In exact arithmetic finite scores always leave some probability on the unused successor. If you had used `=` instead of `+=`, pair 2 would have overwritten pair 0 and the model would have forgotten `'a' -> 'b'`.

---

## 6. Worked End-to-End Numerical Step

Trace one pair by hand. The numbers shown below are rounded for display. Keep the full values until the last step. Lab 4 averages contributions from multiple pairs before updating.

Suppose $V = 3$, current logits for one token are $z = [1.0,\ 2.0,\ 0.0]$, true target is $y = 0$, and learning rate is $\eta = 0.5$:

1. **Shift by max ($m = 2.0$):**
   $$z - m = [-1.0,\ 0.0,\ -2.0]$$
2. **Exponentials & sum:**
   $$e^{-1} \approx 0.3679,\quad e^0 = 1.0000,\quad e^{-2} \approx 0.1353 \implies \text{sum} \approx 1.5032$$
3. **Softmax probabilities:**
   $$p = [e^{-1},1,e^{-2}] / (e^{-1}+1+e^{-2}) \approx [0.2447,\ 0.6652,\ 0.0900]$$
4. **Cross-entropy loss (target $y = 0$):**
   $$L = -\ln(p_0) \approx 1.4076$$
5. **Analytic gradient ($p - \mathbb{1}_{i=0}$):**
   $$dz \approx [0.2447 - 1,\ 0.6652 - 0,\ 0.0900 - 0] = [-0.7553,\ +0.6652,\ +0.0900]$$
6. **SGD update ($z_{\text{new}} = z - 0.5 \cdot dz$):**
   $$z_{\text{new}} = z - 0.5\,dz \approx [1.3776,\ 1.6674,\ -0.0450]$$
7. **Check the result on the next forward pass:**
   $$p_{\text{new}} = \text{softmax}(z_{\text{new}}) \approx [0.3880,\ 0.5184,\ 0.0935]$$
   $$L_{\text{new}} = -\ln(p_{\text{new},0}) \approx 0.9467$$

In a single gradient step, the model's probability on the right answer jumped from **24.5% → 38.8%**, and the loss dropped from **1.4076 → 0.9467**.

---

## 7. Numerical Gradient Verification (Finite Differences)

Manual backpropagation in C has no automatic differentiation to protect against silent sign, scaling, or indexing bugs. We therefore verify every analytic backward pass against the **central finite-difference approximation**:

$$\frac{\partial L}{\partial z_i} \approx \frac{L(z + \epsilon e_i) - L(z - \epsilon e_i)}{2\epsilon}$$

where $e_i$ means changing coordinate $i$ only. Try $\epsilon = 0.001$ for these examples. Smaller steps reduce the approximation error but can make floating-point rounding dominate.

### Concrete Check on Section 6 ($z = [1.0, 2.0, 0.0], y = 0, \epsilon = 0.001$)
Perturb only $z_0$ by $\pm 0.001$ and run the forward pass twice:
- $L([1.001,\ 2.0,\ 0.0]) \approx 1.406850785349$
- $L([0.999,\ 2.0,\ 0.0]) \approx 1.408361328376$
- Finite-difference estimate:
  $$g_{\text{num}}[0] \approx \frac{1.406850785349 - 1.408361328376}{0.002} \approx -0.755272$$

The analytic value is $p_0 - 1 \approx -0.755272$. The numbers above use double precision. In C with `float` you might get about `-0.75519`. Lab 5 checks the **mean** loss over a whole text with absolute tolerance `0.001`. Avoid rounding either loss before the subtraction.

---

## 8. Gradient descent and sampling

### Updating the weights
Given parameter vector $\theta$, gradient $g = \nabla_\theta \mathcal{L}$, and step size (learning rate) $\eta > 0$:

$$\theta \leftarrow \theta - \eta g$$

Lab 4 computes the gradient from every pair before each update. This is full-batch gradient descent. Stochastic gradient descent uses a randomly chosen example or small batch to estimate that gradient.

### Categorical (Inverse-CDF) Sampling
Given probabilities $p_0, \dots, p_{V-1}$ summing to $1$, partition the unit interval $[0, 1)$ into contiguous buckets of width $p_i$ using the cumulative distribution function $F(i) = \sum_{k=0}^{i} p_k$. Draw $u \sim \text{Uniform}[0, 1)$ and return the first $i$ where $u < F(i)$.

**Example with exact probabilities $p = [0.25,\ 0.65,\ 0.10]$**

```text
0.0000          0.2500                            0.9000   1.0000
  |--- token 0 ---|------------ token 1 ------------|- tok 2 -|
        25.0%                   65.0%                 10.0%
```

- If $u = 0.12$: $0.12 < 0.2500 \implies$ return token `0`.
- If $u = 0.50$: $0.50 \not< 0.2500$, $0.50 < 0.9000 \implies$ return token `1`.
- If $u = 0.95$: $0.95 \not< 0.9000$, $0.95 < 1.0000 \implies$ return token `2`.

Each bucket has width $p_i$. Lab 2 uses the same idea in count units by multiplying the draw by the row total.

---

## 9. Fundamental Limit of a Bigram Model (Entropy Floor)

On a string where every character has a unique successor (e.g., `"abcdefg\n"`), conditional entropy is $0$ and the Bigram loss can be driven arbitrarily close to $0.0$.

On any string with context-dependent ambiguity, a Bigram model has a strict mathematical floor: the empirical conditional entropy of single-character transitions:

$$H(Y \mid X) = -\frac{1}{N} \sum_{x} c(x) \sum_{y} \hat{P}(y \mid x) \ln \hat{P}(y \mid x)$$

### Concrete Calculation on `"abac"`
In `"abac"`, there are $N = 3$ pairs: `('a'->'b')`, `('b'->'a')`, `('a'->'c')`.
- When $x = \text{'b'}$ (count $1$): `'a'` follows 100% of the time ($\hat{P} = 1.0 \implies -\ln(1.0) = 0$).
- When $x = \text{'a'}$ (count $2$): `'b'` follows 50% and `'c'` follows 50% ($\hat{P} = 0.5 \implies -\ln(0.5) = 0.6931$ each).
- Best possible average loss across the 3 pairs:
  $$\mathcal{L}_{\min} = \frac{0 + \ln(2) + \ln(2)}{3} = \frac{2}{3}\ln(2) \approx 0.4621$$

### The longer training example

For `"hello world! hello tiny gpt!\n"`, there are 29 bytes and 28 pairs. To compute the bound, count how often each successor appears within a row. If a row occurs $r$ times and a successor appears $k$ times, the best probability for that successor is $k/r$. Its contribution to the total loss is $-k\ln(k/r)$. Skip zero counts.

| Input | Successor counts | Contribution to **mean** loss |
|---|---|---:|
| `l` | l × 2, o × 2, d × 1 | 0.188379 |
| `o` | space × 2, r × 1 | 0.068198 |
| space | w, h, t, g once each | 0.198042 |
| `!` | space, newline once each | 0.049511 |
| `t` | i, ! once each | 0.049511 |

All other observed inputs have a single successor and contribute zero in the limit. Using unrounded values gives **0.5536396254**. The observed loss of about **0.60332** after 500 updates is still above this bound.

Adding context can resolve some of these ambiguous transitions. Milestone 2 uses a window of characters and Milestone 4 introduces causal self-attention.
