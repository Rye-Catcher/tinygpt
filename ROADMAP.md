# TinyGPT in C — Engineering Roadmap

**Goal:** Implement a trainable, character-level GPT (Generative Pre-trained Transformer) from scratch in pure C11 (standard library + `math.h` only), progressing incrementally from basic probability & optimization primitives to a full multi-layer Transformer trained on real text.

---

## Architecture & Engineering Principles

1. **Zero External Dependencies:** Pure C11 standard library (`stdio.h`, `stdlib.h`, `stdint.h`, `string.h`, `math.h`).
2. **Flat Contiguous Memory:** Represent tensors as flat row-major `float*` buffers with explicit indexing (e.g., `x[t * C + c]`).
3. **Upfront Allocation:** Allocate parameters, gradients, and scratch activations once before the training loop; avoid dynamic allocation inside forward/backward hot paths.
4. **Strict Verification:** Debug builds compile with `-std=c11 -Wall -Wextra -Wpedantic -g -fsanitize=address,undefined`.
5. **Numerical Gradient Checking:** Every analytic backward pass is verified against finite-difference numerical gradients before integration.

---

## Milestone Overview

| Milestone | Title | ML Components | C Systems Focus | Verification Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | **Bigram LM & Training Loop** | Tokenization, Softmax, Cross-Entropy, SGD, Sampling | `Makefile`, ASan/UBSan, flat 2D indexing, seeded PRNG | Finite-diff check on `dlogits`; loss drops from $\approx \ln(V)$ |
| **M2** | **Linear Layers, Activations & MLP** | Matmul forward/backward, Chain Rule, ReLU/GELU, Weight Init, Finite-Diff Checker | Buffer reuse, `+=` gradient accumulation, unit test suite | Gradient checker passes ($<10^{-3}$ err); MLP beats M1 Bigram loss |
| **M3** | **Embeddings, LayerNorm & Residuals** | `wte` + `wpe` embeddings, LayerNorm forward/backward, Residual connections | Clean struct layout (`Params`, `Grads`, `Acts`), scatter-add indexing | Gradient checks pass for repeated token IDs & LayerNorm (`dx, dgamma, dbeta`) |
| **M4** | **Causal Multi-Head Self-Attention** | $Q, K, V$ projections, scaled dot-product, causal mask, attention backprop, multi-head split | 3D indexing `[H, T, Dh]`, activation buffer lifetimes | **Causality test** (future perturbation = `0.0` change in past); grad check passes; overfits 1 sentence to $<0.05$ loss |
| **M5** | **Full TinyGPT & AdamW** | Pre-LN Transformer block stacking, LM head, AdamW (momentum, bias correction, weight decay), grad clipping | Flat parameter arena, gradient accumulation, binary checkpoint I/O | End-to-end tiny-model grad check; overfits paragraph; checkpoint save/load reproduces exact loss |
| **M6** | **Real Corpus, Sampling & Speed** | Train/val split, Perplexity, Temperature & Top-k sampling | File I/O, chunk sampling, profiling, `-O3` & cache-friendly matmul (`i-k-j`) | Val loss beats baselines; coherent character-level generation; measured tok/s speedup |

---

## Detailed Milestone Breakdown

### Milestone 1 — Foundations: Softmax, Cross-Entropy & a Character Bigram Model
- **Docs:** [Theory](docs/01_bigram_theory.md) · [Specification](docs/01_bigram_spec.md)
- **Scope:** Character vocabulary, numerically stable `softmax`, fused `cross_entropy` forward + backward, `sgd_step`, categorical sampling, and a single-table `[V, V]` Bigram model trained on a short string.
- **Rationale:** Establishes the complete end-to-end training pipeline (data → forward → loss → backward → update → sample) and build/test tooling before introducing hidden layers or matrix multiplication.
- **Acceptance Criteria:**
  - `softmax` passes overflow stability test (`{1000, 1001, 1000}`).
  - Analytic `dlogits` matches finite-difference numerical gradients within `1e-3`.
  - Sampler matches target probabilities over 10,000 draws.
  - Loss starts near $\ln(V)$, drops smoothly, and reaches `< 0.05` on a unique-transition string (e.g., `"abcdefg\n"`).
  - Zero compiler warnings and zero ASan/UBSan/LeakSanitizer errors.

### Milestone 2 — Neural Building Blocks: Linear Layers, Non-Linearities & Gradient Checker
- **Docs:** `docs/02_mlp_theory.md` · `docs/02_mlp_spec.md` *(planned)*
- **Scope:** `linear_forward` / `linear_backward` ($Y = XW^T + b$), `relu` or `gelu` forward/backward, a reusable numerical gradient checker, and a 2-layer MLP language model predicting the next character from a fixed context window of $K$ previous characters.
- **Rationale:** Every projection inside a Transformer is a Linear layer; validating matrix-multiply backprop and building a general gradient checker first keeps later milestones tractable.
- **Acceptance Criteria:**
  - Gradient checker verifies `dX`, `dW`, and `db` on arbitrary shapes `(T, in_dim) -> (T, out_dim)`.
  - Gradient checker verifies activation backward pass.
  - The 2-layer MLP achieves lower training loss than the M1 Bigram model on `"hello world! hello tiny gpt!\n"` by resolving single-character ambiguity.

### Milestone 3 — Sequence Building Blocks: Embeddings, LayerNorm & Residuals
- **Docs:** `docs/03_seq_blocks_theory.md` · `docs/03_seq_blocks_spec.md` *(planned)*
- **Scope:** Token + positional embedding lookup and backward pass (`wte`, `wpe`), `layernorm_forward` / `layernorm_backward` (with learnable $\gamma$ and $\beta$), and residual connections (`y = x + sublayer(x)`).
- **Rationale:** Completes all non-attention components of a GPT-2 Pre-LayerNorm block so Milestone 4 isolates Self-Attention cleanly.
- **Acceptance Criteria:**
  - `embedding_backward` passes finite-difference checks even when identical token IDs appear multiple times in the same sequence.
  - `layernorm_backward` passes finite-difference checks for `dx`, `dgamma`, and `dbeta`.
  - Residual block forward/backward preserves gradient flow without buffer aliasing bugs.

### Milestone 4 — The Transformer Core: Causal Multi-Head Self-Attention
- **Docs:** `docs/04_attention_theory.md` · `docs/04_attention_spec.md` *(planned)*
- **Scope:** Single-head causal self-attention (`Q, K, V` projections, scaled dot-product $\frac{QK^T}{\sqrt{d_k}}$, upper-triangular causal mask, row-wise softmax, value aggregation, output projection), generalized to multi-head self-attention (`n_heads` parallel heads of dimension `C / n_heads`).
- **Rationale:** Enables every sequence position to attend selectively to earlier context across the entire window.
- **Acceptance Criteria:**
  - **Causality check:** Perturbing input token $t+1$ produces `0.0f` change in outputs at positions $0 \dots t$.
  - Finite-difference gradient check passes for `dX`, `dWq`, `dWk`, `dWv`, `dWo`.
  - A 1-layer Transformer (Embedding + Attention + MLP + Head) memorizes an ambiguous sentence to loss `< 0.05`.

### Milestone 5 — Assembling TinyGPT & AdamW Optimization
- **Docs:** `docs/05_tinygpt_theory.md` · `docs/05_tinygpt_spec.md` *(planned)*
- **Scope:**
  - Configurable multi-layer `GPT` model (`V`, `T`, `C`, `n_heads`, `n_layers`).
  - Contiguous flat parameter/gradient memory arena so all model weights live in a single buffer.
  - **AdamW** optimizer (first/second moments $m, v$, bias correction, decoupled weight decay), gradient accumulation, and global gradient norm clipping.
  - Binary checkpoint serialization (`save_checkpoint`, `load_checkpoint`).
- **Rationale:** Deep Transformers converge poorly with vanilla SGD; AdamW, proper initialization, and checkpointing make multi-layer training stable and resumable.
- **Acceptance Criteria:**
  - End-to-end gradient check passes on a miniature 2-layer GPT (`C=8, H=2, L=2, T=4`) across every parameter in the arena.
  - Overfits a multi-sentence paragraph to near-zero loss.
  - Save → restart → load reproduces bit-identical forward loss and logits.

### Milestone 6 — Real Corpus Training, Sampling & C Performance
- **Docs:** `docs/06_train_and_optimize_theory.md` · `docs/06_train_and_optimize_spec.md` *(planned)*
- **Scope:**
  - Dataset loader for real `.txt` corpora (e.g., Tiny Shakespeare) with train/validation split and random context-window sampling.
  - Temperature scaling and top-k sampling.
  - Throughput benchmarking (tokens/sec) and targeted CPU optimizations (`-O3`, cache-friendly `i-k-j` matmul loop ordering, optional OpenMP).
- **Rationale:** Bridges a verified toy implementation to real-world language modeling and low-level C performance engineering.
- **Acceptance Criteria:**
  - Validation loss and perplexity improve substantially over both random guessing and the M1 Bigram baseline.
  - Generated samples reflect vocabulary and structure of the training corpus.
  - Benchmark reports measurable throughput improvement with identical numerical outputs.
