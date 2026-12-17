# Milestone 1 Specification: `vocab`, `nn` Primitives & Bigram Driver

Build the reusable vocabulary module, core probability/optimization primitives, and the Milestone 1 Bigram driver. For the mathematical derivations behind these functions, see [01_bigram_theory.md](01_bigram_theory.md).

| File | What goes in it |
|---|---|
| `src/vocab.h` | `Vocab` struct type and vocabulary function declarations. No function bodies. |
| `src/vocab.c` | Vocabulary implementation (`vocab_init`, `vocab_encode`, `vocab_decode`, `vocab_size`). |
| `src/nn.h` | PRNG and core math/ML primitive declarations. No function bodies. |
| `src/nn.c` | PRNG and math/ML primitive implementations (`softmax`, `cross_entropy_forward_backward`, `sgd_step`, `sample_from_probs`). |
| `src/main.c` | Bigram training loop and autoregressive sampling driver. |
| `tests/test_m1.c` | Standalone test suite using `<assert.h>` for `vocab` and `nn`. |

Start with `src/vocab.{h,c}` and `src/nn.{h,c}`, get `make test` passing, then wire up `src/main.c`.

---

## 1. Specification

### 1.1 Storage, memory layout, and invariants

#### `Vocab`
The caller owns the `Vocab` struct (typically on the stack). Because a byte has at most 256 values, `Vocab` uses fixed inline lookup tables and performs **no heap allocations**.

```text
Vocab (stack or caller-owned)
size = 4
char_to_id[256] : ['h'] -> 0, ['e'] -> 1, ['l'] -> 2, ['o'] -> 3, others -> -1
id_to_char[256] : [0] -> 'h', [1] -> 'e', [2] -> 'l', [3] -> 'o', [4..255] unused
```

Treat fields as private and access through the functions below. After a successful `vocab_init`, these invariants hold:
- `0 <= size <= 256`.
- For every `id < size`, `char_to_id[id_to_char[id]] == (int)id`.
- For every byte `b` in `[0, 255]`, `char_to_id[b]` is either `-1` or a unique ID in `[0, size - 1]`.
- IDs are assigned in order of first appearance in the input text.

#### Flat Parameter & Scratch Buffers (Bigram Driver)
Weights `W` and gradients `dW` are stored as contiguous row-major `float` arrays of length `V * V`. Row `x` holds the `V` logits predicting the next token after `x`.

```text
W (V * V floats)
row 0:   [ W[0*V + 0], W[0*V + 1], ..., W[0*V + V-1] ]  <-- &W[0 * V]
row 1:   [ W[1*V + 0], W[1*V + 1], ..., W[1*V + V-1] ]  <-- &W[1 * V]
...
row V-1: [ W[(V-1)*V], ...,             W[V*V - 1]   ]  <-- &W[(V-1) * V]

Scratch buffers (allocated once before training loop):
probs   : [ V floats ]
dlogits : [ V floats ]
```

Invariants for the training driver:
- `W`, `dW`, `probs`, and `dlogits` are allocated once before the training loop and freed once before exit.
- No heap allocation occurs inside the training loop or sampling loop.
- `dW` is zeroed at the start of every training step before gradient accumulation.

---

### 1.2 Lifecycle and functions

#### Module 1: `src/vocab.h`

Pass a non-NULL `Vocab *v`. A new `Vocab` may be uninitialized; call `vocab_init` before any other operation. Functions returning `int` return `0` on success and `-1` on failure.

| Function | Behavior |
|---|---|
| `int vocab_init(Vocab *v, const char *text);` | Scan NUL-terminated `text` and populate `v` with all unique bytes in order of first appearance. Fail (`-1`) if `v == NULL` or `text == NULL`. Empty string `""` succeeds with `size == 0`. |
| `size_t vocab_size(const Vocab *v);` | Return the number of unique characters `V` in `v` (return `0` if `v == NULL`). |
| `int vocab_encode(const Vocab *v, const char *text, size_t *out_tokens, size_t out_cap, size_t *out_len);` | Encode NUL-terminated `text` into caller-owned `out_tokens[0..out_cap-1]` and write the number of written tokens to `*out_len`. Fail (`-1`) if any pointer is `NULL`, if `strlen(text) > out_cap`, or if `text` contains a character not present in `v`. |
| `int vocab_decode(const Vocab *v, size_t id, unsigned char *out_ch);` | Write the character for `id` into `*out_ch`. Fail (`-1`) if `v == NULL`, `out_ch == NULL`, or `id >= v->size`. |

#### Module 2: `src/nn.h` — Deterministic PRNG

The caller owns a `uint64_t` PRNG state (seeded with any non-zero value, e.g., `uint64_t rng = 42;`).

| Function | Behavior |
|---|---|
| `uint32_t rng_next_u32(uint64_t *state);` | Advance `*state` (e.g., via `xorshift64*`) and return a pseudo-random `uint32_t`. If `*state == 0`, reseed internally to a non-zero constant before advancing so the generator never gets stuck at 0. |
| `float rng_next_f32(uint64_t *state);` | Return a uniform `float` in `[0.0f, 1.0f)` (strictly `< 1.0f`). |
| `float rng_normal(uint64_t *state);` | Return a sample from $\mathcal{N}(0, 1)$ (e.g., Box-Muller transform, clamping `u1 >= 1e-7f` to avoid `logf(0.0f)`). |

#### Module 2: `src/nn.h` — Core Math & ML Primitives

All primitives operate purely on caller-provided buffers and perform **zero heap allocations**.

| Function | Behavior |
|---|---|
| `void softmax(float *probs, const float *logits, size_t n);` | Compute numerically stable softmax of `logits[0..n-1]` into `probs[0..n-1]`. Subtract `max(logits)` before `expf`. If `n == 0`, return immediately. |
| `float cross_entropy_forward_backward(float *probs, float *dlogits, const float *logits, size_t target, size_t n);` | Compute `softmax(probs, logits, n)`, write exact gradient `dlogits[i] = probs[i] - (i == target ? 1.0f : 0.0f)` for `i < n`, and return `-logf(probs[target] + 1e-12f)`. Precondition: `n > 0` and `target < n`. |
| `void sgd_step(float *params, const float *grads, size_t n, float lr);` | Update `params[i] -= lr * grads[i]` for `i` in `[0, n)`. If `n == 0`, return immediately. |
| `size_t sample_from_probs(const float *probs, size_t n, uint64_t *rng_state);` | Draw an index in `[0, n - 1]` proportional to `probs[0..n-1]` using inverse-CDF sampling with `rng_next_f32(rng_state)`. Always return `n - 1` as fallback if floating-point rounding prevents `u < cdf` before the end of the loop. Precondition: `n > 0`. |

#### Driver: `src/main.c`

1. Build `Vocab` from a training string (e.g., `"hello world! hello tiny gpt!\n"`) and encode it into `tokens[0..seq_len-1]`.
2. Allocate `W`, `dW` (each `V * V` floats), `probs`, and `dlogits` (each `V` floats) once via `calloc`.
3. Initialize `W[i] = 0.02f * rng_normal(&rng)` (or uniform in `[-0.02f, 0.02f]`).
4. Print `V`, `seq_len`, and expected initial random loss `logf((float)V)`.
5. Run 500 training steps (`lr = 1.0f`):
   - Zero `dW` (`memset`).
   - For each pair `t` in `[0, seq_len - 2]` with `x = tokens[t]`, `y = tokens[t + 1]`:
     - Call `cross_entropy_forward_backward(probs, dlogits, &W[x * V], y, V)` and accumulate loss.
     - Accumulate `dW[x * V + j] += dlogits[j] / (float)n_pairs` for `j` in `[0, V)`.
   - Call `sgd_step(W, dW, V * V, lr)`.
   - Print step and mean loss every 50 steps.
6. Autoregressively sample and print 60–100 characters starting from `tokens[0]`.
7. Free all allocated memory before returning `0`.

---

### 1.3 Ownership, borrowing, and aliasing

- **Caller owns all buffers.** Neither `vocab` nor `nn` allocates or frees heap memory on the caller's behalf.
- **Buffer aliasing contracts:**

| Function | Aliasing rule |
|---|---|
| `softmax(probs, logits, n)` | `probs == logits` (in-place) **is supported**. Partial overlap is invalid. |
| `cross_entropy_forward_backward(probs, dlogits, logits, target, n)` | `probs`, `dlogits`, and `logits` must point to **non-overlapping** buffers so `logits` is preserved untouched (required for finite-difference checks and gradient reuse). |
| `sgd_step(params, grads, n, lr)` | `params` and `grads` must not overlap. |

- **`src/main.c` cleanup:** Every `malloc`/`calloc` allocation (`tokens`, `W`, `dW`, `probs`, `dlogits`) must be checked for `NULL` and matched with `free()` on exit.

---

### 1.4 Failure guarantees

- Library functions in `src/vocab.c` and `src/nn.c` **never print to `stdout`/`stderr` and never call `exit()`**. Only `main.c` and test code handle I/O and process exit.
- On failure (`-1`), `vocab_encode` does not write a misleading `*out_len` (leave `*out_len` unchanged or set to `0` consistently—document your choice in `vocab.h`).
- On failure (`-1`), `vocab_decode` leaves `*out_ch` unmodified.
- Precondition violations in hot inner-loop math functions (e.g., passing `NULL` or `target >= n` to `cross_entropy_forward_backward`) may be guarded with `assert(...)` in debug builds rather than adding branches to every inner loop.

---

## 2. Implementation checklist

### Header files (`src/vocab.h`, `src/nn.h`)
- [ ] Add include guards (`#ifndef TINYGPT_VOCAB_H` / `#define ...` / `#endif`).
- [ ] Include only required headers (`<stddef.h>`, `<stdint.h>`).
- [ ] Put only type definitions and function declarations in headers—no function bodies.
- [ ] Document each function above its declaration: behavior, return value, preconditions, and aliasing/ownership rules.

### Source files (`src/vocab.c`, `src/nn.c`)
- [ ] Put `#include "vocab.h"` / `#include "nn.h"` as the **first** include in its corresponding `.c` file (verifies the header is self-contained).
- [ ] Mark internal helpers `static`.
- [ ] Avoid `M_PI` (not standard in strict `-std=c11 -Wpedantic`); define `const float two_pi = 6.28318530717958647692f;` if using Box-Muller.

### Numerical & C safety
- [ ] Cast characters to `(unsigned char)` before indexing `char_to_id[256]` (plain `char` is signed on x86-64 Linux, so bytes `>= 128` become negative indices!).
- [ ] Initialize `max_val = logits[0]` in `softmax` (never `0.0f`—all logits can be negative!).
- [ ] Add `1e-12f` inside `logf(probs[target] + 1e-12f)` to prevent `-inf` on underflow.
- [ ] Keep `cross_entropy_forward_backward` free of `malloc`/`free`.
- [ ] Zero `dW` before every step and use `+=` (never `=`) when accumulating gradients into rows of `dW`.

### Edge cases your code must handle
- [ ] `vocab_init` on `""` (empty string) → succeeds with `vocab_size == 0`.
- [ ] `vocab_init` on string with duplicate characters (`"aaaa"`) → `vocab_size == 1`.
- [ ] `vocab_encode` with unknown character → returns `-1`.
- [ ] `vocab_encode` when `out_cap < strlen(text)` → returns `-1` without writing out of bounds.
- [ ] `vocab_decode` with `id == vocab_size(v)` → returns `-1`.
- [ ] `softmax` with all-negative logits (`{-100.0f, -101.0f, -102.0f}`) → valid probabilities summing to `1.0`.
- [ ] `softmax` with huge logits (`{1000.0f, 1001.0f, 1000.0f}`) → no `NaN` or `inf`.
- [ ] `softmax` in-place (`softmax(buf, buf, n)`) → matches out-of-place result.
- [ ] `sample_from_probs` on degenerate distribution `{0.0f, 0.0f, 1.0f}` → always returns `2`.
- [ ] `rng_next_u32` called with `*state == 0` → recovers and produces non-zero sequence.

---

## 3. Testing it on its own

In `tests/test_m1.c`, write a `main()` using `<assert.h>` with one small helper function per behavior. Cover at least these cases:

1. **Vocab basics:** `vocab_init` on `"hello"` yields `size == 4`; encode `"hello"` and decode every token back to the exact original string.
2. **Vocab empty & duplicates:** `""` yields `size == 0`; `"aaaaa"` yields `size == 1`.
3. **Vocab error paths:** `vocab_encode` rejects an unknown character (`'z'`) and rejects an undersized `out_cap`; `vocab_decode` rejects `id == size`.
4. **PRNG range & determinism:** Two states initialized with the same seed produce identical sequences; 10,000 calls to `rng_next_f32` all satisfy `0.0f <= u && u < 1.0f`; `*state == 0` does not stay stuck at `0`.
5. **Softmax basic:** `{1.0f, 2.0f, 3.0f}` sums to `1.0f` (`±1e-5f`) and matches `[0.09003f, 0.24473f, 0.66524f]` (`±1e-4f`).
6. **Softmax negative & large logits:** `{-100.0f, -101.0f, -102.0f}` and `{1000.0f, 1001.0f, 1000.0f}` both produce finite probabilities (no `isnan`) with middle entry of the second case `≈ 0.57612f`.
7. **Softmax in-place:** `softmax(x, x, 3)` matches out-of-place output identically.
8. **Cross-entropy loss:** On `{0.5f, -1.2f, 2.0f, 0.3f}`, `target = 2`, returned loss matches `-logf(probs[2] + 1e-12f)` (`±1e-5f`) and `logits` is unmodified.
9. **Cross-entropy numerical gradient check:** Perturb each `logits[i]` by `±eps` (`eps = 1e-3f`), compute `(loss_plus - loss_minus) / (2.0f * eps)`, and assert `fabsf(dlogits[i] - num_grad) < 1e-3f` for all `i`.
10. **Cross-entropy gradient sum:** Verify `sum(dlogits) ≈ 0.0f` (`±1e-5f`).
11. **SGD step:** Verify `params[i] -= lr * grads[i]` on a known vector (`{1.0f, -2.0f, 0.5f}`, grads `{0.5f, -4.0f, 2.0f}`, `lr = 0.1f`).
12. **Sampler distribution:** Over 10,000 draws from `{0.1f, 0.7f, 0.2f}`, every index is in `[0, 2]` and empirical frequencies match within `±0.02f`.
13. **Sampler boundary:** 1,000 draws from `{0.0f, 0.0f, 1.0f}` always return `2`; `{1.0f, 0.0f, 0.0f}` always returns `0`.

End `main()` with `printf("all tests passed\n");`.

---

## 4. Building and running

Run unit tests (compiled with `-std=c11 -Wall -Wextra -Wpedantic -g -O1 -fsanitize=address,undefined`):

```sh
make test
```

Build and run the Bigram training & sampling driver:

```sh
make
./tinygpt
```

Build with `-O3` optimizations (no sanitizers):

```sh
make release
./tinygpt
```

### Training sanity checks
- **Initial loss:** At step 0, loss is close to `ln(V)` (e.g., `~2.64` for `V = 14`).
- **Unique-transition string:** Temporarily test `"abcdefg\n"`. Loss drops below `0.05`, and sampling reproduces `"abcdefg\n"` cleanly.
- **Ambiguous string:** On `"hello world! hello tiny gpt!\n"`, loss drops smoothly from `~2.64` and plateaus around `~0.4–0.5`, generating recognizable fragments.

---

## 5. Common pitfalls

- **Signed `char` indexing:** Never write `v->char_to_id[text[i]]` directly; cast `(unsigned char)text[i]` so bytes `0x80..0xFF` do not index negative offsets.
- **Initializing `max_val = 0.0f`:** If all logits are negative (e.g., `{-5.0f, -2.0f}`), `max_val = 0.0f` breaks stability and accuracy. Always initialize `max_val = logits[0]`.
- **Overwriting instead of accumulating `dW`:** In `"hello world!"`, `'l'` occurs three times. Writing `dW[x * V + j] = ...` discards earlier occurrences; always zero `dW` before the step and accumulate with `+=`.
- **Unsigned `size_t` underflow:** Guard `seq_len < 2` before computing `n_pairs = seq_len - 1`, and avoid `i >= 0` loops on `size_t`.
- **Float rounding in `sample_from_probs`:** Even when probabilities mathematically sum to `1.0`, `float` summation can yield `0.99999994f`. If `u = 0.99999997f`, the loop exits without returning—always keep the `return n - 1;` fallback.
- **Zero state in `xorshift64*`:** `0` is a fixed point of XOR-shift generators (it produces `0` forever). Always guard `*state == 0`.

---

## 6. Done when

- [ ] `make test` compiles with zero warnings and prints `all tests passed` under ASan + UBSan (zero memory leaks).
- [ ] `make && ./tinygpt` compiles with zero warnings, runs cleanly under ASan + UBSan, and drops loss from `~ln(V)` to `< 0.05` on `"abcdefg\n"` and `~0.4–0.5` on `"hello world! hello tiny gpt!\n"`.
- [ ] Every function in `src/vocab.h` and `src/nn.h` has a header comment documenting behavior, return values, and ownership/aliasing rules.
- [ ] Numerical gradient check passes on `cross_entropy_forward_backward` with error `< 1e-3f`.
