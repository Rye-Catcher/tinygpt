# Milestone 1 · Checks and optional C projects

[Start the labs](../README.md) · [Math reference](01_bigram_theory.md)

For each lab, edit the file linked below. The small shared header
[`labs.h`](../src/labs.h) defines the interfaces. The supplied
[runner](../src/main.c) contains the examples and checks.

| Command | File | Check |
|---|---|---|
| `make lab0` | [00_counts.c](../src/00_counts.c) | Count matches, including missing letters and empty text. |
| `make lab1` | [01_pairs.c](../src/01_pairs.c) | Count overlapping adjacent bytes, excluding the terminating zero. |
| `make lab2` | [02_sample.c](../src/02_sample.c) | Sample according to row counts. Stop at an empty row. |
| `make lab3` | [03_loss.c](../src/03_loss.c) | Produce probabilities and a stable loss, even for a very unlikely target. |
| `make lab4` | [04_train.c](../src/04_train.c) | Accumulate the mean gradient, then update the score table. |
| `make lab5` | [05_check.c](../src/05_check.c) | Check all nine weights on `abac` with absolute error below 0.001. |

## Training reference

The vocabulary contains each distinct byte in order of first appearance,
including spaces and newline. The last position supplies only a
target. There is no transition back to the start.

Start every score at zero. Average over all adjacent pairs, take one update
at learning rate 1, then repeat. The runner measures the final loss
**after** 500 updates.

| Text | Bytes | Pairs | Vocabulary | Start | At 500 | Theoretical lower bound |
|---|---:|---:|---:|---:|---:|---:|
| `"abcdefg\n"` | 8 | 7 | 8 | 2.07944 | 0.01310 ± 0.002 | 0 |
| `"hello world! hello tiny gpt!\n"` | 29 | 28 | 16 | 2.77259 | 0.60332 ± 0.005 | 0.55364 |

The first model can become very confident about every observed pair.
The second has multiple possible successors for five characters.
[See how to calculate the lower bound](01_bigram_theory.md#9-fundamental-limit-of-a-bigram-model-entropy-floor).

## Build and check

- `make` builds `./tinygpt`. Run `./tinygpt 3` for one lab or `./tinygpt all` for all.
- `make test` builds and runs the labs in order, stopping at the first unfinished check.
- `make sanitize LAB=2` runs one lab with AddressSanitizer and UndefinedBehaviorSanitizer.
  Omit `LAB=2` to check the full set. Use a compiler with sanitizer support.
- `make release` builds `./build/tinygpt` with optimization. The normal binary stays separate.

## Optional projects after Lab 5

Choose one if you want additional C practice. None is required for Milestone 2.

- **Sample from learned scores.** Reuse Lab 2's interval idea with the probabilities
  from Lab 3. Keep a reverse mapping from IDs to characters. Start at the
  first letter and stop at a newline or a length limit. Compare samples
  before and after training. Random draws can occasionally miss a likely letter.
- **Build a vocabulary module.** Move encoding and decoding into their own
  files. Check a round trip on `hello`, empty input, unknown bytes and
  undersized output buffers. Document who owns each buffer.
- **Use less memory.** Allocate exactly `v * v` floats for each model
  table once per training run. Check allocation failures, free every
  allocation and rerun the sanitizers.
- **Experiment with randomness.** Replace the supplied `rand()` draws
  with a seeded generator. Test reproducibility and verify that draws
  stay in the half-open interval [0, 1). Keep the training checks deterministic.
