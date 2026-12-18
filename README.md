# TinyGPT in C

Can you teach a C program to guess what comes after the letter `a`? Start with
four letters, `abac`. By Lab 2 you'll generate text. By Lab 5 you'll have
trained a small model and checked the math behind it.

The eventual goal is a character-level GPT. The first model remembers just one
character. You'll see exactly where that limits it.

## Start here

From the repository root, run this with GNU Make and GCC on Linux or macOS.
For Clang, use `make CC=clang lab0`. No ML libraries or Python needed.

```sh
make lab0
```

```text
Text: abac
a: 2
b: 1
c: 1
Lab 0 passed.
```

Open [Lab 0](docs/labs/00.md). Change one string in
[`src/00_counts.c`](src/00_counts.c), predict the new counts and run the command again.
That's enough for a first sitting.

## Your path through Milestone 1

| Guide | What you'll make | C refresher | Run |
|---|---|---|---|
| [0 · Count letters](docs/labs/00.md) | A frequency counter you can change | Strings, loops, division | `make lab0` |
| [1 · Count pairs](docs/labs/01.md) | A table of what follows what | 2D arrays, byte indices | `make lab1` |
| [2 · Generate](docs/labs/02.md) | Your first text generator | Array parameters, random draws | `make lab2` |
| [3 · Score a guess](docs/labs/03.md) | Probabilities and a measure of error | Floating point, math.h | `make lab3` |
| [4 · Train](docs/labs/04.md) | A model that learns from mistakes | Pointers, flat arrays | `make lab4` |
| [5 · Check your math](docs/labs/05.md) | An independent check of each gradient | Scratch space, restoring state | `make lab5` |

Lab 0 works out of the box. Labs 1–5 have intentional TODOs. Each guide points
to a single C file. Replace the placeholders there, including unused-parameter
lines like `(void)row;`. The runner in `src/main.c` supplies inputs and prints
feedback. Leave it alone until you're curious.

A failed check prints a clue above Make's error message. Run `make test` to
try every lab in order. On a fresh checkout it stops at Lab 1. For extra
memory checks on a completed lab, try `make sanitize LAB=1`. Run `make sanitize`
for all six once you're done.

## When you're ready

- [Where this leads](ROADMAP.md) maps the steps from this model to GPT.
- [Milestone 1 reference](docs/01_bigram_spec.md) collects the checks and optional C challenges.
- [Math notes](docs/01_bigram_theory.md) explain the formulas. The labs link to individual sections as needed.
