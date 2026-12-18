# TinyGPT in C

Can you teach a C program to guess what comes after the letter `a`? Start with
four letters, `abac`. By Lab 2 you'll generate text. By Lab 5 you'll have
trained a small model and checked the math behind it.

Then use those same ideas to recognize handwritten digits. By Lab 12 you'll
have seen a neural network make a mistake on a real image and used the same
code to predict the next character. The long-term goal is a small GPT.

**First watch** [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks/)
by 3Blue1Brown. Follow one handwritten digit through the layers. Then try
Lab 0. The [watching and reading guide](docs/materials.md) suggests one
resource at a time as new ideas come up.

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
When you're ready to continue, follow **Next** at the bottom of each lab.
The numbered guides are the full learning path. The math notes and extra
C exercises are optional.

## Part 1 · From counting to training

| Guide | What you'll make | C refresher | Run |
|---|---|---|---|
| [0 · Count letters](docs/labs/00.md) | A frequency counter you can change | Strings, loops, division | `make lab0` |
| [1 · Count pairs](docs/labs/01.md) | A table of what follows what | 2D arrays, byte indices | `make lab1` |
| [2 · Generate](docs/labs/02.md) | Your first text generator | Array parameters, random draws | `make lab2` |
| [3 · Score a guess](docs/labs/03.md) | Probabilities and a measure of error | Floating point, math.h | `make lab3` |
| [4 · Train](docs/labs/04.md) | A model that learns from mistakes | Pointers, flat arrays | `make lab4` |
| [5 · Check your math](docs/labs/05.md) | An independent check of each gradient | Scratch space, restoring state | `make lab5` |

Lab 0 works out of the box. The other labs have intentional TODOs. Each guide points
to a single C file. Replace the placeholders there, including unused-parameter
lines like `(void)row;`. For Labs 0–5, [labs.h](src/labs.h) lists the functions
and [main.c](src/main.c) supplies inputs and prints feedback.

A failed check prints a clue above Make's error message. Run `make test` to
try Labs 0–5 in order. On a fresh checkout it stops at Lab 1. For extra
memory checks on a completed lab, try `make sanitize LAB=1`. Run `make sanitize`
for all six once you're done.

<details>
<summary>Optional build commands for Labs 0–5</summary>

- `make` builds `./tinygpt`. Use `./tinygpt 3` for Lab 3 or `./tinygpt all` for all six.
- `make sanitize LAB=2` checks Lab 2 with AddressSanitizer and UndefinedBehaviorSanitizer.
  This requires a compiler with sanitizer support.
- `make release` builds an optimized copy at `./build/tinygpt` and leaves the normal binary alone.

</details>

## Part 2 · Neural networks and handwritten digits

Continue with the same tools. Each numbered check works offline. Lab 10
reuses **your** softmax in [03_loss.c](src/03_loss.c).

| Guide | What you'll make | C refresher | Run |
|---|---|---|---|
| [6 · One neuron](docs/labs/06.md) | A weighted score | Parallel arrays | `make lab6` |
| [7 · AND](docs/labs/07.md) | A switch that learns | Pointers and updates | `make lab7` |
| [8 · XOR](docs/labs/08.md) | A network with two hidden units | Function calls | `make lab8` |
| [9 · Pixels](docs/labs/09.md) | A handwritten digit in your terminal | Reading binary files | `make lab9` |
| [10 · Ten guesses](docs/labs/10.md) | A linear digit classifier | Row offsets | `make lab10` |
| [11 · Hidden features](docs/labs/11.md) | A network with 32 hidden units | Nested loops | `make lab11` |
| [12 · Evaluate](docs/labs/12.md) | Accuracy and a table of mistakes | Indices, integer division | `make lab12` |

Run `make nn-test` for these seven checks and `make nn-sanitize` for memory
checks. Both stop at the first unfinished lab. To check one completed lab
under sanitizers, try `make nn-sanitize LAB=6`.

### Experiments as you go

| When | Command | What to look for |
|---|---|---|
| After Lab 9 | `make mnist` then `make view` | Download and display your first digit. [Setup](docs/labs/09.md) |
| After Lab 10 | `make linear` | Track loss on 1,000 unseen validation images. |
| After Lab 11 | `make hidden` | Does lower training loss always help on validation images? |
| After Lab 12 | `make evaluate` | See a misclassified image and measure accuracy on the official test set. |
| Back to language | `make context` | Predict the next digit from two previous digits. No MNIST files needed. |

The experiments train from scratch each time. The code is C11 throughout.
Only the optional MNIST download needs network access.

## When you're ready

- [Where this leads](ROADMAP.md) maps the steps from this model to GPT.
- [Bigram math](docs/reference/bigram_math.md) explains the formulas behind Labs 1–5.
