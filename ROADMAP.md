# From letter counts to GPT

Start with [Lab 0](docs/labs/00.md). Only the first milestone has starter
code and guides today. The remaining five describe where we're going.
Each stage adds one capability that the previous model lacks.

## 1 · Learn from one previous character

[Count letters](docs/labs/00.md) → [count neighbors](docs/labs/01.md) →
[generate text](docs/labs/02.md) → [score predictions](docs/labs/03.md) →
[train](docs/labs/04.md) → [check the gradient](docs/labs/05.md).

**Finish when** you can explain why the same program gets close to zero
loss on one text and stalls above 0.55 on another. Run `make test` and
`make sanitize`. [Milestone checks and extensions](docs/01_bigram_spec.md)

## 2 · Let two characters influence the guess

In `baxcay`, the character after `a` depends on whether you just saw
`ba` or `ca`. A single row for `a` loses that distinction.

1. Compare one-character and two-character counts on the same targets.
2. Turn a short window into input numbers. Implement a linear layer
   (weighted sums plus a bias), then a ReLU that sets negative values to zero.
3. Join two linear layers with that ReLU between them. This small neural
   network is called a multilayer perceptron, or MLP.

**Check** each layer's gradients on small arrays, away from ReLU's corner at
zero. Verify the new model can distinguish `ba` from `ca` and improve on
the bigram's training loss with the same prediction positions. Use small
random weights so hidden units can learn different things.

## 3 · Represent characters and positions

A character can have several useful properties. Let the model learn a
short list of numbers for each character, called an embedding.

1. Look up a character's embedding, then add an embedding for its position.
2. Implement LayerNorm to center and rescale a vector.
3. Add a residual connection that carries the input around a layer.

**Check** that repeated characters add gradients to the same embedding,
LayerNorm passes a numerical check, and a zero residual branch preserves
the input. Practice grouping parameters and work buffers into C structs.

## 4 · Choose which earlier characters matter

Self-attention lets each position combine information from earlier positions
and itself. Start with one head and a table small enough to print.

1. Compute query, key and value vectors with the linear layers from M2.
2. Score the keys against the query. Hide future positions before softmax.
   Use the resulting probabilities to average the value vectors.
3. Check the gradients, then run multiple heads and combine their outputs.

**Check** that changing a future character leaves earlier predictions
unchanged. Try memorizing a short sentence with one attention block.

## 5 · Stack the pieces into a small GPT

1. Combine normalization, attention, residuals and an MLP in one block.
2. Stack two blocks and add a final projection to next-character scores.
3. Test the entire model on a tiny example before adding the AdamW optimizer,
   gradient clipping and checkpoint files.

**Check** end-to-end gradients, memorize a short paragraph and reproduce
the same predictions after saving and reloading. Keep the model small
enough to inspect in a debugger.

## 6 · Find out what generalizes

1. Split a text file into training and held-out portions before drawing windows.
2. Compare predictions on unseen text with a uniform guess and a bigram
   trained on the same training data. Try temperature and top-k sampling.
3. Measure characters per second, profile, and improve one slow loop at a time.

**Check** held-out loss, sample quality and speed separately. Preserve a
simple implementation to compare optimized results within a documented
floating-point tolerance.

## C habits to build along the way

Use C11 and the standard library, including `math.h`. Keep compiler warnings
enabled. Start with small arrays and clear loops. As the arrays grow, make
ownership explicit, check allocations and reuse scratch space. Keep the
numerical checks when you change memory layout or speed up a loop.
