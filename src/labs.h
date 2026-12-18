#ifndef TINYGPT_LABS_H
#define TINYGPT_LABS_H

#include <stddef.h>

enum { BYTES = 256 };  /* We use 8-bit bytes and short ASCII strings. */

/* Lab 0. A complete example to run and change. */
size_t count_char(const char *text, char wanted);
void show_counts(void);

/* Labs 1–2. Rows and columns are byte values. Caller clears the table. */
void count_pairs(const char *text, int counts[BYTES][BYTES]);
/* u is in [0, 1). Return a byte value or -1 for an empty row. */
int choose_next(const int row[BYTES], double u);

/* Lab 3. 0 <= target < n <= BYTES. probs and scores are separate arrays. */
float loss_and_probs(const float *scores, size_t n, size_t target, float *probs);

/* Lab 4. len >= 2. Each ID is below v. w and grad each have v*v entries.
   Overwrite grad with the derivative of the mean loss. Leave w unchanged. */
float batch_gradient(const size_t *ids, size_t len, size_t v,
                     const float *w, float *grad);
void update(float *w, const float *grad, size_t count, float rate);

/* Lab 5. Perturb one weight at index k, then restore it. Scratch has v*v entries. */
float numerical_gradient(const size_t *ids, size_t len, size_t v,
                         float *w, size_t k, float *scratch);

#endif
