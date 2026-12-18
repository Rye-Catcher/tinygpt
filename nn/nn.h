#ifndef TINYGPT_NN_H
#define TINYGPT_NN_H

#include <stddef.h>
#include <stdio.h>

enum { SIDE = 28, PIXELS = SIDE * SIDE, CLASSES = 10, HIDDEN = 32 };

/* 6–8. One score, one update, then one step back through tanh. */
float neuron(const float *x, const float *w, size_t n, float bias);
void learn(const float *x, size_t n, float *w, float *bias, float delta, float rate);
float through_tanh(float activation, float upstream);

/* 9. The streams are already positioned at the next image and label. */
int read_digit(FILE *images, FILE *labels, float *x, int *label);

/* 10. w holds CLASSES rows of n weights. Write CLASSES probabilities. */
float classify(const float *x, size_t n, const float *w, const float *bias,
               int label, float *prob);

/* 11. One error per hidden unit. Output weights are in class-major order. */
void hidden_errors(const float *h, const float *w, const float *out_delta, float *dh);

/* 12. Rows of the confusion matrix are true labels, columns are guesses. */
int best_class(const float *prob);
float accuracy(const int *table);

/* Supplied experiments, outside the exercises. */
int experiment(const char *name);

#endif
