#include "labs.h"

float batch_gradient(const size_t *ids, size_t len, size_t v,
                     const float *w, float *grad)
{
    float probs[BYTES];
    float total = 0.0f;
    const size_t pairs = len - 1;

    for (size_t i = 0; i < v * v; ++i) {
        grad[i] = 0.0f;
    }
    for (size_t t = 0; t < pairs; ++t) {
        size_t row = ids[t] * v;
        size_t target = ids[t + 1];
        total += loss_and_probs(&w[row], v, target, probs);

        /* TODO: For each column, accumulate its contribution to grad.
           Remember to divide by the number of pairs. */
    }
    return total / (float)pairs;
}

void update(float *w, const float *grad, size_t count, float rate)
{
    /* TODO: Move each weight a small step opposite its gradient. */
    (void)w;
    (void)grad;
    (void)count;
    (void)rate;
}
