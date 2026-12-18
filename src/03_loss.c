#include "labs.h"
#include <math.h>

float loss_and_probs(const float *scores, size_t n, size_t target, float *probs)
{
    /* TODO: Find the largest score. Subtract it before calling expf.
       Store the exponentials in probs, sum them, then divide by the sum.
       Compute the loss from the shifted scores and logf(sum). */
    (void)scores;
    (void)n;
    (void)target;
    (void)probs;
    return NAN;
}
