#include "nn.h"
#include <math.h>

int best_class(const float *prob)
{
    /* TODO: Return the index of the largest probability. First wins ties. */
    (void)prob;
    return -1;
}

float accuracy(const int *table)
{
    /* TODO: Count correct guesses and total guesses in the flat 10 x 10
       confusion matrix. Return the fraction correct, or 0 for no guesses. */
    (void)table;
    return NAN;
}
