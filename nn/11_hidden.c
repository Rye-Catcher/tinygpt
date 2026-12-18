#include "nn.h"

void hidden_errors(const float *h, const float *w, const float *out_delta, float *dh)
{
    /* TODO: For each hidden unit, sum contributions from all ten outputs.
       Use through_tanh from Lab 8 to convert that sum to a score gradient.
       Store each result in dh. */
    (void)h; (void)w; (void)out_delta; (void)dh;
}
