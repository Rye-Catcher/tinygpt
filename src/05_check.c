#include "labs.h"
#include <math.h>

float numerical_gradient(const size_t *ids, size_t len, size_t v,
                         float *w, size_t k, float *scratch)
{
    const float eps = 0.001f;
    /* TODO: Save w[k]. Call batch_gradient at the original value plus
       and minus eps. Use the two losses and ignore the scratch gradients.
       Restore w[k] before returning the slope. */
    (void)eps;
    (void)ids;
    (void)len;
    (void)v;
    (void)w;
    (void)k;
    (void)scratch;
    return NAN;
}
