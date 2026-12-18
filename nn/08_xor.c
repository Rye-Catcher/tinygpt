#include "nn.h"
#include <math.h>

float through_tanh(float activation, float upstream)
{
    /* TODO: Multiply the incoming gradient by the slope of tanh.
       activation is the output of tanh, already computed for you. */
    (void)activation; (void)upstream;
    return NAN;
}
