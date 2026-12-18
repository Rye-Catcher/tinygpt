/* Supplied experiment. Read this after the short numbered exercises. */
#include "nn.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { TRAIN = 5000, VALID = 1000, TEST = 10000, EPOCHS = 3 };

static float first[HIDDEN * PIXELS], first_bias[HIDDEN];
static float last[CLASSES * PIXELS], last_bias[CLASSES];

static void initialize_hidden(void)
{
    /* Different starting weights break symmetry between the hidden units. */
    uint32_t state = 42;
    for (int i = 0; i < HIDDEN * PIXELS; ++i) {
        state = 1664525u * state + 1013904223u;
        first[i] = ((float)(state >> 16) / 65536.0f - 0.5f) * 0.16f;
    }
}

static float step(const float *x, int inputs, int label, int hidden, int training, float *prob)
{
    float h[HIDDEN], dh[HIDDEN] = {0}, delta[CLASSES];
    if (hidden) {
        for (int j = 0; j < HIDDEN; ++j) {
            h[j] = tanhf(neuron(x, first + j * inputs, inputs, first_bias[j]));
        }
    }
    const float *features = hidden ? h : x;
    int n = hidden ? HIDDEN : inputs;
    float loss = classify(features, n, last, last_bias, label, prob);
    if (!training || !isfinite(loss)) return loss;

    /* Compute all errors using the same weights as the forward pass. */
    for (int c = 0; c < CLASSES; ++c) delta[c] = prob[c] - (c == label);
    if (hidden) hidden_errors(h, last, delta, dh);
    const float rate = hidden ? 0.03f : 0.01f;
    for (int c = 0; c < CLASSES; ++c) {
        learn(features, n, last + c * n, &last_bias[c], delta[c], rate);
    }
    if (hidden) {
        for (int j = 0; j < HIDDEN; ++j) {
            learn(x, inputs, first + j * inputs, &first_bias[j], dh[j], rate);
        }
    }
    return loss;
}

/* Reuse the same network on two digit strings. A separate ten-slot
   vector represents each character position. No image files are needed. */
static int context(void)
{
    float x[2][2 * CLASSES] = {{0}}, p[CLASSES] = {0};
    const int target[] = {3, 4};
    x[0][1] = x[1][2] = 1;                  /* first character: 1 or 2 */
    x[0][CLASSES] = x[1][CLASSES] = 1;      /* second character: 0 */
    initialize_hidden();
    for (int epoch = 0; epoch < 300; ++epoch) {
        for (int i = 0; i < 2; ++i) {
            step(x[i], 2 * CLASSES, target[i], 1, 1, p);
        }
    }
    int correct = 0;
    for (int i = 0; i < 2; ++i) {
        float loss = step(x[i], 2 * CLASSES, target[i], 1, 0, p);
        int guess = best_class(p);
        printf("After %d0, predicted %d. P(%d) = %.3f\n",
               i + 1, guess, target[i], p[target[i]]);
        if (isfinite(loss) && guess == target[i]) ++correct;
    }
    return correct == 2;
}

/* IDX stores each header field as four bytes, most significant first. */
static int field(FILE *stream, uint32_t expected)
{
    unsigned char a[4];
    if (fread(a, 1, 4, stream) != 4) return 0;
    uint32_t value = ((uint32_t)a[0] << 24) | ((uint32_t)a[1] << 16)
                   | ((uint32_t)a[2] << 8) | a[3];
    return value == expected;
}

static void display(const float *x)
{
    const char ink[] = " .:-=+*#%@";
    for (int i = 0; i < PIXELS; ++i) {
        putchar(ink[(int)(x[i] * 9)]);
        if ((i + 1) % SIDE == 0) putchar('\n');
    }
}

/* The training and validation examples occupy disjoint ranges of the
   training files. Only the final evaluation opens the official test files. */
static int scan(int epoch, int hidden, int preview, int test)
{
    FILE *images = fopen(test ? "data/mnist/t10k-images-idx3-ubyte" :
                                "data/mnist/train-images-idx3-ubyte", "rb");
    FILE *labels = fopen(test ? "data/mnist/t10k-labels-idx1-ubyte" :
                                "data/mnist/train-labels-idx1-ubyte", "rb");
    int ok = 0, table[CLASSES * CLASSES] = {0};
    int available = test ? TEST : 60000;
    if (!images || !labels || !field(images, 2051) || !field(images, available)
        || !field(images, SIDE) || !field(images, SIDE)
        || !field(labels, 2049) || !field(labels, available)) {
        puts("Missing or invalid MNIST files. Run make mnist from the repository root.");
        goto done;
    }
    double train_loss = 0, held_loss = 0;
    int shown = 0;
    for (int i = 0; i < (test ? TEST : TRAIN + VALID); ++i) {
        float x[PIXELS] = {0}, prob[CLASSES] = {0};
        int y = -1;
        if (!read_digit(images, labels, x, &y) || y < 0 || y >= CLASSES) {
            printf("Cannot decode record %d. Check Lab 9 and the dataset.\n", i);
            goto done;
        }
        for (int j = 0; j < PIXELS; ++j) {
            if (!(x[j] >= 0 && x[j] <= 1)) {
                puts("Expected every pixel in [0, 1]. Check Lab 9.");
                goto done;
            }
        }
        if (preview) {
            display(x);
            printf("Label: %d\n", y);
            ok = 1;
            goto done;
        }
        int training = !test && i < TRAIN;
        float loss = step(x, PIXELS, y, hidden, training, prob);
        if (!isfinite(loss)) {
            puts("Non-finite loss. Check Labs 3, 6 and 10.");
            goto done;
        }
        if (training) train_loss += loss;
        else held_loss += loss;
        if (test) {
            int guess = best_class(prob);
            if (guess < 0 || guess >= CLASSES) {
                puts("Expected a digit from best_class. Check Lab 12.");
                goto done;
            }
            ++table[y * CLASSES + guess];
            if (guess != y && !shown) {
                puts("First missed digit");
                display(x);
                printf("Label %d, predicted %d\n", y, guess);
                shown = 1;
            }
        }
    }
    if (test) {
        puts("True digit down, predicted digit across");
        for (int i = 0; i < CLASSES; ++i) {
            for (int j = 0; j < CLASSES; ++j) printf("%5d", table[i*CLASSES+j]);
            putchar('\n');
        }
        printf("Test loss %.4f, accuracy %.2f%% on %d examples\n",
               held_loss / TEST, 100 * accuracy(table), TEST);
    } else {
        printf("Epoch %d  online training loss %.4f  validation loss %.4f\n",
               epoch, train_loss / TRAIN, held_loss / VALID);
    }
    ok = 1;
done:
    if (images) fclose(images);
    if (labels) fclose(labels);
    return ok;
}

int experiment(const char *name)
{
    if (!strcmp(name, "context")) return context();
    if (!strcmp(name, "view")) return scan(0, 0, 1, 0);
    int test = !strcmp(name, "evaluate");
    int hidden = test || !strcmp(name, "hidden");
    if (!hidden && strcmp(name, "linear")) {
        puts("Choose a lab (6 to 12), all, view, linear, hidden, evaluate or context.");
        return 0;
    }
    if (hidden) initialize_hidden();
    printf("%s model, %d training and %d validation examples\n",
           hidden ? "Hidden" : "Linear", TRAIN, VALID);
    for (int epoch = 1; epoch <= EPOCHS; ++epoch) {
        if (!scan(epoch, hidden, 0, 0)) return 0;
    }
    return !test || scan(0, hidden, 0, 1);
}
