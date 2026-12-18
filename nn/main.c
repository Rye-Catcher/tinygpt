/* Supplied examples and checks. Each numbered file has one small assignment. */
#include "nn.h"
#include "labs.h"
#include <math.h>
#include <string.h>

static int near(float a, float b)
{
    return fabsf(a - b) < 0.0001f;
}

static int check6(void)
{
    const float x[] = {2, 3, -1}, w[] = {0.5f, -1, 2};
    float score = neuron(x, w, 3, 0.25f);
    printf("Score for [2, 3, -1] = %.3f (expected -3.750)\n", score);
    return near(score, -3.75f) && near(neuron(x, w, 1, 2), 3);
}

static float sigmoid(float z)
{
    return 1.0f / (1.0f + expf(-z));
}

/* Choose the output layer's input: two bits for AND, two learned
   features for XOR. The targets use 0 and 1 as class labels. */
static int gates(int use_hidden)
{
    const float bits[4][2] = {{0,0}, {0,1}, {1,0}, {1,1}};
    const int targets[2][4] = {{0,0,0,1}, {0,1,1,0}};
    float w[2][2] = {{0.3f, 0.6f}, {0.7f, 0.5f}}, bias[2] = {0};
    float out[2] = {0}, b = 0;
    const float rate = 0.1f;
    for (int epoch = 0; epoch <= 2000; ++epoch) {
        for (int i = 0; i < 4; ++i) {
            const float *x = bits[i];
            float h[2];
            if (use_hidden) {
                for (int j = 0; j < 2; ++j) {
                    h[j] = tanhf(neuron(x, w[j], 2, bias[j]));
                }
            }
            const float *features = use_hidden ? h : x;
            float p = sigmoid(neuron(features, out, 2, b));
            int y = targets[use_hidden][i];
            if (epoch == 2000) {
                printf("%.0f %s %.0f  target %d  P(1) = %.3f\n",
                       x[0], use_hidden ? "XOR" : "AND", x[1], y, p);
                if (!(fabsf(p - y) < 0.1f)) {
                    puts("Check the gradient sign and compute hidden errors before changing output weights.");
                    return 0;
                }
                continue;
            }
            float delta = p - y;
            if (use_hidden) {
                for (int j = 0; j < 2; ++j) {
                    float d = through_tanh(h[j], out[j] * delta);
                    learn(x, 2, w[j], &bias[j], d, rate);
                }
            }
            learn(features, 2, out, &b, delta, rate);
        }
    }
    return 1;
}

static int check7(void)
{
    float x[] = {2, -1}, w[] = {0.4f, 0.2f}, bias = 0.1f;
    learn(x, 2, w, &bias, -0.5f, 0.2f);
    if (!near(w[0], 0.6f) || !near(w[1], 0.1f) || !near(bias, 0.2f)) {
        printf("After one update got [%.3f, %.3f], bias %.3f. Expect [0.6, 0.1], bias 0.2.\n",
               w[0], w[1], bias);
        return 0;
    }
    return gates(0);
}

static int check8(void)
{
    if (!near(through_tanh(0.5f, 2), 1.5f) || !near(through_tanh(-0.8f, -1), -0.36f)) {
        puts("With h = 0.5 and upstream = 2 the gradient should be 1.5.");
        return 0;
    }
    return gates(1);
}

static int check9(void)
{
    FILE *images = tmpfile(), *labels = tmpfile();
    int ok = 0;
    if (!images || !labels) {
        perror("Creating practice files");
        goto done;
    }
    unsigned char bytes[PIXELS] = {0, 128, 255};
    float x[PIXELS] = {0};
    int y = -1;
    bytes[PIXELS - 1] = 64;
    for (int i = 0; i < 2; ++i) {
        fwrite(bytes, 1, PIXELS, images);
    }
    fputc(128, images);  /* Truncated third image. */
    fputc(7, labels);
    fputc(10, labels);
    fputc(1, labels);
    rewind(images);
    rewind(labels);
    if (!read_digit(images, labels, x, &y) || y != 7 || !near(x[0], 0) ||
        !near(x[1], 128.0f / 255) || !near(x[2], 1) || !near(x[PIXELS-1], 64.0f / 255)) {
        puts("Read one complete image and label. Byte 128 should become about 0.502.");
    } else if (read_digit(images, labels, x, &y)) {
        puts("Reject label 10. Valid labels are 0 through 9.");
    } else if (read_digit(images, labels, x, &y)) {
        puts("Reject an incomplete image.");
    } else {
        rewind(images);
        fseek(labels, 0, SEEK_END);
        ok = !read_digit(images, labels, x, &y);
        puts(ok ? "Pixels and labels decoded. Try make mnist and make view." : "Reject missing labels.");
    }
done:
    if (images) fclose(images);
    if (labels) fclose(labels);
    return ok;
}

static int check10(void)
{
    float x[] = {2, -1}, w[CLASSES * 2] = {0}, b[CLASSES] = {0}, p[CLASSES] = {0};
    if (!near(loss_and_probs(b, CLASSES, 0, p), logf(10))) {
        puts("Finish the softmax in src/03_loss.c first. Try make lab3.");
        return 0;
    }
    w[2 * 4] = 1;
    w[2 * 4 + 1] = 0.5f;
    b[4] = 0.5f;
    float loss = classify(x, 2, w, b, 4, p);
    printf("P(4) = %.5f, loss = %.5f. Expect 0.45085 and 0.79661.\n", p[4], loss);
    return near(p[4], expf(2)/(expf(2)+9)) && near(p[0], 1/(expf(2)+9))
        && near(loss, logf(1+9*expf(-2)));
}

/* Check every hidden gradient against a change to the input of tanh. */
static int check11(void)
{
    float h[HIDDEN], w[CLASSES*HIDDEN], b[CLASSES] = {0}, p[CLASSES] = {0};
    float dh[HIDDEN] = {0};
    for (int j = 0; j < HIDDEN; ++j) h[j] = tanhf(0.03f * j);
    for (int i = 0; i < CLASSES * HIDDEN; ++i) w[i] = ((i % 17) - 8) * 0.03f;
    classify(h, HIDDEN, w, b, 3, p);
    p[3] -= 1;
    hidden_errors(h, w, p, dh);
    const float eps = 0.001f;
    for (int j = 0; j < HIDDEN; ++j) {
        float old = h[j];
        h[j] = tanhf(0.03f * j + eps);
        float plus = classify(h, HIDDEN, w, b, 3, p);
        h[j] = tanhf(0.03f * j - eps);
        float minus = classify(h, HIDDEN, w, b, 3, p);
        h[j] = old;
        float measured = (plus - minus) / (2 * eps);
        if (!(fabsf(measured - dh[j]) < 0.001f)) {
            printf("Unit %d: measured %.5f, got %.5f. Sum over all output rows first.\n",
                   j, measured, dh[j]);
            return 0;
        }
    }
    puts("All 32 hidden gradients agree with measured slopes.");
    return 1;
}

static int check12(void)
{
    float p[CLASSES] = {0.1f, 0.4f, 0.1f, 0.4f};
    int table[CLASSES * CLASSES] = {0};
    if (best_class(p) != 1 || !near(accuracy(table), 0)) {
        puts("Keep the first maximum on ties. An empty table scores zero.");
        return 0;
    }
    p[0] = p[1] = p[2] = p[3] = 0.1f;
    p[9] = 0.6f;
    if (best_class(p) != 9) {
        puts("Check every column, including the last digit.");
        return 0;
    }
    table[0] = 2;
    table[9 * CLASSES + 9] = 1;
    table[3 * CLASSES + 8] = 1;
    printf("Three correct out of four. Accuracy = %.3f (expected 0.750).\n", accuracy(table));
    return near(accuracy(table), 0.75f);
}

int main(int argc, char **argv)
{
    if (argc != 2) return 2;
    const char *names[] = {"6","7","8","9","10","11","12"};
    int (*checks[])(void) = {check6,check7,check8,check9,check10,check11,check12};
    int all = !strcmp(argv[1], "all");
    for (int i = 0; i < 7; ++i) {
        if (!all && strcmp(argv[1], names[i])) continue;
        if (!checks[i]()) {
            printf("Lab %s needs work. See docs/labs/%02d.md\n", names[i], i+6);
            return 1;
        }
        printf("Lab %s passed.\n", names[i]);
        if (!all) return 0;
    }
    return all ? 0 : !experiment(argv[1]);
}
