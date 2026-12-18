/* Supplied runner. Start in 00_counts.c. Each check gives a small example
   you can work through by hand before opening the next file. */
#include "labs.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int close_to(float actual, float expected)
{
    return fabsf(actual - expected) < 0.0001f;
}

static int lab0(void)
{
    show_counts();
    if (count_char("", 'a') != 0 || count_char("abac", 'a') != 2 ||
        count_char("aaaa", 'a') != 4 || count_char("abac", 'x') != 0) {
        puts("Check the loop in count_char. Count every match up to the first NUL.");
        return 0;
    }
    return 1;
}

static int counts[BYTES][BYTES];

static int lab1(void)
{
    memset(counts, 0, sizeof counts);
    count_pairs("abac", counts);
    puts("Pairs in abac (columns a b c)");
    for (int x = 'a'; x <= 'c'; ++x) {
        printf("%c: %d %d %d\n", x, counts[x]['a'], counts[x]['b'], counts[x]['c']);
    }
    if (counts['a']['b'] != 1 || counts['a']['c'] != 1 || counts['b']['a'] != 1) {
        puts("Expected a->b, b->a, a->c once each. Check which byte selects the row.");
        return 0;
    }
    count_pairs("", counts);
    count_pairs("x", counts);
    count_pairs("aaaa", counts);
    count_pairs("\xff" "b", counts);
    if (counts['a']['a'] != 3 || counts[255]['b'] != 1) {
        puts("Count overlapping pairs and use unsigned byte indices.");
        return 0;
    }
    int total = 0;
    for (int i = 0; i < BYTES; ++i) {
        for (int j = 0; j < BYTES; ++j) {
            total += counts[i][j];
        }
    }
    if (total != 7) {
        puts("Check the last pair. The terminating NUL is never a target.");
        return 0;
    }
    return 1;
}

static int lab2(void)
{
    int row[BYTES] = {0};
    if (choose_next(row, 0.5) != -1) {
        puts("An empty row should stop generation with -1.");
        return 0;
    }
    row['b'] = 3;
    row['c'] = 1;
    if (choose_next(row, 0.0) != 'b' || choose_next(row, 0.749) != 'b' ||
        choose_next(row, 0.75) != 'c' || choose_next(row, 0.999) != 'c') {
        puts("With 3 b and 1 c, u below 0.75 selects b. Exactly 0.75 selects c.");
        return 0;
    }

    memset(counts, 0, sizeof counts);
    count_pairs("abacaba", counts);
    srand(42);
    int current = 'a';
    printf("Generated: %c", current);
    for (int i = 0; i < 40; ++i) {
        double u = rand() / (RAND_MAX + 1.0);
        int next = choose_next(counts[current], u);
        if (next < 0 || next >= BYTES || counts[current][next] == 0) {
            puts("\nUnexpected transition. Check Lab 1 and the sampling boundaries.");
            return 0;
        }
        putchar(next);
        current = next;
    }
    putchar('\n');
    return 1;
}

static int lab3(void)
{
    const float scores[] = {1, 2, 0};
    const float high[] = {1001, 1002, 1000};
    const float low[] = {-999, -998, -1000};
    const float *examples[] = {scores, high, low};
    float p[3] = {0};
    for (int i = 0; i < 3; ++i) {
        float loss = loss_and_probs(examples[i], 3, 0, p);
        printf("p = [%.4f, %.4f, %.4f]  loss = %.4f\n", p[0], p[1], p[2], loss);
        if (!close_to(p[0], 0.244728f) || !close_to(p[1], 0.665241f) ||
            !close_to(p[2], 0.090031f) || !close_to(loss, 1.407606f)) {
            puts("Expect [0.2447, 0.6652, 0.0900] and 1.4076 for all three shifts.");
            return 0;
        }
    }
    const float extreme[] = {120, 0};
    if (!close_to(loss_and_probs(extreme, 2, 1, p), 120.0f)) {
        puts("For [120, 0] with target 1, loss should be 120 even if p[1] rounds to zero.");
        return 0;
    }
    return 1;
}

/* Convert bytes to consecutive IDs in order of first appearance. */
static size_t encode(const char *text, size_t *ids)
{
    size_t id_plus_one[BYTES] = {0};
    size_t v = 0;
    for (size_t i = 0; text[i]; ++i) {
        unsigned char byte = (unsigned char)text[i];
        if (!id_plus_one[byte]) {
            id_plus_one[byte] = ++v;
        }
        ids[i] = id_plus_one[byte] - 1;
    }
    return v;
}

static int train(const char *text, float expected, float tolerance)
{
    size_t ids[128];
    static float w[BYTES * BYTES], grad[BYTES * BYTES];
    size_t len = strlen(text);
    if (len < 2 || len > sizeof ids / sizeof ids[0]) {
        puts("Choose a training string with 2 to 128 bytes.");
        return 0;
    }
    size_t v = encode(text, ids);
    for (size_t i = 0; i < v * v; ++i) {
        w[i] = 0.0f;
    }
    printf("V = %zu, pairs = %zu\n", v, len - 1);
    float loss;
    for (int step = 0; step <= 500; ++step) {
        loss = batch_gradient(ids, len, v, w, grad);
        if (step % 100 == 0) {
            printf("  after %3d updates: %.5f\n", step, loss);
        }
        if (step == 0 && !close_to(loss, logf((float)v))) {
            puts("Start with uniform predictions. Check Lab 3 and the mean loss.");
            return 0;
        }
        if (step < 500) {
            update(w, grad, v * v, 1.0f);
        }
    }
    if (!(fabsf(loss - expected) < tolerance)) {
        printf("Expected about %.4f. Check the sign and scale of the update.\n", expected);
        return 0;
    }
    return 1;
}

static int lab4(void)
{
    const size_t ids[] = {0, 1, 0, 2};  /* abac */
    float w[9] = {0}, grad[9];
    batch_gradient(ids, 4, 3, w, grad);
    if (!close_to(grad[0], 2.0f/9) || !close_to(grad[1], -1.0f/9) ||
        !close_to(grad[2], -1.0f/9)) {
        printf("First gradient row: [%.4f, %.4f, %.4f]. Expect [0.2222, -0.1111, -0.1111].\n",
               grad[0], grad[1], grad[2]);
        puts("Both occurrences of a contribute. Add them and divide by three pairs.");
        return 0;
    }
    update(w, grad, 9, 0.5f);
    if (!close_to(w[0], -1.0f/9) || !close_to(w[1], 1.0f/18)) {
        puts("Check update with a learning rate of 0.5.");
        return 0;
    }
    return train("abcdefg\n", 0.0131f, 0.002f) &&
           train("hello world! hello tiny gpt!\n", 0.6033f, 0.005f);
}

static int lab5(void)
{
    const size_t ids[] = {0, 1, 0, 2};
    float w[9] = {0.5f, -0.2f, 0.1f, 0.6f, 0.0f, -0.3f, 0, 0, 0};
    float original[9], grad[9], scratch[9];
    memcpy(original, w, sizeof w);
    batch_gradient(ids, 4, 3, w, grad);
    for (size_t i = 0; i < 9; ++i) {
        float estimate = numerical_gradient(ids, 4, 3, w, i, scratch);
        printf("w[%zu]  analytic % .6f  numerical % .6f\n", i, grad[i], estimate);
        if (memcmp(original, w, sizeof w) != 0) {
            puts("Restore each weight to its saved value before returning.");
            return 0;
        }
        if (!(fabsf(estimate - grad[i]) < 0.001f)) {
            puts("Check the two losses, the order of subtraction and the denominator.");
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    const char *which = argc == 1 ? "0" : argv[1];
    int all = strcmp(which, "all") == 0;
    if (argc > 2 || (!all && (strlen(which) != 1 || *which < '0' || *which > '5'))) {
        puts("Usage: ./tinygpt [0|1|2|3|4|5|all]");
        return 2;
    }
    int (*labs[])(void) = {lab0, lab1, lab2, lab3, lab4, lab5};
    for (int i = 0; i <= 5; ++i) {
        if (!all && i != *which - '0') {
            continue;
        }
        if (!labs[i]()) {
            printf("Lab %d needs work. See docs/labs/0%d.md\n", i, i);
            return 1;
        }
        printf("Lab %d passed.\n", i);
    }
    return 0;
}
