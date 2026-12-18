#include "labs.h"
#include <stdio.h>

size_t count_char(const char *text, char wanted)
{
    size_t count = 0;
    for (size_t i = 0; text[i] != '\0'; ++i) {
        if (text[i] == wanted) {
            ++count;
        }
    }
    return count;
}

void show_counts(void)
{
    const char text[] = "abac";  /* Experiment: change this to "aaabac". */
    printf("Text: %s\n", text);
    printf("a: %zu\n", count_char(text, 'a'));
    printf("b: %zu\n", count_char(text, 'b'));
    printf("c: %zu\n", count_char(text, 'c'));
    /* Try printing the fraction of letters that are 'a' here. */
}
