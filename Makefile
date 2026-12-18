CC := gcc
CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -g -O1
SOURCES := $(wildcard src/*.c)
HEADERS := $(wildcard src/*.h)
LABS := lab0 lab1 lab2 lab3 lab4 lab5

.PHONY: all $(LABS) test sanitize release clean
all: tinygpt

tinygpt: $(SOURCES) $(HEADERS) Makefile
	$(CC) $(CFLAGS) $(SOURCES) -o $@ -lm

$(LABS): tinygpt
	@./tinygpt $(@:lab%=%)

test: tinygpt
	@./tinygpt all

sanitize: $(SOURCES) $(HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) -fsanitize=address,undefined $(SOURCES) -o build/check -lm
	@./build/check $(or $(LAB),all)

release: $(SOURCES) $(HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) -O3 -DNDEBUG $(SOURCES) -o build/tinygpt -lm

clean:
	rm -f tinygpt build/check build/tinygpt build/nn build/nn-check

# The neural network exercises reuse the softmax from Lab 3.
NN_LABS := lab6 lab7 lab8 lab9 lab10 lab11 lab12
EXPERIMENTS := view linear hidden evaluate context
NN_SRC := $(wildcard nn/*.c) src/03_loss.c
NN_DEPS := $(NN_SRC) nn/nn.h src/labs.h Makefile

.PHONY: $(NN_LABS) $(EXPERIMENTS) nn-test nn-sanitize mnist
build/nn: $(NN_DEPS)
	@mkdir -p build
	$(CC) $(CFLAGS) -Isrc $(NN_SRC) -o $@ -lm

$(NN_LABS): build/nn
	@./build/nn $(@:lab%=%)

nn-test: build/nn
	@./build/nn all

nn-sanitize: $(NN_DEPS)
	@mkdir -p build
	$(CC) $(CFLAGS) -Isrc -fsanitize=address,undefined $(NN_SRC) -o build/nn-check -lm
	@./build/nn-check $(or $(LAB),all)

mnist:
	@sh nn/download.sh

$(EXPERIMENTS): build/nn
	@./build/nn $@

view: lab9
linear hidden evaluate: lab6 lab7 lab9 lab10
hidden evaluate: lab8 lab11
evaluate: lab12
context: lab6 lab7 lab8 lab10 lab11 lab12
