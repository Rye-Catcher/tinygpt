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
	rm -f tinygpt build/check build/tinygpt
