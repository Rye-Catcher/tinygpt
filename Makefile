CC            := gcc
CFLAGS        := -std=c11 -Wall -Wextra -Wpedantic -Isrc
DEBUG_FLAGS   := -g -O1 -fsanitize=address,undefined
RELEASE_FLAGS := -O3 -DNDEBUG
LDFLAGS       := -lm

SRC_DIR       := src
TEST_DIR      := tests
BUILD_DIR     := build

HEADERS       := $(wildcard $(SRC_DIR)/*.h)
LIB_SRCS      := $(filter-out $(SRC_DIR)/main.c, $(wildcard $(SRC_DIR)/*.c))
MAIN_SRC      := $(SRC_DIR)/main.c

TEST_SRCS     := $(wildcard $(TEST_DIR)/test_*.c)
TEST_BINS     := $(patsubst $(TEST_DIR)/%.c, $(BUILD_DIR)/%, $(TEST_SRCS))

TARGET        := tinygpt

.PHONY: all release test clean

all: $(TARGET)

$(TARGET): $(MAIN_SRC) $(LIB_SRCS) $(HEADERS)
	$(CC) $(CFLAGS) $(DEBUG_FLAGS) $(MAIN_SRC) $(LIB_SRCS) -o $(TARGET) $(LDFLAGS)

release: $(MAIN_SRC) $(LIB_SRCS) $(HEADERS)
	$(CC) $(CFLAGS) $(RELEASE_FLAGS) $(MAIN_SRC) $(LIB_SRCS) -o $(TARGET) $(LDFLAGS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_%: $(TEST_DIR)/test_%.c $(LIB_SRCS) $(HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(DEBUG_FLAGS) $< $(LIB_SRCS) -o $@ $(LDFLAGS)

test: $(TEST_BINS)
	@if [ -z "$(TEST_BINS)" ]; then \
		echo "No test files found matching $(TEST_DIR)/test_*.c"; \
		exit 1; \
	fi
	@for bin in $(TEST_BINS); do \
		echo "==> Running $$bin"; \
		./$$bin || exit 1; \
	done

clean:
	rm -rf $(TARGET) $(BUILD_DIR)
