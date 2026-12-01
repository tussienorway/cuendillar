CC ?= gcc
UNAME_M := $(shell uname -m)

CFLAGS := -O3 -fPIC -shared -std=c99 -Wall -Wextra -Werror
ifeq ($(UNAME_M),x86_64)
  # Strict 2009-2010 Core 2 baseline: SSE2 only (no SSSE3, SSE4.x, POPCNT, or AVX)
  CFLAGS += -msse2 -mno-ssse3 -mno-sse4.1 -mno-sse4.2 -mno-popcnt -mno-avx -mno-avx2
endif

SRC := src/c/cuendillar_core.c
OUT := src/cuendillar/libcuendillar.so

.PHONY: all clean

all: $(OUT)

$(OUT): $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CC) $(CFLAGS) -o $(OUT) $(SRC)

clean:
	rm -f $(OUT)
