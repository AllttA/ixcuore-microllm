# IXCuore MicroLLM: desktop build and tests. The PSP build is platforms/psp/Makefile (needs PSPDEV).
#   make              build/microllm (release, -O2)
#   make test         C unit tests under AddressSanitizer + UndefinedBehaviorSanitizer
#   make psp          platforms/psp/EBOOT.PBP (psp-config must be on PATH)
CC ?= cc
CFLAGS ?= -O2
WARN = -std=c11 -Wall -Wextra -Wpedantic -Werror -Wshadow -Wstrict-prototypes
INC = -Iinclude
SRC = src/lm.c src/gemv.c src/tokenizer.c src/generate.c
SAN = -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
TESTS = build/test_gemv build/test_lm build/test_tokenizer build/test_generate build/test_load_fuzz build/test_size_guard

.PHONY: all test psp clean
all: build/microllm

build:
	mkdir -p build

build/microllm: platforms/desktop/microllm.c $(SRC) include/microllm/*.h | build
	$(CC) $(CFLAGS) $(WARN) $(INC) platforms/desktop/microllm.c $(SRC) -lm -o $@

build/microllm_asan: platforms/desktop/microllm.c $(SRC) include/microllm/*.h | build
	$(CC) $(SAN) $(WARN) $(INC) platforms/desktop/microllm.c $(SRC) -lm -o $@

build/test_%: tests/c/test_%.c $(SRC) include/microllm/*.h | build
	$(CC) $(SAN) $(WARN) $(INC) $< $(SRC) -lm -o $@

# The loader test again with a 1 GiB size limit, below the 2 GiB allocation cap of the test run, so
# that the size guard itself is what refuses (on the PSP the limit is half the 32-bit address space)
build/test_size_guard: tests/c/test_load_fuzz.c $(SRC) include/microllm/*.h | build
	$(CC) $(SAN) $(WARN) $(INC) -DLM_SIZE_LIMIT=0x3fffffffULL $< $(SRC) -lm -o $@

build/minimal: examples/minimal.c $(SRC) include/microllm/*.h | build
	$(CC) $(SAN) $(WARN) $(INC) examples/minimal.c $(SRC) -lm -o $@

test: $(TESTS) build/microllm_asan build/minimal
	@set -e; for t in $(TESTS); do echo "== $$t"; ASAN_OPTIONS=allocator_may_return_null=1:max_allocation_size_mb=2048 ./$$t; done
	@echo "== examples/minimal.c on a random int8 model"
	@./build/microllm_asan random build/random_q8.bin --size 1 --q8 --group 32 && ./build/minimal build/random_q8.bin "t5 t9" >/dev/null
	@echo "all C tests passed"

psp:
	$(MAKE) -C platforms/psp

clean:
	rm -rf build
	$(MAKE) -C platforms/psp clean 2>/dev/null || true
