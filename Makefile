## build the passive sibling against a core checkout at the pin.
##
## Written by Aaron Girard, Center for Wave Phenomena,
## Colorado School of Mines, September 2026.
## Updated December 2026.
##
## Copyright 2026 The gabbro authors
##
## SPDX-License-Identifier: Apache-2.0
## SPDX-FileCopyrightText: 2026 The gabbro authors
## Provenance: original work.

## ADR 0014: the core is the tooling's single home, and this build is
## a consumer of it. CORE points at a checkout of the core repo at
## the pin meta/CORE_PIN names, one line: the tag, a space, and the
## full sha the tag resolves to (ci checks the sha out into
## build-core/ and make core-pin holds the tag to it; locally point
## CORE at your integration checkout). the sibling
## compiles the core's libgb, cli layer, and vendored fft from that
## checkout, its own generated registry (src/cli/tools.c, from the
## core's codegen with --root), and its tools.
##
## usage:
##     make CORE=<core checkout>       build (default CORE=build-core;
##                                     a changed CORE needs make clean
##                                     first, the .d files name the old)
##     make gen                        regenerate the registry
##     make check                      registry current, per the core gate
##     make core-pin                   CORE is at the pin's sha, and the
##                                     pin's tag resolves to it there
##     make test                       build, then run the anchors (a
##                                     CORE off the pin is warned about)
##     make core-tools                 build the core's own tools too,
##                                     linked into $(BUILD) for examples
##     make examples                   run every tool.toml example
##     make exampleflows               run every flow under examples/
##                                     through the core's gate
##     make GB_WITH_CUDA=1             also compile the .cu backends with
##                                     nvcc (default BUILD=build-cuda);
##                                     CUDA_ARCH= the cubins, CUDA_PTX=
##                                     the PTX (their highest), and
##                                     CUDA_LIBDIR= the runtime's lib
##     make agreement                  the cuda build, then the anchors
##                                     with A7, the cpu/gpu agreement gate
##     make clean

CC     ?= cc
PYTHON ?= python3
CORE   ?= build-core
WERROR ?=

## a CORE that is not a core checkout fails here by name (the
## 2026-10-10 review, G7), before the sed below would print its own
## errors; make clean needs no core.
ifeq (,$(filter clean,$(MAKECMDGOALS)))
ifeq (,$(wildcard $(CORE)/meta/project.toml))
$(error set CORE=<core checkout>: '$(CORE)' holds no meta/project.toml; check out the core at the pin meta/CORE_PIN names (README.md, Building))
endif
endif

## the device story: GB_WITH_CUDA=1 compiles every tool's .cu with
## nvcc, links the cuda runtime, and defines GB_WITH_CUDA for the C
## (which turns --describe's cuda_built true and installs the probe).
## without it the build is exactly the cpu build. the toolchain is the
## 12.x line (core docs/design/cuda-toolchain-pin.md): sm_70 for the
## V100s, sm_75 for the development card, sm_80 for the A100s, and
## beside those cubins the PTX of the highest (CUDA_PTX), which the
## driver compiles at load for a newer card, the H100 (sm_90) among
## them (the outside review of 2026-12-01). nvcc's host side is c++,
## so the cuda build needs g++ (or another c++ compiler) beside
## nvcc; without one gcc fails with "cannot execute 'cc1plus'" (the
## 2026-10-10 review, U3). NVCCFLAGS= on the command line adds to
## the flags below, and CUDA_LIBDIR names the runtime's directory
## when it is not $(CUDA_HOME)/lib64 (a conda or pixi toolkit has
## lib).
GB_WITH_CUDA ?=
NVCC         ?= nvcc
CUDA_ARCH    ?= 70 75 80
ifeq ($(GB_WITH_CUDA),1)
BUILD ?= build-cuda
else
BUILD ?= build
endif

WARN  = -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wstrict-prototypes
OPT  ?= -O2 -g
CSTD  = -std=c99

ifeq ($(WERROR),1)
WARN += -Werror
endif

CPPFLAGS += -I$(CORE)/src/libgb/include -I$(CORE)/src/libgb \
            -I$(CORE)/third_party -I$(CORE)/src/cli -Isrc/cli \
            -D_FILE_OFFSET_BITS=64
CPPFLAGS += -MMD -MP
ifeq ($(shell uname -s),Darwin)
CPPFLAGS += -D_DARWIN_C_SOURCE
else
CPPFLAGS += -D_XOPEN_SOURCE=700
endif

CFLAGS += $(CSTD) $(OPT) $(WARN)
LDLIBS += -lm

ifeq ($(GB_WITH_CUDA),1)
CUDA_HOME   ?= $(shell dirname $$(dirname $$(command -v $(NVCC))))
CUDA_LIBDIR ?= $(CUDA_HOME)/lib64
CUDA_PTX    ?= $(shell printf '%s\n' $(CUDA_ARCH) | sort -n | tail -n 1)
CPPFLAGS    += -DGB_WITH_CUDA
NVCC_BASE    = -O2 -g -std=c++14 -Wno-deprecated-gpu-targets \
               $(foreach a,$(CUDA_ARCH),-gencode arch=compute_$(a),code=sm_$(a)) \
               -gencode arch=compute_$(CUDA_PTX),code=compute_$(CUDA_PTX) \
               -Xcompiler -Wall,-Wextra$(if $(findstring 1,$(WERROR)),$(comma)-Werror,)
LDLIBS      += -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -lcufft -lcudart -lstdc++
endif
comma = ,

## the project name and cli prefix are the core's, read from its one
## file that states them, exactly as the core build reads them.
META        = $(CORE)/meta/project.toml
ifneq (,$(wildcard $(META)))
PROJ_NAME  := $(shell sed -n 's/^name[ 	]*=[ 	]*"\([^"]*\)".*/\1/p'       $(META))
CLI_PREFIX := $(shell sed -n 's/^cli_prefix[ 	]*=[ 	]*"\([^"]*\)".*/\1/p' $(META))
endif
NAME_DEFS   = -DGB_NAME='"$(PROJ_NAME)"' -DGB_CLI_PREFIX='"$(CLI_PREFIX)"'

CORE_SRC = $(CORE)/src/libgb/dict.c  \
           $(CORE)/src/libgb/error.c \
           $(CORE)/src/libgb/file.c  \
           $(CORE)/src/libgb/fmt.c   \
           $(CORE)/src/libgb/hdr.c   \
           $(CORE)/third_party/pocketfft/pocketfft.c \
           $(CORE)/src/cli/gbcli.c   \
           $(CORE)/src/cli/gbexpr.c  \
           $(CORE)/src/cli/gbutil.c

include src/cli/tools.mk

## a tool is every .c in its directory: main.c and, for a tool with
## two backends (the device story), the cpu backend beside it.
OWN_SRC = src/cli/main.c src/cli/tools.c \
          $(foreach t,$(TOOL_NAMES),$(wildcard tools/$(t)/*.c))
CU_SRC  =
ifeq ($(GB_WITH_CUDA),1)
CU_SRC  = src/cli/cuda_probe.cu \
          $(foreach t,$(TOOL_NAMES),$(wildcard tools/$(t)/*.cu))
endif

CORE_OBJ = $(CORE_SRC:$(CORE)/%.c=$(BUILD)/core/%.o)
OWN_OBJ  = $(OWN_SRC:%.c=$(BUILD)/%.o) $(CU_SRC:%.cu=$(BUILD)/%.o)

BIN  = $(BUILD)/$(CLI_PREFIX)passive
LINK = $(TOOL_NAMES:%=$(BUILD)/$(CLI_PREFIX)%)

.PHONY: all gen check core-pin test agreement core-tools examples \
        exampleflows fixtures clean

all: $(BIN) $(LINK)

$(BIN): $(CORE_OBJ) $(OWN_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CORE_OBJ) $(OWN_OBJ) $(LDLIBS) -o $@

$(LINK): $(BIN)
	@ln -sf $(CLI_PREFIX)passive $@

$(BUILD)/core/%.o: $(CORE)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(NAME_DEFS) $(CFLAGS) \
	    $(if $(findstring pocketfft,$<),-Wno-conversion) -c $< -o $@

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(NAME_DEFS) $(CFLAGS) -c $< -o $@

## nvcc takes the -I and -D flags and its own dependency switch; the
## host side is c++, so the c99 flags stay off it. the caller's
## NVCCFLAGS come after the Makefile's own, which a command-line
## NVCCFLAGS= would otherwise replace whole.
$(BUILD)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(filter -I% -D%,$(CPPFLAGS)) $(NAME_DEFS) $(NVCC_BASE) \
	    $(NVCCFLAGS) -MMD -c $< -o $@

## the registry is generated by the core's codegen against this tree
## (ADR 0014: no script copies), and the check is the same gate the
## core runs on itself.
gen:
	@$(PYTHON) -B $(CORE)/scripts/codegen.py --root .

check:
	@$(PYTHON) -B $(CORE)/scripts/codegen.py --root . --check

## the core pin (c04, the core's 2026-09-26 review): the tag names the
## pin and the sha fixes it, so a moved tag fails here, naming both
## shas, and so does a CORE that is not at the sha. every ci job that
## checks out the core runs it first. to move the pin, write the new
## tag and git rev-parse <tag>^{commit} on the one line.
PIN_FILE ?= meta/CORE_PIN

core-pin:
	@set -- $$(cat $(PIN_FILE)); \
	if [ $$# -ne 2 ] || ! echo "$$2" | grep -Eqx '[0-9a-f]{40}'; then \
	    echo "core-pin: $(PIN_FILE) is one line, the tag and its" \
	         "40-hex sha; it holds: $$*" >&2; exit 1; fi; \
	tag=$$1; sha=$$2; \
	git -C $(CORE) rev-parse --git-dir >/dev/null 2>&1 || \
	    { echo "core-pin: $(CORE) is not a git checkout; check out the" \
	           "core at $$tag ($$sha) and pass CORE=<that checkout>" >&2; \
	      exit 1; }; \
	got=$$(git -C $(CORE) rev-parse -q --verify "refs/tags/$$tag^{commit}") || \
	    { echo "core-pin: $(CORE) has no tag $$tag;" \
	           "$(PIN_FILE) pins it at $$sha" >&2; exit 1; }; \
	head=$$(git -C $(CORE) rev-parse HEAD) || exit 1; \
	if [ "$$got" != "$$sha" ]; then \
	    echo "core-pin: the tag $$tag resolves to $$got, but" \
	         "$(PIN_FILE) pins $$sha" >&2; exit 1; fi; \
	if [ "$$head" != "$$sha" ]; then \
	    echo "core-pin: $(CORE) is at $$head, but $(PIN_FILE) pins" \
	         "$$sha ($$tag)" >&2; exit 1; fi; \
	echo "core-pin: $(CORE) is at $$sha, the commit $$tag names"

## the anchors of docs/specs/xcorr-v1.md, against numpy references:
## the correlator's A1 to A7, then the ellipticity consumer's E1, E2,
## then the hvsr port's H1 to H4 (docs/specs/hvsr-v1.md), then the
## array beams' B1 to B7 (docs/specs/array-beams-v1.md); then the ci
## contract (tests/test_ci.py): the core pin, the venv per job, the
## sign-off check, and the cuda build line. a CORE off the pin is
## warned about first, not refused (the 2026-10-10 review, G10): the
## anchors are allowed to run against an integration checkout, but
## never silently.
test: all
	@$(MAKE) -s core-pin CORE=$(CORE) PIN_FILE=$(PIN_FILE) >/dev/null 2>&1 || \
	    echo "test: warning: $(CORE) is not at the pin $(PIN_FILE) names;" \
	         "the anchors run against it anyway (make core-pin says why)" >&2
	@$(PYTHON) -B tests/test_xcorr.py --build $(BUILD) --core $(CORE)
	@$(PYTHON) -B tests/test_ellipticity.py --build $(BUILD) --core $(CORE)
	@$(PYTHON) -B tests/test_hvsr.py --build $(BUILD) --core $(CORE)
	@$(PYTHON) -B tests/test_arraybeam.py --build $(BUILD) --core $(CORE)
	@$(PYTHON) -B tests/test_ci.py --core $(CORE)

## A7, H5 and B8, the cpu/gpu agreement gates (xcorr spec sect. 6,
## hvsr spec sect. 3, array-beams spec sect. 4): the cuda build, then
## the three suites against it, which run the gate when a card is
## present and say out loud when they skip.
agreement:
	@$(MAKE) CORE=$(CORE) GB_WITH_CUDA=1 BUILD=build-cuda all
	@$(PYTHON) -B tests/test_xcorr.py --build build-cuda --core $(CORE) \
	    --require-cuda
	@$(PYTHON) -B tests/test_hvsr.py --build build-cuda --core $(CORE) \
	    --require-cuda
	@$(PYTHON) -B tests/test_arraybeam.py --build build-cuda --core $(CORE) \
	    --require-cuda

## the core's own tools, built in the core checkout and linked here so
## the examples (which pipe through spike, fft1, disfil) find one PATH.
core-tools:
	@$(MAKE) -C $(CORE) tools
	@mkdir -p $(BUILD)
	@for t in $(CORE)/build-make/$(CLI_PREFIX)*; do \
	    ln -sf $$(cd $$(dirname $$t) && pwd)/$$(basename $$t) \
	           $(BUILD)/$$(basename $$t); done

examples: all core-tools
	@$(PYTHON) -B $(CORE)/scripts/test_examples.py --root . --build $(BUILD)

## every flow under examples/ through the core's own gate (its
## test_examples.py --flows, never a copy): copied, planned, run,
## held to its check.py, planned idle, and rerun apart by gb repro;
## the self-test first proves the gate can fail. --build is the
## core's build-make, which holds gb and the core's tools, and the
## gate puts it first on PATH; this build goes on PATH before the
## gate runs, so gbxcorr, gbhvsr and gbellipticity are found behind
## it. the examples need numpy and matplotlib, and the gate skips
## out loud without them.
FLOW_GATE = PATH="$(abspath $(BUILD)):$$PATH" $(PYTHON) -B \
            $(CORE)/scripts/test_examples.py --build $(CORE)/build-make

exampleflows: all core-tools
	@$(FLOW_GATE) --self-test
	@$(FLOW_GATE) --flows examples

## the core's 2026-09-26 review sect. 4.9: an independent line for the
## transcribed references of xcorr (A1, A6), ellipticity (E2) and hvsr
## (H2, H4). the review's fixtures f18 to f20 hold each tool to an
## analytic answer; they run from the core checkout at the pin.
FIXTURES = $(CORE)/tests/reviews/2026-09-26/numerics
fixtures: all core-tools
	@for f in $(FIXTURES)/f18_*.py $(FIXTURES)/f19_*.py $(FIXTURES)/f20_*.py; do \
	    $(PYTHON) -B $$f --build $(CORE)/build-make --passive $(BUILD) \
	        || exit 1; done
	@echo "fixtures: f18 to f20 agree with their tools"

clean:
	rm -rf $(BUILD)

-include $(CORE_OBJ:.o=.d) $(OWN_OBJ:.o=.d)
