ifeq ($(origin CXX), default)
CXX := clang++
endif
OBJCOPY ?= llvm-objcopy
OBJDUMP ?= llvm-objdump
PYTHON  ?= python3
HOSTCXX ?= clang++
LOCK    ?= /tmp/tt-device.lock
OUT     ?= build

CXXFLAGS := --target=riscv32-none-unknown-elf -march=rv32im_zicsr -mabi=ilp32 \
            -std=c++23 -Os -flto -DTT_DRAM_SWIZZLE -Wall -Wextra -Werror \
            -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit \
            -ffunction-sections -fno-jump-tables -msmall-data-limit=0 \
            -nostdlib -fuse-ld=lld -Wl,--gc-sections,--relax,--build-id=none \
            -Isrc -Iinclude -Iinclude/hw $(EXTRA)

HEADERS := $(wildcard include/*/*.hpp src/*/*.hpp)
COMMON := src/common/string.cpp src/common/noc.cpp
QUEUE := src/common/queue.cpp
LINK := linker/image.ld.in
DEPS := Makefile $(HEADERS) $(COMMON) $(LINK)
BINS    := $(OUT)/erisc.bin $(OUT)/dma0.bin $(OUT)/dma1.bin $(OUT)/cp.bin $(OUT)/worker.bin

IMAGES := $(BINS) $(BINS:.bin=.elf)
RUN := env PYTHONPATH=.. TT_LOCAL_FW=$(abspath $(OUT)) $(PYTHON)

.PHONY: all hashes clean test test-hw size asm bench bench-calls compare

all: $(BINS)
	@sha256sum $(BINS)

define BUILD_FW
	@mkdir -p $(OUT)
	@sed -e 's/@BASE@/$(2)/g' -e 's/@SIZE@/$(3)/g' $(LINK) > $(OUT)/$(1).ld
	$(CXX) $(CXXFLAGS) $(4) -T $(OUT)/$(1).ld $(5) $(COMMON) -o $(OUT)/$(1).elf
	$(OBJCOPY) --set-section-flags .data=contents,alloc,load,data -O binary $(OUT)/$(1).elf $(OUT)/$(1).bin
endef

$(OUT)/erisc.bin $(OUT)/erisc.elf &: src/erisc/main.cpp $(DEPS)
	$(call BUILD_FW,erisc,0x20000,0x1800,,src/erisc/main.cpp)

$(OUT)/dma0.bin $(OUT)/dma0.elf &: src/dma/main.cpp $(QUEUE) $(DEPS)
	$(call BUILD_FW,dma0,0x200,0x1600,-DDMA_ENGINE=0,src/dma/main.cpp $(QUEUE))

$(OUT)/dma1.bin $(OUT)/dma1.elf &: src/dma/main.cpp $(DEPS)
	$(call BUILD_FW,dma1,0x4000,0xc00,-DDMA_ENGINE=1,src/dma/main.cpp)

$(OUT)/cp.bin $(OUT)/cp.elf &: src/cp/main.cpp $(QUEUE) $(DEPS)
	$(call BUILD_FW,cp,0x200,0x1400,,src/cp/main.cpp $(QUEUE))

# Preserve t1..t6 (x6, x7, x28..x31) across all worker firmware calls (ILP32 already preserves s0..s11, gp, tp, sp):
# every generated RV32 routine gets 17 call-surviving GPRs (t1..t6, s1..s11) with zero call-clobber regalloc.
# (-fno-lto prevents LTO fastcc from assigning reserved t1..t6 as internal argument registers.)
WORKER_ABI := -fno-lto -ffixed-x6 -ffixed-x7 -ffixed-x28 -ffixed-x29 -ffixed-x30 -ffixed-x31

# Unified worker image (runtime + NoC library) at WORKER_BASE..FLAG_STAGE.
# loops.cpp gets every register: worker/main.cpp's fw_stream entry saves/restores t1..t6 once per call.
$(OUT)/worker.bin $(OUT)/worker.elf &: src/worker/main.cpp src/worker/services.inc src/worker/loops.cpp $(DEPS)
	@mkdir -p $(OUT)
	$(CXX) $(filter-out -flto -nostdlib -fuse-ld=lld -Wl%,$(CXXFLAGS)) -O2 -c src/worker/loops.cpp -o $(OUT)/loops.o
	$(call BUILD_FW,worker,0x200,0x4200,$(WORKER_ABI) -DWORKER_FW -O2,src/worker/main.cpp $(OUT)/loops.o)

hashes: $(BINS)
	@$(PYTHON) -c 'import hashlib, pathlib; print({n: hashlib.sha256(pathlib.Path("$(OUT)", n).read_bytes()).hexdigest() for n in ("erisc.bin", "dma0.bin", "dma1.bin", "cp.bin", "worker.bin")})'

$(OUT)/unit: tests/unit.cpp $(HEADERS) Makefile
	@mkdir -p $(OUT)
	$(HOSTCXX) -std=c++23 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  -DTT_DRAM_SWIZZLE -Iinclude -Isrc $< -o $@

test: $(IMAGES) $(OUT)/unit
	ASAN_OPTIONS=$${ASAN_OPTIONS:-detect_leaks=0} $(OUT)/unit
	$(RUN) tests/verify.py $(OUT) --cxx $(CXX)
	$(RUN) -m unittest discover -s ../tests -p test_kernel_abi.py

size: $(IMAGES)
	$(RUN) tests/verify.py $(OUT)

asm: $(IMAGES)
	@set -e; for elf in $(BINS:.bin=.elf); do \
	  $(OBJDUMP) -d -C --mattr=+m --no-show-raw-insn $$elf > $${elf%.elf}.asm; \
	done

test-hw: $(BINS)
	flock $(LOCK) $(RUN) tests/hardware.py

bench-calls: $(BINS)
	flock $(LOCK) $(RUN) bench_calls.py $(ARGS)

bench: $(BINS)
	flock $(LOCK) $(RUN) bench.py $(ARGS)

compare: $(BINS)
	@test -n "$(BASELINE)" || { echo 'Set BASELINE to a directory of original images'; exit 1; }
	flock $(LOCK) $(RUN) compare.py "$(BASELINE)" "$(OUT)" $(ARGS)

clean:
	rm -rf $(OUT)
