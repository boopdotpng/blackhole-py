ifeq ($(origin CXX), default)
CXX := clang++
endif
OBJCOPY ?= llvm-objcopy
OBJDUMP ?= llvm-objdump
PYTHON  ?= python3
OUT     ?= build

CXXFLAGS := --target=riscv32-none-unknown-elf -march=rv32im_zicsr -mabi=ilp32 \
            -std=c++23 -Os -flto -DTT_DRAM_SWIZZLE -Wall -Wextra -Werror \
            -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit \
            -ffunction-sections -fno-jump-tables -msmall-data-limit=0 \
            -nostdlib -fuse-ld=lld -Wl,--gc-sections,--relax,--build-id=none \
            -I. $(EXTRA)

HEADERS := $(wildcard *.hpp)
COMMON  := noc.cpp
QUEUE   := queue.cpp
LINK    := image.ld.in
DEPS    := Makefile $(HEADERS) $(COMMON) $(LINK)
BINS    := $(OUT)/erisc.bin $(OUT)/dma0.bin $(OUT)/dma1.bin $(OUT)/cp.bin $(OUT)/worker.bin $(OUT)/x280.bin $(OUT)/x280_aux.bin $(OUT)/rnmi.bin
IMAGES  := $(OUT)/erisc.bin $(OUT)/dma0.bin $(OUT)/dma1.bin $(OUT)/cp.bin $(OUT)/worker.bin \
           $(OUT)/erisc.elf $(OUT)/dma0.elf $(OUT)/dma1.elf $(OUT)/cp.elf $(OUT)/worker.elf

X280_CXXFLAGS := --target=riscv64-none-unknown-elf -march=rv64gcv -mabi=lp64d -mcmodel=medany \
                 -std=c++23 -O2 -DTT_DRAM_SWIZZLE -Wall -Wextra -Werror \
                 -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables \
                 -fno-threadsafe-statics -fno-use-cxa-atexit -nostdlib \
                 -fuse-ld=lld -Wl,--gc-sections,--build-id=none -I. $(EXTRA)
RUN     := env PYTHONPATH=.. TT_LOCAL_FW=$(abspath $(OUT)) $(PYTHON)

.PHONY: all hashes verify size asm clean

all: $(BINS)
	@sha256sum $(BINS)

define BUILD_FW
	@mkdir -p $(OUT)
	@sed -e 's/@BASE@/$(2)/g' -e 's/@SIZE@/$(3)/g' $(LINK) > $(OUT)/$(1).ld
	$(CXX) $(CXXFLAGS) $(4) -T $(OUT)/$(1).ld $(5) $(COMMON) -o $(OUT)/$(1).elf
	$(OBJCOPY) --set-section-flags .data=contents,alloc,load,data -O binary $(OUT)/$(1).elf $(OUT)/$(1).bin
endef

$(OUT)/erisc.bin $(OUT)/erisc.elf &: erisc.cpp $(DEPS)
	$(call BUILD_FW,erisc,0x20000,0x1800,,erisc.cpp)

$(OUT)/dma0.bin $(OUT)/dma0.elf &: dma.cpp $(QUEUE) $(DEPS)
	$(call BUILD_FW,dma0,0x200,0x1600,-DDMA_ENGINE=0,dma.cpp $(QUEUE))

$(OUT)/dma1.bin $(OUT)/dma1.elf &: dma.cpp $(DEPS)
	$(call BUILD_FW,dma1,0x4000,0xc00,-DDMA_ENGINE=1,dma.cpp)

$(OUT)/cp.bin $(OUT)/cp.elf &: cp.cpp $(QUEUE) $(DEPS)
	$(call BUILD_FW,cp,0x200,0x1400,,cp.cpp $(QUEUE))

# Preserve t1..t6 (x6, x7, x28..x31) across all worker firmware calls (ILP32 already preserves s0..s11, gp, tp, sp):
# every generated RV32 routine gets 17 call-surviving GPRs (t1..t6, s1..s11) with zero call-clobber regalloc.
# (-fno-lto prevents LTO fastcc from assigning reserved t1..t6 as internal argument registers.)
WORKER_ABI := -fno-lto -ffixed-x6 -ffixed-x7 -ffixed-x28 -ffixed-x29 -ffixed-x30 -ffixed-x31

# Unified worker image (runtime + NoC library) at WORKER_BASE..FLAG_STAGE.
$(OUT)/worker.bin $(OUT)/worker.elf &: worker.cpp worker_services.hpp $(DEPS)
	$(call BUILD_FW,worker,0x200,0x4200,$(WORKER_ABI) -O2,worker.cpp)

# X280 L2CPU unified CQ + DMA + Sampler firmware (RV64GCV) and 58B RNMI hot-reload stub.
$(OUT)/x280.bin $(OUT)/x280.elf &: x280.cpp x280_sampler.hpp x280.ld abi.hpp Makefile
	@mkdir -p $(OUT)
	$(CXX) $(X280_CXXFLAGS) -T x280.ld x280.cpp -o $(OUT)/x280.elf
	$(OBJCOPY) -O binary $(OUT)/x280.elf $(OUT)/x280.bin

$(OUT)/x280_aux.bin $(OUT)/x280_aux.elf &: x280_aux.cpp x280_aux.ld abi.hpp Makefile
	@mkdir -p $(OUT)
	$(CXX) $(X280_CXXFLAGS) -T x280_aux.ld x280_aux.cpp -o $(OUT)/x280_aux.elf
	$(OBJCOPY) -O binary $(OUT)/x280_aux.elf $(OUT)/x280_aux.bin

$(OUT)/rnmi.bin: rnmi.S Makefile
	@mkdir -p $(OUT)
	$(CXX) --target=riscv64-none-unknown-elf -march=rv64gc -mabi=lp64d -nostdlib -c rnmi.S -o $(OUT)/rnmi.o
	$(OBJCOPY) -O binary -j .text $(OUT)/rnmi.o $(OUT)/rnmi.bin

hashes: $(BINS)
	@$(PYTHON) -c 'import hashlib, pathlib; print({n: hashlib.sha256(pathlib.Path("$(OUT)", n).read_bytes()).hexdigest() for n in ("erisc.bin", "dma0.bin", "dma1.bin", "cp.bin", "worker.bin")})'

verify: $(IMAGES)
	$(RUN) verify.py $(OUT) --cxx $(CXX)

size: $(IMAGES)
	$(RUN) verify.py $(OUT)

asm: $(IMAGES)
	@set -e; for elf in $(BINS:.bin=.elf); do \
	  $(OBJDUMP) -d -C --mattr=+m --no-show-raw-insn $$elf > $${elf%.elf}.asm; \
	done

clean:
	rm -rf $(OUT)
