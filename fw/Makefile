ifeq ($(origin CXX), default)
CXX := clang++
endif
OBJCOPY ?= llvm-objcopy
OUT     ?= build

CXXFLAGS := --target=riscv32-none-unknown-elf -march=rv32im_zicsr -mabi=ilp32 \
            -std=c++23 -Os -flto -DTT_DRAM_SWIZZLE -Wall -Wextra -Werror \
            -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit \
            -ffunction-sections -fno-jump-tables -msmall-data-limit=0 \
            -nostdlib -fuse-ld=lld -Wl,--gc-sections,--relax,--build-id=none \
            -Isrc $(EXTRA)

HEADERS := $(wildcard src/*.hpp)
BINS    := $(OUT)/erisc.bin $(OUT)/dma0.bin $(OUT)/dma1.bin $(OUT)/cp.bin $(OUT)/worker.bin

.PHONY: all hashes clean

all: $(BINS)
	@sha256sum $(BINS)

define BUILD_FW
	@mkdir -p $(OUT)
	@sed -e 's/@BASE@/$(2)/g' -e 's/@SIZE@/$(3)/g' src/link.ld.in > $(OUT)/$(1).ld
	$(CXX) $(CXXFLAGS) $(4) -T $(OUT)/$(1).ld src/$(5) src/noc.cpp -o $(OUT)/$(1).elf
	$(OBJCOPY) --set-section-flags .data=contents,alloc,load,data -O binary $(OUT)/$(1).elf $(OUT)/$(1).bin
endef

$(OUT)/erisc.bin: src/erisc.cpp src/noc.cpp src/link.ld.in $(HEADERS)
	$(call BUILD_FW,erisc,0x20000,0x8000,,erisc.cpp)

$(OUT)/dma0.bin: src/dma.cpp src/noc.cpp src/link.ld.in $(HEADERS)
	$(call BUILD_FW,dma0,0x200,0x3e00,-DDMA_ENGINE=0,dma.cpp)

$(OUT)/dma1.bin: src/dma.cpp src/noc.cpp src/link.ld.in $(HEADERS)
	$(call BUILD_FW,dma1,0x4000,0x4000,-DDMA_ENGINE=1,dma.cpp)

$(OUT)/cp.bin: src/cp.cpp src/noc.cpp src/link.ld.in $(HEADERS)
	$(call BUILD_FW,cp,0x200,0x3e00,,cp.cpp)

# Preserve t1..t6 (x6, x7, x28..x31) across all worker firmware calls (ILP32 already preserves s0..s11, gp, tp, sp):
# every generated RV32 routine gets 17 call-surviving GPRs (t1..t6, s1..s11) with zero call-clobber regalloc.
# (-fno-lto prevents LTO fastcc from assigning reserved t1..t6 as internal argument registers.)
WORKER_ABI := -fno-lto -ffixed-x6 -ffixed-x7 -ffixed-x28 -ffixed-x29 -ffixed-x30 -ffixed-x31

# Unified worker image (runtime + NoC library) at WORKER_BASE..FLAG_STAGE.
# loops.cpp gets every register: worker.cpp's fw_stream entry saves/restores t1..t6 once per call.
$(OUT)/worker.bin: src/worker.cpp src/loops.cpp src/noc.cpp src/link.ld.in $(HEADERS)
	@mkdir -p $(OUT)
	$(CXX) $(filter-out -flto -nostdlib -fuse-ld=lld -Wl%,$(CXXFLAGS)) -O2 -c src/loops.cpp -o $(OUT)/loops.o
	$(call BUILD_FW,worker,0x200,0x4600,$(WORKER_ABI) -DWORKER_FW -O2,worker.cpp $(OUT)/loops.o)

hashes: $(BINS)
	@python3 -c 'import hashlib, pathlib; print({n: hashlib.sha256(pathlib.Path("$(OUT)", n).read_bytes()).hexdigest() for n in ("erisc.bin", "dma0.bin", "dma1.bin", "cp.bin", "worker.bin")})'

clean:
	rm -rf $(OUT)
