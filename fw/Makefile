ifeq ($(origin CC), default)
CC := clang
endif
OBJCOPY ?= llvm-objcopy
OUT     ?= build

CFLAGS := --target=riscv32-none-unknown-elf -march=rv32im_zicsr -mabi=ilp32 \
          -Os -flto -DTT_DRAM_SWIZZLE -Wall -Wextra -Werror \
          -ffunction-sections -fno-jump-tables -msmall-data-limit=0 \
          -nostdlib -fuse-ld=lld -Wl,--gc-sections,--relax,--build-id=none \
          -Isrc $(EXTRA)

HEADERS := $(wildcard src/*.h)
BINS    := $(OUT)/erisc.bin $(OUT)/dma0.bin $(OUT)/dma1.bin $(OUT)/cp.bin $(OUT)/worker.bin $(OUT)/lib.bin

.PHONY: all hashes clean

all: $(BINS)
	@sha256sum $(BINS)

define BUILD_FW
	@mkdir -p $(OUT)
	@sed -e 's/@BASE@/$(2)/g' -e 's/@SIZE@/$(3)/g' src/link.ld.in > $(OUT)/$(1).ld
	$(CC) $(CFLAGS) $(4) -T $(OUT)/$(1).ld src/$(5) src/noc.c -o $(OUT)/$(1).elf
	$(OBJCOPY) --set-section-flags .data=contents,alloc,load,data -O binary $(OUT)/$(1).elf $(OUT)/$(1).bin
endef

$(OUT)/erisc.bin: src/erisc.c src/noc.c src/link.ld.in $(HEADERS)
	$(call BUILD_FW,erisc,0x20000,0x8000,,erisc.c)

$(OUT)/dma0.bin: src/dma.c src/noc.c src/link.ld.in $(HEADERS)
	$(call BUILD_FW,dma0,0x200,0x3e00,-DDMA_ENGINE=0,dma.c)

$(OUT)/dma1.bin: src/dma.c src/noc.c src/link.ld.in $(HEADERS)
	$(call BUILD_FW,dma1,0x4000,0x4000,-DDMA_ENGINE=1,dma.c)

$(OUT)/cp.bin: src/cp.c src/noc.c src/link.ld.in $(HEADERS)
	$(call BUILD_FW,cp,0x200,0x3e00,,cp.c)

# Preserve t1..t6 (x6, x7, x28..x31) across all worker firmware calls (ILP32 already preserves s0..s11, gp, tp, sp):
# every generated RV32 routine gets 17 call-surviving GPRs (t1..t6, s1..s11) with zero call-clobber regalloc or runtime save/restore.
# (-fno-lto prevents LTO fastcc from assigning reserved t1..t6 as internal argument registers.)
WORKER_ABI := -fno-lto -ffixed-x6 -ffixed-x7 -ffixed-x28 -ffixed-x29 -ffixed-x30 -ffixed-x31

$(OUT)/worker.bin: src/worker.c src/noc.c src/link.ld.in $(HEADERS)
	$(call BUILD_FW,worker,0x3A00,0x1000,$(WORKER_ABI),worker.c)

# The NoC library every worker loads at boot (lib.c), at LIB_BASE..LIB_END.
# loops.c gets every register: lib.c's entries save the ones a kernel expects back.
$(OUT)/lib.bin: src/lib.c src/loops.c src/noc.c src/link.ld.in $(HEADERS)
	@mkdir -p $(OUT)
	$(CC) $(filter-out -flto -nostdlib -fuse-ld=lld -Wl%,$(CFLAGS)) -O2 -c src/loops.c -o $(OUT)/loops.o
	$(call BUILD_FW,lib,0x200,0x3600,$(WORKER_ABI) -DWORKER_LIB -O2,lib.c $(OUT)/loops.o)

hashes: $(BINS)
	@python3 -c 'import hashlib, pathlib; print({n: hashlib.sha256(pathlib.Path("$(OUT)", n).read_bytes()).hexdigest() for n in ("erisc.bin", "dma0.bin", "dma1.bin", "cp.bin", "worker.bin", "lib.bin")})'

clean:
	rm -rf $(OUT)
