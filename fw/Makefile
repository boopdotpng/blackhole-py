ifeq ($(origin CXX), default)
CXX := clang++
endif
OBJCOPY ?= llvm-objcopy
OBJDUMP ?= llvm-objdump
PYTHON  ?= python3
OUT     ?= build

COMMON_FLAGS := -std=c++23 -DTT_DRAM_SWIZZLE -Wall -Wextra -Werror \
                -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit \
                -nostdlib -fuse-ld=lld -Wl,--gc-sections,--relax,--build-id=none -I. $(EXTRA)

RV32_FLAGS := --target=riscv32-none-unknown-elf -march=rv32im_zicsr -mabi=ilp32 \
              -Os -flto -ffunction-sections -fno-jump-tables -msmall-data-limit=0 $(COMMON_FLAGS)
RV64_FLAGS := --target=riscv64-none-unknown-elf -march=rv64gcv -mabi=lp64d -mcmodel=medany \
              -O2 -fno-asynchronous-unwind-tables $(COMMON_FLAGS)

# Preserve t1..t6 (x6, x7, x28..x31) across worker firmware calls.
WORKER_ABI := -fno-lto -ffixed-x6 -ffixed-x7 -ffixed-x28 -ffixed-x29 -ffixed-x30 -ffixed-x31

LINK   := image.ld.in
ELFS   := $(addprefix $(OUT)/,worker.elf erisc.elf x280.elf)
BINS   := $(ELFS:.elf=.bin) $(OUT)/rnmi.bin
IMAGES := $(ELFS) $(BINS)
RUN    := env PYTHONPATH=.. TT_LOCAL_FW=$(abspath $(OUT)) $(PYTHON)

.PHONY: all hashes verify size asm clean

all: $(BINS)
	@sha256sum $(BINS)

define BUILD_FW
	@mkdir -p $(OUT)
	@sed -e 's/@BASE@/$(2)/g' -e 's/@SIZE@/$(3)/g' $(LINK) > $(OUT)/$(1).ld
	$(CXX) $(4) -T $(OUT)/$(1).ld $(1).cpp -o $(OUT)/$(1).elf
	$(OBJCOPY) -R .rnmi -O binary $(OUT)/$(1).elf $(OUT)/$(1).bin
endef

$(OUT)/erisc.bin $(OUT)/erisc.elf &: erisc.cpp abi.hpp noc.hpp $(LINK) Makefile
	$(call BUILD_FW,erisc,0x20000,0x1800,$(RV32_FLAGS))

$(OUT)/worker.bin $(OUT)/worker.elf &: worker.cpp worker_services.hpp abi.hpp noc.hpp $(LINK) Makefile
	$(call BUILD_FW,worker,0x200,0x4200,$(RV32_FLAGS) $(WORKER_ABI) -O2)

$(OUT)/x280.bin $(OUT)/x280.elf $(OUT)/rnmi.bin &: x280.cpp x280_sampler.hpp abi.hpp $(LINK) Makefile
	$(call BUILD_FW,x280,0x0,0x10000,$(RV64_FLAGS))
	$(OBJCOPY) -j .rnmi -O binary $(OUT)/x280.elf $(OUT)/rnmi.bin

hashes: $(BINS)
	@$(PYTHON) -c 'import hashlib, pathlib, sys; print({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in map(pathlib.Path, sys.argv[1:])})' $(BINS)

verify: $(IMAGES)
	$(RUN) verify.py $(OUT) --cxx $(CXX)

size: $(IMAGES)
	$(RUN) verify.py $(OUT)

asm: $(IMAGES)
	@set -e; for elf in $(ELFS); do \
	  $(OBJDUMP) -d -C --mattr=+m --no-show-raw-insn $$elf > $${elf%.elf}.asm; \
	done

clean:
	rm -rf $(OUT)