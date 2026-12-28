ifeq ($(origin CXX), default)
CXX := /usr/bin/clang++
endif
OBJCOPY ?= /usr/bin/llvm-objcopy
FW      := ../../../fw
OUT     := build

CXXFLAGS := --target=riscv32-none-unknown-elf -march=rv32im_zicsr -mabi=ilp32 \
            -std=c++23 -O2 -DTT_DRAM_SWIZZLE -Wall -Wextra -Werror \
            -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit \
            -ffunction-sections -fno-jump-tables -msmall-data-limit=0 \
            -nostdlib -fuse-ld=lld -Wl,--gc-sections,--relax,--build-id=none \
            -fno-lto -ffixed-x6 -ffixed-x7 -ffixed-x28 -ffixed-x29 -ffixed-x30 -ffixed-x31 \
            -I$(FW) -I$(OUT)

.PHONY: all clean

all: $(OUT)/sim_worker.bin

$(OUT)/worker_services_sim.hpp: $(FW)/worker_services.hpp
	@mkdir -p $(OUT)
	@/usr/bin/python3 -c 'import pathlib, sys; s = pathlib.Path(sys.argv[1]).read_text(); \
	  old = "  if (rect_niu & RECT_ALL) {\n    u32 active = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT))->active;\n    if (active <= 1) { if (sent) write32(sent, val); return; }\n    r = worker_rect(active, niu, 5);\n  }"; \
	  assert old in s, "RECT_ALL block not found in worker_services.hpp"; \
	  pathlib.Path(sys.argv[2]).write_text(s.replace(old, "  if (rect_niu & RECT_ALL) return sim_bcast_all(addr, size, niu, sent, val);", 1))' \
	  $< $@

$(OUT)/noc_sim.cpp: $(FW)/noc.cpp
	@mkdir -p $(OUT)
	@/usr/bin/python3 -c 'import pathlib, sys; s = pathlib.Path(sys.argv[1]).read_text(); \
	  assert "c->at_len_be_1 = 0; " in s; \
	  pathlib.Path(sys.argv[2]).write_text(s.replace("c->at_len_be_1 = 0; ", "", 1))' \
	  $< $@

$(OUT)/sim_worker.bin: sim_worker.cpp $(OUT)/worker_services_sim.hpp $(OUT)/noc_sim.cpp $(FW)/noc.hpp $(FW)/mmio.hpp $(FW)/abi.hpp $(FW)/image.ld.in
	@mkdir -p $(OUT)
	@sed -e 's/@BASE@/0x200/g' -e 's/@SIZE@/0x4200/g' $(FW)/image.ld.in > $(OUT)/sim_worker.ld
	$(CXX) $(CXXFLAGS) -T $(OUT)/sim_worker.ld sim_worker.cpp $(OUT)/noc_sim.cpp -o $(OUT)/sim_worker.elf
	$(OBJCOPY) --set-section-flags .data=contents,alloc,load,data -O binary $(OUT)/sim_worker.elf $@
	@ls -lh $@

clean:
	rm -rf $(OUT)
