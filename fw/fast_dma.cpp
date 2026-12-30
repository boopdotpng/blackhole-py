// 16-worker pipelined 16 KiB/chunk DMA copy kernel (4 L1 slots x 16 KiB).
// Args at a0: u64 dst, u64 src, u32 n_chunks.
#include "abi.hpp"

namespace {
constexpr u32 NW = 16, CHUNK = 16384, SLOTS = 4, PROD = KERNEL_CTRL, CONS = KERNEL_CTRL + 4;
using WaitFn = void (*)(u32, u32);
using DmaFn = void (*)(u32, u32, u32, u32, u32, u32, u32, u32);

[[gnu::always_inline]] inline void run_dma(u32 args, bool write) {
  auto wait = reinterpret_cast<WaitFn>(FW_WAIT);
  auto dma = reinterpret_cast<DmaFn>(FW_DMA);
  u32 n_chunks = *reinterpret_cast<const u32 *>(args + 16);
  u32 buf_ptr = write ? args : args + 8;
  for (u32 idx = *reinterpret_cast<const u32 *>(CORE_ID), k = 0; idx < n_chunks; idx += NW, k++) {
    if (write) wait(PROD, k + 1);
    else if (k >= SLOTS) wait(CONS, k - (SLOTS - 1));
    dma(buf_ptr, idx << 14, DATA_BASE + ((k & (SLOTS - 1)) << 14), CHUNK, write ? CONS : PROD, k + 1, 0, 0);
  }
  wait(0, 0);
}
}  // namespace

extern "C" {
void dma_read(u32 args) { run_dma(args, false); }
void dma_write(u32 args) { run_dma(args, true); }
void dma_ret() {}
}

__asm__(".section .entry, \"a\", @progbits\n"
        "_hdr:\n"
        ".word dma_read - _hdr, dma_write - _hdr, dma_ret - _hdr, dma_ret - _hdr, dma_ret - _hdr\n"
        ".word 16, 16, 1, 0, 0, 0, 0, 0, 0, 0, 0\n");
