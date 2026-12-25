#pragma once
#include "abi/memory.hpp"

// Each engine owns four slots and every other batch of an aligned host copy.
static_assert(DMA_STAGING + 2 * DMA_SLOTS * DMA_BATCH <= L1_SIZE);
constexpr bool copy_unaligned(u32 dst, u32 src) { return (dst | src) & 63u; }
constexpr u32 parallel_offset(u32 engine, u32 i) { return (2 * i + engine) * DMA_BATCH; }
constexpr u32 parallel_chunks(u32 engine, u32 size) {
  const u32 first = parallel_offset(engine, 0), stride = 2 * DMA_BATCH;
  return first < size ? (size - first + stride - 1) / stride : 0;
}
constexpr bool single_engine(u32 dst, u32 src, u32 src_hi, u32 size) {
  return copy_unaligned(dst, src) || (!(src_hi >> 31) && size <= DMA_BATCH - 64);
}
