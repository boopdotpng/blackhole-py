#pragma once
#include "abi/memory.hpp"

constexpr u32 noc_x(u32 lx) { return lx + (lx >= 7 ? 3u : 1u); }
constexpr bool is_tile(u32 hi) { return (hi >> 30) == 1; }

// 4 KiB DRAM page striping with optional bank swizzle (8 banks on p150, 7 on p100a)
[[gnu::always_inline]] static constexpr u32 dram_bank8(u32 page) {
#ifdef TT_DRAM_SWIZZLE
  return (page ^ (page >> 5) ^ (page >> 9)) & 7u;
#else
  return page & 7u;
#endif
}
[[gnu::always_inline]] static constexpr u32 div7(u32 p) {
  u32 q = static_cast<u32>((static_cast<u64>(p) * 0x24924925ull) >> 32);
  return (((p - q) >> 1) + q) >> 2;
}
[[gnu::always_inline]] static constexpr u32 dram_offset8(u32 page) { return (page >> 3) << 12; }

struct DramPage { u32 offset, bank; };
[[gnu::always_inline]] static constexpr DramPage dram_page(u32 page, u32 banks) {
  if (banks == 8) [[likely]] return {dram_offset8(page), dram_bank8(page)};
  u32 q = div7(page), r = page - q * 7;
#ifdef TT_DRAM_SWIZZLE
  r += q & 3u;
  if (r >= 7) r -= 7;
#endif
  return {q << 12, r};
}

inline constexpr u32 CTRL_WRITE            = 1u << 1;
inline constexpr u32 CTRL_RESP_MARKED      = 1u << 4;
inline constexpr u32 CTRL_BRCST_PACKET     = 1u << 5;
inline constexpr u32 CTRL_VC_STATIC        = 1u << 7;
constexpr u32 static_vc(u32 vc) { return CTRL_VC_STATIC | (vc << 13); }

struct WorkerRect { u32 coord, ctrl, excl; };
template<auto raw_coord> [[gnu::always_inline]] constexpr WorkerRect multicast_rect(u32 workers, u32 niu, u32 vc) {
  u32 cols = workers / GRID_ROWS, rows = workers % GRID_ROWS;
  u32 lo = (2u << 6) | 1u;
  if (workers <= 1) return {lo, CTRL_WRITE | static_vc(0), 0};
  u32 hi_x = noc_x(rows ? cols : cols - 1);
  u32 hi_y = cols ? 11u : (1u + rows);
  u32 hi = (hi_y << 6) | hi_x;
  u32 coord = niu ? ((hi << 12) | lo) : ((lo << 12) | hi);
  u32 excl = 0;
  if (cols && rows) {
    u32 rx = raw_coord(niu, 0x118, hi_x), ry = raw_coord(niu, 0x130, 2u + rows);
    u32 dir = niu ? 0u : 3u;
    excl = (rx << 8) | (ry << 14) | (dir << 20) | (1u << 22);
  }
  return {coord, CTRL_WRITE | CTRL_BRCST_PACKET | static_vc(vc), excl};
}
