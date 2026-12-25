#pragma once
#include "abi/types.hpp"

inline constexpr u32 LINK_BOX   = 0x2C000;
inline constexpr u32 LINK_DESC  = LINK_BOX + 0x40;
inline constexpr u32 LINK_REQ   = LINK_BOX + 0x80;
inline constexpr u32 LINK_DONE  = LINK_BOX + 0xC0;
inline constexpr u32 LINK_SLOTS = 8;
inline constexpr u32 LINK_BYTES = 0x4000;

constexpr u32 link_count(u32 bytes) { return (bytes + LINK_BYTES - 1) / LINK_BYTES; }
constexpr u32 link_slot(u32 seq) { return seq & (LINK_SLOTS - 1); }
constexpr u32 link_credit(u32 s) { return 0x2D000 + s * 64; }
constexpr u32 link_tx(u32 s)     { return 0x2E000 + s * (LINK_BYTES + 64); }
constexpr u32 link_rx(u32 s)     { return 0x4F000 + s * (LINK_BYTES + 64); }
constexpr u32 link_ready(u32 s)  { return link_tx(s) + LINK_BYTES; }
constexpr u32 link_flag(u32 s)   { return link_rx(s) + LINK_BYTES; }
constexpr u32 link_work(u32 i)   { return LINK_BOX + 0x100 + 16 * i; }

static_assert(link_tx(LINK_SLOTS) <= link_rx(0), "overlapping TT-link rings");
static_assert(link_rx(LINK_SLOTS) <= 0x70000, "TT-link overlaps vendor firmware");
static_assert(link_work(140) <= link_credit(0), "overlapping TT-link descriptors");
