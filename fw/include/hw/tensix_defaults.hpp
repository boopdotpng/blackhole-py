#pragma once
#include "abi/types.hpp"

// ---- Compiler-invariant Tensix reset defaults (kept in worker firmware to save ~200B/kernel) ----
namespace tensix_defaults {
struct CfgInit { u16 word, value; };

// Config word 1: fp32_dst_acc(29) | sfpu_fp32_acc(30) | dst_fmt=F32(25) | srca_unsigned(15) | srcb_unsigned(16)
inline constexpr u32 MATH_WORD1 = (1u << 30) | (1u << 29) | (0u << 25) | (1u << 16) | (1u << 15);
inline constexpr u32 DEST_ACCESS_WORD220 = (1u << 0) | (1u << 1);  // SWIZZLE_32B | REMAP_ADDRS

inline constexpr CfgInit SHARED_CFG[] = {
  { 24, 0xffffu},  // PACK.edge_mask[0] = all 16 datums
  { 28, 16u << 8}, // PACK.reads_per_plane = 16
  { 50, 1u << 8},  // UNPACK[0].add_dst_addr_cntr = 1
  { 70, 1u << 0},  // PACK.ctx[0].disable_zero_compress = 1
  { 71, 0xffffu},  // PACK.ctx[0].downsample_mask = all 16
  { 72, 1u << 14}, // UNPACK[0].override_fmt = 1
  { 73, 1u << 0},  // UNPACK[0].disable_zero_compress[0] = 1
  {120, 1u << 14}, // UNPACK[1].override_fmt = 1
  {121, 1u << 0},  // UNPACK[1].disable_zero_compress[0] = 1
};

// Per-TRISC ThreadConfig defaults (SETC16):
inline constexpr u16 TRISC1_ADDR_MOD7_DST   = 2u;                                    // word 35: dst_incr=2
inline constexpr u16 TRISC2_PACK_ADDR_MOD1  = (1u << 5) | (1u << 11) | (1u << 13);   // word 38: ysrc_clr|ydst_clr|zsrc_clr
inline constexpr u16 TRISC2_PACK_ADDR_MOD2  = (1u << 5) | (1u << 12);                // word 39: ysrc_clr|zsrc_incr
}  // namespace tensix_defaults
