// Ethernet L1 TT-link ring layout below vendor firmware at 0x70000.
#pragma once
#include "noc.hpp"

inline constexpr u32 LINK_BOX   = 0x2C000;
inline constexpr u32 LINK_DESC  = LINK_BOX + 0x40;
inline constexpr u32 LINK_REQ   = LINK_BOX + 0x80;
inline constexpr u32 LINK_DONE  = LINK_BOX + 0xC0;
inline constexpr u32 LINK_SLOTS = 8;
inline constexpr u32 LINK_BYTES = 0x4000;

inline constexpr u32 LINK_TX = 1, LINK_ASYNC = 2, LINK_PUSHED = 4;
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

// NoC1 moves a full, aligned TT-link slot as four DRAM pages on 8-bank parts.
// ERISC uses port 1. DMA uses port 2 to keep the two transmit paths disjoint.
template <CmdBufIdx Buf, u32 Port>
INLINE void move_link_pages(u32 tid, u32 page, u32 local) {
  static_assert(Buf == READ_BUF || Buf == WRITE_BUF);
  static_assert(Port < 3);
  constexpr u32 pages = LINK_BYTES / 4096;
  auto *c = cmd_buf(1, Buf);
  noc_room(1, Buf, pages);
  c->packet_tag = tid << 10;
  c->at_len_be = 4096;
  auto &remote = Buf == WRITE_BUF ? c->ret : c->targ;
  auto &l1 = Buf == WRITE_BUF ? c->targ : c->ret;
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < pages; i++) {
    remote.lo = dram_offset8(page + i);
    remote.coord = dram_port(Port, dram_bank8(page + i));
    l1.lo = local + 4096 * i;
    c->cmd_ctrl = 1;
  }
  Q->fifo[1][Buf].commit(pages);
}
