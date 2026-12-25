#pragma once
#include "abi/link.hpp"
#include "abi/packets.hpp"
#include "noc.hpp"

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
