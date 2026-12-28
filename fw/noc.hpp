// NoC NIU command-buffer helpers, DRAM page striping, per-NIU FIFO tracking, and worker multicast.
#pragma once
#include "mmio.hpp"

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

inline constexpr u32 CTRL_WRITE        = 1u << 1;
inline constexpr u32 CTRL_RESP_MARKED  = 1u << 4;
inline constexpr u32 CTRL_BRCST_PACKET = 1u << 5;
inline constexpr u32 CTRL_VC_STATIC    = 1u << 7;
constexpr u32 static_vc(u32 vc) { return CTRL_VC_STATIC | (vc << 13); }

// Separate NoC1 writes by destination column so a stalled column doesn't block both.
constexpr u32 dram_write_vc(u32 coord) { return coord & 1u; }

struct WorkerRect { u32 coord, ctrl, excl; };

struct NocAddr { volatile u32 lo, mid, coord; };
struct NocCmdBuf {
  NocAddr targ, ret;           // 0x00, 0x0C
  volatile u32 packet_tag;     // 0x18
  volatile u32 ctrl;           // 0x1C
  volatile u32 at_len_be;      // 0x20
  volatile u32 at_len_be_1;    // 0x24
  volatile u32 at_data;        // 0x28
  volatile u32 brcst_exclude;  // 0x2C
  volatile u32 pad[4];         // 0x30..0x3C
  volatile u32 cmd_ctrl;       // 0x40

  void set_write_vc(u32 vc = 1) { ctrl = CTRL_WRITE | CTRL_RESP_MARKED | static_vc(vc); }
  void set_range(u32 src, u32 dst, u32 bytes) { targ.lo = src; ret.lo = dst; at_len_be = bytes; }
};
static_assert(offsetof(NocCmdBuf, cmd_ctrl) == 0x40);

inline constexpr u32 ATOMIC_CTRL = 1u | static_vc(1);
inline constexpr u32 ATOMIC_ADD = (1u << 12) | (31u << 2);  // 32-bit increment, word 0

enum CmdBufIdx : u32 { MCAST_BUF = 0, READ_BUF = 1, WRITE_BUF = 2, ATOMIC_BUF = 3 };

constexpr u32 noc_regs(u32 niu) { return NOC0_REGS + niu * NOC_INSTANCE_OFFSET; }
INLINE NocCmdBuf *cmd_buf(u32 niu, u32 buf) {
  return reinterpret_cast<NocCmdBuf *>(noc_regs(niu) + buf * CMD_BUF_STRIDE);
}
constexpr u32 node_id_reg(u32 niu)              { return noc_regs(niu) + NOC_ID_LOGICAL; }
constexpr u32 outstanding_reg(u32 niu, u32 tid) { return noc_regs(niu) + NOC_OUTSTANDING + tid * 4; }
constexpr u32 outgoing_reg(u32 niu, u32 tid)    { return noc_regs(niu) + NOC_OUTGOING + tid * 4; }
extern const u16 dram_ports[DRAM_BANKS][3];
extern u32 dram_banks;
INLINE u32 bank_count(u32 addr = DRAM_BANKS_ADDR) {
  u32 banks = read32(addr);
  return (banks == 7 || banks == 8) ? banks : DRAM_BANKS;
}
INLINE u32 dram_port(u32 port, u32 bank) { return dram_ports[bank][port]; }

// Per-RISC NIU command-buffer FIFO counters live at the base of private LOCAL_MEM.
struct Fifo {
  u32 pushed, limit;
  void forget() { limit = pushed; }
  void commit(u32 n) { pushed += n; forget(); }
};
#define NOC_FIFO (reinterpret_cast<Fifo (*)[4]>(LOCAL_MEM))

INLINE void wait_zero(u32 counter) { while (read32(counter)) {} fence(); }
INLINE u32 noc_coord(u32 niu) { return read32(node_id_reg(niu)) & 0xFFFu; }
INLINE u32 noc_free(u32 niu, u32 buf) { return (read32(noc_regs(niu) + NOC_CMD_BUF_AVAIL) >> (8 * buf)) & 0xFFu; }
INLINE u32 noc_ctrl_busy(u32 niu, u32 buf) { return cmd_buf(niu, buf)->cmd_ctrl & 1u; }
INLINE u32 noc_left(u32 niu, u32 buf) { return NOC_FIFO[niu][buf].pushed - (16u - noc_free(niu, buf)); }
INLINE bool noc_initiated(u32 niu, u32 buf, u32 end) {
  u32 left = noc_left(niu, buf);
  return !noc_ctrl_busy(niu, buf) && !before(left, end);
}

INLINE void push_cmd(NocCmdBuf *cmd, Fifo &fifo, auto free_slots) {
  if (fifo.pushed == fifo.limit) [[unlikely]] {
    fence();
    u32 n;
    while (!(n = free_slots())) {}
    fifo.limit = fifo.pushed + n;
  }
  ++fifo.pushed;
  cmd->cmd_ctrl = 1;
}
INLINE void noc_push(u32 niu, u32 buf, Fifo &fifo) {
  push_cmd(cmd_buf(niu, buf), fifo, [=] { return noc_free(niu, buf); });
}
INLINE void noc_issue(u32 niu, u32 buf) { noc_push(niu, buf, NOC_FIFO[niu][buf]); }
INLINE void noc_room(u32 niu, u32 buf, u32 n) { fence(); while (noc_free(niu, buf) < n) {} }
INLINE void noc_drain(u32 niu, u32 buf) {
  fence();
  while (noc_free(niu, buf) != 16 || noc_ctrl_busy(niu, buf)) {}
  auto &fifo = NOC_FIFO[niu][buf];
  fifo.limit = fifo.pushed + 16;
}
INLINE void noc_wait_tid(u32 niu, u32 buf, u32 tid, u32 end) {
  fence();
  while (!noc_initiated(niu, buf, end)) {}
  fence();
  wait_zero(outstanding_reg(niu, tid));
}

void noc_init(u32 niu);
void noc_forget();
void noc_move_tid(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 size, u32 local, const u16 *ports = nullptr);
INLINE void noc_move(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 off, u32 size, u32 local) {
  noc_move_tid(niu, write, tid, cap, lo + off, hi + (lo + off < off), size, local);
}
void noc_wait(u32 niu, u32 tid, u32 acked);
void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local);
void noc_write(u32 lo, u32 hi, u32 local, u32 size);
// The default command is a posted +1. Callers overriding it restore the defaults.
INLINE void noc_issue_atomic(u32 niu, u32 remote, u32 coord) {
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  c->targ.lo = remote;
  c->targ.coord = coord;
  noc_issue(niu, ATOMIC_BUF);
}
WorkerRect worker_rect(u32 workers, u32 niu, u32 vc);

// NoC1 moves a full, aligned TT-link slot as four DRAM pages on 8-bank parts.
// ERISC uses port 1. DMA uses port 2 to keep the two transmit paths disjoint.
template <CmdBufIdx Buf, u32 Port>
INLINE void move_link_pages(u32 tid, u32 page, u32 local, u32 niu = 1) {
  static_assert(Buf == READ_BUF || Buf == WRITE_BUF);
  static_assert(Port < 3);
  constexpr u32 pages = LINK_BYTES / 4096;
  auto *c = cmd_buf(niu, Buf);
  noc_room(niu, Buf, pages);
  c->packet_tag = tid << 10;
  c->at_len_be = 4096;
  auto &remote = Buf == WRITE_BUF ? c->ret : c->targ;
  auto &l1 = Buf == WRITE_BUF ? c->targ : c->ret;
  u32 port = niu ? Port : 0u;
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < pages; i++) {
    remote.lo = dram_offset8(page + i);
    remote.coord = dram_port(port, dram_bank8(page + i));
    l1.lo = local + 4096 * i;
    c->cmd_ctrl = 1;
  }
  NOC_FIFO[niu][Buf].commit(pages);
}
