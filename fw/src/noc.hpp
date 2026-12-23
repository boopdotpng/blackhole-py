// NoC NIU command-buffer helpers, DRAM page striping, per-RISC async Queue, and worker multicast.
#pragma once
#include "mmio.hpp"

// Separate NoC1 writes by destination column so a stalled column doesn't block both.
// Translated X is 17 for banks 0..3 and 18 for banks 4..7.
constexpr u32 dram_write_vc(u32 coord) { return coord & 1u; }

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

enum CmdBufIdx : u32 { MCAST_BUF = 0, READ_BUF = 1, WRITE_BUF = 2, ATOMIC_BUF = 3 };

constexpr u32 noc_regs(u32 niu) { return NOC0_REGS + niu * NOC_INSTANCE_OFFSET; }
INLINE NocCmdBuf *cmd_buf(u32 niu, u32 buf) {
  return reinterpret_cast<NocCmdBuf *>(noc_regs(niu) + buf * CMD_BUF_STRIDE);
}
constexpr u32 node_id_reg(u32 niu) { return noc_regs(niu) + NOC_ID_LOGICAL; }
constexpr u32 outstanding_reg(u32 niu, u32 tid) { return noc_regs(niu) + NOC_OUTSTANDING + tid * 4; }
constexpr u32 outgoing_reg(u32 niu, u32 tid)    { return noc_regs(niu) + NOC_OUTGOING + tid * 4; }
constexpr u32 noc_x(u32 lx) { return lx + (lx >= 7 ? 3u : 1u); }
constexpr bool is_tile(u32 hi) { return (hi >> 30) == 1; }

extern const u16 dram_ports[DRAM_BANKS][3];
extern u32 dram_banks;
INLINE u32 bank_count(u32 addr = DRAM_BANKS_ADDR) {
  u32 banks = read32(addr);
  return (banks == 7 || banks == 8) ? banks : DRAM_BANKS;
}

// 4 KiB DRAM page striping with optional bank swizzle (8 banks on p150, 7 on p100a)
INLINE u32 dram_bank8(u32 page) {
#ifdef TT_DRAM_SWIZZLE
  return (page ^ (page >> 5) ^ (page >> 9)) & 7u;
#else
  return page & 7u;
#endif
}
INLINE u32 div7(u32 p) {
  u32 q = static_cast<u32>((static_cast<u64>(p) * 0x24924925ull) >> 32);
  return (((p - q) >> 1) + q) >> 2;
}
INLINE u32 dram_offset8(u32 page) { return (page >> 3) << 12; }
INLINE u32 dram_port(u32 port, u32 bank) { return dram_ports[bank][port]; }

struct DramPage { u32 offset, bank; };
INLINE DramPage dram_page(u32 page, u32 banks) {
  if (banks == 8) [[likely]] return {dram_offset8(page), dram_bank8(page)};
  u32 q = div7(page), r = page - q * 7;
#ifdef TT_DRAM_SWIZZLE
  r += q & 3u;
  if (r >= 7) r -= 7;
#endif
  return {q << 12, r};
}

// Per-RISC NIU FIFO + async transfer queue state in private LOCAL_MEM.
inline constexpr u32 QN   = 8;
inline constexpr u32 QTID = 8;

struct Transfer {
  u32 end;
  u32 addr, val;
  u32 rect, local, size;
  u32 pad[2];
};

struct Fifo {
  u32 pushed, limit;

  // Direct commands bypass the cached free-space check. Refresh it on the next push.
  void forget() { limit = pushed; }
  void commit(u32 n) { pushed += n; forget(); }
};

struct StreamPort {
  NocCmdBuf *cmd;
  NocAddr *remote, *local;

  void set_remote(u32 offset, u32 coord, u32 at) const;
  void address(u32 page, u32 within, u32 at, u32 banks) const;
};

struct Queue {
  Fifo fifo[2][4];
  u32 issued, retired, initiated, niu;
  StreamPort stream;
  Fifo *own;
  u32 outstanding, avail_shift, align;
  Transfer e[QN];
  u16 port[16];
  u32 reads, banks, stage_tid;
  u32 flag_end[2][2], flag_idx[2];

  u16 dram_coord(u32 bank, u32 page) const { return port[bank | (page & 8u)]; }
};
#define Q (reinterpret_cast<Queue *>(LOCAL_MEM))

inline void StreamPort::set_remote(u32 offset, u32 coord, u32 at) const {
  if (Q->niu) cmd->set_write_vc(dram_write_vc(coord));
  remote->lo = offset;
  remote->coord = coord;
  local->lo = at;
}

inline void StreamPort::address(u32 page, u32 within, u32 at, u32 banks) const {
  auto [off, bank] = dram_page(page, banks);
  set_remote(off + within, Q->dram_coord(bank, page), at);
}

INLINE void wait_zero(u32 counter) { while (read32(counter)) {} fence(); }
INLINE u32 noc_coord(u32 niu) { return read32(node_id_reg(niu)) & 0xFFFu; }
INLINE u32 noc_free(u32 niu, u32 buf) { return (read32(noc_regs(niu) + NOC_CMD_BUF_AVAIL) >> (8 * buf)) & 0xFFu; }
INLINE u32 noc_ctrl_busy(u32 niu, u32 buf) { return cmd_buf(niu, buf)->cmd_ctrl & 1u; }
INLINE u32 noc_left(u32 niu, u32 buf) { return Q->fifo[niu][buf].pushed - (16u - noc_free(niu, buf)); }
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
INLINE void noc_issue(u32 niu, u32 buf) { noc_push(niu, buf, Q->fifo[niu][buf]); }
INLINE void noc_room(u32 niu, u32 buf, u32 n) { fence(); while (noc_free(niu, buf) < n) {} }
INLINE void noc_drain(u32 niu, u32 buf) {
  fence();
  while (noc_free(niu, buf) != 16 || noc_ctrl_busy(niu, buf)) {}
  auto &fifo = Q->fifo[niu][buf];
  fifo.limit = fifo.pushed + 16;
}
INLINE void q_reset(u32 niu) {
  Q->issued = Q->retired = 0;
  Q->initiated = Q->fifo[niu][niu ? WRITE_BUF : READ_BUF].pushed;
  Q->stage_tid = QTID;
}

void noc_init(u32 niu);
void noc_forget();
void q_init(u32 niu);
void q_ports(u32 niu, u32 reads);
void noc_move_tid(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 size, u32 local);
void noc_move(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 off, u32 size, u32 local);
void noc_wait(u32 niu, u32 tid, u32 acked);
void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local);
void noc_write(u32 lo, u32 hi, u32 local, u32 size);
void noc_atomic_inc(u32 niu, u32 remote, u32 coord);

void queue_packet(const u32 *p, u32 scratch);
NORETURN queue_run(u32 ring, u32 stage, u32 chunk, void (*packet)(const u32 *p));

struct WorkerRect { u32 coord, ctrl, excl; };
WorkerRect worker_rect(u32 workers, u32 niu, u32 vc);
void broadcast_workers(u32 addr, u32 local, u32 size, u32 workers);

// Shared between worker.cpp and loops.cpp
INLINE u32 tbusy(u32 n) { return read32(Q->outstanding + (n % QN) * 4); }
INLINE u32 own_free(NocCmdBuf *cmd) {
  return (read32(reinterpret_cast<u32>(cmd) + NOC_CMD_BUF_AVAIL) >> Q->avail_shift) & 0xFFu;
}
INLINE void own_push(NocCmdBuf *cmd, Fifo &fifo) { push_cmd(cmd, fifo, [=] { return own_free(cmd); }); }
INLINE u32 unit_offset(u32 a) { return ((a >> 11) << 12) + ((a & 255u) << 4); }
INLINE u32 unit_coord(const u16 *ports, u32 a) {
  // In 16-byte units, alternate ports at 512 B and 64 KiB without changing banks.
  u32 half = ((a >> 2) ^ (a >> 9)) & 8u;
  return ports[dram_bank8(a >> 8) | half];
}

void q_retire();
void drain();
void wait_stage();
void copy_l1(u32 dst, u32 src, u32 n);
void q_wait_slot();
void q_move(u32 write, u32 tid, u32 lo, u32 hi, u32 size, u32 local);
void q_finish(u32 post_addr, u32 post_val, u32 rect, u32 local, u32 size);
extern "C" void stream(const StreamDesc *arg, u32 n);
