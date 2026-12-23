// NoC NIU command-buffer helpers, DRAM page striping, per-RISC async Queue, and worker multicast.
#pragma once
#include "mmio.hpp"

struct NocCmdBuf {
  volatile u32 targ_lo;        // 0x00
  volatile u32 targ_mid;       // 0x04
  volatile u32 targ_coord;     // 0x08
  volatile u32 ret_lo;         // 0x0C
  volatile u32 ret_mid;        // 0x10
  volatile u32 ret_coord;      // 0x14
  volatile u32 packet_tag;     // 0x18
  volatile u32 ctrl;           // 0x1C
  volatile u32 at_len_be;      // 0x20
  volatile u32 at_len_be_1;    // 0x24
  volatile u32 at_data;        // 0x28
  volatile u32 brcst_exclude;  // 0x2C
  volatile u32 pad[4];         // 0x30..0x3C
  volatile u32 cmd_ctrl;       // 0x40
};
static_assert(offsetof(NocCmdBuf, cmd_ctrl) == 0x40);

enum CmdBufIdx : u32 { MCAST_BUF = 0, READ_BUF = 1, WRITE_BUF = 2, ATOMIC_BUF = 3 };
enum CmdWord : u32 {
  TARG_LO = 0, TARG_MID = 1, TARG_COORD = 2, RET_LO = 3, RET_MID = 4, RET_COORD = 5,
  PACKET_TAG = 6, CTRL = 7, AT_LEN_BE = 8, AT_LEN_BE_1 = 9, AT_DATA = 10, BRCST_EXCLUDE = 11, CMD_CTRL = 16,
};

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
INLINE void dram_page(u32 page, u32 banks, u32 &off, u32 &bank) {
  if (__builtin_expect(banks == 8, 1)) {
    off = (page >> 3) << 12;
    bank = dram_bank8(page);
  } else {
    u32 q = div7(page), r = page - q * 7;
    off = q << 12;
#ifdef TT_DRAM_SWIZZLE
    r += q & 3u;
    if (r >= 7) r -= 7;
#endif
    bank = r;
  }
}
INLINE u32 dram_offset8(u32 page) { return (page >> 3) << 12; }
INLINE u32 dram_port(u32 niu, u32 bank) { return dram_ports[bank][niu]; }

// Per-RISC NIU FIFO + async transfer queue state in private LOCAL_MEM.
inline constexpr u32 QN   = 8;
inline constexpr u32 QTID = 8;

struct Transfer {
  u32 end;
  u32 addr, val;
  u32 rect, local, size;
  u32 pad[2];
};

struct Queue {
  u32 pushed[2][4];
  u32 limit[2][4];
  u32 issued, retired;
  u32 initiated;
  u32 niu;
  u32 cmd, remote, local;
  u32 *count;
  u32 outstanding;
  u32 avail_shift, align;
  Transfer e[QN];
  u16 port[16];
  u32 reads;
  u32 banks;
  u32 stage_tid;
  u32 flag_end[2][2], flag_idx[2];

  inline __attribute__((always_inline)) u16 dram_coord(u32 bank, u32 page) const { return port[bank | (page & 8u)]; }
};
#define Q (reinterpret_cast<Queue *>(LOCAL_MEM))

INLINE void wait_zero(u32 counter) { while (read32(counter)) {} fence(); }
INLINE u32 noc_coord(u32 niu) { return read32(node_id_reg(niu)) & 0xFFFu; }
INLINE u32 noc_free(u32 niu, u32 buf) { return (read32(noc_regs(niu) + NOC_CMD_BUF_AVAIL) >> (8 * buf)) & 0xFFu; }
INLINE u32 noc_ctrl_busy(u32 niu, u32 buf) { return cmd_buf(niu, buf)->cmd_ctrl & 1u; }
INLINE u32 noc_left(u32 niu, u32 buf) { return Q->pushed[niu][buf] - (16u - noc_free(niu, buf)); }
INLINE bool noc_initiated(u32 niu, u32 buf, u32 end) {
  u32 left = noc_left(niu, buf);
  return !noc_ctrl_busy(niu, buf) && static_cast<s32>(left - end) >= 0;
}

INLINE void noc_push(u32 niu, u32 buf, u32 &pushed, u32 &limit) {
  if (__builtin_expect(pushed == limit, 0)) {
    fence();
    u32 m;
    while (!(m = noc_free(niu, buf))) {}
    limit = pushed + m;
  }
  ++pushed;
  cmd_buf(niu, buf)->cmd_ctrl = 1;
}
INLINE void noc_issue(u32 niu, u32 buf) { noc_push(niu, buf, Q->pushed[niu][buf], Q->limit[niu][buf]); }
INLINE void noc_room(u32 niu, u32 buf, u32 n) { fence(); while (noc_free(niu, buf) < n) {} }
INLINE void noc_drain(u32 niu, u32 buf) {
  fence();
  while (noc_free(niu, buf) != 16 || noc_ctrl_busy(niu, buf)) {}
  Q->limit[niu][buf] = Q->pushed[niu][buf] + 16;
}
INLINE void q_reset(u32 niu) {
  Q->issued = Q->retired = 0;
  Q->initiated = Q->pushed[niu][niu ? WRITE_BUF : READ_BUF];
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
void worker_rect(WorkerRect &r, u32 workers, u32 niu, u32 vc);
void broadcast_rect(const WorkerRect &r, u32 addr, u32 local, u32 size);
void broadcast_workers(u32 addr, u32 local, u32 size, u32 workers);

// Shared between worker.cpp and loops.cpp
INLINE u32 tbusy(u32 n) { return read32(Q->outstanding + (n % QN) * 4); }
INLINE void own_push(u32 cmd, u32 &pushed, u32 &limit) {
  if (__builtin_expect(pushed == limit, 0)) {
    fence();
    u32 m;
    while (!(m = (read32(cmd + NOC_CMD_BUF_AVAIL) >> Q->avail_shift) & 0xFFu)) {}
    limit = pushed + m;
  }
  ++pushed;
  write32(cmd + 4 * CMD_CTRL, 1);
}
INLINE u32 unit_offset(u32 a) { return ((a >> 11) << 12) + ((a & 255u) << 4); }
INLINE u32 unit_coord(u32 ports, u32 a) {
  return *reinterpret_cast<const u16 *>(ports + ((dram_bank8(a >> 8) << 1) | ((a >> 7) & 16u)));
}

void q_retire();
void drain();
void wait_stage();
void copy_l1(u32 dst, u32 src, u32 n);
void q_wait_slot();
void q_move(u32 write, u32 tid, u32 lo, u32 hi, u32 size, u32 local);
void q_finish(u32 post_addr, u32 post_val, u32 rect, u32 local, u32 size);
extern "C" void stream(const StreamDesc *arg, u32 n);
