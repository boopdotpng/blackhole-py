// RV32 MMIO registers, Tensix reset opcodes, NoC NIU helpers, and per-NIU FIFO tracking.
#pragma once
#include "abi.hpp"

#define INLINE   static inline __attribute__((always_inline))
#define NORETURN [[noreturn]] void
#define COLD     __attribute__((noinline, minsize))
#define STR_(x)  #x
#define STR(x)   STR_(x)
#define SET_SP(stack) "li sp, " STR(stack) "\n"

template <typename T> constexpr T min_v(T a, T b) { return a < b ? a : b; }
constexpr bool before(u32 a, u32 b) { return static_cast<s32>(a - b) < 0; }

extern "C" {
COLD void *memcpy(void *dst, const void *src, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  const auto *s = static_cast<const u8 *>(src);
  if (!((reinterpret_cast<uintptr_t>(d) ^ reinterpret_cast<uintptr_t>(s)) & 3u)) {
    while (n && (reinterpret_cast<uintptr_t>(d) & 3u)) { *d++ = *s++; --n; __asm__ volatile("" ::: "memory"); }
    while (n >= 4) { *reinterpret_cast<u32 *>(d) = *reinterpret_cast<const u32 *>(s); d += 4; s += 4; n -= 4; __asm__ volatile("" ::: "memory"); }
  }
  while (n--) { *d++ = *s++; __asm__ volatile("" ::: "memory"); }
  return dst;
}
COLD void *memset(void *dst, int v, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  u8 b = static_cast<u8>(v);
  while (n--) { *d++ = b; __asm__ volatile("" ::: "memory"); }
  return dst;
}
}  // extern "C"

INLINE void fence() { __asm__ volatile("fence" ::: "memory"); }
INLINE u32 read32(u32 a) { return *reinterpret_cast<volatile u32 *>(a); }
INLINE void write32(u32 a, u32 v) { *reinterpret_cast<volatile u32 *>(a) = v; }
INLINE void write_words(u32 addr, auto... words) { ((write32(addr, words), addr += 4), ...); }
INLINE void readback(u32 a) { u32 v = read32(a); __asm__ volatile("andi %0, %0, 0" : "+r"(v)); }
INLINE void copy_l1(u32 dst, u32 src, u32 n) {
  memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), n);
}
INLINE void spin(u32 n) { __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n)); }
#define WAIT_FAST(cond) do { while (!(cond)) fence(); fence(); } while (0)

// ---- Local RAM, stacks, reset ----
inline constexpr u32 LOCAL_MEM = 0xFFB00000, COL_NIU = LOCAL_MEM + 0x7D4, COL_MEMBERS = LOCAL_MEM + 0x7D8;
inline constexpr u32 COL_LEADER = LOCAL_MEM + 0x7DC, COL_ACTIVE = LOCAL_MEM + 0x7E0, TRISC_CODE_GEN = LOCAL_MEM + 0x7E4;
inline constexpr u32 THIS_SLOT = LOCAL_MEM + 0x7E8, LAST_CODE_GEN = LOCAL_MEM + 0x7F0, TRISC_ID = LOCAL_MEM + 0x7F4;
#define STACK_TOP       0xFFB01FF0
#define TRISC_STACK_TOP 0xFFB00FF0

inline constexpr u32 SOFT_RESET = 0xFFB121B0;
inline constexpr u32 TRISC0_RESET_PC = 0xFFB12228, TRISC_RESET_PC_OVERRIDE = 0xFFB12234;
inline constexpr u32 NCRISC_RESET_PC = 0xFFB12238, NCRISC_RESET_PC_OVERRIDE = 0xFFB1223C;

// ---- Tensix MMIO & reset instructions ----
inline constexpr u32 REGFILE = 0xFFE00000, INSTRN_BUF = 0xFFE40000, PC_BUF = 0xFFE80000, TENSIX_CFG = 0xFFEF0000;
constexpr u32 pcbuf(u32 i)      { return PC_BUF + i * 0x10000; }
constexpr u32 sem_access(u32 i) { return 0xFFE80020 + 4 * i; }

inline constexpr u32 CFG_STATE_RESET = 4, CFG_GLOBAL_BASE = 180, CFG_BANK_WORDS = 224;
inline constexpr u32 CFG_ECC_SCRUBBER = TENSIX_CFG + 3 * 4, CFG_RISCV_IC_INVALIDATE = TENSIX_CFG + 185 * 4;
inline constexpr u32 CFG_RISC_PREFETCH_CTRL = TENSIX_CFG + 208 * 4, THD_CFG_TTSYNC = 56, THD_CFG_RESET = 67;

namespace tt_op {
inline constexpr u32 ZEROACC_ALL = 0x10180000, SFPENCC_RESET = 0x8A00300A, NOP = 0x02000000;
inline constexpr u32 SFPLOADI_MINUS1 = 0x7100BF80, SFPCONFIG_L11 = 0x910000B0, SEMINIT_ALL = 0xA3F003FC;
inline constexpr u32 ZEROSRC_ALL = 0x11000007, CLEARDVALID_RESET = 0x36000001, STALL_UNP_MATH = 0xA2040010;
inline constexpr u32 UNP_GIVE_SRCA = 0x43000101, UNP_GIVE_SRCB = 0x43800101;
inline constexpr u32 SETRWC_ZERO = 0x3700000F, SETADCXY_ZERO = 0x51E0000F, SETADCZW_ZERO = 0x54E0000F;
constexpr u32 setc16(u32 reg, u16 val = 0) { return 0xB2000000u | (reg << 16) | val; }

template <u32 Word> INLINE void emit_one() {
  __asm__ volatile(".word %0" :: "i"((Word << 2) | (Word >> 30)) : "memory");
}
template <u32... Words> INLINE void emit() { (emit_one<Words>(), ...); }
}  // namespace tt_op

// ---- Common CPU helpers ----
static __attribute__((noinline, unused)) void configure_csr(u32 fuse) {
  __asm__ volatile("csrsi 0x7c0, 2" ::: "memory");
  fence();
  if (!fuse) { u32 v = 1u << 18; __asm__ volatile("csrs 0x7c0, %0" :: "r"(v) : "memory"); }
  __asm__ volatile("csrci 0x7c0, 2" ::: "memory");
  fence();
  __asm__ volatile("csrci 0x7c0, 8" ::: "memory");
}
INLINE void invalidate_icache() { write32(CFG_RISCV_IC_INVALIDATE, 0x1F); fence(); }

// ---- NoC NIU registers & command buffers ----
inline constexpr u32 NOC0_REGS = 0xFFB20000, NOC_INSTANCE_OFFSET = 0x10000, CMD_BUF_STRIDE = 0x800;
inline constexpr u32 NOC_MAX_BURST = 0x4000, NOC_CLEAR_OUTSTANDING = 0x60, NOC_CMD_BUF_AVAIL = 0x64;
inline constexpr u32 NOC_NIU_CFG_0 = 0x100, NOC_ID_LOGICAL = 0x148, NOC_OUTSTANDING = 0x240, NOC_OUTGOING = 0x280;
inline constexpr u32 NIU_CFG_FIFO_EN = 1u << 16, PCIE_COORD = (1u << 24) | (24u << 6) | 19u;

inline constexpr u32 CTRL_WRITE        = 1u << 1;
inline constexpr u32 CTRL_RESP_MARKED  = 1u << 4;
inline constexpr u32 CTRL_BRCST_PACKET = 1u << 5;
inline constexpr u32 CTRL_VC_STATIC    = 1u << 7;
constexpr u32 static_vc(u32 vc) { return CTRL_VC_STATIC | (vc << 13); }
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

static u32 dram_banks = DRAM_BANKS;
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

COLD void noc_forget() {
  for (u32 n = 0; n < 2; n++)
    for (u32 b = 0; b < 4; b++) NOC_FIFO[n][b].forget();
}

COLD void noc_init(u32 niu) {
  write32(noc_regs(niu) + NOC_CLEAR_OUTSTANDING, 0xFFFF);
  u32 self = noc_coord(niu);
  for (u32 b = 0; b < 4; b++) {
    auto *c = cmd_buf(niu, b);
    c->targ.mid = 0; c->ret.mid = 0;
#ifndef TTSIM
    c->at_len_be_1 = 0;
#endif
    c->at_data = 0; c->brcst_exclude = 0;
    c->targ.coord = self; c->ret.coord = self;
    NOC_FIFO[niu][b].forget();
  }
  cmd_buf(niu, READ_BUF)->ctrl = CTRL_RESP_MARKED | static_vc(1);
  cmd_buf(niu, WRITE_BUF)->set_write_vc();
  auto *a = cmd_buf(niu, ATOMIC_BUF);
  a->packet_tag = 1u << 10; a->ctrl = ATOMIC_CTRL; a->at_len_be = ATOMIC_ADD; a->at_data = 1;
  write32(noc_regs(niu) + NOC_NIU_CFG_0, read32(noc_regs(niu) + NOC_NIU_CFG_0) | NIU_CFG_FIFO_EN);
}

COLD void noc_move_tid(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 size, u32 local, const u16 *ports = nullptr) {
  if (!size) return;
  if (write && size <= 16) readback((local + size - 1) & ~3u);
  u32 buf = write ? WRITE_BUF : READ_BUF, dram = hi >> 31;
  auto *c = cmd_buf(niu, buf);
  auto &rem = write ? c->ret : c->targ, &loc = write ? c->targ : c->ret;
  c->packet_tag = tid << 10;
  while (size) {
    u32 remote = lo, mid = dram ? 0u : hi, coord = PCIE_COORD, chunk = min_v(size, NOC_MAX_BURST);
    if (is_tile(hi)) { mid = 0; coord = hi & 0xFFFu; }
    if (dram) {
      u32 page = (lo >> 12) | ((hi & 0xFFu) << 20), within = lo & 4095u;
      auto [off, bank] = dram_page(page, dram_banks);
      coord = ports ? ports[bank | (page & 8u)] : dram_port(niu, bank);
      remote = off + within;
      chunk = min_v(size, 4096u - within);
    }
    if (cap) { fence(); while (read32(outstanding_reg(niu, tid)) >= cap) {} }
    if (write && ports) c->set_write_vc(dram ? dram_write_vc(coord) : 1u);
    rem.lo = remote; rem.mid = mid; rem.coord = coord; loc.lo = local;
    c->at_len_be = chunk;
    noc_issue(niu, buf);
    local += chunk; size -= chunk; lo += chunk; hi += lo < chunk;
  }
  rem.mid = 0;
}

INLINE void noc_move(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 off, u32 size, u32 local) {
  noc_move_tid(niu, write, tid, cap, lo + off, hi + (lo + off < off), size, local);
}

COLD void noc_wait(u32 niu, u32 tid, u32 acked) {
  noc_drain(niu, READ_BUF);
  noc_drain(niu, WRITE_BUF);
  wait_zero(outgoing_reg(niu, tid));
  if (acked) wait_zero(outstanding_reg(niu, tid));
}

COLD void noc_write(u32 lo, u32 hi, u32 local, u32 size) {
  noc_move(0, 1, 5, 0, lo, hi, 0, size, local);
  noc_wait(0, 5, 1);
}

INLINE void noc_issue_atomic(u32 niu, u32 remote, u32 coord) {
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  c->targ.lo = remote;
  c->targ.coord = coord;
  noc_issue(niu, ATOMIC_BUF);
}

static u32 noc_raw_coord(u32 niu, u32 tab_off, u32 v) {
  return (read32(noc_regs(niu) + tab_off + (v / 6) * 4) >> ((v % 6) * 5)) & 31u;
}

[[maybe_unused]] static WorkerRect worker_rect(u32 workers, u32 niu, u32 vc) {
  u32 cols = workers / GRID_ROWS, rows = workers % GRID_ROWS;
  u32 lo = (2u << 6) | 1u;
  if (workers <= 1) return {lo, CTRL_WRITE | static_vc(0), 0};
  u32 hi_x = noc_x(rows ? cols : cols - 1);
  u32 hi_y = cols ? 11u : (1u + rows);
  u32 hi = (hi_y << 6) | hi_x;
  u32 coord = niu ? ((hi << 12) | lo) : ((lo << 12) | hi);
  u32 excl = 0;
  if (cols && rows) {
    u32 rx = noc_raw_coord(niu, 0x118, hi_x), ry = noc_raw_coord(niu, 0x130, 2u + rows);
    u32 dir = niu ? 0u : 3u;
    excl = (rx << 8) | (ry << 14) | (dir << 20) | (1u << 22);
  }
  return {coord, CTRL_WRITE | CTRL_BRCST_PACKET | static_vc(vc), excl};
}

// ERISC moves an aligned TT-link slot as four DRAM pages on 8-bank parts.
template <CmdBufIdx Buf>
INLINE void move_link_pages(u32 tid, u32 page, u32 local, u32 niu = 1) {
  static_assert(Buf == READ_BUF || Buf == WRITE_BUF);
  constexpr u32 pages = LINK_BYTES / 4096;
  auto *c = cmd_buf(niu, Buf);
  noc_room(niu, Buf, pages);
  c->packet_tag = tid << 10;
  c->at_len_be = 4096;
  auto &remote = Buf == WRITE_BUF ? c->ret : c->targ;
  auto &l1 = Buf == WRITE_BUF ? c->targ : c->ret;
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < pages; i++) {
    remote.lo = dram_offset8(page + i);
    remote.coord = dram_port(niu, dram_bank8(page + i));
    l1.lo = local + 4096 * i;
    c->cmd_ctrl = 1;
  }
  NOC_FIFO[niu][Buf].commit(pages);
}