#pragma once
#include <stddef.h>
#include <stdint.h>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using s32 = int32_t;

// ---- Grid & worker L1 memory map ----
inline constexpr u32 L1_SIZE = 0x180000, GRID_ROWS = 10, DRAM_BANKS = 8, QN = 8;

// Core info & handshakes (0x0000 holds `jal WORKER_BASE`; 0x10 is ARC Doppler throttle).
inline constexpr u32 CORE_X = 0x74, CORE_Y = 0x14, CORE_ID = 0x18, CORE_NOC = 0x1C;
inline constexpr u32 NCRISC_GO = 0x30, WORK_READY = 0x34, STEP_EPOCH = 0x38, TRISC_BOOT = 0x3C;
inline constexpr u32 COL_DONE = 0x40, COL_SELF = 0x50;
inline constexpr u32 LINK_NOC = 0x60, DRAM_BANKS_ADDR = 0x64, LINK_RANK = 0x68, LINK_LANE = 0x6C, LINK_LINKS = 0x70;
inline constexpr u32 READ_STAGE = 0x80, READ_STAGE_SIZE = 0x100;

// Unified worker firmware jump table at WORKER_BASE (all entries preserve t1..t6).
inline constexpr u32 WORKER_BASE = 0x200, FLAG_STAGE = 0x4800, SEND_STAGE = 0x4900, EXCHANGE_STAGE = 0x4980;
inline constexpr u32 FW_WAIT = WORKER_BASE + 0x04, FW_ATOMIC = WORKER_BASE + 0x08, FW_BCAST = WORKER_BASE + 0x0C;
inline constexpr u32 FW_SEND = WORKER_BASE + 0x10, FW_DMA = WORKER_BASE + 0x14, FW_EXCHANGE = WORKER_BASE + 0x18;
inline constexpr u32 RECT_ALL = 1u << 25;

// Dispatch slots, write staging, CB control, and 2 x 32 KiB ping-pong program slots.
inline constexpr u32 DISPATCH_SLOT0 = 0x4A00, DISPATCH_SLOT_BYTES = 0x200, SLOT_ARGS = 0x40;
inline constexpr u32 ARG_BYTES = DISPATCH_SLOT_BYTES - SLOT_ARGS;
inline constexpr u32 WRITE_STAGE = DISPATCH_SLOT0 + 2 * DISPATCH_SLOT_BYTES, WRITE_STAGE_SIZE = 0x200;
inline constexpr u32 KERNEL_CTRL = WRITE_STAGE + WRITE_STAGE_SIZE, CTRL_MAX = 0xC00;
inline constexpr u32 PROG_SLOT0 = 0x6000, PROG_SLOT_BYTES = 0x8000, PROG_SLOTS = 2, PROG_HDR_BYTES = 64;
inline constexpr u32 DATA_BASE = PROG_SLOT0 + PROG_SLOTS * PROG_SLOT_BYTES;
inline constexpr u32 PROG_DMA_ONLY = 1u << 0, SLOT_NEW_CODE = 1u << 1, PROG_READ_PORTS = 1u << 2, PROG_EXCHANGE = 1u << 3;

struct DispatchSlot {
  u32 pc[5], ctrl, flags, code_gen, active, pad[7], args[ARG_BYTES / 4];
};
struct ProgramHdr {
  u32 entry[5], ctrl, active, flags, exchange[2], reserved[6];
};
static_assert(offsetof(DispatchSlot, args) == SLOT_ARGS && sizeof(DispatchSlot) == DISPATCH_SLOT_BYTES);
static_assert(sizeof(ProgramHdr) == PROG_HDR_BYTES);

// ---- X280 command ring and packets ----
inline constexpr u32 QUEUE_DEPTH = 64, QUEUE_ENTRY_BYTES = 16, PKT_BYTES = 32;
inline constexpr u32 X280_NOC = (3u << 6) | 8u;
inline constexpr u32 PKT_EXEC = 1, PKT_WAIT = 3, PKT_SIGNAL = 4, PKT_TIMESTAMP = 5, PKT_COPY = 7, PKT_LINK = 8, PKT_CPU_CALL = 9;
inline constexpr u32 MAX_COPY = 1u << 30, LINK_TX = 1, LINK_ASYNC = 2, LINK_NOC0 = 8;

// ---- X280 L2CPU 0 (8,3) memory map (top 16 MiB of Bank 5 below 0xFF00_0000) ----
inline constexpr u64 X280_DDR_BASE     = 0x40012E000000ULL;
inline constexpr u32 X280_ADDR_HI      = 0x4001u;
inline constexpr u32 X280_CTRL_OFF     = 0x080000u;
inline constexpr u32 X280_COL_DONE_OFF = X280_CTRL_OFF + 0x0200u;
inline constexpr u32 X280_RING_OFF     = X280_CTRL_OFF + 0x1000u;
inline constexpr u32 X280_STATS_OFF    = X280_CTRL_OFF + 0x1800u;
inline constexpr u32 X280_PROF_OFF     = 0x090000u;
inline constexpr u32 X280_PROF_CAP     = 4096u;
inline constexpr u32 X280_COL_DONE_LO  = 0x2E000000u + X280_COL_DONE_OFF;
inline constexpr u32 X280_INLINE_OFF = 0x0B0000, INLINE_SLOTS = 16, INLINE_BYTES = 16384, CMD_STAGE_SIZE = 0x40000;
inline constexpr u32 X280_AUX_MB_OFF = 0x10000, X280_AUX_DONE_OFF = X280_CTRL_OFF + 0xC00;
inline constexpr u32 X280_MAX_VOCAB = 262144, SAMPLE_ARG_BYTES = 88;
inline constexpr u32 SAMPLE_F32 = 1u << 0, SAMPLE_RAW_U01 = 1u << 1;

// Aux cluster OOB profiler memory map (relative to cluster base)
inline constexpr u32 OOB_CTRL_OFF = 0x010100, OOB_TILES_OFF = 0x010200, OOB_SNAP_OFF = 0x010800;
inline constexpr u32 OOB_RING_OFF = 0x100000, OOB_RING_CAP = 16384;

// Built-in X280 PKT_CPU_CALL op IDs
inline constexpr u32 CPU_OP_NOP    = 0;
inline constexpr u32 CPU_OP_SAMPLE = 1;

// Host <-> X280 MMIO control, mailbox, ring, stats, and OOB profiler structs
struct AuxMailbox {
  volatile u32 ready, cluster_id, local_bank, n_banks;
  volatile u64 go_gen;
  volatile u32 pad[2], op, bytes;
  volatile u64 dst, src;
  volatile u32 bank_mask, trap_cause;
};
struct RingEntry { volatile u32 lo, hi, bytes, pad; };
struct ProfEvent { u64 start_mtime, end_mtime; u32 seq, opcode, aux0, aux1; };
struct StatsBlock {
  volatile u32 cp_work_done, cp_prog_count, cp_code_gen, cp_exec_count;
  volatile u32 dma_copy_count, cpu_call_count, khz, n_workers, n_banks;
  volatile u32 prof_head, prof_enable, last_sample_tok;
  volatile u64 cp_launch_ticks, cp_wait_ticks, cp_code_ticks;
  volatile u64 dma_bytes_total, dma_ticks_total, cpu_call_ticks;
  volatile u64 trap_cause[4], trap_epc[4], trap_tval[4];
  volatile u64 sample_read_ticks, sample_compute_ticks;
  volatile u32 aux_mask, pad;
  u64 aux_gen;
};
struct CtrlHdr { volatile u32 wptr, rptr; volatile u64 timeline; u32 pad[4]; volatile u32 ready; };
struct OobCtrl {
  volatile u32 cmd, mode, n_tiles, n_harts, period_ticks, noc_mode, head, active_mask;
  volatile u64 start_mtime, stop_mtime;
};
struct OobSample {
  u64 mtime;
  u32 tile_id, meta, pc[5];
  u32 noc0_rd_w, noc0_wr_w, noc1_rd_w, noc1_wr_w;
  u32 fpu_cyc, fpu_act, sfpu_act, unpack_act, pack_act, stall_act, l1_grant;
};

// Wire views alias the aligned u32 staging buffer directly to avoid copies.
struct [[gnu::may_alias]] ExecPkt {
  u32 opcode, arg_bytes, prog_lo, prog_hi, prog_bytes, pad, id_lo, id_hi;
};
struct [[gnu::may_alias]] SyncPkt { u32 opcode, flags, addr_lo, addr_hi, value, reserved[3]; };
struct [[gnu::may_alias]] CopyPkt { u32 opcode, flags, dst_lo, dst_hi, src_lo, src_hi, bytes, reserved; };
struct [[gnu::may_alias]] LinkPkt { u32 opcode, flags, addr_lo, addr_hi, bytes, coord, reserved[2]; };
struct [[gnu::may_alias]] CpuCallPkt { u32 opcode, op_id, flags, arg_bytes, res_lo, res_hi, pad[2]; };

struct PacketView {
  const u32 *words;
  u32 opcode() const { return words[0]; }
  const u32 *payload() const { return words + PKT_BYTES / sizeof(u32); }
  template<class T> const T &as() const {
    static_assert(sizeof(T) == PKT_BYTES && alignof(T) == alignof(u32));
    return *reinterpret_cast<const T *>(words);
  }
};
// ---- ERISC1 TT-link rings ----
inline constexpr u32 LINK_BOX = 0x2C000, LINK_DESC = LINK_BOX + 0x40, LINK_REQ = LINK_BOX + 0x80;
inline constexpr u32 LINK_DONE = LINK_BOX + 0xC0, LINK_SLOTS = 8, LINK_BYTES = 0x4000;
constexpr u32 link_count(u32 bytes) { return (bytes + LINK_BYTES - 1) / LINK_BYTES; }
constexpr u32 link_slot(u32 seq)    { return seq & (LINK_SLOTS - 1); }
constexpr u32 link_credit(u32 s)    { return 0x2D000 + s * 64; }
constexpr u32 link_tx(u32 s)        { return 0x2E000 + s * (LINK_BYTES + 64); }
constexpr u32 link_rx(u32 s)        { return 0x4F000 + s * (LINK_BYTES + 64); }
constexpr u32 link_ready(u32 s)     { return link_tx(s) + LINK_BYTES; }
constexpr u32 link_flag(u32 s)      { return link_rx(s) + LINK_BYTES; }
constexpr u32 link_work(u32 i)      { return LINK_BOX + 0x100 + 16 * i; }

static_assert(SEND_STAGE + QN * 16 <= EXCHANGE_STAGE && EXCHANGE_STAGE + 32 <= DISPATCH_SLOT0);
static_assert(KERNEL_CTRL + CTRL_MAX <= PROG_SLOT0);
static_assert(X280_RING_OFF + QUEUE_DEPTH * QUEUE_ENTRY_BYTES <= X280_STATS_OFF);
static_assert(X280_PROF_OFF + X280_PROF_CAP * 32 <= X280_INLINE_OFF && X280_INLINE_OFF + INLINE_SLOTS * INLINE_BYTES <= 0x100000);
static_assert(link_tx(LINK_SLOTS) <= link_rx(0) && link_rx(LINK_SLOTS) <= 0x70000 && link_work(140) <= link_credit(0));

// ---- DRAM bank ports and 4 KiB page striping (8 banks on P150, 7 on P100A) ----
inline constexpr u16 dram_ports[DRAM_BANKS][3] = {
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1},
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552},
};

constexpr u32 noc_x(u32 lx) { return lx + (lx >= 7 ? 3u : 1u); }
constexpr bool is_tile(u32 hi) { return (hi >> 30) == 1; }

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
  if (r >= 7u) r -= 7u;
#endif
  return {q << 12, r};
}
