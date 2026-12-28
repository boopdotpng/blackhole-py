#pragma once
#include <stddef.h>
#include <stdint.h>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using s32 = int32_t;

#define FW_ABI_WORD 0x42480005
inline constexpr u32 FW_ABI_VERSION = FW_ABI_WORD;  // "BH" v5

// ---- Grid & worker L1 memory map ----
inline constexpr u32 L1_SIZE = 0x180000, GRID_ROWS = 10, DRAM_BANKS = 8;

// Core info & handshakes (0x0000 holds `jal WORKER_BASE`; 0x10 is ARC Doppler throttle).
inline constexpr u32 CORE_X = 0x74, CORE_Y = 0x14, CORE_ID = 0x18, CORE_NOC = 0x1C;
inline constexpr u32 GRID_X = 0x20, GRID_Y = 0x24, NUM_WORKERS = 0x28, CP_NOC = 0x2C;
inline constexpr u32 NCRISC_GO = 0x30, WORK_READY = 0x34, STEP_EPOCH = 0x38, TRISC_BOOT = 0x3C;
inline constexpr u32 COL_DONE = 0x40, COL_SELF = 0x50;
inline constexpr u32 LINK_NOC = 0x60, DRAM_BANKS_ADDR = 0x64, LINK_RANK = 0x68, LINK_LANE = 0x6C, LINK_LINKS = 0x70;
inline constexpr u32 READ_STAGE = 0x80, READ_STAGE_SIZE = 0x100;

// Unified worker firmware jump table at WORKER_BASE (all entries preserve t1..t6).
inline constexpr u32 WORKER_BASE = 0x200, FLAG_STAGE = 0x4800, SEND_STAGE = 0x4900;
inline constexpr u32 FW_WAIT = WORKER_BASE + 0x04, FW_ATOMIC = WORKER_BASE + 0x08, FW_BCAST = WORKER_BASE + 0x0C;
inline constexpr u32 FW_SEND = WORKER_BASE + 0x10, FW_STREAM = WORKER_BASE + 0x14, FW_EXCHANGE = WORKER_BASE + 0x18;
inline constexpr u32 WORKER_ABI_OFF = 0x1C, RECT_ALL = 1u << 25;
constexpr u32 tile_addr(u32 coord) { return (1u << 30) | coord; }

struct StreamDesc {
  u32 buf_ptr, off, step, local, size, depth, total, in, out, first;
  u32 rect, cred, peers, phase, rows, pitch, l1_stride, slot_step, flags, dims_ptr;
};
static_assert(sizeof(StreamDesc) == 80);

// Dispatch slots, write staging, CB control, PMC, and 2 x 32 KiB ping-pong program slots.
inline constexpr u32 DISPATCH_SLOT0 = 0x4A00, DISPATCH_SLOT_BYTES = 0x200, SLOT_ARGS = 0x40;
inline constexpr u32 ARG_BYTES = DISPATCH_SLOT_BYTES - SLOT_ARGS;
inline constexpr u32 WRITE_STAGE = 0x4E00, WRITE_STAGE_SIZE = 0x200, KERNEL_CTRL = 0x5000, CTRL_MAX = 0xC00;
inline constexpr u32 PMC_TABLE = 0x5C00, PMC_RELEASE = 0x5DF0, PMC_ROW = 0x5E00, PMC_BYTES = 448;
inline constexpr u32 PROG_SLOT0 = 0x6000, PROG_SLOT_BYTES = 0x8000, PROG_SLOTS = 2, PROG_HDR_BYTES = 64;
inline constexpr u32 DATA_BASE = PROG_SLOT0 + PROG_SLOTS * PROG_SLOT_BYTES;
inline constexpr u32 PROG_DMA_ONLY = 1u << 0, SLOT_NEW_CODE = 1u << 1, PROG_READ_PORTS = 1u << 2, PROG_EXCHANGE = 1u << 3;

struct DispatchSlot {
  u32 pc[5], ctrl, flags, code_gen, active, pmc_lo, pmc_hi, pad[5], args[ARG_BYTES / 4];
};
struct ProgramHdr {
  u32 entry[5], ctrl, active, flags, exchange[2], reserved[6];
};
static_assert(offsetof(DispatchSlot, args) == SLOT_ARGS && sizeof(DispatchSlot) == DISPATCH_SLOT_BYTES);
static_assert(sizeof(ProgramHdr) == PROG_HDR_BYTES);

// ---- Queue cores (CP & DMA) ----
inline constexpr u32 QUEUE_STATE = 0x80, QUEUE_STATE_SIZE = 0x100, QUEUE_WPTR = 0x80, QUEUE_RPTR = 0x84;
inline constexpr u32 QUEUE_FAULT = 0x88, QUEUE_READY = 0xA0, QUEUE_ABI = 0xA4, QUEUE_DEBUG = 0xA8;
inline constexpr u32 QUEUE_DEPTH = 64, QUEUE_ENTRY_BYTES = 32, PKT_BYTES = 64, INLINE_BYTES = 128;

inline constexpr u32 CP_BRISC_BASE = 0x200, CP_SCRATCH = 0x4000, CP_WORK_DONE = 0x4080, CP_PROG_COUNT = 0x4090;
inline constexpr u32 CP_CODE_GEN = 0x4094, CP_GO_STAGE = 0x40A0, CP_PMC_DONE = 0x40C0, CP_PMC_RELEASE = 0x40D0;
inline constexpr u32 CP_SLOT_STAGE = 0x4200, CP_RING = 0x5000, CP_CMDBUF_STAGE = 0x6000, CP_CMDBUF_CHUNK = 0x4000;
inline constexpr u32 CP_CACHE_META = 0xA000, CP_CACHE = 0xC000;

inline constexpr u32 DMA_COPY_GO = 0x20, DMA_COPY_DONE = 0x30, DMA_PIPE_PROD = 0x40, DMA_PIPE_CONS = 0x50;
inline constexpr u32 DMA_LINK_CRED = 0x60, DMA_NCRISC_SYNC = 0x70, DMA_COPY_DESC = 0xB0, DMA_SCRATCH = 0x100;
inline constexpr u32 DMA_BRISC_BASE = 0x200, DMA_NCRISC_BASE = 0x4000, DMA_RING = 0x9000;
inline constexpr u32 DMA_CMDBUF_STAGE = 0xA000, DMA_CMDBUF_CHUNK = 0x4000;
inline constexpr u32 DMA_STAGING = 0x10000, DMA_BATCH = 0x20000, DMA_SLOTS = 4;

// ---- HCQ2 packets & faults ----
inline constexpr u32 PKT_EXEC = 1, PKT_WAIT = 3, PKT_SIGNAL = 4, PKT_TIMESTAMP = 5, PKT_COPY = 7, PKT_LINK = 8;
inline constexpr u32 EXEC_INDIRECT = 1u << 0, MAX_COPY = 1u << 30, LINK_TX = 1, LINK_ASYNC = 2, LINK_PUSHED = 4;

// Wire views alias the aligned u32 staging buffer directly to avoid 64B copies.
struct [[gnu::may_alias]] ExecPkt {
  u32 opcode, arg_bytes, prog_lo, prog_hi, prog_bytes, flags, id_lo, id_hi, payload[8];
};
struct [[gnu::may_alias]] SyncPkt { u32 opcode, flags, addr_lo, addr_hi, value_lo, value_hi, reserved[10]; };
struct [[gnu::may_alias]] CopyPkt { u32 opcode, flags, dst_lo, dst_hi, src_lo, src_hi, bytes, reserved[9]; };
struct [[gnu::may_alias]] LinkPkt { u32 opcode, flags, addr_lo, addr_hi, bytes, coord, reserved[10]; };
static_assert(sizeof(ExecPkt) == PKT_BYTES && offsetof(ExecPkt, payload) == 32);
static_assert(sizeof(SyncPkt) == PKT_BYTES && offsetof(SyncPkt, value_lo) == 16);
static_assert(sizeof(CopyPkt) == PKT_BYTES && offsetof(CopyPkt, bytes) == 24);
static_assert(sizeof(LinkPkt) == PKT_BYTES && offsetof(LinkPkt, coord) == 20);

enum class QueueFault : u32 {
  None = 0, InvalidOpcode = 1, InvalidEngine = 2, InvalidLength = 3,
  InvalidProgram = 4, InvalidArguments = 5, InvalidFlags = 6, InvalidCopy = 7,
};
struct FaultRecord { QueueFault code; u32 sequence, offset, opcode, expected, remaining; };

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

static_assert(QUEUE_FAULT + sizeof(FaultRecord) == QUEUE_READY && QUEUE_DEBUG + 8 <= DMA_COPY_DESC);
static_assert(DISPATCH_SLOT0 + 2 * DISPATCH_SLOT_BYTES == WRITE_STAGE);
static_assert(WRITE_STAGE + WRITE_STAGE_SIZE == KERNEL_CTRL && KERNEL_CTRL + CTRL_MAX == PMC_TABLE);
static_assert(PMC_ROW + PMC_BYTES <= PROG_SLOT0 && CP_SLOT_STAGE + 2 * DISPATCH_SLOT_BYTES <= CP_RING);
static_assert(CP_RING + QUEUE_DEPTH * QUEUE_ENTRY_BYTES <= CP_CMDBUF_STAGE);
static_assert(CP_CMDBUF_STAGE + CP_CMDBUF_CHUNK <= CP_CACHE_META);
static_assert(DMA_RING + QUEUE_DEPTH * QUEUE_ENTRY_BYTES <= DMA_CMDBUF_STAGE);
static_assert(DMA_CMDBUF_STAGE + DMA_CMDBUF_CHUNK <= DMA_STAGING);
static_assert(link_tx(LINK_SLOTS) <= link_rx(0) && link_rx(LINK_SLOTS) <= 0x70000);
static_assert(link_work(140) <= link_credit(0));
