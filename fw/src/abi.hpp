// Shared host / compiler / firmware ABI contract (mirrored in tinybh/hw/ & tinybh/{card,queue}.py).
#pragma once
#include <stddef.h>
#include <stdint.h>

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using s16 = int16_t;
using s32 = int32_t;

inline constexpr u32 FW_ABI_VERSION = 0x42480004u;  // "BH" v4

// ---- Grid & worker L1 memory map ----
inline constexpr u32 L1_SIZE         = 0x180000;
inline constexpr u32 GRID_ROWS       = 10;
inline constexpr u32 DRAM_BANKS      = 8;           // 8 on p150, 7 on p100a

// Core info & handshakes (0x0000 holds `jal WORKER_BASE`).
// ARC broadcasts the Doppler throttle counter to 0x10 on every Tensix, including DMA.
inline constexpr u32 CORE_X          = 0x74;        // logical worker column
inline constexpr u32 CORE_Y          = 0x14;        // logical worker row
inline constexpr u32 CORE_ID         = 0x18;        // CORE_X * GRID_ROWS + CORE_Y
inline constexpr u32 CORE_NOC        = 0x1C;        // translated NoC0 coord (y << 6 | x)
inline constexpr u32 GRID_X          = 0x20;        // logical worker columns
inline constexpr u32 GRID_Y          = 0x24;        // logical worker rows (10)
inline constexpr u32 NUM_WORKERS     = 0x28;
inline constexpr u32 CP_NOC          = 0x2C;        // CP's NoC0 coord
inline constexpr u32 NCRISC_GO       = 0x30;        // BRISC -> NCRISC dispatch slot; NCRISC clears to 0
inline constexpr u32 WORK_READY      = 0x34;        // BRISC sets 1 once boot completes
inline constexpr u32 STEP_EPOCH      = 0x38;        // CP -> worker: bit31 | seq<<1 | slot
inline constexpr u32 TRISC_BOOT      = 0x3C;        // TRISC0 -> BRISC at boot
inline constexpr u32 COL_DONE        = 0x40;        // column barrier atomic-inc line
inline constexpr u32 COL_SELF        = 0x50;        // column leader self-done flag
inline constexpr u32 LINK_NOC        = 0x60;        // TILE_ADDR high word for this worker's ERISC1
inline constexpr u32 DRAM_BANKS_ADDR = 0x64;        // enabled GDDR banks (7 on p100a, 8 on p150)
inline constexpr u32 LINK_RANK       = 0x68;        // dense slot on ERISC1 (cid / links)
inline constexpr u32 LINK_LANE       = 0x6C;        // ERISC1 lane (cid % links)
inline constexpr u32 LINK_LINKS      = 0x70;        // striped ERISC1 link count (0 or 1 = single)
inline constexpr u32 READ_STAGE      = 0x80;        // BRISC unaligned DRAM read staging
inline constexpr u32 READ_STAGE_SIZE = 0x100;

// Unified worker firmware (runtime + NoC library) occupies [WORKER_BASE..WORKER_END).
// Kernels invoke jump-table entries via `jalr ra, FW_*(zero)`; all preserve t1..t6.
inline constexpr u32 WORKER_BASE     = 0x200;
inline constexpr u32 WORKER_END      = 0x4A00;
inline constexpr u32 FLAG_STAGE      = 0x4800;      // 2 NIUs x 8 x 16B flag staging rings
inline constexpr u32 SEND_STAGE      = 0x4900;      // 8 x 16B NCRISC send flag staging

inline constexpr u32 FW_WAIT         = WORKER_BASE + 0x04;  // (addr, target): wait *addr >= target, or drain if addr == 0
inline constexpr u32 FW_INC          = WORKER_BASE + 0x08;  // (addr, coord_niu): posted remote *addr += 1 (bit24 = NIU)
inline constexpr u32 FW_ATOMIC       = WORKER_BASE + 0x0C;  // (addr, delta, response): acknowledged local L1 *addr += delta
inline constexpr u32 FW_BCAST        = WORKER_BASE + 0x10;  // (addr, size, rect_niu, sent, val): L1 multicast or barrier release
inline constexpr u32 FW_SEND         = WORKER_BASE + 0x14;  // (coord, dst, src, size, flag, val): NCRISC L1 -> peer L1
inline constexpr u32 FW_STREAM       = WORKER_BASE + 0x18;  // (const StreamDesc *, u32 n): N concurrent 1D/2D/N-D streams
inline constexpr u32 FW_EXCHANGE     = WORKER_BASE + 0x1C;  // (src, dst, size, workers, desc): multi-link ERISC1 exchange
inline constexpr u32 WORKER_ABI_OFF  = 0x20;                // FW_ABI_VERSION word embedded in worker.bin

inline constexpr u32 RECT_ALL        = 1u << 25;    // FW_BCAST/FW_STREAM rect_niu: multicast to all active workers
inline constexpr u32 STREAM_MAX_DIMS = 6;
inline constexpr u32 STREAM_MAX_N    = 8;
inline constexpr u32 STREAM_PEER     = 1u << 0;
constexpr u32 tile_addr(u32 coord) { return (1u << 30) | coord; }

struct StreamDesc {
  u32 buf_ptr, off, step, local, size, depth, total, in, out, first;
  u32 rect, cred, peers, phase, rows, pitch, l1_stride, slot_step, flags, dims_ptr;
};
static_assert(sizeof(StreamDesc) == 80);

// Double-buffered dispatch slots, write staging, CB control counters, PMC buffer
inline constexpr u32 DISPATCH_SLOT0      = 0x4A00;
inline constexpr u32 DISPATCH_SLOT_BYTES = 0x200;
inline constexpr u32 SLOT_ARGS           = 0x40;
inline constexpr u32 ARG_BYTES           = DISPATCH_SLOT_BYTES - SLOT_ARGS;

struct DispatchSlot {
  u32 pc[5];      // L1 entry PC of each role (brisc, ncrisc, trisc0..2)
  u32 ctrl;       // bytes of KERNEL_CTRL to zero after launch
  u32 flags;      // PROG_DMA_ONLY | PROG_READ_PORTS | SLOT_NEW_CODE
  u32 code_gen;   // latest worker code broadcast generation
  u32 active;     // active workers
  u32 pmc_lo;     // optional 64-bit pinned host destination (0 = disabled)
  u32 pmc_hi;
  u32 pad[5];
  u32 args[ARG_BYTES / 4];
};
static_assert(offsetof(DispatchSlot, args) == SLOT_ARGS);
static_assert(sizeof(DispatchSlot) == DISPATCH_SLOT_BYTES);

inline constexpr u32 WRITE_STAGE      = 0x4E00;
inline constexpr u32 WRITE_STAGE_SIZE = 0x200;
inline constexpr u32 KERNEL_CTRL      = 0x5000;
inline constexpr u32 CTRL_MAX         = 0xC00;
inline constexpr u32 PMC_TABLE        = 0x5C00;
inline constexpr u32 PMC_RELEASE      = 0x5DF0;
inline constexpr u32 PMC_ROW          = 0x5E00;
inline constexpr u32 PMC_BYTES        = 448;

// Static 2 x 32 KiB ping-pong worker program slots; scratch grows up from DATA_BASE.
inline constexpr u32 PROG_SLOT0       = 0x6000;
inline constexpr u32 PROG_SLOT_BYTES  = 0x8000;
inline constexpr u32 PROG_SLOTS       = 2;
inline constexpr u32 DATA_BASE        = PROG_SLOT0 + PROG_SLOTS * PROG_SLOT_BYTES;  // 0x16000
inline constexpr u32 PROG_HDR_BYTES   = 64;

inline constexpr u32 PROG_DMA_ONLY    = 1u << 0;
inline constexpr u32 SLOT_NEW_CODE    = 1u << 1;
inline constexpr u32 PROG_READ_PORTS  = 1u << 2;
inline constexpr u32 PROG_EXCHANGE    = 1u << 3;

struct ProgramHdr {
  u32 entry[5];
  u32 ctrl;
  u32 active;
  u32 flags;
  u32 exchange[2];  // host-only: (bytes_per_worker, rounds)
  u32 reserved[6];
};
static_assert(sizeof(ProgramHdr) == PROG_HDR_BYTES);

// ---- Queue cores (CP & DMA) ----
inline constexpr u32 QUEUE_STATE       = 0x80;
inline constexpr u32 QUEUE_STATE_SIZE  = 0x100;
inline constexpr u32 QUEUE_WPTR        = 0x80;
inline constexpr u32 QUEUE_RPTR        = 0x84;
inline constexpr u32 QUEUE_READY       = 0xA0;
inline constexpr u32 QUEUE_ABI         = 0xA4;  // firmware writes FW_ABI_VERSION here at boot
inline constexpr u32 QUEUE_DEPTH       = 64;
inline constexpr u32 QUEUE_ENTRY_BYTES = 32;
inline constexpr u32 PKT_BYTES         = 64;
inline constexpr u32 INLINE_BYTES      = 128;

// HCQ2 packet opcodes (64-byte aligned packets)
inline constexpr u32 PKT_EXEC          = 1;
inline constexpr u32 PKT_WAIT          = 3;
inline constexpr u32 PKT_SIGNAL        = 4;
inline constexpr u32 PKT_TIMESTAMP     = 5;
inline constexpr u32 PKT_COPY          = 7;
inline constexpr u32 PKT_LINK          = 8;
inline constexpr u32 EXEC_INDIRECT     = 1u << 0;

struct ExecPkt {
  u32 opcode;      // PKT_EXEC
  u32 arg_bytes;   // 0..ARG_BYTES
  u32 prog_lo;     // program address lo
  u32 prog_hi;     // program address hi
  u32 prog_bytes;  // <= PROG_SLOT_BYTES
  u32 flags;       // 0: inline args at payload[0..], EXEC_INDIRECT: u64 args_addr at payload[0..1]
  u32 id_lo;       // 64-bit program ID
  u32 id_hi;
  u32 payload[8];  // byte offset 32 (32B aligned); inline args may span following packets
};
static_assert(offsetof(ExecPkt, payload) == 32);
static_assert(sizeof(ExecPkt) == PKT_BYTES);

// CP L1 layout (core (right, 10))
inline constexpr u32 CP_BRISC_BASE     = 0x200;
inline constexpr u32 CP_SCRATCH        = 0x4000;  // 128B (64B aligned)
inline constexpr u32 CP_WORK_DONE      = 0x4080;  // column completions since boot
inline constexpr u32 CP_PROG_COUNT     = 0x4090;  // host-readable CP cache fill counter
inline constexpr u32 CP_CODE_GEN       = 0x4094;  // host-readable worker code broadcast counter
inline constexpr u32 CP_GO_STAGE       = 0x40A0;  // 2 x 16B: STEP_EPOCH value by parity
inline constexpr u32 CP_PMC_DONE       = 0x40C0;  // workers with frozen PMC counters
inline constexpr u32 CP_PMC_RELEASE    = 0x40D0;  // constant 1 for PMC_RELEASE multicast
inline constexpr u32 CP_SLOT_STAGE     = 0x4200;  // 2 x DispatchSlot by parity
inline constexpr u32 CP_RING           = 0x5000;  // 64 x 32B ring entries
inline constexpr u32 CP_CMDBUF_STAGE   = 0x6000;  // 16 KiB command staging
inline constexpr u32 CP_CMDBUF_CHUNK   = 0x4000;
inline constexpr u32 CP_CACHE_META     = 0xA000;  // CP program cache metadata (8 KiB)
inline constexpr u32 CP_CACHE          = 0xC000;  // variable-size FIFO program store [0xC000..0x180000)

// DMA core L1 layout (core (right, 11))
inline constexpr u32 DMA_NCRISC_SYNC   = 0x70;
inline constexpr u32 DMA_COPY_GO       = 0x20;
inline constexpr u32 DMA_COPY_DONE     = 0x30;
inline constexpr u32 DMA_PIPE_PROD     = 0x40;
inline constexpr u32 DMA_PIPE_CONS     = 0x50;
inline constexpr u32 DMA_LINK_CRED     = 0x60;
inline constexpr u32 DMA_COPY_DESC     = 0xB0;
inline constexpr u32 DMA_SCRATCH       = 0x100;
inline constexpr u32 DMA_BRISC_BASE    = 0x200;
inline constexpr u32 DMA_NCRISC_BASE   = 0x4000;
inline constexpr u32 DMA_RING          = 0x9000;
inline constexpr u32 DMA_CMDBUF_STAGE  = 0xA000;
inline constexpr u32 DMA_CMDBUF_CHUNK  = 0x4000;
inline constexpr u32 DMA_STAGING       = 0x10000;
inline constexpr u32 DMA_BATCH         = 0x20000;
inline constexpr u32 DMA_SLOTS         = 4;

// ---- Compiler-invariant Tensix reset defaults (kept in worker.cpp to save ~200B/kernel) ----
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
