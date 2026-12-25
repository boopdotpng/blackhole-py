#pragma once
#include "abi/memory.hpp"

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

static_assert(DISPATCH_SLOT0 + 2 * DISPATCH_SLOT_BYTES == WRITE_STAGE);
static_assert(WRITE_STAGE + WRITE_STAGE_SIZE == KERNEL_CTRL);
static_assert(KERNEL_CTRL + CTRL_MAX == PMC_TABLE);
static_assert(PMC_ROW + PMC_BYTES <= PROG_SLOT0);
static_assert(CP_SLOT_STAGE + 2 * DISPATCH_SLOT_BYTES <= CP_RING);
static_assert(CP_RING + QUEUE_DEPTH * QUEUE_ENTRY_BYTES <= CP_CMDBUF_STAGE);
static_assert(CP_CMDBUF_STAGE + CP_CMDBUF_CHUNK <= CP_CACHE_META);
static_assert(DMA_RING + QUEUE_DEPTH * QUEUE_ENTRY_BYTES <= DMA_CMDBUF_STAGE);
static_assert(DMA_CMDBUF_STAGE + DMA_CMDBUF_CHUNK <= DMA_STAGING);
