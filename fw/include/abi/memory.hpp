#pragma once
#include "abi/types.hpp"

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

// ---- Queue cores (CP & DMA) ----
inline constexpr u32 QUEUE_STATE       = 0x80;
inline constexpr u32 QUEUE_STATE_SIZE  = 0x100;
inline constexpr u32 QUEUE_WPTR        = 0x80;
inline constexpr u32 QUEUE_RPTR        = 0x84;
inline constexpr u32 QUEUE_FAULT       = 0x88;  // FaultRecord
inline constexpr u32 QUEUE_READY       = 0xA0;
inline constexpr u32 QUEUE_ABI         = 0xA4;  // firmware writes FW_ABI_VERSION here at boot
inline constexpr u32 QUEUE_DEBUG       = 0xA8;  // optional current opcode and byte offset
inline constexpr u32 QUEUE_DEPTH       = 64;
inline constexpr u32 QUEUE_ENTRY_BYTES = 32;
inline constexpr u32 PKT_BYTES         = 64;
inline constexpr u32 INLINE_BYTES      = 128;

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
