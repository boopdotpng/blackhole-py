#pragma once

// ---- Worker L1 layout (0x0 holds `jal WORKER_FW_BASE`) ----
#define L1_SIZE          0x180000
// Core info, written once by BRISC at boot; read-only for kernels.
#define CORE_X           0x10     // logical worker column
#define CORE_Y           0x14     // logical worker row
#define CORE_ID          0x18     // CORE_X * GRID_Y + CORE_Y (dense 0..NUM_WORKERS-1)
#define CORE_NOC         0x1C     // own translated NoC0 coord (y << 6 | x)
#define GRID_X           0x20     // logical worker columns
#define GRID_Y           0x24     // logical worker rows
#define NUM_WORKERS      0x28
// Firmware handshakes
#define NCRISC_GO        0x30     // BRISC -> NCRISC: dispatch slot address; NCRISC writes 0 when done
#define WORK_READY       0x34     // BRISC sets 1 once resident boot completes
#define STEP_EPOCH       0x38     // CP -> worker: launch epoch, written after the slot (same ordered VC)
#define TRISC_BOOT       0x3C     // TRISC0 -> BRISC at boot: 1 once the semaphores are released
// Double-buffered dispatch slots: launch `epoch` uses slot epoch & 1, written by the CP while the previous
// launch is still running. Kernels get the slot address in a0; args are at offset 0.
#define DISPATCH_SLOT0   0x40
#define DISPATCH_SLOT_BYTES 0xC0
#define SLOT_ARGS        0x00     // 128 B kernel args (16 x u64)
#define SLOT_PC          0x80     // KERNEL_PC[5] (brisc, ncrisc, trisc0, trisc1, trisc2; 0 = role inactive)
#define SLOT_COLUMN_COMPLETION 0x9C // full grid: one completion per worker column
#define SLOT_CTRL_BYTES  0xA0     // kernel control bytes to zero on return (<= CTRL_MAX)
#define SLOT_BYTES       0xA4     // bytes the CP sends per slot
#define ARG_BYTES        128

#define COLUMN_DONE      0x1C0    // column leader's local arrival counter (ENGINE_ERR at 0x1C4, below)

// Resident worker firmware (one image for all 5 RISCs) occupies [WORKER_FW_BASE..WORKER_FW_END);
// launch `epoch` runs from code slot epoch & 1 (same parity as its dispatch slot); kernel data starts at CTRL_BASE.
#define WORKER_FW_BASE   0x200
#define WORKER_FW_END    0x4000
#define CODE_SLOT_BASE   0x4000
#define CODE_SLOT_BYTES  0x2000   // 8 KiB: a kernel is its TRISC programs + a stream table (tinygrad kernels measure <= 3.8 KB)
#define CTRL_BASE        0x8000   // CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
// Kernel API: a jump at a fixed address under 2 KiB (worker.c), so a kernel in either code slot calls it with one
// `jalr ra, KAPI_STREAMS(zero)`. Standard calling convention.
#define KAPI_STREAMS     0x238    // (table, slot, role): KAPI_BEGIN then KAPI_END: run a table to completion
#define KAPI_BEGIN       0x23C    // (table, slot, role): start the engine on the table's streams of this role; returns at once
#define KAPI_FETCH       0x240    // (queue, arg, off, bytes, runs, stride): queue one slot of a queue stream (S_QUEUE); a
                                  // program can also write the entry itself (ENGINE_RING) and call KAPI_KICK (fw/kapi.h)
#define KAPI_WAIT        0x244    // (addr, value): run the engine until the u32 at addr >= value
#define KAPI_END         0x248    // (): close every queue, run the engine until every stream is done, release the NIU
#define KAPI_KICK        0x24C    // (queue): `kick` entries are pending: issue them (fw/kapi.h's eng_fetch calls it)
// Stream engine (fw/streams.c). A table is STREAMS_HDR_WORDS words {flags, n_streams, 0, 0} then n_streams x
// STREAM_WORDS words:
#define ENGINE_ERR       0x1C4    // sticky (host clears): role + 1 << 24 | stream << 16 | code; bit 30 + role: FIFO had stale entries
#define STREAMS_PER_ENGINE 12      // descriptors per engine: a software limit (state in each RISC's private RAM, ENGINE_STATE)
#define QUEUES_PER_ENGINE 8        // of which queue streams
#define QUEUE_SLOTS      16        // entries a queue holds; a kick that finds it full runs the engine until half are issued
// Queue j of an engine (the j-th S_QUEUE descriptor of that role in the table) is at ENGINE_RING + j * QUEUE_BYTES in the
// RISC's private RAM: u32 pushed (entries), slots (complete slots: entries without MORE), both the program's; issued
// (slots), taken (entries), kick (slots pending before the program kicks), all the engine's; 3 words pad; then QUEUE_SLOTS
// entries of 3 words {off, stride, bytes | runs << 20 | more << 27 | arg << 28} (bytes < 1 MiB, runs < 128) at
// (i % QUEUE_SLOTS). An entry with MORE continues its slot: the next entry's runs land after it. A slot is at most
// QUEUE_SLOTS / 2 entries.
#define QUEUE_BYTES      224
#define Q_MORE           (1u << 27)
#define STREAM_MAX_DEPTH 8
#define STREAMS_HDR_WORDS 4
#define STREAMS_NO_FIFO  1        // header flag: issue with the poll-per-request path
#define STREAM_WORDS     24
#define S_FLAGS          0        // bit 0: write (CB -> DRAM, NCRISC); bits 8..11: kernel argument holding the buffer address
#define S_SINK           2        // S_FLAGS bit, write streams: free each full slot without sending it (read benchmarks)
#define S_OTHER          4        // S_FLAGS bit: run on the other engine (a read on NCRISC / NoC1, a write on BRISC / NoC0)
#define S_QUEUE          8        // S_FLAGS bit: slots come from KAPI_FETCH calls, not the walk (the walk fields are unused)
#define S_CB             1        // L1 address of slot 0
#define S_SLOT_BYTES     2        // L1 stride between slots
#define S_DEPTH          3        // slots (1..4)
#define S_COUNTER        4        // L1 address of the CB's full count (freed count at + 32)
#define S_CHUNK          5        // bytes per chunk (one contiguous run in the buffer and in L1)
#define S_PER_SLOT       6        // chunks per slot
#define S_TOTAL          7        // slots in the whole walk
#define S_CORES          8        // cores the slots are dealt over in contiguous runs (<= 1: every core walks all)
#define S_OFF            9        // buffer byte offset of chunk 0
#define S_COUNT          10       // 4 x chunk counts, innermost first (0 or the last: unbounded)
#define S_STRIDE         14       // 4 x byte strides (two's complement)
#define S_XSTRIDE        18       // byte offset per CORE_X (logical worker column)
#define S_YSTRIDE        19       // byte offset per CORE_Y (logical worker row)
#define S_MCAST          20       // multicast read: members | axis << 8 (0: along the grid row, 1: the column); 0 / 1: none;
                                  // 255 members: every worker of my row / column (the last column is two short on p150)
#define S_MGROUP         0x200    // S_MCAST bit: the row / column splits into consecutive groups of `members` (the last
                                  // may be shorter), each its own multicast
#define S_MSTATE         21       // multicast: 256 B of the control region (arrival words, credits)
#define S_XMAX           22       // clamp of CORE_X * xstride (0: none): the last cores' windows end at the buffer's end
#define S_YMAX           23       // clamp of CORE_Y * ystride (0: none)
#if CTRL_BASE != CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
#error "worker control data must follow the two program slots"
#endif
#define CTRL_MAX         0x1000   // kernel control region (mcast stage, CBs, sflags) cap; zeroed after every kernel
#define KERNEL_DATA_BASE 0x9000   // CTRL_BASE + CTRL_MAX: kernel CBs and buffers, to L1_SIZE

// ---- Queue cores: the CP (compute queue, core (right, 10)) and the DMA core (copy queue, (right, 11)) ----
// Each runs a ring of QUEUE_DEPTH entries {u64 NoC address, u32 bytes} of command buffers of 64-byte packets (noc.c queue_run).
#define QUEUE_STATE      0x80     // host-zeroed state block before boot (0x80..0x17F)
#define QUEUE_STATE_SIZE 0x100
#define QUEUE_WPTR       0x80     // host doorbell: latest submitted ring entry
#define QUEUE_RPTR       0x84     // latest retired ring entry
#define QUEUE_READY      0xA0     // 1 once the queue runs
#define QUEUE_DEPTH      64
#define QUEUE_ENTRY_BYTES 32
#define PKT_BYTES        64

// HCQ2 packet opcodes (16 x u32). WAIT / SIGNAL / TIMESTAMP run on both queues.
#define PKT_EXEC         1        // CP: p[2] kernel addr in CP L1, p[3] kernel bytes, p[4..5] args lo/hi,
                                  // p[6] # workers << 8 | grid rows (see cp.c set_dest), p[7] args bytes,
                                  // p[8..9] the program's NoC address with EXEC_FETCH
#define PKT_WAIT         3        // p[2..3] address, p[4..5] value: until the u64 there is >= the value (== with p[1] bit 0)
#define PKT_SIGNAL       4        // p[2..3] address, p[4..5] value: store the u64 there
#define PKT_TIMESTAMP    5        // p[2..3] address: store the u64 wall clock there
#define PKT_COPY         7        // DMA queue: p[2..6] = dst lo/hi, src lo/hi, bytes
#define EXEC_FETCH       (1u << 2) // PKT_EXEC flag: first read the program (kernel bytes) from NoC address p[8..9] into CP L1 at p[2]

#define CP_WORK_DONE     0x40     // worker completion atomic-inc target
#define CP_BRISC_BASE    0x200
#define CP_BRISC_SIZE    0x3E00
#define CP_SCRATCH       0x4000   // 128 B, 64B-aligned (signal read/write, timestamps)
#define CP_GO_SRC        (0x4080 + (STEP_EPOCH & 63)) // epoch word, same 64B offset as STEP_EPOCH
#define CP_DISPATCH_BUF  0x4100   // staged dispatch slot
#define CP_RING          0x5000   // the ring
#define CP_CMDBUF_STAGE  0x8000   // CP_CMDBUF_CHUNK staging buffer for command packets
#define CP_CMDBUF_CHUNK  0x10000
#define CP_KERNELS       0x18000  // kernel cache: every loaded kernel (header + code), written by the host, up to L1_SIZE

// Kernel header (first 64 bytes of each kernel in CP_KERNELS)
#define PROG_HDR_BYTES   64       // u32 offset[5] of each role's code (0 = inactive) + u32 ctrl_words at +20

// ---- DMA core L1 ----
#define DMA_BATCH        0x20000  // bytes per chunk
#define DMA_SLOTS        4        // staging slots per engine
#define DMA_NCRISC_SYNC  0x10     // NCRISC boot handshake (writes 2 when up)
#define DMA_COPY_GO      0x20     // BRISC -> NCRISC: copy sequence number to start
#define DMA_COPY_DONE    0x30     // NCRISC -> BRISC: copy sequence number finished
#define DMA_PIPE_PROD    0x40     // DRAM-source copy: chunks BRISC has staged
#define DMA_PIPE_CONS    0x50     // DRAM-source copy: chunks NCRISC has written out
#define DMA_COPY_DESC    0xB0     // the copy BRISC shares with NCRISC: dst, src, bytes
#define DMA_SCRATCH      0x100    // 128 B (signal read/write, timestamps)
#define DMA_BRISC_BASE   0x200
#define DMA_BRISC_SIZE   0x3E00
#define DMA_NCRISC_BASE  0x4000
#define DMA_NCRISC_SIZE  0x4000
#define DMA_RING         0x9000   // the ring
#define DMA_CMDBUF_STAGE 0xA000   // DMA_CMDBUF_CHUNK bytes of packets
#define DMA_CMDBUF_CHUNK 0x4000
#define DMA_STAGING      0x10000  // 2 engines x DMA_SLOTS x DMA_BATCH

#define LOCAL_MEM                0xFFB00000  // each RISC's private data RAM
#define RETURN_PC                (LOCAL_MEM + 0x7F0) // where fw.RET_STUB jumps at the end of a kernel (set at boot)
#define TRISC_ID                 (LOCAL_MEM + 0x7F4) // this TRISC's index (0..2), set at boot
#define ENGINE_RING              0xFFB00000  // BRISC / NCRISC: the stream engine's fetch queues (QUEUES_PER_ENGINE x QUEUE_BYTES)
#define ENGINE_STATE             0xFFB00800  // BRISC / NCRISC: the stream engine's state, to ENGINE_STATE_END
#define ENGINE_STATE_END         0xFFB01A00  // the stack keeps 1.5 KiB below STACK_TOP
#define STACK_TOP                0xFFB01FF0
#define TRISC_STACK_TOP          0xFFB00FF0
#define SOFT_RESET               0xFFB121B0
#define RESET_BRISC              (1u << 11)
#define RESET_NCRISC             (1u << 18)
#define RESET_ALL                0x47800
#define WALL_CLOCK_L             0xFFB121F0
#define WALL_CLOCK_H             0xFFB121F8
#define TRISC0_RESET_PC          0xFFB12228
#define TRISC_RESET_PC_OVERRIDE  0xFFB12234
#define NCRISC_RESET_PC          0xFFB12238
#define NCRISC_RESET_PC_OVERRIDE 0xFFB1223C

// ---- Tensix MMIO windows ----
#define REGFILE                0xFFE00000  // this thread's 64 Tensix GPRs
#define INSTRN_BUF             0xFFE40000  // a store pushes one Tensix instruction
#define PC_BUF                 0xFFE80000  // TRISC: blocking pop of the BRISC -> TRISC FIFO
#define PCBUF(i)               (0xFFE80000 + (i) * 0x10000) // BRISC: push; read waits for TRISC i idle
#define SEM_ACCESS(i)          (0xFFE80020 + 4 * (i))       // TRISC: load = semaphore i's value; store odd = decrement, even = increment
#define TENSIX_CFG             0xFFEF0000  // Config bank (hw/cfg.py), 4 bytes per word

// Config bank words boot touches (hw/cfg.py has the fields)
#define CFG_STATE_RESET         4                        // MATH.state_reset: any write zeroes words 0..179
#define CFG_GLOBAL_BASE         180                      // first word state_reset keeps
#define CFG_BANK_WORDS          224
#define CFG_ECC_SCRUBBER        (TENSIX_CFG + 3 * 4)
#define CFG_RISCV_IC_INVALIDATE (TENSIX_CFG + 185 * 4)   // GLOBAL.icache_invalidate
#define CFG_RISC_PREFETCH_CTRL  (TENSIX_CFG + 208 * 4)   // GLOBAL.prefetch_*
#define THD_CFG_TTSYNC          56                       // ThreadConfig word reset_thread() keeps
#define THD_CFG_RESET           67                       // ThreadConfig words reset_thread() zeroes

// Tensix instructions boot issues to reset a core (encodings from hw/isa.py)
#define ZEROACC_ALL       0x10180000  // ZEROACC(clear_mode=3)
#define SFPENCC_RESET     0x8A00300A  // SFPENCC(imm12_math=3, instr_mod1=10)
#define NOP               0x02000000  // NOP()
#define SFPLOADI_MINUS1   0x7100BF80  // SFPLOADI(imm16=0xBF80): -1.0 as bf16
#define SFPCONFIG_L11     0x910000B0  // SFPCONFIG(config_dest=LReg.NEG_ONE)
#define SEMINIT_ALL       0xA31003FC  // SEMINIT(max_value=1, sem_sel=0xFF)
#define ZEROSRC_ALL       0x11000007  // ZEROSRC(both_banks=1, srcs=3): both banks of SrcA and SrcB to 0
#define CLEARDVALID_RESET 0x36000001  // CLEARDVALID(reset=1): Src bank pointers -> 0, every bank to the unpackers
#define UNP_GIVE_SRCA     0x43000101  // UNPACR_NOP(unpacker=0, set_dvalid=1, mode=1): hand the SrcA bank to math
#define UNP_GIVE_SRCB     0x43800101  // UNPACR_NOP(unpacker=1, set_dvalid=1, mode=1): hand the SrcB bank to math
#define SETRWC_ZERO       0x3700000F  // SETRWC(BitMask=15)
#define SETADCXY_ZERO     0x51E0000F  // SETADCXY(CntSetMask=7, BitMask=15)
#define SETADCZW_ZERO     0x54E0000F  // SETADCZW(CntSetMask=7, BitMask=15)

// ---- NoC NIU (two instances: NoC0 for BRISC, NoC1 for NCRISC) ----
#define NOC0_REGS           0xFFB20000
#define NOC_INSTANCE_OFFSET 0x10000
#define CMD_BUF_STRIDE      0x800
#define NOC_MAX_BURST       0x4000
#define NOC_ID_LOGICAL      0x148
#define NOC_CLEAR_OUTSTANDING 0x60 // write a tid mask to zero NOC_OUTSTANDING counters
#define NOC_ATOMIC_RESP_RECEIVED 0x200 // NIU_MST_ATOMIC_RESP_RECEIVED: non-posted atomic return counter
#define NOC_WR_ACK_RECEIVED 0x204  // NIU_MST_WR_ACK_RECEIVED: one per acked packet per receiving tile
#define NOC_OUTSTANDING     0x240  // + 4 * tid: reads and write acks in flight
#define NOC_OUTGOING        0x280  // + 4 * tid: writes not yet sent out of L1
#define CTRL_WRITE          (1u << 1)
#define CTRL_BRCST_PACKET   (1u << 5)
#define CTRL_RESP_MARKED    (1u << 4)  // non-posted: receivers ack once every byte is committed
#define CTRL_BRCST_SRC_INCLUDE (1u << 17) // a multicast also writes the sender's own tile
#define CTRL_VC_STATIC      (1u << 7)

// ---- Topology, translated NoC coordinates (y << 6 | x) ----
#define PCIE_COORD (1u << 24 | 24 << 6 | 19)  // bit 24 selects host memory
#define DRAM_BANKS 8   // p150; the firmware doesn't support p100a's 7
// three NoC endpoints per bank (x 17 for banks 0..3, 18 for 4..7), by y; banks 4..7 are reversed
#define DRAM_PORT_COORDS {                                                       \
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1}, \
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552}}
