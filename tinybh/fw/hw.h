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
#define SLOT_GRID        0x94     // logical gx | gy << 8 | worker count << 16
#define SLOT_PROFILE     0x98     // record the launch's counters (PMC_*)
#define SLOT_COLUMN_COMPLETION 0x9C // full grid: one completion per worker column
#define SLOT_CTRL_BYTES  0xA0     // kernel control bytes to zero on return (<= CTRL_MAX)
#define SLOT_GATE        0xA4     // args an earlier launch of the batch writes: their reads wait for DONE_SEQ (launch overlap)
#define SLOT_BYTES       0xA8     // bytes the CP sends per slot
#define ARG_BYTES        128

#define COLUMN_DONE      0x1C0    // column leader's local arrival counter, + 0x20 for odd epochs (DM_ERR at 0x1C4, below)
// Launch overlap: a worker starts the next launch as soon as it finishes its own part of the last one. Its reads of buffers an
// earlier launch writes, its writes and its shared CBs wait until the CP publishes that every earlier launch has finished.
#define DONE_SEQ         0x1D0    // CP -> worker: the last launch sequence number every worker has finished
#define CUR_EPOCH        0x1D4    // the epoch this worker runs (STEP_EPOCH may already announce the next launch)

// Resident worker firmware (one image for all 5 RISCs) occupies [WORKER_FW_BASE..WORKER_FW_END);
// launch `epoch` runs from code slot epoch & 1 (same parity as its dispatch slot); kernel data starts at CTRL_BASE.
#define WORKER_FW_BASE   0x200
#define WORKER_FW_END    0x4000
#define CODE_SLOT_BASE   0x4000
#define CODE_SLOT_BYTES  0x4000   // bytes per executable kernel image
#define CTRL_BASE        0xC000   // CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
// Data movers (fw/mover.h, fw/engine.c): a BRISC / NCRISC program computes the addresses of its CBs' slots and queues them;
// the firmware's DMA engine moves them. BRISC moves the read CBs (DRAM -> L1, NoC0), NCRISC the write CBs (L1 -> DRAM,
// NoC1) and the column multicasts of read CBs. Each call is a jump at a fixed address under 2 KiB (worker.c), so a
// program in either code slot calls it with one `jalr ra, DM_SLOT(zero)`. Standard calling convention.
#define DM_BEGIN         0x23C    // (table, slot): start the engine on the table's CBs of this RISC; returns at once
#define DM_SLOT          0x240    // (cb, arg, off, bytes, runs, stride): the next slot of this RISC's cb-th CB (counting
                                  // its CBs in table order): `runs` runs of `bytes` from kernel argument `arg`'s buffer
                                  // at off + r * stride, back to back in the slot (bytes < 1 MiB, runs < 128, arg < 16).
                                  // bytes | DM_MORE: the slot continues with the next call's runs (N-D boxes, cat)
                                  // A gather: a part of 0 runs, (cb, arg, table, n | DM_MORE, 0, hi), then the part whose
                                  // runs it addresses, (cb, arg, base, bytes, runs, lo): run r is at base + (i >> 4) * hi +
                                  // (i & 15) * lo, i = the int32 at L1 address table + 4r clamped to [0, n) (n < 1 Mi).
                                  // Rows of row-major storage (hi = 16 lo) or of tiled faces (lo = a face row's bytes).
#define DM_WAIT          0x244    // (addr, value): keep the engine running until the u32 at addr >= value
#define DM_END           0x248    // (): run until every slot queued has moved, then release the NIU
#define DM_EXCHANGE      0x24C    // (src, dst, stride, ranks, arrivals): BRISC all-gather after DM_END (see mover.h)
#define DM_MORE          (1u << 27)
// The table: DM_HDR_WORDS words {CBs | DM_NO_FIFO, window} then per CB DM_CB_WORDS words {cb, slot, mode, ctrl}.
#define DM_HDR_WORDS     2
#define DM_NO_FIFO       (1u << 31) // issue each request and wait for it to leave (the NIU FIFO otherwise). The engine also falls
                                  // back to this when the FIFO has stale entries (DM_ERR bit 30 + role). window: reserved (0)
#define DM_CB_WORDS      4
#define DM_CB            0        // L1 address of slot 0
#define DM_SLOT_BYTES    1        // L1 bytes between slots
#define DM_MODE          2        // depth (reads 1..DM_MAX_DEPTH, writes 1..255) | DM_WRITE | share | group << 16
#define DM_CTRL          3        // the CB's control block (16-byte aligned, DM_CTRL_SHARE bytes plain or DM_CTRL_BYTES shared): full
                                  // count at +0 (the producer's), freed count at +32 (the consumer's), shared state
#define DM_WRITE         0x100    // L1 -> DRAM (NCRISC); else DRAM -> L1 (BRISC)
// Shared reads: every member of the CB queues the same slots. Each slot is read from DRAM by one member, its leader,
// and multicast to the rest. The firmware sets the routes: reads on NoC0, rows and the whole grid multicast on NoC0
// (BRISC), columns on NoC1 (NCRISC). NCRISC also runs the members' side (arrivals, credits): a kernel with a shared
// read needs an NCRISC program even without write CBs.
#define DM_ROW           0x200    // my logical row (13 or 14 workers on p150), the leader rotating slot by slot
#define DM_COL           0x400    // my logical column (8 or 10 workers), the leader rotating
#define DM_ALL           0x600    // every worker of the launch, core 0 leading (the CP and DMA cores excluded)
                                  // group << 16 (DM_ROW / DM_COL): the line splits into consecutive groups of `group`
                                  // (the last may be shorter), each its own CB; 0: the whole line
#define DM_MAX_DEPTH     8        // read slots (multicast arrival and credit arrays). Writes use the full 8-bit depth.
#define DM_MAX_CBS       12       // per RISC, column multicasts included (state in the RISC's private RAM, DM_STATE)
#define DM_CTRL_BYTES    320
#define DM_CTRL_SHARE    64       // shared state in the control block
#define DM_ERR           0x1C4    // sticky (host clears): role + 1 << 24 | CB << 16 | code; bit 30 + role: FIFO had stale entries
#define DM_QUEUE_SLOTS   16       // entries a queue holds; a full queue runs the engine until half of it is issued
#define DM_QUEUE_BYTES   224
// The first nine queues fit below RETURN_PC. The others start just beyond that reserved area.
#define DM_QUEUE_ADDRESS(j) (DM_RING + (j) * DM_QUEUE_BYTES + ((j) >= 9 ? 32 : 0))
#if CTRL_BASE != CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
#error "worker control data must follow the two program slots"
#endif
#define CTRL_MAX         0x1000   // kernel control region (mcast stage, CBs, sflags) cap; zeroed after every kernel
#define KERNEL_DATA_BASE 0xD000   // CTRL_BASE + CTRL_MAX: kernel CBs and buffers, to L1_SIZE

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
                                  // p[8..9] the program's NoC address with EXEC_FETCH, p[10] gated args (EXEC_DEPS),
                                  // p[11] kernel cache id, p[12..13] the PMC host area (EXEC_PROFILE)
#define PKT_WAIT         3        // p[2..3] address, p[4..5] value: until the u64 there is >= the value (== with p[1] bit 0)
#define PKT_SIGNAL       4        // p[2..3] address, p[4..5] value: store the u64 there
#define PKT_TIMESTAMP    5        // p[2..3] address: store the u64 wall clock there. On the CP, a timestamp right after a PKT_EXEC is
                                  // the launch's end (written once its workers finish), one right before it the launch's
                                  // start (its go, or the end of the launch before it if that is later). Neither waits.
#define PKT_COPY         7        // DMA queue: p[2..6] = dst lo/hi, src lo/hi, bytes
#define EXEC_PROFILE     (1u << 1) // PKT_EXEC flag: run the launch alone and record its counters (PMC_*) in the host area at p[12..13]
#define EXEC_FETCH       (1u << 2) // PKT_EXEC flag: first read the program (kernel bytes) from NoC address p[8..9] into CP L1 at p[2]
                                  // (kept in a cache by its id p[11], 0: fetch every time)
#define EXEC_DEPS        (1u << 3) // p[10] is valid: bit i marks an argument an earlier launch in this batch
                                  // writes. See DONE_SEQ for how the worker orders these transfers.

#define CP_WORK_DONE     0x40     // worker completion atomic-inc target, + 0x10 for odd epochs
#define CP_BRISC_BASE    0x200
#define CP_BRISC_SIZE    0x3E00
#define CP_SCRATCH       0x4000   // 128 B, 64B-aligned (signal read/write, timestamps)
#define CP_GO_SRC        (0x4080 + (STEP_EPOCH & 63)) // epoch word, same 64B offset as STEP_EPOCH
#define CP_DONE_SRC      (0x4080 + (DONE_SEQ & 63)) // DONE_SEQ word, same 64B offset
#define CP_DISPATCH_BUF  0x4100   // staged dispatch slot
#define CP_RING          0x5000   // the ring
#define CP_CMDBUF_STAGE  0x8000   // CP_CMDBUF_CHUNK staging buffer for command packets
#define CP_CMDBUF_CHUNK  0x10000
#define CP_KERNELS       0x18000  // kernel cache: every loaded kernel (header + code), fetched from the host (cp.c load_kernel)
#define CP_KERNELS_END   0x160000
#define CP_PMC_TABLE     0x160000 // PMC_TABLE_BYTES: the host area's tables, read for each profiled launch
#define CP_PMC_BEFORE    0x161000 // PMC_CP_REGS x 64 B: the CP's registers before the go (a read keeps its 64 B offset)
#define CP_PMC_AFTER     0x165000 // PMC_CP_REGS x 64 B: after the launch
#define CP_PMC_RECORD    0x169000 // PMC_LAUNCH_BYTES: the record, written to the host area

// ---- Counters of profiled launches (EXEC_PROFILE) ----
// The host area: the worker table, the CP's register list, then PMC_RING records, launch `seq` at seq % PMC_RING.
// Worker table: word 0 = niu | end << 8, then `niu` register addresses (recorded as their change over the launch), then `end`
// entries read when the launch is done: a register address, or (below 1 << 29) a Tensix perf counter select:
// mode register offset | output register offset << 10 | select << 20, offsets from PERF_REGS.
// CP register list: word 0 = n, then n pairs {NoC coord, register address} (DRAM ports), recorded as their change over the launch.
#define PMC_WORKER_TABLE 0x180    // bytes of the worker table (96 words)
#define PMC_CP_LIST      0x180    // host area offset of the CP register list
#define PMC_CP_REGS      256
#define PMC_TABLE_BYTES  0x1000   // the tables, then the records
#define PMC_RING         256
#define PMC_HDR_BYTES    0x40     // record header: seq, workers | rows << 16, start stamp address lo/hi, go lo/hi, done lo/hi
#define PMC_REC_CP       0x40     // record: the CP's register changes (PMC_CP_REGS words)
#define PMC_REC_CORES    0x440    // record: PMC_CORE_BYTES per worker, by CORE_ID
#define PMC_CORE_BYTES   0x180
#define PMC_MAX_CORES    140
#define PMC_LAUNCH_BYTES 0xD640   // PMC_REC_CORES + PMC_MAX_CORES * PMC_CORE_BYTES
// A worker keeps the table and its start snapshot in the last PMC_TAIL_BYTES of the launch's code slot, and writes its record
// to the start of the slot once the kernel is done. A profiled kernel is at most CODE_SLOT_BYTES - PMC_TAIL_BYTES.
#define PMC_TAIL_BYTES   0x200
#define PMC_SNAP         0x180    // tail offset of the start snapshot
#define PERF_REGS        0xFFB12000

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
#define MOVER_ROLE               (LOCAL_MEM + 0x7F4) // BRISC 0, NCRISC 1, set at boot
#define DM_RING                  0xFFB00000  // BRISC / NCRISC: the DMA engine's queues (DM_MAX_CBS x DM_QUEUE_BYTES)
#define DM_STATE                 0xFFB00B00  // BRISC / NCRISC: the DMA engine's state, to DM_STATE_END
#define DM_STATE_END             0xFFB01A00  // the stack keeps 1.5 KiB below STACK_TOP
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
