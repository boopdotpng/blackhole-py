#pragma once

// ---- Worker L1 layout (0x0 holds `jal WORKER_FW_BASE`) ----
#define L1_SIZE          0x180000
// Core info. BRISC writes CORE_* at boot, the host writes GRID_X, NUM_WORKERS and CP_NOC into the boot image.
#define CORE_X           0x10     // logical worker column
#define CORE_Y           0x14     // logical worker row
#define CORE_ID          0x18     // CORE_X * GRID_ROWS + CORE_Y (dense 0..NUM_WORKERS-1)
#define CORE_NOC         0x1C     // own translated NoC0 coord (y << 6 | x)
#define GRID_X           0x20     // logical worker columns
#define GRID_Y           0x24     // logical worker rows (10)
#define NUM_WORKERS      0x28
#define CP_NOC           0x2C     // the CP's NoC0 coord: completions go to its CP_WORK_DONE
// Firmware handshakes
#define NCRISC_GO        0x30     // BRISC -> NCRISC: dispatch slot address; NCRISC writes 0 when done
#define WORK_READY       0x34     // BRISC sets 1 once boot completes
#define STEP_EPOCH       0x38     // CP -> worker: launch bit 31 | seq << 1 | slot, sent after the slot (ordered, same VC)
#define TRISC_BOOT       0x3C     // TRISC0 -> BRISC at boot: 1 once the semaphores are released
#define GRID_ROWS        10
// The completion barrier: a worker's BRISC counts into COL_DONE of its column's leader (worker.c set_column), the leader's own sets
// COL_SELF, and once the whole column is in the leader's NCRISC counts it into the CP's CP_WORK_DONE.
#define COL_DONE         0x40     // atomic-inc target (a 16 B line)
#define COL_SELF         0x50
#define LINK_NOC         0x60     // TILE_ADDR high word for the local ERISC

// BRISC restages a DRAM read whose source and L1 destination differ mod 64 here (lib.c q_move): a NoC read from DRAM keeps the
// source's offset in its 64-byte word, so a buffer view at an odd offset would land shifted.
#define READ_STAGE       0x80
#define READ_STAGE_SIZE  0x100
// The NoC library (lib.c), loaded at boot, occupies [LIB_BASE..LIB_END): kernel services behind a jump table at LIB_BASE, called
// `jalr ra, FW_*(zero)` with the standard calling convention (they preserve t1..t6).
#define LIB_BASE         0x200
#define LIB_END          0x3A00
#define FLAG_STAGE       (LIB_END - 0x200) // lib.c flag_line: 3 rings of 8 x 16 B
#define SEND_STAGE       (LIB_END - 0x80)   // lib.c fw_send: a 16 B flag line per transfer of NCRISC's queue
#define FW_DMA           (LIB_BASE + 0x00)  // (buf_ptr, off, local, size, post_addr, post_val): async 1D
#define FW_DMA2D         (LIB_BASE + 0x04)  // (buf_ptr, off, local, desc, post_addr, post_val, dyn_rows, dyn_size): async 2D
#define FW_WAIT          (LIB_BASE + 0x08)  // (addr_or_cred, target [, npos_skip]): 0 drains; bit31=1 waits npos cred lines != skip
#define FW_BCAST         (LIB_BASE + 0x0C)  // (addr, size, rect_niu [, sent, val]): size==0 -> atomic_inc; sent!=0 -> publish+bcast sent
#define FW_INDEXED       (LIB_BASE + 0x10)  // (buf_ptr, offs_l1, local_l1, count|(item<<16), limit, scratch, post_addr, post_val)
#define FW_READ          (LIB_BASE + 0x14)  // noc_read(lo, hi, offset, size, local): NoC0, waits for the data
#define FW_WRITE         (LIB_BASE + 0x18)  // noc_write(lo, hi, local, size): NoC0, waits for the acks
#define FW_SEND          (LIB_BASE + 0x1C)  // (coord, dst, src, size, flag, val, post_addr, post_val): NCRISC: L1 -> tile coord's L1, then *flag = val there
#define FW_SHARE         (LIB_BASE + 0x20)  // (buf_ptr, off, local, size, sent, val, rect_niu): BRISC: FW_DMA, then FW_BCAST once it lands
#define FW_STREAM        (LIB_BASE + 0x24)  // (const Stream *): a whole loop of FW_DMA / FW_SHARE over a ring in one call
// FW_STREAM's argument (words, anywhere the RISC can load from): `total` slots of `size` bytes, slot i at `off` + i * `step` of the
// buffer (or at off + table[i]) and at local + (i % depth) * size in L1.
//   BRISC reads slot i once *in >= first + i + 1 - depth (the consumer has freed it) and sets *out = first + i + 1 when it is in.
//   NCRISC writes slot i once *in >= first + i + 1 (the producer has filled it) and sets *out = first + i + 1 when it is out.
//   rect: slots are then multicast like FW_SHARE's; slot i is read only once every peer's credit line (cred + 16 * p for p < peers,
//   p != self) is >= i + 1 - depth too.
// It returns once every slot is issued: the last ones complete under later calls, as FW_DMA's do (FW_WAIT(0) drains).
#define STREAM_FIELDS u32 buf_ptr, off, step, table, local, size, depth, total, in, out, first, rect, cred, peers, self;
#define FW_OPEN          (LIB_BASE + 0x28)  // (Channel *, const Stream *): set up a channel for FW_NEXT
#define FW_NEXT          (LIB_BASE + 0x2C)  // (Channel *): wait for room, issue the channel's next slot, advance it
#define FW_PMC           (LIB_BASE + 0x30)  // BRISC: start (0) or stop and save (dispatch slot)
// A channel is a FW_STREAM one slot at a time, for a loop that does other things in between (several buffers in turn). It lives in the
// RISC's private RAM (the stack), so a call loads its arguments at 1-2 cycles each, and the kernel may store to a field between calls
// instead of passing it: `addr` to go somewhere else in the buffer, `total` isn't checked. Its slots lie in one 4 KiB DRAM page each.
#define CHANNEL_FIELDS u32 addr, step;      /* of the next slot in DRAM and from one to the next, in 16 B units */ \
                       u32 at, start, wrap; /* its L1 address, and the ring's bounds */ \
                       u32 size, in, out;   \
                       u32 value, avail;    /* the last slot's *out value, and the one *in last allowed */ \
                       u32 room;            /* avail - *in: the depth for a read, 0 for a write */
// A u64 buffer address naming a tile's L1 (high word): FW_DMA / FW_DMA2D then read (BRISC) or write (NCRISC) that tile, `off` its L1 address
#define TILE_ADDR(coord) (1u << 30 | (coord))
// Resident worker firmware (one image for all 5 RISCs) occupies [WORKER_FW_BASE..WORKER_FW_END).
#define WORKER_FW_BASE   LIB_END
#define WORKER_FW_END    0x4A00
// Double-buffered dispatch slots: launch `epoch` uses slot epoch & 1, written by the CP while the launch before it runs.
// The first cache line carries the five entry points and launch metadata. Kernargs follow at a 64-byte boundary.
#define DISPATCH_SLOT0   0x4A00
#define DISPATCH_SLOT_BYTES 0x200
#define SLOT_PC          0x00     // L1 entry of each role (brisc, ncrisc, trisc0, trisc1, trisc2)
#define SLOT_BASE        0x14     // the program's L1 address (a1)
#define SLOT_CTRL        0x18     // bytes of the CB control region to zero after the kernel
#define SLOT_FLAGS       0x1C
#define SLOT_CODE_GEN    0x20     // latest worker code broadcast, including launches this worker sat out
#define SLOT_ACTIVE      0x24     // active workers
#define SLOT_PMC         0x28     // optional 64-bit pinned host destination for this launch, zero disables
#define SLOT_ARGS        0x40     // kernargs (a0)
#define ARG_BYTES        (DISPATCH_SLOT_BYTES - SLOT_ARGS)
// NCRISC restages a NoC write whose L1 source and remote address differ mod 16 here (lib.c q_move/fw_indexed).
#define WRITE_STAGE      0x4E00
#define WRITE_STAGE_SIZE 0x200
// The CB control region (counters): zeroed at boot and, SLOT_CTRL bytes of it, after each kernel.
#define KERNEL_CTRL      0x5000
#define CTRL_MAX         0xA00
// Reserved only for counter collection: the host loads a selector table once, then each worker stages its own row.
#define PMC_TABLE        0x5600   // count, then packed {mode offset:8, output offset - 0x100:8, select:16}
#define PMC_RELEASE      0x57F0   // CP releases BRISCs to read out only after the end timestamp
#define PMC_ROW          0x5800
#define PMC_BYTES        448
#define PERF_DEBUG       0xFFB12000
// Two worker code arenas, each large enough for any single program.
#define PROG_SLOT0       0x5A00
#define PROG_SLOT_BYTES  0xC000
#define KERNEL_DATA      (PROG_SLOT0 + 2 * PROG_SLOT_BYTES)  // CB rings up to L1_SIZE
// Program header: u32 entry[5] offsets, ctrl bytes, active workers (0 for all), flags. Position independent code follows.
#define PROG_DMA_ONLY    1        // no TRISC work or Tensix state changes
#define PROG_READ_PORTS  4        // the launch reads DRAM more than it writes: endpoint 2 of each bank goes to NoC0 (noc.c)
#define SLOT_NEW_CODE    2        // force invalidation even across a code generation wrap
#define PROG_HDR_BYTES   64

// ---- The CP (compute queue, core (right, 10)) ----
#define CP_BRISC_BASE    0x200
#define CP_BRISC_SIZE    0x3E00
#define CP_SCRATCH       0x4000   // 128 B, 64B-aligned (signal read/write, timestamps)
#define CP_WORK_DONE     0x4080   // atomic-inc target (a 16 B line): columns of workers done, since boot
#define CP_PROG_COUNT    0x4090   // programs the CP has loaded into the cache (for the host to read)
#define CP_CODE_GEN      0x4094   // worker code broadcasts
#define CP_GO_STAGE      0x40A0   // 2 x 16 B: STEP_EPOCH's next value, by parity
#define CP_PMC_DONE      0x40C0   // workers with frozen counters (atomic-inc target)
#define CP_PMC_RELEASE   0x40D0   // constant 1 for PMC_RELEASE multicast
#define CP_SLOT_STAGE    0x4200   // 2 dispatch slots, by parity
#define CP_RING          0x5000   // the ring
#define CP_CMDBUF_STAGE  0x6000
#define CP_CMDBUF_CHUNK  0x4000
#define CP_BUCKETS       0x5800   // 512 hash chain heads in the gap between the ring and command staging
#define CP_BUCKET_COUNT  512
#define CP_CACHE         (CP_CMDBUF_STAGE + CP_CMDBUF_CHUNK)  // remaining L1, [0xA000..0x180000)

// ---- The queue cores: the CP and the DMA core (copy queue, core (right, 11)) ----
// Each runs a ring of QUEUE_DEPTH entries {u64 NoC address, u32 bytes} of command buffers of 64-byte packets (noc.c queue_run).
#define QUEUE_STATE      0x80     // host-zeroed state block before boot (0x80..0x17F)
#define QUEUE_STATE_SIZE 0x100
#define QUEUE_WPTR       0x80     // host doorbell: latest submitted ring entry
#define QUEUE_RPTR       0x84     // latest retired ring entry
#define QUEUE_READY      0xA0     // 1 once the queue runs
#define CP_PMC_ABI       0xA8     // PMC ABI version and maximum record size
#define CP_INLINE_ARGS   0xA4     // CP advertises inline EXEC capacity in bytes here (zero on older firmware)
#define QUEUE_DEPTH      64
#define QUEUE_ENTRY_BYTES 32
#define PKT_BYTES        64
// HCQ2 packet opcodes (16 x u32)
#define PKT_WAIT         3        // p[2..3] address, p[4..5] value: until the u64 there is >= the value (== with p[1] bit 0)
#define PKT_SIGNAL       4        // p[2..3] address, p[4..5] value: store the u64 there
#define PKT_TIMESTAMP    5        // p[2..3] address: store the u64 wall clock there
#define PKT_COPY         7        // DMA core: p[2..6] = dst lo/hi, src lo/hi, bytes
#define PKT_LINK         8        // DMA core: p[1] send, p[2..3] local address, p[4] bytes, p[5] Ethernet coord
#define DMA_LINK_ABI     0xAC
#define PKT_EXEC         1        // CP: p[2..3] program, p[4] its bytes, p[5..6] its id, p[1] inline bytes from p[8], continuing in whole packets
                                  // p[1] == 0: p[7..8] kernargs, p[9] their bytes

#define INLINE_BYTES     128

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
#define LAST_CODE_GEN            (LOCAL_MEM + 0x7F0)  // BRISC, NCRISC: SLOT_CODE_GEN of the last launch
#define THIS_SLOT                (LOCAL_MEM + 0x7E8)  // BRISC, NCRISC: the running launch's dispatch slot, 0 before the first
#define TRISC_CODE_GEN           (LOCAL_MEM + 0x7E4)  // BRISC: SLOT_CODE_GEN of the last launch that ran the TRISCs
#define COL_ACTIVE               (LOCAL_MEM + 0x7E0)  // BRISC, NCRISC: the SLOT_ACTIVE that COL_* are for
#define COL_LEADER               (LOCAL_MEM + 0x7DC)  // the coord of this column's leader, 0 on the leader itself
#define COL_MEMBERS              (LOCAL_MEM + 0x7D8)  // active workers in the column
#define COL_NIU                  (LOCAL_MEM + 0x7D4)  // the NoC to count this core in on: a member's to the leader, the leader's to the CP
#define TRISC_ID                 (LOCAL_MEM + 0x7F4)  // this TRISC's index (0..2), set at boot
#define STACK_TOP                0xFFB01FF0
#define TRISC_STACK_TOP          0xFFB00FF0
#define SOFT_RESET               0xFFB121B0
#define RESET_BRISC              (1u << 11)
#define RESET_NCRISC             (1u << 18)
#define RESET_ALL                0x47800
#define WALL_CLOCK_L             0xFFB121F0
#define WALL_CLOCK_H             0xFFB121F4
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
#define TENSIX_CFG             0xFFEF0000  // Config bank, 4 bytes per word

// Config bank words boot touches
#define CFG_STATE_RESET         4                        // MATH.state_reset: any write zeroes words 0..179
#define CFG_GLOBAL_BASE         180                      // first word state_reset keeps
#define CFG_BANK_WORDS          224
#define CFG_ECC_SCRUBBER        (TENSIX_CFG + 3 * 4)
#define CFG_RISCV_IC_INVALIDATE (TENSIX_CFG + 185 * 4)   // GLOBAL.icache_invalidate
#define CFG_RISC_PREFETCH_CTRL  (TENSIX_CFG + 208 * 4)   // GLOBAL.prefetch_*
#define THD_CFG_TTSYNC          56                       // ThreadConfig word reset_thread() keeps
#define THD_CFG_RESET           67                       // ThreadConfig words reset_thread() zeroes

// Tensix instructions the firmware issues to reset a core
#define ZEROACC_ALL       0x10180000  // ZEROACC(clear_mode=3)
#define SFPENCC_RESET     0x8A00300A  // SFPENCC(imm12_math=3, instr_mod1=10)
#define NOP               0x02000000  // NOP()
#define SFPLOADI_MINUS1   0x7100BF80  // SFPLOADI(imm16=0xBF80): -1.0 as bf16
#define SFPCONFIG_L11     0x910000B0  // SFPCONFIG(config_dest=LReg.NEG_ONE)
#define SEMINIT_ALL       0xA3F003FC  // SEMINIT(max_value=15, sem_sel=0xFF)
#define ZEROSRC_ALL       0x11000007  // ZEROSRC(both_banks=1, srcs=3): both banks of SrcA and SrcB to 0
#define CLEARDVALID_RESET 0x36000001  // CLEARDVALID(reset=1): Src bank pointers -> 0, every bank to the unpackers
#define STALL_UNP_MATH    0xA2040010  // STALLWAIT(stall=UNPACK, wait=MATH): wait for Matrix Unit before Unpacker gives Src
#define UNP_GIVE_SRCA     0x43000101  // UNPACR_NOP(unpacker=0, set_dvalid=1, mode=1): hand the SrcA bank to math
#define UNP_GIVE_SRCB     0x43800101  // UNPACR_NOP(unpacker=1, set_dvalid=1, mode=1): hand the SrcB bank to math
#define SETRWC_ZERO       0x3700000F  // SETRWC(BitMask=15)
#define SETADCXY_ZERO     0x51E0000F  // SETADCXY(CntSetMask=7, BitMask=15)
#define SETADCZW_ZERO     0x54E0000F  // SETADCZW(CntSetMask=7, BitMask=15)

// ---- NoC NIU (two instances: NoC0 for NCRISC streams, NoC1 for BRISC) ----
#define NOC0_REGS           0xFFB20000
#define NOC_INSTANCE_OFFSET 0x10000
#define CMD_BUF_STRIDE      0x800
#define NOC_MAX_BURST       0x4000
#define NOC_ID_LOGICAL      0x148
#define NOC_CLEAR_OUTSTANDING 0x60 // write a tid mask to zero NOC_OUTSTANDING counters
#define NOC_CMD_BUF_AVAIL   0x64   // byte i = free FIFO slots (0..16) in initiator i; 0 when FIFOs disabled
#define NOC_NIU_CFG_0       0x100  // bit 16 = NIU Request FIFO enable
#define NIU_CFG_FIFO_EN     (1u << 16)
#define NOC_OUTSTANDING     0x240  // + 4 * tid: reads and write acks in flight
#define NOC_OUTGOING        0x280  // + 4 * tid: writes not yet sent out of L1
#define CTRL_WRITE          (1u << 1)
#define CTRL_BRCST_PACKET   (1u << 5)
#define CTRL_RESP_MARKED    (1u << 4)  // non-posted: receivers ack once every byte is committed
#define CTRL_VC_STATIC      (1u << 7)

// ---- Topology, translated NoC coordinates (y << 6 | x) ----
#define PCIE_COORD (1u << 24 | 24 << 6 | 19)  // bit 24 selects host memory
#define DRAM_BANKS 8   // p150; the firmware doesn't support p100a's 7
// three NoC endpoints per bank (x 17 for banks 0..3, 18 for 4..7), by y; banks 4..7 are reversed
#define DRAM_PORT_COORDS {                                                       \
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1}, \
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552}}
