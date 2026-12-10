#pragma once

#define ROLE_BRISC  0
#define ROLE_NCRISC 1
#define ROLE_TRISC0 2
#define ROLE_TRISC1 3
#define ROLE_TRISC2 4

// ---- Worker L1 layout (0x0 holds `jal WORKER_FW_BASE`) ----
#define L1_SIZE          0x180000
// Multi-device routing info, written at boot (default single-card) and updated by tinybh.eth.Link.
#define DEVICE_ID        0x04     // logical device rank (0..NUM_DEVICES-1)
#define NUM_DEVICES      0x08     // total connected devices (1 for single-card)
#define ETH_LINK_COUNT   0x0C     // active ERISC bridge channels to peer (0..4)
// Core info, written once by BRISC at boot; read-only for kernels.
#define CORE_X           0x10     // logical worker column
#define CORE_Y           0x14     // logical worker row
#define CORE_ID          0x18     // CORE_X * GRID_Y + CORE_Y (dense 0..NUM_WORKERS-1)
#define CORE_NOC         0x1C     // own translated NoC0 coord (y << 6 | x)
#define GRID_X           0x20     // logical worker columns
#define GRID_Y           0x24     // logical worker rows
#define NUM_WORKERS      0x28
#define NUM_DRAM_BANKS   0x2C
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
#define SLOT_PROFILE     0xA4     // 1: bracket this launch with the Tensix perf counters (EXEC_PROFILE)
#define SLOT_BYTES       0xA8     // bytes the CP sends per slot
#define ARG_BYTES        128

#define COLUMN_DONE      0x1C0    // column leader's local arrival counter (ENGINE_ERR at 0x1C4, below)
#define DRAM_PORTS       0x1C8    // 8 x 3 x u16 translated DRAM_PORT_COORDS[bank][port], written once at boot
#define ETH_LINK_COORDS  0x1F8    // up to 4 x u16 logical (translated) coords of active ERISC bridge tiles, valid on both NoCs

// Resident worker firmware (one image for all 5 RISCs) occupies [WORKER_FW_BASE..WORKER_FW_END);
// launch `epoch` runs from code slot epoch & 1 (same parity as its dispatch slot); kernel data starts at CTRL_BASE.
#define WORKER_FW_BASE   0x200
#define WORKER_FW_END    0x4000
#define CODE_SLOT_BASE   0x4000
#define CODE_SLOT_BYTES  0x2000   // 8 KiB: a kernel is its TRISC programs + a stream table (tinygrad kernels measure <= 3.8 KB)
#define CTRL_BASE        0x8000   // CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
// Kernel API (fw/kernel_noc.c): a jump table at a fixed address under 2 KiB, so a kernel in either code slot calls an
// entry with one `jalr ra, KAPI_x(zero)`. Standard calling convention. Append new entries; never reorder.
#define KAPI_BASE        0x210
#define KAPI_NOC_INIT    0x210    // (niu)
#define KAPI_DMA         0x214    // (off, &ext_u64, l1, size, tid, write, niu); tid == 0: synchronous
#define KAPI_DMA_WAIT    0x218    // (tid, writes, niu)
#define KAPI_ATOMIC      0x21C    // (addr, coord, delta, niu)
#define KAPI_MCAST       0x220    // (rect, src, dst, size, val, flag, include_self, niu)
#define KAPI_PUT         0x224    // (src, dst, size, coord, niu)
#define KAPI_ETH_SEND    0x228    // (op, coord_or_rect, dst, size, src, flag, val, niu)
#define KAPI_L1_COPY     0x22C    // (dst, src, nbytes, count, stride)
#define KAPI_L1_ZERO     0x230    // (dst, nbytes, count, stride)
#define KAPI_STREAM_FILL 0x234    // (&ext_u64, off, l1, size_rows, state, rect, leader, members_slots_stride)
#define KAPI_STREAMS     0x238    // (table, slot, role): run the stream table's reads (role 0, BRISC) or writes (1, NCRISC)
// Stream engine (fw/streams.c). A table is STREAMS_HDR_WORDS words {flags, n_streams, 0, 0} then n_streams x
// STREAM_WORDS words:
#define ENGINE_ERR       0x1C4    // sticky (host clears): role + 1 << 24 | stream << 16 | code; bit 30 + role: FIFO had stale entries
#define STREAMS_PER_ENGINE 6
#define STREAMS_HDR_WORDS 4
#define STREAMS_NO_FIFO  1        // header flag: issue with the poll-per-request path
#define STREAM_WORDS     24
#define S_FLAGS          0        // bit 0: write (CB -> DRAM, NCRISC); bits 8..11: kernel argument holding the buffer address
#define S_SINK           2        // S_FLAGS bit, write streams: free each full slot without sending it (read benchmarks)
#define S_OTHER          4        // S_FLAGS bit: run on the other engine (a read on NCRISC / NoC1, a write on BRISC / NoC0)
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
#define S_MCAST          20       // multicast read: members | axis << 8 (0: along the grid row, 1: the column); 0 / 1: none
#define S_MSTATE         21       // multicast: 256 B of the control region (arrival words, credits)
#if CTRL_BASE != CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
#error "worker control data must follow the two program slots"
#endif
#define CTRL_MAX         0x1000   // kernel control region (mcast stage, CBs, sflags) cap; zeroed after every kernel
#define KERNEL_DATA_BASE 0x9000   // CTRL_BASE + CTRL_MAX: kernel CBs and buffers, to L1_SIZE

// ---- Command Processor (CP) core L1 (single compute queue, core (right, 10)) ----
#define CP_WORK_DONE     0x40     // worker completion atomic-inc target
#define CP_STATE         0x80     // host-initialized state block (0x80..0x17F)
#define CP_STATE_SIZE    0x100
#define CP_WPTR          0x80     // host doorbell: latest submitted IB sequence
#define CP_RPTR          0x84     // CP retired IB sequence
#define CP_READY         0xA0     // CP writes 1 once booted
#define CP_ETH_COORD     0xA4     // logical coord of the primary ERISC bridge tile (0 = single-card)
#define CP_ETH_BARRIER_DONE 0xB0  // incremented by primary ERISC1 when peer barrier arrives (16B-aligned atomic target)
#define CP_BRISC_BASE    0x200
#define CP_BRISC_SIZE    0x3E00
#define CP_SCRATCH       0x4000   // 128 B, 64B-aligned (signal read/write, timestamps)
#define CP_GO_SRC        (0x4080 + (STEP_EPOCH & 63)) // epoch word, same 64B offset as STEP_EPOCH
#define CP_DISPATCH_BUF  0x4100   // staged dispatch slot
#define CP_RING          0x5000   // CP_DEPTH x CP_IB_BYTES indirect buffer ring
#define CP_DEPTH         64
#define CP_IB_BYTES      32
#define CP_CMDBUF_STAGE  0x8000   // CP_CMDBUF_CHUNK staging buffer for command packets
#define CP_CMDBUF_CHUNK  0x10000
#define CP_KERNELS       0x18000  // kernel cache: every loaded kernel (header + code), written by the host, up to L1_SIZE
#define CP_PKT_BYTES     64       // fixed 64-byte HCQ2 packet size

// Minimal HCQ2 packet opcodes (64 bytes each, 16 x u32)
#define PKT_NOP          0
#define PKT_EXEC         1        // p[2] kernel addr in CP L1, p[3] kernel bytes, p[4..5] args lo/hi,
                                  // p[6] # workers << 8 | grid rows (see cp.c set_dest), p[7] args bytes,
                                  // p[8..9] the program's NoC address with EXEC_FETCH
#define PKT_WAIT         3
#define PKT_SIGNAL       4
#define PKT_TIMESTAMP    5
#define PKT_COPY         7        // DMA queue only: p[2..6] = dst lo/hi, src lo/hi, bytes
#define EXEC_SYNC_ETH    (1u << 0) // PKT_EXEC flag: synchronize peer CP over ERISC before launch
#define EXEC_PROFILE     (1u << 1) // PKT_EXEC flag: workers start/stop their perf counters around this launch
#define EXEC_FETCH       (1u << 2) // PKT_EXEC flag: first read the program (kernel bytes) from NoC address p[8..9] into CP L1 at p[2]

// Kernel header (first 64 bytes of each kernel in CP_KERNELS)
#define PROG_HDR_BYTES   64       // u32 offset[5] of each role's code (0 = inactive) + u32 ctrl_words at +20

// ---- DMA core L1 (COPY:0 queue, core (right, 11)): an HCQ2 ring like the CP's ----
#define DMA_BATCH        0x20000  // bytes per chunk
#define DMA_SLOTS        4        // staging slots per engine
#define DMA_NCRISC_SYNC  0x10     // NCRISC boot handshake (writes 2 when up)
#define DMA_COPY_GO      0x20     // BRISC -> NCRISC: copy sequence number to start
#define DMA_COPY_DONE    0x30     // NCRISC -> BRISC: copy sequence number finished
#define DMA_PIPE_PROD    0x40     // DRAM-source copy: chunks BRISC has staged
#define DMA_PIPE_CONS    0x50     // DRAM-source copy: chunks NCRISC has written out
#define DMA_WPTR         0x80     // host doorbell: latest submitted command buffer
#define DMA_RPTR         0x84     // latest retired command buffer
#define DMA_READY        0xA0     // 1 once the queue runs
#define DMA_COPY_DESC    0xB0     // the copy BRISC shares with NCRISC: dst, src, bytes
#define DMA_SCRATCH      0x100    // 128 B (signal read/write, timestamps)
#define DMA_BRISC_BASE   0x200
#define DMA_BRISC_SIZE   0x3E00
#define DMA_NCRISC_BASE  0x4000
#define DMA_NCRISC_SIZE  0x4000
#define DMA_RING         0x9000   // DMA_DEPTH x CP_IB_BYTES indirect buffer ring
#define DMA_DEPTH        64
#define DMA_CMDBUF_STAGE 0xA000   // DMA_CMDBUF_CHUNK bytes of packets
#define DMA_CMDBUF_CHUNK 0x4000
#define DMA_STAGING      0x10000  // 2 engines x DMA_SLOTS x DMA_BATCH

#define LOCAL_MEM                0xFFB00000  // each RISC's private data RAM
#define RETURN_PC                (LOCAL_MEM + 0x7F0) // where fw.RET_STUB jumps at the end of a kernel (set at boot)
#define TRISC_ID                 (LOCAL_MEM + 0x7F4) // this TRISC's index (0..2), set at boot
#define STACK_TOP                0xFFB01FF0
#define TRISC_STACK_TOP          0xFFB00FF0
#define SOFT_RESET               0xFFB121B0
// Tensix perf counter banks (RISCV_DEBUG_REG_PERF_CNT_*): control words of INSTRN_THREAD, TDMA_UNPACK, FPU, L1, TDMA_PACK.
// A rising edge of bit 0 zeroes and starts a bank, of bit 1 stops it; every event of a bank counts at once.
#define DEBUG_REGS               0xFFB12000
#define PERF_CNT_CTRLS           {0x08, 0x14, 0x20, 0x38, 0xF8}  // offsets from DEBUG_REGS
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

// ---- Resident ERISC1 Packet-Bridge L1 layout ----
// ERISC0 keeps the vendor base firmware. Everything stays inside [0x20000, 0x70000): 0x70000..0x7FFFF is
// MEM_SYSENG_RESERVED (base firmware, BOOT_RESULTS at 0x7CC00). Every NoC atomic target is 16B-aligned (word 0 of
// its 16B line), since our atomics never set NOC_AT_IND_32.
#define ETH_CODE_BASE       0x20000
#define ETH_CODE_SIZE       0x6000
#define ETH_STACK_TOP       0x26FF0
#define ETH_ERISC1_RESET_PC 0xFFB14008
#define ETH_ERISC0_RESET    (1u << 11)
#define ETH_ERISC1_RESET    (1u << 12)
#define ETH_MAGIC           0xE1B41D6E
#define ETH_CTRL            0x27000
#define ETH_MAGIC_ADDR      0x27000            // E1 writes ETH_MAGIC once booted
#define ETH_HEARTBEAT       0x27004            // E1 heartbeat counter
#define ETH_CP_COORD        0x27008            // host writes CP translated coord for barrier wakeups
#define ETH_SELF_COORD      0x2700C            // E1 publishes its own NOC_ID_LOGICAL coord (valid on NoC0 and NoC1)
#define ETH_TX_DONE         0x27010            // monotonic count of TX slots freed after wire send
#define ETH_TX_TICKET       0x27020            // workers atomic INCR_GET (+1) to claim monotonic TX slot
#define ETH_RX_WPTR         0x27030            // peer TXQ2 writes monotonic RX slot count
#define ETH_PEER_RX_DONE    0x27040            // peer TXQ2 writes peer rx_head (our TX credit)
#define ETH_BARRIER_REQ     0x27050            // local CP atomic_inc (+1) to enter pre-launch barrier
#define ETH_PEER_BARRIER    0x27060            // peer TXQ2 writes peer barrier seq
#define ETH_TX_WPTR_SRC     0x27080            // local 16B TXQ2 source for RX_WPTR
#define ETH_RX_DONE_SRC     0x27090            // local 16B TXQ2 source for PEER_RX_DONE
#define ETH_BARRIER_SRC     0x270A0            // local 16B TXQ2 source for PEER_BARRIER
#define ETH_MCAST_STAGE     0x270C0            // local 16B staging word for ordered VC4 mcast flag
#define ETH_ATOMIC_RET      0x270D0            // local 16B scratch for non-posted NoC1 atomic responses
#define ETH_STAT_TX_PKTS    0x27100
#define ETH_STAT_RX_PKTS    0x27104
#define ETH_STAT_BARRIERS   0x27108
#define ETH_CTRL_BYTES      0x1000
#define ETH_RING_SLOTS      64
#define ETH_RING_MASK       63
#define ETH_SLOT_BYTES      2048
#define ETH_HDR_BYTES       64
#define ETH_TX_HDR          0x28000  // 64 x 64 B   = 4 KiB   (0x28000..0x28FFF)
#define ETH_RX_HDR          0x29000  // 64 x 64 B   = 4 KiB   (0x29000..0x29FFF)
#define ETH_TX_DATA         0x2A000  // 64 x 2048 B = 128 KiB (0x2A000..0x49FFF)
#define ETH_RX_DATA         0x4A000  // 64 x 2048 B = 128 KiB (0x4A000..0x69FFF)
#define ETH_L1_END          0x6A000
#define ETH_SYSENG_RESERVED 0x70000
#define ETH_OP_PUT          1
#define ETH_OP_MCAST        2
#define ETH_OP_ATOMIC       3

// ---- Topology, translated NoC coordinates (y << 6 | x) ----
#define PCIE_COORD (1u << 24 | 24 << 6 | 19)  // bit 24 selects host memory
#define DRAM_BANKS 8
// three NoC endpoints per bank (x 17 for banks 0..3, 18 for 4..7), by y; banks 4..7 are reversed
#define DRAM_PORT_COORDS {                                                       \
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1}, \
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552}}
