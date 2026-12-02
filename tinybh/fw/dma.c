// The DMA core (COPY:0 queue, core (right, 11)): BRISC runs an HCQ2 queue like the CP's and splits every copy with
// NCRISC, one NoC each. The host writes the (address, bytes) of a command buffer of 64-byte packets into a ring in L1
// and bumps DMA_WPTR; BRISC streams the packets (COPY / WAIT / SIGNAL / TIMESTAMP) and retires the buffer in DMA_RPTR.
// Copies never synchronize with the CP: a command buffer orders itself against kernels with WAIT / SIGNAL packets on
// the CP's timeline (and the CP against copies with WAIT on this queue's), so copies overlap compute.
#include "noc.h"

#define NIU DMA_ENGINE
#define DMA_CAP 32
#define STAGING(slot) (DMA_STAGING + (slot) * DMA_BATCH)
#define RD_TID(s) (8 + (s))
#define WR_TID(s) (8 + DMA_SLOTS + (s))
#define SRC_TID(s) (1 + (s))  // DRAM-source copy: BRISC keeps one read in flight per staging slot

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j _dma_boot\n");

static void dma_copy_parallel(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  u32 stride = 2 * DMA_BATCH, first = DMA_ENGINE * DMA_BATCH, base = DMA_ENGINE * DMA_SLOTS;
  if (first >= size) return;
  u32 chunks = (size - first + stride - 1) / stride;
  #define AT(i) (first + (i) * stride)
  #define READ(i) noc_move_paced(NIU, 0, src_lo, src_hi, AT(i), MIN(size - AT(i), DMA_BATCH), \
                                 STAGING(base + (i) % DMA_SLOTS), RD_TID((i) % DMA_SLOTS), DMA_CAP)
  for (u32 i = 0; i < DMA_SLOTS - 1 && i < chunks; i++) READ(i);
  for (u32 i = 0; i < chunks; i++) {
    u32 ahead = i + DMA_SLOTS - 1;
    if (ahead < chunks) {
      if (i) noc_wait(NIU, WR_TID((i - 1) % DMA_SLOTS), 0);
      READ(ahead);
    }
    u32 s = i % DMA_SLOTS;
    noc_wait(NIU, RD_TID(s), 1);
    noc_move_paced(NIU, 1, dst_lo, dst_hi, AT(i), MIN(size - AT(i), DMA_BATCH), STAGING(base + s), WR_TID(s), DMA_CAP);
  }
  for (u32 s = 0; s < DMA_SLOTS; s++) noc_wait(NIU, WR_TID(s), 1);
  #undef READ
  #undef AT
}

// DRAM source: BRISC reads chunks into 4 staging slots (up to 4 reads in flight), NCRISC writes them out in order
static void dma_copy_dram_src(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  u32 chunks = (size + DMA_BATCH - 1) / DMA_BATCH;
#if DMA_ENGINE == 0
  (void)dst_lo; (void)dst_hi;
  #define ISSUE(j) noc_move_paced(0, 0, src_lo, src_hi, (j) * DMA_BATCH, MIN(size - (j) * DMA_BATCH, DMA_BATCH), \
                                  STAGING((j) & 3), SRC_TID((j) & 3), DMA_CAP)
  u32 issued = 0;
  for (u32 i = 0; i < chunks; i++) {
    if (issued == i) {
      WAIT_SLOW(i - read32(DMA_PIPE_CONS) < 4);
      ISSUE(i);
      issued++;
    }
    while (issued < chunks && issued < i + 4 && issued - read32(DMA_PIPE_CONS) < 4) {
      ISSUE(issued);
      issued++;
    }
    noc_wait(0, SRC_TID(i & 3), 1);
    write32(DMA_PIPE_PROD, i + 1);
    fence();
  }
  #undef ISSUE
#else
  (void)src_lo; (void)src_hi;
  for (u32 i = 0; i < chunks; i++) {
    WAIT_SLOW(read32(DMA_PIPE_PROD) > i);
    u32 at = i * DMA_BATCH, n = MIN(size - at, DMA_BATCH);
    noc_move_paced(1, 1, dst_lo, dst_hi, at, n, STAGING(i & 3), 3, DMA_CAP);
    noc_wait(1, 3, 0);
    write32(DMA_PIPE_CONS, i + 1);
    fence();
  }
  noc_wait(1, 3, 1);
#endif
}

// An end that is not 64-byte aligned: a NoC read keeps its offset in a 64-byte word and a write in a 16-byte word,
// so BRISC alone reads each chunk at the source's offset and moves it over when the destination's differs.
static void dma_copy_bytes(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
#if DMA_ENGINE == 0
  for (u32 at = 0; at < size;) {
    u32 n = MIN(size - at, DMA_BATCH - 64), rd = STAGING(0) + ((src_lo + at) & 63), wr = STAGING(1) + ((dst_lo + at) & 15);
    noc_move_paced(0, 0, src_lo, src_hi, at, n, rd, 1, DMA_CAP);
    noc_wait(0, 1, 1);
    if (!((rd ^ wr) & 15)) wr = rd;
    else if ((rd | wr) & 3) for (u32 i = 0; i < n; i++) write8(wr + i, read8(rd + i));
    else for (u32 i = 0; i < n; i += 4) write32(wr + i, read32(rd + i));
    fence();
    noc_move_paced(0, 1, dst_lo, dst_hi, at, n, wr, 3, DMA_CAP);
    noc_wait(0, 3, 1);
    at += n;
  }
#else
  (void)dst_lo; (void)dst_hi; (void)src_lo; (void)src_hi; (void)size;
#endif
}

static void dma_copy(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  if (!size) return;
  if ((dst_lo | src_lo) & 63) dma_copy_bytes(dst_lo, dst_hi, src_lo, src_hi, size);
  else if (src_hi >> 31) dma_copy_dram_src(dst_lo, dst_hi, src_lo, src_hi, size);
  else dma_copy_parallel(dst_lo, dst_hi, src_lo, src_hi, size);
}

#if DMA_ENGINE == 1

NORETURN _dma_boot(void) {
  configure_csr(0);
  noc_init(1);
  write32(DMA_NCRISC_SYNC, 2);
  fence();
  for (u32 seq = 0;;) {
    u32 go;
    WAIT_SLOW((go = read32(DMA_COPY_GO)) != seq);
    seq = go;
    u32 d0 = read32(DMA_COPY_DESC + 0), d1 = read32(DMA_COPY_DESC + 4), d2 = read32(DMA_COPY_DESC + 8),
        d3 = read32(DMA_COPY_DESC + 12), d4 = read32(DMA_COPY_DESC + 16);
    if (!((d0 | d2) & 63)) dma_copy(d0, d1, d2, d3, d4);  // BRISC copies unaligned ends alone
    fence();
    write32(DMA_COPY_DONE, seq);
  }
}

#else

static void hcq_read(u32 lo, u32 hi, u32 off, u32 size, u32 local) {
  noc_move_paced(0, 0, lo, hi, off, size, local, 0, 0);
  noc_wait(0, 0, 1);
}

// PKT_WAIT: until the u64 at the address is >= the value (== with flag bit 0)
static void hcq_wait(const u32 *p) {
  u32 stage = DMA_SCRATCH + (p[2] & 63u);  // a NoC read keeps its offset in a 64-byte word
  for (;;) {
    hcq_read(p[2], p[3], 0, 8, stage);
    u32 lo = read32(stage), hi = read32(stage + 4);
    if ((p[1] & 1u) ? (lo == p[4] && hi == p[5]) : (hi > p[5] || (hi == p[5] && lo >= p[4]))) return;
    u32 n = POLL_BACKOFF;
    __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n));
  }
}

// PKT_SIGNAL stores the packet's u64 at the address, PKT_TIMESTAMP the wall clock 8 bytes after it
static void hcq_signal(const u32 *p) {
  u32 stamp = p[0] == PKT_TIMESTAMP, lo = p[2] + 8u * stamp, hi = p[3] + (lo < p[2]);
  u32 stage = DMA_SCRATCH + 64 + (lo & 15u);  // a NoC write keeps its offset in a 16-byte word
  write32(stage, stamp ? read32(WALL_CLOCK_L) : p[4]);
  write32(stage + 4, stamp ? read32(WALL_CLOCK_H) : p[5]);
  fence();
  noc_write(0, lo, hi, stage, 8);
}

// PKT_COPY {dst lo, hi, src lo, hi, bytes} at p[2..6]: publish it to NCRISC under a new sequence number, copy BRISC's share
static void hcq_copy(const u32 *p) {
  static u32 copies;
  u32 seq = ++copies;
  write32(DMA_PIPE_PROD, 0);
  write32(DMA_PIPE_CONS, 0);
  for (u32 i = 0; i < 5; i++) write32(DMA_COPY_DESC + 4 * i, p[2 + i]);
  fence();
  write32(DMA_COPY_GO, seq);
  dma_copy(p[2], p[3], p[4], p[5], p[6]);
  WAIT_SLOW(read32(DMA_COPY_DONE) == seq);
}

NORETURN _dma_boot(void) {
  configure_csr(0);
  invalidate_icache();
  enable_clock_gating();
  noc_init(0);
  write32(DMA_NCRISC_SYNC, 0);
  write32(DMA_COPY_GO, 0);
  write32(DMA_COPY_DONE, 0);

  write32(NCRISC_RESET_PC, DMA_NCRISC_BASE);
  write32(NCRISC_RESET_PC_OVERRIDE, 1);
  fence();
  write32(SOFT_RESET, RESET_ALL & ~(RESET_BRISC | RESET_NCRISC));
  WAIT_FAST(read32(DMA_NCRISC_SYNC) == 2);

  write32(DMA_RPTR, 0);
  fence();
  write32(DMA_READY, 1);
  fence();
  for (u32 retired = 0;;) {
    WAIT_FAST(read32(DMA_WPTR) != retired);
    u32 seq = ++retired, desc = DMA_RING + (seq % DMA_DEPTH) * CP_IB_BYTES;
    u32 lo = read32(desc), hi = read32(desc + 4), bytes = read32(desc + 8);
    for (u32 off = 0; off < bytes; off += DMA_CMDBUF_CHUNK) {
      u32 chunk = MIN(bytes - off, DMA_CMDBUF_CHUNK);
      hcq_read(lo, hi, off, chunk, DMA_CMDBUF_STAGE);
      for (u32 at = 0; at < chunk; at += CP_PKT_BYTES) {
        const u32 *p = (const u32 *)(DMA_CMDBUF_STAGE + at);
        if (p[0] == PKT_COPY) hcq_copy(p);
        else if (p[0] == PKT_WAIT) hcq_wait(p);
        else if (p[0] == PKT_SIGNAL || p[0] == PKT_TIMESTAMP) hcq_signal(p);
      }
    }
    fence();
    write32(DMA_RPTR, seq);
    fence();
  }
}

#endif
