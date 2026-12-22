#include "noc.h"
#include "link.h"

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
  #define READ(i) noc_move(FLAGS(NIU, 0, RD_TID((i) % DMA_SLOTS), DMA_CAP), src_lo, src_hi, AT(i), MIN(size - AT(i), DMA_BATCH), STAGING(base + (i) % DMA_SLOTS))
  for (u32 i = 0; i < DMA_SLOTS - 1 && i < chunks; i++) READ(i);
  for (u32 i = 0; i < chunks; i++) {
    u32 ahead = i + DMA_SLOTS - 1;
    if (ahead < chunks) {
      if (i) noc_wait(NIU, WR_TID((i - 1) % DMA_SLOTS), 0);
      READ(ahead);
    }
    u32 s = i % DMA_SLOTS;
    noc_wait(NIU, RD_TID(s), 1);
    noc_move(FLAGS(NIU, 1, WR_TID(s), DMA_CAP), dst_lo, dst_hi, AT(i), MIN(size - AT(i), DMA_BATCH), STAGING(base + s));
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
  #define ISSUE(j) noc_move(FLAGS(0, 0, SRC_TID((j) & 3), DMA_CAP), src_lo, src_hi, (j) * DMA_BATCH, MIN(size - (j) * DMA_BATCH, DMA_BATCH), STAGING((j) & 3))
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
    noc_move(FLAGS(1, 1, 3, DMA_CAP), dst_lo, dst_hi, at, n, STAGING(i & 3));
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
    noc_move(FLAGS(0, 0, 1, DMA_CAP), src_lo, src_hi, at, n, rd);
    noc_wait(0, 1, 1);
    if (!((rd ^ wr) & 15)) wr = rd;
    else {
      if ((rd | wr) & 3) for (u32 i = 0; i < n; i++) write8(wr + i, read8(rd + i));
      else for (u32 i = 0; i < n; i += 4) write32(wr + i, read32(rd + i));
      readback((wr + n - 1) & ~3u);  // MemoryOrdering.md: drain L1 store buffer before NIU reads staging
    }
    fence();
    noc_move(FLAGS(0, 1, 3, DMA_CAP), dst_lo, dst_hi, at, n, wr);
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
  u32 b = read32(DRAM_BANKS_ADDR);
  dram_banks = (b == 7 || b == 8) ? b : DRAM_BANKS;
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

// The ERISC moves DRAM directly. Ring its doorbell after the descriptor lands.
// Bit 1 of p[1] (LINK_ASYNC) starts the channel without blocking so multiple Ethernet links can run in parallel;
// a sync PKT_LINK (bit 1 clear) or any other packet drains all pending channels.
#define MAX_LINK_PEND 8
static struct { u32 eth, seq; } link_pend[MAX_LINK_PEND];
static u32 link_n, link_seq;

static void drain_links(void) {
  for (u32 i = 0; i < link_n; i++) {
    do { noc_read(LINK_DONE, link_pend[i].eth, 0, 4, DMA_SCRATCH); } while (read32(DMA_SCRATCH) != link_pend[i].seq);
  }
  link_n = 0;
}

static void hcq_link(const u32 *p) {
  if (p[4]) {
    u32 eth = TILE_ADDR(p[5]);
    if (link_n == MAX_LINK_PEND) drain_links();
    for (u32 i = 0; i < link_n; i++) if (link_pend[i].eth == eth) { drain_links(); break; }
    u32 seq = ++link_seq;
    for (u32 i = 0; i < 4; i++) write32(DMA_SCRATCH + i * 4, p[i + 1]);
    fence();
    noc_write(LINK_DESC, eth, DMA_SCRATCH, 16);
    write32(DMA_SCRATCH, seq);
    noc_write(LINK_REQ, eth, DMA_SCRATCH, 4);
    link_pend[link_n].eth = eth;
    link_pend[link_n].seq = seq;
    link_n++;
  }
  if (!(p[1] & 2)) drain_links();
}

static void packet(const u32 *p) {
  if (link_n && p[0] != PKT_LINK) drain_links();
  if (p[0] == PKT_COPY) hcq_copy(p);
  else if (p[0] == PKT_LINK) hcq_link(p);
  else queue_packet(p, DMA_SCRATCH);
}

NORETURN _dma_boot(void) {
  configure_csr(0);
  invalidate_icache();
  u32 b = read32(DRAM_BANKS_ADDR);
  dram_banks = (b == 7 || b == 8) ? b : DRAM_BANKS;
  noc_init(0);
  write32(DMA_NCRISC_SYNC, 0);
  write32(DMA_COPY_GO, 0);
  write32(DMA_COPY_DONE, 0);

  write32(NCRISC_RESET_PC, DMA_NCRISC_BASE);
  write32(NCRISC_RESET_PC_OVERRIDE, 1);
  fence();
  write32(SOFT_RESET, RESET_ALL & ~(RESET_BRISC | RESET_NCRISC));
  WAIT_FAST(read32(DMA_NCRISC_SYNC) == 2);
  write32(DMA_LINK_ABI, 1);
  queue_run(DMA_RING, DMA_CMDBUF_STAGE, DMA_CMDBUF_CHUNK, packet, 0);
}

#endif
