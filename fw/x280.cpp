// Unified SiFive X280 (L2CPU 0 at NoC (8,3)) firmware replacing Tensix CP + DMA cores.
//   Hart 0: Compute Queue (CP) — 12 MiB ProgramCache, BH-89-safe 1..3-rect RVV multicast
//           to up to 140 Tensix workers, coherent L3 completion, hardware profiler ring,
//           and zero-overhead PKT_CPU_CALL dispatcher (sampling + custom RV64 ops).
//   Hart 1: Copy / DMA Queue — concurrent PKT_COPY (Host <-> striped DRAM <-> Tile L1),
//           PKT_LINK (ERISC1 TT-link), PKT_WAIT/SIGNAL/TIMESTAMP.
//   Harts 2-3: Low-latency helper pool recruited by Hart 0 for parallel RVV sampling / ops.
#include "abi.hpp"
#include "x280_sampler.hpp"

namespace {

inline constexpr u64 CLINT_MTIME   = 0x0200BFF8ULL;
inline constexpr u64 CCACHE_FLUSH64= 0x02010200ULL;
inline constexpr u64 L2PF_BASE     = 0x02030000ULL;
inline constexpr u64 TLB_2M_CFG    = 0x2FF00000ULL;
inline constexpr u64 TLB_128G_CFG  = 0x2FF00E00ULL;
inline constexpr u64 WIN_2M_SYS    = 0x000430000000ULL;
inline constexpr u64 WIN_2M_MEM    = 0x400430000000ULL;
inline constexpr u64 WIN_128G_SYS  = 0x080430000000ULL;
inline constexpr u64 WIN_128G_MEM  = 0x480430000000ULL;
inline constexpr u64 LOCAL_DDR_MEM = 0x400030000000ULL; // Bank 5 directly attached to L2CPU 0!
inline constexpr u64 LOCAL_DDR_SYS = 0x000030000000ULL;
inline constexpr u32 LOCAL_BANK_ID = 5u;

// Dedicated TLB window allocations (avoid 0..8 which ARC may touch):
//   Hart 0 (CP):  2M windows 16..18 (1..3 BH-89-safe worker mcast rects), 19 (aux unicast),
//                 20..27 (8 DRAM banks for logits read), 128G window 0 (PCIe host sysmem).
//   Hart 1 (DMA): 2M windows 32..39 (8 DRAM banks), 40 (src/dst tile L1 / ERISC), 41 (aux),
//                 128G window 1 (PCIe host sysmem).
inline constexpr u32 CP_MCAST_TLB0   = 16u; // 16, 17, 18
inline constexpr u32 CP_DRAM_TLB0    = 20u; // 20..27
inline constexpr u32 DMA_DRAM_SRC0   = 32u; // 32..39 (src DRAM banks)
inline constexpr u32 DMA_DRAM_DST0   = 48u; // 48..55 (dst DRAM banks — disjoint from src!)
inline constexpr u32 DMA_TILE_TLB0   = 40u; // 40 (src tile), 41 (dst tile / ERISC)
inline constexpr u32 AUX_MB_TLB0     = 60u; // 60, 61, 62 -> L2CPU Clusters 1 (8,9), 2 (8,5), 3 (8,7)
inline constexpr u32 CP_HOST_128G   = 0u;
inline constexpr u32 DMA_HOST_128G  = 1u;

inline constexpr u32 PCIE_X = 19u, PCIE_Y = 24u;
inline constexpr u16 dram_ports[DRAM_BANKS][3] = {
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1},
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552},
};

// Memory layout inside Cluster 0's reserved 16 MiB GDDR6 slice [0x4001_2E00_0000 .. 0x4001_2EFF_FFFF]
inline constexpr u64 CTRL_BASE       = X280_DDR_BASE + X280_CTRL_OFF;    // +0x080000 (64 KiB)
inline constexpr u64 PROF_BASE       = X280_DDR_BASE + X280_PROF_OFF;    // +0x090000 (128 KiB)
inline constexpr u64 SAMPLE_WS_BASE  = X280_DDR_BASE + 0x100000ULL;      // +1 MiB (4.5 MiB sampler workspace)
inline constexpr u64 PROG_CACHE_BASE = X280_DDR_BASE + 0x600000ULL;      // +6 MiB (8 MiB program cache: 256 x 32 KiB)
inline constexpr u64 PROG_CACHE_SIZE = 0x800000ULL;
inline constexpr u64 CMD_STAGE_CP    = X280_DDR_BASE + 0xE00000ULL;      // +14 MiB (256 KiB CP cmdbuf stage)
inline constexpr u64 CMD_STAGE_DMA   = X280_DDR_BASE + 0xE40000ULL;      // +14.25 MiB (256 KiB DMA cmdbuf stage)
inline constexpr u64 CMD_STAGE_SIZE  = 0x040000ULL;

static inline u64 rd_mtime() { return *reinterpret_cast<volatile u64 *>(CLINT_MTIME); }
static inline u64 rd_cycle() { u64 c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline void fence_all() { __asm__ volatile("fence iorw, iorw" ::: "memory"); }
static inline void fence_ow()  { __asm__ volatile("fence ow, ow" ::: "memory"); }
static inline void cpu_pause() { __asm__ volatile(".word 0x0100000f" ::: "memory"); }
static inline bool before32(u32 a, u32 b) { return static_cast<s32>(a - b) < 0; }
template <typename T> static inline T min_v(T a, T b) { return a < b ? a : b; }

static inline void flush_l3_range(u64 phys_addr, u64 bytes) {
  u64 a = phys_addr & ~63ULL, end = (phys_addr + bytes + 63ULL) & ~63ULL;
  volatile u64 *fl = reinterpret_cast<volatile u64 *>(CCACHE_FLUSH64);
  fence_ow();
  for (; a < end; a += 64ULL) *fl = a;
  fence_all();
}

static inline void cfg_tlb_2m(u32 idx, u32 xs, u32 ys, u32 xe, u32 ye,
                              u64 addr, u32 ordering, u32 mcast, u32 static_vc, u32 vc_class, u32 noc) {
  volatile u32 *cfg = reinterpret_cast<volatile u32 *>(TLB_2M_CFG + static_cast<u64>(idx) * 16ULL);
  u64 loff = (addr >> 21) & ((1ULL << 43) - 1ULL);
  u32 prop_lo = (xe & 63u) | ((ye & 63u) << 6) | ((xs & 63u) << 12) | ((ys & 63u) << 18)
              | ((mcast & 1u) << 24) | ((ordering & 3u) << 25) | ((static_vc & 1u) << 28) | ((noc & 1u) << 31);
  u32 prop_hi = (vc_class & 3u) << 1;
  fence_all();
  cfg[0] = static_cast<u32>(loff);
  cfg[1] = static_cast<u32>(loff >> 32);
  cfg[2] = prop_lo;
  cfg[3] = prop_hi;
  fence_all();
}

static inline void cfg_tlb_128g(u32 idx, u32 x, u32 y, u64 addr, u32 ordering, u32 noc) {
  volatile u32 *cfg = reinterpret_cast<volatile u32 *>(TLB_128G_CFG + static_cast<u64>(idx) * 12ULL);
  u32 loff = static_cast<u32>((addr >> 37) & ((1ULL << 27) - 1ULL));
  u32 prop_lo = (x & 63u) | ((y & 63u) << 6) | ((x & 63u) << 12) | ((y & 63u) << 18)
              | ((ordering & 3u) << 25) | ((noc & 1u) << 31);
  fence_all();
  cfg[0] = loff; cfg[1] = prop_lo; cfg[2] = 0u;
  fence_all();
}

// Fast 512-bit RVV 64B-aligned copy (hits 14.4 GB/s to Tensix L1, 4.05 GB/s to remote DRAM).
static inline void rvv_copy_64(void *dst, const void *src, u64 bytes) {
  u8 *d = static_cast<u8 *>(dst);
  const u8 *s = static_cast<const u8 *>(src);
  for (u64 off = 0; off < bytes; off += 64ULL) {
    __asm__ volatile(
      "vsetvli zero, %0, e32, m1, ta, ma\n"
      "vle32.v v0, (%1)\n"
      "vse32.v v0, (%2)\n"
      :: "r"(16), "r"(s + off), "r"(d + off) : "memory"
    );
  }
}

static inline void copy_bytes_sys(void *dst, const void *src, u64 bytes) {
  u8 *d = static_cast<u8 *>(dst);
  const u8 *s = static_cast<const u8 *>(src);
  if (!((reinterpret_cast<u64>(d) | reinterpret_cast<u64>(s)) & 63ULL) && bytes >= 64ULL) {
    u64 bulk = bytes & ~63ULL;
    rvv_copy_64(d, s, bulk);
    d += bulk; s += bulk; bytes -= bulk;
  }
  if (!((reinterpret_cast<u64>(d) | reinterpret_cast<u64>(s)) & 3ULL)) {
    while (bytes >= 4ULL) {
      *reinterpret_cast<volatile u32 *>(d) = *reinterpret_cast<const volatile u32 *>(s);
      d += 4; s += 4; bytes -= 4;
    }
  }
  while (bytes--) *reinterpret_cast<volatile u8 *>(d++) = *reinterpret_cast<const volatile u8 *>(s++);
}

// DRAM page striping (exact match to fw/noc.hpp with TT_DRAM_SWIZZLE)
static inline u32 dram_bank8(u32 page) {
#ifdef TT_DRAM_SWIZZLE
  return (page ^ (page >> 5) ^ (page >> 9)) & 7u;
#else
  return page & 7u;
#endif
}
static inline u32 div7(u32 p) {
  u32 q = static_cast<u32>((static_cast<u64>(p) * 0x24924925ULL) >> 32);
  return (((p - q) >> 1) + q) >> 2;
}
struct DramPage { u32 offset, bank; };
static inline DramPage dram_page(u32 page, u32 banks) {
  if (banks == 8u) return {(page >> 3) << 12, dram_bank8(page)};
  u32 q = div7(page), r = page - q * 7u;
#ifdef TT_DRAM_SWIZZLE
  r += q & 3u;
  if (r >= 7u) r -= 7u;
#endif
  return {q << 12, r};
}
static inline u32 noc_x_col(u32 lx) { return lx + (lx >= 7u ? 3u : 1u); }

// ---- Shared Control Block (at CTRL_BASE = X280_DDR_BASE + 0x080000) ----
struct QueueHdr {
  volatile u32 wptr;   // +0x00 (matches QUEUE_WPTR - QUEUE_STATE)
  volatile u32 rptr;   // +0x04
  volatile u32 tl;     // +0x08 (matches QUEUE_TL - QUEUE_STATE)
  volatile u32 sync;   // +0x0C (matches QUEUE_SYNC - QUEUE_STATE)
  volatile u32 pad0[4];// +0x10..+0x1C
  volatile u32 ready;  // +0x20 (matches QUEUE_READY - QUEUE_STATE)
  volatile u32 abi;    // +0x24 (matches QUEUE_ABI - QUEUE_STATE)
  volatile u32 pad1[54];
};
static_assert(sizeof(QueueHdr) == 0x100);

struct RingEntry { volatile u32 lo, hi, bytes, pad; };
static_assert(sizeof(RingEntry) == 16);

struct ProfEvent {
  u64 start_mtime, end_mtime;
  u32 seq, opcode, aux0, aux1;
};
static_assert(sizeof(ProfEvent) == 32);

struct StatsBlock {
  volatile u32 cp_work_done;
  volatile u32 cp_prog_count;
  volatile u32 cp_code_gen;
  volatile u32 cp_exec_count;
  volatile u32 dma_copy_count;
  volatile u32 cpu_call_count;
  volatile u32 khz;
  volatile u32 n_workers;      // written by host before release (default 140)
  volatile u32 n_banks;        // written by host before release (default 8)
  volatile u32 prof_head;
  volatile u32 prof_enable;    // 1 = record every pkt into PROF_BASE ring
  volatile u32 last_sample_tok;
  volatile u64 cp_launch_ticks;
  volatile u64 cp_wait_ticks;
  volatile u64 cp_code_ticks;
  volatile u64 dma_bytes_total;
  volatile u64 dma_ticks_total;
  volatile u64 cpu_call_ticks;
  volatile u64 trap_cause[4];
  volatile u64 trap_epc[4];
  volatile u64 trap_tval[4];
  volatile u64 sample_read_ticks;
  volatile u64 sample_compute_ticks;
  volatile u32 aux_mask;           // bitmask of booted aux clusters (0xE when all 16 cores active!)
  volatile u32 aux_lock;           // spinlock between Hart 0 (CP) and Hart 1 (DMA) for aux cluster fan-out
  volatile u64 aux_gen;            // monotonic generation counter for aux cluster jobs (zeroed at boot!)
};

struct AuxMailbox {
  volatile u32 ready, cluster_id, local_bank, n_banks;
  volatile u64 go_gen, done_gen;
  volatile u32 op, bytes, dlo, dhi, slo, shi, bank_mask, pad;
};
static volatile AuxMailbox *g_aux_mb[4] = {nullptr, nullptr, nullptr, nullptr};

static void init_aux_windows() {
  constexpr u32 aux_y[4] = {3u, 9u, 5u, 7u};
  constexpr u64 aux_base[4] = {0x40012E000000ULL, 0x40012E000000ULL, 0x40012E000000ULL, 0x40012E400000ULL};
  for (u32 cid = 1u; cid <= 3u; cid++) {
    cfg_tlb_2m(AUX_MB_TLB0 + cid - 1u, 8u, aux_y[cid], 8u, aux_y[cid], aux_base[cid], 2u, 0u, 1u, 0u, 0u);
    g_aux_mb[cid] = reinterpret_cast<volatile AuxMailbox *>(WIN_2M_SYS + static_cast<u64>(AUX_MB_TLB0 + cid - 1u) * 0x200000ULL + 0x10000ULL);
  }
}

// Bank masks per cluster: C0={0,5} (Bank 5 local!), C1={1,6} (Bank 6 local!), C2={2,7} (Bank 7 local!), C3={3,4}
inline constexpr u32 CLUSTER_BANK_MASK[4] = {0x21u, 0x42u, 0x84u, 0x18u};

static_assert(offsetof(StatsBlock, trap_cause) == 96);
static_assert(offsetof(StatsBlock, trap_epc) == 128);
static_assert(offsetof(StatsBlock, trap_tval) == 160);

struct HelperJob {
  volatile u64 gen;
  volatile u32 op;        // 1 = parallel argmax, 2 = parallel bf16->f32 sanitize
  volatile u32 n;
  volatile u64 arg0;
  volatile u64 arg1;
  volatile u64 done[4];
};

struct X280Ctrl {
  QueueHdr cp;                             // +0x0000
  QueueHdr dma;                            // +0x0100
  volatile u32 col_done[16 * 4];           // +0x0200 (16 cols x 16B stride)
  volatile u32 pmc_done[144 * 4];          // +0x0300 (144 workers x 16B stride -> +0x0C00)
  volatile u64 aux_done[4 * 2];            // +0x0C00 (4 clusters x 16B stride: C1=+0x0C10, C2=+0x0C20, C3=+0x0C30)
  u8 pad_to_ring[0x400 - 64];              // +0x0C40..+0x0FFF
  RingEntry cp_ring[QUEUE_DEPTH];          // +0x1000
  RingEntry dma_ring[QUEUE_DEPTH];         // +0x1400
  StatsBlock stats;                        // +0x1800
  u8 pad_to_helper[0x800 - sizeof(StatsBlock)];
  HelperJob helper;                        // +0x2000
};
static_assert(offsetof(X280Ctrl, cp) == 0x0000);
static_assert(offsetof(X280Ctrl, dma) == 0x0100);
static_assert(offsetof(X280Ctrl, col_done) == 0x0200);
static_assert(offsetof(X280Ctrl, pmc_done) == 0x0300);
static_assert(offsetof(X280Ctrl, cp_ring) == 0x1000);
static_assert(offsetof(X280Ctrl, dma_ring) == 0x1400);
static_assert(offsetof(X280Ctrl, stats) == 0x1800);
static_assert(offsetof(X280Ctrl, helper) == 0x2000);

static inline X280Ctrl *ctrl() { return reinterpret_cast<X280Ctrl *>(CTRL_BASE); }
static inline bool aux_try_lock() {
  if ((ctrl()->stats.aux_mask & 0xEu) != 0xEu) return false;
  return __atomic_exchange_n(const_cast<u32 *>(&ctrl()->stats.aux_lock), 1u, __ATOMIC_ACQUIRE) == 0u;
}
static inline void aux_unlock() {
  __atomic_store_n(const_cast<u32 *>(&ctrl()->stats.aux_lock), 0u, __ATOMIC_RELEASE);
}
static inline ProfEvent *prof_ring() { return reinterpret_cast<ProfEvent *>(PROF_BASE); }
static inline x280_sample::SampleWorkspace *sample_ws() {
  return reinterpret_cast<x280_sample::SampleWorkspace *>(SAMPLE_WS_BASE);
}

static inline void prof_record(u32 seq, u32 opcode, u64 t0, u64 t1, u32 aux0, u32 aux1) {
  auto *c = ctrl();
  if (!c->stats.prof_enable) return;
  u32 idx = __atomic_fetch_add(const_cast<u32 *>(&c->stats.prof_head), 1u, __ATOMIC_RELAXED);
  auto &ev = prof_ring()[idx & (X280_PROF_CAP - 1u)];
  ev.start_mtime = t0;
  ev.end_mtime = t1;
  ev.seq = seq;
  ev.opcode = opcode;
  ev.aux0 = aux0;
  ev.aux1 = aux1;
}

// ---- Host Sysmem Reader/Writer via 128G Large TLB window ----
struct HostWindow {
  u32 idx;
  u64 cur_hi; // addr >> 37
  bool init;

  void ensure(u64 addr) {
    u64 hi = addr >> 37;
    if (!init || hi != cur_hi) {
      cfg_tlb_128g(idx, PCIE_X, PCIE_Y, addr, /*posted=*/2u, /*noc=*/0u);
      cur_hi = hi;
      init = true;
    }
  }
  u64 sys_ptr(u64 addr) {
    ensure(addr);
    return WIN_128G_SYS + static_cast<u64>(idx) * (1ULL << 37) + (addr & ((1ULL << 37) - 1ULL));
  }
  u64 mem_ptr(u64 addr) {
    ensure(addr);
    return WIN_128G_MEM + static_cast<u64>(idx) * (1ULL << 37) + (addr & ((1ULL << 37) - 1ULL));
  }
  void read_bytes(u64 host_addr, void *dst, u64 nbytes) {
    if (!nbytes) return;
    u64 mp = mem_ptr(host_addr);
    // Flush clean L3 lines before reading so we NEVER see stale host memory!
    flush_l3_range(mp, nbytes);
    copy_bytes_sys(dst, reinterpret_cast<const void *>(mp), nbytes);
    flush_l3_range(mp, nbytes);
  }
  void write_bytes(u64 host_addr, const void *src, u64 nbytes) {
    if (!nbytes) return;
    u64 sp = sys_ptr(host_addr);
    copy_bytes_sys(reinterpret_cast<void *>(sp), src, nbytes);
    fence_ow();
  }
  u32 read_u32_uncached(u64 host_addr) {
    return *reinterpret_cast<volatile u32 *>(sys_ptr(host_addr));
  }
  void write_u32(u64 host_addr, u32 val) {
    *reinterpret_cast<volatile u32 *>(sys_ptr(host_addr)) = val;
    fence_ow();
  }
  void write_u64(u64 host_addr, u64 val) {
    volatile u32 *p = reinterpret_cast<volatile u32 *>(sys_ptr(host_addr));
    p[0] = static_cast<u32>(val);
    p[1] = static_cast<u32>(val >> 32);
    fence_ow();
  }
};

// ---- DRAM Bank Window Cache (8 x 2 MiB TLB windows per engine) ----
struct DramWindows {
  u32 base_tlb;
  u32 cur_chunk[8]; // bank_offset >> 21
  bool valid[8];
  u32 noc;

  void init(u32 tlb0, u32 noc_sel) {
    base_tlb = tlb0;
    noc = noc_sel;
    for (int i = 0; i < 8; i++) { valid[i] = false; cur_chunk[i] = 0; }
  }
  u64 addr_for(u32 bank, u32 bank_off, bool cached) {
    // Fast path: Bank 5 is Cluster 0's directly-attached local GDDR6!
    if (bank == LOCAL_BANK_ID) {
      return (cached ? LOCAL_DDR_MEM : LOCAL_DDR_SYS) + static_cast<u64>(bank_off);
    }
    u32 chunk = bank_off >> 21;
    if (!valid[bank] || cur_chunk[bank] != chunk) {
      u32 coord = dram_ports[bank][noc];
      cfg_tlb_2m(base_tlb + bank, coord & 63u, (coord >> 6) & 63u, coord & 63u, (coord >> 6) & 63u,
                 static_cast<u64>(chunk) << 21, /*posted=*/2u, /*mcast=*/0u, /*static_vc=*/1u, /*vc_class=*/0u, noc);
      cur_chunk[bank] = chunk;
      valid[bank] = true;
    }
    u64 win_base = (cached ? WIN_2M_MEM : WIN_2M_SYS) + static_cast<u64>(base_tlb + bank) * 0x200000ULL;
    return win_base + (bank_off & 0x1FFFFFULL);
  }
};

// ---- Common Sync Packet Handler (shared by CP Hart 0 and DMA Hart 1) ----
static void exec_sync(const SyncPkt &p, QueueHdr *self_q, HostWindow &hw) {
  auto local_ptr = [](QueueHdr *q, u32 off) -> volatile u32 * {
    // QUEUE_TL = 0x88 -> offset 8 in QueueHdr; QUEUE_SYNC = 0x8C -> offset 12
    return reinterpret_cast<volatile u32 *>(reinterpret_cast<u8 *>(q) + (off - QUEUE_STATE));
  };
  if (p.opcode == PKT_WAIT) {
    if (p.flags & SYNC_LOCAL) {
      volatile u32 *ptr = local_ptr(self_q, p.addr_lo);
      while (before32(*ptr, p.value)) cpu_pause();
      fence_all();
      return;
    }
    // Host sysmem wait (e.g. stagectl)
    u64 haddr = (static_cast<u64>(p.addr_hi) << 32) | p.addr_lo;
    for (;;) {
      if (!before32(hw.read_u32_uncached(haddr), p.value)) return;
      for (int k = 0; k < 64; k++) cpu_pause();
    }
  }
  if (p.opcode == PKT_TIMESTAMP) {
    u64 haddr = (static_cast<u64>(p.addr_hi) << 32) | p.addr_lo;
    hw.write_u64(haddr, rd_mtime() * 27ULL); // 50 MHz * 27 = 1350 MHz WALL_CLOCK_HZ exact!
    return;
  }
  // PKT_SIGNAL
  if (p.flags & SYNC_LOCAL) {
    *local_ptr(self_q, p.addr_lo) = p.value;
    fence_ow();
    return;
  }
  if (p.addr_hi == X280_CP_HI_TAG || p.addr_hi == X280_DMA_HI_TAG) {
    // Cross-queue signal right inside Cluster 0's coherent L3!
    QueueHdr *dst_q = (p.addr_hi == X280_CP_HI_TAG) ? &ctrl()->cp : &ctrl()->dma;
    *local_ptr(dst_q, p.addr_lo) = p.value;
    fence_ow();
    return;
  }
  // Remote host signal (e.g. timeline[0], stagectl+16)
  u64 haddr = (static_cast<u64>(p.addr_hi) << 32) | p.addr_lo;
  hw.write_u32(haddr, p.value);
}

// ============================================================================
// HART 0: Compute Queue (CP) + BH-89-safe 1..3-rect RVV Multicast + PKT_CPU_CALL
// ============================================================================

struct ProgramCache {
  static constexpr u32 Capacity = 256u, Buckets = 512u;
  struct Entry { u64 id; u64 addr; u32 span; u16 next; };
  Entry entries[Capacity];
  u16 buckets[Buckets];
  u32 head, tail, count;
  u64 byte_head, byte_tail, used;

  void reset() {
    for (auto &b : buckets) b = Capacity;
    head = tail = count = 0;
    byte_head = byte_tail = PROG_CACHE_BASE;
    used = 0;
  }
  void evict() {
    const Entry &old = entries[head];
    u16 *link = &buckets[static_cast<u32>(old.id) % Buckets];
    while (*link != static_cast<u16>(head)) link = &entries[*link].next;
    *link = old.next;
    u64 end = PROG_CACHE_BASE + PROG_CACHE_SIZE;
    if (old.addr < byte_head) used -= end - byte_head;
    used -= old.span;
    byte_head = old.addr + old.span;
    if (byte_head == end) byte_head = PROG_CACHE_BASE;
    head = (head + 1u) % Capacity;
    --count;
  }
  const Entry &lookup(u64 id, u32 prog_bytes, auto fetch) {
    auto &bucket = buckets[static_cast<u32>(id) % Buckets];
    for (u32 i = bucket; i < Capacity; i = entries[i].next) {
      if (entries[i].id == id) return entries[i];
    }
    u32 span = (prog_bytes + 63u) & ~63u;
    u64 end = PROG_CACHE_BASE + PROG_CACHE_SIZE;
    u64 pad = (byte_tail + span > end) ? (end - byte_tail) : 0ULL;
    while (count == Capacity || (count && used + span + pad > PROG_CACHE_SIZE)) evict();
    if (!count) { byte_head = byte_tail = PROG_CACHE_BASE; pad = 0; }
    if (pad) { used += pad; byte_tail = PROG_CACHE_BASE; }
    fetch(byte_tail);
    Entry &e = entries[tail];
    e = {id, byte_tail, span, bucket};
    bucket = static_cast<u16>(tail);
    tail = (tail + 1u) % Capacity;
    ++count;
    used += span;
    byte_tail += span;
    if (byte_tail == end) byte_tail = PROG_CACHE_BASE;
    return e;
  }
};

struct CodeSlots {
  u64 id[PROG_SLOTS];
  bool valid[PROG_SLOTS];
  u32 running, generation;
  void reset() { id[0] = id[1] = 0; valid[0] = valid[1] = false; running = generation = 0; }
  u32 place(u64 program, u32 &flags, auto broadcast) {
    for (u32 s = 0; s < PROG_SLOTS; s++) {
      if (valid[s] && id[s] == program) { running = s; return PROG_SLOT0 + s * PROG_SLOT_BYTES; }
    }
    u32 s = running ^ 1u, base = PROG_SLOT0 + s * PROG_SLOT_BYTES;
    broadcast(base);
    id[s] = program; valid[s] = true; running = s;
    ++generation;
    flags |= SLOT_NEW_CODE;
    return base;
  }
};

// BH-89-safe 1..3-rect multicast routing for ANY active worker count 1..140!
struct McastRoute {
  u32 active;
  u32 n_rects;
  u64 win_base[3];

  void route(u32 act) {
    if (act == active) return;
    active = act;
    n_rects = 0;
    auto add = [&](u32 xs, u32 ys, u32 xe, u32 ye) {
      u32 idx = CP_MCAST_TLB0 + n_rects;
      u32 mc = (xs != xe || ys != ye) ? 1u : 0u;
      cfg_tlb_2m(idx, xs, ys, xe, ye, 0x0ULL, /*posted=*/2u, mc, /*static_vc=*/1u, mc ? 2u : 0u, /*noc=*/0u);
      win_base[n_rects++] = WIN_2M_SYS + static_cast<u64>(idx) * 0x200000ULL;
    };
    u32 full_cols = act / GRID_ROWS;
    u32 rem_rows  = act % GRID_ROWS;
    if (full_cols > 0) {
      u32 left_cols = min_v(full_cols, 7u);
      add(1u, 2u, left_cols, 11u);
      if (full_cols > 7u) {
        u32 right_cols = full_cols - 7u;
        add(10u, 2u, 9u + right_cols, 11u);
      }
    }
    if (rem_rows > 0) {
      u32 cx = noc_x_col(full_cols);
      add(cx, 2u, cx, 1u + rem_rows);
    }
  }
  void bcast_bytes(u32 l1_dst, const void *src, u32 bytes) {
    for (u32 i = 0; i < n_rects; i++) {
      copy_bytes_sys(reinterpret_cast<void *>(win_base[i] + l1_dst), src, bytes);
    }
  }
  void bcast_u32(u32 l1_dst, u32 val) {
    for (u32 i = 0; i < n_rects; i++) {
      *reinterpret_cast<volatile u32 *>(win_base[i] + l1_dst) = val;
    }
  }
};

// Static CP state (placed in .bss, zeroed cleanly at _start by Hart 0!)
static ProgramCache g_pcache;
static CodeSlots    g_slots;
static McastRoute   g_mcast;
static HostWindow   g_cp_host;
static DramWindows  g_cp_dram;
static DispatchSlot g_slot_stage[2] __attribute__((aligned(64)));

// Fast 512-bit RVV argmax over [lo, hi) with exact lowest-index tie-breaking!
static void rvv_argmax_slice(const float *logits, u32 lo, u32 hi, float &out_v, u32 &out_i) {
  if (lo >= hi) { out_v = -__builtin_huge_valf(); out_i = hi; return; }
  float bv = logits[lo]; u32 bi = lo;
  u32 i = lo;
  // Scan 16 floats at a time with 512-bit RVV vfmax.vv, only descending on new block max!
  for (; i + 16u <= hi; i += 16u) {
    float blk_max;
    __asm__ volatile(
      "vsetvli zero, %1, e32, m1, ta, ma\n"
      "vle32.v v0, (%2)\n"
      "vfmv.s.f v1, %3\n"
      "vfredmax.vs v1, v0, v1\n"
      "vfmv.f.s %0, v1\n"
      : "=f"(blk_max) : "r"(16), "r"(logits + i), "f"(bv) : "memory"
    );
    if (blk_max > bv) {
      for (u32 j = i; j < i + 16u; j++) {
        if (logits[j] > bv) { bv = logits[j]; bi = j; }
      }
    }
  }
  for (; i < hi; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
  out_v = bv; out_i = bi;
}

// Fast 512-bit RVV BF16 -> F32 + NaN->-inf over [lo, hi)!
static void rvv_bf16_to_f32_slice(const u16 *raw, float *dst, u32 lo, u32 hi) {
  u32 i = lo;
  constexpr u32 NEG_INF_BITS = 0xFF800000u;
  constexpr u32 EXP_MASK = 0x7F800000u;
  for (; i + 16u <= hi; i += 16u) {
    __asm__ volatile(
      "vsetvli zero, %0, e16, mf2, ta, ma\n"
      "vle16.v v0, (%1)\n"
      "vsetvli zero, %0, e32, m1, ta, ma\n"
      "vzext.vf2 v2, v0\n"
      "vsll.vi v2, v2, 16\n"           // f32 bits = bf16 << 16
      "vand.vx v3, v2, %3\n"           // exp bits
      "vmseq.vx v0, v3, %3\n"          // exp == 0xFF (inf or NaN)
      "vsll.vi v4, v2, 9\n"            // mantissa bits != 0
      "vmsne.vi v4, v4, 0\n"
      "vmand.mm v0, v0, v4\n"          // v0 = is_nan mask!
      "vmerge.vxm v2, v2, %4, v0\n"    // replace NaN with -inf!
      "vse32.v v2, (%2)\n"
      :: "r"(16), "r"(raw + i), "r"(dst + i), "r"(EXP_MASK), "r"(NEG_INF_BITS) : "memory"
    );
  }
  for (; i < hi; i++) {
    float f = x280_sample::bf16_to_f32(raw[i]);
    dst[i] = (f != f) ? -__builtin_huge_valf() : f;
  }
}

// Parallel 3-hart (Harts 0, 2, 3) RVV argmax over float32 logits!
static u32 parallel_argmax_harts(const float *logits, u32 n) {
  auto *c = ctrl();
  auto *ws = sample_ws();
  if (n < 4096u) {
    float bv; u32 bi;
    rvv_argmax_slice(logits, 0u, n, bv, bi);
    return bi;
  }
  // Dispatch Harts 2 & 3 on slices 1 & 2; Hart 0 runs slice 0!
  u64 gen = c->helper.gen + 1ULL;
  c->helper.op = 1u;
  c->helper.n = n;
  c->helper.arg0 = reinterpret_cast<u64>(logits);
  fence_ow();
  c->helper.gen = gen;
  fence_ow();

  u32 third = (n + 2u) / 3u;
  float best_v; u32 best_i;
  rvv_argmax_slice(logits, 0u, third, best_v, best_i);

  while (c->helper.done[2] != gen || c->helper.done[3] != gen) cpu_pause();
  fence_all();
  for (u32 h = 2; h <= 3; h++) {
    float v = ws->h_max[h];
    u32 idx = ws->h_argmax[h];
    if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
  }
  return best_i;
}

// Read arbitrary DRAM/Host buffer into contiguous local DDR buffer (using 4-cluster fan-out when aux active!).
static void cp_read_any(u64 src_addr, void *dst, u64 bytes) {
  u8 *out = static_cast<u8 *>(dst);
  u32 hi = static_cast<u32>(src_addr >> 32);
  u32 lo = static_cast<u32>(src_addr);
  if (hi >> 31) {
    u32 banks = ctrl()->stats.n_banks;
    u64 dst_off = reinterpret_cast<u64>(dst) - X280_DDR_BASE;
    if (bytes >= 32768ULL && dst_off + bytes <= 0x600000ULL && aux_try_lock()) {
      auto *c = ctrl();
      u64 gen = c->stats.aux_gen + 1ULL;
      c->stats.aux_gen = gen;
      for (u32 cid = 1u; cid <= 3u; cid++) {
        auto *mb = g_aux_mb[cid];
        mb->op = 2u; mb->bytes = static_cast<u32>(bytes);
        mb->dlo = static_cast<u32>(dst_off); mb->dhi = static_cast<u32>(dst_off >> 32);
        mb->slo = lo; mb->shi = hi; mb->bank_mask = CLUSTER_BANK_MASK[cid];
        fence_ow();
        mb->go_gen = gen;
      }
      fence_ow();
      u64 rem = bytes; u32 clo = lo, chi = hi; u8 *cout = out;
      while (rem) {
        u32 page = (clo >> 12) | ((chi & 0xFFu) << 20), within = clo & 4095u;
        u32 chunk = static_cast<u32>(min_v<u64>(rem, 4096u - within));
        auto dp = dram_page(page, banks);
        if ((CLUSTER_BANK_MASK[0] >> dp.bank) & 1u) {
          u64 mp = g_cp_dram.addr_for(dp.bank, dp.offset + within, /*cached=*/true);
          flush_l3_range(mp, chunk);
          copy_bytes_sys(cout, reinterpret_cast<const void *>(mp), chunk);
          flush_l3_range(mp, chunk);
        }
        cout += chunk; rem -= chunk;
        u32 old_lo = clo; clo += chunk; if (clo < old_lo) chi++;
      }
      for (u32 cid = 1u; cid <= 3u; cid++) {
        while (c->aux_done[cid * 2u] != gen) cpu_pause();
      }
      fence_all();
      aux_unlock();
      return;
    }
    while (bytes) {
      u32 page = (lo >> 12) | ((hi & 0xFFu) << 20);
      u32 within = lo & 4095u;
      u32 chunk = static_cast<u32>(min_v<u64>(bytes, 4096u - within));
      auto dp = dram_page(page, banks);
      u64 mp = g_cp_dram.addr_for(dp.bank, dp.offset + within, /*cached=*/true);
      flush_l3_range(mp, chunk);
      copy_bytes_sys(out, reinterpret_cast<const void *>(mp), chunk);
      flush_l3_range(mp, chunk);
      out += chunk; bytes -= chunk;
      u32 old_lo = lo; lo += chunk; if (lo < old_lo) hi++;
    }
  } else {
    g_cp_host.read_bytes(src_addr, dst, bytes);
  }
}

static void cp_write_u32_any(u64 dst_addr, u32 val) {
  u32 hi = static_cast<u32>(dst_addr >> 32);
  u32 lo = static_cast<u32>(dst_addr);
  if (hi >> 31) {
    u32 banks = ctrl()->stats.n_banks;
    u32 page = (lo >> 12) | ((hi & 0xFFu) << 20);
    auto dp = dram_page(page, banks);
    u64 sp = g_cp_dram.addr_for(dp.bank, dp.offset + (lo & 4095u), /*cached=*/false);
    *reinterpret_cast<volatile u32 *>(sp) = val;
    fence_ow();
  } else {
    g_cp_host.write_u32(dst_addr, val);
  }
}

static void exec_cpu_call(const CpuCallPkt &p) {
  auto *c = ctrl();
  u64 t0 = rd_mtime();
  if (p.op_id == CPU_OP_SAMPLE) {
    const auto &sa = *reinterpret_cast<const SampleArgs *>(p.payload);
    auto *ws = sample_ws();
    u32 n = min_v(sa.vocab_size, x280_sample::MAX_VOCAB);

    u64 t_rd0 = rd_mtime();
    // 1. Read logits into ws->logits (handling BF16/F32 and contiguous vs 16x16 face_stride!)
    if (sa.dtype == 0u) {
      // BF16: read raw u16s into upper half of ws->idx (or ws->probs) then convert + NaN-sanitize!
      if (sa.face_stride == 0u) {
        u16 *raw = reinterpret_cast<u16 *>(ws->probs);
        cp_read_any(sa.logits_addr, raw, static_cast<u64>(n) * 2ULL);
        // Parallel BF16->F32 + NaN->-inf across Harts 0, 2, 3!
        u64 gen = c->helper.gen + 1ULL;
        c->helper.op = 2u; c->helper.n = n;
        c->helper.arg0 = reinterpret_cast<u64>(raw);
        c->helper.arg1 = reinterpret_cast<u64>(ws->logits);
        fence_ow(); c->helper.gen = gen; fence_ow();
        u32 third = (n + 2u) / 3u;
        rvv_bf16_to_f32_slice(raw, ws->logits, 0u, third);
        while (c->helper.done[2] != gen || c->helper.done[3] != gen) cpu_pause();
        fence_all();
      } else {
        // Padded face layout: each group of 16 elements is separated by face_stride elements
        u32 nfaces = (n + 15u) / 16u;
        u64 total_bytes = static_cast<u64>(nfaces) * sa.face_stride * 2ULL;
        u16 *raw = reinterpret_cast<u16 *>(ws->probs);
        cp_read_any(sa.logits_addr, raw, total_bytes);
        for (u32 i = 0; i < n; i++) {
          u32 face = i >> 4, lane = i & 15u;
          float f = x280_sample::bf16_to_f32(raw[face * sa.face_stride + lane]);
          ws->logits[i] = (f != f) ? -__builtin_huge_valf() : f;
        }
      }
    } else {
      // FP32
      if (sa.face_stride == 0u) {
        cp_read_any(sa.logits_addr, ws->logits, static_cast<u64>(n) * 4ULL);
        for (u32 i = 0; i < n; i++) {
          float f = ws->logits[i];
          if (f != f) ws->logits[i] = -__builtin_huge_valf();
        }
      } else {
        u32 nfaces = (n + 15u) / 16u;
        float *raw = reinterpret_cast<float *>(ws->probs);
        cp_read_any(sa.logits_addr, raw, static_cast<u64>(nfaces) * sa.face_stride * 4ULL);
        for (u32 i = 0; i < n; i++) {
          float f = raw[(i >> 4) * sa.face_stride + (i & 15u)];
          ws->logits[i] = (f != f) ? -__builtin_huge_valf() : f;
        }
      }
    }

    // 2. Load history if penalties active
    if (sa.history_addr && sa.history_len > 0) {
      u32 hl = min_v(sa.history_len, 65536u);
      cp_read_any(sa.history_addr, ws->hist_tmp, static_cast<u64>(hl) * 4ULL);
    }

    // 3. Apply logit_bias pairs BEFORE sampling (exact match to sampler.py: applied after penalties!)
    // Wait: sampler.py applies penalties FIRST, then logit_bias! Let's apply penalties inside run_sample
    // OR apply penalties + bias in exact order!
    // For exact order when both penalties & bias exist: apply penalties first, then bias, then pass no-pen to run_sample.
    SampleArgs sa_eff = sa;
    if (sa.bias_addr && sa.bias_len > 0) {
      // Apply penalties first if any
      if ((sa.rep_penalty != 1.0f || sa.pres_penalty != 0.0f || sa.freq_penalty != 0.0f) && sa.history_len > 0) {
        u32 hlen = min_v(sa.history_len, 65536u);
        x280_sample::sort_u32(ws->hist_tmp, hlen);
        for (u32 i = 0; i < hlen; ) {
          u32 tok = ws->hist_tmp[i], cnt = 1;
          while (i + cnt < hlen && ws->hist_tmp[i + cnt] == tok) cnt++;
          i += cnt;
          if (tok < n) {
            double v = static_cast<double>(ws->logits[tok]);
            if (sa.rep_penalty != 1.0f) v = (v > 0.0) ? (v / sa.rep_penalty) : (v * sa.rep_penalty);
            if (sa.pres_penalty != 0.0f) v -= sa.pres_penalty;
            if (sa.freq_penalty != 0.0f) v -= static_cast<double>(sa.freq_penalty) * cnt;
            ws->logits[tok] = static_cast<float>(v);
          }
        }
        sa_eff.rep_penalty = 1.0f; sa_eff.pres_penalty = 0.0f; sa_eff.freq_penalty = 0.0f;
      }
      struct BiasPair { u32 tok; float bias; };
      BiasPair bp[256];
      u32 rem = sa.bias_len;
      u64 baddr = sa.bias_addr;
      while (rem) {
        u32 take = min_v(rem, 256u);
        cp_read_any(baddr, bp, static_cast<u64>(take) * sizeof(BiasPair));
        for (u32 i = 0; i < take; i++) {
          if (bp[i].tok < n) {
            float b = bp[i].bias;
            if (b == __builtin_huge_valf() || b == -__builtin_huge_valf()) ws->logits[bp[i].tok] = b;
            else ws->logits[bp[i].tok] += b;
          }
        }
        baddr += static_cast<u64>(take) * sizeof(BiasPair);
        rem -= take;
      }
    }

    u64 t_rd1 = rd_mtime();
    u32 tok = x280_sample::run_sample(sa_eff, ws, parallel_argmax_harts);
    u64 t_cmp1 = rd_mtime();
    c->stats.sample_read_ticks = c->stats.sample_read_ticks + (t_rd1 - t_rd0);
    c->stats.sample_compute_ticks = c->stats.sample_compute_ticks + (t_cmp1 - t_rd1);
    c->stats.last_sample_tok = tok;
    u64 out_addr = sa.out_addr ? sa.out_addr : ((static_cast<u64>(p.res_hi) << 32) | p.res_lo);
    if (out_addr) cp_write_u32_any(out_addr, tok);
  } else if (p.op_id == CPU_OP_CUSTOM && (p.fn_lo | p.fn_hi)) {
    using Fn = void (*)(const u32 *, u64);
    auto fn = reinterpret_cast<Fn>((static_cast<u64>(p.fn_hi) << 32) | p.fn_lo);
    fn(p.payload, (static_cast<u64>(p.res_hi) << 32) | p.res_lo);
  }
  u64 t1 = rd_mtime();
  c->stats.cpu_call_count = c->stats.cpu_call_count + 1u;
  c->stats.cpu_call_ticks = c->stats.cpu_call_ticks + (t1 - t0);
  prof_record(c->stats.cpu_call_count, PKT_CPU_CALL, t0, t1, p.op_id, c->stats.last_sample_tok);
}

static void cp_loop() {
  auto *c = ctrl();
  g_pcache.reset();
  g_slots.reset();
  g_mcast.active = 0;
  g_cp_host = {CP_HOST_128G, 0, false};
  g_cp_dram.init(CP_DRAM_TLB0, 1u);

  u32 workers = c->stats.n_workers ? c->stats.n_workers : 140u;
  u32 seq = 0, last_ep = 0, last_cols = 0, pmc_active = 0, pmc_ep = 0;

  auto drain_workers = [&]() {
    if (!last_cols) return;
    u64 tw0 = rd_mtime();
    for (u32 col = 0; col < last_cols; col++) {
      while (c->col_done[col * 4u] != last_ep) cpu_pause();
    }
    fence_all();
    c->stats.cp_wait_ticks = c->stats.cp_wait_ticks + (rd_mtime() - tw0);
    c->stats.cp_work_done = c->stats.cp_work_done + last_cols;
    last_cols = 0;
  };

  auto drain_pmc = [&](const SyncPkt *ts_pkt) {
    if (!pmc_active) return;
    for (u32 i = 0; i < pmc_active; i++) {
      while (c->pmc_done[i * 4u] != pmc_ep) cpu_pause();
    }
    fence_all();
    if (ts_pkt) exec_sync(*ts_pkt, &c->cp, g_cp_host);
    g_mcast.route(pmc_active);
    g_mcast.bcast_u32(PMC_RELEASE, 1u);
    fence_ow();
    pmc_active = 0;
  };

  c->cp.rptr = 0; c->cp.tl = 0; c->cp.sync = 0;
  c->cp.abi = FW_ABI_VERSION;
  fence_ow();
  c->cp.ready = 1u;
  fence_ow();

  for (u32 retired = 0;;) {
    while (c->cp.wptr == retired) cpu_pause();
    fence_all();
    u32 rseq = ++retired;
    const auto &ent = c->cp_ring[rseq % QUEUE_DEPTH];
    u64 cmd_addr = (static_cast<u64>(ent.hi) << 32) | ent.lo;
    u32 bytes = ent.bytes;

    for (u32 off = 0; off < bytes; ) {
      const u32 *buf;
      u32 n;
      if (cmd_addr >> 63) {
        buf = reinterpret_cast<const u32 *>(X280_DDR_BASE + (cmd_addr & 0xFFFFFFULL) + off);
        n = bytes - off;
      } else {
        n = min_v<u32>(bytes - off, static_cast<u32>(CMD_STAGE_SIZE));
        g_cp_host.read_bytes(cmd_addr + off, reinterpret_cast<void *>(CMD_STAGE_CP), n);
        buf = reinterpret_cast<const u32 *>(CMD_STAGE_CP);
      }

      for (u32 at = 0; at < n; ) {
        PacketView pv{buf + at / sizeof(u32)};
        u32 op = pv.opcode();
        u32 sz = PKT_BYTES;
        if (op == PKT_EXEC) {
          u32 raw = offsetof(ExecPkt, payload) + pv.as<ExecPkt>().arg_bytes;
          sz = (raw + PKT_BYTES - 1u) & ~(PKT_BYTES - 1u);
        } else if (op == PKT_CPU_CALL) {
          u32 raw = offsetof(CpuCallPkt, payload) + pv.as<CpuCallPkt>().arg_bytes;
          sz = (raw + PKT_BYTES - 1u) & ~(PKT_BYTES - 1u);
        }
        if (sz > n - at) break; // straddles staging window; refetch from off

        if (pmc_active) {
          if (op == PKT_TIMESTAMP) {
            drain_pmc(&pv.as<SyncPkt>());
            at += sz; off += sz; continue;
          }
          drain_pmc(nullptr);
        }

        if (op == PKT_EXEC) {
          u64 t0 = rd_mtime();
          const auto &ep = pv.as<ExecPkt>();
          const u32 *payload = pv.words + offsetof(ExecPkt, payload) / sizeof(u32);
          u64 id = (static_cast<u64>(ep.id_hi) << 32) | ep.id_lo;
          const auto &ce = g_pcache.lookup(id, ep.prog_bytes, [&](u64 dst_addr) {
            u64 paddr = (static_cast<u64>(ep.prog_hi) << 32) | ep.prog_lo;
            g_cp_host.read_bytes(paddr, reinterpret_cast<void *>(dst_addr), ep.prog_bytes);
            c->stats.cp_prog_count = c->stats.cp_prog_count + 1u;
          });
          const auto *hdr = reinterpret_cast<const ProgramHdr *>(ce.addr);
          u32 parity = ++seq & 1u;
          u32 flags = hdr->flags & (PROG_DMA_ONLY | PROG_READ_PORTS);
          u32 active = (hdr->active && hdr->active < workers) ? hdr->active : workers;

          g_mcast.route(active);
          u64 tc0 = rd_mtime();
          u32 base = g_slots.place(id, flags, [&](u32 l1_dest) {
            g_mcast.bcast_bytes(l1_dest, reinterpret_cast<const void *>(ce.addr), ce.span);
          });
          if (flags & SLOT_NEW_CODE) {
            c->stats.cp_code_gen = g_slots.generation;
            c->stats.cp_code_ticks = c->stats.cp_code_ticks + (rd_mtime() - tc0);
          }

          auto *stage = &g_slot_stage[parity];
          u32 args = ep.arg_bytes;
          for (u32 i = 0; i < (args + 3u) / 4u; i++) stage->args[i] = payload[i];
          for (u32 r = 0; r < 5u; r++) stage->pc[r] = base + hdr->entry[r];
          stage->ctrl = min_v(hdr->ctrl, CTRL_MAX);
          stage->flags = flags;
          stage->code_gen = g_slots.generation;
          stage->active = active;
          stage->pmc_lo = ep.pmc_lo;
          stage->pmc_hi = ep.pmc_hi;

          // Push DispatchSlot (aligned to 64B so RVV 64B stores hit full 14.4 GB/s!)
          u32 slot_bytes = (SLOT_ARGS + args + 63u) & ~63u;
          g_mcast.bcast_bytes(DISPATCH_SLOT0 + parity * DISPATCH_SLOT_BYTES, stage, slot_bytes);
          fence_ow();

          // Wait for previous launch to finish before writing STEP_EPOCH
          drain_workers();

          u32 go_val = 0x80000000u | (seq << 1) | parity;
          g_mcast.bcast_u32(STEP_EPOCH, go_val);
          fence_ow();

          last_ep = go_val;
          last_cols = (active + GRID_ROWS - 1u) / GRID_ROWS;
          if (ep.pmc_lo | ep.pmc_hi) { pmc_active = active; pmc_ep = go_val; }
          u64 t1 = rd_mtime();
          c->stats.cp_exec_count = c->stats.cp_exec_count + 1u;
          c->stats.cp_launch_ticks = c->stats.cp_launch_ticks + (t1 - t0);
          prof_record(seq, PKT_EXEC, t0, t1, active, flags);
        } else if (op == PKT_CPU_CALL) {
          drain_workers();
          exec_cpu_call(pv.as<CpuCallPkt>());
        } else {
          if (op != PKT_WAIT) drain_workers();
          exec_sync(pv.as<SyncPkt>(), &c->cp, g_cp_host);
        }
        at += sz;
        off += sz;
      }
    }
    fence_ow();
    c->cp.rptr = rseq;
    fence_ow();
  }
}

// ============================================================================
// HART 1: Copy / DMA Queue (PKT_COPY + PKT_LINK + Sync) — Zero Tensix DMA Core!
// ============================================================================

static HostWindow  g_dma_host;
static DramWindows g_dma_dram_src, g_dma_dram_dst;
static u8          g_dma_bounce[4096] __attribute__((aligned(64)));

struct TileWindow {
  u32 tlb;
  u32 cur_coord;
  bool valid;
  void init(u32 idx) { tlb = idx; cur_coord = 0; valid = false; }
  u64 ptr(u32 coord, u32 l1_off, bool cached) {
    if (!valid || cur_coord != coord) {
      cfg_tlb_2m(tlb, coord & 63u, (coord >> 6) & 63u, coord & 63u, (coord >> 6) & 63u,
                 0x0ULL, /*posted=*/2u, /*mcast=*/0u, /*static_vc=*/1u, /*vc_class=*/0u, /*noc=*/0u);
      cur_coord = coord;
      valid = true;
    }
    return (cached ? WIN_2M_MEM : WIN_2M_SYS) + static_cast<u64>(tlb) * 0x200000ULL + l1_off;
  }
};
static TileWindow g_tile_src, g_tile_dst;

static void dma_exec_copy(const CopyPkt &p) {
  u32 bytes = p.bytes;
  if (!bytes) return;
  auto *c = ctrl();
  u64 t0 = rd_mtime();
  u32 banks = c->stats.n_banks;

  u32 dlo = p.dst_lo, dhi = p.dst_hi, slo = p.src_lo, shi = p.src_hi;
  bool dst_dram = (dhi >> 31) != 0, src_dram = (shi >> 31) != 0;
  bool dst_tile = (dhi >> 30) == 1, src_tile = (shi >> 30) == 1;

  // 4-cluster parallel striped PKT_COPY across all 4 L2CPU clusters (16 cores / 4 independent MemPorts)!
  if (bytes >= 16384u && !src_tile && !dst_tile && (src_dram || dst_dram) &&
      !((slo | dlo) & 63u) && (!src_dram || !dst_dram || (slo & 4095u) == (dlo & 4095u)) && aux_try_lock()) {
    u64 gen = c->stats.aux_gen + 1ULL;
    c->stats.aux_gen = gen;
    for (u32 cid = 1u; cid <= 3u; cid++) {
      auto *mb = g_aux_mb[cid];
      mb->op = 1u; mb->bytes = bytes;
      mb->dlo = dlo; mb->dhi = dhi; mb->slo = slo; mb->shi = shi;
      mb->bank_mask = CLUSTER_BANK_MASK[cid];
      fence_ow();
      mb->go_gen = gen;
    }
    fence_ow();
    u32 rem = bytes;
    while (rem) {
      u32 within = src_dram ? (slo & 4095u) : (dlo & 4095u);
      u32 n = min_v(rem, 4096u - within);
      u32 spage = (slo >> 12) | ((shi & 0xFFu) << 20);
      u32 dpage = (dlo >> 12) | ((dhi & 0xFFu) << 20);
      DramPage sdp = src_dram ? dram_page(spage, banks) : DramPage{0, 0};
      DramPage ddp = dst_dram ? dram_page(dpage, banks) : DramPage{0, 0};
      u32 key_bank = src_dram ? sdp.bank : ddp.bank;
      if ((CLUSTER_BANK_MASK[0] >> key_bank) & 1u) {
        u64 sp = src_dram ? g_dma_dram_src.addr_for(sdp.bank, sdp.offset + (slo & 4095u), true)
                          : g_dma_host.mem_ptr((static_cast<u64>(shi) << 32) | slo);
        u64 dp = dst_dram ? g_dma_dram_dst.addr_for(ddp.bank, ddp.offset + (dlo & 4095u), false)
                          : g_dma_host.sys_ptr((static_cast<u64>(dhi) << 32) | dlo);
        flush_l3_range(sp, n);
        copy_bytes_sys(reinterpret_cast<void *>(dp), reinterpret_cast<const void *>(sp), n);
        flush_l3_range(sp, n);
      }
      rem -= n;
      u32 os = slo; slo += n; if (slo < os) shi++;
      u32 od = dlo; dlo += n; if (dlo < od) dhi++;
    }
    fence_ow();
    for (u32 cid = 1u; cid <= 3u; cid++) {
      while (c->aux_done[cid * 2u] != gen) cpu_pause();
    }
    fence_all();
    aux_unlock();
    u64 t1 = rd_mtime();
    c->stats.dma_copy_count = c->stats.dma_copy_count + 1u;
    c->stats.dma_bytes_total = c->stats.dma_bytes_total + bytes;
    c->stats.dma_ticks_total = c->stats.dma_ticks_total + (t1 - t0);
    prof_record(c->stats.dma_copy_count, PKT_COPY, t0, t1, bytes, (src_dram ? 1u : 0u) | (dst_dram ? 2u : 0u) | 4u);
    return;
  }

  auto get_src = [&](u32 lo, u32 hi, u32 rem, u32 &chunk, bool &is_cached) -> u64 {
    if (src_dram) {
      u32 page = (lo >> 12) | ((hi & 0xFFu) << 20), within = lo & 4095u;
      chunk = min_v(rem, 4096u - within);
      auto dp = dram_page(page, banks);
      is_cached = true;
      return g_dma_dram_src.addr_for(dp.bank, dp.offset + within, /*cached=*/true);
    } else if (src_tile) {
      chunk = min_v(rem, 4096u);
      is_cached = true;
      return g_tile_src.ptr(hi & 0xFFFu, lo, /*cached=*/true);
    } else {
      u64 ha = (static_cast<u64>(hi) << 32) | lo;
      u64 max_in_win = (1ULL << 37) - (ha & ((1ULL << 37) - 1ULL));
      chunk = static_cast<u32>(min_v<u64>(rem, min_v<u64>(max_in_win, 65536ULL)));
      is_cached = true;
      return g_dma_host.mem_ptr(ha);
    }
  };
  auto get_dst = [&](u32 lo, u32 hi, u32 rem, u32 &chunk) -> u64 {
    if (dst_dram) {
      u32 page = (lo >> 12) | ((hi & 0xFFu) << 20), within = lo & 4095u;
      chunk = min_v(rem, 4096u - within);
      auto dp = dram_page(page, banks);
      return g_dma_dram_dst.addr_for(dp.bank, dp.offset + within, /*cached=*/false);
    } else if (dst_tile) {
      chunk = min_v(rem, 4096u);
      return g_tile_dst.ptr(hi & 0xFFFu, lo, /*cached=*/false);
    } else {
      u64 ha = (static_cast<u64>(hi) << 32) | lo;
      u64 max_in_win = (1ULL << 37) - (ha & ((1ULL << 37) - 1ULL));
      chunk = static_cast<u32>(min_v<u64>(rem, min_v<u64>(max_in_win, 65536ULL)));
      return g_dma_host.sys_ptr(ha);
    }
  };

  u32 rem = bytes;
  while (rem) {
    u32 sc = 0, dc = 0;
    bool scached = false;
    u64 sp = get_src(slo, shi, rem, sc, scached);
    u64 dp = get_dst(dlo, dhi, rem, dc);
    u32 n = min_v(sc, dc);

    if (scached) flush_l3_range(sp, n);
    // If both aligned to 64B and n>=64, direct RVV MemPort->SysPort copy!
    // Otherwise copy via local coherent bounce buffer if unaligned.
    if (!((sp | dp) & 63ULL) && n >= 64ULL) {
      u32 bulk = n & ~63u;
      rvv_copy_64(reinterpret_cast<void *>(dp), reinterpret_cast<const void *>(sp), bulk);
      if (n > bulk) copy_bytes_sys(reinterpret_cast<u8 *>(dp) + bulk, reinterpret_cast<const u8 *>(sp) + bulk, n - bulk);
    } else if (n <= sizeof(g_dma_bounce)) {
      copy_bytes_sys(g_dma_bounce, reinterpret_cast<const void *>(sp), n);
      copy_bytes_sys(reinterpret_cast<void *>(dp), g_dma_bounce, n);
    } else {
      copy_bytes_sys(reinterpret_cast<void *>(dp), reinterpret_cast<const void *>(sp), n);
    }
    if (scached) flush_l3_range(sp, n);

    rem -= n;
    u32 old_s = slo; slo += n; if (slo < old_s) shi++;
    u32 old_d = dlo; dlo += n; if (dlo < old_d) dhi++;
  }
  fence_ow();
  u64 t1 = rd_mtime();
  c->stats.dma_copy_count = c->stats.dma_copy_count + 1u;
  c->stats.dma_bytes_total = c->stats.dma_bytes_total + bytes;
  c->stats.dma_ticks_total = c->stats.dma_ticks_total + (t1 - t0);
  prof_record(c->stats.dma_copy_count, PKT_COPY, t0, t1, bytes, (src_dram ? 1u : 0u) | (dst_dram ? 2u : 0u));
}

// ERISC1 TT-link support (card-to-card Ethernet transfers)
struct LinkPend { u32 coord, seq; };
static LinkPend g_link_pend[8];
static u32 g_link_n = 0, g_link_seq = 0;

static void dma_drain_links() {
  for (u32 i = 0; i < g_link_n; i++) {
    u64 p = g_tile_dst.ptr(g_link_pend[i].coord, LINK_DONE, /*cached=*/false);
    while (*reinterpret_cast<volatile u32 *>(p) != g_link_pend[i].seq) cpu_pause();
  }
  g_link_n = 0;
}

static void dma_exec_link(const LinkPkt &p) {
  if (p.bytes) {
    u32 coord = p.coord & 0xFFFu;
    if (g_link_n == 8u) dma_drain_links();
    for (u32 i = 0; i < g_link_n; i++) if (g_link_pend[i].coord == coord) { dma_drain_links(); break; }
    volatile u32 *desc = reinterpret_cast<volatile u32 *>(g_tile_dst.ptr(coord, LINK_DESC, false));
    u32 eff_flags = p.flags | ((g_link_n & 1u) ? LINK_NOC0 : 0u);
    desc[0] = eff_flags; desc[1] = p.addr_lo; desc[2] = p.addr_hi; desc[3] = p.bytes;
    fence_ow();
    *reinterpret_cast<volatile u32 *>(g_tile_dst.ptr(coord, LINK_REQ, false)) = ++g_link_seq;
    fence_ow();
    g_link_pend[g_link_n++] = {coord, g_link_seq};
  }
  if (!(p.flags & LINK_ASYNC)) dma_drain_links();
}

static void dma_loop() {
  auto *c = ctrl();
  g_dma_host = {DMA_HOST_128G, 0, false};
  g_dma_dram_src.init(DMA_DRAM_SRC0, 1u);
  g_dma_dram_dst.init(DMA_DRAM_DST0, 1u);
  g_tile_src.init(DMA_TILE_TLB0);
  g_tile_dst.init(DMA_TILE_TLB0 + 1u);
  g_link_n = g_link_seq = 0;

  c->dma.rptr = 0; c->dma.tl = 0; c->dma.sync = 0;
  c->dma.abi = FW_ABI_VERSION;
  fence_ow();
  c->dma.ready = 1u;
  fence_ow();

  for (u32 retired = 0;;) {
    while (c->dma.wptr == retired) cpu_pause();
    fence_all();
    u32 rseq = ++retired;
    const auto &ent = c->dma_ring[rseq % QUEUE_DEPTH];
    u64 cmd_addr = (static_cast<u64>(ent.hi) << 32) | ent.lo;
    u32 bytes = ent.bytes;

    for (u32 off = 0; off < bytes; ) {
      const u32 *buf;
      u32 n;
      if (cmd_addr >> 63) {
        buf = reinterpret_cast<const u32 *>(X280_DDR_BASE + (cmd_addr & 0xFFFFFFULL) + off);
        n = bytes - off;
      } else {
        n = min_v<u32>(bytes - off, static_cast<u32>(CMD_STAGE_SIZE));
        g_dma_host.read_bytes(cmd_addr + off, reinterpret_cast<void *>(CMD_STAGE_DMA), n);
        buf = reinterpret_cast<const u32 *>(CMD_STAGE_DMA);
      }

      for (u32 at = 0; at < n; at += PKT_BYTES, off += PKT_BYTES) {
        PacketView pv{buf + at / sizeof(u32)};
        u32 op = pv.opcode();
        if (g_link_n && op != PKT_LINK) dma_drain_links();
        if (op == PKT_COPY)      dma_exec_copy(pv.as<CopyPkt>());
        else if (op == PKT_LINK) dma_exec_link(pv.as<LinkPkt>());
        else                     exec_sync(pv.as<SyncPkt>(), &c->dma, g_dma_host);
      }
    }
    fence_ow();
    c->dma.rptr = rseq;
    fence_ow();
  }
}

// ============================================================================
// HARTS 2 & 3: Low-latency Parallel Helper Pool (recruited by Hart 0)
// ============================================================================

static void helper_loop(u64 hart) {
  auto *c = ctrl();
  auto *ws = sample_ws();
  u64 seen = 0;
  for (;;) {
    u64 g = c->helper.gen;
    if (g == seen) { cpu_pause(); continue; }
    seen = g;
    fence_all();
    u32 op = c->helper.op, n = c->helper.n;
    u32 third = (n + 2u) / 3u;
    u32 lo = (hart == 2u) ? third : (2u * third);
    u32 hi = (hart == 2u) ? min_v(2u * third, n) : n;

    if (op == 1u) {
      // Parallel RVV argmax
      const float *logits = reinterpret_cast<const float *>(c->helper.arg0);
      float bv; u32 bi;
      rvv_argmax_slice(logits, lo, hi, bv, bi);
      ws->h_max[hart] = bv; ws->h_argmax[hart] = bi;
    } else if (op == 2u) {
      // Parallel RVV BF16 -> F32 + NaN->-inf
      const u16 *raw = reinterpret_cast<const u16 *>(c->helper.arg0);
      float *dst = reinterpret_cast<float *>(c->helper.arg1);
      rvv_bf16_to_f32_slice(raw, dst, lo, hi);
    }
    fence_ow();
    c->helper.done[hart] = g;
    fence_ow();
  }
}

static u32 measure_khz() {
  u64 t0 = rd_mtime(), c0 = rd_cycle();
  u64 n = 2000000ULL;
  __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b\n" : "+r"(n));
  u64 c1 = rd_cycle(), t1 = rd_mtime();
  return (t1 > t0) ? static_cast<u32>(((c1 - c0) * 50000ULL) / (t1 - t0)) : 0u;
}

}  // namespace

extern "C" void x280_main(u64 hart) {
  // Enable this hart's L2 prefetcher
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL + 0ULL) = 0x15811u;
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL + 4ULL) = 0x38C84Eu;

  auto *c = ctrl();
  if (hart == 0u) {
    u32 nw = c->stats.n_workers, nb = c->stats.n_banks, pe = c->stats.prof_enable, am = c->stats.aux_mask;
    volatile u64 *p = reinterpret_cast<volatile u64 *>(CTRL_BASE);
    for (u64 i = 0; i < sizeof(X280Ctrl) / 8ULL; i++) p[i] = 0ULL;
    c->stats.n_workers = nw ? nw : 140u;
    c->stats.n_banks = (nb == 7u || nb == 8u) ? nb : 8u;
    c->stats.prof_enable = pe;
    c->stats.aux_mask = am;
    c->stats.khz = measure_khz();
    init_aux_windows();
    fence_ow();
    c->cp.abi = FW_ABI_VERSION;
    fence_ow();
    cp_loop();
  } else {
    while (c->cp.abi != FW_ABI_VERSION) cpu_pause();
    fence_all();
    if (hart == 1u) dma_loop();
    else helper_loop(hart);
  }
}

__asm__(
  ".section .text.start, \"ax\"\n"
  ".global _start\n"
  "_start:\n"
  "  la t0, _trap\n"
  "  csrw mtvec, t0\n"
  "  csrw 0x7c1, zero\n"
  "  li t0, (1 << 9) | (1 << 13)\n"  // mstatus.VS = Initial, mstatus.FS = Initial
  "  csrs mstatus, t0\n"
  "  csrr a0, mhartid\n"
  "  li sp, 0x40012E080000\n"        // 4 x 64 KiB stacks in [0x40012E040000, 0x40012E080000)
  "  slli t0, a0, 16\n"
  "  sub sp, sp, t0\n"
  "  call x280_main\n"
  "1: j 1b\n"
  ".balign 4\n"
  "_trap:\n"
  "  csrr t0, mhartid\n"
  "  slli t0, t0, 3\n"
  "  li t1, 0x40012E081800\n"        // CTRL_BASE + X280_STATS_OFF
  "  add t1, t1, t0\n"
  "  csrr t2, mcause\n sd t2, 96(t1)\n"
  "  csrr t2, mepc\n   sd t2, 128(t1)\n"
  "  csrr t2, mtval\n  sd t2, 160(t1)\n"
  "  fence ow, ow\n"
  "2: j 2b\n"
);
