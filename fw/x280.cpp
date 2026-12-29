// Unified position-independent SiFive X280 firmware for all 4 Blackhole L2CPU clusters (16 harts).
//   Cluster 0 (8,3): Hart 0 dispatches one ordered FIFO (exec, copy, link, cpu_call, sync);
//                    Harts 0..3 cooperate on RVV sampling and work-stealing striped copies.
//   Clusters 1..3 (8,9 / 8,5 / 8,7): Hart 0 executes striped DRAM/Host copies & logits reads
//                    (recruiting idle Harts 1..3 via lock-free work stealing when OOB profiler is idle);
//                    Harts 1..3 run the read-only out-of-band Tensix hardware profiler when armed.
#include "abi.hpp"
#include "x280_sampler.hpp"

namespace {

inline constexpr u64 CLINT_MTIME    = 0x0200BFF8ULL;
inline constexpr u64 CCACHE_FLUSH64 = 0x02010200ULL;
inline constexpr u64 L2PF_BASE      = 0x02030000ULL;
inline constexpr u64 TLB_2M_CFG     = 0x2FF00000ULL;
inline constexpr u64 TLB_128G_CFG   = 0x2FF00E00ULL;
inline constexpr u64 WIN_2M_SYS     = 0x000430000000ULL;
inline constexpr u64 WIN_2M_MEM     = 0x400430000000ULL;
inline constexpr u64 WIN_128G_SYS   = 0x080430000000ULL;
inline constexpr u64 WIN_128G_MEM   = 0x480430000000ULL;
inline constexpr u64 LOCAL_DDR_MEM  = 0x400030000000ULL;
inline constexpr u64 LOCAL_DDR_SYS  = 0x000030000000ULL;

inline constexpr u32 PCIE_X = 19u, PCIE_Y = 24u;
inline constexpr u64 WINDOW_BYTES = 1ULL << 21, HOST_BYTES = 1ULL << 37;

// Cluster 0 TLB layout (avoid 0..8 which ARC may touch):
//   Hart 0:  16..18 mcast, 20..27 dsrc, 28..35 ddst, 36..37 tile, 38..40 aux_mb, 128G 0..1
//   Harts 1..3: 44 + (h-1)*16 .. +15 (8 dsrc + 8 ddst), 128G 2*h .. 2*h+1
inline constexpr u32 C0_MCAST_TLB0 = 16, C0_SRC0 = 20, C0_DST0 = 28, C0_TILE0 = 36, C0_AUX_MB0 = 38;
inline constexpr u32 C0_HLP_TLB0   = 44;

// Aux cluster (1..3) TLB layout:
//   16..18: fixed 6 MiB window to C0 X280_DDR_BASE (shared by all 4 harts)
//   Harts 0..3: 20 + h*16 .. +15 (8 dsrc + 8 ddst), 128G 2*h .. 2*h+1
//   84..223: 140 read-only Tensix register windows for OOB profiler
inline constexpr u32 AUX_C0_TLB0   = 16, AUX_DMA_TLB0 = 20, OOB_TLB_BASE = 84;
inline constexpr u64 AUX_C0_BASE   = WIN_2M_SYS + AUX_C0_TLB0 * WINDOW_BYTES;

// Cluster 0 memory layout inside its 16 MiB GDDR6 slice [0x4001_2E00_0000 .. 0x4001_2EFF_FFFF]
inline constexpr u64 CTRL_BASE       = X280_DDR_BASE + X280_CTRL_OFF;    // +0x080000 (64 KiB)
inline constexpr u64 PROF_BASE       = X280_DDR_BASE + X280_PROF_OFF;    // +0x090000 (128 KiB)
inline constexpr u64 SAMPLE_WS_BASE  = X280_DDR_BASE + 0x100000ULL;      // +1 MiB (4.5 MiB sampler workspace)
inline constexpr u64 PROG_CACHE_BASE = X280_DDR_BASE + 0x600000ULL;      // +6 MiB (8 MiB program cache: 256 x 32 KiB)
inline constexpr u64 PROG_CACHE_SIZE = 0x800000ULL;
inline constexpr u64 CMD_STAGE       = PROG_CACHE_BASE + PROG_CACHE_SIZE;
static_assert(CMD_STAGE + CMD_STAGE_SIZE <= X280_DDR_BASE + 0x1000000);
static_assert(SAMPLE_WS_BASE + sizeof(x280_sample::SampleWorkspace) <= PROG_CACHE_BASE);

inline constexpr u64 TENSIX_REG_WIN = 0xFFA00000ULL;

// Bank masks per cluster: C0={0,5}, C1={1,6}, C2={2,7}, C3={3,4}
inline constexpr u32 CLUSTER_BANK_MASK[4] = {0x21u, 0x42u, 0x84u, 0x18u};

static inline u64 rd_mtime() { return *reinterpret_cast<volatile u64 *>(CLINT_MTIME); }
static inline u64 rd_cycle() { u64 c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline void fence_all() { __asm__ volatile("fence iorw, iorw" ::: "memory"); }
static inline void fence_ow()  { __asm__ volatile("fence ow, ow" ::: "memory"); }
static inline void cpu_pause() { __asm__ volatile(".word 0x0100000f" ::: "memory"); }
static inline bool before32(u32 a, u32 b) { return static_cast<s32>(a - b) < 0; }
template <typename T> static inline T min_v(T a, T b) { return a < b ? a : b; }
static inline u64 join_addr(u32 lo, u32 hi) { return (static_cast<u64>(hi) << 32) | lo; }
static inline DramPage page_for(u64 addr, u32 banks) { return dram_page((addr >> 12) & 0xFFFFFFFu, banks); }

// Single pre-flush before reading non-coherent PCIe / remote DRAM / Tensix-written local DRAM.
// All reads through *_MEM are strictly read-only (never dirtied), so clean lines need no post-flush.
static inline void flush_l3_range(u64 phys_addr, u64 bytes) {
  u64 a = phys_addr & ~63ULL, end = (phys_addr + bytes + 63ULL) & ~63ULL;
  volatile u64 *fl = reinterpret_cast<volatile u64 *>(CCACHE_FLUSH64);
  for (; a < end; a += 64ULL) *fl = a;
  fence_all();
}

static inline void cfg_tlb_2m(u32 idx, u32 xs, u32 ys, u32 xe, u32 ye, u64 addr, u32 noc, bool mcast = false) {
  volatile u32 *cfg = reinterpret_cast<volatile u32 *>(TLB_2M_CFG + static_cast<u64>(idx) * 16ULL);
  u64 loff = (addr >> 21) & ((1ULL << 43) - 1ULL);
  u32 prop_lo = (xe & 63u) | ((ye & 63u) << 6) | ((xs & 63u) << 12) | ((ys & 63u) << 18)
              | ((mcast & 1u) << 24) | (2u << 25) | (1u << 28) | ((noc & 1u) << 31);
  u32 prop_hi = mcast ? (2u << 1) : 0u;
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

// Fast 512-bit RVV 64B-aligned copy (hits 14.4 GB/s to Tensix L1, ~4 GB/s/hart to remote DRAM).
static inline void rvv_copy_64(void *dst, const void *src, u64 bytes) {
  u8 *d = static_cast<u8 *>(dst);
  const u8 *s = static_cast<const u8 *>(src);
  for (u64 off = 0; off < bytes; off += 64ULL) {
    __asm__ volatile(
      "vsetvli zero, %0, e32, m1, ta, ma\n"
      "vle32.v v0, (%1)\n"
      "vse32.v v0, (%2)\n"
      :: "r"(16), "r"(s + off), "r"(d + off) : "memory", "v0"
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

static inline void copy_cached(u64 dst, u64 src, u32 n) {
  flush_l3_range(src, n);
  copy_bytes_sys(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), n);
}

// ---- Host Sysmem Window via 128G Large TLB ----
struct HostWindow {
  u32 idx, noc;
  u64 cur_hi;
  bool init;

  void ensure(u64 addr) {
    u64 hi = addr >> 37;
    if (!init || hi != cur_hi) {
      cfg_tlb_128g(idx, PCIE_X, PCIE_Y, addr, 2u, noc);
      cur_hi = hi;
      init = true;
    }
  }
  u64 sys_ptr(u64 addr) { ensure(addr); return WIN_128G_SYS + static_cast<u64>(idx) * HOST_BYTES + (addr & (HOST_BYTES - 1ULL)); }
  u64 mem_ptr(u64 addr) { ensure(addr); return WIN_128G_MEM + static_cast<u64>(idx) * HOST_BYTES + (addr & (HOST_BYTES - 1ULL)); }
  void read_bytes(u64 host_addr, void *dst, u64 nbytes) {
    if (!nbytes) return;
    u64 mp = mem_ptr(host_addr);
    flush_l3_range(mp, nbytes);
    copy_bytes_sys(dst, reinterpret_cast<const void *>(mp), nbytes);
  }
  u32 read_u32_uncached(u64 host_addr) { return *reinterpret_cast<volatile u32 *>(sys_ptr(host_addr)); }
  void write_u32(u64 host_addr, u32 val) { *reinterpret_cast<volatile u32 *>(sys_ptr(host_addr)) = val; fence_ow(); }
  void write_u64(u64 host_addr, u64 val) {
    volatile u32 *p = reinterpret_cast<volatile u32 *>(sys_ptr(host_addr));
    p[0] = static_cast<u32>(val); p[1] = static_cast<u32>(val >> 32);
    fence_ow();
  }
};

// ---- DRAM Bank Window Cache (8 x 2 MiB TLB windows per hart) ----
struct DramWindows {
  u32 base_tlb, local_bank, noc;
  u32 cur_chunk[8];
  bool valid[8];

  void init(u32 tlb0, u32 noc_sel, u32 local = 5) {
    base_tlb = tlb0; local_bank = local; noc = noc_sel;
    for (int i = 0; i < 8; i++) { valid[i] = false; cur_chunk[i] = 0; }
  }
  u64 addr_for(u32 bank, u32 bank_off, bool cached) {
    if (bank == local_bank) return (cached ? LOCAL_DDR_MEM : LOCAL_DDR_SYS) + static_cast<u64>(bank_off);
    u32 chunk = bank_off >> 21;
    if (!valid[bank] || cur_chunk[bank] != chunk) {
      u32 coord = dram_ports[bank][noc];
      cfg_tlb_2m(base_tlb + bank, coord & 63u, (coord >> 6) & 63u, coord & 63u, (coord >> 6) & 63u,
                 static_cast<u64>(chunk) << 21, noc);
      cur_chunk[bank] = chunk;
      valid[bank] = true;
    }
    return (cached ? WIN_2M_MEM : WIN_2M_SYS) + static_cast<u64>(base_tlb + bank) * WINDOW_BYTES + (bank_off & 0x1FFFFFULL);
  }
};

// ---- Shared Work-Stealing Multi-Hart Striped Copy (used by both C0 and Aux C1..C3) ----
struct CopyJob {
  volatile u64 dst, src;
  volatile u32 bytes, banks, mask, logits;
  volatile u32 total_pages, chunk_pages;
  volatile u32 next_page;
  volatile u32 active;
  volatile u32 helpers;
};
static CopyJob g_copy;

static void steal_copy_chunks(CopyJob &job, DramWindows &reads, DramWindows &writes,
                              HostWindow &hsrc, HostWindow &hdst) {
  u64 dst0 = job.dst, src0 = job.src;
  u32 bytes = job.bytes, banks = job.banks, mask = job.mask;
  bool logits = job.logits != 0;
  bool from_dram = src0 >> 63, to_dram = dst0 >> 63;
  u32 first_within = static_cast<u32>((from_dram ? src0 : dst0) & 4095u);
  u32 first_n = min_v(bytes, 4096u - first_within);
  u32 total = job.total_pages, step = job.chunk_pages;
  for (;;) {
    u32 p0 = __atomic_fetch_add(const_cast<u32 *>(&job.next_page), step, __ATOMIC_RELAXED);
    if (p0 >= total) break;
    u32 p1 = min_v(p0 + step, total);
    for (u32 p = p0; p < p1; ++p) {
      u32 off = p ? (first_n + (p - 1u) * 4096u) : 0u;
      u32 n = p ? min_v(4096u, bytes - off) : first_n;
      u64 src = src0 + off, dst = dst0 + off;
      auto rd = from_dram ? page_for(src, banks) : DramPage{};
      auto wr = to_dram ? page_for(dst, banks) : DramPage{};
      if (mask & (1u << (from_dram ? rd.bank : wr.bank))) {
        u64 sp = from_dram ? reads.addr_for(rd.bank, rd.offset + (src & 4095u), true) : hsrc.mem_ptr(src);
        u64 dp = logits ? dst : to_dram ? writes.addr_for(wr.bank, wr.offset + (dst & 4095u), false) : hdst.sys_ptr(dst);
        copy_cached(dp, sp, n);
      }
    }
  }
}

static void cluster_striped_copy(u64 dst, u64 src, u32 bytes, u32 banks, u32 mask, bool logits,
                                 DramWindows &reads, DramWindows &writes, HostWindow &hsrc, HostWindow &hdst) {
  if (!bytes) return;
  bool from_dram = src >> 63;
  u32 first_within = static_cast<u32>((from_dram ? src : dst) & 4095u);
  u32 first_n = min_v(bytes, 4096u - first_within);
  u32 total = 1u + ((bytes - first_n + 4095u) >> 12);
  u32 step = total >= 64u ? 8u : total >= 16u ? 4u : 1u;

  g_copy.dst = dst; g_copy.src = src; g_copy.bytes = bytes;
  g_copy.banks = banks; g_copy.mask = mask; g_copy.logits = logits ? 1u : 0u;
  g_copy.total_pages = total; g_copy.chunk_pages = step; g_copy.next_page = 0u;
  __atomic_store_n(const_cast<u32 *>(&g_copy.active), 1u, __ATOMIC_RELEASE);

  steal_copy_chunks(g_copy, reads, writes, hsrc, hdst);

  // Dekker barrier ensures no helper reads g_copy after Hart 0 returns to set up the next job.
  __atomic_store_n(const_cast<u32 *>(&g_copy.active), 0u, __ATOMIC_SEQ_CST);
  while (__atomic_load_n(const_cast<u32 *>(&g_copy.helpers), __ATOMIC_SEQ_CST) != 0u) cpu_pause();
  fence_ow();
}

static inline bool helper_try_copy(DramWindows &reads, DramWindows &writes, HostWindow &hsrc, HostWindow &hdst) {
  if (!__atomic_load_n(const_cast<u32 *>(&g_copy.active), __ATOMIC_ACQUIRE)) return false;
  __atomic_fetch_add(const_cast<u32 *>(&g_copy.helpers), 1u, __ATOMIC_SEQ_CST);
  if (__atomic_load_n(const_cast<u32 *>(&g_copy.active), __ATOMIC_SEQ_CST)) {
    steal_copy_chunks(g_copy, reads, writes, hsrc, hdst);
    fence_ow();
  }
  __atomic_fetch_sub(const_cast<u32 *>(&g_copy.helpers), 1u, __ATOMIC_RELEASE);
  return true;
}

struct HelperJob {
  volatile u64 gen;
  volatile u32 op, n, flags;
  volatile u64 arg0, arg1;
  volatile double f0, f1, f2;
  volatile u64 done[4];
};
static HelperJob g_helper;

// ============================================================================
// Cluster 0 (8,3): Dispatcher, Program Cache, Multicast, Sampling & Helpers
// ============================================================================

static inline CtrlHdr      *ctrl_hdr()  { return reinterpret_cast<CtrlHdr *>(CTRL_BASE); }
static inline volatile u32 *col_done()  { return reinterpret_cast<volatile u32 *>(X280_DDR_BASE + X280_COL_DONE_OFF); }
static inline volatile u64 *aux_done()  { return reinterpret_cast<volatile u64 *>(X280_DDR_BASE + X280_AUX_DONE_OFF); }
static inline RingEntry    *cmd_ring()  { return reinterpret_cast<RingEntry *>(X280_DDR_BASE + X280_RING_OFF); }
static inline StatsBlock   *stats_blk() { return reinterpret_cast<StatsBlock *>(X280_DDR_BASE + X280_STATS_OFF); }
static inline ProfEvent    *prof_ring() { return reinterpret_cast<ProfEvent *>(PROF_BASE); }
static inline x280_sample::SampleWorkspace *sample_ws() {
  return reinterpret_cast<x280_sample::SampleWorkspace *>(SAMPLE_WS_BASE);
}

static volatile AuxMailbox *g_aux_mb[4];

static void init_aux_windows() {
  constexpr u32 aux_y[4] = {3u, 9u, 5u, 7u};
  constexpr u64 aux_base[4] = {X280_DDR_BASE, X280_DDR_BASE, X280_DDR_BASE, X280_DDR_BASE + 0x400000ULL};
  for (u32 cid = 1u; cid <= 3u; cid++) {
    cfg_tlb_2m(C0_AUX_MB0 + cid - 1u, 8u, aux_y[cid], 8u, aux_y[cid], aux_base[cid], 0u);
    g_aux_mb[cid] = reinterpret_cast<volatile AuxMailbox *>(
      WIN_2M_SYS + static_cast<u64>(C0_AUX_MB0 + cid - 1u) * WINDOW_BYTES + X280_AUX_MB_OFF);
  }
}

static inline void prof_record(u32 seq, u32 opcode, u64 t0, u64 t1, u32 aux0, u32 aux1) {
  auto *st = stats_blk();
  if (!st->prof_enable) return;
  u32 idx = st->prof_head;
  auto &ev = prof_ring()[idx & (X280_PROF_CAP - 1u)];
  ev = {t0, t1, seq, opcode, aux0, aux1};
  fence_ow();
  st->prof_head = idx + 1;
}

struct ProgramCache {
  static constexpr u32 Capacity = PROG_CACHE_SIZE / PROG_SLOT_BYTES, Buckets = 2 * Capacity;
  struct Entry { u64 id; u16 next; };
  Entry entries[Capacity];
  u16 buckets[Buckets];
  u32 count, tail;

  void reset() { for (auto &b : buckets) b = Capacity; count = tail = 0; }
  u64 lookup(u64 id, auto fetch) {
    auto &bucket = buckets[id % Buckets];
    for (u32 i = bucket; i < Capacity; i = entries[i].next)
      if (entries[i].id == id) return PROG_CACHE_BASE + i * PROG_SLOT_BYTES;
    if (count == Capacity) {
      auto &old = entries[tail];
      u16 *link = &buckets[old.id % Buckets];
      while (*link != tail) link = &entries[*link].next;
      *link = old.next;
    } else ++count;
    u64 addr = PROG_CACHE_BASE + tail * PROG_SLOT_BYTES;
    fetch(addr);
    entries[tail] = {id, bucket};
    bucket = tail;
    tail = (tail + 1) % Capacity;
    return addr;
  }
};

struct CodeSlots {
  u64 id[PROG_SLOTS];
  bool valid[PROG_SLOTS];
  u32 running, generation;
  void reset() { id[0] = id[1] = 0; valid[0] = valid[1] = false; running = generation = 0; }
  u32 place(u64 program, u32 &flags, auto broadcast) {
    for (u32 s = 0; s < PROG_SLOTS; s++)
      if (valid[s] && id[s] == program) { running = s; return PROG_SLOT0 + s * PROG_SLOT_BYTES; }
    u32 s = running ^ 1u, base = PROG_SLOT0 + s * PROG_SLOT_BYTES;
    broadcast(base);
    id[s] = program; valid[s] = true; running = s;
    ++generation;
    flags |= SLOT_NEW_CODE;
    return base;
  }
};

// BH-89-safe 1..3-rect multicast routing for any active worker count 1..140
struct McastRoute {
  u32 active, n_rects;
  u64 win_base[3];

  void route(u32 act) {
    if (act == active) return;
    active = act; n_rects = 0;
    auto add = [&](u32 xs, u32 ys, u32 xe, u32 ye) {
      u32 idx = C0_MCAST_TLB0 + n_rects;
      cfg_tlb_2m(idx, xs, ys, xe, ye, 0, 0, xs != xe || ys != ye);
      win_base[n_rects++] = WIN_2M_SYS + static_cast<u64>(idx) * WINDOW_BYTES;
    };
    u32 full_cols = act / GRID_ROWS, rem_rows = act % GRID_ROWS;
    if (full_cols > 0) {
      add(1u, 2u, min_v(full_cols, 7u), 11u);
      if (full_cols > 7u) add(10u, 2u, 9u + (full_cols - 7u), 11u);
    }
    if (rem_rows > 0) { u32 cx = noc_x(full_cols); add(cx, 2u, cx, 1u + rem_rows); }
  }
  void bcast_bytes(u32 l1_dst, const void *src, u32 bytes) {
    for (u32 i = 0; i < n_rects; i++) copy_bytes_sys(reinterpret_cast<void *>(win_base[i] + l1_dst), src, bytes);
  }
  void bcast_u32(u32 l1_dst, u32 val) {
    for (u32 i = 0; i < n_rects; i++) *reinterpret_cast<volatile u32 *>(win_base[i] + l1_dst) = val;
  }
};

static ProgramCache g_pcache;
static CodeSlots    g_slots;
static McastRoute   g_mcast;
static HostWindow   g_host_rd, g_host_wr;
static DramWindows  g_reads, g_writes;
static DispatchSlot g_slot_stage[2] __attribute__((aligned(64)));

static void rvv_argmax_slice(const float *logits, u32 lo, u32 hi, float &out_v, u32 &out_i) {
  if (lo >= hi) { out_v = -__builtin_huge_valf(); out_i = hi; return; }
  float bv = logits[lo]; u32 bi = lo, i = lo;
  for (; i + 16u <= hi; i += 16u) {
    float blk_max;
    __asm__ volatile(
      "vsetvli zero, %1, e32, m1, ta, ma\n"
      "vle32.v v0, (%2)\n"
      "vfmv.s.f v1, %3\n"
      "vfredmax.vs v1, v0, v1\n"
      "vfmv.f.s %0, v1\n"
      : "=f"(blk_max) : "r"(16), "r"(logits + i), "f"(bv) : "memory", "v0", "v1"
    );
    if (blk_max > bv)
      for (u32 j = i; j < i + 16u; j++) if (logits[j] > bv) { bv = logits[j]; bi = j; }
  }
  for (; i < hi; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
  out_v = bv; out_i = bi;
}

static void rvv_bf16_to_f32_slice(const u16 *raw, float *dst, u32 lo, u32 hi) {
  u32 i = lo;
  constexpr u32 NEG_INF_BITS = 0xFF800000u, EXP_MASK = 0x7F800000u;
  for (; i + 16u <= hi; i += 16u) {
    __asm__ volatile(
      "vsetvli zero, %0, e16, mf2, ta, ma\n"
      "vle16.v v0, (%1)\n"
      "vsetvli zero, %0, e32, m1, ta, ma\n"
      "vzext.vf2 v2, v0\n"
      "vsll.vi v2, v2, 16\n"
      "vand.vx v3, v2, %3\n"
      "vmseq.vx v0, v3, %3\n"
      "vsll.vi v4, v2, 9\n"
      "vmsne.vi v4, v4, 0\n"
      "vmand.mm v0, v0, v4\n"
      "vmerge.vxm v2, v2, %4, v0\n"
      "vse32.v v2, (%2)\n"
      :: "r"(16), "r"(raw + i), "r"(dst + i), "r"(EXP_MASK), "r"(NEG_INF_BITS) : "memory", "v0", "v2", "v3", "v4"
    );
  }
  for (; i < hi; i++) {
    float f = x280_sample::bf16_to_f32(raw[i]);
    dst[i] = (f != f) ? -__builtin_huge_valf() : f;
  }
}

static void rvv_f32_nan_slice(float *dst, u32 lo, u32 hi) {
  u32 i = lo;
  constexpr u32 NEG_INF_BITS = 0xFF800000u;
  for (; i + 16u <= hi; i += 16u) {
    __asm__ volatile(
      "vsetvli zero, %0, e32, m1, ta, ma\n"
      "vle32.v v1, (%1)\n"
      "vmfne.vv v0, v1, v1\n"
      "vmerge.vxm v1, v1, %2, v0\n"
      "vse32.v v1, (%1)\n"
      :: "r"(16), "r"(dst + i), "r"(NEG_INF_BITS) : "memory", "v0", "v1"
    );
  }
  for (; i < hi; i++) if (dst[i] != dst[i]) dst[i] = -__builtin_huge_valf();
}

static void run_helpers(u32 op, u32 n, const void *src, void *dst, auto first_slice) {
  u64 gen = g_helper.gen + 1;
  g_helper.op = op; g_helper.n = n;
  g_helper.arg0 = reinterpret_cast<u64>(src);
  g_helper.arg1 = reinterpret_cast<u64>(dst);
  fence_ow();
  g_helper.gen = gen;
  fence_ow();
  first_slice((n + 3) / 4);
  for (u32 h = 1; h < 4; ++h) while (g_helper.done[h] != gen) cpu_pause();
  fence_all();
}

static u32 parallel_argmax_harts(const float *logits, u32 n) {
  auto *ws = sample_ws();
  if (n < 4096u) { float bv; u32 bi; rvv_argmax_slice(logits, 0u, n, bv, bi); return bi; }
  float best_v; u32 best_i;
  run_helpers(1, n, logits, nullptr, [&](u32 end) { rvv_argmax_slice(logits, 0, end, best_v, best_i); });
  for (u32 h = 1; h <= 3; h++) {
    float v = ws->h_max[h]; u32 idx = ws->h_argmax[h];
    if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
  }
  return best_i;
}

static void parallel_exp_harts(const float *logits, double *probs, u32 n, double mx, double inv_t,
                               double cut_log, bool try_fast, double &out_sum, double &out_hot_sum, u32 &out_hot_n) {
  auto *ws = sample_ws();
  if (n < 4096u) {
    x280_sample::exp_slice(logits, probs, 0, n, mx, inv_t, cut_log, try_fast, out_sum, out_hot_sum, out_hot_n);
    return;
  }
  g_helper.f0 = mx; g_helper.f1 = inv_t; g_helper.f2 = cut_log; g_helper.flags = try_fast ? 1u : 0u;
  double sum, hot_sum; u32 hot_n;
  run_helpers(4, n, logits, probs, [&](u32 end) {
    x280_sample::exp_slice(logits, probs, 0, end, mx, inv_t, cut_log, try_fast, sum, hot_sum, hot_n);
  });
  for (u32 h = 1; h <= 3; h++) { sum += ws->h_sum[h]; hot_sum += ws->h_hot_sum[h]; hot_n += ws->h_hot_n[h]; }
  out_sum = sum; out_hot_sum = hot_sum; out_hot_n = hot_n;
}

static bool parallel_copy(u64 dst, u64 src, u32 bytes, bool logits) {
  auto *st = stats_blk();
  if ((st->aux_mask & 0xE) != 0xE) return false;
  u64 gen = ++st->aux_gen;
  for (u32 cid = 1; cid <= 3; ++cid) {
    auto *mb = g_aux_mb[cid];
    mb->op = logits ? 2 : 1;
    mb->bytes = bytes;
    mb->dst = logits ? dst - X280_DDR_BASE : dst;
    mb->src = src;
    mb->bank_mask = CLUSTER_BANK_MASK[cid];
    fence_ow();
    mb->go_gen = gen;
  }
  fence_ow();
  cluster_striped_copy(dst, src, bytes, st->n_banks, CLUSTER_BANK_MASK[0], logits,
                       g_reads, g_writes, g_host_rd, g_host_wr);
  volatile u64 *ad = aux_done();
  for (u32 cid = 1; cid <= 3; ++cid)
    while (ad[cid * 2] != gen) cpu_pause();
  fence_all();
  return true;
}

static void read_buffer(u64 src, void *out, u32 bytes) {
  if (!(src >> 63)) return g_host_rd.read_bytes(src, out, bytes);
  u64 dst = reinterpret_cast<u64>(out);
  if (bytes >= 32768 && dst >= SAMPLE_WS_BASE && dst + bytes <= PROG_CACHE_BASE && parallel_copy(dst, src, bytes, true)) return;
  cluster_striped_copy(dst, src, bytes, stats_blk()->n_banks, 0xFF, true, g_reads, g_writes, g_host_rd, g_host_wr);
}

static void write_token(u64 dst, u32 val) {
  if (!(dst >> 63)) return g_host_wr.write_u32(dst, val);
  auto dp = page_for(dst, stats_blk()->n_banks);
  *reinterpret_cast<volatile u32 *>(g_writes.addr_for(dp.bank, dp.offset + (dst & 4095), false)) = val;
  fence_ow();
}

static void load_logits_range(u64 src_addr, u32 dst_off, u32 count, bool is_f32, u32 face_stride) {
  auto *ws = sample_ws();
  float *dst = ws->logits + dst_off;
  if (face_stride) {
    u32 elem = is_f32 ? 4u : 2u;
    if (face_stride < 16u || face_stride > 256u) __builtin_trap();
    u32 batch = sizeof(ws->probs) / (face_stride * elem);
    for (u32 i = 0; i < count;) {
      u32 take = min_v(count - i, batch * 16u), faces = (take + 15u) / 16u;
      read_buffer(src_addr + static_cast<u64>(i / 16u) * face_stride * elem, ws->probs, faces * face_stride * elem);
      for (u32 j = 0; j < take; ++j) {
        u32 at = (j / 16u) * face_stride + j % 16u;
        float f = is_f32 ? reinterpret_cast<float *>(ws->probs)[at]
                         : x280_sample::bf16_to_f32(reinterpret_cast<u16 *>(ws->probs)[at]);
        dst[i + j] = (f != f) ? -__builtin_huge_valf() : f;
      }
      i += take;
    }
  } else if (!is_f32) {
    u16 *raw = reinterpret_cast<u16 *>(ws->probs);
    read_buffer(src_addr, raw, count * 2u);
    if (count < 4096u) rvv_bf16_to_f32_slice(raw, dst, 0, count);
    else run_helpers(2, count, raw, dst, [&](u32 end) { rvv_bf16_to_f32_slice(raw, dst, 0, end); });
  } else {
    read_buffer(src_addr, dst, count * 4u);
    if (count < 4096u) rvv_f32_nan_slice(dst, 0, count);
    else run_helpers(3, count, nullptr, dst, [&](u32 end) { rvv_f32_nan_slice(dst, 0, end); });
  }
}

static void exec_cpu_call(const CpuCallPkt &p, const u32 *payload) {
  auto *st = stats_blk();
  u64 t0 = rd_mtime();
  if (p.op_id == CPU_OP_SAMPLE) {
    if (p.arg_bytes != sizeof(SampleArgs)) __builtin_trap();
    SampleArgs sa = *reinterpret_cast<const SampleArgs *>(payload);
    auto *ws = sample_ws();
    u32 n = sa.vocab_size = min_v(sa.vocab_size, X280_MAX_VOCAB);
    bool is_f32 = (sa.mode & SAMPLE_F32) != 0u;
    u32 face_stride = (sa.mode >> 8) & 0x1FFu;
    u64 t_rd0 = rd_mtime();
    if (sa.logits_addr1 && sa.split_vocab && sa.split_vocab < n) {
      load_logits_range(sa.logits_addr, 0, sa.split_vocab, is_f32, face_stride);
      load_logits_range(sa.logits_addr1, sa.split_vocab, n - sa.split_vocab, is_f32, face_stride);
    } else {
      load_logits_range(sa.logits_addr, 0, n, is_f32, face_stride);
    }

    if (sa.history_addr && sa.history_len && (sa.rep_penalty != 1 || sa.pres_penalty != 0 || sa.freq_penalty != 0)) {
      sa.history_len = min_v(sa.history_len, 65536u);
      read_buffer(sa.history_addr, ws->hist_tmp, sa.history_len * 4);
      x280_sample::apply_penalties(sa, ws);
    }
    if (sa.bias_addr && sa.bias_len) {
      struct BiasPair { u32 tok; float bias; };
      BiasPair bp[256];
      u32 rem = sa.bias_len; u64 baddr = sa.bias_addr;
      while (rem) {
        u32 take = min_v(rem, 256u);
        read_buffer(baddr, bp, take * sizeof(BiasPair));
        for (u32 i = 0; i < take; i++) {
          if (bp[i].tok < n) {
            float b = bp[i].bias;
            ws->logits[bp[i].tok] = (b == __builtin_huge_valf() || b == -__builtin_huge_valf()) ? b : ws->logits[bp[i].tok] + b;
          }
        }
        baddr += static_cast<u64>(take) * sizeof(BiasPair);
        rem -= take;
      }
    }

    u64 t_rd1 = rd_mtime();
    u32 tok = x280_sample::run_sample(sa, ws, parallel_argmax_harts, parallel_exp_harts);
    u64 t_cmp1 = rd_mtime();
    st->sample_read_ticks = st->sample_read_ticks + (t_rd1 - t_rd0);
    st->sample_compute_ticks = st->sample_compute_ticks + (t_cmp1 - t_rd1);
    st->last_sample_tok = tok;
    u64 out_addr = join_addr(p.res_lo, p.res_hi);
    if (out_addr) write_token(out_addr, tok);
  }
  u64 t1 = rd_mtime();
  st->cpu_call_count = st->cpu_call_count + 1u;
  st->cpu_call_ticks = st->cpu_call_ticks + (t1 - t0);
  prof_record(st->cpu_call_count, PKT_CPU_CALL, t0, t1, p.op_id, st->last_sample_tok);
}

struct TileWindow {
  u32 tlb, cur_coord;
  bool valid;
  void init(u32 idx) { tlb = idx; cur_coord = 0; valid = false; }
  u64 ptr(u32 coord, u32 l1_off, bool cached) {
    if (!valid || cur_coord != coord) {
      cfg_tlb_2m(tlb, coord & 63u, (coord >> 6) & 63u, coord & 63u, (coord >> 6) & 63u, 0, 0);
      cur_coord = coord; valid = true;
    }
    return (cached ? WIN_2M_MEM : WIN_2M_SYS) + static_cast<u64>(tlb) * WINDOW_BYTES + l1_off;
  }
};
static TileWindow g_tile_src, g_tile_dst;

static u64 copy_pointer(u64 addr, bool read, u32 &chunk) {
  if (addr >> 63) {
    auto dp = page_for(addr, stats_blk()->n_banks);
    u32 within = addr & 4095u;
    chunk = min_v(chunk, 4096u - within);
    return (read ? g_reads : g_writes).addr_for(dp.bank, dp.offset + within, read);
  }
  if (addr >> 62) {
    chunk = min_v(chunk, 4096u);
    return (read ? g_tile_src : g_tile_dst).ptr((addr >> 32) & 0xFFF, static_cast<u32>(addr), read);
  }
  chunk = min_v<u64>(chunk, HOST_BYTES - (addr & (HOST_BYTES - 1)));
  return read ? g_host_rd.mem_ptr(addr) : g_host_wr.sys_ptr(addr);
}

static void exec_copy(const CopyPkt &p) {
  auto *st = stats_blk();
  u64 t0 = rd_mtime(), src = join_addr(p.src_lo, p.src_hi), dst = join_addr(p.dst_lo, p.dst_hi);
  bool from_dram = src >> 63, to_dram = dst >> 63;
  bool parallel = p.bytes >= 16384 && !is_tile(p.src_hi) && !is_tile(p.dst_hi) && (from_dram || to_dram)
               && !((src | dst) & 63) && (!from_dram || !to_dram || !((src ^ dst) & 4095))
               && parallel_copy(dst, src, p.bytes, false);
  if (!parallel) {
    for (u32 rem = p.bytes; rem;) {
      u32 n = min_v(rem, 65536u);
      u64 sp = copy_pointer(src, true, n);
      u64 dp = copy_pointer(dst, false, n);
      copy_cached(dp, sp, n);
      src += n; dst += n; rem -= n;
    }
    fence_ow();
  }
  u64 t1 = rd_mtime();
  st->dma_copy_count = st->dma_copy_count + 1;
  st->dma_bytes_total = st->dma_bytes_total + p.bytes;
  st->dma_ticks_total = st->dma_ticks_total + (t1 - t0);
  prof_record(st->dma_copy_count, PKT_COPY, t0, t1, p.bytes, from_dram | (to_dram << 1) | (parallel << 2));
}

struct LinkPend { u32 coord, seq; };
static LinkPend g_link_pend[8];
static u32 g_link_n = 0, g_link_seq = 0;

static void drain_links() {
  for (u32 i = 0; i < g_link_n; i++) {
    u64 p = g_tile_dst.ptr(g_link_pend[i].coord, LINK_DONE, false);
    while (*reinterpret_cast<volatile u32 *>(p) != g_link_pend[i].seq) cpu_pause();
  }
  g_link_n = 0;
}

static void exec_link(const LinkPkt &p) {
  if (p.bytes) {
    u32 coord = p.coord & 0xFFFu;
    if (g_link_n == 8u) drain_links();
    for (u32 i = 0; i < g_link_n; i++) if (g_link_pend[i].coord == coord) { drain_links(); break; }
    volatile u32 *desc = reinterpret_cast<volatile u32 *>(g_tile_dst.ptr(coord, LINK_DESC, false));
    desc[0] = p.flags | ((g_link_n & 1u) ? LINK_NOC0 : 0u);
    desc[1] = p.addr_lo; desc[2] = p.addr_hi; desc[3] = p.bytes;
    fence_ow();
    *reinterpret_cast<volatile u32 *>(g_tile_dst.ptr(coord, LINK_REQ, false)) = ++g_link_seq;
    fence_ow();
    g_link_pend[g_link_n++] = {coord, g_link_seq};
  }
  if (!(p.flags & LINK_ASYNC)) drain_links();
}

static void exec_sync(const SyncPkt &p) {
  u64 addr = join_addr(p.addr_lo, p.addr_hi);
  switch (p.opcode) {
    case PKT_WAIT:
      while (before32(g_host_rd.read_u32_uncached(addr), p.value))
        for (int k = 0; k < 64; ++k) cpu_pause();
      fence_all();
      break;
    case PKT_SIGNAL: g_host_wr.write_u32(addr, p.value); break;
    case PKT_TIMESTAMP: g_host_wr.write_u64(addr, rd_mtime() * 27ULL); break;
    default: __builtin_trap();
  }
}

struct Workers {
  u32 seq, last_ep, last_cols;

  void drain() {
    if (!last_cols) return;
    auto *st = stats_blk();
    volatile u32 *cd = col_done();
    u64 tw0 = rd_mtime();
    for (u32 col = 0; col < last_cols; col++)
      while (cd[col * 4u] != last_ep) cpu_pause();
    fence_all();
    st->cp_wait_ticks = st->cp_wait_ticks + (rd_mtime() - tw0);
    st->cp_work_done = st->cp_work_done + last_cols;
    last_cols = 0;
  }

  void launch(const ExecPkt &ep, const u32 *payload) {
    auto *st = stats_blk();
    u64 t0 = rd_mtime(), id = join_addr(ep.id_lo, ep.id_hi);
    u64 code = g_pcache.lookup(id, [&](u64 dst_addr) {
      g_host_rd.read_bytes(join_addr(ep.prog_lo, ep.prog_hi), reinterpret_cast<void *>(dst_addr), ep.prog_bytes);
      st->cp_prog_count = st->cp_prog_count + 1u;
    });
    const auto *hdr = reinterpret_cast<const ProgramHdr *>(code);
    u32 parity = ++seq & 1u, flags = hdr->flags & (PROG_DMA_ONLY | PROG_READ_PORTS);
    u32 workers = st->n_workers;
    u32 active = (hdr->active && hdr->active < workers) ? hdr->active : workers;

    g_mcast.route(active);
    u64 tc0 = rd_mtime();
    u32 base = g_slots.place(id, flags, [&](u32 l1_dest) {
      g_mcast.bcast_bytes(l1_dest, reinterpret_cast<const void *>(code), (ep.prog_bytes + 63u) & ~63u);
    });
    if (flags & SLOT_NEW_CODE) {
      st->cp_code_gen = g_slots.generation;
      st->cp_code_ticks = st->cp_code_ticks + (rd_mtime() - tc0);
    }

    auto *stage = &g_slot_stage[parity];
    u32 args = ep.arg_bytes;
    for (u32 i = 0; i < (args + 3u) / 4u; i++) stage->args[i] = payload[i];
    for (u32 r = 0; r < 5u; r++) stage->pc[r] = base + hdr->entry[r];
    stage->ctrl = min_v(hdr->ctrl, CTRL_MAX);
    stage->flags = flags;
    stage->code_gen = g_slots.generation;
    stage->active = active;

    g_mcast.bcast_bytes(DISPATCH_SLOT0 + parity * DISPATCH_SLOT_BYTES, stage, (SLOT_ARGS + args + 63u) & ~63u);
    fence_ow();

    drain();

    u32 go_val = 0x80000000u | (seq << 1) | parity;
    g_mcast.bcast_u32(STEP_EPOCH, go_val);
    fence_ow();

    last_ep = go_val;
    last_cols = (active + GRID_ROWS - 1u) / GRID_ROWS;
    u64 t1 = rd_mtime();
    st->cp_exec_count = st->cp_exec_count + 1u;
    st->cp_launch_ticks = st->cp_launch_ticks + (t1 - t0);
    prof_record(seq, PKT_EXEC, t0, t1, active, flags);
  }
};

static void dispatch_loop() {
  auto *hdr = ctrl_hdr();
  auto *ring = cmd_ring();
  g_pcache.reset();
  g_slots.reset();
  g_mcast.active = 0;
  g_host_rd = {0, 1, 0, false};
  g_host_wr = {1, 0, 0, false};
  g_reads.init(C0_SRC0, 1, 5);
  g_writes.init(C0_DST0, 0, 5);
  g_tile_src.init(C0_TILE0);
  g_tile_dst.init(C0_TILE0 + 1);
  g_link_n = g_link_seq = 0;

  Workers workers{};
  fence_ow();
  hdr->ready = 1u;
  fence_ow();

  for (u32 retired = 0;;) {
    while (hdr->wptr == retired) cpu_pause();
    fence_all();
    u32 rseq = ++retired;
    const auto &ent = ring[rseq % QUEUE_DEPTH];
    u64 cmd_addr = join_addr(ent.lo, ent.hi);
    u32 bytes = ent.bytes;

    for (u32 off = 0; off < bytes;) {
      const u32 *buf; u32 n;
      if (cmd_addr >> 63) {
        buf = reinterpret_cast<const u32 *>(X280_DDR_BASE + (cmd_addr & 0xFFFFFFULL) + off);
        n = bytes - off;
      } else {
        n = min_v<u32>(bytes - off, CMD_STAGE_SIZE);
        g_host_rd.read_bytes(cmd_addr + off, reinterpret_cast<void *>(CMD_STAGE), n);
        buf = reinterpret_cast<const u32 *>(CMD_STAGE);
      }
      for (u32 at = 0; at < n;) {
        PacketView pv{buf + at / sizeof(u32)};
        u32 op = pv.opcode();
        u32 payload = op == PKT_EXEC ? pv.as<ExecPkt>().arg_bytes :
                      op == PKT_CPU_CALL ? pv.as<CpuCallPkt>().arg_bytes : 0;
        if (payload > CMD_STAGE_SIZE - PKT_BYTES) __builtin_trap();
        u32 sz = PKT_BYTES + ((payload + PKT_BYTES - 1) & ~(PKT_BYTES - 1));
        if (sz > n - at) {
          if (!at || sz > bytes - off) __builtin_trap();
          break;
        }
        if (g_link_n && op != PKT_LINK) drain_links();
        if (op == PKT_EXEC) workers.launch(pv.as<ExecPkt>(), pv.payload());
        else {
          workers.drain();
          switch (op) {
            case PKT_COPY: exec_copy(pv.as<CopyPkt>()); break;
            case PKT_LINK: exec_link(pv.as<LinkPkt>()); break;
            case PKT_CPU_CALL: exec_cpu_call(pv.as<CpuCallPkt>(), pv.payload()); break;
            default: exec_sync(pv.as<SyncPkt>()); break;
          }
        }
        at += sz; off += sz;
      }
    }
    workers.drain();
    if (g_link_n) drain_links();
    fence_all();
    hdr->rptr = rseq;
    fence_ow();
    g_host_wr.write_u32(hdr->timeline, rseq);
  }
}

static void c0_helper_loop(u64 hart) {
  auto *ws = sample_ws();
  u32 tlb0 = C0_HLP_TLB0 + static_cast<u32>(hart - 1u) * 16u;
  DramWindows dsrc, ddst;
  dsrc.init(tlb0, 1u, 5u);
  ddst.init(tlb0 + 8u, 0u, 5u);
  HostWindow hsrc{static_cast<u32>(hart * 2u), 1u, 0, false};
  HostWindow hdst{static_cast<u32>(hart * 2u + 1u), 0u, 0, false};

  u64 seen = 0;
  for (;;) {
    if (helper_try_copy(dsrc, ddst, hsrc, hdst)) continue;
    u64 g = g_helper.gen;
    if (g == seen) { cpu_pause(); continue; }
    seen = g;
    fence_all();
    u32 op = g_helper.op, n = g_helper.n;
    u32 slice = (n + 3u) / 4u, lo = hart * slice, hi = min_v(lo + slice, n);
    if (op == 1u) {
      float bv; u32 bi;
      rvv_argmax_slice(reinterpret_cast<const float *>(g_helper.arg0), lo, hi, bv, bi);
      ws->h_max[hart] = bv; ws->h_argmax[hart] = bi;
    } else if (op == 2u) {
      rvv_bf16_to_f32_slice(reinterpret_cast<const u16 *>(g_helper.arg0),
                            reinterpret_cast<float *>(g_helper.arg1), lo, hi);
    } else if (op == 3u) {
      rvv_f32_nan_slice(reinterpret_cast<float *>(g_helper.arg1), lo, hi);
    } else if (op == 4u) {
      double s, hs; u32 hn;
      x280_sample::exp_slice(reinterpret_cast<const float *>(g_helper.arg0),
                             reinterpret_cast<double *>(g_helper.arg1), lo, hi,
                             g_helper.f0, g_helper.f1, g_helper.f2, g_helper.flags != 0u, s, hs, hn);
      ws->h_sum[hart] = s; ws->h_hot_sum[hart] = hs; ws->h_hot_n[hart] = hn;
    }
    fence_ow();
    g_helper.done[hart] = g;
    fence_ow();
  }
}

static u32 measure_khz() {
  u64 t0 = rd_mtime(), c0 = rd_cycle(), n = 2000000ULL;
  __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b\n" : "+r"(n));
  u64 c1 = rd_cycle(), t1 = rd_mtime();
  return (t1 > t0) ? static_cast<u32>(((c1 - c0) * 50000ULL) / (t1 - t0)) : 0u;
}

// ============================================================================
// Aux Clusters 1..3 (8,9 / 8,5 / 8,7): Multi-Hart Striped Copy + OOB Profiler
// ============================================================================

[[gnu::noinline]] static void oob_sample_loop(OobCtrl *oc, volatile u32 *tiles, OobSample *ring, u64 hart, u32 cid) {
  u32 nt = min_v(oc->n_tiles, 140u);
  if (!nt) return;
  u32 nh = min_v(min_v(oc->n_harts < 1u ? 1u : oc->n_harts, 3u), nt);
  if (hart > nh) return;
  u32 mode = oc->mode, period = oc->period_ticks, hbit = 1u << hart;
  u32 meta = (mode & 0xFFu) | (static_cast<u32>(hart) << 8) | (cid << 12);

  __atomic_fetch_or(const_cast<u32 *>(&oc->active_mask), hbit, __ATOMIC_RELEASE);
  if (hart == 1u) oc->start_mtime = rd_mtime();

  u32 t_lo = (static_cast<u32>(hart - 1u) * nt) / nh, t_hi = (static_cast<u32>(hart) * nt) / nh;
  u32 idx = t_lo;
  u64 next_t = rd_mtime();

  while (oc->cmd == 1u) {
    if (period) {
      u64 now = rd_mtime();
      if (now < next_t) { cpu_pause(); continue; }
      next_t = now + period;
    }
    u32 desc = tiles[idx], wid = desc >> 16;
    u64 base = WIN_2M_SYS + static_cast<u64>(OOB_TLB_BASE + idx) * WINDOW_BYTES;
    volatile u32 *pc_reg = reinterpret_cast<volatile u32 *>(base + 0x113138ULL);

    u64 ts = rd_mtime();
    u32 p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0;
    u32 n0r = 0, n0w = 0, n1r = 0, n1w = 0, fc = 0, fa = 0, unp = 0, pck = 0, stl = 0, l1g = 0;

    if (mode != 3u) p0 = pc_reg[0];
    if (mode == 1u || mode == 2u) { p1 = pc_reg[1]; p2 = pc_reg[2]; p3 = pc_reg[3]; p4 = pc_reg[4]; }
    if (mode == 2u || mode == 3u) {
      volatile u32 *n0 = reinterpret_cast<volatile u32 *>(base + 0x120200ULL);
      volatile u32 *n1 = reinterpret_cast<volatile u32 *>(base + 0x130200ULL);
      volatile u32 *pm = reinterpret_cast<volatile u32 *>(base + 0x112100ULL);
      n0r = n0[0x0C / 4]; n0w = n0[0x24 / 4]; n1r = n1[0x0C / 4]; n1w = n1[0x20 / 4];
      fc = pm[0x20 / 4]; fa = pm[0x24 / 4];
      unp = pm[0x0C / 4]; pck = pm[0x14 / 4]; stl = pm[0x04 / 4]; l1g = pm[0x1C / 4];
    }

    u32 slot = __atomic_fetch_add(const_cast<u32 *>(&oc->head), 1u, __ATOMIC_RELAXED) & (OOB_RING_CAP - 1u);
    OobSample &s = ring[slot];
    s.mtime = ts; s.tile_id = wid; s.meta = meta;
    s.pc[0] = p0; s.pc[1] = p1; s.pc[2] = p2; s.pc[3] = p3; s.pc[4] = p4;
    s.noc0_rd_w = n0r; s.noc0_wr_w = n0w; s.noc1_rd_w = n1r; s.noc1_wr_w = n1w;
    s.fpu_cyc = fc; s.fpu_act = fa; s.sfpu_act = 0u;
    s.unpack_act = unp; s.pack_act = pck; s.stall_act = stl; s.l1_grant = l1g;
    if (++idx >= t_hi) idx = t_lo;
  }

  if (hart == 1u) oc->stop_mtime = rd_mtime();
  fence_ow();
  __atomic_fetch_and(const_cast<u32 *>(&oc->active_mask), ~hbit, __ATOMIC_RELEASE);
}

static void aux_helper_loop(u64 hart, u64 base_addr) {
  auto *mb = reinterpret_cast<AuxMailbox *>(base_addr + X280_AUX_MB_OFF);
  auto *oc = reinterpret_cast<OobCtrl *>(base_addr + OOB_CTRL_OFF);
  auto *tiles = reinterpret_cast<volatile u32 *>(base_addr + OOB_TILES_OFF);
  auto *snap = reinterpret_cast<volatile u32 *>(base_addr + OOB_SNAP_OFF);
  auto *ring = reinterpret_cast<OobSample *>(base_addr + OOB_RING_OFF);

  while (mb->ready == 0u) cpu_pause();
  fence_all();
  u32 cid = mb->cluster_id, lbank = mb->local_bank;
  u32 tlb0 = AUX_DMA_TLB0 + static_cast<u32>(hart) * 16u;
  DramWindows dsrc, ddst;
  dsrc.init(tlb0, 1u, lbank);
  ddst.init(tlb0 + 8u, 0u, lbank);
  HostWindow hsrc{static_cast<u32>(hart * 2u), 1u, 0, false};
  HostWindow hdst{static_cast<u32>(hart * 2u + 1u), 0u, 0, false};

  for (;;) {
    u32 cmd = oc->cmd;
    if (cmd == 0u) {
      if (!helper_try_copy(dsrc, ddst, hsrc, hdst)) cpu_pause();
      continue;
    }
    if (cmd == 2u || cmd == 3u) {
      if (hart == 1u) {
        u32 nt = min_v(oc->n_tiles, 140u), nm = oc->noc_mode;
        for (u32 i = 0; i < nt; i++) {
          if (cmd == 2u) {
            u32 desc = tiles[i];
            cfg_tlb_2m(OOB_TLB_BASE + i, desc & 63u, (desc >> 6) & 63u, desc & 63u, (desc >> 6) & 63u,
                       TENSIX_REG_WIN, nm == 2u ? (i & 1u) : (nm & 1u));
          } else {
            volatile u32 *pm = reinterpret_cast<volatile u32 *>(
              WIN_2M_SYS + static_cast<u64>(OOB_TLB_BASE + i) * WINDOW_BYTES + 0x112100ULL);
            snap[2u * i + 0u] = pm[0x20 / 4];
            snap[2u * i + 1u] = pm[0x24 / 4];
          }
        }
        if (cmd == 2u) oc->head = 0u;
        fence_ow();
        oc->cmd = 0u;
        fence_ow();
      } else cpu_pause();
      continue;
    }
    if (cmd == 1u) oob_sample_loop(oc, tiles, ring, hart, cid);
    else cpu_pause();
  }
}

static inline void enable_l2pf(u64 hart) {
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL + 0ULL) = 0x15811u;
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL + 4ULL) = 0x38C84Eu;
}

}  // namespace

extern "C" void x280_main(u64 hart, u64) {
  enable_l2pf(hart);
  auto *hdr = ctrl_hdr();
  auto *st = stats_blk();
  if (hart == 0u) {
    u32 nw = st->n_workers, nb = st->n_banks, pe = st->prof_enable, am = st->aux_mask;
    volatile u64 *p = reinterpret_cast<volatile u64 *>(CTRL_BASE);
    for (u64 i = 0; i < 0x2000ULL / 8ULL; i++) p[i] = 0ULL;
    g_copy.active = 0; g_copy.helpers = 0;
    g_helper.gen = 0; for (int h = 0; h < 4; h++) g_helper.done[h] = 0;
    st->n_workers = nw ? nw : 140u;
    st->n_banks = (nb == 7u || nb == 8u) ? nb : 8u;
    st->prof_enable = pe;
    st->aux_mask = am;
    st->khz = measure_khz();
    init_aux_windows();
    fence_ow();
    dispatch_loop();
  } else {
    while (!hdr->ready) cpu_pause();
    fence_all();
    c0_helper_loop(hart);
  }
}

extern "C" void aux_main(u64 hart, u64 base_addr) {
  enable_l2pf(hart);
  if (hart != 0u) aux_helper_loop(hart, base_addr);

  auto *mb = reinterpret_cast<AuxMailbox *>(base_addr + X280_AUX_MB_OFF);
  u32 cid = mb->cluster_id, lbank = mb->local_bank;
  u32 banks = (mb->n_banks == 7u || mb->n_banks == 8u) ? mb->n_banks : 8u;

  DramWindows dsrc, ddst;
  dsrc.init(AUX_DMA_TLB0, 1u, lbank);
  ddst.init(AUX_DMA_TLB0 + 8u, 0u, lbank);
  HostWindow hsrc{0, 1u, 0, false}, hdst{1, 0u, 0, false};

  // Fixed 6 MiB window to C0's X280_DDR_BASE (shared by all 4 harts on this cluster).
  for (u32 i = 0; i < 3; ++i) cfg_tlb_2m(AUX_C0_TLB0 + i, 8, 3, 8, 3, X280_DDR_BASE + i * WINDOW_BYTES, 0);
  auto *c0_done = reinterpret_cast<volatile u64 *>(AUX_C0_BASE + X280_AUX_DONE_OFF + cid * 16);

  g_copy.active = 0; g_copy.helpers = 0;
  mb->go_gen = 0ULL;
  fence_ow();
  mb->ready = 1u;
  fence_ow();

  for (u64 seen = 0ULL;;) {
    u64 g = mb->go_gen;
    if (g == seen) { cpu_pause(); continue; }
    seen = g;
    fence_all();
    bool logits = mb->op == 2u;
    cluster_striped_copy(mb->dst + (logits ? AUX_C0_BASE : 0ULL), mb->src, mb->bytes, banks, mb->bank_mask,
                         logits, dsrc, ddst, hsrc, hdst);
    *c0_done = g;
    fence_ow();
  }
}

// Offsets hardcoded in _start/_trap assembly below.
static_assert(offsetof(AuxMailbox, cluster_id) == 4 && offsetof(AuxMailbox, trap_cause) == 0x3C &&
              offsetof(StatsBlock, trap_cause) == 96 && offsetof(StatsBlock, trap_epc) == 128 &&
              offsetof(StatsBlock, trap_tval) == 160);

__asm__(
  ".section .entry, \"ax\"\n"
  ".global _start\n"
  "_start:\n"
  "  la t0, _trap\n"
  "  csrw mtvec, t0\n"
  "  csrw 0x7c1, zero\n"
  "  li t0, (1 << 9) | (1 << 13)\n"
  "  csrs mstatus, t0\n"
  "  la a1, _start\n"
  "  csrr a0, mhartid\n"
  "  li t0, 0x10004\n"              // AuxMailbox::cluster_id (0 on C0, 1..3 on Aux)
  "  add t0, a1, t0\n"
  "  lw t1, 0(t0)\n"
  "  bnez t1, 1f\n"
  "  li t0, 0x80000\n"              // C0: 4 x 64 KiB stacks in [base+0x40000, base+0x80000)
  "  add sp, a1, t0\n"
  "  slli t0, a0, 16\n"
  "  sub sp, sp, t0\n"
  "  call x280_main\n"
  "  j 2f\n"
  "1:\n"
  "  li t0, 0x30000\n"              // Aux: 4 x 16 KiB stacks in [base+0x20000, base+0x30000)
  "  add sp, a1, t0\n"
  "  slli t0, a0, 14\n"
  "  sub sp, sp, t0\n"
  "  call aux_main\n"
  "2: j 2b\n"
  ".balign 4\n"
  "_trap:\n"
  "  la t0, _start\n"
  "  li t1, 0x10004\n"
  "  add t1, t0, t1\n"
  "  lw t1, 0(t1)\n"
  "  bnez t1, 3f\n"
  "  csrr t1, mhartid\n"
  "  slli t1, t1, 3\n"
  "  li t2, 0x81800\n"              // X280_STATS_OFF
  "  add t0, t0, t2\n"
  "  add t0, t0, t1\n"
  "  csrr t2, mcause\n sd t2, 96(t0)\n"
  "  csrr t2, mepc\n   sd t2, 128(t0)\n"
  "  csrr t2, mtval\n  sd t2, 160(t0)\n"
  "  fence ow, ow\n"
  "  j 4f\n"
  "3:\n"
  "  li t1, 0x1003C\n"              // AuxMailbox::trap_cause
  "  add t0, t0, t1\n"
  "  csrr t2, mcause\n"
  "  ori t2, t2, 0x100\n"
  "  sw t2, 0(t0)\n"
  "  fence ow, ow\n"
  "4: j 4b\n"

  // 56-byte RNMI hot-reload trampoline placed in L2CPU peripheral scratch (0x2001_0100).
  ".section .rnmi, \"ax\"\n"
  ".global _rnmi\n"
  "_rnmi:\n"
  "  csrw mie, zero\n"
  "  lui a0, 0x20010\n"
  "  csrr a1, mhartid\n"
  "  add a2, a0, a1\n"
  "  li a3, 1\n"
  "  sb a3, 0x13c(a2)\n"
  "1: lw a3, 0x414(a0)\n"
  "  bnez a3, 1b\n"
  "  sb zero, 0x13c(a2)\n"
  "  fence.i\n"
  "  slli a1, a1, 3\n"
  "  add a0, a0, a1\n"
  "  ld a0, 0(a0)\n"
  "  csrw 0x351, a0\n"
  "  li a1, 0x1800\n"
  "  csrw 0x353, a1\n"
  "  .word 0x70200073\n"            // mnret -> PC=mnepc, NMIE=1
);