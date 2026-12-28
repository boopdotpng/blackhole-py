// Aux L2CPU cluster firmware for Clusters 1 (8,9 / Bank 6), 2 (8,5 / Bank 7), and 3 (8,7 / Bank 7).
// Runs position-independently at cluster-local GDDR6 base (C1/C2: 0x4001_2E00_0000, C3: 0x4001_2E40_0000).
// Recruited by Cluster 0 (8,3) for 4-cluster parallel DRAM/Host PKT_COPY and parallel logits read!
#include "abi.hpp"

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

inline constexpr u64 OOB_CTRL_OFF   = 0x010100ULL;
inline constexpr u64 OOB_TILES_OFF  = 0x010200ULL; // up to 140 u32: (worker_id << 16) | (y << 6) | x
inline constexpr u64 OOB_SNAP_OFF   = 0x010800ULL; // up to 140 x {fpu_cyc, pm_out_h} idle snapshot (1120 B)
inline constexpr u64 OOB_RING_OFF   = 0x100000ULL; // 1.25 MiB = 16,384 x 80B samples in local coherent DDR/L3!
inline constexpr u32 OOB_RING_CAP   = 16384u;
inline constexpr u32 OOB_TLB_BASE   = 40u;         // 2M TLBs 40..179 -> Tensix tile 0xFFA0_0000 (100% read-only!)
inline constexpr u64 TENSIX_REG_WIN = 0xFFA00000ULL;

static inline u64 rd_mtime() { return *reinterpret_cast<volatile u64 *>(CLINT_MTIME); }

inline constexpr u32 PCIE_X = 19u, PCIE_Y = 24u;
inline constexpr u16 dram_ports[DRAM_BANKS][3] = {
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1},
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552},
};

static inline void fence_all() { __asm__ volatile("fence iorw, iorw" ::: "memory"); }
static inline void fence_ow()  { __asm__ volatile("fence ow, ow" ::: "memory"); }
static inline void cpu_pause() { __asm__ volatile(".word 0x0100000f" ::: "memory"); }
template <typename T> static inline T min_v(T a, T b) { return a < b ? a : b; }

static inline void flush_l3_range(u64 phys_addr, u64 bytes) {
  u64 a = phys_addr & ~63ULL, end = (phys_addr + bytes + 63ULL) & ~63ULL;
  volatile u64 *fl = reinterpret_cast<volatile u64 *>(CCACHE_FLUSH64);
  fence_ow();
  for (; a < end; a += 64ULL) *fl = a;
  fence_all();
}

static inline void cfg_tlb_2m(u32 idx, u32 xs, u32 ys, u32 xe, u32 ye, u64 addr, u32 noc, u32 ordering = 2u) {
  volatile u32 *cfg = reinterpret_cast<volatile u32 *>(TLB_2M_CFG + static_cast<u64>(idx) * 16ULL);
  u64 loff = (addr >> 21) & ((1ULL << 43) - 1ULL);
  u32 prop_lo = (xe & 63u) | ((ye & 63u) << 6) | ((xs & 63u) << 12) | ((ys & 63u) << 18)
              | ((ordering & 3u) << 25) | (1u << 28) | ((noc & 1u) << 31);
  fence_all();
  cfg[0] = static_cast<u32>(loff); cfg[1] = static_cast<u32>(loff >> 32); cfg[2] = prop_lo; cfg[3] = 0u;
  fence_all();
}

static inline void cfg_tlb_128g(u32 idx, u32 x, u32 y, u64 addr, u32 noc) {
  volatile u32 *cfg = reinterpret_cast<volatile u32 *>(TLB_128G_CFG + static_cast<u64>(idx) * 12ULL);
  u32 loff = static_cast<u32>((addr >> 37) & ((1ULL << 27) - 1ULL));
  u32 prop_lo = (x & 63u) | ((y & 63u) << 6) | ((x & 63u) << 12) | ((y & 63u) << 18)
              | (2u << 25) | ((noc & 1u) << 31);
  fence_all();
  cfg[0] = loff; cfg[1] = prop_lo; cfg[2] = 0u;
  fence_all();
}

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

static inline void copy_bytes(void *dst, const void *src, u64 bytes) {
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

// Aux mailbox at cluster_base + 0x10000 (64 KiB above aux code)
struct AuxMailbox {
  volatile u32 ready;       // +0x00: 1 once booted
  volatile u32 cluster_id;  // +0x04: 1, 2, or 3 (seeded by host)
  volatile u32 local_bank;  // +0x08: 6 for C1, 7 for C2/C3 (seeded by host)
  volatile u32 n_banks;     // +0x0C: 7 or 8 (seeded by host)
  volatile u64 go_gen;      // +0x10: bumped by Cluster 0 to start job
  volatile u64 done_gen;    // +0x18: written by Aux Hart 0 on completion
  volatile u32 op;          // +0x20: 1 = striped PKT_COPY, 2 = DRAM->C0 L3 read
  volatile u32 bytes;       // +0x24
  volatile u32 dlo, dhi;    // +0x28, +0x2C (for op=2: 64-bit C0 target addr!)
  volatile u32 slo, shi;    // +0x30, +0x34
  volatile u32 bank_mask;   // +0x38: bitmask of banks owned by this cluster (for op=1/2)
  volatile u32 trap_cause;  // +0x3C: non-zero if a trap occurred
};

struct DramWin {
  u32 base_tlb, local_bank, noc;
  u32 chunk[8];
  bool valid[8];
  void init(u32 tlb0, u32 lbank, u32 n) {
    base_tlb = tlb0; local_bank = lbank; noc = n;
    for (int i = 0; i < 8; i++) { valid[i] = false; chunk[i] = 0; }
  }
  u64 addr(u32 bank, u32 off, bool cached) {
    if (bank == local_bank) return (cached ? LOCAL_DDR_MEM : LOCAL_DDR_SYS) + static_cast<u64>(off);
    u32 ch = off >> 21;
    if (!valid[bank] || chunk[bank] != ch) {
      u32 coord = dram_ports[bank][noc];
      cfg_tlb_2m(base_tlb + bank, coord & 63u, (coord >> 6) & 63u, coord & 63u, (coord >> 6) & 63u,
                 static_cast<u64>(ch) << 21, noc);
      chunk[bank] = ch; valid[bank] = true;
    }
    return (cached ? WIN_2M_MEM : WIN_2M_SYS) + static_cast<u64>(base_tlb + bank) * 0x200000ULL + (off & 0x1FFFFFULL);
  }
};

struct OobCtrl {
  volatile u32 cmd;          // +0x00: 0=stop/idle, 1=sample, 2=program TLBs (auto-clears to 0)
  volatile u32 mode;         // +0x04: 1=5xPC, 2=full(5xPC+NIU+PMC), 3=NIU+PMC(7w), 4=1xPC(BRISC)
  volatile u32 n_tiles;      // +0x08: 1..140 tiles assigned to this cluster
  volatile u32 n_harts;      // +0x0C: 1..3 harts (Harts 1..n_harts)
  volatile u32 period_ticks; // +0x10: min 50 MHz mtime ticks per sample per hart (0=max rate)
  volatile u32 noc_mode;     // +0x14: 0=NoC0, 1=NoC1, 2=alternating (tile_idx & 1)
  volatile u32 head;         // +0x18: atomic monotonic sample counter
  volatile u32 active_mask;  // +0x1C: bitmask of running harts (bits 1..3)
  volatile u64 start_mtime;  // +0x20
  volatile u64 stop_mtime;   // +0x28
};

struct OobSample {
  u64 mtime;         // +0x00: 50 MHz CLINT mtime (20 ns/tick)
  u32 tile_id;       // +0x08: logical worker core_id (0..139)
  u32 meta;          // +0x0C: mode | (hart << 8) | (cid << 12)
  u32 pc[5];         // +0x10..+0x23: [BRISC, NCRISC, TRISC0, TRISC1, TRISC2] from 0xFFB13138..3148
  u32 noc0_rd_w;     // +0x24: NIU0_MST_RD_DATA_WORD_RECEIVED (0xFFB2020C)
  u32 noc0_wr_w;     // +0x28: NIU0_MST_POSTED_WR_DATA_WORD_SENT (0xFFB20224)
  u32 noc1_rd_w;     // +0x2C: NIU1_MST_RD_DATA_WORD_RECEIVED (0xFFB3020C)
  u32 noc1_wr_w;     // +0x30: NIU1_MST_NONPOSTED_WR_DATA_WORD_SENT (0xFFB30220)
  u32 fpu_cyc;       // +0x34: PERF_CNT_OUT_L_FPU (0xFFB12120)
  u32 fpu_act;       // +0x38: PERF_CNT_OUT_H_FPU sel=0 (0xFFB12124, FPU active)
  u32 sfpu_act;      // +0x3C: PERF_CNT_OUT_H_FPU sel=1 (0xFFB12124, SFPU active)
  u32 unpack_act;    // +0x40: PERF_CNT_OUT_H_TDMA_UNPACK sel=7 (0xFFB1210C, UNPACK0_BUSY)
  u32 pack_act;      // +0x44: PERF_CNT_OUT_H_TDMA_PACK sel=18 (0xFFB12114, PACKER_BUSY)
  u32 stall_act;     // +0x48: PERF_CNT_OUT_H_INSTRN_THREAD sel=283 (0xFFB12104, ANY_THREAD_STALL)
  u32 l1_grant;      // +0x4C: PERF_CNT_OUT_H_DBG_L1 sel=256 (0xFFB1211C, L1_0_UNPACKER_0_GRANT)
};
static_assert(sizeof(OobSample) == 80);

static void oob_profiler_loop(u64 hart, u64 base_addr) {
  auto *mb = reinterpret_cast<AuxMailbox *>(base_addr + 0x10000ULL);
  auto *oc = reinterpret_cast<OobCtrl *>(base_addr + OOB_CTRL_OFF);
  auto *tiles = reinterpret_cast<volatile u32 *>(base_addr + OOB_TILES_OFF);
  auto *snap = reinterpret_cast<volatile u32 *>(base_addr + OOB_SNAP_OFF);
  auto *ring = reinterpret_cast<OobSample *>(base_addr + OOB_RING_OFF);

  while (mb->ready == 0u) cpu_pause();
  fence_all();
  u32 cid = mb->cluster_id;
  u32 hbit = 1u << hart;

  for (;;) {
    u32 cmd = oc->cmd;
    if (cmd == 0u) { cpu_pause(); continue; }
    if (cmd == 2u) {
      if (hart == 1u) {
        u32 nt = min_v(oc->n_tiles, 140u);
        u32 nm = oc->noc_mode;
        for (u32 i = 0; i < nt; i++) {
          u32 desc = tiles[i];
          u32 x = desc & 63u, y = (desc >> 6) & 63u;
          u32 noc = (nm == 2u) ? (i & 1u) : (nm & 1u);
          cfg_tlb_2m(OOB_TLB_BASE + i, x, y, x, y, TENSIX_REG_WIN, noc, /*ordering=*/2u);
        }
        oc->head = 0u;
        fence_ow();
        oc->cmd = 0u;
        fence_ow();
      } else {
        cpu_pause();
      }
      continue;
    }
    if (cmd == 3u) {
      // Idle read-only snapshot of FPU_CYCLES (0x120) and FPU/SFPU OUT_H (0x124) across assigned tiles
      if (hart == 1u) {
        u32 nt = min_v(oc->n_tiles, 140u);
        for (u32 i = 0; i < nt; i++) {
          u64 base = WIN_2M_SYS + static_cast<u64>(OOB_TLB_BASE + i) * 0x200000ULL;
          volatile u32 *pm = reinterpret_cast<volatile u32 *>(base + 0x112100ULL);
          snap[2u * i + 0u] = pm[0x20 / 4];
          snap[2u * i + 1u] = pm[0x24 / 4];
        }
        fence_ow();
        oc->cmd = 0u;
        fence_ow();
      } else {
        cpu_pause();
      }
      continue;
    }
    if (cmd != 1u) { cpu_pause(); continue; }

    u32 nt = min_v(oc->n_tiles, 140u);
    if (!nt) { cpu_pause(); continue; }
    u32 nh = min_v(min_v(oc->n_harts < 1u ? 1u : oc->n_harts, 3u), nt);
    if (hart > nh) { cpu_pause(); continue; }
    u32 mode = oc->mode;
    u32 period = oc->period_ticks;
    u32 meta = (mode & 0xFFu) | (static_cast<u32>(hart) << 8) | (cid << 12);

    __atomic_fetch_or(const_cast<u32 *>(&oc->active_mask), hbit, __ATOMIC_RELEASE);
    if (hart == 1u) oc->start_mtime = rd_mtime();

    u32 t_lo = (static_cast<u32>(hart - 1u) * nt) / nh;
    u32 t_hi = (static_cast<u32>(hart) * nt) / nh;
    u32 idx = t_lo;
    u64 next_t = rd_mtime();

    while (oc->cmd == 1u) {
      if (period) {
        u64 now = rd_mtime();
        if (now < next_t) { cpu_pause(); continue; }
        next_t = now + period;
      }
      u32 desc = tiles[idx];
      u32 wid = desc >> 16;
      u64 base = WIN_2M_SYS + static_cast<u64>(OOB_TLB_BASE + idx) * 0x200000ULL;
      volatile u32 *pc_reg = reinterpret_cast<volatile u32 *>(base + 0x113138ULL);

      u64 ts = rd_mtime();
      u32 p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0;
      u32 n0r = 0, n0w = 0, n1r = 0, n1w = 0;
      u32 fc = 0, fa = 0, unp = 0, pck = 0, stl = 0, l1g = 0;

      if (mode == 1u) {
        // Fast 5-RISC live PC snapshot (100% read-only, 0 writes!)
        p0 = pc_reg[0]; p1 = pc_reg[1]; p2 = pc_reg[2]; p3 = pc_reg[3]; p4 = pc_reg[4];
      } else if (mode == 2u) {
        // Full out-of-band telemetry (100% read-only, 0 writes!): 5x PCs + NoC0/1 BW + FPU/UNPACK/PACK/STALL/L1
        p0 = pc_reg[0]; p1 = pc_reg[1]; p2 = pc_reg[2]; p3 = pc_reg[3]; p4 = pc_reg[4];
        volatile u32 *n0 = reinterpret_cast<volatile u32 *>(base + 0x120200ULL);
        volatile u32 *n1 = reinterpret_cast<volatile u32 *>(base + 0x130200ULL);
        volatile u32 *pm = reinterpret_cast<volatile u32 *>(base + 0x112100ULL);
        n0r = n0[0x0C / 4]; n0w = n0[0x24 / 4];
        n1r = n1[0x0C / 4]; n1w = n1[0x20 / 4];
        fc = pm[0x20 / 4]; fa = pm[0x24 / 4];
        unp = pm[0x0C / 4]; pck = pm[0x14 / 4]; stl = pm[0x04 / 4]; l1g = pm[0x1C / 4];
      } else if (mode == 3u) {
        // NIU + Live PMC only (100% read-only, zero PC reads)
        volatile u32 *n0 = reinterpret_cast<volatile u32 *>(base + 0x120200ULL);
        volatile u32 *n1 = reinterpret_cast<volatile u32 *>(base + 0x130200ULL);
        volatile u32 *pm = reinterpret_cast<volatile u32 *>(base + 0x112100ULL);
        n0r = n0[0x0C / 4]; n0w = n0[0x24 / 4];
        n1r = n1[0x0C / 4]; n1w = n1[0x20 / 4];
        fc = pm[0x20 / 4]; fa = pm[0x24 / 4];
        unp = pm[0x0C / 4]; pck = pm[0x14 / 4]; stl = pm[0x04 / 4]; l1g = pm[0x1C / 4];
      } else {
        // Ultra-light 1-word BRISC PC sample
        p0 = pc_reg[0];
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
}

}  // namespace

extern "C" void aux_main(u64 hart, u64 base_addr) {
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL + 0ULL) = 0x15811u;
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL + 4ULL) = 0x38C84Eu;
  if (hart != 0u) {
    oob_profiler_loop(hart, base_addr);
  }

  auto *mb = reinterpret_cast<AuxMailbox *>(base_addr + 0x10000ULL);
  u32 cid = mb->cluster_id;
  u32 lbank = mb->local_bank;
  u32 banks = (mb->n_banks == 7u || mb->n_banks == 8u) ? mb->n_banks : 8u;

  DramWin dsrc, ddst;
  dsrc.init(16u, lbank, 1u);
  ddst.init(24u, lbank, cid & 1u);

  // 2M TLB 32..34 -> Cluster 0 (8,3) DDR/L3 (0x4001_2E00_0000, 6 MiB span!) via NoC 0 posted writes.
  // Cluster 0 NEVER issues NoC reads to Aux clusters — we push completion directly to C0's local L3 (aux_done)!
  cfg_tlb_2m(32u, 8u, 3u, 8u, 3u, 0x40012E000000ULL, 0u);
  cfg_tlb_2m(33u, 8u, 3u, 8u, 3u, 0x40012E200000ULL, 0u);
  cfg_tlb_2m(34u, 8u, 3u, 8u, 3u, 0x40012E400000ULL, 0u);
  volatile u64 *c0_done = reinterpret_cast<volatile u64 *>(
    WIN_2M_SYS + 32ULL * 0x200000ULL + X280_CTRL_OFF + 0x0C00ULL + static_cast<u64>(cid) * 16ULL);

  u64 host_hi = ~0ULL;
  auto host_ptr = [&](u64 ha, bool cached) -> u64 {
    u64 hi = ha >> 37;
    if (hi != host_hi) {
      cfg_tlb_128g(0u, PCIE_X, PCIE_Y, ha, 0u); // NoC 0 for PCIe, disjoint from NoC 1 DRAM reads!
      host_hi = hi;
    }
    return (cached ? WIN_128G_MEM : WIN_128G_SYS) + (ha & ((1ULL << 37) - 1ULL));
  };

  mb->go_gen = 0ULL;
  mb->done_gen = 0ULL;
  fence_ow();
  mb->ready = 1u;
  fence_ow();

  u64 seen = 0ULL;
  for (;;) {
    u64 g = mb->go_gen;
    if (g == seen) { cpu_pause(); continue; }
    seen = g;
    fence_all();

    u32 op = mb->op, bytes = mb->bytes, bmask = mb->bank_mask;
    u32 dlo = mb->dlo, dhi = mb->dhi, slo = mb->slo, shi = mb->shi;

    if (op == 1u) {
      // Parallel striped PKT_COPY: process only pages whose bank is in bmask (or page % 4 == cid if neither is DRAM)
      bool dst_dram = (dhi >> 31) != 0, src_dram = (shi >> 31) != 0;
      u32 rem = bytes, p_idx = 0u;
      while (rem) {
        u32 within = src_dram ? (slo & 4095u) : (dst_dram ? (dlo & 4095u) : 0u);
        u32 n = min_v(rem, 4096u - within);
        u32 s_page = (slo >> 12) | ((shi & 0xFFu) << 20);
        u32 d_page = (dlo >> 12) | ((dhi & 0xFFu) << 20);
        DramPage sdp = src_dram ? dram_page(s_page, banks) : DramPage{0, 0};
        DramPage ddp = dst_dram ? dram_page(d_page, banks) : DramPage{0, 0};
        bool mine = src_dram ? ((bmask >> sdp.bank) & 1u)
                  : (dst_dram ? ((bmask >> ddp.bank) & 1u) : ((p_idx & 3u) == cid));
        if (mine) {
          u64 sp = src_dram ? dsrc.addr(sdp.bank, sdp.offset + (slo & 4095u), true)
                            : host_ptr((static_cast<u64>(shi) << 32) | slo, true);
          u64 dp = dst_dram ? ddst.addr(ddp.bank, ddp.offset + (dlo & 4095u), false)
                            : host_ptr((static_cast<u64>(dhi) << 32) | dlo, false);
          flush_l3_range(sp, n);
          copy_bytes(reinterpret_cast<void *>(dp), reinterpret_cast<const void *>(sp), n);
          flush_l3_range(sp, n);
        }
        rem -= n; p_idx++;
        u32 os = slo; slo += n; if (slo < os) shi++;
        u32 od = dlo; dlo += n; if (dlo < od) dhi++;
      }
      fence_ow();
    } else if (op == 2u) {
      // Parallel DRAM logits read -> Cluster 0's coherent L3 (via TLB 32..34 pointing at 0x4001_2E00_0000!)
      u64 c0_dst = (static_cast<u64>(dhi) << 32) | dlo; // offset relative to 0x4001_2E00_0000 (< 6 MiB)
      u32 rem = bytes;
      while (rem) {
        u32 within = slo & 4095u;
        u32 n = min_v(rem, 4096u - within);
        u32 page = (slo >> 12) | ((shi & 0xFFu) << 20);
        auto dp = dram_page(page, banks);
        if ((bmask >> dp.bank) & 1u) {
          u64 sp = dsrc.addr(dp.bank, dp.offset + within, true);
          u32 tlb_i = 32u + static_cast<u32>(c0_dst >> 21);
          u64 dst_p = WIN_2M_SYS + static_cast<u64>(tlb_i) * 0x200000ULL + (c0_dst & 0x1FFFFFULL);
          flush_l3_range(sp, n);
          copy_bytes(reinterpret_cast<void *>(dst_p), reinterpret_cast<const void *>(sp), n);
          flush_l3_range(sp, n);
        }
        rem -= n;
        c0_dst += n;
        u32 os = slo; slo += n; if (slo < os) shi++;
      }
      fence_ow();
    }

    mb->done_gen = g;
    *c0_done = g;
    fence_ow();
  }
}

__asm__(
  ".section .text.start, \"ax\"\n"
  ".global _start\n"
  "_start:\n"
  "  la t0, _aux_trap\n"
  "  csrw mtvec, t0\n"
  "  csrw 0x7c1, zero\n"
  "  li t0, (1 << 9) | (1 << 13)\n"
  "  csrs mstatus, t0\n"
  "  la a1, _start\n"           // PC-relative base_addr under -mcmodel=medany!
  "  csrr a0, mhartid\n"
  "  li t0, 0x30000\n"          // stack top = base + 192 KiB
  "  add sp, a1, t0\n"
  "  slli t0, a0, 14\n"         // 16 KiB stack per hart
  "  sub sp, sp, t0\n"
  "  call aux_main\n"
  "1: j 1b\n"
  ".balign 4\n"
  "_aux_trap:\n"
  "  la t0, _start\n"
  "  li t1, 0x1003C\n"
  "  add t0, t0, t1\n"
  "  csrr t2, mcause\n"
  "  ori t2, t2, 0x100\n"
  "  sw t2, 0(t0)\n"
  "  fence ow, ow\n"
  "2: j 2b\n"
);
