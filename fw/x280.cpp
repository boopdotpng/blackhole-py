// Position-independent SiFive X280 firmware: C0 command dispatcher + Aux C1..C3 OOB profiler.
#include "abi.hpp"

namespace {

inline constexpr u64 CLINT_MTIME = 0x0200BFF8ULL, CCACHE_FLUSH64 = 0x02010200ULL, L2PF_BASE = 0x02030000ULL;
inline constexpr u64 TLB_2M_CFG = 0x2FF00000ULL, TLB_128G_CFG = 0x2FF00E00ULL;
inline constexpr u64 WIN_2M_SYS = 0x000430000000ULL, WIN_2M_MEM = 0x400430000000ULL;
inline constexpr u64 WIN_128G_SYS = 0x080430000000ULL, WIN_128G_MEM = 0x480430000000ULL;
inline constexpr u64 LOCAL_DDR_MEM = 0x400030000000ULL, LOCAL_DDR_SYS = 0x000030000000ULL, TENSIX_REG_WIN = 0xFFA00000ULL;
inline constexpr u32 PCIE_X = 19u, PCIE_Y = 24u;
inline constexpr u64 WINDOW_BYTES = 1ULL << 21, HOST_BYTES = 1ULL << 37;
inline constexpr u32 C0_MCAST_TLB0 = 16, C0_SRC0 = 20, C0_TILE0 = 36, OOB_TLB_BASE = 84;
inline constexpr u64 CTRL_BASE = X280_DDR_BASE + X280_CTRL_OFF;
inline constexpr u64 PROG_CACHE_BASE = X280_DDR_BASE + 0x600000ULL, PROG_CACHE_SIZE = 0x800000ULL;
inline constexpr u64 CMD_STAGE = PROG_CACHE_BASE + PROG_CACHE_SIZE;
static_assert(CMD_STAGE + CMD_STAGE_SIZE <= X280_DDR_BASE + 0x1000000);

static inline u64 rd_mtime() { return *reinterpret_cast<volatile u64 *>(CLINT_MTIME); }
static inline void fence_all() { __asm__ volatile("fence iorw, iorw" ::: "memory"); }
static inline void fence_ow()  { __asm__ volatile("fence ow, ow" ::: "memory"); }
static inline void cpu_pause() { __asm__ volatile(".word 0x0100000f" ::: "memory"); }
static inline bool before32(u32 a, u32 b) { return static_cast<s32>(a - b) < 0; }
template <typename T> static inline T min_v(T a, T b) { return a < b ? a : b; }
static inline u64 join_addr(u32 lo, u32 hi) { return (static_cast<u64>(hi) << 32) | lo; }
static inline DramPage page_for(u64 addr, u32 banks) { return dram_page((addr >> 12) & 0xFFFFFFFu, banks); }

static inline void flush_l3_range(u64 phys_addr, u64 bytes) {
  volatile u64 *fl = reinterpret_cast<volatile u64 *>(CCACHE_FLUSH64);
  for (u64 a = phys_addr & ~63ULL, end = (phys_addr + bytes + 63ULL) & ~63ULL; a < end; a += 64ULL) *fl = a;
  fence_all();
}

static inline void cfg_tlb_2m(u32 idx, u32 xs, u32 ys, u32 xe, u32 ye, u64 addr, u32 noc, bool mcast = false) {
  volatile u32 *cfg = reinterpret_cast<volatile u32 *>(TLB_2M_CFG + static_cast<u64>(idx) * 16ULL);
  u64 loff = (addr >> 21) & ((1ULL << 43) - 1ULL);
  fence_all();
  cfg[0] = static_cast<u32>(loff); cfg[1] = static_cast<u32>(loff >> 32);
  cfg[2] = (xe & 63u) | ((ye & 63u) << 6) | ((xs & 63u) << 12) | ((ys & 63u) << 18) | ((mcast & 1u) << 24) | (2u << 25) | (1u << 28) | ((noc & 1u) << 31);
  cfg[3] = mcast ? (2u << 1) : 0u;
  fence_all();
}

static inline void cfg_tlb_128g(u32 idx, u32 x, u32 y, u64 addr, u32 ordering, u32 noc) {
  volatile u32 *cfg = reinterpret_cast<volatile u32 *>(TLB_128G_CFG + static_cast<u64>(idx) * 12ULL);
  fence_all();
  cfg[0] = static_cast<u32>((addr >> 37) & ((1ULL << 27) - 1ULL));
  cfg[1] = (x & 63u) | ((y & 63u) << 6) | ((x & 63u) << 12) | ((y & 63u) << 18) | ((ordering & 3u) << 25) | ((noc & 1u) << 31);
  cfg[2] = 0u;
  fence_all();
}

static inline void copy_bytes_sys(void *dst, const void *src, u64 bytes) {
  u8 *d = static_cast<u8 *>(dst);
  const u8 *s = static_cast<const u8 *>(src);
  if (!((reinterpret_cast<u64>(d) | reinterpret_cast<u64>(s)) & 63ULL) && bytes >= 64ULL) {
    u64 bulk = bytes & ~63ULL;
    for (u64 off = 0; off < bulk; off += 64ULL)
      __asm__ volatile("vsetvli zero, %0, e32, m1, ta, ma\n vle32.v v0, (%1)\n vse32.v v0, (%2)\n" :: "r"(16), "r"(s + off), "r"(d + off) : "memory", "v0");
    d += bulk; s += bulk; bytes -= bulk;
  }
  if (!((reinterpret_cast<u64>(d) | reinterpret_cast<u64>(s)) & 3ULL))
    for (; bytes >= 4ULL; d += 4, s += 4, bytes -= 4) *reinterpret_cast<volatile u32 *>(d) = *reinterpret_cast<const volatile u32 *>(s);
  while (bytes--) *reinterpret_cast<volatile u8 *>(d++) = *reinterpret_cast<const volatile u8 *>(s++);
}

static inline void copy_cached(u64 dst, u64 src, u32 n) {
  flush_l3_range(src, n);
  copy_bytes_sys(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), n);
}

struct HostWindow {
  u32 idx, noc;
  u64 cur_hi;
  bool init;
  u64 ptr(u64 addr, bool cached) {
    if (u64 hi = addr >> 37; !init || hi != cur_hi) { cfg_tlb_128g(idx, PCIE_X, PCIE_Y, addr, 2u, noc); cur_hi = hi; init = true; }
    return (cached ? WIN_128G_MEM : WIN_128G_SYS) + static_cast<u64>(idx) * HOST_BYTES + (addr & (HOST_BYTES - 1ULL));
  }
  void read_bytes(u64 host_addr, void *dst, u64 nbytes) {
    if (nbytes) { u64 mp = ptr(host_addr, true); flush_l3_range(mp, nbytes); copy_bytes_sys(dst, reinterpret_cast<const void *>(mp), nbytes); }
  }
  void write_u32(u64 host_addr, u32 val) { *reinterpret_cast<volatile u32 *>(ptr(host_addr, false)) = val; fence_ow(); }
  void write_u64(u64 host_addr, u64 val) {
    volatile u32 *p = reinterpret_cast<volatile u32 *>(ptr(host_addr, false));
    p[0] = static_cast<u32>(val); p[1] = static_cast<u32>(val >> 32); fence_ow();
  }
};

struct DramWindows {
  u32 base_tlb, local_bank, noc, cur_chunk[8];
  bool valid[8];
  void init(u32 tlb0, u32 noc_sel, u32 local = 5) {
    base_tlb = tlb0; local_bank = local; noc = noc_sel;
    for (int i = 0; i < 8; i++) { valid[i] = false; cur_chunk[i] = 0; }
  }
  u64 addr_for(u32 bank, u32 bank_off, bool cached) {
    if (bank == local_bank) return (cached ? LOCAL_DDR_MEM : LOCAL_DDR_SYS) + static_cast<u64>(bank_off);
    if (u32 chunk = bank_off >> 21; !valid[bank] || cur_chunk[bank] != chunk) {
      u32 c = dram_ports[bank][noc];
      cfg_tlb_2m(base_tlb + bank, c & 63u, (c >> 6) & 63u, c & 63u, (c >> 6) & 63u, static_cast<u64>(chunk) << 21, noc);
      cur_chunk[bank] = chunk; valid[bank] = true;
    }
    return (cached ? WIN_2M_MEM : WIN_2M_SYS) + static_cast<u64>(base_tlb + bank) * WINDOW_BYTES + (bank_off & 0x1FFFFFULL);
  }
};

struct CopyCtx {
  DramWindows reads, writes;
  HostWindow hsrc, hdst;
  void init(u32 tlb0, u32 h0, u32 local) {
    reads.init(tlb0, 1u, local); writes.init(tlb0 + 8u, 0u, local);
    hsrc = {h0, 1u, 0, false}; hdst = {h0 + 1u, 0u, 0, false};
  }
};

// ---- Cluster 0 (8,3): Dispatcher, Program Cache & Multicast ----
static inline CtrlHdr *ctrl_hdr() { return reinterpret_cast<CtrlHdr *>(CTRL_BASE); }
static inline volatile u32 *col_done() { return reinterpret_cast<volatile u32 *>(X280_DDR_BASE + X280_COL_DONE_OFF); }
static inline RingEntry *cmd_ring() { return reinterpret_cast<RingEntry *>(X280_DDR_BASE + X280_RING_OFF); }
static inline StatsBlock *stats_blk() { return reinterpret_cast<StatsBlock *>(X280_DDR_BASE + X280_STATS_OFF); }

struct ProgramCache {
  static constexpr u32 Capacity = PROG_CACHE_SIZE / PROG_SLOT_BYTES, Buckets = 2 * Capacity;
  struct Entry { u64 id; u16 next; } entries[Capacity];
  u16 buckets[Buckets];
  u32 count, tail;
  void reset() { for (auto &b : buckets) b = Capacity; count = tail = 0; }
  u64 lookup(u64 id, auto fetch) {
    auto &bucket = buckets[id % Buckets];
    for (u32 i = bucket; i < Capacity; i = entries[i].next) if (entries[i].id == id) return PROG_CACHE_BASE + i * PROG_SLOT_BYTES;
    if (count == Capacity) {
      u16 *link = &buckets[entries[tail].id % Buckets];
      while (*link != tail) link = &entries[*link].next;
      *link = entries[tail].next;
    } else ++count;
    u64 addr = PROG_CACHE_BASE + tail * PROG_SLOT_BYTES;
    fetch(addr);
    entries[tail] = {id, bucket}; bucket = tail; tail = (tail + 1) % Capacity;
    return addr;
  }
};

struct CodeSlots {
  u64 id[PROG_SLOTS];
  bool valid[PROG_SLOTS];
  u32 running, generation;
  void reset() { id[0] = id[1] = 0; valid[0] = valid[1] = false; running = generation = 0; }
  u32 place(u64 program, bool &loaded, auto broadcast) {
    for (u32 s = 0; s < PROG_SLOTS; s++) if (valid[s] && id[s] == program) { running = s; loaded = false; return PROG_SLOT0 + s * PROG_SLOT_BYTES; }
    u32 s = running ^ 1u, base = PROG_SLOT0 + s * PROG_SLOT_BYTES;
    broadcast(base);
    id[s] = program; valid[s] = true; running = s; ++generation; loaded = true;
    return base;
  }
};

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
    if (full_cols > 0) { add(1u, 2u, min_v(full_cols, 7u), 11u); if (full_cols > 7u) add(10u, 2u, 9u + (full_cols - 7u), 11u); }
    if (rem_rows > 0) { u32 cx = noc_x(full_cols); add(cx, 2u, cx, 1u + rem_rows); }
  }
  void bcast_bytes(u32 l1_dst, const void *src, u32 bytes) { for (u32 i = 0; i < n_rects; i++) copy_bytes_sys(reinterpret_cast<void *>(win_base[i] + l1_dst), src, bytes); }
  void bcast_u32(u32 l1_dst, u32 val) { for (u32 i = 0; i < n_rects; i++) *reinterpret_cast<volatile u32 *>(win_base[i] + l1_dst) = val; }
};

struct TileWindow {
  u32 tlb, cur_coord;
  bool valid;
  void init(u32 idx) { tlb = idx; cur_coord = 0; valid = false; }
  u64 ptr(u32 coord, u32 l1_off, bool cached) {
    if (!valid || cur_coord != coord) { cfg_tlb_2m(tlb, coord & 63u, (coord >> 6) & 63u, coord & 63u, (coord >> 6) & 63u, 0, 0); cur_coord = coord; valid = true; }
    return (cached ? WIN_2M_MEM : WIN_2M_SYS) + static_cast<u64>(tlb) * WINDOW_BYTES + l1_off;
  }
};

static ProgramCache g_pcache;
static CodeSlots g_slots;
static McastRoute g_mcast;
static CopyCtx g_ctx;
static TileWindow g_tile_src, g_tile_dst;
static DispatchSlot g_slot_stage __attribute__((aligned(64)));

static u64 copy_pointer(u64 addr, bool read, u32 &chunk) {
  if (addr >> 63) {
    auto dp = page_for(addr, stats_blk()->n_banks);
    u32 within = addr & 4095u; chunk = min_v(chunk, 4096u - within);
    return (read ? g_ctx.reads : g_ctx.writes).addr_for(dp.bank, dp.offset + within, read);
  }
  if (addr >> 62) { chunk = min_v(chunk, 4096u); return (read ? g_tile_src : g_tile_dst).ptr((addr >> 32) & 0xFFF, static_cast<u32>(addr), read); }
  chunk = min_v<u64>(chunk, HOST_BYTES - (addr & (HOST_BYTES - 1)));
  return (read ? g_ctx.hsrc : g_ctx.hdst).ptr(addr, read);
}

static void exec_copy(const CopyPkt &p) {
  auto *st = stats_blk();
  u64 t0 = rd_mtime(), src = join_addr(p.src_lo, p.src_hi), dst = join_addr(p.dst_lo, p.dst_hi);
  for (u32 rem = p.bytes; rem; ) {
    u32 n = min_v(rem, 65536u);
    u64 sp = copy_pointer(src, true, n), dp = copy_pointer(dst, false, n);
    copy_cached(dp, sp, n); src += n; dst += n; rem -= n;
  }
  fence_ow();
  st->dma_copy_count = st->dma_copy_count + 1;
  st->dma_bytes_total = st->dma_bytes_total + p.bytes;
  st->dma_ticks_total = st->dma_ticks_total + (rd_mtime() - t0);
}

static struct { u32 coord, seq; } g_link_pend[8];
static u32 g_link_n = 0, g_link_seq = 0;

static void drain_links() {
  for (u32 i = 0; i < g_link_n; i++)
    while (*reinterpret_cast<volatile u32 *>(g_tile_dst.ptr(g_link_pend[i].coord, LINK_DONE, false)) != g_link_pend[i].seq) cpu_pause();
  g_link_n = 0;
}

static void exec_link(const LinkPkt &p) {
  if (p.bytes) {
    u32 coord = p.coord & 0xFFFu;
    if (g_link_n == 8u) drain_links();
    for (u32 i = 0; i < g_link_n; i++) if (g_link_pend[i].coord == coord) { drain_links(); break; }
    volatile u32 *desc = reinterpret_cast<volatile u32 *>(g_tile_dst.ptr(coord, LINK_DESC, false));
    desc[0] = p.flags | ((g_link_n & 1u) ? LINK_NOC0 : 0u); desc[1] = p.addr_lo; desc[2] = p.addr_hi; desc[3] = p.bytes;
    fence_ow();
    *reinterpret_cast<volatile u32 *>(g_tile_dst.ptr(coord, LINK_REQ, false)) = ++g_link_seq;
    fence_ow();
    g_link_pend[g_link_n++] = {coord, g_link_seq};
  }
  if (!(p.flags & LINK_ASYNC)) drain_links();
}

static void exec_sync(const SyncPkt &p) {
  u64 addr = join_addr(p.addr_lo, p.addr_hi);
  if (p.opcode == PKT_WAIT) {
    while (before32(*reinterpret_cast<volatile u32 *>(g_ctx.hsrc.ptr(addr, false)), p.value))
      for (int k = 0; k < 64; ++k) cpu_pause();
    fence_all();
  } else if (p.opcode == PKT_SIGNAL) g_ctx.hdst.write_u32(addr, p.value);
  else if (p.opcode == PKT_TIMESTAMP) g_ctx.hdst.write_u64(addr, rd_mtime() * 27ULL);
  else __builtin_trap();
}

struct Workers {
  u32 seq, last_ep, last_cols;
  void drain() {
    if (!last_cols) return;
    auto *st = stats_blk();
    u64 tw0 = rd_mtime();
    for (u32 col = 0; col < last_cols; col++) while (col_done()[col * 4u] != last_ep) cpu_pause();
    fence_all();
    st->cp_wait_ticks = st->cp_wait_ticks + (rd_mtime() - tw0);
    st->cp_work_done = st->cp_work_done + last_cols;
    last_cols = 0;
  }
  void launch(const ExecPkt &ep, const u32 *payload) {
    auto *st = stats_blk();
    u64 t0 = rd_mtime(), id = join_addr(ep.id_lo, ep.id_hi);
    u64 code = g_pcache.lookup(id, [&](u64 dst_addr) {
      g_ctx.hsrc.read_bytes(join_addr(ep.prog_lo, ep.prog_hi), reinterpret_cast<void *>(dst_addr), ep.prog_bytes);
      st->cp_prog_count = st->cp_prog_count + 1u;
    });
    const auto *hdr = reinterpret_cast<const ProgramHdr *>(code);
    u32 parity = ++seq & 1u, flags = hdr->flags & (PROG_DMA_ONLY | PROG_READ_PORTS);
    u32 active = (hdr->active && hdr->active < st->n_workers) ? hdr->active : st->n_workers;
    g_mcast.route(active);
    u64 tc0 = rd_mtime();
    bool loaded = false;
    u32 base = g_slots.place(id, loaded, [&](u32 l1_dest) { g_mcast.bcast_bytes(l1_dest, reinterpret_cast<const void *>(code), (ep.prog_bytes + 63u) & ~63u); });
    if (loaded) { st->cp_code_gen = g_slots.generation; st->cp_code_ticks = st->cp_code_ticks + (rd_mtime() - tc0); }
    for (u32 i = 0; i < (ep.arg_bytes + 3u) / 4u; i++) g_slot_stage.args[i] = payload[i];
    for (u32 r = 0; r < 5u; r++) g_slot_stage.pc[r] = base + hdr->entry[r];
    g_slot_stage.ctrl = min_v(hdr->ctrl, CTRL_MAX); g_slot_stage.flags = flags; g_slot_stage.code_gen = g_slots.generation; g_slot_stage.active = active;
    g_mcast.bcast_bytes(DISPATCH_SLOT0 + parity * DISPATCH_SLOT_BYTES, &g_slot_stage, (SLOT_ARGS + ep.arg_bytes + 63u) & ~63u);
    fence_ow();
    drain();
    u32 go_val = 0x80000000u | (seq << 1) | parity;
    g_mcast.bcast_u32(STEP_EPOCH, go_val); fence_ow();
    last_ep = go_val; last_cols = (active + GRID_ROWS - 1u) / GRID_ROWS;
    st->cp_exec_count = st->cp_exec_count + 1u; st->cp_launch_ticks = st->cp_launch_ticks + (rd_mtime() - t0);
  }
};

static void dispatch_loop() {
  auto *hdr = ctrl_hdr();
  g_pcache.reset(); g_slots.reset(); g_mcast.active = 0;
  g_ctx.init(C0_SRC0, 0, 5); g_tile_src.init(C0_TILE0); g_tile_dst.init(C0_TILE0 + 1);
  g_link_n = g_link_seq = 0;
  Workers workers{};
  fence_ow(); hdr->ready = 1u; fence_ow();
  for (u32 retired = 0; ; ) {
    while (hdr->wptr == retired) cpu_pause();
    fence_all();
    u32 rseq = ++retired;
    const auto &ent = cmd_ring()[rseq % QUEUE_DEPTH];
    u64 cmd_addr = join_addr(ent.lo, ent.hi);
    for (u32 off = 0, bytes = ent.bytes; off < bytes; ) {
      const u32 *buf; u32 n;
      if (cmd_addr >> 63) { buf = reinterpret_cast<const u32 *>(X280_DDR_BASE + (cmd_addr & 0xFFFFFFULL) + off); n = bytes - off; }
      else { n = min_v<u32>(bytes - off, CMD_STAGE_SIZE); g_ctx.hsrc.read_bytes(cmd_addr + off, reinterpret_cast<void *>(CMD_STAGE), n); buf = reinterpret_cast<const u32 *>(CMD_STAGE); }
      for (u32 at = 0; at < n; ) {
        PacketView pv{buf + at / sizeof(u32)};
        u32 op = pv.opcode(), payload = op == PKT_EXEC ? pv.as<ExecPkt>().arg_bytes : 0;
        if (payload > CMD_STAGE_SIZE - PKT_BYTES) __builtin_trap();
        u32 sz = PKT_BYTES + ((payload + PKT_BYTES - 1) & ~(PKT_BYTES - 1));
        if (sz > n - at) { if (!at || sz > bytes - off) __builtin_trap(); break; }
        if (g_link_n && op != PKT_LINK) drain_links();
        if (op == PKT_EXEC) workers.launch(pv.as<ExecPkt>(), pv.payload());
        else {
          workers.drain();
          if (op == PKT_COPY) exec_copy(pv.as<CopyPkt>());
          else if (op == PKT_LINK) exec_link(pv.as<LinkPkt>());
          else exec_sync(pv.as<SyncPkt>());
        }
        at += sz; off += sz;
      }
    }
    workers.drain();
    if (g_link_n) drain_links();
    fence_all(); hdr->rptr = rseq; fence_ow();
    g_ctx.hdst.write_u32(hdr->timeline, rseq);
  }
}

// ---- Aux Clusters 1..3: Out-of-Band Hardware Profiler ----
[[gnu::noinline]] static void oob_sample_loop(OobCtrl *oc, volatile u32 *tiles, OobSample *ring, u64 hart, u32 cid) {
  u32 nt = min_v(oc->n_tiles, 140u), nh = min_v(min_v(oc->n_harts < 1u ? 1u : oc->n_harts, 3u), nt);
  if (!nt || hart > nh) return;
  u32 mode = oc->mode, hbit = 1u << hart, meta = (mode & 0xFFu) | (static_cast<u32>(hart) << 8) | (cid << 12);
  __atomic_fetch_or(const_cast<u32 *>(&oc->active_mask), hbit, __ATOMIC_RELEASE);
  if (hart == 1u) oc->start_mtime = rd_mtime();
  u32 t_lo = (static_cast<u32>(hart - 1u) * nt) / nh, t_hi = (static_cast<u32>(hart) * nt) / nh, idx = t_lo;
  while (oc->cmd == 1u) {
    u64 base = WIN_2M_SYS + static_cast<u64>(OOB_TLB_BASE + idx) * WINDOW_BYTES;
    volatile u32 *pc_reg = reinterpret_cast<volatile u32 *>(base + 0x113138ULL);
    OobSample s{rd_mtime(), tiles[idx] >> 16, meta, {pc_reg[0], pc_reg[1], pc_reg[2], pc_reg[3], pc_reg[4]}, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (mode == 2u) {
      volatile u32 *n0 = reinterpret_cast<volatile u32 *>(base + 0x120200ULL), *n1 = reinterpret_cast<volatile u32 *>(base + 0x130200ULL), *pm = reinterpret_cast<volatile u32 *>(base + 0x112100ULL);
      s.noc0_rd_w = n0[3]; s.noc0_wr_w = n0[9]; s.noc1_rd_w = n1[3]; s.noc1_wr_w = n1[8];
      s.fpu_cyc = pm[8]; s.fpu_act = pm[9]; s.unpack_act = pm[3]; s.pack_act = pm[5]; s.stall_act = pm[1]; s.l1_grant = pm[7];
    }
    ring[__atomic_fetch_add(const_cast<u32 *>(&oc->head), 1u, __ATOMIC_RELAXED) & (OOB_RING_CAP - 1u)] = s;
    if (++idx >= t_hi) idx = t_lo;
  }
  if (hart == 1u) oc->stop_mtime = rd_mtime();
  fence_ow(); __atomic_fetch_and(const_cast<u32 *>(&oc->active_mask), ~hbit, __ATOMIC_RELEASE);
}

static inline void enable_l2pf(u64 hart) {
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL) = 0x15811u;
  *reinterpret_cast<volatile u32 *>(L2PF_BASE + hart * 0x2000ULL + 4ULL) = 0x38C84Eu;
}

}  // namespace

extern "C" void x280_main(u64 hart, u64) {
  enable_l2pf(hart);
  if (hart != 0u) for (;;) cpu_pause();
  auto *st = stats_blk();
  u32 nw = st->n_workers, nb = st->n_banks;
  for (u64 i = 0; i < 0x2000ULL / 8ULL; i++) reinterpret_cast<volatile u64 *>(CTRL_BASE)[i] = 0ULL;
  st->n_workers = nw ? nw : 140u; st->n_banks = (nb == 7u || nb == 8u) ? nb : 8u;
  fence_ow();
  dispatch_loop();
}

extern "C" void aux_main(u64 hart, u64 base_addr) {
  enable_l2pf(hart);
  auto *mb = reinterpret_cast<AuxMailbox *>(base_addr + X280_AUX_MB_OFF);
  if (hart == 0u) { fence_ow(); mb->ready = 1u; fence_ow(); for (;;) cpu_pause(); }
  auto *oc = reinterpret_cast<OobCtrl *>(base_addr + OOB_CTRL_OFF);
  auto *tiles = reinterpret_cast<volatile u32 *>(base_addr + OOB_TILES_OFF), *snap = reinterpret_cast<volatile u32 *>(base_addr + OOB_SNAP_OFF);
  auto *ring = reinterpret_cast<OobSample *>(base_addr + OOB_RING_OFF);
  while (!mb->ready) cpu_pause();
  fence_all();
  for (u32 cid = mb->cluster_id; ; ) {
    u32 cmd = oc->cmd;
    if (cmd == 1u) oob_sample_loop(oc, tiles, ring, hart, cid);
    else if ((cmd == 2u || cmd == 3u) && hart == 1u) {
      for (u32 i = 0, nt = min_v(oc->n_tiles, 140u), nm = oc->noc_mode; i < nt; i++) {
        if (cmd == 2u) { u32 d = tiles[i]; cfg_tlb_2m(OOB_TLB_BASE + i, d & 63u, (d >> 6) & 63u, d & 63u, (d >> 6) & 63u, TENSIX_REG_WIN, nm == 2u ? (i & 1u) : (nm & 1u)); }
        else { volatile u32 *pm = reinterpret_cast<volatile u32 *>(WIN_2M_SYS + static_cast<u64>(OOB_TLB_BASE + i) * WINDOW_BYTES + 0x112100ULL); snap[2u * i] = pm[8]; snap[2u * i + 1u] = pm[9]; }
      }
      if (cmd == 2u) oc->head = 0u;
      fence_ow(); oc->cmd = 0u; fence_ow();
    } else cpu_pause();
  }
}

static_assert(offsetof(AuxMailbox, cluster_id) == 4 && offsetof(AuxMailbox, trap_cause) == 0x3C &&
              offsetof(StatsBlock, trap_cause) == 96 && offsetof(StatsBlock, trap_epc) == 128 && offsetof(StatsBlock, trap_tval) == 160);

__asm__(
  ".section .entry, \"ax\"\n .global _start\n _start:\n"
  "  la t0, _trap\n csrw mtvec, t0\n csrw 0x7c1, zero\n li t0, (1 << 9) | (1 << 13)\n csrs mstatus, t0\n"
  "  la a1, _start\n csrr a0, mhartid\n li t0, 0x10004\n add t0, a1, t0\n lw t1, 0(t0)\n bnez t1, 1f\n"
  "  li t0, 0x80000\n add sp, a1, t0\n slli t0, a0, 16\n sub sp, sp, t0\n call x280_main\n j 2f\n"
  "1: li t0, 0x30000\n add sp, a1, t0\n slli t0, a0, 14\n sub sp, sp, t0\n call aux_main\n 2: j 2b\n"
  ".balign 4\n _trap:\n"
  "  la t0, _start\n li t1, 0x10004\n add t1, t0, t1\n lw t1, 0(t1)\n bnez t1, 3f\n"
  "  csrr t1, mhartid\n slli t1, t1, 3\n li t2, 0x81800\n add t0, t0, t2\n add t0, t0, t1\n"
  "  csrr t2, mcause\n sd t2, 96(t0)\n csrr t2, mepc\n sd t2, 128(t0)\n csrr t2, mtval\n sd t2, 160(t0)\n fence ow, ow\n j 4f\n"
  "3: li t1, 0x1003C\n add t0, t0, t1\n csrr t2, mcause\n ori t2, t2, 0x100\n sw t2, 0(t0)\n fence ow, ow\n 4: j 4b\n"
  ".section .rnmi, \"ax\"\n .global _rnmi\n _rnmi:\n"
  "  csrw mie, zero\n lui a0, 0x20010\n csrr a1, mhartid\n add a2, a0, a1\n li a3, 1\n sb a3, 0x13c(a2)\n"
  "1: lw a3, 0x414(a0)\n bnez a3, 1b\n sb zero, 0x13c(a2)\n fence.i\n"
  "  slli a1, a1, 3\n add a0, a0, a1\n ld a0, 0(a0)\n csrw 0x351, a0\n li a1, 0x1800\n csrw 0x353, a1\n .word 0x70200073\n"
);
