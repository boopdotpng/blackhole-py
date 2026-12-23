#include "noc.hpp"

const u16 dram_ports[DRAM_BANKS][3] = {
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1},
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552},
};
u32 dram_banks = DRAM_BANKS;

extern "C" {
COLD void *memcpy(void *dst, const void *src, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  const auto *s = static_cast<const u8 *>(src);
  if (!((reinterpret_cast<uintptr_t>(d) ^ reinterpret_cast<uintptr_t>(s)) & 3u)) {
    while (n && (reinterpret_cast<uintptr_t>(d) & 3u)) { *d++ = *s++; --n; __asm__ volatile("" ::: "memory"); }
    while (n >= 4) { *reinterpret_cast<u32 *>(d) = *reinterpret_cast<const u32 *>(s); d += 4; s += 4; n -= 4; __asm__ volatile("" ::: "memory"); }
  }
  while (n--) { *d++ = *s++; __asm__ volatile("" ::: "memory"); }
  return dst;
}
COLD void *memset(void *dst, int v, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  u8 b = static_cast<u8>(v);
  while (n--) { *d++ = b; __asm__ volatile("" ::: "memory"); }
  return dst;
}
}  // extern "C"

COLD void noc_forget() {
  #pragma clang loop unroll(full)
  for (u32 niu = 0; niu < 2; niu++)
    #pragma clang loop unroll(full)
    for (u32 buf = 0; buf < 4; buf++) Q->fifo[niu][buf].forget();
}

// SYS-1419: each DRAM bank endpoint belongs to one NoC (0 -> NoC0, 1 -> NoC1, 2 -> whichever needs it more).
COLD void q_ports(u32 niu, u32 reads) {
  u32 half = (reads != 0) != niu ? 2u : niu;
  #pragma clang loop unroll(disable)
  for (u32 i = 0; i < 16; i++) {
    // Stagger the two ports across pairs of banks.
    bool alternate = (i >> 3) ^ ((i >> 1) & 1u);
    Q->port[i] = dram_ports[i & 7][alternate ? half : niu];
  }
  Q->reads = reads;
}

COLD void q_init(u32 niu) {
  #pragma clang loop unroll(disable)
  for (u32 a = LOCAL_MEM; a < LOCAL_MEM + sizeof(Queue); a += 4) write32(a, 0);
  q_ports(niu, 0);
  u32 buf = niu ? WRITE_BUF : READ_BUF;
  Q->niu = niu;
  auto *cmd = cmd_buf(niu, buf);
  Q->stream = {cmd, niu ? &cmd->ret : &cmd->targ, niu ? &cmd->targ : &cmd->ret};
  Q->own = &Q->fifo[niu][buf];
  Q->outstanding = outstanding_reg(niu, QTID);
  Q->avail_shift = 8 * buf;
  Q->align = niu ? 15u : 63u;
  Q->banks = dram_banks = bank_count();
}

COLD void noc_init(u32 niu) {
  write32(noc_regs(niu) + NOC_CLEAR_OUTSTANDING, 0xFFFF);
  auto *r = cmd_buf(niu, READ_BUF), *w = cmd_buf(niu, WRITE_BUF);
  auto *a = cmd_buf(niu, ATOMIC_BUF), *m = cmd_buf(niu, MCAST_BUF);
  u32 self = noc_coord(niu);
  r->targ.mid = 0; r->targ.coord = self;
  r->ret.mid = 0; r->ret.coord = self; r->ctrl = CTRL_RESP_MARKED | static_vc(1);
  w->targ.mid = 0; w->ret.mid = 0; w->targ.coord = self; w->set_write_vc();
  r->at_len_be_1 = 0; w->at_len_be_1 = 0;
  r->at_data = 0; w->at_data = 0;
  r->brcst_exclude = 0; w->brcst_exclude = 0;
  a->targ.mid = 0; a->packet_tag = 1u << 10; a->ctrl = 1u | static_vc(1);
  a->at_len_be = (1u << 12) | (31u << 2); a->at_len_be_1 = 0; a->at_data = 1; a->brcst_exclude = 0;
  m->targ.mid = 0; m->ret.mid = 0; m->at_len_be_1 = 0; m->at_data = 0; m->brcst_exclude = 0;
  m->targ.coord = self;
  write32(noc_regs(niu) + NOC_NIU_CFG_0, read32(noc_regs(niu) + NOC_NIU_CFG_0) | NIU_CFG_FIFO_EN);
  for (u32 b = 0; b < 4; b++) Q->fifo[niu][b].forget();
}

COLD void noc_move_tid(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 size, u32 local) {
  if (!size) return;
  if (write && size <= 16) readback((local + size - 1) & ~3u);
  u32 buf = write ? WRITE_BUF : READ_BUF, dram = hi >> 31;
  auto *c = cmd_buf(niu, buf);
  c->packet_tag = tid << 10;
  while (size) {
    u32 remote = lo, mid = dram ? 0u : hi, coord = PCIE_COORD, chunk = min_v(size, NOC_MAX_BURST);
    if (is_tile(hi)) { mid = 0; coord = hi & 0xFFFu; }
    if (dram) {
      u32 page = (lo >> 12) | ((hi & 0xFFu) << 20), within = lo & 4095u;
#ifdef WORKER_FW
      auto [off, bank] = dram_page(page, Q->banks);
      coord = Q->dram_coord(bank, page);
#else
      auto [off, bank] = dram_page(page, dram_banks);
      coord = dram_port(niu, bank);
#endif
      remote = off + within;
      chunk = min_v(size, 4096u - within);
    }
    if (cap) {
      fence();
      while (read32(outstanding_reg(niu, tid)) >= cap) {}
    }
#ifdef WORKER_FW
    if (write) c->set_write_vc(dram ? dram_write_vc(coord) : 1u);
#endif
    if (write) { c->targ.lo = local; c->ret.lo = remote; c->ret.mid = mid; c->ret.coord = coord; }
    else       { c->targ.lo = remote; c->targ.mid = mid; c->targ.coord = coord; c->ret.lo = local; }
    c->at_len_be = chunk;
    noc_issue(niu, buf);
    local += chunk;
    size -= chunk;
    lo += chunk;
    hi += lo < chunk;
  }
  if (write) c->ret.mid = 0; else c->targ.mid = 0;
}

COLD void noc_move(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 off, u32 size, u32 local) {
  lo += off;
  hi += lo < off;
  noc_move_tid(niu, write, tid, cap, lo, hi, size, local);
}

COLD void noc_wait(u32 niu, u32 tid, u32 acked) {
  noc_drain(niu, READ_BUF);
  noc_drain(niu, WRITE_BUF);
  wait_zero(outgoing_reg(niu, tid));
  if (acked) wait_zero(outstanding_reg(niu, tid));
}

COLD void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local) {
  noc_move(0, 0, 0, 0, lo, hi, offset, size, local);
  noc_wait(0, 0, 1);
}

COLD void noc_write(u32 lo, u32 hi, u32 local, u32 size) {
  noc_move(0, 1, 5, 0, lo, hi, 0, size, local);
  noc_wait(0, 5, 1);
}

void noc_atomic_inc(u32 niu, u32 remote, u32 coord) {
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  c->targ.lo = remote;
  c->targ.coord = coord;
  noc_issue(niu, ATOMIC_BUF);
}

void queue_packet(const u32 *p, u32 scratch) {
  u32 lo = p[2], hi = p[3];
  if (p[0] == PKT_WAIT) {
    u32 stage = scratch + (lo & 63u);
    for (;;) {
      noc_read(lo, hi, 0, 8, stage);
      u32 vlo = read32(stage), vhi = read32(stage + 4);
      if ((p[1] & 1u) ? (vlo == p[4] && vhi == p[5]) : (vhi > p[5] || (vhi == p[5] && vlo >= p[4]))) return;
      spin(POLL_BACKOFF);
    }
  }
  if (p[0] == PKT_SIGNAL || p[0] == PKT_TIMESTAMP) {
    u32 stage = scratch + 64 + (lo & 15u);
    if (p[0] == PKT_TIMESTAMP) timestamp(stage);
    else write_words(stage, p[4], p[5]);
    fence();
    noc_write(lo, hi, stage, 8);
  }
}

NORETURN queue_run(u32 ring, u32 stage, u32 chunk, void (*packet)(const u32 *p)) {
  write32(QUEUE_RPTR, 0);
  fence();
  write32(QUEUE_READY, 1);
  fence();
  for (u32 retired = 0;;) {
    WAIT_FAST(read32(QUEUE_WPTR) != retired);
    u32 seq = ++retired, entry = ring + (seq % QUEUE_DEPTH) * QUEUE_ENTRY_BYTES;
    u32 lo = read32(entry), hi = read32(entry + 4), bytes = read32(entry + 8);
    for (u32 off = 0; off < bytes;) {
      u32 n = min_v(bytes - off, chunk);
      noc_read(lo, hi, off, n, stage);
      for (u32 at = 0; at < n;) {
        const auto *p = reinterpret_cast<const u32 *>(stage + at);
        u32 len = (p[0] == PKT_EXEC && !(p[5] & EXEC_INDIRECT) && p[1] > 32)
                  ? ((32u + p[1] + PKT_BYTES - 1) & -PKT_BYTES) : PKT_BYTES;
        if (at + len > n) break;
        packet(p);
        at += len;
        off += len;
      }
    }
    fence();
    write32(QUEUE_RPTR, seq);
    fence();
  }
}

static u32 noc_raw_coord(u32 niu, u32 tab_off, u32 v) {
  return (read32(noc_regs(niu) + tab_off + (v / 6) * 4) >> ((v % 6) * 5)) & 31u;
}

WorkerRect worker_rect(u32 workers, u32 niu, u32 vc) {
  u32 cols = workers / GRID_ROWS, rows = workers % GRID_ROWS;
  u32 lo = (2u << 6) | 1u;
  if (workers <= 1) return {lo, CTRL_WRITE | static_vc(0), 0};
  u32 hi_x = noc_x(rows ? cols : cols - 1);
  u32 hi_y = cols ? 11u : (1u + rows);
  u32 hi = (hi_y << 6) | hi_x;
  u32 coord = niu ? ((hi << 12) | lo) : ((lo << 12) | hi);
  u32 excl = 0;
  if (cols && rows) {
    u32 rx = noc_raw_coord(niu, 0x118, hi_x), ry = noc_raw_coord(niu, 0x130, 2u + rows);
    u32 dir = niu ? 0u : 3u;
    excl = (rx << 8) | (ry << 14) | (dir << 20) | (1u << 22);
  }
  return {coord, CTRL_WRITE | CTRL_BRCST_PACKET | static_vc(vc), excl};
}

void broadcast_workers(u32 addr, u32 local, u32 size, u32 workers) {
  auto r = worker_rect(workers, 0, 4);
  auto *c = cmd_buf(0, MCAST_BUF);
  c->packet_tag = 2u << 10;
  c->set_range(local, addr, size);
  c->ret.coord = r.coord;
  c->ctrl = r.ctrl;
  c->brcst_exclude = r.excl;
  noc_issue(0, MCAST_BUF);
}
