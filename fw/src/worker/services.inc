// ============================================================================
// Resident NoC library (called by kernels via `jalr ra, FW_*(zero)` and loops.cpp)
// ============================================================================

static u32 flag_line(u32 niu, u32 buf, u32 &tid) {
  u32 idx = Q->flag_idx[niu]++ & 7u, half = idx >> 2;
  tid = 3 + half;
  if (!(idx & 3u)) {
    do fence(); while (!noc_initiated(niu, buf, Q->flag_end[niu][half]));
    wait_zero(outgoing_reg(niu, 3 + half));
  }
  Q->flag_end[niu][half] = Q->fifo[niu][buf].pushed + 1;
  return FLAG_STAGE + niu * 128 + idx * 16;
}

static void bcast_send(u32 addr, u32 size, u32 niu, const WorkerRect &r, u32 sent, u32 val) {
  u32 buf = MCAST_BUF, tid;
  auto *c = cmd_buf(niu, buf);
  c->ret.coord = r.coord;
  c->ctrl = r.ctrl;
  if (r.excl) [[unlikely]] c->brcst_exclude = r.excl;
  if (size) {
    if (size <= 16 && !(addr & 15u)) [[unlikely]] {
      u32 line = flag_line(niu, buf, tid);
      #pragma clang loop unroll(disable)
      for (u32 i = 0; i < size; i += 4) write32(line + i, read32(addr + i));
      readback(line + ((size - 1) & ~3u));
      c->targ.lo = line;
      c->ret.lo = addr;
      c->packet_tag = tid << 10;
      c->at_len_be = size;
      noc_issue(niu, buf);
    } else {
      auto fifo = Q->fifo[niu][buf];
      c->packet_tag = 2u << 10;
      for (;;) {
        u32 n = min_v(size, NOC_MAX_BURST);
        c->set_range(addr, addr, n);
        noc_push(niu, buf, fifo);
        if (!(size -= n)) break;
        addr += n;
      }
      Q->fifo[niu][buf] = fifo;
    }
  }
  if (sent) {
    write32(sent, val);
    u32 at = flag_line(niu, buf, tid) + (sent & 15u);
    write32(at, val);
    readback(at);
    c->targ.lo = at;
    c->ret.lo = sent;
    c->packet_tag = tid << 10;
    c->at_len_be = 4;
    noc_issue(niu, buf);
  }
  if (r.excl) [[unlikely]] c->brcst_exclude = 0;
}

static COLD void bcast_all_workers(u32 addr, u32 size, u32 niu, u32 sent, u32 val) {
  u32 active = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT))->active;
  if (active <= 1) { if (sent) write32(sent, val); return; }
  bcast_send(addr, size, niu, worker_rect(active, niu, 5), sent, val);
}

static __attribute__((noinline)) void broadcast(u32 addr, u32 size, u32 rect_niu, u32 sent, u32 val) {
  u32 niu = (rect_niu >> 24) & 1u;
  if (rect_niu & RECT_ALL) { bcast_all_workers(addr, size, niu, sent, val); return; }
  u32 lo = rect_niu & 0xFFFu, hi = (rect_niu >> 12) & 0xFFFu;
  if (lo == hi) { if (sent) write32(sent, val); return; }
  u32 coord = niu ? ((hi << 12) | lo) : ((lo << 12) | hi);
  bcast_send(addr, size, niu, {coord, CTRL_WRITE | static_vc(5) | CTRL_BRCST_PACKET, 0}, sent, val);
}

__attribute__((noinline)) void q_retire() {
  u32 niu = Q->niu, r = Q->retired;
  while (r != Q->issued && !tbusy(r)) {
    Transfer &t = Q->e[r % QN];
    if (niu && t.rect) {
      fence();
      if (!noc_initiated(1, READ_BUF, t.end)) break;
      fence();
      if (tbusy(r)) break;
    } else if (before(Q->initiated, t.end)) {
      fence();
      u32 buf = niu ? WRITE_BUF : READ_BUF;
      u32 left = noc_left(niu, buf);
      if (noc_ctrl_busy(niu, buf) || before(left, t.end)) break;
      Q->initiated = left;
      fence();
      continue;
    }
    Q->retired = ++r;
    if (t.rect) broadcast(t.local, t.size, t.rect, t.addr, t.val);
    else if (t.addr) { write32(t.addr, t.val); fence(); }
  }
}

INLINE void q_poll() {
  u32 r = Q->retired;
  if (r == Q->issued || tbusy(r)) return;
  Transfer &t = Q->e[r % QN];
  if (before(Q->initiated, t.end) || t.rect) [[unlikely]] { q_retire(); return; }
  Q->retired = r + 1;
  if (t.addr) write32(t.addr, t.val);
}

INLINE void q_push(u32 n, u32 end, u32 post_addr, u32 post_val) {
  Transfer &t = Q->e[n % QN];
  t.end = end; t.addr = post_addr; t.val = post_val;
  Q->issued = n + 1;
  q_poll();
}

COLD void q_finish(u32 post_addr, u32 post_val, u32 rect, u32 local, u32 size) {
  Transfer &t = Q->e[Q->issued % QN];
  t.rect = rect; t.local = local; t.size = size;
  q_push(Q->issued, rect ? Q->fifo[Q->niu][READ_BUF].pushed : Q->own->pushed, post_addr, post_val);
}

COLD void copy_l1(u32 dst, u32 src, u32 n) {
  if (!((dst ^ src) & 3u)) {
    for (; n && (dst & 3u); n--) write8(dst++, read8(src++));
    for (; n >= 4; n -= 4, dst += 4, src += 4) write32(dst, read32(src));
  } else if (!((dst ^ src) & 1u)) {
    if (n && (dst & 1u)) { write8(dst++, read8(src++)); n--; }
    for (; n >= 2; n -= 2, dst += 2, src += 2) write16(dst, read16(src));
  }
  for (; n; n--) write8(dst++, read8(src++));
}

COLD void wait_stage() {
  noc_drain(1, WRITE_BUF);
  wait_zero(outgoing_reg(1, Q->stage_tid));
}

COLD void q_move(u32 write, u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  u32 niu = Q->niu;
  if (!((local ^ lo) & ((write || is_tile(hi)) ? 15u : 63u))) {
    noc_move_tid(niu, write, tid, 128, lo, hi, size, local);
    return;
  }
  if (!write) {
    u32 stage = niu ? WRITE_STAGE : READ_STAGE;
    if (niu) wait_stage();
    while (size) {
      u32 sub = lo & 63u, n = min_v(size, READ_STAGE_SIZE - sub);
      noc_move_tid(niu, 0, tid, 0, lo - sub, hi, sub + n, stage);
      noc_wait(niu, tid, 1);
      copy_l1(local, stage + sub, n);
      local += n; size -= n; lo += n; hi += lo < n;
    }
    fence();
    return;
  }
  while (size) {
    u32 at = WRITE_STAGE + (lo & 15u), n = min_v(size, WRITE_STAGE_SIZE - 16);
    wait_stage();
    copy_l1(at, local, n);
    readback((at + n - 1) & ~3u);
    fence();
    noc_move_tid(1, 1, tid, 0, lo, hi, n, at);
    Q->stage_tid = tid;
    local += n; size -= n; lo += n; hi += lo < n;
  }
}

COLD void drain() { while (Q->retired != Q->issued) q_retire(); fence(); }
COLD void q_wait_slot() { while (Q->issued - Q->retired == QN) q_retire(); }

// The NIU starts in posted +1 mode, also used by dispatch and stream credits.
// Restore that configuration immediately after enqueueing any other operation.
template<u32 niu> static __attribute__((noinline)) void atomic_custom(u32 addr, u32 coord_niu, u32 delta, u32 response) {
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  if (response) {
    c->ret.lo = response + (addr & 15u);
    c->ctrl = ATOMIC_CTRL | CTRL_RESP_MARKED;
  }
  c->at_len_be = ATOMIC_ADD | ((addr >> 2) & 3u);
  c->at_data = delta;
  noc_issue_atomic(niu, addr, coord_niu & 0xFFFu);
  c->at_len_be = ATOMIC_ADD;
  c->at_data = 1;
  if (response) {
    c->ctrl = ATOMIC_CTRL;
    noc_drain(niu, ATOMIC_BUF);
    wait_zero(outstanding_reg(niu, 1));
  }
}

extern "C" {

void fw_wait(u32 addr, u32 target) {
  if (!addr) {
    if (Q->retired != Q->issued) return drain();
    fence();
    return;
  }
  while (before(read32(addr), target)) [[unlikely]] {
    q_poll();
    fence();
  }
  fence();
}

void fw_atomic(u32 addr, u32 coord_niu, u32 delta, u32 response) {
  if (response || delta != 1 || (addr & 15u)) [[unlikely]] {
    if (coord_niu >> 24) return atomic_custom<1>(addr, coord_niu, delta, response);
    return atomic_custom<0>(addr, coord_niu, delta, response);
  }
  // Each NIU gets direct MMIO offsets. For NoC0 the packed argument already
  // equals the coordinate (only bits 0..11 and 24 are defined).
  if (coord_niu >> 24) noc_issue_atomic(1, addr, coord_niu & 0xFFFu);
  else noc_issue_atomic(0, addr, coord_niu);
}

void fw_bcast(u32 addr, u32 size, u32 rect, u32 sent, u32 val) {
  broadcast(addr, size, rect, sent, val);
  if (size > 16 || (size && (addr & 15u))) {
    u32 niu = (rect >> 24) & 1u;
    noc_drain(niu, MCAST_BUF);
    wait_zero(outgoing_reg(niu, 2));
  }
}

void fw_send(u32 coord, u32 dst, u32 src, u32 size, u32 flag, u32 val) {
  if (Q->issued - Q->retired == QN) [[unlikely]] q_wait_slot();
  u32 n = Q->issued;
  auto fifo = Q->fifo[1][WRITE_BUF];
  auto *c = cmd_buf(1, WRITE_BUF);
  u32 stage = SEND_STAGE + (n % QN) * 16 + (flag & 15u);
  if (flag) write32(stage, val);
  c->set_write_vc();  // Restore the peer VC after a DRAM stream.
  c->packet_tag = (QTID + n % QN) << 10;
  c->ret.coord = coord;
  while (size) {
    u32 k = min_v(size, NOC_MAX_BURST);
    c->set_range(src, dst, k);
    noc_push(1, WRITE_BUF, fifo);
    size -= k; src += k; dst += k;
  }
  if (flag) {
    readback(stage);
    c->set_range(stage, flag, 4);
    noc_push(1, WRITE_BUF, fifo);
  }
  Q->fifo[1][WRITE_BUF] = fifo;
  Q->e[n % QN].rect = 0;
  q_push(n, fifo.pushed, 0, 0);
}

COLD void fw_exchange(u32 src, u32 dst, u32 size, u32 workers, u32 desc) {
  drain();
  u32 links = read32(LINK_LINKS), slot, count;
  if (links <= 1) {
    slot = read32(CORE_ID);
    count = workers;
  } else {
    u32 lane = read32(LINK_LANE);
    slot = read32(LINK_RANK);
    count = (workers + links - 1 - lane) / links;
  }
  write32(desc + 16, 0);
  write_words(desc, src, dst | (read32(CORE_NOC) << 21), size, (count << 16) | (desc + 16));
  fence();
  noc_write(link_work(slot), read32(LINK_NOC), desc, 16);
  WAIT_FAST(read32(desc + 16) >= 1);
}

}  // extern "C"
