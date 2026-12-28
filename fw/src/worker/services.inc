// ============================================================================
// Resident NoC library (called by kernels via `jalr ra, FW_*(zero)`)
// ============================================================================

INLINE u32 tbusy(u32 n) { return read32(Q->outstanding + (n % QN) * 4); }
INLINE u32 own_free(NocCmdBuf *cmd) {
  return (read32(reinterpret_cast<u32>(cmd) + NOC_CMD_BUF_AVAIL) >> Q->avail_shift) & 0xFFu;
}
INLINE void own_push(NocCmdBuf *cmd, Fifo &fifo) { push_cmd(cmd, fifo, [=] { return own_free(cmd); }); }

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
      c->set_range(line, addr, size);
      c->packet_tag = tid << 10;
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
    c->set_range(at, sent, 4);
    c->packet_tag = tid << 10;
    noc_issue(niu, buf);
  }
  if (r.excl) [[unlikely]] c->brcst_exclude = 0;
}

static __attribute__((noinline)) void broadcast(u32 addr, u32 size, u32 rect_niu, u32 sent, u32 val) {
  u32 niu = (rect_niu >> 24) & 1u;
  WorkerRect r;
  if (rect_niu & RECT_ALL) {
    u32 active = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT))->active;
    if (active <= 1) { if (sent) write32(sent, val); return; }
    r = worker_rect(active, niu, 5);
  } else {
    u32 lo = rect_niu & 0xFFFu, hi = (rect_niu >> 12) & 0xFFFu;
    if (lo == hi) { if (sent) write32(sent, val); return; }
    r = {niu ? ((hi << 12) | lo) : ((lo << 12) | hi), CTRL_WRITE | static_vc(5) | CTRL_BRCST_PACKET, 0};
  }
  bcast_send(addr, size, niu, r, sent, val);
}

static __attribute__((noinline)) void q_retire() {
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

static COLD void q_finish(u32 post_addr, u32 post_val, u32 rect, u32 local, u32 size) {
  Transfer &t = Q->e[Q->issued % QN];
  t.rect = rect; t.local = local; t.size = size;
  q_push(Q->issued, rect ? Q->fifo[Q->niu][READ_BUF].pushed : Q->own->pushed, post_addr, post_val);
}

static COLD void wait_stage() {
  noc_drain(1, WRITE_BUF);
  wait_zero(outgoing_reg(1, Q->stage_tid));
}

static COLD void q_move(u32 write, u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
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

static COLD void drain() { while (Q->retired != Q->issued) q_retire(); fence(); }
static COLD void q_wait_slot() { while (Q->issued - Q->retired == QN) q_retire(); }

static __attribute__((noinline)) void push_one(u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  auto port = Q->stream;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  if (static_cast<s32>(hi) >= 0 || within + size > 4096) [[unlikely]] {
    noc_move_tid(Q->niu, Q->niu, tid, 0, lo, hi, size, local);
    return;
  }
  port.cmd->packet_tag = tid << 10;
  port.address(page, within, local, Q->banks);
  port.cmd->at_len_be = size;
  own_push(port.cmd, *Q->own);
}

static COLD void write_rows(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  u32 step = (size + 30u) & ~15u, batch = min_v(16u, WRITE_STAGE_SIZE / step);
  while (rows) {
    wait_stage();
    Q->stage_tid = tid;
    u32 n = min_v(rows, batch);
    rows -= n;
    for (u32 slot = WRITE_STAGE; n; n--, slot += step) {
      u32 at = slot + (lo & 15u);
      if (size == 4 && !((at | local) & 3u)) write32(at, read32(local));
      else copy_l1(at, local, size);
      readback((at + size - 1) & ~3u);
      fence();
      push_one(tid, lo, hi, size, at);
      lo += pitch; hi += lo < pitch; local += stride;
    }
  }
}

static __attribute__((noinline)) void dram_rows(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  auto port = Q->stream;
  const u32 page_step = pitch >> 12, within_step = pitch & 4095u;
  const u32 fits = 4096 - size, counter = outstanding_reg(Q->niu, tid), banks = Q->banks;
  auto fifo = *Q->own;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  port.cmd->packet_tag = tid << 10;
  port.cmd->at_len_be = size;
  for (;;) {
    port.address(page, within, local, banks);
    if (within > fits) [[unlikely]] {
      u32 n0 = 4096 - within;
      port.cmd->at_len_be = n0;
      own_push(port.cmd, fifo);
      port.address(page + 1, 0, local + n0, banks);
      port.cmd->at_len_be = size - n0;
      own_push(port.cmd, fifo);
      port.cmd->at_len_be = size;
    } else {
      own_push(port.cmd, fifo);
    }
    if (!--rows) break;
    page += page_step;
    if ((within += within_step) >= 4096) { within -= 4096; page++; }
    local += stride;
    if (!(rows & 63u)) while (read32(counter) > 96) {}
  }
  *Q->own = fifo;
}

static __attribute__((noinline)) void issue_2d(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  u32 niu = Q->niu;
  if (!rows || !size) return;
  if (pitch == size && stride == size) q_move(niu, tid, lo, hi, rows * size, local);
  else if ((hi >> 31) && size <= 4096 && (!niu || size > 16) && !(((local ^ lo) | (pitch ^ stride)) & (niu ? 15u : 63u)))
    dram_rows(tid, lo, hi, size, rows, pitch, local, stride);
  else if ((hi >> 31) && niu && size <= WRITE_STAGE_SIZE / 2 - 16)
    write_rows(tid, lo, hi, size, rows, pitch, local, stride);
  else {
    for (; rows; rows--, local += stride) {
      q_move(niu, tid, lo, hi, size, local);
      lo += pitch; hi += lo < pitch;
    }
  }
}

static void issue_1d(u32 tid, u32 lo, u32 hi, u32 local, u32 size) {
  if (static_cast<s32>(hi) >= 0 || size - 1 >= 128 * 4096 || ((local ^ lo) & Q->align)) [[unlikely]] {
    q_move(Q->niu, tid, lo, hi, size, local);
    return;
  }
  if (size <= 16) readback((local + size - 1) & ~3u);
  auto port = Q->stream;
  auto fifo = *Q->own;
  u32 banks = Q->banks;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  port.cmd->packet_tag = tid << 10;
  for (;;) {
    u32 k = min_v(size, 4096u - within);
    port.address(page, within, local, banks);
    port.cmd->at_len_be = k;
    own_push(port.cmd, fifo);
    if (!(size -= k)) [[likely]] break;
    local += k; page++; within = 0;
  }
  *Q->own = fifo;
}

// The NIU starts in posted +1 mode, also used by dispatch and stream credits.
// Restore that configuration immediately after enqueueing any other operation.
static COLD void atomic_custom(u32 niu, u32 addr, u32 coord, u32 delta, u32 response) {
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  if (response) {
    c->ret.lo = response + (addr & 15u);
    c->ctrl = ATOMIC_CTRL | CTRL_RESP_MARKED;
  }
  c->at_len_be = ATOMIC_ADD | ((addr >> 2) & 3u);
  c->at_data = delta;
  noc_issue_atomic(niu, addr, coord);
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
  if (response || delta != 1 || (addr & 15u)) [[unlikely]]
    return atomic_custom(coord_niu >> 24, addr, coord_niu & 0xFFFu, delta, response);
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

void fw_stream(const StreamDesc *arg, u32 n) {
  if (!n || !arg->total) return;
  u32 size = arg->size, rows = max_v(arg->rows, 1u), l1_stride = arg->l1_stride;
  u32 depth = arg->depth, first = arg->first, rect = arg->rect, out = arg->out;
  u32 slot_step = arg->slot_step ? arg->slot_step : (depth > 1 ? (rows > 1 ? rows * l1_stride : size) : 0);
  u32 at = arg->local + (depth > 1 ? (first % depth) * slot_step : 0);
  u32 base = read32(arg->buf_ptr), lo = base + arg->off, hi = read32(arg->buf_ptr + 4) + (lo < base);
  u32 pitch = arg->pitch;
  if (Q->issued - Q->retired == QN) [[unlikely]] q_wait_slot();
  u32 tid = QTID + Q->issued % QN;
  if (Q->niu && rect) {
    for (u32 r = 0, cur = at; r < rows; r++, cur += l1_stride) {
      q_move(0, tid, lo, hi, size, cur);
      lo += pitch; hi += lo < pitch;
    }
  } else if (rows > 1) issue_2d(tid, lo, hi, size, rows, pitch, at, l1_stride);
  else issue_1d(tid, lo, hi, at, size);
  q_finish(out, first + 1, rect, at, rows * size);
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
