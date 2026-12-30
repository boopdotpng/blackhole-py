// Resident NoC library (called by kernels via `jalr ra, FW_*(zero)`).
#pragma once

inline constexpr u32 QTID = 8;

struct Transfer { u32 end, addr, val, rect, local, size, pad[2]; };
struct StreamPort {
  NocCmdBuf *cmd;
  NocAddr *remote, *local;
  void address(u32 page, u32 within, u32 at, u32 banks) const;
};
struct Queue {
  Fifo fifo[2][4];
  u32 issued, retired, initiated, niu;
  StreamPort stream;
  Fifo *own;
  u32 outstanding, avail_shift, align;
  Transfer e[QN];
  u16 port[16];
  u32 reads, banks, stage_tid, flag_end[2][2], flag_idx[2];
  u16 dram_coord(u32 bank, u32 page) const { return port[bank | (page & 8u)]; }
};
static_assert(offsetof(Queue, fifo) == 0);
#define Q (reinterpret_cast<Queue *>(LOCAL_MEM))

inline void StreamPort::address(u32 page, u32 within, u32 at, u32 banks) const {
  auto [off, bank] = dram_page(page, banks);
  u32 coord = Q->dram_coord(bank, page);
  if (Q->niu) cmd->set_write_vc(dram_write_vc(coord));
  remote->lo = off + within; remote->coord = coord; local->lo = at;
}

static COLD void q_ports(u32 niu, u32 reads) {
  u32 half = (reads != 0) != niu ? 2u : niu, parity = (read32(CORE_X) ^ (read32(CORE_Y) >> 1)) & 1u;
  #pragma clang loop unroll(disable)
  for (u32 i = 0; i < 16; i++) Q->port[i] = dram_ports[i & 7][(((i >> 3) ^ ((i >> 1) & 1u) ^ parity) & 1u) ? half : niu];
  Q->reads = reads;
}

static COLD void q_init(u32 niu) {
  #pragma clang loop unroll(disable)
  for (u32 a = LOCAL_MEM; a < LOCAL_MEM + sizeof(Queue); a += 4) write32(a, 0);
  q_ports(niu, 0);
  u32 buf = niu ? WRITE_BUF : READ_BUF;
  auto *cmd = cmd_buf(niu, buf);
  Q->niu = niu; Q->stream = {cmd, niu ? &cmd->ret : &cmd->targ, niu ? &cmd->targ : &cmd->ret};
  Q->own = &Q->fifo[niu][buf]; Q->outstanding = outstanding_reg(niu, QTID);
  Q->avail_shift = 8 * buf; Q->align = niu ? 15u : 63u; Q->banks = dram_banks = bank_count();
}

INLINE void q_reset(u32 niu) { Q->issued = Q->retired = 0; Q->initiated = Q->fifo[niu][niu ? WRITE_BUF : READ_BUF].pushed; Q->stage_tid = QTID; }
INLINE u32 tbusy(u32 n) { return read32(Q->outstanding + (n % QN) * 4); }
INLINE u32 own_free(NocCmdBuf *cmd) { return (read32(reinterpret_cast<u32>(cmd) + NOC_CMD_BUF_AVAIL) >> Q->avail_shift) & 0xFFu; }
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

template<bool loopback> INLINE void bcast_send(u32 addr, u32 size, u32 niu, const WorkerRect &r, u32 sent, u32 val, u32 src, u32 peers) {
  u32 buf = MCAST_BUF, tid;
  auto *c = cmd_buf(niu, buf);
  c->ret.coord = r.coord; c->ctrl = r.ctrl | (loopback ? CTRL_BRCST_SRC_INCLUDE : 0u);
  if (r.excl) [[unlikely]] c->brcst_exclude = r.excl;
  if constexpr (loopback) WAIT_FAST(!before(read32(sent + 16), val * peers));
  if (size) {
    auto fifo = Q->fifo[niu][buf];
    c->packet_tag = 2u << 10;
    for (;;) {
      u32 n = min_v(size, NOC_MAX_BURST);
      c->set_range(src, addr, n); noc_push(niu, buf, fifo);
      if (!(size -= n)) break;
      addr += n; src += n;
    }
    Q->fifo[niu][buf] = fifo;
  }
  if (sent) {
    // A blocking multicast consumes its own release before reusing this slot.
    u32 at = MCAST_STAGE + niu * 16;
    if constexpr (loopback) tid = 2;
    else { write32(sent, val); at = flag_line(niu, buf, tid); }
    at += sent & 15u;
    write32(at, val); readback(at);
    c->set_range(at, sent, 4); c->packet_tag = tid << 10; noc_issue(niu, buf);
  }
  if (r.excl) [[unlikely]] c->brcst_exclude = 0;
}

template<bool loopback = false> static void broadcast(u32 addr, u32 size, u32 rect_niu, u32 sent, u32 val, u32 src = 0, u32 peers = 0) {
  u32 niu = (rect_niu >> 24) & 1u;
  WorkerRect r;
  if (rect_niu & RECT_ALL) {
    u32 active = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT))->active;
    if (active <= 1) {
      if (loopback && size && addr != src) { copy_l1(addr, src, size); fence(); }
      if (sent) write32(sent, val);
      return;
    }
    r = worker_rect(active, niu, 5);
  } else {
    u32 lo = rect_niu & 0xFFFu, hi = (rect_niu >> 12) & 0xFFFu;
    if (lo == hi && !loopback) { if (sent) write32(sent, val); return; }
    r = {niu ? ((hi << 12) | lo) : ((lo << 12) | hi), CTRL_WRITE | static_vc(5) | CTRL_BRCST_PACKET, 0};
  }
  bcast_send<loopback>(addr, size, niu, r, sent, val, loopback ? src : addr, peers);
}

INLINE void q_complete(const Transfer &t, u32 next) {
  Q->retired = next;
  if (t.rect) broadcast(t.local, t.size, t.rect, t.addr, t.val);
  else if (t.addr) { write32(t.addr, t.val); fence(); }
}

static __attribute__((noinline)) void q_retire() {
  u32 niu = Q->niu, r = Q->retired;
  while (r != Q->issued && !tbusy(r)) {
    Transfer &t = Q->e[r % QN];
    if (niu && t.rect) {
      fence(); if (!noc_initiated(1, READ_BUF, t.end)) break;
      fence(); if (tbusy(r)) break;
    } else if (before(Q->initiated, t.end)) {
      fence();
      u32 buf = niu ? WRITE_BUF : READ_BUF, left = noc_left(niu, buf);
      if (noc_ctrl_busy(niu, buf) || before(left, t.end)) break;
      Q->initiated = left; fence(); continue;
    }
    q_complete(t, ++r);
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
  t.end = end; t.addr = post_addr; t.val = post_val; Q->issued = n + 1; q_poll();
}

static COLD void wait_stage() { noc_drain(1, WRITE_BUF); wait_zero(outgoing_reg(1, Q->stage_tid)); }

static COLD void q_move(u32 write, u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  u32 niu = Q->niu;
  if (!((local ^ lo) & ((write || is_tile(hi)) ? 15u : 63u)))
    return noc_move_tid(niu, write, tid, 128, lo, hi, size, local, Q->port);
  if (!write && niu) wait_stage();
  while (size) {
    u32 n;
    if (!write) {
      u32 stage = niu ? WRITE_STAGE : READ_STAGE, sub = lo & 63u;
      n = min_v(size, READ_STAGE_SIZE - sub);
      noc_move_tid(niu, 0, tid, 0, lo - sub, hi, sub + n, stage, Q->port);
      noc_wait(niu, tid, 1);
      copy_l1(local, stage + sub, n);
    } else {
      u32 at = WRITE_STAGE + (lo & 15u);
      n = min_v(size, WRITE_STAGE_SIZE - 16);
      wait_stage(); copy_l1(at, local, n); readback((at + n - 1) & ~3u); fence();
      noc_move_tid(1, 1, tid, 0, lo, hi, n, at, Q->port);
      Q->stage_tid = tid;
    }
    local += n; size -= n; lo += n; hi += lo < n;
  }
  if (!write) fence();
}

// A blocking drain can wait for initiation while the transaction is in flight.
// A zero outstanding count alone is ambiguous until the command has left the FIFO.
static void drain() {
  u32 niu = Q->niu, r = Q->retired;
  while (r != Q->issued) {
    Transfer &t = Q->e[r % QN];
    noc_wait_tid(niu, niu && !t.rect ? WRITE_BUF : READ_BUF, QTID + r % QN, t.end);
    q_complete(t, ++r);
  }
  Q->initiated = Q->own->pushed;
  fence();
}
static COLD void q_wait_slot() { while (Q->issued - Q->retired == QN) q_retire(); }

static __attribute__((noinline)) void dram_rows(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local) {
  auto port = Q->stream;
  const u32 page_step = pitch >> 12, within_step = pitch & 4095u, fits = 4096 - size, counter = outstanding_reg(Q->niu, tid), banks = Q->banks;
  auto fifo = *Q->own;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  port.cmd->packet_tag = tid << 10; port.cmd->at_len_be = size;
  for (;;) {
    port.address(page, within, local, banks);
    if (within > fits) [[unlikely]] {
      u32 n0 = 4096 - within;
      port.cmd->at_len_be = n0; own_push(port.cmd, fifo);
      port.address(page + 1, 0, local + n0, banks);
      port.cmd->at_len_be = size - n0; own_push(port.cmd, fifo);
      port.cmd->at_len_be = size;
    } else own_push(port.cmd, fifo);
    if (!--rows) break;
    page += page_step;
    if ((within += within_step) >= 4096) { within -= 4096; page++; }
    local += size;
    if (!(rows & 63u)) while (read32(counter) > 96) {}
  }
  *Q->own = fifo;
}

static COLD void atomic_fetch_add(u32 niu, u32 addr, u32 coord, u32 response) {
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  c->ret.lo = response; c->ctrl = ATOMIC_CTRL | CTRL_RESP_MARKED;
  noc_issue_atomic(niu, addr, coord);
  c->ctrl = ATOMIC_CTRL; noc_drain(niu, ATOMIC_BUF); wait_zero(outstanding_reg(niu, 1));
}

extern "C" {

void fw_wait(u32 addr, u32 target) {
  if (!addr) { if (Q->retired != Q->issued) return drain(); fence(); return; }
  while (before(read32(addr), target)) [[unlikely]] { q_poll(); fence(); }
  fence();
}

void fw_atomic(u32 addr, u32 coord_niu, u32 response) {
  if (response) [[unlikely]] return atomic_fetch_add(coord_niu >> 24, addr, coord_niu & 0xFFFu, response);
  if (coord_niu >> 24) noc_issue_atomic(1, addr, coord_niu & 0xFFFu);
  else noc_issue_atomic(0, addr, coord_niu);
}

void fw_bcast(u32 addr, u32 size, u32 rect, u32 sent, u32 val) {
  broadcast(addr, size, rect, sent, val);
  if (size) { u32 niu = (rect >> 24) & 1u; noc_drain(niu, MCAST_BUF); wait_zero(outgoing_reg(niu, 2)); }
}

// L1 fan-out (size zero for a barrier). Send directly to every destination,
// including the root, and wait for loopback before returning to the producer.
void fw_mcast(u32 dst, u32 size, u32 rect, u32 flag, u32 val, u32 src, u32 peers) {
  broadcast<true>(dst, size, rect, flag, val, src, peers);
  WAIT_FAST(!before(read32(flag), val));
}

// NCRISC synchronous peer write. TID 5 and WRITE_BUF are independent of BRISC's
// read queue on NoC0. Wait for *remote* completion before signalling via NoC1;
// atomic and write packets are not ordered, even on the same VC.
void fw_put(u32 coord_niu, u32 dst, u32 src, u32 size, u32 counter, u32 credit) {
  u32 niu = coord_niu >> 24, coord = coord_niu & 0xfffu;
  auto *c = cmd_buf(niu, WRITE_BUF);
  c->set_write_vc();
  c->packet_tag = 5u << 10;
  c->ret.coord = coord;
  // A send needs one receive credit. Gather destinations are already armed.
  if (credit) WAIT_FAST(!before(read32(counter + 16), credit));
  auto &fifo = Q->fifo[niu][WRITE_BUF];
  while (size) {
    u32 n = min_v(size, NOC_MAX_BURST);
    c->set_range(src, dst, n);
    noc_push(niu, WRITE_BUF, fifo);
    size -= n; src += n; dst += n;
  }
  noc_drain(niu, WRITE_BUF);
  wait_zero(outstanding_reg(niu, 5));
  noc_issue_atomic(1, counter, coord);
}

void fw_send(u32 coord, u32 dst, u32 src, u32 size, u32 flag, u32 val) {
  if (Q->issued - Q->retired == QN) [[unlikely]] q_wait_slot();
  u32 n = Q->issued, stage = SEND_STAGE + (n % QN) * 16 + (flag & 15u);
  auto fifo = Q->fifo[1][WRITE_BUF];
  auto *c = cmd_buf(1, WRITE_BUF);
  if (flag) write32(stage, val);
  c->set_write_vc(); c->packet_tag = (QTID + n % QN) << 10; c->ret.coord = coord;
  while (size) {
    u32 k = min_v(size, NOC_MAX_BURST);
    c->set_range(src, dst, k); noc_push(1, WRITE_BUF, fifo);
    size -= k; src += k; dst += k;
  }
  if (flag) { readback(stage); c->set_range(stage, flag, 4); noc_push(1, WRITE_BUF, fifo); }
  Q->fifo[1][WRITE_BUF] = fifo; Q->e[n % QN].rect = 0; q_push(n, fifo.pushed, 0, 0);
}

static COLD void dma_slow(u32 lo, u32 hi, u32 local, u32 size_rows, u32 out, u32 val, u32 rect, u32 pitch) {
  u32 rows = pitch ? (size_rows >> 20) : 1u, size = pitch ? (size_rows & 0xFFFFFu) : size_rows;
  // BRISC may borrow NoC1 READ_BUF for a peer pull. Keep completion ordered
  // with its NoC0 queue; TID 6 is independent of NCRISC writes on NoC1.
  if (!pitch && !rect && !Q->niu && is_tile(hi) && (hi & (1u << 24))) {
    drain();
    noc_move_tid(1, 0, 6, 128, lo, hi, size, local);
    noc_drain(1, READ_BUF);
    wait_zero(outstanding_reg(1, 6));
    if (out) { write32(out, val); fence(); }
    return;
  }
  u32 n = Q->issued, tid = QTID + n % QN, niu = Q->niu;
  u32 write = (niu && rect) ? 0u : niu;
  if (rows && size) {
    if (rows > 1 && !(niu && rect) && (hi >> 31) && size <= 4096 && (!niu || size > 16) && !(((local ^ lo) | (pitch ^ size)) & Q->align))
      dram_rows(tid, lo, hi, size, rows, pitch, local);
    else for (u32 r = 0, cur = local; r < rows; r++, cur += size) {
      q_move(write, tid, lo, hi, size, cur); lo += pitch; hi += lo < pitch;
    }
  }
  Transfer &t = Q->e[n % QN];
  t.rect = rect; t.local = local; t.size = rows * size;
  q_push(n, rect ? Q->fifo[niu][READ_BUF].pushed : Q->own->pushed, out, val);
}

void fw_dma(u32 buf_ptr, u32 off, u32 local, u32 size_rows, u32 out, u32 val, u32 rect, u32 pitch) {
  u32 base = read32(buf_ptr), lo = base + off, hi = read32(buf_ptr + 4) + (lo < base);
  if (Q->issued - Q->retired == QN) [[unlikely]] q_wait_slot();
  if (pitch || (Q->niu && rect) || static_cast<s32>(hi) >= 0 || size_rows - 1 >= 128 * 4096 || ((local ^ lo) & Q->align)) [[unlikely]]
    return dma_slow(lo, hi, local, size_rows, out, val, rect, pitch);
  u32 n = Q->issued, tid = QTID + n % QN, banks = Q->banks, size = size_rows, at = local;
  if (size_rows <= 16) readback((local + size_rows - 1) & ~3u);
  auto port = Q->stream;
  auto fifo = *Q->own;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  port.cmd->packet_tag = tid << 10;
  for (;;) {
    u32 k = min_v(size, 4096u - within);
    port.address(page, within, at, banks); port.cmd->at_len_be = k; own_push(port.cmd, fifo);
    if (!(size -= k)) [[likely]] break;
    at += k; page++; within = 0;
  }
  *Q->own = fifo;
  Transfer &t = Q->e[n % QN];
  t.rect = rect; t.local = local; t.size = size_rows;
  q_push(n, fifo.pushed, out, val);
}

COLD void fw_exchange(u32 src, u32 dst, u32 size) {
  drain();
  u32 workers = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT))->active, links = read32(LINK_LINKS);
  u32 slot = links <= 1 ? read32(CORE_ID) : read32(LINK_RANK);
  u32 count = links <= 1 ? workers : (workers + links - 1 - read32(LINK_LANE)) / links;
  write32(EXCHANGE_STAGE + 16, 0);
  write_words(EXCHANGE_STAGE, src, dst | (read32(CORE_NOC) << 21), size, (count << 16) | (EXCHANGE_STAGE + 16));
  fence();
  noc_write(link_work(slot), read32(LINK_NOC), EXCHANGE_STAGE, 16);
  WAIT_FAST(read32(EXCHANGE_STAGE + 16) >= 1);
}

}  // extern "C"
