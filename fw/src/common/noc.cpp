#include "noc.hpp"

const u16 dram_ports[DRAM_BANKS][3] = {
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1},
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552},
};
u32 dram_banks = DRAM_BANKS;

COLD void noc_forget() {
  #pragma clang loop unroll(full)
  for (u32 niu = 0; niu < 2; niu++)
    #pragma clang loop unroll(full)
    for (u32 buf = 0; buf < 4; buf++) Q->fifo[niu][buf].forget();
}

// SYS-1419: each DRAM bank endpoint belongs to one NoC (0 -> NoC0, 1 -> NoC1, 2 -> whichever needs it more).
COLD void q_ports(u32 niu, u32 reads) {
  u32 half = (reads != 0) != niu ? 2u : niu;
#ifdef WORKER_FW
  u32 parity = read32(CORE_ID) & 1u;
#else
  u32 parity = 0u;
#endif
  #pragma clang loop unroll(disable)
  for (u32 i = 0; i < 16; i++) {
    // Stagger the two ports across pairs of banks and worker parity so
    // power-of-2 aligned slices do not switch ports in lockstep.
    bool alternate = ((i >> 3) ^ ((i >> 1) & 1u) ^ parity) & 1u;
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
#ifdef WORKER_FW
  a->ret.mid = 0; a->ret.coord = self;
#endif
  a->targ.mid = 0; a->packet_tag = 1u << 10; a->ctrl = ATOMIC_CTRL;
  a->at_len_be = ATOMIC_ADD; a->at_len_be_1 = 0; a->at_data = 1; a->brcst_exclude = 0;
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
  noc_issue_atomic(niu, remote, coord);
}

static u32 noc_raw_coord(u32 niu, u32 tab_off, u32 v) {
  return (read32(noc_regs(niu) + tab_off + (v / 6) * 4) >> ((v % 6) * 5)) & 31u;
}

WorkerRect worker_rect(u32 workers, u32 niu, u32 vc) {
  return multicast_rect<noc_raw_coord>(workers, niu, vc);
}
