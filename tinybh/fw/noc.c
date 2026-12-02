#include "noc.h"

static const unsigned short dram_ports[DRAM_BANKS][3] = DRAM_PORT_COORDS;
#ifndef BANKS
#define BANKS 8
#endif
_Static_assert(BANKS == 7 || BANKS == 8, "Blackhole has 8 DRAM banks (7 on p100a)");

static void wait_zero(u32 counter) {
  while (read32(counter)) {}
  fence();
}

static void send(volatile u32 *c) {
  fence();
  c[CMD_CTRL] = 1;
  fence();
}

static void wait_idle(volatile u32 *c) { while (c[CMD_CTRL]) {} }

static u32 noc_coord(u32 niu) { return read32(NODE_ID(niu)) & 0xFFF; }

void noc_init(u32 niu) {
  write32(NOC_REGS(niu) + NOC_CLEAR_OUTSTANDING, 0xFFFF);  // system firmware leaves tid 0 counts behind
  volatile u32 *r = CMD_BUF(niu, READ_BUF), *w = CMD_BUF(niu, WRITE_BUF);
  u32 self = noc_coord(niu);
  r[RET_MID] = 0; r[RET_COORD] = self; r[CTRL] = CTRL_RESP_MARKED | STATIC_VC(1);
  w[TARG_MID] = 0; w[TARG_COORD] = self; w[CTRL] = CTRL_WRITE | CTRL_RESP_MARKED | STATIC_VC(1);
  r[AT_LEN_BE_1] = w[AT_LEN_BE_1] = 0;
  r[AT_DATA] = w[AT_DATA] = 0;
  r[BRCST_EXCLUDE] = w[BRCST_EXCLUDE] = 0;
}

// Read (write=0) or write `size` bytes at host/DRAM address hi:lo + offset; DRAM addresses are bank-interleaved
// (see device.dram). `cap` > 0 bounds this tid's transactions in flight.
void noc_move_paced(u32 niu, u32 write, u32 lo, u32 hi, u32 offset, u32 size, u32 local, u32 tid, u32 cap) {
  lo += offset;
  hi += lo < offset;
  u32 dram = hi >> 31, bank_local = (hi >> 30) & 1, page = NOC_MAX_BURST, within = 0, bank = 0, port = 0, coord = hi;
  if (dram && bank_local) {
    bank = hi & 7;
    port = (lo >> 14) % 3;
    hi = 0;
    coord = dram_ports[bank][port];
  } else if (dram) {
    u32 shift = hi >> 24 & 63, index;
    if (shift) {
      index = lo >> shift | (hi & 0xFFFFFF) << (32 - shift);
      page = 1u << shift;
      within = lo & (page - 1);
    } else {
      u32 upper = hi & 0xFFFF;
      page = ((hi >> 16 & 255) + 1) * 64;
      u32 rem = lo % page + upper * (0xFFFFFFFFu % page + 1);
      index = lo / page + upper * (0xFFFFFFFFu / page) + rem / page;
      within = rem % page;
    }
    bank = index % BANKS;
    u32 stripe = index / BANKS;
    port = stripe % 3;
    lo = stripe * page;
    hi = 0;
    coord = dram_ports[bank][port];
  } else if (hi >> 28) {
    coord = PCIE_COORD;
  } else {
    hi = 0;
  }
  volatile u32 *c = CMD_BUF(niu, write ? WRITE_BUF : READ_BUF);
  u32 out_reg = OUTSTANDING(niu, tid);
  wait_idle(c);
  c[PACKET_TAG] = tid << 10;
  for (u32 done = 0; done < size;) {
    u32 chunk = MIN(size - done, page - within);
    if (cap) while (read32(out_reg) >= cap) {}
    wait_idle(c);
    if (write) { c[TARG_LO] = local + done; c[RET_LO] = lo + within; c[RET_MID] = hi; c[RET_COORD] = coord; }
    else { c[TARG_LO] = lo + within; c[TARG_MID] = hi; c[TARG_COORD] = coord; c[RET_LO] = local + done; }
    c[AT_LEN_BE] = chunk;
    send(c);
    done += chunk;
    if (!dram) {
      lo += chunk;
      hi += lo < chunk;
    } else if (bank_local) {
      lo += chunk;
      if (++port == 3) port = 0;
      coord = dram_ports[bank][port];
    } else if ((within += chunk) == page) {
      within = 0;
      if (++bank == BANKS) {
        bank = 0;
        lo += page;
        if (++port == 3) port = 0;
      }
      coord = dram_ports[bank][port];
    }
  }
}

void noc_wait(u32 niu, u32 tid, u32 acked) {
  wait_idle(CMD_BUF(niu, READ_BUF));
  wait_idle(CMD_BUF(niu, WRITE_BUF));
  wait_zero(OUTGOING(niu, tid));
  if (acked) wait_zero(OUTSTANDING(niu, tid));
}

void noc_write(u32 niu, u32 lo, u32 hi, u32 local, u32 size) {
  noc_move_paced(niu, 1, lo, hi, 0, size, local, 5, 0);
  noc_wait(niu, 5, 1);
}

void noc_atomic_inc(u32 niu, u32 remote, u32 coord) {
  volatile u32 *c = CMD_BUF(niu, ATOMIC_BUF);
  wait_idle(c);
  c[TARG_LO] = remote; c[TARG_MID] = 0; c[TARG_COORD] = coord;
  c[PACKET_TAG] = 1 << 10;
  c[CTRL] = 1 | STATIC_VC(1);
  c[AT_LEN_BE] = 1 << 12 | 31 << 2;
  c[AT_LEN_BE_1] = 0; c[AT_DATA] = 1; c[BRCST_EXCLUDE] = 0;
  send(c);
  wait_idle(c);
}

// Send bytes from the CP (outside worker rects) to a physical NoC0 rectangle (c0 << 12 | c1) of worker tiles:
// unicast when c0 == c1, non-self-including multicast otherwise, on STATIC_VC(5). The NoC orders two writes at
// the receiver only where their bytes overlap, so anything a later write publishes must be sent `acked` and
// waited for (noc_wait_acks) first. Returns the number of acks to expect.
u32 noc_send_rect(u32 niu, u32 local, u32 remote, u32 phys_rect, u32 size, u32 tid, u32 acked) {
  u32 c0 = (phys_rect >> 12) & 0xFFF, c1 = phys_rect & 0xFFF, packets = 0;
  u32 tiles = ((c1 & 63) - (c0 & 63) + 1) * ((c1 >> 6) - (c0 >> 6) + 1);
  u32 brcst = c0 != c1, self = noc_coord(niu);
  volatile u32 *c = CMD_BUF(niu, brcst ? MCAST_BUF : WRITE_BUF);
  for (u32 done = 0; done < size; done += NOC_MAX_BURST, packets++) {
    if (brcst) while (read32(OUTGOING(niu, tid)) > 128) {}
    wait_idle(c);
    c[TARG_LO] = local + done; c[TARG_MID] = 0; c[TARG_COORD] = self;
    c[RET_LO] = remote + done; c[RET_MID] = 0; c[RET_COORD] = brcst ? phys_rect : c0;
    c[PACKET_TAG] = tid << 10;
    c[CTRL] = CTRL_WRITE | (brcst ? CTRL_BRCST_PACKET : 0) | (acked ? CTRL_RESP_MARKED : 0) | STATIC_VC(5);
    c[AT_LEN_BE] = MIN(size - done, NOC_MAX_BURST);
    c[AT_LEN_BE_1] = 0; c[AT_DATA] = 0; c[BRCST_EXCLUDE] = 0;
    send(c);
  }
  return acked ? packets * tiles : 0;
}

u32 noc_acks(u32 niu) { return read32(NOC_REGS(niu) + NOC_WR_ACK_RECEIVED); }

// Wait for `expect` acks counted from `before` (a noc_acks() value), then clear the tid's wrapped counter.
void noc_wait_acks(u32 niu, u32 tid, u32 before, u32 expect) {
  while (noc_acks(niu) - before < expect) {}
  write32(NOC_REGS(niu) + NOC_CLEAR_OUTSTANDING, 1u << tid);
  fence();
}

// The source buffer may be reused once this returns.
void noc_send_rect_flush(u32 niu, u32 tid) {
  wait_idle(CMD_BUF(niu, MCAST_BUF));
  wait_idle(CMD_BUF(niu, WRITE_BUF));
  wait_zero(OUTGOING(niu, tid));
}
