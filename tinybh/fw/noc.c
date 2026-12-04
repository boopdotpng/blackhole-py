#include "noc.h"

static const unsigned short dram_ports[DRAM_BANKS][3] = DRAM_PORT_COORDS;
#ifndef BANKS
#define BANKS 8
#endif
_Static_assert(BANKS == 7 || BANKS == 8, "Blackhole has 8 DRAM banks (7 on p100a)");

void wait_zero(u32 counter) {
  while (read32(counter)) {}
  fence();
}

void noc_send(volatile u32 *c) {
  fence();
  c[CMD_CTRL] = 1;
  fence();
}

// The core's stores to one NIU stay in order, so the command registers are written before the send without a fence
// (as tt-metal does; a fence each side costs ~16 cycles per request). The caller fences any L1 store the transfer reads.
void noc_send_fast(volatile u32 *c) { c[CMD_CTRL] = 1; }

void noc_wait_idle(volatile u32 *c) { while (c[CMD_CTRL]) {} }

u32 noc_coord(u32 niu) { return read32(NODE_ID(niu)) & 0xFFF; }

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
// (see device.dram). `cap` > 0 bounds this tid's transactions in flight; `rot` rotates the first DRAM port (0..2) so
// cores reading the same pages spread over a bank's three NoC endpoints.
void noc_move(u32 niu, u32 write, u32 lo, u32 hi, u32 offset, u32 size, u32 local, u32 tid, u32 cap, u32 rot) {
  lo += offset;
  hi += lo < offset;
  u32 dram = hi >> 31, bank_local = (hi >> 30) & 1, page = NOC_MAX_BURST, within = 0, bank = 0, port = 0, coord = hi;
  if (dram && bank_local) {
    bank = hi & 7;
    port = ((lo >> 14) + rot) % 3;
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
    port = (stripe + rot) % 3;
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
  noc_wait_idle(c);
  c[PACKET_TAG] = tid << 10;
  for (u32 done = 0; done < size;) {
    u32 chunk = MIN(size - done, page - within);
    if (cap) while (read32(out_reg) >= cap) {}
    noc_wait_idle(c);
    if (write) { c[TARG_LO] = local + done; c[RET_LO] = lo + within; c[RET_MID] = hi; c[RET_COORD] = coord; }
    else { c[TARG_LO] = lo + within; c[TARG_MID] = hi; c[TARG_COORD] = coord; c[RET_LO] = local + done; }
    c[AT_LEN_BE] = chunk;
    noc_send(c);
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

// noc_move for the common case, interleaved DRAM with a power-of-two page over 8 banks (hi = 2 << 30 | shift << 24 |
// upper address bits), decoded with shifts and masks; per request only the registers that change are written.
// Returns 0 (and does nothing) for any other address, which goes through noc_move.
u32 noc_move_dram(u32 niu, u32 write, u32 lo, u32 hi, u32 size, u32 local, u32 tid, u32 cap, u32 rot) {
  u32 shift = hi >> 24 & 63;
  if (BANKS != 8 || hi >> 30 != 2 || !shift) return 0;
  u32 page = 1u << shift, index = lo >> shift | (hi & 0xFFFFFF) << (32 - shift);
  u32 within = lo & (page - 1), bank = index & 7, stripe = index >> 3, port = (stripe + rot) % 3;
  u32 addr = stripe << shift, tag = tid << 10;
  volatile u32 *c = CMD_BUF(niu, write ? WRITE_BUF : READ_BUF);
  for (u32 issued = 0;; issued++) {
    u32 n = MIN(size, page - within), coord = dram_ports[bank][port];
    if (issued >= cap) while (read32(OUTSTANDING(niu, tid)) >= cap) {}   // only a long transfer polls the cap
    noc_wait_idle(c);
    c[PACKET_TAG] = tag;
    if (write) { c[TARG_LO] = local; c[RET_LO] = addr + within; c[RET_MID] = 0; c[RET_COORD] = coord; }
    else { c[TARG_LO] = addr + within; c[TARG_MID] = 0; c[TARG_COORD] = coord; c[RET_LO] = local; }
    c[AT_LEN_BE] = n;
    noc_send_fast(c);
    if (!(size -= n)) return 1;
    local += n; within = 0;
    if (++bank == 8) { bank = 0; addr += page; if (++port == 3) port = 0; }
  }
}

void noc_move_paced(u32 niu, u32 write, u32 lo, u32 hi, u32 offset, u32 size, u32 local, u32 tid, u32 cap) {
  noc_move(niu, write, lo, hi, offset, size, local, tid, cap, 0);
}

void noc_wait(u32 niu, u32 tid, u32 acked) {
  noc_wait_idle(CMD_BUF(niu, READ_BUF));
  noc_wait_idle(CMD_BUF(niu, WRITE_BUF));
  wait_zero(OUTGOING(niu, tid));
  if (acked) wait_zero(OUTSTANDING(niu, tid));
}

void noc_write(u32 niu, u32 lo, u32 hi, u32 local, u32 size) {
  noc_move_paced(niu, 1, lo, hi, 0, size, local, 5, 0);
  noc_wait(niu, 5, 1);
}

// Posted `*remote += delta` on tile `coord`; returns once the command buffer took it.
void noc_atomic_add(u32 niu, u32 remote, u32 coord, u32 delta, u32 tid) {
  volatile u32 *c = CMD_BUF(niu, ATOMIC_BUF);
  noc_wait_idle(c);
  c[TARG_LO] = remote; c[TARG_MID] = 0; c[TARG_COORD] = coord;
  c[PACKET_TAG] = tid << 10;
  c[CTRL] = 1 | STATIC_VC(1);
  c[AT_LEN_BE] = 1 << 12 | 31 << 2;
  c[AT_LEN_BE_1] = 0; c[AT_DATA] = delta; c[BRCST_EXCLUDE] = 0;
  noc_send(c);
  noc_wait_idle(c);
}

void noc_atomic_inc(u32 niu, u32 remote, u32 coord) { noc_atomic_add(niu, remote, coord, 1, 1); }

// Send bytes from the CP to a physical NoC0 rectangle (c0 << 12 | c1) of worker tiles, minus the NOC_BRCST_EXCLUDE
// quadrant `exclude`: unicast when c0 == c1, non-self-including multicast otherwise, on STATIC_VC(5). The NoC orders two
// writes at the receiver only where their bytes overlap, so anything a later write publishes must be sent `acked` and
// waited for (noc_wait_acks) first: every receiving tile acks each packet. Returns the number of packets.
u32 noc_send_rect(u32 niu, u32 local, u32 remote, u32 phys_rect, u32 exclude, u32 size, u32 tid, u32 acked) {
  u32 c0 = (phys_rect >> 12) & 0xFFF, c1 = phys_rect & 0xFFF, packets = 0;
  u32 brcst = c0 != c1, self = noc_coord(niu);
  volatile u32 *c = CMD_BUF(niu, brcst ? MCAST_BUF : WRITE_BUF);
  for (u32 done = 0; done < size; done += NOC_MAX_BURST, packets++) {
    if (brcst) while (read32(OUTGOING(niu, tid)) > 128) {}
    noc_wait_idle(c);
    c[TARG_LO] = local + done; c[TARG_MID] = 0; c[TARG_COORD] = self;
    c[RET_LO] = remote + done; c[RET_MID] = 0; c[RET_COORD] = brcst ? phys_rect : c0;
    c[PACKET_TAG] = tid << 10;
    c[CTRL] = CTRL_WRITE | (brcst ? CTRL_BRCST_PACKET : 0) | (acked ? CTRL_RESP_MARKED : 0) | STATIC_VC(5);
    c[AT_LEN_BE] = MIN(size - done, NOC_MAX_BURST);
    c[AT_LEN_BE_1] = 0; c[AT_DATA] = 0; c[BRCST_EXCLUDE] = brcst ? exclude : 0;
    noc_send(c);
  }
  return packets;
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
  noc_wait_idle(CMD_BUF(niu, MCAST_BUF));
  noc_wait_idle(CMD_BUF(niu, WRITE_BUF));
  wait_zero(OUTGOING(niu, tid));
}
