#include "noc.h"

const unsigned short dram_ports[DRAM_BANKS][3] = DRAM_PORT_COORDS;

void wait_zero(u32 counter) {
  while (read32(counter)) {}
  fence();
}

void noc_send(volatile u32 *c) {
  fence();
  c[CMD_CTRL] = 1;
  fence();
}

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

// Read (write=0) or write `size` bytes at NoC address hi:lo + offset: DRAM interleaved over the 8 banks in power-of-two
// pages (2 << 30 | log2(page) << 24 | upper address bits, see device.dram), one bank's DRAM (3 << 30 | bank,
// device.dram_bank), host memory, or this core's L1 (hi = 0). `cap` > 0 bounds this tid's transactions in flight.
void noc_move(u32 niu, u32 write, u32 lo, u32 hi, u32 offset, u32 size, u32 local, u32 tid, u32 cap) {
  lo += offset;
  hi += lo < offset;
  u32 dram = hi >> 31, bank_local = (hi >> 30) & 1, page = NOC_MAX_BURST, within = 0, bank = 0, port = 0, coord = hi;
  if (dram && bank_local) {
    bank = hi & 7;
    port = (lo >> 14) % 3;
    hi = 0;
    coord = dram_ports[bank][port];
  } else if (dram) {
    u32 shift = hi >> 24 & 63, index = lo >> shift | (hi & 0xFFFFFF) << (32 - shift);
    page = 1u << shift;
    within = lo & (page - 1);
    bank = index & 7;
    port = (index >> 3) % 3;
    lo = index >> 3 << shift;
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
      if (++bank == DRAM_BANKS) {
        bank = 0;
        lo += page;
        if (++port == 3) port = 0;
      }
      coord = dram_ports[bank][port];
    }
  }
}

void noc_wait(u32 niu, u32 tid, u32 acked) {
  noc_wait_idle(CMD_BUF(niu, READ_BUF));
  noc_wait_idle(CMD_BUF(niu, WRITE_BUF));
  wait_zero(OUTGOING(niu, tid));
  if (acked) wait_zero(OUTSTANDING(niu, tid));
}

// Synchronous NoC0 transfers (tid 0 reads, tid 5 writes)
void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local) {
  noc_move(0, 0, lo, hi, offset, size, local, 0, 0);
  noc_wait(0, 0, 1);
}

void noc_write(u32 lo, u32 hi, u32 local, u32 size) {
  noc_move(0, 1, lo, hi, 0, size, local, 5, 0);
  noc_wait(0, 5, 1);
}

// Posted `*remote += 1` on tile `coord`; returns once the command buffer took it.
void noc_atomic_inc(u32 niu, u32 remote, u32 coord) {
  volatile u32 *c = CMD_BUF(niu, ATOMIC_BUF);
  noc_wait_idle(c);
  c[TARG_LO] = remote; c[TARG_MID] = 0; c[TARG_COORD] = coord;
  c[PACKET_TAG] = 1 << 10;
  c[CTRL] = 1 | STATIC_VC(1);
  c[AT_LEN_BE] = 1 << 12 | 31 << 2;
  c[AT_LEN_BE_1] = 0; c[AT_DATA] = 1; c[BRCST_EXCLUDE] = 0;
  noc_send(c);
  noc_wait_idle(c);
}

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

// PKT_WAIT, PKT_SIGNAL and PKT_TIMESTAMP (hw.h). A NoC read keeps its address's offset in a 64-byte word and a write in a
// 16-byte word, so the u64 is staged at that offset in scratch (reads) or scratch + 64 (writes).
void queue_packet(const u32 *p, u32 scratch) {
  u32 lo = p[2], hi = p[3];
  if (p[0] == PKT_WAIT) {
    u32 stage = scratch + (lo & 63);
    for (;;) {
      noc_read(lo, hi, 0, 8, stage);
      u32 vlo = read32(stage), vhi = read32(stage + 4);
      if ((p[1] & 1) ? (vlo == p[4] && vhi == p[5]) : (vhi > p[5] || (vhi == p[5] && vlo >= p[4]))) return;
      spin(POLL_BACKOFF);
    }
  }
  if (p[0] == PKT_SIGNAL || p[0] == PKT_TIMESTAMP) {
    u32 stamp = p[0] == PKT_TIMESTAMP, stage = scratch + 64 + (lo & 15);
    write32(stage, stamp ? read32(WALL_CLOCK_L) : p[4]);
    write32(stage + 4, stamp ? read32(WALL_CLOCK_H) : p[5]);
    fence();
    noc_write(lo, hi, stage, 8);
  }
}

// Retire the ring's command buffers in order: read each into `stage`, `chunk` bytes at a time, and run its packets. `idle`
// (if any) runs while the ring is empty.
NORETURN queue_run(u32 ring, u32 stage, u32 chunk, void (*packet)(const u32 *p), void (*idle)(void)) {
  write32(QUEUE_RPTR, 0);
  fence();
  write32(QUEUE_READY, 1);
  fence();
  for (u32 retired = 0;;) {
    while (read32(QUEUE_WPTR) == retired) {
      if (idle) idle();
      fence();
    }
    fence();
    u32 seq = ++retired, entry = ring + (seq % QUEUE_DEPTH) * QUEUE_ENTRY_BYTES;
    u32 lo = read32(entry), hi = read32(entry + 4), bytes = read32(entry + 8);
    for (u32 off = 0; off < bytes; off += chunk) {
      u32 n = MIN(bytes - off, chunk);
      noc_read(lo, hi, off, n, stage);
      for (u32 at = 0; at < n; at += PKT_BYTES) packet((const u32 *)(stage + at));
    }
    fence();
    write32(QUEUE_RPTR, seq);
    fence();
  }
}
