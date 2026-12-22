// ERISC1 forwarder (from eth/e1_fwd.c). ERISC0 and the vendor link
// configuration stay live. TXQ2 delivers FLAG after the associated data.
#include "noc.h"
#include "link.h"

#define TXQ(off) (0xFFB90000 + 2 * 0x1000 + (off))

INLINE void send(u32 src, u32 dst, u32 len) {
  // BH-55: touch CMD before polling STATUS.cmd_ongoing.
  do { (void)read32(TXQ(0x4)); } while (read32(TXQ(0x8)) >> 16 & 1);
  write32(TXQ(0x14), src);
  write32(TXQ(0x1C), dst);
  write32(TXQ(0x18), len);
  write32(TXQ(0x4), 1 << 1);
}

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j _link_boot\n");

// The vendor base firmware owns NoC0. ERISC1 streams between DRAM
// and its own L1 over NoC1, with one transaction ID per ring slot.
#define TID(s) (8 + (s))
#define TEMP 0x10000

INLINE void finish(u32 buf, u32 tid, u32 end) {
  fence();
  while (!noc_initiated(1, buf, end)) {}
  wait_zero(OUTSTANDING(1, tid));
}

static void shift(u32 to, u32 from, u32 n) {
  for (u32 j = 0; j < n; j++) write8(to + j, read8(from + j));
  readback((to + n - 1) & ~3u);
  fence();
}

// A full, page-aligned slot on 8-bank cards needs four DRAM requests. Reserve the
// initiator FIFO once and only rewrite fields that vary by page.
INLINE void move_slot(u32 wr, u32 s, u32 lo, u32 hi, u32 at, u32 n, u32 local) {
  if (dram_banks != 8 || (lo & 4095) || n != LINK_BYTES || !(hi >> 31)) {
    noc_move(FLAGS(1, wr, TID(s), 0), lo, hi, at, n, local);
    return;
  }
  u32 page = ((lo >> 12) | ((hi & 255) << 20)) + (at >> 12);
  u32 buf = wr ? WRITE_BUF : READ_BUF, remote = wr ? RET_LO : TARG_LO;
  volatile u32 *c = CMD_BUF(1, buf);
  noc_room(1, buf, 4);
  c[PACKET_TAG] = TID(s) << 10;
  c[AT_LEN_BE] = 4096;
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < 4; i++) {
    c[remote] = dram_offset(page + i);
    c[remote + 2] = dram_port(1, dram_bank(page + i));
    c[wr ? TARG_LO : RET_LO] = local + 4096 * i;
    c[CMD_CTRL] = 1;
  }
  Q->pushed[1][buf] += 4;
  Q->limit[1][buf] = Q->pushed[1][buf];
}

INLINE void send_slot(u32 s, u32 n) {
  // Append the trailer to a full slot in the same TXQ command. A short
  // tail sends it separately so it still lands at the fixed flag address.
  if (n == LINK_BYTES) send(LINK_TX(s), LINK_RX(s), LINK_BYTES + 16);
  else {
    send(LINK_TX(s), LINK_RX(s), (n + 15) & ~15u);
    send(LINK_READY(s), LINK_FLAG(s), 16);
  }
}

// Keep three reads and two writes in flight. The remaining slots cover
// the wire round trip. Misaligned copies share TEMP and run one at a time.
static void transmit(u32 lo, u32 hi, u32 size, u32 first) {
  u32 end[LINK_SLOTS], issued = 0;
  for (u32 at = 0; at < size; at += LINK_BYTES) {
    while (issued < size && issued - at < (lo & 63 ? 1 : 3) * LINK_BYTES) {
      u32 seq = first + issued / LINK_BYTES, s = LINK_SLOT(seq), n = MIN(size - issued, LINK_BYTES);
      WAIT_FAST(read32(LINK_CREDIT(s)) == seq - LINK_SLOTS);
      move_slot(0, s, lo, hi, issued, n, lo & 63 ? TEMP + (lo & 63) : LINK_TX(s));
      end[s] = Q->pushed[1][READ_BUF];
      write32(LINK_READY(s), seq);
      write32(LINK_READY(s) + 4, n);
      issued += LINK_BYTES;
    }
    u32 s = LINK_SLOT(first + at / LINK_BYTES), n = MIN(size - at, LINK_BYTES);
    finish(READ_BUF, TID(s), end[s]);
    if (lo & 63) shift(LINK_TX(s), TEMP + (lo & 63), n);
    send_slot(s, n);
  }
}

static void receive(u32 lo, u32 hi, u32 size, u32 first) {
  u32 end[LINK_SLOTS], issued = 0;
  for (u32 at = 0; at < size; at += LINK_BYTES) {
    while (issued < size && issued - at < (lo & 15 ? 1 : 2) * LINK_BYTES) {
      u32 seq = first + issued / LINK_BYTES, s = LINK_SLOT(seq), n = MIN(size - issued, LINK_BYTES);
      WAIT_FAST(read32(LINK_FLAG(s)) == seq && read32(LINK_FLAG(s) + 4) == n);
      if (lo & 15) shift(TEMP + (lo & 15), LINK_RX(s), n);
      move_slot(1, s, lo, hi, issued, n, lo & 15 ? TEMP + (lo & 15) : LINK_RX(s));
      end[s] = Q->pushed[1][WRITE_BUF];
      issued += LINK_BYTES;
    }
    u32 s = LINK_SLOT(first + at / LINK_BYTES);
    finish(WRITE_BUF, TID(s), end[s]);
    send(LINK_FLAG(s), LINK_CREDIT(s), 16);
  }
}

// One worker request fits a single NoC burst. Both initiators already
// have the local coordinate, VC, and upper address words set by noc_init.
INLINE void worker_move(u32 wr, u32 tid, u32 remote, u32 coord, u32 local, u32 size) {
  u32 buf = wr ? WRITE_BUF : READ_BUF;
  volatile u32 *c = CMD_BUF(1, buf);
  c[PACKET_TAG] = tid << 10;
  c[wr ? RET_COORD : TARG_COORD] = coord;
  c[TARG_LO] = wr ? local : remote;
  c[RET_LO] = wr ? remote : local;
  c[AT_LEN_BE] = size;
  // The preceding operation drained both FIFOs. We retire after
  // two more slots, so at most 3 reads and 6 writes can be queued.
  c[CMD_CTRL] = 1;
  Q->pushed[1][buf]++;
}

// Each side sends at most three packets ahead of the last RX it saw,
// and retires RX k-5 before sending k. Thus before the peer sends k+8
// it has seen our k+5, which implies we retired k. Explicit credits
// only have to cross the boundaries with other exchanges / DRAM copies.
_Static_assert(LINK_SLOTS == 8, "exchange relies on the eight-slot pipeline");
static void exchange(u32 *next) {
  u32 workers = read32(LINK_WORK(0) + 12) >> 16, size = read32(LINK_WORK(0) + 8);
  u32 total = workers * ((size + LINK_BYTES - 1) / LINK_BYTES);
  u32 reads[LINK_SLOTS], writes[LINK_SLOTS], src = 0, dst = 0, at = 0, desc = LINK_WORK(0);
  struct Packet { u32 dst, n, last; } packet[LINK_SLOTS];
  for (u32 j = 0; j < total + 6; j++) {
    if (j < total) {
      if (!at) {
        WAIT_FAST(read32(desc));
        src = read32(desc);
        dst = read32(desc + 4);
      }
      u32 seq = next[1] + j, s = LINK_SLOT(seq), n = MIN(size - at, LINK_BYTES);
      worker_move(0, TID(s), src + at, dst >> 21, LINK_TX(s), n);
      reads[s] = Q->pushed[1][READ_BUF];
      write32(LINK_READY(s), seq);
      packet[LINK_SLOT(j)] = (struct Packet){dst + at, n, at + n == size ? desc : 0};
      at += n;
      if (at == size) { at = 0; desc += 16; }
    }
    if (j - 2 < total) {
      u32 seq = next[1] + j - 2, s = LINK_SLOT(seq), n = packet[LINK_SLOT(j - 2)].n;
      if (j - 2 < LINK_SLOTS) WAIT_FAST(read32(LINK_CREDIT(s)) == seq - LINK_SLOTS);
      finish(READ_BUF, TID(s), reads[s]);
      send_slot(s, n);
    }
    if (j - 4 < total) {
      struct Packet p = packet[LINK_SLOT(j - 4)];
      u32 seq = next[0] + j - 4, s = LINK_SLOT(seq), coord = p.dst >> 21;
      WAIT_FAST(read32(LINK_FLAG(s)) == seq);
      worker_move(1, s, p.dst & 0x1fffff, coord, LINK_RX(s), p.n);
      if (p.last) {
        // Same static VC and target as the payload. The worker can
        // reuse both buffers and its descriptor once it sees this 1.
        u32 done = read32(p.last + 12) & 0xffff;
        write32(p.last, 0);
        fence();
        worker_move(1, s, done, coord, LINK_BOX, 4);
      }
      writes[s] = Q->pushed[1][WRITE_BUF];
    }
    if (j - 6 < total) {
      u32 s = LINK_SLOT(next[0] + j - 6);
      finish(WRITE_BUF, s, writes[s]);
      if (j - 6 + LINK_SLOTS >= total) send(LINK_FLAG(s), LINK_CREDIT(s), 16);
    }
  }
  noc_forget();
  next[0] += total;
  next[1] += total;
}

NORETURN _link_boot(void) {
  u32 b = read32(LINK_BOX + 8);
  dram_banks = (b == 7 || b == 8) ? b : DRAM_BANKS;
  noc_init(1);
  for (u32 i = 1; i <= LINK_SLOTS; i++) {
    write32(LINK_CREDIT(LINK_SLOT(i)), i - LINK_SLOTS);
    write32(LINK_FLAG(LINK_SLOT(i)), 0);
  }
  fence();
  write32(LINK_BOX + 4, 1);  // worker exchange ABI
  fence();
  write32(LINK_BOX, 1);
  u32 next[2] = {1, 1}, req = 0, next_req;
  for (;;) {
    while ((next_req = read32(LINK_REQ)) == req) {
      if (read32(LINK_WORK(0))) { fence(); exchange(next); }
      fence();
    }
    req = next_req;
    fence();
    u32 tx = read32(LINK_DESC) & 1, lo = read32(LINK_DESC + 4), hi = read32(LINK_DESC + 8), size = read32(LINK_DESC + 12);
    if (tx) transmit(lo, hi, size, next[1]);
    else receive(lo, hi, size, next[0]);
    next[tx] += (size + LINK_BYTES - 1) / LINK_BYTES;
    fence();
    write32(LINK_DONE, req);
  }
}
