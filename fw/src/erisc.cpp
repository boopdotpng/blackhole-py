// ERISC1 TT-link forwarder (DRAM streaming & full-duplex worker L1 exchange).
#include "noc.hpp"
#include "link.hpp"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j _link_boot\n");

namespace {

constexpr u32 txq(u32 off) { return 0xFFB90000 + 2 * 0x1000 + off; }
constexpr u32 tid_of(u32 s) { return 8 + s; }
inline constexpr u32 TEMP = 0x10000;

INLINE void send(u32 src, u32 dst, u32 len) {
  do { (void)read32(txq(0x4)); } while ((read32(txq(0x8)) >> 16) & 1u);  // BH-55
  write32(txq(0x14), src);
  write32(txq(0x1C), dst);
  write32(txq(0x18), len);
  write32(txq(0x4), 1u << 1);
}

INLINE void finish(u32 buf, u32 tid, u32 end) {
  fence();
  while (!noc_initiated(1, buf, end)) {}
  wait_zero(outstanding_reg(1, tid));
}

void shift(u32 to, u32 from, u32 n) {
  for (u32 j = 0; j < n; j++) write8(to + j, read8(from + j));
  readback((to + n - 1) & ~3u);
  fence();
}

INLINE void move_slot(u32 wr, u32 s, u32 lo, u32 hi, u32 at, u32 n, u32 local) {
  if (dram_banks != 8 || (lo & 4095u) || n != LINK_BYTES || !(hi >> 31)) {
    noc_move(1, wr, tid_of(s), 0, lo, hi, at, n, local);
    return;
  }
  u32 page = ((lo >> 12) | ((hi & 255u) << 20)) + (at >> 12);
  u32 buf = wr ? WRITE_BUF : READ_BUF;
  auto *c = cmd_buf(1, buf);
  noc_room(1, buf, 4);
  c->packet_tag = tid_of(s) << 10;
  c->at_len_be = 4096;
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < 4; i++) {
    u32 off = dram_offset8(page + i), coord = dram_port(1, dram_bank8(page + i));
    if (wr) { c->ret_lo = off; c->ret_coord = coord; c->targ_lo = local + 4096 * i; }
    else    { c->targ_lo = off; c->targ_coord = coord; c->ret_lo = local + 4096 * i; }
    c->cmd_ctrl = 1;
  }
  Q->pushed[1][buf] += 4;
  Q->limit[1][buf] = Q->pushed[1][buf];
}

INLINE void send_slot(u32 s, u32 n) {
  if (n == LINK_BYTES) send(link_tx(s), link_rx(s), LINK_BYTES + 16);
  else {
    send(link_tx(s), link_rx(s), (n + 15u) & ~15u);
    send(link_ready(s), link_flag(s), 16);
  }
}

void transmit(u32 lo, u32 hi, u32 size, u32 first) {
  u32 end[LINK_SLOTS], issued = 0;
  for (u32 at = 0; at < size; at += LINK_BYTES) {
    while (issued < size && issued - at < ((lo & 63u) ? 1u : 3u) * LINK_BYTES) {
      u32 seq = first + issued / LINK_BYTES, s = link_slot(seq), n = min_v(size - issued, LINK_BYTES);
      WAIT_FAST(read32(link_credit(s)) == seq - LINK_SLOTS);
      move_slot(0, s, lo, hi, issued, n, (lo & 63u) ? TEMP + (lo & 63u) : link_tx(s));
      end[s] = Q->pushed[1][READ_BUF];
      write32(link_ready(s), seq);
      write32(link_ready(s) + 4, n);
      issued += LINK_BYTES;
    }
    u32 s = link_slot(first + at / LINK_BYTES), n = min_v(size - at, LINK_BYTES);
    finish(READ_BUF, tid_of(s), end[s]);
    if (lo & 63u) shift(link_tx(s), TEMP + (lo & 63u), n);
    send_slot(s, n);
  }
}

void transmit_pushed(u32 dma_coord, u32 size, u32 first) {
  u32 slots = (size + LINK_BYTES - 1) / LINK_BYTES, avail = 0;
  auto push_credits = [&](u32 base) {
    while (avail < slots && avail - base < LINK_SLOTS) {
      u32 aseq = first + avail, as = link_slot(aseq);
      if (read32(link_credit(as)) != aseq - LINK_SLOTS) break;
      noc_atomic_inc(1, DMA_LINK_CRED, dma_coord);
      avail++;
    }
  };
  for (u32 i = 0; i < slots; i++) {
    push_credits(i);
    u32 seq = first + i, s = link_slot(seq), n = min_v(size - i * LINK_BYTES, LINK_BYTES);
    u32 rdy = link_ready(s);
    while (read32(rdy) != seq || read32(rdy + 16) != seq || read32(rdy + 32) != seq || read32(rdy + 48) != seq) {
      push_credits(i);
      fence();
    }
    send_slot(s, n);
  }
  noc_drain(1, ATOMIC_BUF);
}

void receive(u32 lo, u32 hi, u32 size, u32 first) {
  u32 end[LINK_SLOTS], issued = 0;
  for (u32 at = 0; at < size; at += LINK_BYTES) {
    while (issued < size && issued - at < ((lo & 15u) ? 1u : 2u) * LINK_BYTES) {
      u32 seq = first + issued / LINK_BYTES, s = link_slot(seq), n = min_v(size - issued, LINK_BYTES);
      WAIT_FAST(read32(link_flag(s)) == seq && read32(link_flag(s) + 4) == n);
      if (lo & 15u) shift(TEMP + (lo & 15u), link_rx(s), n);
      move_slot(1, s, lo, hi, issued, n, (lo & 15u) ? TEMP + (lo & 15u) : link_rx(s));
      end[s] = Q->pushed[1][WRITE_BUF];
      issued += LINK_BYTES;
    }
    u32 s = link_slot(first + at / LINK_BYTES);
    finish(WRITE_BUF, tid_of(s), end[s]);
    send(link_flag(s), link_credit(s), 16);
  }
}

INLINE void worker_move(u32 wr, u32 tid, u32 remote, u32 coord, u32 local, u32 size) {
  u32 buf = wr ? WRITE_BUF : READ_BUF;
  auto *c = cmd_buf(1, buf);
  c->packet_tag = tid << 10;
  if (wr) { c->ret_coord = coord; c->targ_lo = local; c->ret_lo = remote; }
  else    { c->targ_coord = coord; c->targ_lo = remote; c->ret_lo = local; }
  c->at_len_be = size;
  c->cmd_ctrl = 1;
  Q->pushed[1][buf]++;
}

static_assert(LINK_SLOTS == 8, "exchange relies on the eight-slot pipeline");
void exchange(u32 (&next)[2]) {
  u32 workers = read32(link_work(0) + 12) >> 16, size = read32(link_work(0) + 8);
  u32 total = workers * ((size + LINK_BYTES - 1) / LINK_BYTES);
  u32 reads[LINK_SLOTS], writes[LINK_SLOTS], src = 0, dst = 0, at = 0, desc = link_work(0);
  struct Packet { u32 dst, n, last; } packet[LINK_SLOTS];
  for (u32 j = 0; j < total + 6; j++) {
    if (j < total) {
      if (!at) { WAIT_FAST(read32(desc)); src = read32(desc); dst = read32(desc + 4); }
      u32 seq = next[1] + j, s = link_slot(seq), n = min_v(size - at, LINK_BYTES);
      worker_move(0, tid_of(s), src + at, dst >> 21, link_tx(s), n);
      reads[s] = Q->pushed[1][READ_BUF];
      write32(link_ready(s), seq);
      packet[link_slot(j)] = {dst + at, n, at + n == size ? desc : 0u};
      if ((at += n) == size) { at = 0; desc += 16; }
    }
    if (j - 2 < total) {
      u32 seq = next[1] + j - 2, s = link_slot(seq), n = packet[link_slot(j - 2)].n;
      if (j - 2 < LINK_SLOTS) WAIT_FAST(read32(link_credit(s)) == seq - LINK_SLOTS);
      finish(READ_BUF, tid_of(s), reads[s]);
      send_slot(s, n);
    }
    if (j - 4 < total) {
      Packet p = packet[link_slot(j - 4)];
      u32 seq = next[0] + j - 4, s = link_slot(seq), coord = p.dst >> 21;
      WAIT_FAST(read32(link_flag(s)) == seq);
      worker_move(1, s, p.dst & 0x1FFFFFu, coord, link_rx(s), p.n);
      if (p.last) {
        u32 done = read32(p.last + 12) & 0xFFFFu;
        write32(p.last, 0);
        fence();
        worker_move(1, s, done, coord, LINK_BOX, 4);
      }
      writes[s] = Q->pushed[1][WRITE_BUF];
    }
    if (j - 6 < total) {
      u32 s = link_slot(next[0] + j - 6);
      finish(WRITE_BUF, s, writes[s]);
      if (j - 6 + LINK_SLOTS >= total) send(link_flag(s), link_credit(s), 16);
    }
  }
  noc_forget();
  next[0] += total;
  next[1] += total;
}

}  // namespace

extern "C" NORETURN _link_boot() {
  u32 b = read32(LINK_BOX + 8);
  dram_banks = (b == 7 || b == 8) ? b : DRAM_BANKS;
  noc_init(1);
  for (u32 i = 1; i <= LINK_SLOTS; i++) {
    write32(link_credit(link_slot(i)), i - LINK_SLOTS);
    write32(link_flag(link_slot(i)), 0);
  }
  u32 next[2] = {1, 1}, req = 0, next_req;
  write32(LINK_BOX + 12, next[1]);
  fence();
  write32(LINK_BOX + 4, FW_ABI_VERSION);
  fence();
  write32(LINK_BOX, 1);
  for (;;) {
    while ((next_req = read32(LINK_REQ)) == req) {
      if (read32(link_work(0))) { fence(); exchange(next); write32(LINK_BOX + 12, next[1]); fence(); }
      fence();
    }
    req = next_req;
    fence();
    u32 d0 = read32(LINK_DESC), tx = d0 & 1u, pushed = (d0 >> 2) & 1u;
    u32 lo = read32(LINK_DESC + 4), hi = read32(LINK_DESC + 8), size = read32(LINK_DESC + 12);
    if (pushed) transmit_pushed(lo, size, next[1]);
    else if (tx) transmit(lo, hi, size, next[1]);
    else         receive(lo, hi, size, next[0]);
    next[tx] += (size + LINK_BYTES - 1) / LINK_BYTES;
    if (tx) write32(LINK_BOX + 12, next[1]);
    fence();
    write32(LINK_DONE, req);
  }
}
