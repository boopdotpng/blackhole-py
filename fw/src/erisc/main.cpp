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

template <CmdBufIdx Buf>
INLINE void move_slot(u32 s, u32 lo, u32 hi, u32 at, u32 n, u32 local) {
  if (dram_banks != 8 || (lo & 4095u) || n != LINK_BYTES || !(hi >> 31)) {
    noc_move(1, Buf == WRITE_BUF, tid_of(s), 0, lo, hi, at, n, local);
    return;
  }
  u32 page = ((lo >> 12) | ((hi & 255u) << 20)) + (at >> 12);
  move_link_pages<Buf, 1>(tid_of(s), page, local);
}

INLINE void send_slot(u32 s, u32 n) {
  if (n == LINK_BYTES) send(link_tx(s), link_rx(s), LINK_BYTES + 16);
  else {
    send(link_tx(s), link_rx(s), (n + 15u) & ~15u);
    send(link_ready(s), link_flag(s), 16);
  }
}

// A misaligned transfer shares TEMP and must retire before the next issue.
template <CmdBufIdx Buf>
void transfer(u32 lo, u32 hi, u32 size, u32 first) {
  constexpr bool tx = Buf == READ_BUF;
  u32 skew = lo & (tx ? 63u : 15u), ahead = skew ? 1u : (tx ? 3u : 2u);
  u32 end[LINK_SLOTS], issued = 0;
  for (u32 at = 0; at < size; at += LINK_BYTES) {
    while (issued < size && issued - at < ahead * LINK_BYTES) {
      u32 seq = first + issued / LINK_BYTES, s = link_slot(seq), n = min_v(size - issued, LINK_BYTES);
      if constexpr (tx) WAIT_FAST(read32(link_credit(s)) == seq - LINK_SLOTS);
      else {
        WAIT_FAST(read32(link_flag(s)) == seq && read32(link_flag(s) + 4) == n);
        if (skew) shift(TEMP + skew, link_rx(s), n);
      }
      u32 local = skew ? TEMP + skew : (tx ? link_tx(s) : link_rx(s));
      move_slot<Buf>(s, lo, hi, issued, n, local);
      end[s] = Q->fifo[1][Buf].pushed;
      if constexpr (tx) write_words(link_ready(s), seq, n);
      issued += LINK_BYTES;
    }
    u32 s = link_slot(first + at / LINK_BYTES);
    finish(Buf, tid_of(s), end[s]);
    if constexpr (tx) {
      u32 n = min_v(size - at, LINK_BYTES);
      if (skew) shift(link_tx(s), TEMP + skew, n);
      send_slot(s, n);
    } else send(link_flag(s), link_credit(s), 16);
  }
}

void transmit_pushed(u32 dma_coord, u32 size, u32 first) {
  u32 slots = link_count(size), avail = 0;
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

INLINE void worker_move(u32 wr, u32 tid, u32 remote, u32 coord, u32 local, u32 size) {
  u32 buf = wr ? WRITE_BUF : READ_BUF;
  auto *c = cmd_buf(1, buf);
  c->packet_tag = tid << 10;
  if (wr) { c->ret.coord = coord; c->targ.lo = local; c->ret.lo = remote; }
  else    { c->targ.coord = coord; c->targ.lo = remote; c->ret.lo = local; }
  c->at_len_be = size;
  c->cmd_ctrl = 1;
  Q->fifo[1][buf].pushed++;
}

static_assert(LINK_SLOTS == 8, "exchange relies on the eight-slot pipeline");
void exchange(u32 (&next)[2]) {
  u32 workers = read32(link_work(0) + 12) >> 16, size = read32(link_work(0) + 8);
  u32 total = workers * link_count(size);
  u32 reads[LINK_SLOTS], writes[LINK_SLOTS], src = 0, dst = 0, at = 0, desc = link_work(0);
  struct Packet { u32 dst, n, last; } packet[LINK_SLOTS];
  for (u32 j = 0; j < total + 6; j++) {
    if (j < total) {
      if (!at) { WAIT_FAST(read32(desc)); src = read32(desc); dst = read32(desc + 4); }
      u32 seq = next[1] + j, s = link_slot(seq), n = min_v(size - at, LINK_BYTES);
      worker_move(0, tid_of(s), src + at, dst >> 21, link_tx(s), n);
      reads[s] = Q->fifo[1][READ_BUF].pushed;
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
      writes[s] = Q->fifo[1][WRITE_BUF].pushed;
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
  dram_banks = bank_count(LINK_BOX + 8);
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
    u32 flags = read32(LINK_DESC), tx = flags & LINK_TX;
    u32 lo = read32(LINK_DESC + 4), hi = read32(LINK_DESC + 8), size = read32(LINK_DESC + 12);
    if (flags & LINK_PUSHED) transmit_pushed(lo, size, next[1]);
    else if (tx) transfer<READ_BUF>(lo, hi, size, next[1]);
    else         transfer<WRITE_BUF>(lo, hi, size, next[0]);
    next[tx] += link_count(size);
    if (tx) write32(LINK_BOX + 12, next[1]);
    fence();
    write32(LINK_DONE, req);
  }
}
