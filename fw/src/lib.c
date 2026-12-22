// The NoC library: kernel services every worker keeps in L1 from boot, at LIB_BASE. A kernel calls them through the jump
// table below (`jalr ra, FW_*(zero)`, hw.h), standard calling convention, and they preserve t1..t6 (Makefile WORKER_ABI).
// Their state is the calling RISC's Queue (noc.h): the worker sets its NIU at boot and resets the transfer queue per launch.
//
// A call is one fast path: the common case (aligned DRAM pages, a wait that already holds) runs straight through with its state
// in private RAM, and everything else is a COLD tail call. MMIO and L1 loads cost 7-8 cycles, a fence 4-12, a private load 2.
#include "lib.h"
#include "link.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        "j fw_dma\n"      // FW_DMA      (0x200)
        "j fw_dma2d\n"    // FW_DMA2D    (0x204)
        "j fw_wait\n"     // FW_WAIT     (0x208)
        "j fw_bcast\n"    // FW_BCAST    (0x20C)
        "j fw_send\n"     // FW_SEND     (0x210)
        "j fw_share\n"    // FW_SHARE    (0x214)
        "j fw_stream\n"   // FW_STREAM   (0x218)
        "j fw_exchange\n" // FW_EXCHANGE (0x21C)
        "j fw_pmc\n"      // FW_PMC      (0x220)
        ".text\n"
        // loops.c is compiled without WORKER_ABI's reserved registers: its loops need them all, so they're saved here, once a call
        ".macro SAVED name, body\n"
        "\\name: addi sp, sp, -32\n sw ra, 0(sp)\n sw t1, 4(sp)\n sw t2, 8(sp)\n sw t3, 12(sp)\n sw t4, 16(sp)\n sw t5, 20(sp)\n"
        " sw t6, 24(sp)\n call \\body\n lw ra, 0(sp)\n lw t1, 4(sp)\n lw t2, 8(sp)\n lw t3, 12(sp)\n lw t4, 16(sp)\n lw t5, 20(sp)\n"
        " lw t6, 24(sp)\n addi sp, sp, 32\n ret\n"
        ".endm\n"
        "SAVED fw_stream, stream\n"
        "SAVED fw_dma2d, dma2d\n");

// A flag is multicast from a 16 B line of its own, so the next one can be written right away. Each initiator's lines are a ring in
// FLAG_STAGE of two halves of 4, on tids 3 and 4: starting a half, wait until the flags last sent from it have left L1.
static u32 flag_line(u32 niu, u32 buf, u32 *tid) {
  u32 idx = Q->flag_idx[niu]++ & 7, half = idx >> 2;
  *tid = 3 + half;
  if (!(idx & 3)) {
    do fence(); while (!noc_initiated(niu, buf, Q->flag_end[niu][half]));
    wait_zero(OUTGOING(niu, 3 + half));
  }
  Q->flag_end[niu][half] = Q->pushed[niu][buf] + 1;
  return FLAG_STAGE + (niu + Q->niu) * 128 + idx * 16;  // BRISC on NoC0, BRISC on NoC1, NCRISC on NoC1
}

// Broadcast [addr, addr + size) and optional *sent = val to all active workers of this launch (1..3 rectangles around CP/DMA),
// using NIU `niu` (NoC0 on BRISC, NoC1 on NCRISC) on static VC 5.
static COLD void bcast_all_workers(u32 addr, u32 size, u32 niu, u32 sent, u32 val) {
  u32 active = read32(read32(THIS_SLOT) + SLOT_ACTIVE);
  if (active <= 1) { if (sent) write32(sent, val); return; }
  Rects r;
  worker_rects(&r, active);
  for (u32 i = 0; i < r.n; i++) {
    u32 lo = (r.coord[i] >> 12) & 0xFFFu, hi = r.coord[i] & 0xFFFu;
    if (!(r.ctrl[i] & CTRL_BRCST_PACKET)) lo = hi;
    fw_bcast(addr, size, lo | (hi << 12) | (niu << 24), sent, val);
  }
}

// size == 0: a peer's credit, *addr += 1 on tile `rect_niu`'s low bits.
// rect_niu & RECT_ALL: broadcast to all active workers of this launch on NIU (rect_niu >> 24) & 1.
// Else a posted multicast on static VC 5 (a unicast if the rectangle is one tile) of [addr, addr + size) to the same address on every
// other tile of the rectangle: rect_niu = lo | (hi << 12) | (niu << 24). It returns before the data has left L1, except that up to
// 16 aligned bytes are staged. Then, sent != 0: *sent = val here and, behind the data, on those tiles.
__attribute__((noinline)) void fw_bcast(u32 addr, u32 size, u32 rect_niu, u32 sent, u32 val) {
  if (!size) { noc_atomic_inc((rect_niu >> 24) & 1, addr, rect_niu & 0xFFFu); return; }
  if (rect_niu & RECT_ALL) { bcast_all_workers(addr, size, (rect_niu >> 24) & 1, sent, val); return; }
  u32 niu = (rect_niu >> 24) & 1, lo = rect_niu & 0xFFFu, hi = (rect_niu >> 12) & 0xFFFu;
  u32 buf = mcast_buf(niu), pushed = Q->pushed[niu][buf], tid;
  volatile u32 *c = CMD_BUF(niu, buf);
  c[RET_COORD] = lo == hi ? lo : niu ? hi << 12 | lo : lo << 12 | hi;
  c[CTRL] = CTRL_WRITE | STATIC_VC(5) | (lo == hi ? 0 : CTRL_BRCST_PACKET);
  if (__builtin_expect(size <= 16 && !(addr & 15), 0)) {
    u32 line = flag_line(niu, buf, &tid);
    #pragma clang loop unroll(disable)
    for (u32 i = 0; i < size; i += 4) write32(line + i, read32(addr + i));
    readback(line + ((size - 1) & ~3u));
    c[TARG_LO] = line;
    c[RET_LO] = addr;
    c[PACKET_TAG] = tid << 10;
    c[AT_LEN_BE] = size;
    noc_push(niu, buf, &Q->pushed[niu][buf], &Q->limit[niu][buf]);
  } else {
    c[PACKET_TAG] = 2 << 10;
    for (;;) {
      u32 n = MIN(size, NOC_MAX_BURST);
      c[TARG_LO] = c[RET_LO] = addr;
      c[AT_LEN_BE] = n;
      noc_push(niu, buf, &pushed, &Q->limit[niu][buf]);
      if (!(size -= n)) break;
      addr += n;
    }
    Q->pushed[niu][buf] = pushed;
  }
  if (sent) {
    write32(sent, val);
    u32 at = flag_line(niu, buf, &tid) + (sent & 15);
    write32(at, val);
    readback(at);
    c[TARG_LO] = at;
    c[RET_LO] = sent;
    c[PACKET_TAG] = tid << 10;
    c[AT_LEN_BE] = 4;
    noc_push(niu, buf, &Q->pushed[niu][buf], &Q->limit[niu][buf]);
  }
}

// The async NoC transfer queue (noc.h Queue): BRISC reads on NoC0, NCRISC writes on NoC1. Transfer n has completed once every
// request it pushed is in the NIU's counters (Q->initiated) and, read after that, its tid has none outstanding. Reads always
// respond and NCRISC's writes are non-posted, so that also means the data is in memory.

// Retire the completed transfers in order, without waiting, and publish them.
__attribute__((noinline)) void q_retire(void) {
  u32 niu = Q->niu, r = Q->retired;
  while (r != Q->issued && !TBUSY(r)) {
    Transfer *t = &Q->e[r % QN];
    if ((int)(Q->initiated - t->end) < 0) {  // the counter may have been read before the requests got there
      fence();
      u32 left = noc_left(niu, niu ? WRITE_BUF : READ_BUF);
      if (noc_ctrl_busy(niu, niu ? WRITE_BUF : READ_BUF) || (int)(left - t->end) < 0) break;
      Q->initiated = left;
      fence();
      continue;
    }
    Q->retired = ++r;
    if (t->rect) fw_bcast(t->local, t->size, t->rect, t->addr, t->val);
    else if (t->addr) { write32(t->addr, t->val); fence(); }
  }
}

// Retire the oldest transfer if it has completed: inline when its requests are known to be in the counters.
INLINE void q_poll(void) {
  u32 r = Q->retired;
  if (r == Q->issued || TBUSY(r)) return;
  Transfer *t = &Q->e[r % QN];
  if (__builtin_expect((int)(Q->initiated - t->end) < 0 || t->rect, 0)) { q_retire(); return; }
  Q->retired = r + 1;
  if (t->addr) write32(t->addr, t->val);
}

// Queue the transfer whose requests were just pushed, then retire one that may have completed, so that consumers don't wait for
// the kernel's next fw_wait.
INLINE void q_push(u32 n, u32 end, u32 post_addr, u32 post_val) {
  Transfer *t = &Q->e[n % QN];
  t->end = end;
  t->addr = post_addr;
  t->val = post_val;
  Q->issued = n + 1;
  q_poll();
}
COLD void q_finish(u32 post_addr, u32 post_val, u32 rect, u32 local, u32 size) {
  Transfer *t = &Q->e[Q->issued % QN];
  t->rect = rect; t->local = local; t->size = size;
  q_push(Q->issued, *Q->count, post_addr, post_val);
}

// A NoC write reads L1 from the local address's offset in a 16-byte word and lands at that same offset of the remote's
// word, so a write whose source and destination differ mod 16 is restaged on NCRISC: copied to WRITE_STAGE at the
// destination's offset, a stage at a time, and sent from there on the transfer's own tid (its completion is the transfer's).
// The stage is rewritten only after the requests reading it have left L1.
COLD void copy_l1(u32 dst, u32 src, u32 n) {
  if (!((dst ^ src) & 3)) {
    for (; n && (dst & 3); n--) write8(dst++, read8(src++));
    for (; n >= 4; n -= 4, dst += 4, src += 4) write32(dst, read32(src));
  } else if (!((dst ^ src) & 1)) {
    if (n && (dst & 1)) { write8(dst++, read8(src++)); n--; }
    for (; n >= 2; n -= 2, dst += 2, src += 2) *(volatile unsigned short *)dst = *(volatile unsigned short *)src;
  }
  for (; n; n--) write8(dst++, read8(src++));
}

COLD void wait_stage(void) {
  noc_drain(1, WRITE_BUF);
  wait_zero(OUTGOING(1, Q->stage_tid));
}

COLD void q_move(u32 niu, u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  // at most 128 requests in flight on a tid: its counter has 8 bits
  if (!((local ^ lo) & (niu || is_tile(hi) ? 15 : 63))) { noc_move_tid(niu, niu, tid, 128, lo, hi, size, local); return; }
  // A read whose source and destination differ mod 64 reads whole 64-byte words into READ_STAGE, waits and copies: synchronous, but
  // only a buffer view at an odd offset takes it.
  if (!niu) {
    while (size) {
      u32 sub = lo & 63, n = MIN(size, READ_STAGE_SIZE - sub);
      noc_move_tid(0, 0, tid, 0, lo - sub, hi, sub + n, READ_STAGE);
      noc_wait(0, tid, 1);
      copy_l1(local, READ_STAGE + sub, n);
      local += n;
      size -= n;
      lo += n;
      hi += lo < n;
    }
    fence();
    return;
  }
  while (size) {
    u32 at = WRITE_STAGE + (lo & 15), n = MIN(size, WRITE_STAGE_SIZE - 16);
    wait_stage();
    copy_l1(at, local, n);
    readback((at + n - 1) & ~3u);  // MemoryOrdering.md: the stores land before the NIU reads them
    fence();
    noc_move_tid(1, 1, tid, 0, lo, hi, n, at);
    Q->stage_tid = tid;
    local += n;
    size -= n;
    lo += n;
    hi += lo < n;
  }
}

COLD void drain(void) { while (Q->retired != Q->issued) q_retire(); fence(); }
COLD void q_wait_slot(void) { while (Q->issued - Q->retired == QN) q_retire(); }

static COLD void dma_slow(u32 lo, u32 hi, u32 local, u32 size, u32 post_addr, u32 post_val, u32 rect) {
  u32 niu = Q->niu;
  if (!size && Q->issued == Q->retired) {
    if (post_addr) { write32(post_addr, post_val); fence(); }
    return;
  }
  q_wait_slot();
  q_move(niu, QTID + Q->issued % QN, lo, hi, size, local);
  q_finish(post_addr, post_val, rect, local, size);
}

// 1D async DMA of `size` bytes between DRAM (or a tile's L1, or pinned host memory) at the u64 address in L1 at `buf_ptr`, plus
// `off`, and L1 `local`: a read on BRISC, a write on NCRISC. Once it completes, *post_addr = post_val (post_addr 0: no post). A
// transfer of 0 bytes with nothing queued posts at once.
// BRISC, fw_share: rect_niu != 0. Once the read lands, multicast it to the rest of the rectangle followed by *sent = val, as
// fw_bcast would: a leader keeps its whole ring in flight instead of waiting for each slot before sending it on.
void fw_share(u32 buf_ptr, u32 off, u32 local, u32 size, u32 sent, u32 val, u32 rect_niu) {
  u32 lo = read32(buf_ptr), hi = read32(buf_ptr + 4), n = Q->issued;
  lo += off;
  hi += lo < off;
  if (__builtin_expect((int)hi >= 0 || size - 1 >= 128 * 4096 || ((local ^ lo) & Q->align), 0)) {
    dma_slow(lo, hi, local, size, sent, val, rect_niu);
    return;
  }
  if (__builtin_expect(n - Q->retired == QN, 0)) q_wait_slot();
  if (size <= 16) readback((local + size - 1) & ~3u);  // MemoryOrdering.md: drain L1 store before NIU reads it
  Transfer *t = &Q->e[n % QN];
  if ((t->rect = rect_niu)) { t->local = local; t->size = size; }
  u32 cmd = Q->cmd, remote = Q->remote, loc = Q->local, pushed = Q->count[0], limit = Q->count[8], banks = Q->banks;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095;
  write32(cmd + 4 * PACKET_TAG, (QTID + n % QN) << 10);
  for (;;) {
    u32 k = MIN(size, 4096 - within), poff, bank;
    dram_page(page, banks, &poff, &bank);
    write32(remote, poff + within);
    write32(remote + 8, DRAM_COORD(bank, page));
    write32(loc, local);
    write32(cmd + 4 * AT_LEN_BE, k);
    own_push(cmd, &pushed, &limit);
    if (!(size -= k)) break;
    local += k;
    page++;
    within = 0;
  }
  Q->count[0] = pushed;
  Q->count[8] = limit;
  q_push(n, pushed, sent, val);
}
void fw_dma(u32 buf_ptr, u32 off, u32 local, u32 size, u32 post_addr, u32 post_val) {
  fw_share(buf_ptr, off, local, size, post_addr, post_val, 0);
}

// NCRISC: write [src, src + size) to L1 `dst` of tile `coord`, then *flag = val there (flag 0: none), and once the tile has
// both *post_addr = post_val here. The flag follows the data on the same NoC, initiator and static VC. src and dst agree mod 16.
void fw_send(u32 coord, u32 dst, u32 src, u32 size, u32 flag, u32 val, u32 post_addr, u32 post_val) {
  if (__builtin_expect(Q->issued - Q->retired == QN, 0)) q_wait_slot();
  u32 n = Q->issued, pushed = Q->pushed[1][WRITE_BUF], limit = Q->limit[1][WRITE_BUF];
  volatile u32 *c = CMD_BUF(1, WRITE_BUF);
  u32 stage = SEND_STAGE + n % QN * 16 + (flag & 15);
  if (flag) write32(stage, val);
  c[PACKET_TAG] = (QTID + n % QN) << 10;
  c[RET_COORD] = coord;
  while (size) {
    u32 k = MIN(size, NOC_MAX_BURST);
    c[TARG_LO] = src;
    c[RET_LO] = dst;
    c[AT_LEN_BE] = k;
    noc_push(1, WRITE_BUF, &pushed, &limit);
    size -= k; src += k; dst += k;
  }
  if (flag) {
    readback(stage);
    c[TARG_LO] = stage;
    c[RET_LO] = flag;
    c[AT_LEN_BE] = 4;
    noc_push(1, WRITE_BUF, &pushed, &limit);
  }
  Q->pushed[1][WRITE_BUF] = pushed;
  Q->limit[1][WRITE_BUF] = limit;
  Q->e[n % QN].rect = 0;
  q_push(n, pushed, post_addr, post_val);
}

// addr == 0: drain all queued transfers.
// bit 31 == 0: spin until *addr >= target while retiring queued transfers.
// bit 31 == 1: spin until *(base + 16*p) >= target for all p in [0, npos_skip&0xFFFF) except p == (npos_skip>>16).
static COLD void wait_multi(u32 base, u32 target, u32 n, u32 skip) {
  for (u32 p = 0; p < n; p++)
    while (p != skip && (int)(read32(base + (p << 4)) - target) < 0) { q_retire(); fence(); }
  fence();
}
void fw_wait(u32 addr, u32 target, u32 npos_skip) {
  if (!addr) { drain(); return; }
  if (addr >> 31) { wait_multi(addr & 0x7FFFFFFFu, target, npos_skip & 0xFFFFu, npos_skip >> 16); return; }
  // counters only grow, so a stale (L0 cached) value can only be too small
  while (__builtin_expect((int)(read32(addr) - target) < 0, 0)) {
    q_poll();
    fence();
  }
  fence();
}

// Multi-link worker L1 exchange over ERISC1 (BRISC): drains earlier reads, posts one aligned 16-byte request to this worker's
// assigned ERISC1 lane (round-robin across LINK_LINKS active Ethernet channels), and waits for ERISC1's completion word.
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
  write32(desc + 0, src);
  write32(desc + 4, dst | (read32(CORE_NOC) << 21));
  write32(desc + 8, size);
  write32(desc + 12, (count << 16) | (desc + 16));
  fence();
  noc_write(LINK_WORK(slot), read32(LINK_NOC), desc, 16);
  WAIT_FAST(read32(desc + 16) >= 1);
}

// The host configures the counters at boot. Freeze before any thread resets or profile traffic.
void fw_pmc(u32 slot) {
  u32 command = slot ? 2 : 1;
  static const u8 controls[] = {8, 0x14, 0x20, 0x38, 0xf8};
  #pragma clang loop unroll(disable)
  for (u32 i = 0; i < sizeof(controls); i++) {
    u32 addr = PERF_DEBUG + controls[i];
    write32(addr, 0);
    write32(addr, command);
  }
  fence();
  if (!slot) return;
  // No readout traffic while another core is still executing the kernel.
  noc_atomic_inc(0, CP_PMC_DONE, read32(CP_NOC));
  WAIT_FAST(read32(PMC_RELEASE));
  write32(PMC_RELEASE, 0);
  u32 n = read32(PMC_TABLE), active = read32(slot + SLOT_ACTIVE);
  if (n >= PMC_BYTES/4) n = active = 0;
  for (u32 i = 0; i < n; i++) {
    u32 field = read32(PMC_TABLE + 4 + 4*i), mode = PERF_DEBUG + (field & 255);
    u32 out = PERF_DEBUG + 0x100 + (field >> 8 & 255);
    // The mode write can still be in flight. Mark a failed sample invalid rather than reporting the previous select.
    u32 select = (field >> 16) << 8, left = 1024;
    write32(mode, select);
    while (read32(mode) != select && --left) {}
    if (!left) { active = 0; break; }
    write32(PMC_ROW + 4*i, read32(out));
  }
  u32 bytes = (4*n + 4 + 63) & ~63u;  // selected counters and the worker count, rounded to a cache line
  write32(PMC_ROW + bytes - 4, active);
  readback(PMC_ROW + bytes - 4);
  u32 lo = read32(slot + SLOT_PMC), addr = lo + read32(CORE_ID) * bytes;
  noc_write(addr, read32(slot + SLOT_PMC + 4) + (addr < lo), PMC_ROW, bytes);
}
