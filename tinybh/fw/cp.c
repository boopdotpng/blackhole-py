// Single-queue HCQ2 Command Processor (running on core (right, 10)).
// Streams 64-byte packets from host/DRAM indirect command buffers and executes
// EXEC / EXEC_BARRIER / WAIT / SIGNAL / TIMESTAMP in order.
// EXEC overlaps program cache fill, kernargs fetch, and next dispatch slot write with the running kernel;
// after the previous kernel drains, only the 4-byte STEP_EPOCH goes out.
#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

typedef struct {
  u32 key;
  u32 l1_base, l1_end;
  u32 pc[5];
  u32 ctrl_bytes;
} CacheEntry;

static CacheEntry cache_tbl[CP_CACHE_MAX];
static u32 cache_count, cache_top, cache_epoch, global_seq;
static u32 columns;
static u32 pending_completions, slot_parity, active_base, active_end;

static void drain(void) {
  if (!pending_completions) return;
  WAIT_FAST(read32(CP_WORK_DONE) >= pending_completions);
  write32(CP_WORK_DONE, 0);
  fence();
  pending_completions = 0;
}

static void noc_read_sync(u32 lo, u32 hi, u32 off, u32 size, u32 local) {
  noc_move_paced(0, 0, lo, hi, off, size, local, 0, 0);
  noc_wait(0, 0, 1);
}

static void send_rects(const u32 *rects, u32 n, u32 local, u32 remote, u32 size, u32 acked) {
  u32 before = noc_acks(0), expect = 0;
  for (u32 i = 0; i < n; i++) expect += noc_send_rect(0, local, remote, rects[i], size, 2, acked);
  noc_send_rect_flush(0, 2);
  if (acked) noc_wait_acks(0, 2, before, expect);
}

static CacheEntry *cache_load(u32 prog_lo, u32 prog_hi, u32 prog_bytes, u32 key) {
  for (u32 i = 0; i < cache_count; i++) {
    if (cache_tbl[i].key == key) return &cache_tbl[i];
  }

  u32 code_bytes = prog_bytes > PROG_HDR_BYTES ? prog_bytes - PROG_HDR_BYTES : 0;
  u32 aligned = (code_bytes + 63u) & ~63u;
  u32 base = cache_top;
  if (base + aligned > CODE_CACHE_END || cache_count >= CP_CACHE_MAX) base = CODE_CACHE_BASE;
  u32 end = base + aligned;
  if (base < active_end && active_base < end) drain();
  if (base == CODE_CACHE_BASE) cache_count = 0;

  noc_read_sync(prog_lo, prog_hi, 0, prog_bytes, CP_PROG_STAGE);
  if (aligned) send_rects((const u32 *)CP_ALL_RECTS, read32(CP_ALL_NRECTS), CP_PROG_STAGE + PROG_HDR_BYTES, base, aligned, 1);
  cache_top = end;
  cache_epoch++;

  CacheEntry *e = &cache_tbl[cache_count++];
  e->key = key;
  e->l1_base = base;
  e->l1_end = end;
  for (u32 r = 0; r < 5; r++) {
    u32 off = read32(CP_PROG_STAGE + 4 * r);
    e->pc[r] = off ? base + (off - PROG_HDR_BYTES) : 0;
  }
  e->ctrl_bytes = read32(CP_PROG_STAGE + 20);
  return e;
}

static void write_u64_remote(u32 alo, u32 ahi, u32 vlo, u32 vhi) {
  u32 stage = CP_SCRATCH + (alo & 15u);
  write32(stage, vlo);
  write32(stage + 4, vhi);
  fence();
  noc_write(0, alo, ahi, stage, 8);
}

static void exec_packet(const u32 *p) {
  u32 op = p[0], flags = p[1];

  if (op == PKT_NOP) return;

  if (op == PKT_EXEC_BARRIER) {
    drain();
    return;
  }

  if (op == PKT_WAIT) {
    u32 alo = p[2], ahi = p[3], tlo = p[4], thi = p[5];
    u32 stage = CP_SCRATCH + (alo & 63u);
    for (;;) {
      noc_read_sync(alo, ahi, 0, 8, stage);
      u32 vlo = read32(stage), vhi = read32(stage + 4);
      int ok = (flags & 1u) ? (vlo == tlo && vhi == thi) : (vhi > thi || (vhi == thi && vlo >= tlo));
      if (ok) return;
      u32 n_ = POLL_BACKOFF;
      __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n_));
    }
  }

  if (op == PKT_SIGNAL) {
    drain();
    write_u64_remote(p[2], p[3], p[4], p[5]);
    return;
  }

  if (op == PKT_TIMESTAMP) {
    drain();
    u32 alo = p[2] + 8u, ahi = p[3] + (alo < p[2]);
    u32 tlo = read32(WALL_CLOCK_L), thi = read32(WALL_CLOCK_H);
    write_u64_remote(alo, ahi, tlo, thi);
    return;
  }

  if (op == PKT_EXEC) {
    u32 prog_lo = p[2], prog_hi = p[3], prog_bytes = p[4], prog_key = p[5];
    u32 args_lo = p[6], args_hi = p[7], nworkers = p[8];
    u32 nrects = p[9] & 0xFFu, args_bytes = MIN(p[9] >> 8, ARG_BYTES);
    const u32 *rects = p + 10;

    CacheEntry *e = cache_load(prog_lo, prog_hi, prog_bytes, prog_key);

    u32 next_slot = slot_parity ^ 1u, buf = CP_DISPATCH_BUF, off = SLOT_PC;
    if (args_bytes && (args_lo || args_hi)) {
      noc_read_sync(args_lo, args_hi, 0, args_bytes, buf);
      off = 0;
    }
    for (u32 r = 0; r < 5; r++) write32(buf + SLOT_PC + 4 * r, e->pc[r]);
    write32(buf + SLOT_CACHE_EPOCH, cache_epoch);
    write32(buf + SLOT_CTRL_BYTES, e->ctrl_bytes);
    u32 full_grid = nworkers == 10 * columns - 2;
    write32(buf + SLOT_COLUMN_COMPLETION, full_grid);
    fence();
    send_rects(rects, nrects, buf + off, DISPATCH_SLOT0 + next_slot * DISPATCH_SLOT_BYTES + off, SLOT_BYTES - off, 1);

    drain();

    slot_parity = next_slot;
    u32 ep = (++global_seq << 1) | slot_parity;
    write32(CP_GO_SRC, ep);
    fence();
    send_rects(rects, nrects, CP_GO_SRC, STEP_EPOCH, 4, 0);
    active_base = e->l1_base;
    active_end = e->l1_end;
    pending_completions = full_grid ? columns : nworkers;
  }
}

NORETURN cp_main(void) {
  configure_csr(0);
  invalidate_icache();
  enable_clock_gating();
  noc_init(0);
  columns = (read32(NODE_ID(0)) & 63) - 2;

  cache_count = 0;
  cache_top = CODE_CACHE_BASE;
  cache_epoch = 0;
  global_seq = 0;
  pending_completions = 0;
  slot_parity = 0;
  active_base = 0;
  active_end = 0;

  write32(CP_WORK_DONE, 0);
  write32(CP_RPTR, 0);
  fence();
  write32(CP_READY, 1);
  fence();

  for (u32 retired = 0;;) {
    WAIT_FAST(read32(CP_WPTR) != retired);
    u32 seq = retired + 1;
    u32 desc = CP_RING + (seq % CP_DEPTH) * CP_IB_BYTES;
    u32 ib_lo = read32(desc + 0);
    u32 ib_hi = read32(desc + 4);
    u32 ib_len = read32(desc + 8);
    for (u32 off = 0; off < ib_len;) {
      u32 chunk = MIN(ib_len - off, CP_CMDBUF_CHUNK);
      noc_read_sync(ib_lo, ib_hi, off, chunk, CP_CMDBUF_STAGE);
      for (u32 p = 0; p < chunk; p += CP_PKT_BYTES) exec_packet((const u32 *)(CP_CMDBUF_STAGE + p));
      off += chunk;
    }
    retired = seq;
    fence();
    write32(CP_RPTR, retired);
    fence();
  }
}
