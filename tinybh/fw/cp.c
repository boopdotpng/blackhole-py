// Single-queue HCQ2 Command Processor (running on core (right, 10)).
// Streams 64-byte packets from host/DRAM indirect command buffers and executes
// EXEC / EXEC_BARRIER / WAIT / SIGNAL / TIMESTAMP in order.
// EXEC overlaps code transfer, kernargs fetch, and next dispatch slot write with the running kernel;
// after the previous kernel drains, only the 4-byte STEP_EPOCH goes out.
#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

#define ENTRIES_PER_BANK 64u

typedef struct {
  u32 key, ctrl, nrects;
  u32 pc[5];
  u32 rects[6];
} ProgCacheEntry;

static u32 global_seq, columns, pending_completions, slot_parity, eth_barrier_seq;
static u32 used[2], cache_n[2], fill_bank, running_bank;
static u32 prof_lo, prof_hi, prof_idx;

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

static void write_u64_remote(u32 alo, u32 ahi, u32 vlo, u32 vhi) {
  u32 stage = CP_SCRATCH + (alo & 15u);
  write32(stage, vlo);
  write32(stage + 4, vhi);
  fence();
  noc_write(0, alo, ahi, stage, 8);
}

static void write_prof_record(u32 w0, u32 w1, u32 w2, u32 w3) {
  u32 off = prof_idx++ << 4;
  u32 alo = prof_lo + off, ahi = prof_hi + (alo < prof_lo);
  u32 stage = CP_SCRATCH + (alo & 15u);
  write32(stage + 0, w0);
  write32(stage + 4, w1);
  write32(stage + 8, w2);
  write32(stage + 12, w3);
  fence();
  noc_write(0, alo, ahi, stage, 16);
}

static ProgCacheEntry *cache_bank(u32 bank) {
  return (ProgCacheEntry *)CP_PROG_CACHE + bank * ENTRIES_PER_BANK;
}

_Static_assert(2 * ENTRIES_PER_BANK * sizeof(ProgCacheEntry) <= CP_CMDBUF_STAGE - CP_PROG_CACHE, "code directory overlaps command staging");

static ProgCacheEntry *cache_find(u32 key, const u32 *rects, u32 nrects, u32 *bank_out) {
  for (u32 bank = 0; bank < 2; bank++) {
    ProgCacheEntry *tbl = cache_bank(bank);
    for (u32 i = 0; i < cache_n[bank]; i++) {
      if (tbl[i].key != key || tbl[i].nrects != nrects) continue;
      u32 r = 0;
      while (r < nrects && tbl[i].rects[r] == rects[r]) r++;
      if (r == nrects) {
        *bank_out = bank;
        return &tbl[i];
      }
    }
  }
  return 0;
}

static void exec_packet(const u32 *p) {
  u32 op = p[0], flags = p[1];

  if (op == PKT_NOP) return;

  if (op == PKT_EXEC_BARRIER) {
    drain();
    return;
  }

  if (op == PKT_PROFILE_SET) {
    prof_lo = p[2];
    prof_hi = p[3];
    prof_idx = 0;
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
    if (!(flags & SIGNAL_NO_PROF) && (prof_lo || prof_hi)) {
      u32 tlo = read32(WALL_CLOCK_L), thi = read32(WALL_CLOCK_H);
      write_prof_record(tlo, thi, tlo, thi);
      prof_lo = prof_hi = 0;
    }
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

    u32 next_slot = slot_parity ^ 1u, buf = CP_DISPATCH_BUF, off = SLOT_PC;
    u32 bank;
    ProgCacheEntry *hit = cache_find(prog_key, rects, nrects, &bank);
    u32 icache_inv = 0;
    if (hit) {
      for (u32 r = 0; r < 5; r++) write32(buf + SLOT_PC + 4 * r, hit->pc[r]);
      write32(buf + SLOT_CTRL_BYTES, hit->ctrl);
    } else {
      u32 code_sz = (prog_bytes - PROG_HDR_BYTES + 63u) & ~63u;
      bank = fill_bank;
      if (used[bank] + code_sz > CODE_SLOT_BYTES || cache_n[bank] == ENTRIES_PER_BANK) {
        // At most one launch is executing. Recycle the other bank even when a cache hit
        // switched the running kernel away from the bank we were appending to.
        bank = pending_completions ? running_bank ^ 1u : fill_bank ^ 1u;
        if (used[bank] + code_sz > CODE_SLOT_BYTES || cache_n[bank] == ENTRIES_PER_BANK) {
          used[bank] = cache_n[bank] = 0;
        }
        fill_bank = bank;
      }
      u32 base = CODE_SLOT_BASE + bank * CODE_SLOT_BYTES + used[bank];
      noc_read_sync(prog_lo, prog_hi, 0, prog_bytes, CP_PROG_STAGE);
      send_rects(rects, nrects, CP_PROG_STAGE + PROG_HDR_BYTES, base, prog_bytes - PROG_HDR_BYTES, 1);
      ProgCacheEntry *e = &cache_bank(bank)[cache_n[bank]++];
      e->key = prog_key;
      e->ctrl = read32(CP_PROG_STAGE + 20);
      e->nrects = nrects;
      for (u32 r = 0; r < nrects; r++) e->rects[r] = rects[r];
      for (u32 r = 0; r < 5; r++) {
        u32 pc = read32(CP_PROG_STAGE + 4 * r);
        u32 abs_pc = pc ? base + pc - PROG_HDR_BYTES : 0;
        e->pc[r] = abs_pc;
        write32(buf + SLOT_PC + 4 * r, abs_pc);
      }
      write32(buf + SLOT_CTRL_BYTES, e->ctrl);
      used[bank] += code_sz;
      icache_inv = 1;
    }
    if (args_bytes && (args_lo || args_hi)) {
      noc_read_sync(args_lo, args_hi, 0, args_bytes, buf);
      off = 0;
    }
    u32 full_grid = nworkers == 10 * columns - 2;
    write32(buf + SLOT_COLUMN_COMPLETION, full_grid);
    write32(buf + SLOT_ICACHE_INV, icache_inv);
    fence();
    send_rects(rects, nrects, buf + off, DISPATCH_SLOT0 + next_slot * DISPATCH_SLOT_BYTES + off, SLOT_BYTES - off, 1);

    u32 prof_on = prof_lo || prof_hi;
    u32 p_lo = 0, p_hi = 0, g_lo = 0, g_hi = 0;
    if (prof_on) { p_lo = read32(WALL_CLOCK_L); p_hi = read32(WALL_CLOCK_H); }

    drain();
    if ((flags & EXEC_SYNC_ETH) && read32(CP_ETH_COORD)) {
      u32 target = ++eth_barrier_seq;
      noc_atomic_inc(0, ETH_BARRIER_REQ, read32(CP_ETH_COORD));
      WAIT_FAST(read32(CP_ETH_BARRIER_DONE) >= target);
    }

    if (prof_on) { g_lo = read32(WALL_CLOCK_L); g_hi = read32(WALL_CLOCK_H); }

    running_bank = bank;
    slot_parity = next_slot;
    u32 ep = (++global_seq << 1) | slot_parity;
    write32(CP_GO_SRC, ep);
    fence();
    send_rects(rects, nrects, CP_GO_SRC, STEP_EPOCH, 4, 0);
    pending_completions = full_grid ? columns : nworkers;

    if (prof_on) write_prof_record(p_lo, p_hi, g_lo, g_hi);
  }
}

NORETURN cp_main(void) {
  configure_csr(0);
  invalidate_icache();
  enable_clock_gating();
  noc_init(0);
  columns = (read32(NODE_ID(0)) & 63) - 2;

  global_seq = 0;
  pending_completions = 0;
  slot_parity = 0;
  eth_barrier_seq = 0;
  fill_bank = running_bank = 0;
  used[0] = used[1] = cache_n[0] = cache_n[1] = 0;
  prof_lo = prof_hi = prof_idx = 0;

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
