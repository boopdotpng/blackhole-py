// HCQ2-compatible Command Processor (COMPUTE:0..3 concurrent queues, running on core (right, 10)).
// Streams 64-byte packets from host/DRAM indirect command buffers and executes EXEC/WAIT/SIGNAL/TIMESTAMP/BARRIER
// across CP_QUEUES independent non-blocking queues (supporting dynamic 1..4 sub-grid partitions).
// EXEC overlaps everything it can with the queue's running kernel: program cache fill (bump-allocated,
// flush-on-full, monotonic cache_epoch), kernargs fetch, and the write of the next dispatch slot. After the
// queue's barrier only the 4-byte STEP_EPOCH goes out.
#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

typedef struct {
  u32 key;
  u32 l1_base, l1_end;
  u32 pc[5];
} CacheEntry;

typedef struct {
  u32 wptr_addr, rptr_addr, done_addr, ring_base, stage_base;
  u32 retired;
  u32 ib_lo, ib_hi, ib_off, ib_len;
  u32 chunk_len, pkt_off;
  u32 pending_completions;
  u32 slot_parity;
  u32 exec_staged;
  u32 staged_base, staged_end, active_base, active_end;
  u32 exec_completions;
  u32 exec_nrects;
  u32 exec_rects[6];
} QueueState;

static CacheEntry cache_tbl[CP_CACHE_MAX];
static u32 cache_count, cache_top, cache_epoch, global_seq;
static u32 columns;
static QueueState queues[CP_QUEUES];

static int queue_drain(QueueState *q) {
  if (!q->pending_completions) return 1;
  if (read32(q->done_addr) < q->pending_completions) return 0;
  write32(q->done_addr, 0);
  fence();
  q->pending_completions = 0;
  return 1;
}

static int all_queues_drain(void) {
  int ready = 1;
  for (u32 i = 0; i < CP_QUEUES; i++) {
    if (!queue_drain(&queues[i])) ready = 0;
  }
  return ready;
}

static void noc_read_sync(u32 lo, u32 hi, u32 off, u32 size, u32 local) {
  noc_move_paced(0, 0, lo, hi, off, size, local, 0, 0);
  noc_wait(0, 0, 1);
}

// acked: return once every byte has landed in every tile; otherwise once the source buffer is reusable.
static void send_rects(const u32 *rects, u32 n, u32 local, u32 remote, u32 size, u32 acked) {
  u32 before = noc_acks(0), expect = 0;
  for (u32 i = 0; i < n; i++) expect += noc_send_rect(0, local, remote, rects[i], size, 2, acked);
  noc_send_rect_flush(0, 2);
  if (acked) noc_wait_acks(0, 2, before, expect);
}

static CacheEntry *cache_lookup(u32 key) {
  if (!key) return (CacheEntry *)0;
  for (u32 i = 0; i < cache_count; i++) {
    if (cache_tbl[i].key == key) return &cache_tbl[i];
  }
  return (CacheEntry *)0;
}

// Returns NULL if a cache wrap needs active workers to drain first (caller yields and retries).
static CacheEntry *cache_load_try(u32 prog_lo, u32 prog_hi, u32 prog_bytes, u32 key) {
  CacheEntry *e = cache_lookup(key);
  if (e) return e;

  u32 code_bytes = prog_bytes > PROG_HDR_BYTES ? prog_bytes - PROG_HDR_BYTES : 0;
  u32 aligned = (code_bytes + 63u) & ~63u;

  // Reuse the front on wrap. A queued GO can still reference code after the prior
  // kernel has retired, so protect staged slots as well as executing kernels.
  u32 base = cache_top;
  if (aligned > CODE_CACHE_END - CODE_CACHE_BASE) return (CacheEntry *)0;
  if (base + aligned > CODE_CACHE_END || cache_count >= CP_CACHE_MAX) base = CODE_CACHE_BASE;
  u32 end = base + aligned;
  for (u32 i = 0; i < CP_QUEUES; i++) {
    QueueState *q = &queues[i];
    if (q->exec_staged && base < q->staged_end && q->staged_base < end) return (CacheEntry *)0;
    if (base < q->active_end && q->active_base < end && !queue_drain(q)) return (CacheEntry *)0;
  }
  if (base == CODE_CACHE_BASE) cache_count = 0;

  // Pull packed program bundle (64B header + code) from DRAM/host into CP_PROG_STAGE.
  // Can overlap with active kernels running at < cache_top!
  noc_read_sync(prog_lo, prog_hi, 0, prog_bytes, CP_PROG_STAGE);

  if (aligned) send_rects((const u32 *)CP_ALL_RECTS, read32(CP_ALL_NRECTS), CP_PROG_STAGE + PROG_HDR_BYTES, base, aligned, 1);
  cache_top = end;
  cache_epoch++;

  e = &cache_tbl[cache_count++];
  e->key = key;
  e->l1_base = base;
  e->l1_end = end;
  for (u32 r = 0; r < 5; r++) {
    u32 off = read32(CP_PROG_STAGE + 4 * r);
    e->pc[r] = off ? base + (off - PROG_HDR_BYTES) : 0;
  }
  return e;
}

static int is_cp_local(u32 lo, u32 hi) {
  return hi == 0 && lo < L1_SIZE;
}

// Execute at most one packet step on queue `q`. Returns 1 if progress was made, 0 if idle or waiting.
static int step_queue(QueueState *q, u32 *remote_wait) {
  if (!q->ib_len) {
    if (read32(q->wptr_addr) == q->retired) return 0;
    u32 seq = q->retired + 1;
    u32 desc = q->ring_base + (seq % CP_DEPTH) * CP_IB_BYTES;
    q->ib_lo = read32(desc + 0);
    q->ib_hi = read32(desc + 4);
    q->ib_len = read32(desc + 8);
    q->ib_off = 0;
    q->chunk_len = 0;
    q->pkt_off = 0;
    if (!q->ib_len) {
      q->retired = seq;
      fence();
      write32(q->rptr_addr, seq);
      fence();
      return 1;
    }
  }

  if (q->pkt_off >= q->chunk_len) {
    if (q->ib_off >= q->ib_len) {
      q->retired++;
      q->ib_len = 0;
      fence();
      write32(q->rptr_addr, q->retired);
      fence();
      return 1;
    }
    u32 chunk = MIN(q->ib_len - q->ib_off, CP_CMDBUF_CHUNK);
    noc_read_sync(q->ib_lo, q->ib_hi, q->ib_off, chunk, q->stage_base);
    q->ib_off += chunk;
    q->chunk_len = chunk;
    q->pkt_off = 0;
  }

  const u32 *p = (const u32 *)(q->stage_base + q->pkt_off);
  u32 op = p[0], flags = p[1];

  if (op == PKT_NOP) {
    q->pkt_off += CP_PKT_BYTES;
    return 1;
  }

  if (op == PKT_EXEC_BARRIER || op == PKT_MEM_BARRIER) {
    if ((flags & 1u) ? !all_queues_drain() : !queue_drain(q)) return 0;
    q->pkt_off += CP_PKT_BYTES;
    return 1;
  }

  if (op == PKT_WAIT) {
    u32 alo = p[2], ahi = p[3], tlo = p[4], thi = p[5];
    u32 vlo, vhi;
    if (is_cp_local(alo, ahi)) {
      vlo = read32(alo);
      vhi = read32(alo + 4);
    } else {
      u32 stage = CP_SCRATCH + (alo & 63u);
      noc_read_sync(alo, ahi, 0, 8, stage);
      vlo = read32(stage);
      vhi = read32(stage + 4);
      *remote_wait = 1;
    }
    int ok = (flags & 1u) ? (vlo == tlo && vhi == thi) : (vhi > thi || (vhi == thi && vlo >= tlo));
    if (!ok) return 0;
    q->pkt_off += CP_PKT_BYTES;
    return 1;
  }

  if (op == PKT_SIGNAL) {
    if (!queue_drain(q)) return 0;
    u32 alo = p[2], ahi = p[3], vlo = p[4], vhi = p[5];
    if (is_cp_local(alo, ahi)) {
      write32(alo, vlo);
      write32(alo + 4, vhi);
      fence();
    } else {
      u32 stage = CP_SCRATCH + (alo & 15u);
      write32(stage, vlo);
      write32(stage + 4, vhi);
      fence();
      noc_write(0, alo, ahi, stage, 8);
    }
    q->pkt_off += CP_PKT_BYTES;
    return 1;
  }

  if (op == PKT_TIMESTAMP) {
    if (!queue_drain(q)) return 0;
    u32 alo = p[2] + 8u, ahi = p[3] + (alo < p[2]);
    u32 tlo = read32(WALL_CLOCK_L), thi = read32(WALL_CLOCK_H);
    if (is_cp_local(alo, ahi)) {
      write32(alo, tlo);
      write32(alo + 4, thi);
      fence();
    } else {
      u32 stage = CP_SCRATCH + (alo & 15u);
      write32(stage, tlo);
      write32(stage + 4, thi);
      fence();
      noc_write(0, alo, ahi, stage, 8);
    }
    q->pkt_off += CP_PKT_BYTES;
    return 1;
  }

  if (op == PKT_EXEC) {
    if (!q->exec_staged) {
      u32 prog_lo = p[2], prog_hi = p[3], prog_bytes = p[4], prog_key = p[5];
      u32 args_lo = p[6], args_hi = p[7], nworkers = p[8];
      u32 nrects = p[9] & 0xFFu, args_bytes = MIN(p[9] >> 8, ARG_BYTES);
      const u32 *rects = p + 10;

      CacheEntry *e = cache_load_try(prog_lo, prog_hi, prog_bytes, prog_key);
      if (!e) return 0;

      u32 next_slot = q->slot_parity ^ 1u, buf = CP_DISPATCH_BUF, off = SLOT_PC;
      if (args_bytes && (args_lo || args_hi)) {
        noc_read_sync(args_lo, args_hi, 0, args_bytes, buf);
        off = 0;
      }
      for (u32 r = 0; r < 5; r++) write32(buf + SLOT_PC + 4 * r, e->pc[r]);
      write32(buf + SLOT_CACHE_EPOCH, cache_epoch);
      u32 full_grid = nworkers == 10 * columns - 2;
      write32(buf + SLOT_COLUMN_COMPLETION, full_grid);
      write32(buf + SLOT_DONE_ADDR, q->done_addr);
      fence();
      send_rects(rects, nrects, buf + off, DISPATCH_SLOT0 + next_slot * DISPATCH_SLOT_BYTES + off, SLOT_BYTES - off, 1);

      q->staged_base = e->l1_base;
      q->staged_end = e->l1_end;
      q->exec_staged = 1;
      q->exec_completions = full_grid ? columns : nworkers;
      q->exec_nrects = nrects;
      for (u32 i = 0; i < nrects; i++) q->exec_rects[i] = rects[i];
    }

    if (!queue_drain(q)) return 0;

    q->slot_parity ^= 1u;
    u32 ep = (++global_seq << 1) | q->slot_parity;
    write32(CP_GO_SRC, ep);
    fence();
    send_rects(q->exec_rects, q->exec_nrects, CP_GO_SRC, STEP_EPOCH, 4, 0);  // the only post-barrier traffic: posted
    q->active_base = q->staged_base;
    q->active_end = q->staged_end;
    q->pending_completions = q->exec_completions;
    q->exec_staged = 0;
    q->pkt_off += CP_PKT_BYTES;
    return 1;
  }

  q->pkt_off += CP_PKT_BYTES;
  return 1;
}

NORETURN cp_main(void) {
  configure_csr(0);
  invalidate_icache();
  enable_clock_gating();
  noc_init(0);
  // The CP occupies the rightmost worker column at translated x = columns + 2.
  columns = (read32(NODE_ID(0)) & 63) - 2;

  cache_count = 0;
  cache_top = CODE_CACHE_BASE;
  cache_epoch = 0;
  global_seq = 0;

  for (u32 i = 0; i < CP_NUM_SIGNALS * 2; i++) write32(CP_SIGNALS + 4 * i, 0);

  for (u32 q = 0; q < CP_QUEUES; q++) {
    QueueState *s = &queues[q];
    s->wptr_addr = q == 0 ? CP_WPTR : CP_Q_DOORBELL + 8u * (q - 1u);
    s->rptr_addr = s->wptr_addr + 4u;
    s->done_addr = CP_WORK_DONE + q * CP_WORK_DONE_STRIDE;
    s->ring_base = CP_RING + q * CP_RING_BYTES;
    s->stage_base = CP_CMDBUF_STAGE + q * CP_CMDBUF_CHUNK;
    s->retired = 0;
    s->ib_len = 0;
    s->pending_completions = 0;
    s->slot_parity = 0;
    s->exec_staged = 0;
    write32(s->done_addr, 0);
    write32(s->rptr_addr, 0);
  }
  fence();
  write32(CP_READY, 1);
  fence();

  for (;;) {
    u32 progressed = 0, remote_wait = 0;
    for (u32 q = 0; q < CP_QUEUES; q++) {
      for (u32 burst = 0; burst < 4 && step_queue(&queues[q], &remote_wait); burst++) progressed = 1;
    }
    if (!progressed) {
      if (remote_wait) {
        u32 n_ = POLL_BACKOFF;
        __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n_));
      }
      fence();
    }
  }
}
