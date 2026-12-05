#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

static u32 global_seq, columns, pending_completions, slot_parity, eth_barrier_seq;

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

// A launch runs on the first n workers of a block gy logical rows tall, in column-major order (a full grid is the first
// 10 * columns - 2: the CP and DMA cores end the last column). One multicast reaches them: the block's first ceil(n / gy)
// columns, minus the rows of the last one past n. Columns 8-9 (not Tensix) forward it without receiving or acking.
static u32 dest_rect, dest_exclude, dest_n;

static u32 phys(u32 x, u32 y) { return (y + 2) << 6 | (x + (x >= 7 ? 3 : 1)); }

static void set_dest(u32 gy, u32 n) {
  u32 cols = (n + gy - 1) / gy, rows = cols == 1 ? n : gy, partial = cols > 1 ? n % gy : 0;
  dest_rect = phys(0, 0) << 12 | phys(cols - 1, rows - 1);
  dest_exclude = partial ? BRCST_EXCLUDE_GE(phys(cols - 1, 0) & 63, partial + 2) : 0;
  dest_n = n;
}

static void send_dest(u32 local, u32 remote, u32 size, u32 acked) {
  u32 before = noc_acks(0), packets = noc_send_rect(0, local, remote, dest_rect, dest_exclude, size, 2, acked);
  noc_send_rect_flush(0, 2);
  if (acked) noc_wait_acks(0, 2, before, packets * dest_n);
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
    write_u64_remote(p[2], p[3], read32(WALL_CLOCK_L), read32(WALL_CLOCK_H));
    return;
  }

  if (op == PKT_EXEC) {
    u32 kern = p[2], kern_bytes = p[3], args_lo = p[4], args_hi = p[5], args_bytes = MIN(p[7], ARG_BYTES);
    u32 nworkers = p[6] >> 8;
    // a program in host memory (tinygrad's command buffers can't write the CP's L1): into the kernel cache first
    if (flags & EXEC_FETCH) noc_read_sync(p[8], p[9], 0, kern_bytes, kern);
    set_dest(p[6] & 0xFF, nworkers);

    u32 next_slot = slot_parity ^ 1u, buf = CP_DISPATCH_BUF, off = SLOT_PC;
    u32 code = CODE_SLOT_BASE + next_slot * CODE_SLOT_BYTES;
    send_dest(kern + PROG_HDR_BYTES, code, kern_bytes - PROG_HDR_BYTES, 1);
    for (u32 r = 0; r < 5; r++) {
      u32 pc = read32(kern + 4 * r);
      write32(buf + SLOT_PC + 4 * r, pc ? code + pc - PROG_HDR_BYTES : 0);
    }
    write32(buf + SLOT_CTRL_BYTES, read32(kern + 20));
    if (args_bytes && (args_lo || args_hi)) {
      noc_read_sync(args_lo, args_hi, 0, args_bytes, buf);
      off = 0;
    }
    u32 full_grid = nworkers == 10 * columns - 2;
    write32(buf + SLOT_COLUMN_COMPLETION, full_grid);
    write32(buf + SLOT_PROFILE, (flags & EXEC_PROFILE) != 0);
    fence();
    send_dest(buf + off, DISPATCH_SLOT0 + next_slot * DISPATCH_SLOT_BYTES + off, SLOT_BYTES - off, 1);

    drain();
    if ((flags & EXEC_SYNC_ETH) && read32(CP_ETH_COORD)) {
      u32 target = ++eth_barrier_seq;
      noc_atomic_inc(0, ETH_BARRIER_REQ, read32(CP_ETH_COORD));
      WAIT_FAST(read32(CP_ETH_BARRIER_DONE) >= target);
    }

    slot_parity = next_slot;
    u32 ep = (++global_seq << 1) | slot_parity;
    write32(CP_GO_SRC, ep);
    fence();
    send_dest(CP_GO_SRC, STEP_EPOCH, 4, 0);
    pending_completions = full_grid ? columns : nworkers;
  }
}

NORETURN cp_main(void) {
  configure_csr(0);
  invalidate_icache();
  noc_init(0);
  columns = (read32(NODE_ID(0)) & 63) - 2;

  global_seq = 0;
  pending_completions = 0;
  slot_parity = 0;
  eth_barrier_seq = 0;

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
