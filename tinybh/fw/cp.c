#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

static u32 global_seq, columns, pending_completions, slot_parity;

// Wait for the last launch's workers (before anything that must follow it: a signal, a timestamp, the next go)
static void drain(void) {
  if (!pending_completions) return;
  WAIT_FAST(read32(CP_WORK_DONE) >= pending_completions);
  write32(CP_WORK_DONE, 0);
  fence();
  pending_completions = 0;
}

// A launch runs on the first n workers of a block gy logical rows tall, in column-major order (a full grid is the first
// 10 * columns - 2: the CP and DMA cores end the last column). One multicast reaches them: the block's first ceil(n / gy)
// columns, minus the rows of the last one past n. Columns 8-9 (not Tensix) forward it without receiving or acking.
static u32 dest_rect, dest_exclude, dest_n;

static u32 phys(u32 x, u32 y) { return (y + 2) << 6 | noc_x(x); }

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

static void exec(const u32 *p) {
  u32 kern = p[2], kern_bytes = p[3], args_lo = p[4], args_hi = p[5], args_bytes = MIN(p[7], ARG_BYTES);
  u32 nworkers = p[6] >> 8, gy = p[6] & 255;
  // a program in host memory (tinygrad's command buffers can't write the CP's L1): into the kernel cache first
  if (p[1] & EXEC_FETCH) noc_read(p[8], p[9], 0, kern_bytes, kern);
  set_dest(gy, nworkers);

  u32 next_slot = slot_parity ^ 1u, buf = CP_DISPATCH_BUF, off = SLOT_PC;
  u32 code = CODE_SLOT_BASE + next_slot * CODE_SLOT_BYTES;
  send_dest(kern + PROG_HDR_BYTES, code, kern_bytes - PROG_HDR_BYTES, 1);
  for (u32 r = 0; r < 5; r++) {
    u32 pc = read32(kern + 4 * r);
    write32(buf + SLOT_PC + 4 * r, pc ? code + pc - PROG_HDR_BYTES : 0);
  }
  write32(buf + SLOT_GRID, (nworkers + gy - 1) / gy | MIN(gy,nworkers) << 8 | nworkers << 16);
  write32(buf + SLOT_CTRL_BYTES, read32(kern + 20));
  if (args_bytes && (args_lo || args_hi)) {
    noc_read(args_lo, args_hi, 0, args_bytes, buf);
    off = 0;
  }
  u32 full_grid = nworkers == 10 * columns - 2;
  write32(buf + SLOT_COLUMN_COMPLETION, full_grid);
  fence();
  send_dest(buf + off, DISPATCH_SLOT0 + next_slot * DISPATCH_SLOT_BYTES + off, SLOT_BYTES - off, 1);

  drain();
  slot_parity = next_slot;
  u32 ep = (++global_seq << 1) | slot_parity;
  write32(CP_GO_SRC, ep);
  fence();
  send_dest(CP_GO_SRC, STEP_EPOCH, 4, 0);
  pending_completions = full_grid ? columns : nworkers;
}

static void packet(const u32 *p) {
  if (p[0] == PKT_EXEC) return exec(p);
  if (p[0] != PKT_WAIT) drain();
  queue_packet(p, CP_SCRATCH);
}

NORETURN cp_main(void) {
  configure_csr();
  invalidate_icache();
  noc_init(0);
  columns = (read32(NODE_ID(0)) & 63) - 2;
  global_seq = pending_completions = slot_parity = 0;
  write32(CP_WORK_DONE, 0);
  queue_run(CP_RING, CP_CMDBUF_STAGE, CP_CMDBUF_CHUNK, packet);
}
