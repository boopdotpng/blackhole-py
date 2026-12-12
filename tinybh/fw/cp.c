#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

static u32 global_seq, columns, slot_parity;
static u32 pending_completions, pending_parity, pending_seq;   // the last launch, not yet drained
static u32 older_completions, older_parity, older_seq;         // the launch before it, if not yet drained
static u32 dest_rect, dest_exclude, dest_n, all_rect, all_exclude;

static void set_dest(u32 gy, u32 n);
static void publish_done(u32 seq);

// Wait for a launch's workers, then tell every worker it is done (its successors' gated transfers start)
static void wait_launch(u32 n, u32 parity, u32 seq) {
  u32 counter = CP_WORK_DONE + 16 * parity;
  WAIT_FAST(read32(counter) >= n);
  write32(counter, 0);
  fence();
  publish_done(seq);
}

// Wait for every launch (before anything that must follow them: a signal, a timestamp, a serialized go), in order
static void drain(void) {
  if (older_completions) wait_launch(older_completions, older_parity, older_seq);
  if (pending_completions) wait_launch(pending_completions, pending_parity, pending_seq);
  older_completions = pending_completions = 0;
}

// Publish launches as soon as they are done (in order), between the steps of preparing the next one
static void poll(void) {
  if (older_completions) {
    if (read32(CP_WORK_DONE + 16 * older_parity) < older_completions) return;
    wait_launch(older_completions, older_parity, older_seq);
    older_completions = 0;
  }
  if (pending_completions && read32(CP_WORK_DONE + 16 * pending_parity) >= pending_completions) {
    wait_launch(pending_completions, pending_parity, pending_seq);
    pending_completions = 0;
  }
}

// A launch runs on the first n workers of a block gy logical rows tall, in column-major order (a full grid is the first
// 10 * columns - 2: the CP and DMA cores end the last column). One multicast reaches them: the block's first ceil(n / gy)
// columns, minus the rows of the last one past n. Columns 8-9 (not Tensix) forward it without receiving or acking.
static u32 phys(u32 x, u32 y) { return (y + 2) << 6 | noc_x(x); }

static void set_dest(u32 gy, u32 n) {
  u32 cols = (n + gy - 1) / gy, rows = cols == 1 ? n : gy, partial = cols > 1 ? n % gy : 0;
  dest_rect = phys(0, 0) << 12 | phys(cols - 1, rows - 1);
  dest_exclude = partial ? BRCST_EXCLUDE_GE(phys(cols - 1, 0) & 63, partial + 2) : 0;
  dest_n = n;
}

static void publish_done(u32 seq) {
  write32(CP_DONE_SRC, seq);
  fence();
  noc_send_rect(0, CP_DONE_SRC, DONE_SEQ, all_rect, all_exclude, 4, 2, 0);
  noc_send_rect_flush(0, 2);
}

static void send_dest(u32 local, u32 remote, u32 size, u32 acked) {
  u32 before = noc_acks(0), packets = noc_send_rect(0, local, remote, dest_rect, dest_exclude, size, 2, acked);
  noc_send_rect_flush(0, 2);
  if (acked) noc_wait_acks(0, 2, before, packets * dest_n);
}

// Programs fetched from host memory stay in the kernel cache, found again by the id the host gives them (p[11], 0: uncached).
// The copy is only read while sending its code, so a full cache restarts from the bottom.
#define KCACHE 64
static u32 kc_id[KCACHE], kc_bytes[KCACHE], kc_addr[KCACHE], kc_n, kc_top;

static u32 load_kernel(const u32 *p) {
  u32 id = p[11], bytes = p[3];
  if (!(p[1] & EXEC_FETCH)) return p[2];
  if (id) for (u32 i = 0; i < kc_n; i++) if (kc_id[i] == id && kc_bytes[i] == bytes) return kc_addr[i];
  if (kc_n == KCACHE || kc_top + bytes > CP_KERNELS_END) { kc_n = 0; kc_top = CP_KERNELS; }
  u32 at = kc_top;
  kc_top += (bytes + 63) & ~63u;
  noc_read(p[8], p[9], 0, bytes, at);
  if (id) { kc_id[kc_n] = id; kc_bytes[kc_n] = bytes; kc_addr[kc_n++] = at; }
  return at;
}

// A launch that runs alone gates nothing: every earlier launch is done before its go
static u32 overlap_gate(const u32 *p) { return (p[1] & (EXEC_OVERLAP | EXEC_PROFILE)) == EXEC_OVERLAP ? p[10] : 0; }

static void exec(const u32 *p) {
  u32 kern_bytes = p[3], args_lo = p[4], args_hi = p[5], args_bytes = MIN(p[7], ARG_BYTES);
  u32 nworkers = p[6] >> 8, gy = p[6] & 255;
  // Everything that reads host memory first, while the last two launches run: the program (once, into the kernel cache),
  // the args, the staged slot
  poll();
  u32 kern = load_kernel(p);
  u32 next_slot = slot_parity ^ 1u, buf = CP_DISPATCH_BUF, off = SLOT_PC;
  u32 code = CODE_SLOT_BASE + next_slot * CODE_SLOT_BYTES;
  for (u32 r = 0; r < 5; r++) {
    u32 pc = read32(kern + 4 * r);
    write32(buf + SLOT_PC + 4 * r, pc ? code + pc - PROG_HDR_BYTES : 0);
  }
  write32(buf + SLOT_GRID, (nworkers + gy - 1) / gy | MIN(gy,nworkers) << 8 | nworkers << 16);
  write32(buf + SLOT_PROFILE, p[1] & EXEC_PROFILE);
  write32(buf + SLOT_CTRL_BYTES, read32(kern + 20));
  if (args_bytes && (args_lo || args_hi)) {
    // the args come from host memory over PCIe: keep publishing finished launches meanwhile
    noc_move(0, 0, args_lo, args_hi, 0, args_bytes, buf, 0, 0);
    noc_wait_idle(CMD_BUF(0, READ_BUF));
    while (read32(OUTSTANDING(0, 0))) poll();
    off = 0;
  }
  u32 full_grid = nworkers == 10 * columns - 2;
  write32(buf + SLOT_COLUMN_COMPLETION, full_grid);
  write32(buf + SLOT_GATE, overlap_gate(p));
  fence();
  // The slots this launch overwrites belong to the launch before the last: it must be done. Other launches run alone.
  u32 overlap = (p[1] & (EXEC_OVERLAP | EXEC_PROFILE)) == EXEC_OVERLAP;
  if (older_completions) { wait_launch(older_completions, older_parity, older_seq); older_completions = 0; }
  if (!overlap) drain();
  set_dest(gy, nworkers);
  send_dest(kern + PROG_HDR_BYTES, code, kern_bytes - PROG_HDR_BYTES, 1);
  send_dest(buf + off, DISPATCH_SLOT0 + next_slot * DISPATCH_SLOT_BYTES + off, SLOT_BYTES - off, 1);
  slot_parity = next_slot;
  u32 ep = (++global_seq << 1) | slot_parity;
  write32(CP_GO_SRC, ep);
  fence();
  send_dest(CP_GO_SRC, STEP_EPOCH, 4, 0);
  // the last launch becomes the older one: the next launch (or a drain) waits for it
  older_completions = pending_completions; older_parity = pending_parity; older_seq = pending_seq;
  pending_completions = full_grid ? columns : nworkers;
  pending_parity = slot_parity;
  pending_seq = global_seq;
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
  global_seq = pending_completions = older_completions = slot_parity = kc_n = 0;
  kc_top = CP_KERNELS;
  write32(CP_WORK_DONE, 0);
  write32(CP_WORK_DONE + 16, 0);
  set_dest(10, 10 * columns - 2);
  all_rect = dest_rect; all_exclude = dest_exclude;
  queue_run(CP_RING, CP_CMDBUF_STAGE, CP_CMDBUF_CHUNK, packet);
}
