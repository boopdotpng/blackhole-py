#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

static u32 global_seq, columns, slot_parity;
static u32 dest_rect, dest_exclude, dest_n, all_rect, all_exclude;

// A launch in flight: its completion count, epoch parity and sequence number, the timestamps it writes, and with EXEC_PROFILE
// its counters' host area (hw.h PMC_*)
typedef struct {
  u32 n, parity, seq, gy, nworkers;
  u32 end_lo, end_hi;       // PKT_TIMESTAMP after its exec: written when it is done (0: none)
  u32 start_lo, start_hi;   // PKT_TIMESTAMP before its exec, deferred to the end of the launch before it (0: none)
  u32 stamp_lo, stamp_hi;   // the start timestamp's address, for its counter record
  u32 pmc_lo, pmc_hi, go_lo, go_hi;
} Launch;
static Launch launches[2], *pending = &launches[0], *older = &launches[1];  // the last launch and the one before it
static u32 armed_lo, armed_hi;  // a timestamp not yet written: the start of the next launch, if an exec follows
static u32 after_exec, done_lo, done_hi;

static void set_dest(u32 gy, u32 n);
static void publish_done(u32 seq);
static void pmc_collect(Launch *l, u32 t_lo, u32 t_hi);

static void stamp(u32 lo, u32 hi, u32 t_lo, u32 t_hi) {
  u32 stage = CP_SCRATCH + 64 + (lo & 15);
  write32(stage, t_lo);
  write32(stage + 4, t_hi);
  fence();
  noc_write(lo, hi, stage, 8);
}

static void clock(u32 *lo, u32 *hi) { *lo = read32(WALL_CLOCK_L); *hi = read32(WALL_CLOCK_H); }  // reading L latches H

// Wait for a launch's workers, then tell every worker it is done (its successors' gated transfers start). Its end timestamp
// is this moment, and so is the start of the launch after it (`next`) if that one was already sent.
static void wait_launch(Launch *l, Launch *next) {
  u32 counter = CP_WORK_DONE + 16 * l->parity;
  WAIT_FAST(read32(counter) >= l->n);
  clock(&done_lo, &done_hi);
  write32(counter, 0);
  fence();
  publish_done(l->seq);
  l->n = 0;
  if (l->end_lo | l->end_hi) stamp(l->end_lo, l->end_hi, done_lo, done_hi);
  if (next && (next->start_lo | next->start_hi)) { stamp(next->start_lo, next->start_hi, done_lo, done_hi); next->start_lo = next->start_hi = 0; }
  if (l->pmc_lo | l->pmc_hi) pmc_collect(l, done_lo, done_hi);
}

// Wait for every launch (before anything that must follow them: a signal, a serialized go), in order
static void drain(void) {
  if (older->n) wait_launch(older, pending);
  if (pending->n) wait_launch(pending, 0);
}

// Publish launches as soon as they are done (in order), between the steps of preparing the next one and while the ring is empty
static void poll(void) {
  if (older->n) {
    if (read32(CP_WORK_DONE + 16 * older->parity) < older->n) return;
    wait_launch(older, pending);
  }
  if (pending->n && read32(CP_WORK_DONE + 16 * pending->parity) >= pending->n) wait_launch(pending, 0);
}

// A timestamp that no exec follows is written when the CP gets to the next packet
static void flush_armed(void) {
  if (!(armed_lo | armed_hi)) return;
  u32 lo, hi;
  clock(&lo, &hi);
  stamp(armed_lo, armed_hi, lo, hi);
  armed_lo = armed_hi = 0;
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

// Counters of profiled launches (hw.h PMC_*). The CP reads remote registers and worker records on NoC0 with tid 0 (as noc_read), each
// into the 64 bytes of `local` at the same offset as its address (a read keeps it).
static void remote_read(u32 coord, u32 addr, u32 bytes, u32 local) {
  volatile u32 *c = CMD_BUF(0, READ_BUF);
  noc_wait_idle(c);
  c[TARG_LO] = addr; c[TARG_MID] = 0; c[TARG_COORD] = coord;
  c[RET_LO] = local;
  c[PACKET_TAG] = 0;
  c[AT_LEN_BE] = bytes;
  noc_send(c);
}

// A read of a remote NIU status register can answer with the register the read before it asked for: read each one twice.
static void read_cp_regs(u32 stage) {
  u32 list = CP_PMC_TABLE + PMC_CP_LIST, n = MIN(read32(list), PMC_CP_REGS);
  for (u32 i = 0; i < 2 * n; i++) {
    u32 addr = read32(list + 8 + 8 * (i >> 1));
    remote_read(read32(list + 4 + 8 * (i >> 1)), addr, 4, stage + 64 * (i >> 1) + (addr & 63));
    noc_wait(0, 0, 1);
  }
}

// The launch is done: its CP registers' change, then every worker's record, behind a header, to the record of its sequence number
static void pmc_collect(Launch *l, u32 t_lo, u32 t_hi) {
  u32 list = CP_PMC_TABLE + PMC_CP_LIST, n = MIN(read32(list), PMC_CP_REGS), rec = CP_PMC_RECORD;
  read_cp_regs(CP_PMC_AFTER);
  for (u32 i = 0; i < n; i++) {
    u32 at = 64 * i + (read32(list + 8 + 8 * i) & 63);
    write32(rec + PMC_REC_CP + 4 * i, read32(CP_PMC_AFTER + at) - read32(CP_PMC_BEFORE + at));
  }
  u32 workers = MIN(l->nworkers, PMC_MAX_CORES), rows = MIN(l->gy, l->nworkers), code = CODE_SLOT_BASE + l->parity * CODE_SLOT_BYTES;
  for (u32 i = 0; i < workers; i++) remote_read(phys(i / rows, i % rows), code, PMC_CORE_BYTES, rec + PMC_REC_CORES + i * PMC_CORE_BYTES);
  noc_wait(0, 0, 1);
  write32(rec, l->seq); write32(rec + 4, l->nworkers | l->gy << 16);
  write32(rec + 8, l->stamp_lo); write32(rec + 12, l->stamp_hi);
  write32(rec + 16, l->go_lo); write32(rec + 20, l->go_hi);
  write32(rec + 24, t_lo); write32(rec + 28, t_hi);
  fence();
  u32 off = PMC_TABLE_BYTES + (l->seq % PMC_RING) * PMC_LAUNCH_BYTES, lo = l->pmc_lo + off, hi = l->pmc_hi + (lo < off);
  noc_write(lo, hi, rec, PMC_REC_CORES + workers * PMC_CORE_BYTES);
  l->pmc_lo = l->pmc_hi = 0;
}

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
  u32 full_grid = nworkers == 10 * columns - 2, profile = p[1] & EXEC_PROFILE;
  write32(buf + SLOT_COLUMN_COMPLETION, full_grid);
  // Dependency metadata lets workers stream independent inputs early. A profiled launch runs alone.
  u32 overlap = (p[1] & (EXEC_DEPS | EXEC_PROFILE)) == EXEC_DEPS;
  write32(buf + SLOT_GATE, overlap ? p[10] : 0);
  if (profile) noc_read(p[12], p[13], 0, PMC_TABLE_BYTES, CP_PMC_TABLE);
  fence();
  // The slots this launch overwrites belong to the launch before the last: it must be done.
  if (older->n) wait_launch(older, pending);
  if (!overlap) drain();
  set_dest(gy, nworkers);
  send_dest(kern + PROG_HDR_BYTES, code, kern_bytes - PROG_HDR_BYTES, 1);
  send_dest(buf + off, DISPATCH_SLOT0 + next_slot * DISPATCH_SLOT_BYTES + off, SLOT_BYTES - off, 1);
  if (profile) {
    send_dest(CP_PMC_TABLE, code + CODE_SLOT_BYTES - PMC_TAIL_BYTES, PMC_WORKER_TABLE, 1);
    read_cp_regs(CP_PMC_BEFORE);
  }
  slot_parity = next_slot;
  u32 ep = (++global_seq << 1) | slot_parity;
  write32(CP_GO_SRC, ep);
  fence();
  send_dest(CP_GO_SRC, STEP_EPOCH, 4, 0);
  // the last launch becomes the older one: the next launch (or a drain) waits for it
  Launch *l = older;  // drained: older->n == 0
  older = pending;
  pending = l;
  l->n = full_grid ? columns : nworkers;
  l->parity = slot_parity; l->seq = global_seq; l->gy = gy; l->nworkers = nworkers;
  l->end_lo = l->end_hi = 0;
  clock(&l->go_lo, &l->go_hi);
  l->stamp_lo = armed_lo; l->stamp_hi = armed_hi;
  l->pmc_lo = profile ? p[12] : 0; l->pmc_hi = profile ? p[13] : 0;
  // its start: now, or when the launch before it is done
  l->start_lo = l->start_hi = 0;
  if (armed_lo | armed_hi) {
    if (older->n) { l->start_lo = armed_lo; l->start_hi = armed_hi; }
    else stamp(armed_lo, armed_hi, l->go_lo, l->go_hi);
    armed_lo = armed_hi = 0;
  }
}

static void packet(const u32 *p) {
  u32 follows_exec = after_exec;
  after_exec = p[0] == PKT_EXEC;
  if (p[0] == PKT_EXEC) return exec(p);
  if (p[0] == PKT_TIMESTAMP) {
    if (follows_exec) {  // the launch's end: when it is done
      if (pending->n) { pending->end_lo = p[2]; pending->end_hi = p[3]; }
      else stamp(p[2], p[3], done_lo, done_hi);
      return;
    }
    flush_armed();
    armed_lo = p[2]; armed_hi = p[3];
    return;
  }
  flush_armed();
  if (p[0] != PKT_WAIT) drain();
  queue_packet(p, CP_SCRATCH);
}

NORETURN cp_main(void) {
  configure_csr();
  invalidate_icache();
  noc_init(0);
  columns = (read32(NODE_ID(0)) & 63) - 2;
  global_seq = slot_parity = kc_n = 0;
  pending->n = older->n = 0;
  armed_lo = armed_hi = after_exec = 0;
  kc_top = CP_KERNELS;
  write32(CP_WORK_DONE, 0);
  write32(CP_WORK_DONE + 16, 0);
  set_dest(10, 10 * columns - 2);
  all_rect = dest_rect; all_exclude = dest_exclude;
  queue_run(CP_RING, CP_CMDBUF_STAGE, CP_CMDBUF_CHUNK, packet, poll);
}
