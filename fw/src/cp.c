#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

static u32 seq, target, workers, pmc_lo, pmc_hi, pmc_active;

// Until every column of every launch so far has reported (worker.c COL_DONE).
static void drain(void) { while ((int)(read32(CP_WORK_DONE) - target) < 0) fence(); fence(); }

typedef struct {
  unsigned long long generation;
  u32 used;
} Arena;
static Arena arenas[2];
static u32 current, running, code_gen;

// Cache complete images in CP L1. Use the reserved part of each image's 64-byte header for the hash chain
// and FIFO eviction metadata. A miss reads directly into the cache, a hit never accesses the backing buffer.
typedef struct Program {
  u32 entry[5], ctrl, active, flags;
  u32 id_lo, id_hi, span;
  struct Program *next;
  u32 bank, base;
  unsigned long long generation;
} Program;
_Static_assert(sizeof(Program) <= PROG_HDR_BYTES, "program header overflow");
_Static_assert(CP_BUCKETS + CP_BUCKET_COUNT * sizeof(Program *) <= CP_CMDBUF_STAGE, "cache index overflow");
static Program **bucket(u32 id) { return (Program **)CP_BUCKETS + (id & (CP_BUCKET_COUNT - 1)); }
static u32 head, tail, used;

static void evict(void) {
  Program *old = (Program *)head;
  if (old->span) {
    Program **link = bucket(old->id_lo);
    while (*link != old) link = &(*link)->next;
    *link = old->next;
    used -= old->span;
    head += old->span;
  } else {  // padding at the end of the ring
    used -= L1_SIZE - head;
    head = CP_CACHE;
  }
  if (head == L1_SIZE) head = CP_CACHE;
}

static Program *program(const u32 *p) {
  Program **chain = bucket(p[5]);
  for (Program *e = *chain; e; e = e->next)
    if (e->id_lo == p[5] && e->id_hi == p[6]) return e;

  u32 span = (p[4] + 63) & ~63u;
  u32 pad = tail + span > L1_SIZE ? L1_SIZE - tail : 0;
  while (used + span + pad > L1_SIZE - CP_CACHE) evict();
  if (pad) {
    ((Program *)tail)->span = 0;
    used += pad;
    tail = CP_CACHE;
  }
  Program *e = (Program *)tail;
  noc_read(p[2], p[3], 0, p[4], tail);
  e->id_lo = p[5], e->id_hi = p[6], e->span = span;
  e->base = 0;
  e->next = *chain;
  *chain = e;
  used += span;
  tail += span;
  if (tail == L1_SIZE) tail = CP_CACHE;
  write32(CP_PROG_COUNT, read32(CP_PROG_COUNT) + 1);
  return e;
}

// Active is part of the hashed image, so a hit covers exactly the workers that received the code.
// Append without disturbing the running image. Recycle only the other arena, invalidating its entries in O(1).
static void load_code(Program *e, u32 active) {
  if (arenas[current].used + e->span > PROG_SLOT_BYTES) {
    current = running ^ 1;
    if (arenas[current].used + e->span > PROG_SLOT_BYTES) {
      arenas[current].generation++;
      arenas[current].used = 0;
    }
  }
  Arena *a = &arenas[current];
  e->bank = current;
  e->generation = a->generation;
  e->base = PROG_SLOT0 + current * PROG_SLOT_BYTES + a->used;
  a->used += e->span;
  for (u32 off = 0; off < e->span; off += NOC_MAX_BURST)
    broadcast_workers(e->base + off, (u32)e + off, MIN(NOC_MAX_BURST, e->span - off), active);
  write32(CP_CODE_GEN, ++code_gen);
}

static void exec(const u32 *p) {
  Program *e = program(p);
  u32 parity = ++seq & 1, flags = e->flags & (PROG_DMA_ONLY | PROG_READ_PORTS);
  u32 active = e->active && e->active < workers ? e->active : workers;
  if (!e->base || e->generation != arenas[e->bank].generation) {
    load_code(e, active);
    flags |= SLOT_NEW_CODE;
  }
  running = e->bank;
  // This stage and go word were last used two launches ago, so they have left L1: the launch after that one has completed.
  u32 base = e->base, args = p[1] ? (p[1] + 31) & ~31u : MIN(p[9], ARG_BYTES), stage = CP_SLOT_STAGE + parity * DISPATCH_SLOT_BYTES;
  if (p[1]) {
    for (u32 off = 0; off < args; off += 32) {
      #pragma clang loop unroll(full)
      for (u32 i = 0; i < 8; i++) write32(stage + SLOT_ARGS + off + 4 * i, p[8 + off/4 + i]);
    }
  } else if (args) noc_read(p[7], p[8], 0, args, stage + SLOT_ARGS);
  #pragma clang loop unroll(full)
  for (u32 r = 0; r < 5; r++) write32(stage + SLOT_PC + 4 * r, base + e->entry[r]);
  write32(stage + SLOT_BASE, base);
  write32(stage + SLOT_FLAGS, flags);
  write32(stage + SLOT_CODE_GEN, code_gen);
  write32(stage + SLOT_ACTIVE, active);
  write32(stage + SLOT_PMC, pmc_lo);
  write32(stage + SLOT_PMC + 4, pmc_hi);
  if (pmc_lo | pmc_hi) pmc_active = active;
  pmc_lo = pmc_hi = 0;
  write32(stage + SLOT_CTRL, MIN(e->ctrl, CTRL_MAX));
  u32 go = CP_GO_STAGE + parity * 16 + (STEP_EPOCH & 15);
  write32(go, 0x80000000u | seq << 1 | parity);
  readback(go);
  broadcast_workers(DISPATCH_SLOT0 + parity * DISPATCH_SLOT_BYTES, stage, SLOT_ARGS + args, active);
  // Arm the go: everything but the pushes is done while the launch before still runs. It follows the slot on the same static VC.
  Rects r;
  worker_rects(&r, active);
  volatile u32 *c = CMD_BUF(0, MCAST_BUF);
  c[TARG_LO] = go;
  c[RET_LO] = STEP_EPOCH;
  c[AT_LEN_BE] = 4;
  c[RET_COORD] = r.coord[0];
  c[CTRL] = r.ctrl[0];
  noc_room(0, MCAST_BUF, 3);
  drain();
  c[CMD_CTRL] = 1;
  #pragma clang loop unroll(disable)
  for (u32 i = 1; i < r.n; i++) { c[RET_COORD] = r.coord[i]; c[CTRL] = r.ctrl[i]; c[CMD_CTRL] = 1; }
  Q->limit[0][MCAST_BUF] = Q->pushed[0][MCAST_BUF] += r.n;  // pushed by hand: read CMD_BUF_AVAIL before the next one
  target += (active + GRID_ROWS - 1) / GRID_ROWS;
  write32(STEP_EPOCH, read32(go));  // for the host: the last launch sent
}

static void packet(const u32 *p) {
  // In a profiled pair, timestamp the last worker finishing, then let workers read out.
  // The ordinary completion barrier still gates every later signal and launch on completed writes.
  if (pmc_active) {
    WAIT_FAST(read32(CP_PMC_DONE) == pmc_active);
    if (p[0] == PKT_TIMESTAMP) queue_packet(p, CP_SCRATCH);
    write32(CP_PMC_DONE, 0);
    fence();
    broadcast_workers(PMC_RELEASE, CP_PMC_RELEASE, 4, pmc_active);
    pmc_active = 0;
    if (p[0] == PKT_TIMESTAMP) return;
  }
  if (p[0] == PKT_EXEC) return exec(p);
  if (p[0] != PKT_WAIT) drain();
  if (p[0] == PKT_TIMESTAMP) { pmc_lo = p[4]; pmc_hi = p[5]; }
  queue_packet(p, CP_SCRATCH);
}

NORETURN cp_main(void) {
  configure_csr(0);
  invalidate_icache();
  u32 b = read32(DRAM_BANKS_ADDR);
  dram_banks = (b == 7 || b == 8) ? b : DRAM_BANKS;
  noc_init(0);
  u32 right = noc_coord(0) & 63;
  workers = (right - 2) * GRID_ROWS - 2;
  seq = target = used = 0;
  head = tail = CP_CACHE;
  for (u32 i = 0; i < CP_BUCKET_COUNT; i++) write32((u32)bucket(i), 0);
  pmc_lo = pmc_hi = pmc_active = 0;
  write32(CP_PMC_DONE, 0);
  write32(CP_PMC_RELEASE, 1);
  write32(CP_PMC_ABI, (1u << 16) | PMC_BYTES);
  write32(CP_INLINE_ARGS, INLINE_BYTES);
  write32(CP_CODE_GEN, 0);
  write32(CP_PROG_COUNT, 0);
  write32(CP_WORK_DONE, 0);
  queue_run(CP_RING, CP_CMDBUF_STAGE, CP_CMDBUF_CHUNK, packet, 0);
}
