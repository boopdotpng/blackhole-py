// The data movers' DMA engine (API: fw/mover.h, DM_* in hw.h). BRISC moves a kernel's read CBs (DRAM -> L1, NoC0) and
// NCRISC its write CBs (L1 -> DRAM, NoC1). The program computes each slot's addresses and queues them (DM_SLOT); the
// engine splits DRAM pages, merges consecutive slots, issues the requests and publishes the slots in order.
//
// Completion: every batch of requests has its own transaction ID (TID0 .. TID0 + NTID - 1, a pool every CB draws from),
// so later batches keep the NoC busy while earlier ones land, and each CB publishes its batches in order independently
// of the others. Requests in flight are bounded by a window (DRAM arbitration is fair only when every reader keeps a
// few in flight): a CB that finds the window full issues nothing more until requests land, and nothing ever blocks
// on another CB's batch.
//
// Shared CBs (DM_ROW / DM_COL / DM_ALL): every member queues the same slots; one member reads each slot from DRAM (the
// leader, rotating over the members slot by slot; core 0 for DM_ALL) and multicasts it to the others, followed by an
// arrival word on the same route. Members free a slot back to its next leader with a credit. BRISC is the data path:
// it reads (always on NoC0), sends row and whole-grid multicasts (NoC0) and publishes the slots landed here
// (M_LANDED). NCRISC is the rest: it sends column multicasts (NoC1) as soon as BRISC has a slot, watches the arrival
// words, publishes the CB's slots in order to the TRISCs and sends the credits. Nothing waits for a multicast to
// leave: a slot is refilled only once every member freed it, so every member has received it.
#include "noc.h"

#define AVAIL_REG(niu) (NOC_REGS(niu) + 0x64)
#define OVFL_REG(niu) (NOC_REGS(niu) + 0x68)
#define CFG0_REG(niu) (NOC_REGS(niu) + 0x100)
#define DBG_RESET_REG(niu) (NOC_REGS(niu) + 0x174)
#define FIFO_EMPTY 0x10101010u
#define TID_MC 2u    // multicast payloads and arrival words
#define TID_CR 3u    // credits
#define TID0 4u      // data batches
#define NTID 8u
#define BATCH_REQUESTS 64u   // a transaction ID counts 8 bits of requests in flight
#define STALL_CYCLES (1u << 30)
#define MAX_RUN NOC_MAX_BURST
#define NOINLINE __attribute__((noinline))
#define COLD __attribute__((noinline, minsize))
#define API __attribute__((used))
// A hardware fence that lets the compiler keep the engine's own state (private RAM, never touched by anything else) in
// registers across it: every word another agent reads or writes goes through read32 / write32, which are volatile and
// stay ordered around it.
#define fence() __asm__ volatile("fence")

#define SHARE_ROW 1
#define SHARE_COL 2
#define SHARE_ALL 3

// A shared CB's state, in its control block from DM_CTRL_SHARE (16-byte aligned words where the NoC writes them)
#define M_ARRIVE 0     // + 4k: 1 + the last slot multicast into ring slot k
#define M_SPAN 32      // + 4k: the leader's bytes of ring slot k: first << 24 | end, from the slot's start
#define M_SRC 64       // + 4k: the arrival word's source on the leader
#define M_LANDED 96    // slots landed here (BRISC -> NCRISC)
#define M_TOTAL 100    // 1 + the slots in the CB, once known (BRISC -> NCRISC)
#define M_QUEUED 104   // slots this core's program has queued: they exist (BRISC -> NCRISC)
#define M_CREDIT 128   // + 16k: credits for ring slot k

typedef struct { u32 off, stride, len; } Entry;   // one queued box; len = bytes | runs << 20 | more << 27 | arg << 28
typedef struct { u32 pushed, slots, issued, taken, pad[4]; Entry ring[DM_QUEUE_SLOTS]; } Queue;
#define E_BYTES(x) ((x)->len & 0xfffff)
#define E_RUNS(x) ((x)->len >> 20 & 127)
#define E_MORE(x) ((x)->len & DM_MORE)
#define E_ARG(x) ((x)->len >> 28)

enum { K_QUEUE, K_MEMBER };   // a CB this RISC moves; NCRISC's side of a shared read CB

typedef struct {
  u32 kind, descriptor, progress, kick;   // kick: slots pending before dm_slot runs the engine
  u32 arg, next_off;           // the buffer argument in lo / hi, the offset after the last dense run
  u32 taken, more;             // entries consumed; the current entry continues its slot
  Queue *qh;
  u32 lo, hi;                  // buffer base (u64 kernel argument)
  u32 shift, bank, banked, page;   // interleaved DRAM, page 1 << shift; or one bank's DRAM
  u32 write, depth, cnt, n, issued, landed, done, rot, cap;
  u32 addr, pitch, chunk, per, cb, slot_bytes, bytes;
  u32 gtab, gn, ghi, glo, gbase; // a gather's next index (L1 address, 0: no gather), clamp, scales and base (hw.h DM_SLOT)
  // shared CBs: the leader of slot i is member i % nlead (nlead 1: member 0); mine is my index among the leaders
  u32 share, members, me, mine, nlead, axis, self, rect, exclude, mstate, credited, mbase, lead0, fwd, pub;
  u32 bh, bt;                  // batches in flight, oldest first: bq[bh % NTID] .. bq[(bt - 1) % NTID]
  unsigned char bq[NTID];
  u32 ki, kd, kc, kf, li, ld, lc, lf;  // issued / done / credited / forwarded % depth, and % nlead: no divides
  u32 port_index, base, within, end;
  u32 peer, own, bias, phase_mask;
  volatile u32 *cmd, *remote, *local, *route;
} Stream;

typedef struct {
  u32 niu, fifo, window, inflight, control_room, avail, dbuf;
  u32 free, open, cmds;          // free transaction IDs (bits), the open batch's (NTID: none), data commands fired
  u32 bend[NTID];                // commands fired when the batch closed
  unsigned short bn[NTID], breq[NTID];   // the whole slots and requests of each batch
  unsigned short ports[DRAM_BANKS * 3];
} Engine;

// DM_PROFILE builds count cycles per engine phase (fw.worker_image(profile=True)); dm_end stores them at DM_PROF + 64 * role:
// retire, advance, issue, rounds, rounds that moved something, cycles in the API, dm_slot calls, dm_begin -> dm_end,
// credits, multicasts, arrivals, dense
#ifdef DM_PROFILE
INLINE u32 cycles(void) { u32 v; __asm__ volatile("rdcycle %0" : "=r"(v)); return v; }
#define PROF(i, t) (STATE->prof[i] += cycles() - (t))
#define PROF_T(t) u32 t = cycles()
#else
#define PROF(i, t) ((void)0)
#define PROF_T(t) ((void)0)
#endif

enum { ENGINE_OFF, ENGINE_GENERAL, PLAIN_READY, PLAIN_INFLIGHT };

typedef struct {
  Engine e;
#ifdef DM_PROFILE
  u32 prof[12];
#endif
  u8 live, ns, nq, released;   // engine mode, stream and queue counts, launch gate status
  u32 slot, completion, deferred, coalesce;
  u32 gate_seq, gate_mask;   // launch overlap (hw.h DONE_SEQ)
  unsigned char qs[DM_MAX_CBS];  // queue j -> stream
  Stream ss[DM_MAX_CBS];
} State;
#define STATE ((State *)DM_STATE)
_Static_assert(sizeof(State) <= DM_STATE_END - DM_STATE, "engine state exceeds its private RAM");
_Static_assert(sizeof(Queue) == DM_QUEUE_BYTES, "Queue layout (hw.h DM_QUEUE_BYTES)");
_Static_assert(DM_QUEUE_ADDRESS(DM_MAX_CBS-1) + DM_QUEUE_BYTES <= DM_STATE, "queues overlap engine state");
#define QUEUE(j) ((Queue *)DM_QUEUE_ADDRESS(j))
_Static_assert(!(DM_QUEUE_SLOTS & (DM_QUEUE_SLOTS - 1)), "DM_QUEUE_SLOTS is a power of two");

// clang turns zeroing loops into memset calls; there is no libc
void *memset(void *d, int c, unsigned n) {
  for (volatile u8 *p = d; n; n--) *p++ = (u8)c;
  return d;
}

INLINE u32 mod3(u32 x) { return x - 3 * (u32)(((unsigned long long)x * 0xAAAAAAABull) >> 33); }
INLINE u32 wrap(u32 x, u32 n) { return ++x == n ? 0 : x; }

static COLD void fail(u32 role, u32 s, u32 code) {
  u32 previous = read32(DM_ERR);
  if (code != 13 || !(previous & 0xffff))
    write32(DM_ERR, (previous & 0xc0000000u) | (role + 1) << 24 | s << 16 | code);
  fence();
}

INLINE void fifo_mode(u32 niu, u32 enable) {
  u32 cfg = CFG0_REG(niu);
  write32(cfg, (read32(cfg) & ~(1u << 16)) | (enable << 16));
  read32(cfg);
  fence();
}

INLINE void idle_commands(u32 niu) {
  for (u32 b = 0; b < 4; b++) noc_wait_idle(CMD_BUF(niu, b));
}

// A control command buffer (multicast, credits). In FIFO mode wait for both of their FIFOs to empty every 16.
static NOINLINE volatile u32 *cmd(Engine *e, u32 buf) {
  volatile u32 *c = CMD_BUF(e->niu, buf);
  if (e->fifo) {
    if (!e->control_room) {
      fence();
      while ((read32(e->avail) & 0xff0000ffu) != 0x10000010u) {}
      e->control_room = 16;
    }
    e->control_room--;
  } else noc_wait_idle(c);
  return c;
}

INLINE void fire(Engine *e, volatile u32 *c) {
  if (e->fifo) c[CMD_CTRL] = 1;
  else noc_send(c);
}

// Data commands still in the NIU's request FIFO: the NIU counts a request against its transaction ID only once it
// leaves the FIFO.
INLINE u32 queued(Engine *e) { return e->fifo ? 16 - (read32(e->avail) >> e->dbuf & 255) : 0; }

// Retire every CB's completed batches, each CB's in order (reads landed, writes acknowledged). Returns how many.
static NOINLINE u32 retire(State *st) {
  Engine *e = &st->e;
  u32 n = 0, q = ~0u;
  fence();
  for (u32 k = 0; k < st->ns; k++) {
    Stream *s = &st->ss[k];
    for (; s->bh != s->bt; s->bh++, n++) {
      u32 b = s->bq[s->bh & (NTID - 1)], after = e->cmds - e->bend[b];   // commands fired since; the FIFO holds 16
      if (after < 16) {
        if (q == ~0u) q = queued(e);
        if (after < q) break;
      }
      if (read32(OUTSTANDING(e->niu, TID0 + b))) break;
      s->landed += e->bn[b];
      e->inflight -= e->breq[b];
      e->free |= 1u << b;
    }
  }
  return n;
}

static NOINLINE void open_batch(State *st, Stream *s) {
  Engine *e = &st->e;
  while (!e->free) retire(st);
  u32 b = 0;
  while (!(e->free >> b & 1)) b++;
  e->free &= ~(1u << b);
  e->open = b;
  e->bn[b] = e->breq[b] = 0;
  s->cmd[PACKET_TAG] = (TID0 + b) << 10;
}

INLINE void close_batch(Engine *e, Stream *s) {
  if (e->open == NTID) return;
  e->bend[e->open] = e->cmds;
  s->bq[s->bt++ & (NTID - 1)] = e->open;
  e->open = NTID;
}

// `requests` more in the open batch (a new one at the counter's limit: a slot may span batches and counts in the last).
static NOINLINE void reserve(State *st, Stream *s, u32 requests) {
  Engine *e = &st->e;
  if (e->open != NTID && e->breq[e->open] + requests > BATCH_REQUESTS) close_batch(e, s);
  if (e->open == NTID) open_batch(st, s);
  if (e->fifo) while (queued(e) + requests > 16) {}   // the NIU's request FIFO holds 16 commands
  e->inflight += requests;
  e->breq[e->open] += requests;
}

INLINE void adjust(Engine *e, u32 reserved, u32 actual) {
  e->inflight += actual - reserved;
  e->breq[e->open] += actual - reserved;
}

// `n` slots fully issued: they land with the open batch, else with the CB's newest batch in flight, else now.
INLINE void slots_issued(Engine *e, Stream *s, u32 n) {
  if (e->open != NTID) e->bn[e->open] += n;
  else if (s->bh != s->bt) e->bn[s->bq[(s->bt - 1) & (NTID - 1)]] += n;
  else s->landed += n;
}

// Convert the first virtual address of a contiguous run. Cross-page updates
// thereafter only advance the bank and port; a discontinuity seeks again.
static COLD u32 seek(Stream *s, u32 off, u32 len) {
  u32 lo = s->lo + off, hi = s->hi + (lo < off), carry = lo + len - 1 < lo;
  if (s->banked ? hi != s->hi || carry : (hi & 0xffffffu) + carry >= DRAM_BANKS) return 5;
  u32 index = lo >> s->shift | (hi & 0xffffff) << (32 - s->shift);
  u32 stripe = s->banked ? lo >> 14 : index >> 3;
  s->within = lo & (s->page - 1);
  s->base = stripe << s->shift;
  s->port_index = (mod3(stripe + s->rot) << 3) + (s->banked ? s->bank : index & 7);
  return 0;
}

// Multicast `len` bytes at `src` to the same address on the CB's other members (posted, TID_MC).
static COLD void mcast(Engine *e, Stream *s, u32 src, u32 dst, u32 len) {
  while (len) {
    u32 n = MIN(len, MAX_RUN);
    volatile u32 *c = cmd(e, MCAST_BUF);
    c[TARG_LO] = src; c[RET_LO] = dst; c[RET_COORD] = s->rect; c[AT_LEN_BE] = n; c[BRCST_EXCLUDE] = s->exclude;
    fire(e, c);
    src += n; dst += n; len -= n;
  }
}

// Slot `i`, which this core leads, has landed: send it and then its arrival word down the same route (they land in order).
static COLD void forward(Engine *e, Stream *s, u32 i) {
  PROF_T(t0);
  u32 k = s->kf, span = read32(s->mstate + M_SPAN + 4 * k), at = s->cb + k * s->slot_bytes, src = s->mstate + M_SRC + 4 * k;
  mcast(e, s, at + (span >> 24), at + (span >> 24), (span & 0xffffff) - (span >> 24));
  write32(src, i + 1);
  fence();   // the arrival word in L1 before the NoC reads it
  mcast(e, s, src, s->mstate + M_ARRIVE + 4 * k, 4);
  PROF(9, t0);
}

// Forward every landed slot this core leads.
static NOINLINE void forwards(Engine *e, Stream *s, u32 landed) {
  for (; s->fwd < landed; s->fwd++, s->kf = wrap(s->kf, s->depth), s->lf = wrap(s->lf, s->nlead))
    if (s->lf == s->mine) forward(e, s, s->fwd);
}

// Slot `i` may be (re)filled: the TRISCs freed it here and, for its leader, on every other member.
INLINE u32 slot_free(Stream *s, u32 i) {
  if (i >= s->depth && s->li == s->mine) {
    u32 cr = s->mstate + M_CREDIT + 16 * s->ki, have = read32(cr);
    if (have < s->members - 1) return 0;
    write32(cr, have - (s->members - 1));   // no later credit for this word can arrive before slot i is filled
  }
  return 1;
}

INLINE u32 member_coord(Stream *s, u32 m) {
  if (s->share == SHARE_ALL) return s->lead0;
  m += s->mbase;
  return s->self | (s->axis ? (m + 2) << 6 : noc_x(m));
}

// Credits for the slots the TRISCs freed here, to the leaders that will refill them. Only for slots this core's program
// has queued (every member queues the same slots): a credit for a slot that never comes could land after the kernel.
static COLD void send_credits(Engine *e, Stream *s, u32 total) {
  PROF_T(t0);
  u32 freed = MIN(s->done, read32(s->cnt + 32)), queued = read32(s->mstate + M_QUEUED);
  for (; s->credited < freed; s->credited++, s->kc = wrap(s->kc, s->depth), s->lc = wrap(s->lc, s->nlead)) {
    u32 next = s->credited + s->depth;
    if (next >= queued) {
      if (!total || next < total - 1) break;   // not queued here yet
      continue;                                // past the end
    }
    if (s->lc == s->mine) continue;
    volatile u32 *c = cmd(e, ATOMIC_BUF);
    c[TARG_LO] = s->mstate + M_CREDIT + 16 * s->kc; c[TARG_COORD] = member_coord(s, s->lc);
    fire(e, c);
  }
  PROF(8, t0);
}

// The DRAM buffer in kernel argument `arg`.
static COLD u32 buffer(Stream *s, u32 slot, u32 arg) {
  const u32 *ext = (const u32 *)(slot + SLOT_ARGS + 8 * arg);
  s->lo = ext[0]; s->hi = ext[1]; s->arg = 255;
  s->banked = s->hi >> 30 == 3;
  if (s->banked) {
    s->bank = s->hi & 0x3fffffffu;
    if (s->bank >= DRAM_BANKS) return 5;
    s->shift = 14;
  }
  else if (s->hi >> 30 == 2) {
    s->shift = s->hi >> 24 & 63;
    if (s->shift < 6 || s->shift > 14) return 4;   // only power-of-two pages
    if ((s->hi & 0xffffffu) >= DRAM_BANKS) return 5;
  } else return 5;   // host memory and L1: not a DMA source yet
  s->page = 1u << s->shift;
  s->arg = arg;
  s->next_off = ~0u;
  return 0;
}

// The DRAM offset of a gather's next run, from its index table (hw.h DM_SLOT).
static COLD u32 gathered(Stream *s) {
  int k = (int)read32(s->gtab);
  s->gtab += 4;
  u32 i = k < 0 ? 0 : (u32)k >= s->gn ? s->gn - 1 : (u32)k;
  return s->gbase + (i >> 4) * s->ghi + (i & 15) * s->glo;
}

// Decode the next entry of a slot.
static COLD u32 entry(Stream *s, u32 i) {
  Entry *x = &s->qh->ring[i & (DM_QUEUE_SLOTS - 1)];
  s->next_off = ~0u;   // the general path moves the DRAM cursor
  s->gtab = 0;
  if (!E_RUNS(x)) {
    // a gather header: the next part's runs take their offsets from an index table in L1
    if (!E_MORE(x) || !E_BYTES(x) || (x->off & 3) || x->off < CTRL_BASE || x->off >= L1_SIZE) return 6;
    s->gtab = x->off; s->gn = E_BYTES(x); s->ghi = x->stride;
    x = &s->qh->ring[s->taken++ & (DM_QUEUE_SLOTS - 1)];
    if (!E_RUNS(x)) return 6;
  }
  s->more = E_MORE(x);
  u32 arg = E_ARG(x), runs = E_RUNS(x), bytes = E_BYTES(x);
  if (arg != s->arg) {
    u32 err = buffer(s, STATE->slot, arg);
    if (err) return err;
  }
  if (!bytes || !runs || bytes > s->slot_bytes || runs > s->slot_bytes / bytes) return 6;
  s->addr = x->off; s->chunk = bytes; s->per = runs; s->bytes = runs * bytes;
  s->pitch = x->stride;
  if (s->gtab) {
    if (runs > (L1_SIZE - s->gtab) / 4) return 6;
    s->gbase = x->off; s->glo = x->stride;
    fence();   // the table landed before this RISC reads it (its program waited for it)
    s->addr = gathered(s);
  }
  return 0;
}

INLINE u32 phys(u32 x, u32 y) { return (y + 2) << 6 | noc_x(x); }

static COLD u32 setup(Stream *s, const u32 *d, u32 niu) {
  u32 mode = d[DM_MODE];
  s->write = mode >> 8 & 1;
  s->share = mode >> 9 & 3;
  s->depth = mode & 255;
  s->cb = d[DM_CB]; s->slot_bytes = d[DM_SLOT_BYTES]; s->cnt = d[DM_CTRL];
  s->arg = 255;
  s->mstate = s->cnt + DM_CTRL_SHARE;
  u32 ctrl_bytes = s->share ? DM_CTRL_BYTES : DM_CTRL_SHARE;
  if ((mode & 0xff00f800u) || (s->write && s->share)) return 6;
  if (!s->depth || (!s->write && s->depth > DM_MAX_DEPTH) || !s->slot_bytes || s->cb < CTRL_BASE || s->cb >= L1_SIZE ||
      s->slot_bytes > (L1_SIZE - s->cb) / s->depth || (s->cnt & 15) || s->cnt < CTRL_BASE ||
      s->cnt > CTRL_BASE + CTRL_MAX - ctrl_bytes) return 6;
  u32 end = s->cb + s->slot_bytes * s->depth;
  if (s->cb < s->cnt + ctrl_bytes && s->cnt < end) return 6;

  u32 cx = read32(CORE_X), cy = read32(CORE_Y), core = read32(CORE_ID);
  u32 gx = read32(GRID_X), gy = read32(GRID_Y), workers = read32(NUM_WORKERS), last = workers - (gx - 1) * gy;
  s->rot = core + (core >> 3);
  s->members = 1; s->me = 0; s->mbase = 0; s->exclude = 0;
  if (s->share == SHARE_ALL) {
    // the launch's first `workers` cores, column-major: whole columns, then `last` rows of the last one
    s->members = workers; s->me = core;
    u32 rows = gx == 1 ? workers : gy, lo = phys(0, 0), hi = phys(gx - 1, rows - 1);
    s->rect = niu ? hi << 12 | lo : lo << 12 | hi;
    if (gx > 1 && last < gy) s->exclude = BRCST_EXCLUDE_GE(noc_x(gx - 1), last + 2);
    s->lead0 = lo;
  } else if (s->share) {
    // The workers of my row / column (the grid's last column may be short), in consecutive groups of `group` (0: one)
    s->axis = s->share == SHARE_COL;
    u32 group = mode >> 16 & 255;
    u32 line = s->axis ? (cx == gx - 1 ? last : gy) : (cy < last ? gx : gx - 1), pos = s->axis ? cy : cx;
    s->members = group ? group : line;
    s->mbase = pos - pos % s->members;
    s->members = MIN(s->members, line - s->mbase);
    s->me = pos - s->mbase;
    s->self = read32(CORE_NOC) & (s->axis ? 63 : 0xfc0);
    u32 lo = member_coord(s, 0), hi = member_coord(s, s->members - 1);
    s->rect = niu ? hi << 12 | lo : lo << 12 | hi;   // NoC1 multicasts from the far corner
  }
  if (s->members > 1) {
    if ((s->mstate & 15) || (s->mstate < end && s->cb < s->mstate + 256)) return 10;
  } else s->share = 0;
  s->nlead = s->share == SHARE_ALL ? 1 : s->members;
  s->mine = s->share == SHARE_ALL ? s->me != 0 : s->me;
  s->cap = MIN(s->depth, workers > 64 && s->slot_bytes < 4096 ? (s->slot_bytes >= 1024 ? 3 : 4) : 8);
  s->n = ~0u; s->issued = s->landed = s->done = s->credited = s->fwd = s->pub = s->bh = s->bt = 0;
  s->ki = s->kd = s->kc = s->kf = s->li = s->ld = s->lf = 0;
  s->lc = s->depth % s->nlead;
  s->peer = s->cnt + (s->write ? 0 : 32);
  s->own = s->cnt + (s->write ? 32 : 0);
  s->bias = s->write ? 0 : s->depth;
  s->phase_mask = s->write ? 0 : 63;
  s->end = end;
  s->cmd = CMD_BUF(niu, s->write ? WRITE_BUF : READ_BUF);
  s->local = s->cmd + (s->write ? TARG_LO : RET_LO);
  s->remote = s->cmd + (s->write ? RET_LO : TARG_LO);
  s->route = s->cmd + (s->write ? RET_COORD : TARG_COORD);
  return 0;
}

// All data requests go through this loop. A gathered fragment has one run
// and a zero L1 stride. A span of equal contiguous slots uses the CB stride.
INLINE u32 emit_runs(Engine *e, Stream *s, u32 size, u32 slots, u32 l1, u32 stride, u32 mask, u32 limit, u32 pitch, u32 reserved) {
  u32 within = s->within, page = s->page, end = s->end, cb = s->cb;
  volatile u32 *c = s->cmd, *local = s->local, *remote = s->remote;
  u32 port = s->port_index;
  *s->route = e->ports[port];
  c[AT_LEN_BE] = size;
  u32 base = s->base, fifo = e->fifo;
  u32 pack = size == stride && pitch == size;
  u32 actual = 0;
  for (u32 i = 0;;) {
    // Merge ready whole slots when DRAM and L1 are contiguous. A wrap is a new run.
    u32 take = 1, wire = size, advance = stride, delta = pitch;
    if (pack) {
      take = slots-i;
      wire = take*size;
      if (wire > end-l1) { wire = end-l1; take = wire/size; }
      advance = delta = wire;
      c[AT_LEN_BE] = wire;
    }
    u32 at = l1 + (within & mask), len = wire;
    for (;;) {
      u32 room = page - within;
      *local = at;
      *remote = base + within;
      if (len > room) c[AT_LEN_BE] = room;
      actual++;
      c[CMD_CTRL] = 1;  // command-register stores to one NIU are ordered
      if (!fifo) { fence(); noc_wait_idle(c); }
      if (len < room) { within += delta; break; }
      if (s->banked) { port += 8; base += page; }
      else if (!(++port & 7)) base += page;
      if (port >= 24) port -= 24;
      *s->route = e->ports[port];
      within = 0;
      if (len == room) break;
      at += room;
      len -= room;
      delta = len;
      c[AT_LEN_BE] = len;
    }
    if (len != wire) c[AT_LEN_BE] = size;
    l1 += advance;
    if (l1 == end) l1 = cb;
    i += take;
    if (i == slots) {
      if (i == limit) break;
      fence();
      u32 available = read32(s->peer) + s->bias - s->issued;
      if (available < i || available > s->depth) return 0;
      slots = MIN(available, limit);
      if (i == slots) break;
    }
  }
  e->cmds += actual;
  adjust(e, reserved, actual);
  s->within = within; s->base = base; s->port_index = port;
  return slots;
}

// Queue fast path: consecutive entries that are each one run, start at a 64-byte boundary (16 for writes) and follow each
// other in the same buffer merge into requests across slots, splitting only at pages.
// Returns the slots issued (0: the entry needs the general path, which also reports its errors; ~0: error 12).
static u32 dense(State *st, Stream *s, u32 issued, u32 batch) {
  Engine *e = &st->e;
  u32 t = s->taken;
  Entry *x = &s->qh->ring[t & (DM_QUEUE_SLOTS - 1)];
  u32 runs = E_RUNS(x), arg = E_ARG(x), off = x->off, len = E_BYTES(x) * runs, mask = s->write ? 15 : 63;
  if (E_MORE(x) || (runs != 1 && x->stride != E_BYTES(x)) || !len || len > s->slot_bytes) return 0;
  if (arg != s->arg && buffer(s, st->slot, arg)) return 0;
  if (((s->lo + off) & mask) || ((s->cb | s->slot_bytes) & mask) || len > s->page) return 0;
  // Plan over every queued entry up to the cap, not just the free slots: emit_runs extends the batch as the TRISCs free
  // slots.
  u32 m = 1, limit = s->members > 1 ? 1 : MIN(s->cap, s->qh->slots - issued);   // a leader's slots aren't consecutive
  if (!(len & mask))
    for (u32 next = off + len; m < limit; m++, next += len) {
      Entry *y = &s->qh->ring[(t + m) & (DM_QUEUE_SLOTS - 1)];
      if (y->off != next || y->len != x->len || (runs != 1 && y->stride != x->stride)) break;
    }
  // A run that starts where the last one ended continues its DRAM cursor (emit_runs advanced it); else seek.
  if (off != s->next_off && seek(s, off, m * len)) return 0;
  u32 requests = m + ((s->within + m * len - 1) >> s->shift);
  reserve(st, s, requests);
  s->issued = issued;   // emit_runs counts free slots from it
  u32 got = emit_runs(e, s, len, MIN(m, batch), s->cb + s->ki * s->slot_bytes, s->slot_bytes, mask & s->phase_mask, m, len, requests);
  if (!got) return ~0u;   // the CB's counts are inconsistent (error 12)
  if (s->members > 1) write32(s->mstate + M_SPAN + 4 * s->ki, len);
  s->next_off = off + got * len;
  s->taken = t + got;
  s->ki += got;
  if (s->ki >= s->depth) s->ki -= s->depth;
  return got;
}

typedef struct {
  u32 per, left, at, packets, gap;  // chunks still to plan, bytes left in this run, L1 cursor
  u32 cont, start;                  // the entry continues the slot; where the slot's data starts
} Fragment;

static COLD u32 fragment(Stream *s, Fragment *w, u32 *size, u32 *at) {
  if (!w->per && !w->left) {
    u32 base = s->cb + s->ki*s->slot_bytes;
    if (!w->cont) w->start = w->at = base + ((s->lo + s->addr) & s->phase_mask);
    if (w->at + s->bytes > base + s->slot_bytes) return 9;
    if (s->members > 1) write32(s->mstate + M_SPAN + 4 * s->ki, (w->start - base) << 24 | (w->at + s->bytes - base));
    w->per = s->per;
  }
  w->packets = 1;
  w->gap = 0;
  if (!w->left) {
    u32 off = s->addr, pitch = s->pitch, skip = s->li != s->mine;
    do {
      u32 available = w->per, take = 1;
      if (s->gtab) {}   // a gather's runs one at a time (consecutive ones still merge below)
      else if (pitch == s->chunk) take = available;
      else if (!w->left && available > 1 && !skip && !((pitch - s->chunk) & (s->write ? 15 : 63)) && !(((s->lo + off) ^ w->at) & 15)) {
        // Equal-stride requests inside one DRAM page share routing and size.
        // Keep the end-of-page request for the ordinary page transition.
        u32 within = (s->lo + off) & (s->page - 1), backwards = (int)pitch < 0;
        u32 distance = backwards ? -pitch : pitch;
        if (s->chunk < s->page - within) {
          u32 room = backwards ? within : s->page - within - s->chunk - 1;
          room = MIN(room, backwards ? off : ~off);   // table offsets wrap separately from the base
          take = MIN(available, 16);
          if (distance) take = MIN(take, 1 + room / distance);
          w->packets = take;
          if (take > 1) w->gap = pitch - s->chunk;
        }
      }
      w->per -= take;
      w->left += take * s->chunk;
      s->addr = !s->gtab ? s->addr + take * pitch : w->per ? gathered(s) : ~0u;
    } while (w->per && w->packets == 1 && s->addr == off + w->left);
    if (!skip) {
      if (!s->write && (((s->lo + off) ^ w->at) & 63)) return 3;
      u32 err = seek(s, off, w->packets > 1 ? s->chunk : w->left);
      if (err) return err;
    }
  }
  *size = w->packets > 1 ? s->chunk : MIN(w->left, 15 * s->page);
  if (s->write && ((w->at ^ s->within) & 15)) *size = MIN(*size, 64);
  *at = w->at;
  u32 consumed = *size * w->packets;
  w->at += consumed;
  w->left -= consumed;
  return 0;
}

// NoC writes require matching low four bits on L1 and DRAM. A packed CB can start at any
// byte offset in DRAM. Stage these fragments at the required phase until their requests depart.
static u8 write_stage[128] __attribute__((aligned(64)));
static COLD u32 phase_write(Engine *e, u32 src, u32 phase, u32 bytes) {
  fence();
  while (queued(e)) {}
  for (u32 t = 0; t < NTID; t++) wait_zero(OUTGOING(e->niu, TID0 + t));
  u32 dst = (u32)write_stage + phase;
  for (u32 j = 0; j < bytes; j++) write8(dst+j, read8(src+j));
  fence();
  return dst;
}

// Launch overlap: a write, a shared CB or a read of a buffer an earlier launch of the batch writes waits until every earlier
// launch has finished. Weights stream meanwhile.
INLINE u32 held(State *st, Stream *s, u32 arg) {
  if (st->released || (!s->write && s->members <= 1 && !(st->gate_mask >> arg & 1))) return 0;
  if ((int)(read32(DONE_SEQ) - st->gate_seq) < 0) return 1;
  st->released = 1;
  return 0;
}

static NOINLINE u32 issue(State *st, u32 k) {
  Engine *e = &st->e;
  Stream *s = &st->ss[k];
  u32 issued = s->issued, available = read32(s->peer) + s->bias - issued;
  if (available > s->depth) return 12;
  u32 batch = MIN(MIN(s->cap, available), s->qh->slots - issued), filled = 0;
  if (!batch) return 0;
  Fragment w;
  w.per = w.left = w.cont = 0;
  u32 err = 0;
  while (filled < batch) {
    if (!w.per && !w.left && !w.cont) {
      // the window is full: more once requests land (a slot already started finishes)
      if (s->li == s->mine && (e->inflight >= e->window || (e->open == NTID && !e->free))) break;
      if (s->li == s->mine && held(st, s, E_ARG(&s->qh->ring[s->taken & (DM_QUEUE_SLOTS - 1)]))) break;
      if (s->li != s->mine) {
        // another member reads this slot: consume its entries
        Entry *x;
        do x = &s->qh->ring[s->taken++ & (DM_QUEUE_SLOTS - 1)]; while (E_MORE(x));
        s->next_off = ~0u;
        filled++;
        slots_issued(e, s, 1);
        s->ki = wrap(s->ki, s->depth);
        s->li = wrap(s->li, s->nlead);
        continue;
      }
      if (s->members > 1 && !slot_free(s, issued+filled)) break;
      PROF_T(td);
      u32 got = dense(st, s, issued + filled, batch - filled);
      PROF(11, td);
      if (got == ~0u) { err = 12; break; }
      if (got) {
        filled += got;
        slots_issued(e, s, got);
        if (s->members > 1) s->li = wrap(s->li, s->nlead);
        continue;
      }
      if ((err = entry(s, s->taken++))) break;
    }
    u32 size, l1;
    if ((err = fragment(s, &w, &size, &l1))) break;
    if (s->li == s->mine) {
      if (s->write && ((l1 ^ s->within) & 15)) l1 = phase_write(e, l1, s->within & 15, size);
      u32 requests = w.packets;
      if (requests == 1) requests += (s->within + size - 1) >> s->shift;
      reserve(st, s, requests);
      if (!emit_runs(e, s, size, w.packets, l1, size, 0, w.packets, size + w.gap, requests)) { err = 12; break; }
    }
    if (!w.per && !w.left) {
      if (s->more) {
        if ((err = entry(s, s->taken++))) break;
        w.cont = 1;
        continue;
      }
      w.cont = 0;
      filled++;
      slots_issued(e, s, 1);
      s->ki = wrap(s->ki, s->depth);
      s->li = wrap(s->li, s->nlead);
    }
  }
  close_batch(e, s);
  s->qh->issued = s->issued = issued + filled;
  s->qh->taken = s->taken;
  return err;
}

// The slots landed here that are ready for the TRISCs: a slot I lead, or one whose arrival word came.
static COLD u32 arrivals(Stream *s, u32 landed) {
  PROF_T(t0);
  u32 ready = s->done;
  for (; ready < landed; ready++, s->kd = wrap(s->kd, s->depth), s->ld = wrap(s->ld, s->nlead))
    if (s->ld != s->mine && read32(s->mstate + M_ARRIVE + 4 * s->kd) <= ready) break;
  PROF(10, t0);
  return ready;
}

// A failed CB is done; the program's later slots are dropped. A shared CB's NCRISC side stops at what has landed.
static COLD void stop(Stream *s) {
  s->n = s->done;
  if (s->members > 1) write32(s->mstate + M_TOTAL, s->pub + 1);
}

// One CB's progress after `retire`: multicasts, then the slots ready in order. Returns whether it has more to do.
static NOINLINE u32 advance(State *st, Stream *s, u32 now) {
  Engine *e = &st->e;
  fence();
  u32 was = s->done, ready;
  if (s->kind == K_MEMBER) {
    u32 landed = read32(s->mstate + M_LANDED), total = read32(s->mstate + M_TOTAL);
    if (s->share == SHARE_COL) forwards(e, s, landed);
    ready = arrivals(s, landed);
    if (ready != was) {
      s->done = ready;
      write32(s->own, ready);
      s->progress = now;
    }
    send_credits(e, s, total);
    if (total && ready == total - 1 && s->fwd >= (s->share == SHARE_COL ? ready : 0)) return 0;
    if (ready == was) {
      if (was == read32(s->mstate + M_QUEUED)) s->progress = now;   // its program hasn't queued more
      else if (now - s->progress >= STALL_CYCLES) { fail(e->niu, s->descriptor, 13); return 0; }
    }
    return 1;
  }
  if (s->done == s->n) return 0;
  ready = s->landed;
  if (s->members > 1) {
    if (s->pub != ready) {
      s->pub = ready;
      write32(s->mstate + M_LANDED, ready);   // after the slots' spans: fence above
    }
    if (s->share != SHARE_COL) forwards(e, s, ready);
  }
  if (ready == was) {
    // a queue its program hasn't fed isn't stalled
    if (was == s->qh->slots) s->progress = now;
    else if (now - s->progress >= STALL_CYCLES) { fail(e->niu, s->descriptor, 13); stop(s); return 0; }
    return 1;
  }
  s->done = ready;
  if (s->members <= 1) write32(s->own, ready);   // a shared CB's NCRISC publishes it
  s->progress = now;
  return ready != s->n;
}

// Only one tag is needed for a sole plain CB. Publish as soon as its batch lands
// (or leaves L1 for a small-grid write). The address program can do this between kicks.
INLINE u32 publish_plain(State *st, Stream *s) {
  PROF_T(t0);
  if (queued(&st->e) || read32(st->completion)) { PROF(0, t0); return 0; }
  fence();
  write32(s->own, s->issued);
  s->done = s->landed = s->issued;
  s->progress = read32(WALL_CLOCK_L);
  st->live = PLAIN_READY;
  PROF(0, t0);
  return 1;
}

// Queue consecutive whole slots as a single batch, splitting at page and CB wraps.
static NOINLINE u32 plain_batch(State *st) {
  Engine *e = &st->e;
  Stream *s = st->ss;
  Queue *q = s->qh;
  fence();
  if (st->live == PLAIN_INFLIGHT && !publish_plain(st, s)) return 1;
  u32 done = s->done, t = s->taken, size = s->slot_bytes;
  if (done == s->n || done == q->slots || done != s->issued || s->bh != s->bt) return 0;
  PROF_T(ta);
  u32 available = read32(s->peer) + s->bias - done;
  // A full small-slot CB can coalesce a page. Give a consumer already draining it a
  // bounded chance to free the rest before sending a short request to a busy DRAM bank.
  if (st->coalesce && available < s->depth && q->slots - done >= s->depth)
    for (u32 i = 0; i < 32 && available < s->depth; i++) available = read32(s->peer) + s->bias - done;
  PROF(1, ta);
  if (!available && read32(WALL_CLOCK_L) - s->progress < STALL_CYCLES) return 1;
  if (!available || available > s->depth) return 0;
  PROF_T(ti);
  Entry *x = &q->ring[t & (DM_QUEUE_SLOTS-1)];
  if (held(st, s, E_ARG(x))) return 1;
  u32 len = x->len, off = x->off;
  if ((len & 0xfffffff) != (size | 1u << 20) || (size & 63)) return 0;
  if (s->arg != E_ARG(x) && buffer(s, st->slot, E_ARG(x))) return 0;
  if (((s->lo + off) | s->cb) & 63 || size > s->page) return 0;
  if ((s->lo + off) & (size-1)) return 0;
  u32 limit = MIN(available, q->slots - done), got = 1;
  for (; got < limit; got++) {
    Entry *next = &q->ring[(t+got) & (DM_QUEUE_SLOTS-1)];
    if (next->len != len || next->off != off+got*size || off+got*size < off) break;
  }
  if (off != s->next_off && seek(s, off, got*size)) return 0;
  u32 l1 = s->cb + s->ki*size, left = got*size, room = s->page - s->within;
  u32 port = s->port_index, base = s->base + s->within;
  volatile u32 *c = s->cmd;
  if (st->deferred + got > 16) { wait_zero(OUTSTANDING(e->niu, TID0)); st->deferred = 0; }
  c[PACKET_TAG] = TID0 << 10;
  for (;;) {
    u32 part = MIN(MIN(left, room), MIN(s->end - l1, MAX_RUN));
    *s->route = e->ports[port]; *s->remote = base; *s->local = l1;
    c[AT_LEN_BE] = part;
    fire(e, c);
    if (s->write) st->deferred++;
    l1 += part;
    if (l1 == s->end) l1 = s->cb;
    left -= part; room -= part; base += part;
    if (!room) {
      if (s->banked) port += 8;
      else if (++port & 7) base -= s->page;
      if (port >= 24) port -= 24;
      room = s->page;
    }
    if (!left) break;
  }
  s->port_index = port; s->within = s->page - room; s->base = base - s->within;
  // An offset wrapping to zero restarts the buffer walk even if the entries appear contiguous.
  s->next_off = off + got*size ? off + got*size : ~0u;
  s->ki += got;
  if (s->ki >= s->depth) s->ki -= s->depth;
  q->taken = s->taken = t+got;
  q->issued = s->issued = done+got;
  st->live = PLAIN_INFLIGHT;
  PROF(2, ti);
  return 1;
}

// One round: retire, advance every CB, issue what each can. Returns the CBs with more to do.
static NOINLINE u32 step(State *st) {
  PROF_T(t0);
#ifdef DM_PROFILE
  u32 was_done = st->ss[0].done, was_issued = st->ss[0].issued;
#endif
  if (st->live >= PLAIN_READY && plain_batch(st)) {
#ifdef DM_PROFILE
    st->prof[3]++;
    st->prof[4] += was_done != st->ss[0].done || was_issued != st->ss[0].issued;
#endif
    return st->ss[0].done != st->ss[0].n;
  }
  if (st->live >= PLAIN_READY && st->deferred) { wait_zero(OUTSTANDING(st->e.niu, TID0)); st->deferred = 0; }
  u32 moved = retire(st);
  PROF(0, t0);
  PROF_T(t1);
  u32 now = read32(WALL_CLOCK_L), left = 0;
  for (u32 k = 0; k < st->ns; k++) {
#ifdef DM_PROFILE
    u32 was = st->ss[k].done + st->ss[k].fwd;
    left += advance(st, &st->ss[k], now);
    moved += st->ss[k].done + st->ss[k].fwd != was;
#else
    left += advance(st, &st->ss[k], now);
#endif
  }
  PROF(1, t1);
  PROF_T(t2);
  for (u32 k = 0; k < st->ns; k++) {
    Stream *s = &st->ss[k];
    if (s->kind != K_QUEUE || s->done == s->n) continue;
    u32 was = s->issued;
    u32 err = issue(st, k);
    moved += s->issued != was;
    if (err) { fail(st->e.niu, s->descriptor, err); stop(s); }
  }
  PROF(2, t2);
#ifdef DM_PROFILE
  st->prof[3]++;
  st->prof[4] += moved != 0;
#endif
  (void)moved;
  return left;
}

// Rounds until every CB is done (addr 0) or the u32 at addr >= value.
static NOINLINE void pump(State *st, u32 addr, u32 value) {
  for (;;) {
    if (addr) {
      fence();
      if (read32(addr) >= value) break;
    }
    if (!step(st) && !addr) break;
  }
  fence();
}

API COLD void dm_begin(const u32 *table, u32 slot) {
  State *st = STATE;
  Engine *e = &st->e;   // field by field: an initializer would call memset
  u32 role = read32(MOVER_ROLE);
  st->live = st->ns = st->nq = 0;
#ifdef DM_PROFILE
  for (u32 i = 0; i < 12; i++) if (i != 7) st->prof[i] = 0;
  st->prof[7] = cycles();
#endif
  st->slot = slot;
  st->released = 0;
  st->gate_seq = (read32(CUR_EPOCH) >> 1) - 1;
  st->gate_mask = read32(slot + SLOT_GATE);
  e->niu = role; e->fifo = e->inflight = e->cmds = 0;
  e->free = (1u << NTID) - 1; e->open = NTID;
  e->avail = AVAIL_REG(role);
  e->dbuf = 8 * (role ? WRITE_BUF : READ_BUF);
  u32 at_table = (u32)table;
  if ((at_table & 3) || at_table > L1_SIZE - DM_HDR_WORDS * 4) { fail(role, 31, 1); return; }
  u32 n = table[0] & ~DM_NO_FIFO, window = table[1];
  for (u32 i = 0; i < DRAM_BANKS * 3; i++) e->ports[i] = dram_ports[i & 7][i >> 3];
  if (n > 32 || window > 64 || n > (L1_SIZE - at_table - DM_HDR_WORDS * 4) / (DM_CB_WORDS * 4)) { fail(role, 31, 1); return; }
  e->window = window ? window : 16;
  Stream *ss = st->ss;
  u32 ns = 0, wide_read = 0, slot_window = 0;
  for (u32 i = 0; i < n; i++) {
    const u32 *d = table + DM_HDR_WORDS + i * DM_CB_WORDS;
    u32 mode = d[DM_MODE], write = mode >> 8 & 1, kind = K_QUEUE;
    if (write != role) {
      if (!role || !(mode >> 9 & 3)) continue;
      kind = K_MEMBER;   // NCRISC's side of a shared read CB
    }
    if (ns == DM_MAX_CBS) { fail(role, i, 2); return; }
    Stream *s = &ss[ns];
    s->kind = kind;
    s->descriptor = i;
    u32 err = setup(s, d, role);
    if (err) { fail(role, i, err); return; }
    if (kind == K_MEMBER) {
      if (s->members > 1) {
        s->progress = read32(WALL_CLOCK_L);
        ns++;
      }
      continue;
    }
    s->qh = QUEUE(st->nq);
    s->qh->pushed = s->qh->slots = s->qh->issued = s->qh->taken = 0;
    st->qs[st->nq++] = ns;
    s->taken = s->more = 0;
    s->kick = s->cap;
    s->next_off = ~0u;
    s->progress = read32(WALL_CLOCK_L);
    if (!window && read32(NUM_WORKERS) > 64) {
      e->window = MIN(e->window, s->cap);
      if (!role && !s->share) {
        // A private read slot of n 4 KiB pages is n requests, one per bank up to a stripe.
        slot_window = MAX(slot_window, MIN(s->slot_bytes >> 12, DRAM_BANKS));
        // A slot spanning a whole stripe starts before the address program fills the ring.
        if (s->slot_bytes >= DRAM_BANKS * 4096) {
          wide_read = 1;
          s->kick = 1;
        }
      }
    }
    ns++;
  }
  st->ns = ns;
  if (!ns) return;
  // The window counts requests across all CBs, so the shallowest CB must not set it: a depth-one side input would
  // serialize its read with the weight stream. Always admit one whole slot of the widest private read.
  e->window = MAX(e->window, slot_window);

  // the command buffers' fixed fields
  u32 self = noc_coord(e->niu);
  volatile u32 *rd = CMD_BUF(e->niu, READ_BUF), *wr = CMD_BUF(e->niu, WRITE_BUF), *mc = CMD_BUF(e->niu, MCAST_BUF),
               *at = CMD_BUF(e->niu, ATOMIC_BUF);
  idle_commands(role);
  write32(NOC_REGS(e->niu) + NOC_CLEAR_OUTSTANDING, 0xffu << TID0 | 1u << TID_MC | 1u << TID_CR);
  // Let the NoC spread stripe reads across unicast VCs. Each batch waits
  // for its transaction ID, so it needs no ordering between requests.
  rd[RET_COORD] = self; rd[CTRL] = CTRL_RESP_MARKED | (wide_read ? 0 : STATIC_VC(1));
  wr[TARG_COORD] = self; wr[CTRL] = CTRL_WRITE | CTRL_RESP_MARKED | STATIC_VC(1);
  mc[TARG_COORD] = self; mc[PACKET_TAG] = TID_MC << 10;
  mc[CTRL] = CTRL_WRITE | CTRL_BRCST_PACKET | STATIC_VC(4);
  at[PACKET_TAG] = TID_CR << 10; at[CTRL] = 1 | STATIC_VC(1); at[AT_LEN_BE] = 1 << 12 | 31 << 2;
  for (u32 b = 0; b < 4; b++) {
    volatile u32 *c = CMD_BUF(e->niu, b);
    c[TARG_MID] = c[RET_MID] = c[AT_LEN_BE_1] = c[BRCST_EXCLUDE] = 0;
  }
  at[AT_DATA] = 1;
  fence();
  if (!(table[0] & DM_NO_FIFO)) {
    fifo_mode(role, 1);
    if (read32(AVAIL_REG(e->niu)) == FIFO_EMPTY) {
      e->fifo = 1;
      e->control_room = 16;
    } else {   // stale entries (see the ISA doc): never touch CMD_CTRL with the FIFO on
      fifo_mode(role, 0);
      write32(DM_ERR, read32(DM_ERR) | 1u << (30 + role));
    }
  }
  st->deferred = 0;
  u32 large_grid = read32(NUM_WORKERS) > 64;
  st->coalesce = large_grid && !ss[0].write && ss[0].slot_bytes < 4096;
  st->completion = ss[0].write && !large_grid ? OUTGOING(role, TID0) : OUTSTANDING(role, TID0);
  st->live = ns == 1 && e->fifo && !window && ss[0].kind == K_QUEUE && ss[0].members == 1 &&
             (!large_grid || !ss[0].write || ss[0].depth * ss[0].slot_bytes < 4096) &&
             ss[0].depth <= 4 && ss[0].slot_bytes <= 4096 && !(ss[0].slot_bytes & (ss[0].slot_bytes-1)) ?
             PLAIN_READY : ENGINE_GENERAL;
  if (st->live == PLAIN_READY) ss[0].kick = ss[0].cap = ss[0].depth;
}

// The next entry of queue j's slot (fw/mover.h dm_slot / dm_part). Once a batch is pending, or the queue is full, the
// engine runs a round; a full queue runs rounds until half of it is issued. With requests still in flight the program
// then queues another batch before the engine looks again: its address math overlaps the NoC.
API void dm_slot(u32 j, u32 arg, u32 off, u32 bytes, u32 runs, u32 stride) {
  State *st = STATE;
  if (!st->live || j >= st->nq) return;
  Stream *s = &st->ss[st->qs[j]];
  Queue *qh = s->qh;
  if (st->live == PLAIN_INFLIGHT) publish_plain(st, s);
  Entry *x = &qh->ring[qh->pushed & (DM_QUEUE_SLOTS - 1)];
  x->off = off; x->stride = stride; x->len = bytes | runs << 20 | arg << 28;
  qh->pushed++;
  if (!(bytes & DM_MORE)) {
    qh->slots++;
    if (s->members > 1) write32(s->mstate + M_QUEUED, qh->slots);
  }
#ifdef DM_PROFILE
  st->prof[6]++;
#endif
  if (qh->slots - s->issued < s->kick && qh->pushed - s->taken < DM_QUEUE_SLOTS) return;
  PROF_T(t0);
  step(st);
  while (s->done != s->n && qh->pushed - s->taken > DM_QUEUE_SLOTS / 2) step(st);
  s->kick = s->cap + ((st->live == PLAIN_INFLIGHT || st->e.free != (1u << NTID) - 1) ? qh->slots - s->issued : 0);
  PROF(5, t0);
}

API void dm_wait(u32 addr, u32 value) {
  PROF_T(t0);
  if (STATE->live) pump(STATE, addr, value);
  else WAIT_FAST(read32(addr) >= value);
  PROF(5, t0);
}

// BRISC, once the read queues have drained and released NoC0. Every rank sends its packed partial to the same offset on
// every peer (including itself). Ack the payloads before publishing arrivals: the writes and atomics can take different VCs.
API COLD void dm_exchange(u32 src, u32 dst, u32 stride, u32 ranks, u32 arrivals) {
  u32 id = read32(CORE_ID), rank = id % ranks, gy = read32(GRID_Y);
  // A peer's preceding kernel might still own the receive storage during launch overlap.
  u32 prev = (read32(CUR_EPOCH) >> 1) - 1;
  WAIT_FAST((int)(read32(DONE_SEQ) - prev) >= 0);
  volatile u32 *c = CMD_BUF(0, WRITE_BUF);
  noc_wait_idle(c);
  c[TARG_LO] = src; c[TARG_MID] = 0; c[TARG_COORD] = read32(CORE_NOC);
  c[RET_LO] = dst + rank * stride; c[RET_MID] = 0;
  c[PACKET_TAG] = TID0 << 10;
  c[CTRL] = CTRL_WRITE | CTRL_RESP_MARKED | STATIC_VC(1);
  c[AT_LEN_BE] = stride; c[AT_LEN_BE_1] = 0; c[AT_DATA] = 0; c[BRCST_EXCLUDE] = 0;
  for (u32 pass = 0; pass < 2; pass++) {
    for (u32 peer = id - rank; peer < id - rank + ranks; peer++) {
      u32 coord = ((peer % gy + 2) << 6) | noc_x(peer / gy);
      if (pass) noc_atomic_inc(0, arrivals, coord);
      else { noc_wait_idle(c); c[RET_COORD] = coord; noc_send(c); }
    }
    noc_wait_idle(c);
    wait_zero(OUTSTANDING(0, TID0));
  }
  WAIT_FAST(read32(arrivals) == ranks);
}

API COLD void dm_end(void) {
  State *st = STATE;
  if (!st->live) return;
  Engine *e = &st->e;
  u32 role = e->niu;
  for (u32 k = 0; k < st->ns; k++) {
    Stream *s = &st->ss[k];
    if (s->kind != K_QUEUE) continue;
    if (s->n != s->done) s->n = s->qh->slots;   // a trailing unfinished slot is dropped
    if (s->members > 1) write32(s->mstate + M_TOTAL, s->n + 1);
  }
  PROF_T(t0);
  pump(st, 0, 0);
  PROF(5, t0);
#ifdef DM_PROFILE
  st->prof[7] = cycles() - st->prof[7];
  for (u32 i = 0; i < 12; i++) write32(DM_PROF + 64 * role + 4 * i, st->prof[i]);
#endif
  // every request out and acknowledged; then hand the NIU back with the FIFO off
  if (e->fifo) { fence(); while (read32(AVAIL_REG(e->niu)) != FIFO_EMPTY) {} }
  else idle_commands(role);
  for (u32 t = 0; t < NTID; t++) wait_zero(OUTSTANDING(e->niu, TID0 + t));
  wait_zero(OUTGOING(e->niu, TID_MC));
  wait_zero(OUTGOING(e->niu, TID_CR));
  if (e->fifo) {
    if (read32(OVFL_REG(e->niu))) { fail(role, 30, 8); write32(DBG_RESET_REG(e->niu), 1u << 4); }
    fifo_mode(role, 0);
  }
  st->live = 0;
}
