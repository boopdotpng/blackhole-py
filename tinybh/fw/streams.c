// Stream engine: BRISC (engine 0, NoC0) and NCRISC (engine 1, NoC1) keep circular buffers filled from DRAM and drained to
// DRAM. A kernel's BRISC / NCRISC program says *what* to move; the engine alone drives the NoC (request merging, page
// splits, the NIU FIFO, DRAM port rotation, multicast). By default reads run on BRISC and writes on NCRISC; S_OTHER swaps
// a stream's engine.
//
// The kernel API (KAPI_* in hw.h, jumps at fixed addresses, standard calling convention):
//   KAPI_BEGIN(table, slot, role)   start the engine on the table's streams of this role; returns at once
//   eng_fetch(j, arg, off, bytes, runs, stride)  (fw/kapi.h; KAPI_FETCH is the same as a call)
//                                   queue the next slot of queue j (the j-th S_QUEUE stream of this role): `runs` runs of
//                                   `bytes` at buffer `arg` offsets off + r * stride, packed back to back in the slot (a
//                                   write stream sends the slot to them). The program stores the entry into the queue's
//                                   ring in private RAM (ENGINE_RING, layout in hw.h) and calls KAPI_KICK(j) only once
//                                   `kick` slots are pending or the ring is full. An entry with Q_MORE continues its slot
//                                   (N-D boxes, a slot from several buffers)
//   KAPI_KICK(j)                    issue what's pending and return with it on the wire (the program's address math
//                                   overlaps the NoC); publish an earlier batch once it has landed; a full ring runs the
//                                   engine (every stream) until half of it is issued
//   KAPI_WAIT(addr, value)          run the engine until the u32 at addr >= value (an index CB's full count, a flag)
//   KAPI_END()                      close every queue, run until every stream is done and acknowledged, release the NIU
//   KAPI_STREAMS(table, slot, role) KAPI_BEGIN + KAPI_END: a table-only kernel's whole program (tinybh/streams.py stub)
// A queue stream's slots are whatever its program computes (gathers, pads, cat regions, indexes loaded from L1); a walk
// stream's slots follow the table's affine walk. Both are issued by the same round-robin loop, so a stalled CB never
// holds up another, and merge, split and multicast the same way. Engine state lives in the RISC's private RAM
// (ENGINE_STATE), so the number of streams is a software limit (STREAMS_PER_ENGINE), not a hardware one.
//
// Table (u32 words): STREAMS_HDR_WORDS of header {flags, n_streams, 0, 0} then n_streams descriptors of STREAM_WORDS
// words (S_* in hw.h). S_SINK consumes write slots without issuing DRAM requests. A stream moves `total` slots of its CB, each slot `per_slot` chunks of `chunk` bytes. Chunk g is
// at buffer byte offset off + min(CORE_X * xstride, xmax) + min(CORE_Y * ystride, ymax) + sum_k idx_k(g) * stride_k (a max of 0:
// no clamp), idx the mixed-radix
// digits of g over count[0..3] (innermost first). With cores > 1 the slots are dealt in contiguous runs (core c = CORE_ID:
// start c*q + min(c, r), length q + (c < r), q = total / cores, r = total % cores); otherwise every core walks all of
// them. Within a slot, chunks whose buffer addresses follow each other merge into one request, split at DRAM pages.
//
// Slot data: slot i is at cb + (i % depth) * slot_bytes. A read lands at its buffer address's 64-byte phase, so slot i's
// data starts at + ((buffer offset of its first chunk) & 63): zero for 64-byte multiples (fp32 / bf16 tiles, 32x32
// bfp8 / bfp4 tiles), 16 / 32 / 48 for a lone 16x16 bfp8 (272 B) or bfp4 (144 B) face, which the unpacker addresses in
// 16-byte units. slot_bytes must leave room for the phase.
//
// CB protocol (the TRISCs' channels): the word at `counter` is the count of full slots, at counter + 32 the count of
// freed slots, both absolute. A read stream waits for i - freed < depth, fills slot i and stores full = i + 1; a write
// stream waits for full > i, sends slot i and stores freed = i + 1 once its bytes have left L1. The engine returns once
// every write is acknowledged.
//
// Multicast (read streams, S_MCAST = members | axis << 8): the first `members` cores along the launch grid's x (axis 0:
// the cores of my grid row) or y (axis 1: of my column) share the stream (255: all of them, the last column being two
// short; S_MGROUP: consecutive groups of `members` along the row / column, each its own multicast); member m (CORE_X or CORE_Y) leads the slots i
// with i % members == m: it reads them from DRAM into its slot, multicasts the slot to the same address on the others,
// then multicasts the arrival word (i + 1) on the same route and VC, so it lands after the data. A member's full count
// follows the arrival words in order. Before refilling slot index i % depth for slot i (i >= depth), its leader waits
// for members - 1 credits: every other member sends one (a NoC atomic) when its TRISCs free slot i - depth. State at
// S_MSTATE, 256 B of the zeroed control region: arrival words +4k, the leader's arrival source words +64 + 4k, credits
// +128 + 16k (k = i % depth).
//
// Requests go through the NIU request FIFO: enabled on entry when CMD_BUF_AVAIL then reads 0x10101010 (no stale
// entries), disabled on return; otherwise (or STREAMS_NO_FIFO) the poll-per-request path. Data requests share TID0.
// Reserve at most 16 reads and writes combined. Each round checks FIFO departure before its transaction counter,
// then publishes every CB's completed prefix. Small-grid write-only rounds may publish on departure and carry
// unacknowledged reservations forward. Acknowledgements are drained before the window overflows and on return.
// At most six stream descriptors per engine, each of depth 1..4.
// Multicast sends are posted; the leader also waits for the multicast data and arrival word to leave L1 before reuse.
//
// ENGINE_ERR bits 24..25 identify engine + 1, bits 16..23 the table descriptor, bits 0..15 the error:
// 1 bad table header/extent, 2 over six streams per engine, 3 mismatched address phase, 4 unsupported interleave,
// 5 invalid DRAM address, 6 invalid geometry/flags, 7 reserved (legacy tid-budget error), 8 FIFO overflow, 9 read phase exceeds slot,
// 10 invalid multicast state/mode, 11 invalid multicast group, 12 invalid CB count, 13 no slot progress for 2^30
// wall-clock ticks. Bits 30/31 report stale FIFO fallback on the respective engine. The host clears this word.
// Normal hardware completion is required to drain issued traffic on return. Every active external TRISC must
// implement its side of the CB protocol; the engine cannot cancel a separate TRISC that is waiting in kernel code.
#include "noc.h"

#define AVAIL_REG(niu) (NOC_REGS(niu) + 0x64)
#define OVFL_REG(niu) (NOC_REGS(niu) + 0x68)
#define CFG0_REG(niu) (NOC_REGS(niu) + 0x100)
#define DBG_RESET_REG(niu) (NOC_REGS(niu) + 0x174)
#define FIFO_EMPTY 0x10101010u
#define TID_MC 2u    // multicast payloads and arrival words
#define TID_CR 3u    // credits
#define TID0 4u
#define MAX_DEPTH STREAM_MAX_DEPTH
#define STALL_CYCLES (1u << 30)
#define MAX_RUN NOC_MAX_BURST
#define NOINLINE __attribute__((noinline))
#define COLD __attribute__((noinline, minsize))
// Entry points reached only from worker.c's jump table; a kernel that links the engine itself (test/stream_fifo_fixture.c)
// defines STREAMS_RUN_ONLY and keeps just streams_run
// (and no queue streams, which it doesn't have room for)
#ifdef STREAMS_RUN_ONLY
#define KAPI
#define QUEUES 0
#else
#define KAPI __attribute__((used))
#define QUEUES 1
#endif
#define QUEUED(s) (QUEUES && (s)->queue)

typedef struct { u32 off, stride, len; } Entry;   // one queued box; len = bytes | runs << 20 | more << 27 | arg << 28
typedef struct { u32 pushed, slots, issued, taken, kick, pad[3]; Entry ring[QUEUE_SLOTS]; } Queue;   // ENGINE_RING, hw.h
#define E_BYTES(x) ((x)->len & 0xfffff)
#define E_RUNS(x) ((x)->len >> 20 & 127)
#define E_MORE(x) ((x)->len & Q_MORE)
#define E_ARG(x) ((x)->len >> 28)

typedef struct {
  u32 descriptor, progress;
  u32 queue, arg, next_off;    // queue streams: the buffer argument in lo / hi, the offset after the last dense run
  u32 taken, more;             // entries consumed; the current entry continues its slot
  Queue *qh;
  u32 lo, hi;                  // buffer base (u64 kernel argument)
  u32 shift, bank, banked;     // interleaved DRAM, page 1 << shift; or one bank's DRAM
  u32 write, depth, cnt, n, issued, done, rot, cap;
  u32 idx[4], addr;            // odometer: digits and buffer offset of the next chunk
  u32 count[4], pitch, carry[4], chunk, per, cb, slot_bytes, sink;   // the descriptor's hot fields (L1 reads are slow after a fence)
  u32 members, me, axis, self, rect, mstate, credited, mbase;   // multicast (mbase: the group's first index on the axis)
  u32 ki, kd, kc, li, ld, lc;  // issued / done / credited % depth, issued / done / (credited + depth) % members: no divides
                               // in the loop (a remu is tens of cycles)
  u32 sequential, row_end, page, port_index, base, within, next_l1, end, bytes;
  u32 peer, own, bias, phase_mask, unsplit;
  volatile u32 *cmd, *remote, *local, *route;
  u32 phase[MAX_DEPTH], len[MAX_DEPTH];   // leader read phase and bytes per multicast ring slot
} Stream;

typedef struct {
  u32 niu, fifo, requests, window, release_on_departure, deferred, completion, avail;
  u32 control_room;            // combined multicast/atomic reservations since both FIFOs were empty
  unsigned short ports[DRAM_BANKS * 3];
} Engine;

typedef struct {
  Engine e;
  u32 live, ns, slot;
  u8 map[32];                  // table index -> stream index (255: not on this engine)
  u8 qmap[QUEUES_PER_ENGINE];  // queue -> stream index
  Stream ss[STREAMS_PER_ENGINE];
} State;
#define STATE ((State *)ENGINE_STATE)
_Static_assert(sizeof(State) <= ENGINE_STATE_END - ENGINE_STATE, "engine state exceeds its private RAM");
_Static_assert(sizeof(Queue) == QUEUE_BYTES, "Queue layout (hw.h QUEUE_BYTES)");
_Static_assert(QUEUES_PER_ENGINE * QUEUE_BYTES <= RETURN_PC - ENGINE_RING, "fetch queues overlap RETURN_PC");
#define QUEUE(j) ((Queue *)(ENGINE_RING + (j) * QUEUE_BYTES))
_Static_assert(!(QUEUE_SLOTS & (QUEUE_SLOTS - 1)), "QUEUE_SLOTS is a power of two");

// clang turns zeroing loops into memset calls; there is no libc
void *memset(void *d, int c, unsigned n) {
  for (volatile u8 *p = d; n; n--) *p++ = (u8)c;
  return d;
}

INLINE u32 mod3(u32 x) { return x - 3 * (u32)(((unsigned long long)x * 0xAAAAAAABull) >> 33); }
static COLD u32 wrap(u32 x, u32 n) { return ++x == n ? 0 : x; }

static COLD void fail(u32 role, u32 s, u32 code) {
  u32 previous = read32(ENGINE_ERR);
  if (code != 13 || !(previous & 0xffff))
    write32(ENGINE_ERR, (previous & 0xc0000000u) | (role + 1) << 24 | s << 16 | code);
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

// The NIU counts only dequeued requests, and its per-tid count is eight bits.
static NOINLINE void drain_data(Engine *e) {
  if (!e->requests) return;
  fence();
  if (e->fifo) { while (read32(e->avail) != FIFO_EMPTY) {} }
  // Poll-mode issue waits for departure after every command.
  wait_zero(e->completion);
  if (e->release_on_departure) e->deferred += e->requests;
  e->requests = 0;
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

static COLD void step(Stream *s) {
  u32 k = 0;
  while (s->count[k] && ++s->idx[k] == s->count[k]) s->idx[k++] = 0;
  s->addr += s->carry[k];
}

// Multicast `len` bytes at `src` to the same address on the stream's other members (posted, TID_MC).
static COLD void mcast(Engine *e, Stream *s, u32 src, u32 dst, u32 len) {
  while (len) {
    u32 n = MIN(len, MAX_RUN);
    volatile u32 *c = cmd(e, MCAST_BUF);
    c[TARG_LO] = src; c[RET_LO] = dst; c[RET_COORD] = s->rect; c[AT_LEN_BE] = n;
    fire(e, c);
    src += n; dst += n; len -= n;
  }
}

// Slot `i` has landed (read) or left L1 (write). A multicast leader then forwards it.
static void forward(Engine *e, Stream *s, u32 i) {
  u32 k = s->kd;
  u32 at = s->cb + k * s->slot_bytes + s->phase[k], src = s->mstate + 64 + 4 * k;
  mcast(e, s, at, at, s->len[k]);
  write32(src, i + 1);
  fence();   // the arrival word in L1 before the NoC reads it
  mcast(e, s, src, s->mstate + 4 * k, 4);
  // The TRISC may reuse L1 as soon as full is published.
  if (e->fifo) {
    fence();
    while ((read32(AVAIL_REG(e->niu)) & 255) != 16) {}
  } else noc_wait_idle(CMD_BUF(e->niu, MCAST_BUF));
  wait_zero(OUTGOING(e->niu, TID_MC));
}

// Slot `i` may be (re)filled: the TRISCs freed it here and, for a multicast leader, on every other member.
INLINE u32 slot_free(Stream *s, u32 i) {
  if (i >= s->depth && s->li == s->me) {
    u32 cr = s->mstate + 128 + 16 * s->ki, have = read32(cr);
    if (have < s->members - 1) return 0;
    write32(cr, have - (s->members - 1));   // no later credit for this word can arrive before slot i is filled
  }
  return 1;
}

// Credits for the slots the TRISCs freed here since last time, to the leaders that will refill them.
INLINE u32 member_coord(Stream *s, u32 m) {
  m += s->mbase;
  return s->self | (s->axis ? (m + 2) << 6 : noc_x(m));
}

static COLD void send_credits(Engine *e, Stream *s) {
  u32 freed = read32(s->cnt + 32);
  freed = MIN(s->done, freed);
  for (; s->credited < freed; s->credited++, s->kc = wrap(s->kc, s->depth), s->lc = wrap(s->lc, s->members)) {
    u32 lead = s->lc;
    if (s->n - s->credited <= s->depth || lead == s->me) continue;
    volatile u32 *c = cmd(e, ATOMIC_BUF);
    c[TARG_LO] = s->mstate + 128 + 16 * s->kc; c[TARG_COORD] = member_coord(s, lead);
    fire(e, c);
  }
}

// A finite inner dimension gives a contiguous span up to its next carry.
static COLD void begin_row(Stream *s, u32 issued) {
  u32 n = s->n - issued, bytes = s->bytes, lo = s->lo + s->addr;
  if (s->count[0]) n = MIN(n, s->count[0] - s->idx[0]);
  // The least significant set bit of bytes fixes the low bits of every phase.
  u32 phase = (lo | bytes | -bytes) & 63;
  if ((s->write ? (bytes | lo) & 15 : phase > s->slot_bytes - bytes) ||
      n > ~s->addr / bytes || seek(s, s->addr, n*bytes)) {
    s->row_end = s->n;
    s->ki = issued % s->depth;
    s->sequential = 0;  // validate each run at its actual address
    return;
  }
  s->unsplit = !(bytes & (bytes-1)) && !(lo & (bytes-1));
  s->row_end = issued + n;
  if (s->row_end < s->n) {
    s->idx[0] += n-1;
    s->addr += (n-1)*bytes;
    step(s);
  }
}

// The DRAM buffer in kernel argument `arg`.
static COLD u32 buffer(Stream *s, u32 slot, u32 arg) {
  const u32 *ext = (const u32 *)(slot + SLOT_ARGS + 8 * arg);
  s->lo = ext[0]; s->hi = ext[1]; s->arg = arg;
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
  } else return 5;   // host memory and L1: not a stream source yet
  s->page = 1u << s->shift;
  return 0;
}

// The next queued slot of a queue stream becomes its walk: `runs` chunks of `bytes`, `stride` apart.
static COLD u32 entry(Stream *s, u32 i) {
  Entry *x = &s->qh->ring[i & (QUEUE_SLOTS - 1)];
  s->next_off = ~0u;   // the general path moves the DRAM cursor
  s->more = E_MORE(x);
  u32 arg = E_ARG(x), runs = E_RUNS(x), bytes = E_BYTES(x);
  if (arg != s->arg) {
    u32 err = buffer(s, STATE->slot, arg);
    if (err) return err;
  }
  if (!bytes || !runs || bytes > s->slot_bytes || runs > s->slot_bytes / bytes) return 6;
  s->addr = x->off; s->chunk = bytes; s->per = runs; s->bytes = runs * bytes;
  s->pitch = s->carry[0] = x->stride; s->idx[0] = 0;
  return 0;
}

static COLD u32 setup(Stream *s, const u32 *d, u32 slot, u32 niu) {
  s->write = d[S_FLAGS] & 1;
  s->queue = d[S_FLAGS] & S_QUEUE;
  s->arg = 255;
  if (!QUEUED(s)) {
    u32 err = buffer(s, slot, d[S_FLAGS] >> 8 & 15);
    if (err) return err;
  }
  if ((d[S_FLAGS] & ~0xf0fu) || ((d[S_FLAGS] & S_SINK) && (!s->write || QUEUED(s))) || (d[S_MCAST] & ~0x3ffu)) return 6;
  s->depth = d[S_DEPTH]; s->cnt = d[S_COUNTER];
  s->chunk = d[S_CHUNK]; s->per = d[S_PER_SLOT]; s->cb = d[S_CB]; s->slot_bytes = d[S_SLOT_BYTES];
  s->sink = d[S_FLAGS] & S_SINK;
  if (QUEUED(s)) s->chunk = s->slot_bytes, s->per = 1;   // entries set them per slot
  if (!s->depth || s->depth > MAX_DEPTH || !s->chunk || !s->per) return 6;
  if (s->cb < CTRL_BASE || s->cb >= L1_SIZE || s->slot_bytes > (L1_SIZE - s->cb) / s->depth ||
      s->per > s->slot_bytes / s->chunk || (s->cnt & 3) || s->cnt < CTRL_BASE || s->cnt > L1_SIZE - 36) return 6;
  u32 end = s->cb + s->slot_bytes * s->depth;
  if (s->cb < s->cnt + 36 && s->cnt < end) return 6;

  u32 cx = read32(CORE_X), cy = read32(CORE_Y);
  u32 core = read32(CORE_ID);
  s->rot = core + (core >> 3);
  s->members = d[S_MCAST] & 255;
  s->axis = d[S_MCAST] >> 8 & 1;
  // The workers of my row / column (the grid's last column may be short); 255: all of them; S_MGROUP: consecutive groups
  // of `members` along it (the last one may be shorter), each its own multicast
  u32 gx = read32(GRID_X), gy = read32(GRID_Y), last = read32(NUM_WORKERS) - (gx - 1) * gy;
  u32 line = s->axis ? (cx == gx - 1 ? last : gy) : (cy < last ? gx : gx - 1), pos = s->axis ? cy : cx;
  s->mbase = 0;
  if (s->members == 255) s->members = line;
  if ((d[S_MCAST] & S_MGROUP) && s->members) {
    s->mbase = pos - pos % s->members;
    s->members = MIN(s->members, line - s->mbase);
  }
  if (s->members > 1) {
    if (s->write || (d[S_CORES] > 1 && !QUEUED(s))) return 10;
    s->self = read32(CORE_NOC) & (s->axis ? 63 : 0xfc0);
    s->me = pos - s->mbase;
    if (s->members > read32(s->axis ? GRID_Y : GRID_X) || s->me >= s->members) return 11;
    s->mstate = d[S_MSTATE];
    if ((s->mstate & 15) || s->mstate < CTRL_BASE || s->mstate > CTRL_BASE + CTRL_MAX - 256) return 10;
    if ((s->mstate < end && s->cb < s->mstate + 256) ||
        (s->mstate < s->cnt + 36 && s->cnt < s->mstate + 256)) return 10;
    u32 top = s->mbase + s->members - 1;
    if ((s->axis ? cx * gy + top : top * gy + cy) >= read32(NUM_WORKERS)) return 11;
    u32 lo = member_coord(s, 0), hi = member_coord(s, s->members - 1);
    s->rect = niu ? hi << 12 | lo : lo << 12 | hi;   // NoC1 multicasts from the far corner
  }
  u32 total = d[S_TOTAL], cores = d[S_CORES], start = 0, n = total;
  s->cap = MIN(s->depth, cores > 64 && s->chunk * s->per < 4096 ? (s->chunk * s->per >= 1024 ? 3 : 4) : 8);
  if (QUEUED(s)) n = ~0u;   // open until KAPI_END
  else if (cores > 1) {
    u32 q = total / cores, r = total % cores;
    start = core * q + MIN(core, r);
    n = core < cores ? q + (core < r) : 0;
  }
  s->unsplit = s->within = s->base = s->port_index = 0;
  s->n = n; s->issued = s->done = s->credited = 0;
  s->ki = s->kd = s->kc = s->li = s->ld = 0;
  if (s->members <= 1) s->members = 1, s->me = 0;
  s->lc = s->depth % s->members;
  u32 g = QUEUED(s) ? 0 : start * d[S_PER_SLOT];
  // A core's offset along each grid axis, clamped (S_XMAX / S_YMAX, 0: none): the last cores' windows shift back to end at the
  // buffer's end when the grid doesn't divide it (they recompute and rewrite a few of their neighbours' tiles, the same bytes)
  u32 xo = cx * d[S_XSTRIDE], yo = cy * d[S_YSTRIDE];
  if (d[S_XMAX] && xo > d[S_XMAX]) xo = d[S_XMAX];
  if (d[S_YMAX] && yo > d[S_YMAX]) yo = d[S_YMAX];
  s->addr = d[S_OFF] + xo + yo;
  // Decode the starting digit of each dimension, omitting singleton axes.
  u32 dims = 0, rewind = 0;
  for (u32 k = 0; k < 4; k++) {
    u32 count = k == 3 ? 0 : d[S_COUNT + k], stride = d[S_STRIDE + k];
    if (QUEUED(s)) count = stride = 0;   // one unbounded loop whose stride each entry sets
    if (count == 1) continue;
    u32 digit = count ? g % count : g;
    if (count) g /= count;
    s->addr += digit * stride;
    if (!dims) {
      // An aligned group of contiguous chunks can be walked in whole slots.
      if (stride == s->chunk && count % s->per == 0) {
        count /= s->per; digit /= s->per;
        s->chunk *= s->per; stride = s->chunk;
        s->per = 1;
      }
      s->pitch = stride;
    }
    s->idx[dims] = digit; s->count[dims] = count; s->carry[dims++] = stride - rewind;
    if (!count) break;
    rewind += (count - 1) * stride;
  }
  s->bytes = s->chunk * s->per;
  s->peer = s->cnt + (s->write ? 0 : 32);
  s->own = s->cnt + (s->write ? 32 : 0);
  s->bias = s->write ? 0 : s->depth;
  s->phase_mask = s->write ? 0 : 63;
  s->next_l1 = s->cb;
  s->end = end;
  s->cmd = CMD_BUF(niu, s->write ? WRITE_BUF : READ_BUF);
  s->local = s->cmd + (s->write ? TARG_LO : RET_LO);
  s->remote = s->cmd + (s->write ? RET_LO : TARG_LO);
  s->route = s->cmd + (s->write ? RET_COORD : TARG_COORD);
  s->sequential = !QUEUED(s) && s->per == 1 && s->pitch == s->bytes && s->members == 1 && !s->sink &&
                  !(63 & (s->cb | s->slot_bytes)) && s->bytes <= s->page;
  s->row_end = n;
  if (n && s->sequential) begin_row(s, 0);
  return 0;
}

INLINE void reserve(Engine *e, u32 requests) {
  if (requests + e->requests > e->window) drain_data(e);
  // An all-write engine can publish on departure. Retire old acknowledgements
  // before accepting a reservation that would put more than 16 on the wire.
  if (e->deferred + e->requests + requests > 16) {
    wait_zero(OUTSTANDING(e->niu, TID0));
    e->deferred = 0;
  }
  e->requests += requests;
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
  e->requests -= reserved-actual;
  s->within = within; s->base = base; s->port_index = port;
  s->next_l1 = l1;
  return slots;
}

// Queue fast path: consecutive entries that are each one run, start at a 64-byte boundary (16 for writes) and follow each
// other in the same buffer go out like a walk stream's dense row: merged across slots into requests, split only at pages.
// Returns the slots issued (0: the entry needs the general path, which also reports its errors; ~0: error 12).
static u32 dense(Engine *e, Stream *s, u32 issued, u32 batch) {
  u32 t = s->taken;
  Entry *x = &s->qh->ring[t & (QUEUE_SLOTS - 1)];
  u32 runs = E_RUNS(x), arg = E_ARG(x), off = x->off, len = E_BYTES(x) * runs, mask = s->write ? 15 : 63;
  if (s->members > 1 || E_MORE(x) || (runs != 1 && x->stride != E_BYTES(x)) || !len || len > s->slot_bytes) return 0;
  if (arg != s->arg && buffer(s, STATE->slot, arg)) return 0;
  if (((s->lo + off) & mask) || len > s->page) return 0;
  // Plan over every queued entry up to the cap, not just the free slots: emit_runs extends the batch as the TRISCs free
  // slots, as for a walk stream's row.
  u32 m = 1, limit = MIN(s->cap, s->qh->slots - issued);
  if (!(len & mask))
    for (; m < limit; m++) {
      Entry *y = &s->qh->ring[(t + m) & (QUEUE_SLOTS - 1)];
      u32 r = E_RUNS(y);
      if (E_ARG(y) != arg || E_MORE(y) || (r != 1 && y->stride != E_BYTES(y)) || E_BYTES(y) * r != len || y->off != off + m * len) break;
    }
  // A run that starts where the last one ended continues its DRAM cursor (emit_runs advanced it); else seek.
  if (off != s->next_off && seek(s, off, m * len)) return 0;
  u32 requests = m + ((s->within + m * len - 1) >> s->shift);
  reserve(e, requests);
  s->issued = issued;   // emit_runs counts free slots from it
  u32 got = emit_runs(e, s, len, MIN(m, batch), s->cb + s->ki * s->slot_bytes, s->slot_bytes, mask & s->phase_mask, m, len, requests);
  if (!got) return ~0u;   // the CB's counts are inconsistent (error 12)
  s->next_off = off + got * len;
  s->taken = t + got;
  s->ki += got;
  if (s->ki >= s->depth) s->ki -= s->depth;
  return got;
}

typedef struct {
  u32 per, left, at, packets, gap;  // chunks still to plan, bytes left in this run, L1 cursor
  u32 cont, start;                  // the entry continues the slot; where the slot's data starts
} Walk;

static COLD u32 fragment(Stream *s, Walk *w, u32 *size, u32 *at) {
  if (!w->per && !w->left) {
    u32 base = s->cb + s->ki*s->slot_bytes;
    if (!w->cont) {
      u32 phase = (s->lo + s->addr) & s->phase_mask;
      if (s->members > 1) s->phase[s->ki] = phase;
      w->start = w->at = base + phase;
    }
    if (w->at + s->bytes > base + s->slot_bytes) return 9;
    if (s->members > 1) s->len[s->ki] = w->at + s->bytes - w->start;
    w->per = s->per;
  }
  w->packets = 1;
  w->gap = 0;
  if (!w->left) {
    u32 off = s->addr, pitch = s->pitch, skip = s->li != s->me || s->sink;
    do {
      u32 available = w->per, take = 1;
      if (s->count[0]) available = MIN(available, s->count[0] - s->idx[0]);
      if (pitch == s->chunk) take = available;
      else if (!w->left && available > 1 && !skip && !((pitch - s->chunk) & (s->write ? 15 : 63))) {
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
      s->idx[0] += take - 1;
      s->addr += (take - 1) * pitch;
      step(s);
      w->per -= take;
      w->left += take * s->chunk;
    } while (w->per && w->packets == 1 && s->addr == off + w->left);
    if (!skip) {
      if (((s->lo + off) ^ w->at) & (s->write ? 15 : 63)) return 3;
      u32 err = seek(s, off, w->packets > 1 ? s->chunk : w->left);
      if (err) return err;
    }
  }
  *size = w->packets > 1 ? s->chunk : MIN(w->left, 15 * s->page);
  *at = w->at;
  u32 consumed = *size * w->packets;
  w->at += consumed;
  w->left -= consumed;
  return 0;
}

// `queue` is a constant: walk streams get their own copy, free of the queue checks.
INLINE u32 issue_as(Engine *e, Stream *s, const u32 queue) {
  u32 issued = s->issued, depth = s->depth;
  if (issued == s->row_end && issued < s->n) begin_row(s, issued);
  u32 limit = MIN(s->cap, s->row_end - issued);
  u32 available = read32(s->peer) + s->bias - issued;
  if (available > depth) return 12;
  u32 batch = MIN(limit, available), filled = 0;
  if (queue) batch = MIN(batch, s->qh->slots - issued);
  if (s->members > 1) {
    if (read32(s->peer) > s->done) return 12;
    send_credits(e, s);
  }
  Walk w;
  w.per = w.left = w.cont = 0;
  while (filled < batch) {
    u32 slots = batch - filled, span = limit, size = s->bytes, pitch = size, l1 = s->next_l1;
    u32 stride = s->slot_bytes, mask = s->phase_mask, unsplit = s->unsplit;
    if (!s->sequential) {
      if (!w.per && !w.left && !w.cont) {   // a new slot
        if (s->members > 1 && !slot_free(s, issued+filled)) break;
        if (queue) {
          u32 got = dense(e, s, issued + filled, batch - filled);
          if (got == ~0u) return 12;
          if (got) { filled += got; continue; }
          u32 err = entry(s, s->taken++);
          if (err) return err;
        }
      }
      u32 err = fragment(s, &w, &size, &l1);
      if (err) return err;
      if (s->li != s->me || s->sink) goto advance;
      span = slots = w.packets;
      pitch = size + w.gap;
      stride = size;
      mask = 0;
      unsplit = slots > 1;
    }
    u32 requests = span;
    if (!unsplit) requests += (s->within + size*span - 1) >> s->shift;
    reserve(e, requests);
    slots = emit_runs(e, s, size, slots, l1, stride, mask, span, pitch, requests);
    if (!slots) return 12;
    if (s->sequential) { filled = slots; break; }
advance:
    if (!w.per && !w.left) {
      if (queue && s->more) {   // the slot continues with the next entry's boxes
        u32 err = entry(s, s->taken++);
        if (err) return err;
        w.cont = 1;
        continue;
      }
      w.cont = 0;
      filled++;
      s->ki = wrap(s->ki, depth);
      s->li = wrap(s->li, s->members);
    }
  }
  s->issued = issued + filled;
  if (queue) s->qh->issued = s->issued, s->qh->taken = s->taken;
  return 0;
}

// The queue copy stays out of line: the walk loop's hot code is what fits the instruction cache.
static NOINLINE u32 issue_queue(Engine *e, Stream *s) { return issue_as(e, s, 1); }
INLINE u32 issue(Engine *e, Stream *s) { return QUEUED(s) ? issue_queue(e, s) : issue_as(e, s, 0); }

static COLD u32 arrivals(Engine *e, Stream *s) {
  u32 ready = s->done;
  while (ready < s->issued) {
    if (s->ld == s->me) forward(e, s, ready);
    else if (read32(s->mstate + 4*s->kd) <= ready) break;
    s->kd = wrap(s->kd, s->depth);
    s->ld = wrap(s->ld, s->members);
    ready++;
  }
  return ready;
}

// A failed stream is done; its program's later kicks stop.
static COLD void stop(Stream *s) {
  s->n = s->done;
  if (QUEUED(s)) s->qh->kick = ~0u;
}

// Every stream issues what it can.
INLINE void issue_all(State *st) {
  Engine *e = &st->e;
  fence();
  for (u32 k = 0; k < st->ns; k++) {
    Stream *s = &st->ss[k];
    if (s->done == s->n) continue;
    u32 err = issue(e, s);
    if (err) { fail(e->niu, s->descriptor, err); stop(s); }
  }
}

// After the issued requests completed (drain_data): every CB publishes its completed prefix. Returns the streams not
// yet done.
INLINE u32 publish(State *st) {
  Engine *e = &st->e;
  u32 role = e->niu, left = 0, now = read32(WALL_CLOCK_L);
  for (u32 k = 0; k < st->ns; k++) {
    Stream *s = &st->ss[k];
    if (s->done == s->n) continue;
    u32 ready = s->issued, was = s->done;
    if (s->members > 1) ready = arrivals(e, s);
    if (ready == was) {
      // a queue its program hasn't fed isn't stalled
      if (QUEUED(s) && was == s->qh->slots) s->progress = now;
      else if (now - s->progress >= STALL_CYCLES) { fail(role, s->descriptor, 13); stop(s); continue; }
      left++;
      continue;
    }
    s->done = ready;
    write32(s->own, s->done);
    s->progress = now;
    left += s->done != s->n;
  }
  return left;
}

// The kick's out-of-line copies (pump has its own, inlined into its loop).
static NOINLINE void kick_issue(State *st) { issue_all(st); }
static NOINLINE void kick_settle(State *st) { drain_data(&st->e); publish(st); }

// Rounds until every stream is done (addr 0) or the u32 at addr >= value: one loop, as hot as the old table pump.
static NOINLINE void pump(State *st, u32 addr, u32 value) {
  for (;;) {
    if (addr) {
      fence();
      if (read32(addr) >= value) break;
    }
    issue_all(st);
    drain_data(&st->e);
    if (!publish(st) && !addr) break;
  }
  fence();
}

KAPI COLD void kapi_begin(const u32 *table, u32 slot, u32 role) {
  State *st = STATE;
  Engine *e = &st->e;   // field by field: an initializer would call memset
  st->live = st->ns = 0;
  st->slot = slot;
  e->niu = role; e->fifo = e->requests = 0;
  e->window = 16; e->deferred = 0; e->release_on_departure = 1;
  e->avail = AVAIL_REG(role);
  u32 ns = 0, left = 0, queues = 0;
  for (u32 i = 0; i < 32; i++) st->map[i] = 255;
  for (u32 j = 0; QUEUES && j < QUEUES_PER_ENGINE; j++) {   // no kicks until the engine runs
    Queue *qh = QUEUE(j);
    qh->pushed = qh->slots = qh->issued = qh->taken = 0;
    qh->kick = ~0u;
    st->qmap[j] = 255;
  }
  u32 at_table = (u32)table;
  if ((at_table & 3) || at_table > L1_SIZE - STREAMS_HDR_WORDS * 4) { fail(role, 31, 1); return; }
  u32 nall = table[1];
  for (u32 i = 0; i < DRAM_BANKS * 3; i++) e->ports[i] = dram_ports[i & 7][i >> 3];
  if ((table[0] & ~STREAMS_NO_FIFO) || nall > 32 || nall > (L1_SIZE - at_table - STREAMS_HDR_WORDS * 4) / (STREAM_WORDS * 4)) { fail(role, 31, 1); return; }
  Stream *ss = st->ss;
  for (u32 i = 0; i < nall; i++) {
    const u32 *d = table + STREAMS_HDR_WORDS + i * STREAM_WORDS;
    if (((d[S_FLAGS] ^ (d[S_FLAGS] >> 2)) & 1) != role) continue;   // write ^ S_OTHER picks the engine
    if (ns == STREAMS_PER_ENGINE) { fail(role, i, 2); return; }
    Stream *s = &ss[ns];
    if (QUEUES && (d[S_FLAGS] & S_QUEUE)) {
      if (queues == QUEUES_PER_ENGINE) { fail(role, i, 2); return; }
      s->qh = QUEUE(queues);
      s->taken = s->more = 0;
      st->qmap[queues++] = ns;
    }
    u32 err = setup(s, d, slot, role);
    if (err) { fail(role, i, err); return; }
    // Keep the aggregate request burst small when many cores share DRAM ports.
    if (d[S_CORES] > 64) e->window = MIN(e->window, s->cap);
    if (!s->write || d[S_CORES] > 64) e->release_on_departure = 0;
    s->descriptor = i;
    s->next_off = ~0u;
    s->progress = read32(WALL_CLOCK_L);
    st->map[i] = ns;
    left += s->n != 0;
    ns++;
  }
  st->ns = ns;
  if (!left) return;
  e->completion = e->release_on_departure ? OUTGOING(role, TID0) : OUTSTANDING(role, TID0);

  // the command buffers' fixed fields
  u32 self = noc_coord(e->niu);
  volatile u32 *rd = CMD_BUF(e->niu, READ_BUF), *wr = CMD_BUF(e->niu, WRITE_BUF), *mc = CMD_BUF(e->niu, MCAST_BUF),
               *at = CMD_BUF(e->niu, ATOMIC_BUF);
  idle_commands(role);
  write32(NOC_REGS(e->niu) + NOC_CLEAR_OUTSTANDING, 1u << TID0 | 1u << TID_MC | 1u << TID_CR);
  rd[PACKET_TAG] = wr[PACKET_TAG] = TID0 << 10;
  rd[RET_COORD] = self; rd[CTRL] = CTRL_RESP_MARKED | STATIC_VC(1);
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
  if (!(table[0] & STREAMS_NO_FIFO)) {
    fifo_mode(role, 1);
    if (read32(AVAIL_REG(e->niu)) == FIFO_EMPTY) {
      e->fifo = 1;
      e->control_room = 16;
    } else {   // stale entries (see the ISA doc): never touch CMD_CTRL with the FIFO on
      fifo_mode(role, 0);
      write32(ENGINE_ERR, read32(ENGINE_ERR) | 1u << (30 + role));
    }
  }
  for (u32 j = 0; QUEUES && j < queues; j++) QUEUE(j)->kick = st->ss[st->qmap[j]].cap;
  st->live = 1;
}

// Queue j has `kick` entries pending (fw/kapi.h's eng_fetch wrote them into ENGINE_RING itself). The program's address
// math overlaps the NoC: the kick issues what's pending (every stream) and returns with it on the wire; later kicks
// publish it once it has landed, without waiting for it. A kick that finds the queue full runs rounds until half of it
// is issued, and returns right after an issue, again with requests in flight.
KAPI void kapi_kick(u32 j) {
  State *st = STATE;
  u32 k = j < QUEUES_PER_ENGINE ? st->qmap[j] : 255;
  if (!st->live || k == 255) return;
  Stream *s = &st->ss[k];
  Engine *e = &st->e;
  Queue *qh = s->qh;
  u32 pending = qh->slots - s->issued, full = qh->pushed - s->taken >= QUEUE_SLOTS;
  if (e->requests) {
    fence();
    if (!full && ((e->fifo && read32(e->avail) != FIFO_EMPTY) || read32(e->completion))) {
      qh->kick = pending + s->cap;   // still on the wire: look again a batch later
      return;
    }
    kick_settle(st);
  }
  kick_issue(st);
  while (s->done != s->n && qh->pushed - s->taken > QUEUE_SLOTS / 2) {
    kick_settle(st);
    kick_issue(st);
  }
  // A batch still pending waits on its CB, not on the program: look again once the queue is full.
  if (s->done != s->n) qh->kick = qh->slots - s->issued >= s->cap ? QUEUE_SLOTS : s->cap;
}

// The same as fw/kapi.h's eng_fetch, as a call.
KAPI void kapi_fetch(u32 j, u32 arg, u32 off, u32 bytes, u32 runs, u32 stride) {
  if (j >= QUEUES_PER_ENGINE) return;
  Queue *qh = QUEUE(j);
  Entry *x = &qh->ring[qh->pushed & (QUEUE_SLOTS - 1)];
  x->off = off; x->stride = stride; x->len = bytes | runs << 20 | arg << 28;
  qh->pushed++;
  if (!(x->len & Q_MORE)) qh->slots++;
  if (qh->slots - qh->issued >= qh->kick || qh->pushed - qh->taken >= QUEUE_SLOTS) kapi_kick(j);
}

KAPI void kapi_wait(u32 addr, u32 value) {
  if (STATE->live) pump(STATE, addr, value);
  else WAIT_FAST(read32(addr) >= value);
}

KAPI COLD void kapi_end(void) {
  State *st = STATE;
  if (!st->live) return;
  Engine *e = &st->e;
  u32 role = e->niu;
  for (u32 k = 0; k < st->ns; k++) {
    Stream *s = &st->ss[k];
    if (QUEUED(s) && s->n != s->done) s->n = s->row_end = s->qh->slots;   // a trailing unfinished slot is dropped
  }
  pump(st, 0, 0);
  // every request out and acknowledged; then hand the NIU back with the FIFO off
  if (e->fifo) { fence(); while (read32(AVAIL_REG(e->niu)) != FIFO_EMPTY) {} }
  else idle_commands(role);
  wait_zero(OUTSTANDING(e->niu, TID0));
  wait_zero(OUTGOING(e->niu, TID_MC));
  wait_zero(OUTGOING(e->niu, TID_CR));
  if (e->fifo) {
    if (read32(OVFL_REG(e->niu))) { fail(role, 30, 8); write32(DBG_RESET_REG(e->niu), 1u << 4); }
    fifo_mode(role, 0);
  }
  st->live = 0;
}

__attribute__((used)) COLD void streams_run(const u32 *table, u32 slot, u32 role) {
  kapi_begin(table, slot, role);
  kapi_end();
}
