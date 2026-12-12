// Data-mover programs for test/test_fetch.py and bench/fetch.py: what generated BRISC / NCRISC code does with the
// data mover API (fw/mover.h). Each MODE computes its slots' addresses in plain code and queues them; the engine
// does every NoC request. Defines come from streams.program.
#include "mover.h"

static const u32 table[] = {TABLE};

static inline void feed(u32 core, u32 i) { (void)core; (void)i; FEED_BODY }

INLINE u32 core_id(void) { return read32(CORE_ID); }

INLINE u32 csr_cycle(void) { u32 v; __asm__ volatile("csrr %0, 0xC00" : "=r"(v)); return v; }
INLINE u32 csr_instret(void) { u32 v; __asm__ volatile("csrr %0, 0xC02" : "=r"(v)); return v; }

void mover(u32 slot) {
  u32 c0 = csr_cycle(), i0 = csr_instret();
  dm_begin(table, slot);
  u32 core = core_id();
  (void)core;
  u32 limit = 0;
  FEED_LIMIT
  u32 next = 0;
  if (next < limit) feed(core, next++);
#define submit(...) do { dm_slot(__VA_ARGS__); if (next < limit) feed(core, next++); } while (0)
#if MODE == 0   // contiguous: this core's dealt run of TOTAL slots of SIZE bytes (the walk stream's job, as calls)
  u32 q = TOTAL / CORES, r = TOTAL % CORES, start = core * q + MIN(core, r), n = core < CORES ? q + (core < r) : 0;
  for (u32 i = 0; i < n; i++) submit(Q, 0, (start + i) * SIZE, SIZE, 1, 0);
#elif MODE == 7   // the walk's strided slots, as calls: this core's dealt run of TOTAL slots of SIZE bytes, PITCH apart
  u32 q = TOTAL / CORES, r = TOTAL % CORES, start = core * q + MIN(core, r), n = core < CORES ? q + (core < r) : 0;
  for (u32 i = 0; i < n; i++) submit(Q, 0, (start + i) * PITCH, SIZE, 1, 0);
#elif MODE == 1   // boxes of BR x BC tiles from an R x C tile grid at non-affine origins (pool / conv floors, a clamped pad edge)
  for (u32 i = 0; i < STEPS; i++) {
    u32 k = core * STEPS + i;
#ifdef SPREAD   // each core in its own region of the source, as cores own disjoint output regions
    (void)k;
    u32 r0 = (core * 13 + 7 * i / 16) % (R - BR + 1);
    int c = (int)(3 * ((i + core * 7) % C)) - 1;
#else
    u32 r0 = (7 * k / 16) % (R - BR + 1);
    int c = (int)(3 * (k % C)) - 1;
#endif
    u32 c0 = c < 0 ? 0 : (u32)c > C - BC ? C - BC : (u32)c;
    submit(Q, 0, (r0 * C + c0) * TB, BC * TB, BR, C * TB);
  }
#elif MODE == 2   // index gather (an embedding / X[samples]): ROWS row ids arrive in an index CB, then the rows they name
  dm_wait(ICNT, 1);
  const u32 *ids = (const u32 *)ICB;
  for (u32 i = 0; i < STEPS; i++) submit(Q, 1, ids[core * STEPS + i] * ROW, ROW, 1, 0);
  write32(ICNT + 32, 1);   // the index slot is free
#elif MODE == 3   // cat: slots below SPLIT from argument 0, the rest from argument 1
  for (u32 i = 0; i < STEPS; i++) {
    u32 k = core * STEPS + i;
    if (k < SPLIT) submit(Q, 0, k * TB, TB, 1, 0);
    else submit(Q, 1, (k - SPLIT) * TB, TB, 1, 0);
  }
#elif MODE == 4   // scatter (a write queue): slot k to tile (k * 7) % N of argument 1
  for (u32 i = 0; i < STEPS; i++) {
    u32 k = core * STEPS + i;
    submit(Q, 1, (k * 7 % N) * TB, TB, 1, 0);
  }
#elif MODE == 5   // multicast queue: every member queues the same slots (line = my column for AXIS 1, my row for 0, slot
                  // i * PERM % STEPS of it); the slot's leader reads it and multicasts it
  u32 line = AXIS ? read32(CORE_X) : read32(CORE_Y);
  for (u32 i = 0; i < STEPS; i++) submit(Q, ARG, (line * STEPS + i * PERM % STEPS) * SIZE, SIZE, 1, 0);
#elif MODE == 6   // 3-D boxes: BP planes x BR rows x BC tiles from a P x R x C tile grid, one 2-D box per plane, chained
  for (u32 i = 0; i < STEPS; i++) {
    u32 k = core * STEPS + i;
    u32 p0 = (3 * k / 5) % (P - BP + 1), r0 = (7 * k / 16) % (R - BR + 1), c0 = (k * 5) % (C - BC + 1);
    for (u32 p = 0; p < BP; p++) {
      u32 off = (((p0 + p) * R + r0) * C + c0) * TB;
      if (p + 1 < BP) dm_part(Q, p & 1, off, BC * TB, BR, C * TB);   // planes alternate between two copies
      else submit(Q, p & 1, off, BC * TB, BR, C * TB);
    }
  }
#elif MODE == 8   // row gather / scatter (fw/hw.h DM_SLOT): each slot RUNS runs of BYTES at BASE + (i >> 4) * HI + (i & 15) * LO,
                  // i the next id of an index table an index CB lands in L1 (NCRISC: reads it once BRISC's walk landed it)
  dm_wait(ICNT, 1);
  for (u32 i = 0; i < STEPS; i++) {
    u32 k = core * STEPS + i;
    dm_part(Q, ARG, ICB + k * RUNS * 4, N | DM_MORE, 0, HI);
    submit(Q, ARG, BASE, BYTES, RUNS, LO);
  }
#endif
  while (next < limit) feed(core, next++);
  dm_end();
#ifdef PROFILE
  write32(PROFILE, csr_cycle() - c0);
  write32(PROFILE + 4, csr_instret() - i0);
  fence();
#else
  (void)c0; (void)i0;
#endif
}

MOVER(mover);
