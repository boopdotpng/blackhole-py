#pragma once
#include "abi.hpp"

// CP-local FIFO. A cache hit never changes eviction order. Images must be
// contiguous, so charge any tail padding until the first wrapped entry leaves.
struct ProgramCache {
  static constexpr u32 Capacity = 256, Buckets = 512;
  struct Entry { u32 id_lo, id_hi, addr; u16 span, next; };
  static_assert(PROG_SLOT_BYTES <= UINT16_MAX && sizeof(Entry) == 16);
  Entry entries[Capacity];
  u16 buckets[Buckets];
  u32 head, tail, count, byte_head, byte_tail, used;

  void reset() {
    for (auto &b : buckets) b = Capacity;
    head = tail = count = used = 0;
    byte_head = byte_tail = CP_CACHE;
  }

  void evict() {
    const Entry &old = entries[head];
    u16 *link = &buckets[old.id_lo % Buckets];
    while (*link != static_cast<u16>(head)) link = &entries[*link].next;
    *link = old.next;
    if (old.addr < byte_head) used -= L1_SIZE - byte_head;
    used -= old.span;
    byte_head = old.addr + old.span;
    if (byte_head == L1_SIZE) byte_head = CP_CACHE;
    head = (head + 1) % Capacity;
    --count;
  }

  // Called only for validated EXEC packets. Fetch completes before publication.
  const Entry &lookup(const ExecPkt &p, auto fetch) {
    auto &bucket = buckets[p.id_lo % Buckets];
    for (u32 i = bucket; i < Capacity; i = entries[i].next) {
      const Entry &e = entries[i];
      if (e.id_lo == p.id_lo && e.id_hi == p.id_hi) return e;
    }
    const u32 span = (p.prog_bytes + 63u) & ~63u;
    u32 pad = byte_tail + span > L1_SIZE ? L1_SIZE - byte_tail : 0;
    while (count == Capacity || (count && used + span + pad > L1_SIZE - CP_CACHE)) evict();
    if (!count) { byte_head = byte_tail = CP_CACHE; pad = 0; }
    if (pad) { used += pad; byte_tail = CP_CACHE; }
    fetch(byte_tail);
    Entry &e = entries[tail];
    e = {p.id_lo, p.id_hi, byte_tail, static_cast<u16>(span), bucket};
    bucket = static_cast<u16>(tail);
    tail = (tail + 1) % Capacity;
    ++count;
    used += span;
    byte_tail += span;
    if (byte_tail == L1_SIZE) byte_tail = CP_CACHE;
    return e;
  }
};
static_assert(sizeof(ProgramCache) <= CP_CACHE - CP_CACHE_META);

// Code residency is independent of dispatch parity. Never overwrite the
// running slot while the preceding kernel can still be fetching instructions.
struct CodeSlots {
  static_assert(PROG_SLOTS == 2);
  u64 id[PROG_SLOTS];
  bool valid[PROG_SLOTS];
  u32 running, generation;

  u32 place(u64 program, u32 &flags, auto broadcast) {
    #pragma clang loop unroll(full)
    for (u32 s = 0; s < PROG_SLOTS; ++s) {
      if (valid[s] && id[s] == program) { running = s; return PROG_SLOT0 + s * PROG_SLOT_BYTES; }
    }
    const u32 s = running ^ 1u, base = PROG_SLOT0 + s * PROG_SLOT_BYTES;
    broadcast(base);
    id[s] = program; valid[s] = true; running = s;
    ++generation;
    flags |= SLOT_NEW_CODE;
    return base;
  }
};

constexpr u32 completion_columns(u32 active) { return (active + GRID_ROWS - 1) / GRID_ROWS; }
