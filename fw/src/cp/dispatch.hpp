#pragma once
#include "abi/dispatch.hpp"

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
      if (valid[s] && id[s] == program) {
        running = s;
        return PROG_SLOT0 + s * PROG_SLOT_BYTES;
      }
    }
    const u32 s = running ^ 1u;
    const u32 base = PROG_SLOT0 + s * PROG_SLOT_BYTES;
    broadcast(base);
    id[s] = program;
    valid[s] = true;
    running = s;
    ++generation;
    flags |= SLOT_NEW_CODE;
    return base;
  }
};

constexpr u32 completion_columns(u32 active) { return (active + GRID_ROWS - 1) / GRID_ROWS; }
