// The TRISC side of a stream benchmark (bench/stream_tiles.py peer): TRISC0 consumes NSTREAMS read CBs in lockstep,
// summing the word at SAMPLE of every slot into PROFILE + 8; TRISC2 (WRITE) stamps each slot with its index + 1 and
// publishes it. Slots are dealt over CORES cores like the engine's (fw/engine.c).
#include "common.h"

__asm__(".section .entry,\"ax\"\n call peer\n li t0, " STR(RETURN_PC) "\n lw t0, 0(t0)\n jr t0\n .text\n");

void peer(void) {
  u32 core = read32(CORE_ID), limit = TOTAL / CORES + (core < TOTAL % CORES), ptr = CB, sum = 0;
  if (!limit) return;
  for (u32 i = 0; i < limit; i++) {
    for (u32 k = 0; k < NSTREAMS; k++) {
      u32 counter = COUNTER + DM_CTRL_BYTES * k, slot = ptr + k * DEPTH * SLOT;
      if (WRITE) {
        while (i >= read32(counter + 32) + DEPTH) fence();
        write32(slot, i + 1);
        fence();
        write32(counter, i + 1);
      } else {
        while (i >= read32(counter)) fence();
        sum += read32(slot + SAMPLE);
        write32(counter + 32, i + 1);
      }
    }
    ptr += SLOT;
    if (ptr == CB + DEPTH * SLOT) ptr = CB;
  }
  if (!WRITE) write32(PROFILE + 8, sum);
  fence();
}
