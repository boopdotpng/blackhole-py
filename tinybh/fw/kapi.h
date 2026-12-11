// The stream engine's kernel API (fw/streams.c), for a BRISC / NCRISC program in C. Code generated another way calls the
// same fixed addresses (KAPI_* in hw.h) with the standard calling convention.
//
//   MOVER(main)                       the program's entry: main(slot) runs, then control returns to the firmware
//   eng_begin(table, slot, role)      start the engine on the table's streams of this role (0 BRISC / NoC0, 1 NCRISC / NoC1)
//   eng_fetch(j, arg, off, bytes, runs, stride)
//                                     the next slot of queue j (the j-th queue stream of this role in the table): `runs`
//                                     runs of `bytes` at kernel argument `arg`'s buffer offsets off + r * stride, back to
//                                     back in the slot. Inline: it writes the entry into the queue's ring (ENGINE_RING,
//                                     private RAM) and calls into the engine (KAPI_KICK) only once a batch is pending
//   eng_fetch_part(...)               the same, but the slot continues: the next entry's runs land after these (an N-D
//                                     box as several 2-D ones, a slot from two buffers); at most QUEUE_SLOTS / 2 per slot
//   eng_wait(addr, value)             keep every stream moving until the u32 at addr >= value
//   eng_end()                         close the queues and run until every stream is done
// Compile position-independent (-mcmodel=medany): a program runs from either code slot.
#pragma once
#include "common.h"

#define eng_begin(table, slot, role) ((void (*)(const u32 *, u32, u32))KAPI_BEGIN)(table, slot, role)
#define eng_kick(j) ((void (*)(u32))KAPI_KICK)(j)

// bytes < 1 MiB, runs < 128, arg < 16 (hw.h QUEUE_BYTES). Header words: pushed, slots, issued, taken, kick.
static inline __attribute__((always_inline)) void eng_entry(u32 j, u32 arg, u32 off, u32 bytes, u32 runs, u32 stride, u32 more) {
  volatile u32 *q = (volatile u32 *)(ENGINE_RING + j * QUEUE_BYTES);
  u32 p = q[0];
  volatile u32 *x = q + 8 + (p & (QUEUE_SLOTS - 1)) * 3;
  x[0] = off; x[1] = stride; x[2] = bytes | runs << 20 | more | arg << 28;
  q[0] = ++p;
  u32 n = q[1];
  if (!more) q[1] = ++n;
  if (n - q[2] >= q[4] || p - q[3] >= QUEUE_SLOTS) eng_kick(j);
}
#define eng_fetch(j, arg, off, bytes, runs, stride) eng_entry(j, arg, off, bytes, runs, stride, 0)
#define eng_fetch_part(j, arg, off, bytes, runs, stride) eng_entry(j, arg, off, bytes, runs, stride, Q_MORE)
#define eng_wait(addr, value) ((void (*)(u32, u32))KAPI_WAIT)(addr, value)
#define eng_end() ((void (*)(void))KAPI_END)()

#define MOVER(fn) __asm__(".section .entry,\"ax\"\n call " #fn "\n li t0, " STR(RETURN_PC) "\n lw t0, 0(t0)\n jr t0\n .text\n")
