// The data movers' API (fw/engine.c, DM_* in hw.h), for a BRISC / NCRISC program in C. Code generated another way calls
// the same fixed addresses with the standard calling convention.
//
//   MOVER(main)                         the program's entry: main(slot) runs, then control returns to the firmware
//   dm_begin(table, slot)               start the engine on this RISC's CBs of the table (BRISC: reads, NCRISC: writes
//                                       and column multicasts)
//   dm_slot(cb, arg, off, bytes, runs, stride)
//                                       the next slot of this RISC's cb-th CB: `runs` runs of `bytes` at kernel argument
//                                       `arg`'s buffer offsets off + r * stride, back to back in the slot
//   dm_part(...)                        the same, but the slot continues: the next call's runs land after these (an N-D
//                                       box as several 2-D ones, a slot from two buffers); at most DM_QUEUE_SLOTS / 2
//   dm_wait(addr, value)                keep every CB moving until the u32 at addr >= value
//   dm_end()                            run until every slot queued has moved
// Compile position-independent (-mcmodel=medany): a program runs from either code slot.
#pragma once
#include "common.h"

#define dm_begin(table, slot) ((void (*)(const u32 *, u32))DM_BEGIN)(table, slot)
#define dm_slot(cb, arg, off, bytes, runs, stride) \
  ((void (*)(u32, u32, u32, u32, u32, u32))DM_SLOT)(cb, arg, off, bytes, runs, stride)
#define dm_part(cb, arg, off, bytes, runs, stride) dm_slot(cb, arg, off, (bytes) | DM_MORE, runs, stride)
#define dm_wait(addr, value) ((void (*)(u32, u32))DM_WAIT)(addr, value)
#define dm_end() ((void (*)(void))DM_END)()
// Once after dm_end per exchange buffer. Contiguous groups of ranks workers, each contributing stride bytes (a whole number of
// 64-byte granules, at most one NoC burst). dst holds ranks slots, arrivals is a dedicated zeroed control word.
#define dm_exchange(src, dst, stride, ranks, arrivals) \
  ((void (*)(u32, u32, u32, u32, u32))DM_EXCHANGE)(src, dst, stride, ranks, arrivals)

#define MOVER(fn) __asm__(".section .entry,\"ax\"\n call " #fn "\n li t0, " STR(RETURN_PC) "\n lw t0, 0(t0)\n jr t0\n .text\n")
