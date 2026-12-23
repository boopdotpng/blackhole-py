#pragma once
#include "hw.h"
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

#define INLINE static inline __attribute__((always_inline))
#define NORETURN __attribute__((noreturn)) void
#define COLD __attribute__((noinline, minsize))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

INLINE void fence(void) { __asm__ volatile("fence" ::: "memory"); }
INLINE u32 read32(u32 a) { return *(volatile u32 *)a; }
INLINE u8 read8(u32 a) { return *(volatile u8 *)a; }
INLINE void write32(u32 a, u32 v) { *(volatile u32 *)a = v; }
INLINE void write8(u32 a, u8 v) { *(volatile u8 *)a = v; }
INLINE void readback(u32 a) { u32 v = read32(a); __asm__ volatile("andi %0, %0, 0" : "+r"(v)); }

// Use the live high half (+4), not the delayed sample at +8.
INLINE void timestamp(u32 addr) {
  u32 hi, lo;
  do { hi = read32(WALL_CLOCK_H); lo = read32(WALL_CLOCK_L); } while (hi != read32(WALL_CLOCK_H));
  write32(addr, lo);
  write32(addr + 4, hi);
}

// `n` iterations of a two-instruction loop: backoff between polls of a slow (NoC) or contended word
INLINE void spin(u32 n) { __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n)); }
#define POLL_BACKOFF 64
#define WAIT_FAST(cond) do { while (!(cond)) fence(); fence(); } while (0)
#define WAIT_SLOW(cond) do { while (!(cond)) { fence(); spin(POLL_BACKOFF); } fence(); } while (0)

#define CFG0_SET(v) __asm__ volatile("csrs 0x7c0, %0" :: "r"(v) : "memory")
// `fuse`: leave .ttinsn fusion on (DisTriscCache, bit 18 clear), so up to four adjacent .ttinsn push in one cycle. Only the
// TRISCs push Tensix instructions this way; the kernels they run push every replay-buffer load (REPLAY with Load set) and
// the words it records unfused, the one case fusion breaks (PushTensixInstruction.md, tt-metal#16439).
static __attribute__((noinline, unused)) void configure_csr(u32 fuse) {
  __asm__ volatile("csrsi 0x7c0, 2" ::: "memory");
  fence();
  if (!fuse) CFG0_SET(1u << 18);
  __asm__ volatile("csrci 0x7c0, 2" ::: "memory");
  fence();
  __asm__ volatile("csrci 0x7c0, 8" ::: "memory");
}

INLINE void invalidate_icache(void) {
  write32(CFG_RISCV_IC_INVALIDATE, 0x1F);
  fence();
}

#define TT(w) __asm__ volatile(".word %0" :: "i"((u32)(w) << 2 | (u32)(w) >> 30) : "memory")

#define STR_(x) #x
#define STR(x) STR_(x)
#define SET_SP(stack) "li sp, " STR(stack) "\n"
