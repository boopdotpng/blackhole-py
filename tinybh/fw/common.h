#pragma once
#include "hw.h"
typedef unsigned char u8;
typedef unsigned int u32;

#define INLINE static inline __attribute__((always_inline))
#define NORETURN __attribute__((noreturn)) void
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

INLINE void fence(void) { __asm__ volatile("fence" ::: "memory"); }
INLINE u32 read32(u32 a) { return *(volatile u32 *)a; }
INLINE u8 read8(u32 a) { return *(volatile u8 *)a; }
INLINE void write32(u32 a, u32 v) { *(volatile u32 *)a = v; }
INLINE void write8(u32 a, u8 v) { *(volatile u8 *)a = v; }

// `n` iterations of a two-instruction loop: backoff between polls of a slow (NoC) or contended word
INLINE void spin(u32 n) { __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n)); }
#define POLL_BACKOFF 64
#define WAIT_FAST(cond) do { while (!(cond)) fence(); fence(); } while (0)
#define WAIT_SLOW(cond) do { while (!(cond)) { fence(); spin(POLL_BACKOFF); } fence(); } while (0)

#define CFG0_SET(v) __asm__ volatile("csrs 0x7c0, %0" :: "r"(v) : "memory")
#define CFG0_CLEAR(v) __asm__ volatile("csrc 0x7c0, %0" :: "r"(v) : "memory")
INLINE void configure_csr(void) {
  CFG0_SET(2u);
  fence();
  // Disable .ttinsn 4x gathering (DisTriscCache, bit 18): Blackhole silicon errata (tt-metal#16439) drops
  // .ttinsn instructions on non-16B-aligned loop entries and breaks REPLAY(record=1, execute=0) in loops.
  // trisc1 breaks with fusion, investigate later.
  CFG0_SET(1u << 18);
  CFG0_CLEAR(2u);
  fence();
  CFG0_CLEAR(8u);
}

INLINE void invalidate_icache(void) {
  write32(CFG_RISCV_IC_INVALIDATE, 0x1F);
  fence();
}

#define TT(w) __asm__ volatile(".word %0" :: "i"((u32)(w) << 2 | (u32)(w) >> 30) : "memory")

#define STR_(x) #x
#define STR(x) STR_(x)
#define SET_SP(stack) "li sp, " STR(stack) "\n"
