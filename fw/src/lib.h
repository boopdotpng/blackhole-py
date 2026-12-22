// What lib.c and loops.c share.
#pragma once
#include "noc.h"

typedef struct { STREAM_FIELDS } Stream;
typedef struct { CHANNEL_FIELDS } Channel;

// Transfer n of the queue has requests outstanding.
#define TBUSY(n) read32(Q->outstanding + (n) % QN * 4)

// Push one request on the queue's initiator, whose fields are set. pushed and limit are the caller's copies of its counts.
INLINE void own_push(u32 cmd, u32 *pushed, u32 *limit) {
  if (__builtin_expect(*pushed == *limit, 0)) {
    fence();
    u32 m;
    while (!(m = read32(cmd + NOC_CMD_BUF_AVAIL) >> Q->avail_shift & 0xFF)) {}
    *limit = *pushed + m;
  }
  ++*pushed;
  write32(cmd + 4 * CMD_CTRL, 1);
}

// The endpoint coord and bank offset of a DRAM address in 16 B units (32 bits reach 64 GiB), which fold the page arithmetic.
INLINE u32 unit_offset(u32 a) { return (a >> 11 << 12) + ((a & 255) << 4); }
INLINE u32 unit_coord(u32 ports, u32 a) { return *(const u16 *)(ports + (dram_bank(a >> 8) << 1 | (a >> 7 & 16))); }
void q_retire(void);
void drain(void);
void wait_stage(void);
void copy_l1(u32 dst, u32 src, u32 n);
void q_wait_slot(void);
void q_move(u32 niu, u32 tid, u32 lo, u32 hi, u32 size, u32 local);
void q_finish(u32 post_addr, u32 post_val, u32 rect, u32 local, u32 size);
void fw_bcast(u32 addr, u32 size, u32 rect_niu, u32 sent, u32 val);
void fw_share(u32 buf_ptr, u32 off, u32 local, u32 size, u32 sent, u32 val, u32 rect_niu);
