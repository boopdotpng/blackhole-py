#pragma once
#include "common.h"

#define NOC_REGS(niu) (NOC0_REGS + (niu) * NOC_INSTANCE_OFFSET)
#define CMD_BUF(niu, buf) ((volatile u32 *)(NOC_REGS(niu) + (buf) * CMD_BUF_STRIDE))
// command buffer registers as word indexes (hw.Cmd has them as byte offsets)
enum { TARG_LO, TARG_MID, TARG_COORD, RET_LO, RET_MID, RET_COORD, PACKET_TAG, CTRL, AT_LEN_BE, AT_LEN_BE_1, AT_DATA,
       BRCST_EXCLUDE, CMD_CTRL = 16 };
enum { MCAST_BUF, READ_BUF, WRITE_BUF, ATOMIC_BUF };

#define NODE_ID(niu) (NOC_REGS(niu) + NOC_ID_LOGICAL)
#define OUTSTANDING(niu, tid) (NOC_REGS(niu) + NOC_OUTSTANDING + (tid) * 4)
#define OUTGOING(niu, tid) (NOC_REGS(niu) + NOC_OUTGOING + (tid) * 4)
#define STATIC_VC(vc) (CTRL_VC_STATIC | (vc) << 13)
// NOC_BRCST_EXCLUDE: leave out the tiles of a broadcast rectangle with x >= x0 and y >= y0 (NoC0 coordinates)
#define BRCST_EXCLUDE_GE(x0, y0) (1u << 22 | 1u << 21 | 1u << 20 | (y0) << 14 | (x0) << 8)

// logical worker column -> NoC0 x (NoC x 8 and 9 aren't Tensix); a logical row y is NoC y + 2
INLINE u32 noc_x(u32 lx) { return lx + (lx >= 7 ? 3 : 1); }

extern const unsigned short dram_ports[DRAM_BANKS][3];   // translated NoC coords of each bank's three endpoints

void wait_zero(u32 counter);
void noc_send(volatile u32 *c);
void noc_wait_idle(volatile u32 *c);
u32 noc_coord(u32 niu);
void noc_init(u32 niu);
void noc_move(u32 niu, u32 write, u32 lo, u32 hi, u32 offset, u32 size, u32 local, u32 tid, u32 cap);
void noc_wait(u32 niu, u32 tid, u32 acked);
void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local);
void noc_write(u32 lo, u32 hi, u32 local, u32 size);
void noc_atomic_inc(u32 niu, u32 remote, u32 coord);
u32 noc_send_rect(u32 niu, u32 local, u32 remote, u32 phys_rect, u32 exclude, u32 size, u32 tid, u32 acked);
u32 noc_acks(u32 niu);
void noc_wait_acks(u32 niu, u32 tid, u32 before, u32 expect);
void noc_send_rect_flush(u32 niu, u32 tid);

// The queue cores (cp.c, dma.c): WAIT / SIGNAL / TIMESTAMP through `scratch` (128 B, 64-byte aligned), and the ring loop.
void queue_packet(const u32 *p, u32 scratch);
NORETURN queue_run(u32 ring, u32 stage, u32 chunk, void (*packet)(const u32 *p), void (*idle)(void));
