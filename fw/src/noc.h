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

// logical worker column -> NoC0 x (NoC x 8 and 9 aren't Tensix); a logical row y is NoC y + 2
INLINE u32 noc_x(u32 lx) { return lx + (lx >= 7 ? 3 : 1); }

extern const unsigned short dram_ports[DRAM_BANKS][3];   // translated NoC coords of each bank's three endpoints

// TT tensor buffers use 4 KiB pages. Permute the banks within each stripe to spread
// power-of-two matrix pitches over the live banks (8 on p150, 7 on p100a) without changing the byte layout.
INLINE u32 dram_bank8(u32 page) {
#ifdef TT_DRAM_SWIZZLE
  return (page ^ (page >> 5) ^ (page >> 9)) & 7;
#else
  return page & 7;
#endif
}
// Exact unsigned divide by 7 for all u32 (Hacker's Delight).
INLINE u32 div7(u32 p) {
  u32 q = (u32)(((unsigned long long)p * 0x24924925ull) >> 32);
  return (((p - q) >> 1) + q) >> 2;
}
INLINE void dram_page(u32 page, u32 banks, u32 *off, u32 *bank) {
  if (__builtin_expect(banks == 8, 1)) {
    *off = (page >> 3) << 12;
    *bank = dram_bank8(page);
  } else {
    u32 q = div7(page), r = page - q * 7;
    *off = q << 12;
#ifdef TT_DRAM_SWIZZLE
    r += q & 3;
    if (r >= 7) r -= 7;
#endif
    *bank = r;
  }
}
// Legacy fast 8-bank helpers for run_pages() and 8-bank ERISC fast path.
INLINE u32 dram_bank(u32 page) { return dram_bank8(page); }
INLINE u32 dram_offset(u32 page) { return (page >> 3) << 12; }
INLINE u32 dram_port(u32 niu, u32 bank) { return dram_ports[bank][niu]; }

// The fast form of the bank endpoint for this RISC's own NIU, from its private RAM.
#define DRAM_COORD(bank, page) (Q->port[(bank) | ((page) & 8)])
// A NoC address whose bit 62 is set names a tile's L1 (hw.h TILE_ADDR): the high word's low bits are its coord.
INLINE u32 is_tile(u32 hi) { return hi >> 30 == 1; }

INLINE void wait_zero(u32 counter) { while (read32(counter)) {} fence(); }
u32 noc_coord(u32 niu);
void noc_init(u32 niu);  // preconfigures the initiators and enables the NIU request FIFOs
extern u32 dram_banks;   // 7 on p100a, 8 on p150 (set from boot config)

// The NIU request FIFOs are always on: each initiator queues up to 16 requests, and a request captures the initiator's
// fields when CMD_CTRL is written, so the fields can be reprogrammed right away. Each RISC counts the requests it has pushed
// on each initiator, and the count its last CMD_BUF_AVAIL read lets it reach without overflowing the FIFO, in its private
// LOCAL_MEM. Within a launch each initiator belongs to one RISC (BRISC: all of NoC0, and NoC1's READ_BUF for multicasts;
// NCRISC: NoC1's WRITE_BUF, MCAST_BUF and ATOMIC_BUF). A kernel may also use the initiators behind the library's back, so
// the worker calls noc_forget() after each launch. A CMD_BUF_AVAIL load can pass the CMD_CTRL store before it, hence the fences.
// The rest of Queue is the NoC library's (lib.c) per-RISC state: the worker sets `niu` at boot and resets the transfer queue
// at each launch (q_reset).
#define QN 8
#define QTID 8
typedef struct {
  u32 end;              // pushed[niu][buf] once the transfer was queued
  u32 addr, val;        // once it completes, *addr = val (addr 0: nothing)
  u32 rect, local, size;  // rect != 0 (fw_share): instead, multicast [local, local + size) and then val at addr to the rectangle
  u32 pad[2];
} Transfer;
typedef struct {
  u32 pushed[2][4];     // requests this RISC has pushed on each initiator (wraps)
  u32 limit[2][4];      // pushed[niu][buf] at which this RISC knows of no free FIFO entry
  u32 issued, retired;  // async transfer queue (lib.c q_push): transfer n is e[n % QN] on tid QTID + (n % QN)
  u32 initiated;        // pushes on the queue's initiator known to be in the NIU's counters
  u32 niu;              // BRISC 0 (reads), NCRISC 1 (writes)
  // where the queue's initiator (NoC0's READ_BUF or NoC1's WRITE_BUF) and its state are, set at boot
  u32 cmd, remote, local;  // the initiator, and its TARG or RET fields for the remote and the L1 address
  u32 *count;           // &pushed[niu][buf]; its limit is count[8]
  u32 outstanding;      // OUTSTANDING(niu, QTID)
  u32 avail_shift, align;  // of its byte in CMD_BUF_AVAIL; the address bits both sides have to agree on, less 1
  Transfer e[QN];
  u16 port[16];         // this RISC's DRAM endpoints, by bank | (page >> 3 & 1) << 3 (noc.c q_ports)
  u32 reads;            // PROG_READ_PORTS as they are set
  u32 banks;            // enabled DRAM banks (7 on p100a, 8 on p150)
  u32 stage_tid;        // NCRISC: the tid of the last write sourced from WRITE_STAGE
  u32 flag_end[2][2], flag_idx[2];  // lib.c flag_line, by NIU: pushes once each half's last flag was queued, and the next line
} Queue;
#define Q ((Queue *)LOCAL_MEM)

INLINE u32 noc_free(u32 niu, u32 buf) { return (read32(NOC_REGS(niu) + NOC_CMD_BUF_AVAIL) >> (8 * buf)) & 0xFF; }
void noc_forget(void);  // drops the free FIFO entries this RISC knows of
void q_init(u32 niu);    // once per RISC at boot
void q_ports(u32 niu, u32 reads);
INLINE void q_reset(u32 niu) { Q->issued = Q->retired = 0; Q->initiated = Q->pushed[niu][niu ? WRITE_BUF : READ_BUF]; Q->stage_tid = QTID; }
// Queue the request programmed into initiator `buf`, given this RISC's counts for it (noc_issue: Q's; a loop can keep
// copies in registers and store them back after).
INLINE void noc_push(u32 niu, u32 buf, u32 *pushed, u32 *limit) {
  if (*pushed == *limit) {
    fence();
    u32 m;
    while (!(m = noc_free(niu, buf))) {}
    *limit = *pushed + m;
  }
  ++*pushed;
  CMD_BUF(niu, buf)[CMD_CTRL] = 1;
}
// Wait for room for n more requests, for a caller that then pushes them itself.
INLINE void noc_room(u32 niu, u32 buf, u32 n) {
  fence();
  while (noc_free(niu, buf) < n) {}
}
INLINE void noc_issue(u32 niu, u32 buf) { noc_push(niu, buf, &Q->pushed[niu][buf], &Q->limit[niu][buf]); }
// bcast's initiator: NCRISC owns NoC1's MCAST_BUF, so BRISC's NoC1 multicasts (matmul column groups) use NoC1's READ_BUF,
// which nothing else touches (BRISC reads on NoC0, NCRISC only writes).
INLINE u32 mcast_buf(u32 niu) { return niu > Q->niu ? READ_BUF : MCAST_BUF; }
// A request on `buf` is counted (OUTSTANDING / OUTGOING) only once it has left the FIFO and CMD_CTRL bit 0 has cleared: the bit
// is set while requests that have left are still being initiated. So read CMD_BUF_AVAIL first, then CMD_CTRL (separate
// statements fix the order), after a fence, and read a counter only after testing both.
INLINE u32 noc_ctrl_busy(u32 niu, u32 buf) { return CMD_BUF(niu, buf)[CMD_CTRL] & 1; }
// This RISC's pushes on `buf` that have left the FIFO; all are counted if noc_ctrl_busy, read after, is 0.
INLINE u32 noc_left(u32 niu, u32 buf) { return Q->pushed[niu][buf] - (16 - noc_free(niu, buf)); }
// 1 once every request this RISC pushed on `buf`, up to push count `end`, is counted.
INLINE u32 noc_initiated(u32 niu, u32 buf, u32 end) {
  u32 left = noc_left(niu, buf);
  return !noc_ctrl_busy(niu, buf) && (int)(left - end) >= 0;
}
INLINE void noc_drain(u32 niu, u32 buf) {
  fence();
  while (noc_free(niu, buf) != 16 || noc_ctrl_busy(niu, buf)) {}
  Q->limit[niu][buf] = Q->pushed[niu][buf] + 16;
}

#define FLAGS(niu, wr, tid, cap) ((niu) | (wr) << 1 | (tid) << 2 | (cap) << 8)
void noc_l1(u32 flags, u32 remote, u32 coord, u32 local, u32 size);
void noc_move_tid(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 size, u32 local);
void noc_move(u32 flags, u32 lo, u32 hi, u32 offset, u32 size, u32 local);
void noc_wait(u32 niu, u32 tid, u32 acked);
void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local);
void noc_write(u32 lo, u32 hi, u32 local, u32 size);
void noc_atomic_inc(u32 niu, u32 remote, u32 coord);
// The queue cores (cp.c, dma.c): WAIT / SIGNAL / TIMESTAMP through `scratch` (128 B, 64-byte aligned), and the ring loop.
void queue_packet(const u32 *p, u32 scratch);
NORETURN queue_run(u32 ring, u32 stage, u32 chunk, void (*packet)(const u32 *p), void (*idle)(void));

// Single ordered multicast (or unicast for 1 worker) to the first `workers` workers on a single static VC,
// spanning opted-out columns 8..9 and masking any unused bottom-right tiles (e.g. CP/DMA) via BRCST_EXCLUDE.
typedef struct { u32 coord, ctrl, excl; } WorkerRect;
void worker_rect(WorkerRect *r, u32 workers, u32 niu, u32 vc);
void broadcast_rect(const WorkerRect *r, u32 addr, u32 local, u32 size);
void broadcast_workers(u32 addr, u32 local, u32 size, u32 workers);
