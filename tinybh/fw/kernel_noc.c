// NoC routines kernels call instead of carrying their own copies. Kernels reach them through the jump table below,
// at the fixed address KAPI_BASE (one `jalr ra, KAPI_x(zero)` per call, from either code slot), with the standard
// RISC-V calling convention: arguments in a0..a7; ra / t0..t2 / a0..a7 clobbered; s0..s11 / t3..t6 / sp / gp / tp kept
// (this image is built with -ffixed-x28..x31, fw.WORKER_FIXED_REGS).
// BRISC drives NoC0 and NCRISC NoC1, so each routine takes its `niu`. Kernel tids 0..3 are reserved: 1 synchronous
// reads (and the cross-device TX_DONE poll), 2 synchronous writes and acked puts, 3 multicasts and atomics.
#include "noc.h"

__asm__(".section .kapi, \"ax\", @progbits\n"
        ".globl kapi_table\n"
        "kapi_table:\n"
        "  j noc_init\n"         // KAPI_NOC_INIT
        "  j k_dma\n"            // KAPI_DMA
        "  j k_dma_wait\n"       // KAPI_DMA_WAIT
        "  j k_atomic\n"         // KAPI_ATOMIC
        "  j k_mcast\n"          // KAPI_MCAST
        "  j k_put\n"            // KAPI_PUT
        "  j k_eth_send\n"       // KAPI_ETH_SEND
        "  j k_l1_copy\n"        // KAPI_L1_COPY
        "  j k_l1_zero\n"        // KAPI_L1_ZERO
        "  j k_stream_fill\n"   // KAPI_STREAM_FILL
        "  j streams_run\n"     // KAPI_STREAMS (streams.c)
        ".text\n");

#define TID_RD 1u
#define TID_WR 2u
#define TID_AT 3u
#define MAX_IN_FLIGHT 16u   // per tid
#define MCAST_STAGES 8u

// Staging words the NoC reads from, one set per NIU (BRISC and NCRISC run at once). They live in this image, in L1.
static volatile u32 mcast_stage[2][MCAST_STAGES][4] __attribute__((aligned(16)));
static volatile EthHdr eth_hdr[2] __attribute__((aligned(64)));
static volatile u32 eth_ret[2][4] __attribute__((aligned(16)));

// Read (write = 0) or write `size` bytes between L1 `l1` and the external buffer whose u64 address is at `ext`
// (a kernel argument slot), plus `off`. tid == 0: synchronous; otherwise k_dma_wait(tid) completes it.
void k_dma(u32 off, const u32 *ext, u32 l1, u32 size, u32 tid, u32 write, u32 niu) {
  u32 sync = tid == 0;
  if (sync) tid = write ? TID_WR : TID_RD;
  u32 lo = ext[0] + off, hi = ext[1] + (lo < off), rot = read32(CORE_ID) >> 3;
  if (!noc_move_dram(niu, write, lo, hi, size, l1, tid, MAX_IN_FLIGHT, rot))
    noc_move(niu, write, lo, hi, 0, size, l1, tid, MAX_IN_FLIGHT, rot);
  if (sync) noc_wait(niu, tid, 1);
}

// Every read issued on `tid` has landed; writes (writes != 0): every write has left L1 (writes == 1, the source may be
// reused) or has also been acknowledged by its target (writes == 2). The command buffers going idle first makes sure
// the counters include the last request k_dma issued.
void k_dma_wait(u32 tid, u32 writes, u32 niu) {
  noc_wait_idle(CMD_BUF(niu, writes ? WRITE_BUF : READ_BUF));
  if (writes) wait_zero(OUTGOING(niu, tid));
  if (writes == 1) return;
  wait_zero(OUTSTANDING(niu, tid));
}

// `*addr += delta` on worker `coord`; returns once the atomic has left this core.
void k_atomic(u32 addr, u32 coord, u32 delta, u32 niu) {
  noc_atomic_add(niu, addr, coord, delta, TID_AT);
  wait_zero(OUTGOING(niu, TID_AT));
}

// Multicast `size` bytes (one burst) from `src` to `dst` on every tile of `rect` (start << 12 | end), then `val` to
// `flag` on the same VC and rectangle, so the flag lands after the payload. The value goes out through a ring of
// MCAST_STAGES words indexed by the value, so back-to-back multicasts of changing values (s + 1, s + 2, ...) never
// overwrite a word the NIU may not have read yet. flag == 0: send the payload only and return once the command buffer
// has taken it (the source must stay untouched until a later flagged multicast's wait).
void k_mcast(u32 rect, u32 src, u32 dst, u32 size, u32 val, u32 flag, u32 include_self, u32 niu) {
  volatile u32 *c = CMD_BUF(niu, MCAST_BUF);
  noc_wait_idle(c);
  c[TARG_LO] = src; c[TARG_MID] = 0; c[TARG_COORD] = noc_coord(niu);
  c[RET_LO] = dst; c[RET_MID] = 0; c[RET_COORD] = rect;
  c[PACKET_TAG] = TID_AT << 10;
  c[CTRL] = CTRL_WRITE | CTRL_BRCST_PACKET | STATIC_VC(4) | (include_self ? CTRL_BRCST_SRC_INCLUDE : 0);
  c[AT_LEN_BE] = size; c[AT_LEN_BE_1] = 0; c[BRCST_EXCLUDE] = 0;
  noc_send(c);
  if (!flag) return;   // payload only: the next multicast's flag (same VC, same tree) lands after it
  volatile u32 *stage = mcast_stage[niu][val & (MCAST_STAGES - 1)];
  stage[0] = val;
  fence();
  noc_wait_idle(c);
  c[TARG_LO] = (u32)stage; c[RET_LO] = flag; c[AT_LEN_BE] = 4;
  noc_send(c);
  wait_zero(OUTGOING(niu, TID_AT));
}

// Acked write of `size` bytes from L1 `src` to `dst` on tile `coord`, one burst at a time; returns once every byte
// is committed there.
static void put(u32 niu, u32 src, u32 dst, u32 coord, u32 size) {
  volatile u32 *c = CMD_BUF(niu, WRITE_BUF);
  noc_wait_idle(c);
  c[PACKET_TAG] = TID_WR << 10;
  for (u32 done = 0; done < size;) {
    u32 n = MIN(size - done, NOC_MAX_BURST);
    noc_wait_idle(c);
    c[TARG_LO] = src + done; c[RET_LO] = dst + done; c[RET_MID] = 0; c[RET_COORD] = coord; c[AT_LEN_BE] = n;
    noc_send(c);
    done += n;
  }
  noc_wait(niu, TID_WR, 1);
}

void k_put(u32 src, u32 dst, u32 size, u32 coord, u32 niu) { put(niu, src, dst, coord, size); }

// One word from `addr` on tile `coord` (through this NIU's return word).
static u32 read_word(u32 niu, u32 addr, u32 coord) {
  volatile u32 *c = CMD_BUF(niu, READ_BUF), *ret = eth_ret[niu];
  noc_wait_idle(c);
  c[PACKET_TAG] = TID_RD << 10;
  c[TARG_LO] = addr; c[TARG_MID] = 0; c[TARG_COORD] = coord; c[RET_LO] = (u32)ret; c[AT_LEN_BE] = 4;
  noc_send(c);
  noc_wait_idle(c);
  wait_zero(OUTSTANDING(niu, TID_RD));
  return ret[0];
}

// Non-posted `*addr += 1` on tile `coord`: returns the old value.
static u32 fetch_inc(u32 niu, u32 addr, u32 coord) {
  volatile u32 *c = CMD_BUF(niu, ATOMIC_BUF), *ret = eth_ret[niu];
  u32 before = read32(NOC_REGS(niu) + NOC_ATOMIC_RESP_RECEIVED);
  noc_wait_idle(c);
  c[TARG_LO] = addr; c[TARG_MID] = 0; c[TARG_COORD] = coord;
  c[RET_LO] = (u32)ret; c[RET_MID] = 0; c[RET_COORD] = noc_coord(niu);   // the old value comes back here
  c[PACKET_TAG] = TID_AT << 10;
  c[CTRL] = 1 | CTRL_RESP_MARKED | STATIC_VC(1);
  c[AT_LEN_BE] = 1 << 12 | 31 << 2; c[AT_LEN_BE_1] = 0; c[AT_DATA] = 1; c[BRCST_EXCLUDE] = 0;
  noc_send(c);
  while (read32(NOC_REGS(niu) + NOC_ATOMIC_RESP_RECEIVED) == before) {}
  fence();
  noc_wait_idle(c);
  c[CTRL] = 1 | STATIC_VC(1);
  return ret[0];
}

// Send an ETH_OP_* packet to another device through ERISC1's packet bridge, ETH_SLOT_BYTES of `src` at a time:
// claim a TX ring ticket, wait for a free slot, write the payload, then publish the header (seq = ticket + 1).
// The flag (if any) rides on the last chunk. dst_coord is a worker coord (PUT, ATOMIC) or a NoC0 rectangle (MCAST).
void k_eth_send(u32 op, u32 coord, u32 dst, u32 size, u32 src, u32 flag, u32 val, u32 niu) {
  u32 link = *(volatile unsigned short *)(ETH_LINK_COORDS + 2 * (read32(CORE_ID) % read32(ETH_LINK_COUNT)));
  volatile EthHdr *h = &eth_hdr[niu];
  h->op = op; h->dst_coord = coord; h->flag_val = val;
  do {
    u32 n = MIN(size, ETH_SLOT_BYTES);
    size -= n;
    h->dst_addr = dst; h->nbytes = n; h->flag_addr = size ? 0 : flag;
    u32 ticket = fetch_inc(niu, ETH_TX_TICKET, link);
    while (ticket - read_word(niu, ETH_TX_DONE, link) >= ETH_RING_SLOTS) {
      u32 spin = 64;
      __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(spin));
    }
    u32 slot = ticket & ETH_RING_MASK;
    if (n) put(niu, src, ETH_TX_DATA + slot * ETH_SLOT_BYTES, link, n);   // payload lands before the header publishes it
    h->seq = ticket + 1;
    fence();
    put(niu, (u32)h, ETH_TX_HDR + slot * ETH_HDR_BYTES, link, ETH_HDR_BYTES);
    src += n; dst += n;
  } while (size);
}

// `count` blocks of `nbytes` (a multiple of 4), `stride` apart, four loads in flight.
void k_l1_copy(u32 dst, u32 src, u32 nbytes, u32 count, u32 stride) {
  for (; count; count--, dst += stride, src += stride) {
    volatile u32 *d = (volatile u32 *)dst, *s = (volatile u32 *)src;
    u32 n = nbytes;
    for (; n >= 16; n -= 16, d += 4, s += 4) {
      u32 a = s[0], b = s[1], e = s[2], f = s[3];
      d[0] = a; d[1] = b; d[2] = e; d[3] = f;
    }
    for (; n; n -= 4) *d++ = *s++;
  }
}

void k_l1_zero(u32 dst, u32 nbytes, u32 count, u32 stride) {
  for (; count; count--, dst += stride) {
    volatile u32 *d = (volatile u32 *)dst;
    u32 n = nbytes;
    for (; n >= 16; n -= 16, d += 4) { d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0; }
    for (; n; n -= 4) *d++ = 0;
  }
}

// One fill of a shared stream: the same `rows` x `size` bytes (rows `stride` apart in the external buffer, starting at
// `off`) land in ring slot `l1` on every core of a group. The group's leader (NoC0 coord `leader`) reads them from DRAM
// and multicasts them to the group's rectangle (`rect`, NoC0, payload only, then the fill count as the arrival flag);
// the others wait for that count. Ring slots are reused: before refilling slot s the leader waits until every other
// member returned a credit for it, and each member returns the credit for a slot's previous fill when it fills it
// again (the CB reserve before this call has already waited for its own unpacker to free the slot). State, 16-byte
// words in the kernel control region (zero at launch): [0] fills done here, [1] arrival count, [2 + s] credits for s.
// mss = members << 24 | slots << 16 | stride / 64.  size_rows = size | rows << 24.
void k_stream_fill(const u32 *ext, u32 off, u32 l1, u32 size_rows, u32 state, u32 rect, u32 leader, u32 mss) {
  volatile u32 *st = (volatile u32 *)state;
  u32 members = mss >> 24, slots = mss >> 16 & 255, stride = (mss & 0xFFFF) * 64;
  u32 size = size_rows & 0xFFFFFF, rows = size_rows >> 24, n = st[0], slot = n % slots;
  if (noc_coord(0) != leader) {
    if (n >= slots) noc_atomic_add(0, state + 16 * (2 + slot), leader, 1, TID_AT);
    while (st[4] < n + 1) {}
  } else {
    if (n >= slots) while (st[4 * (2 + slot)] < (members - 1) * (n / slots)) {}
    u32 rot = read32(CORE_ID) >> 3;   // every row's read in flight at once, then one wait
    for (u32 r = 0; r < rows; r++) {
      u32 o = off + r * stride, lo = ext[0] + o, hi = ext[1] + (lo < o);
      if (!noc_move_dram(0, 0, lo, hi, size, l1 + r * size, TID_RD, MAX_IN_FLIGHT, rot))
        noc_move(0, 0, lo, hi, 0, size, l1 + r * size, TID_RD, MAX_IN_FLIGHT, rot);
    }
    noc_wait(0, TID_RD, 1);
    if (members > 1) {
      u32 total = rows * size;
      for (u32 done = 0; done < total;) {
        u32 len = MIN(total - done, NOC_MAX_BURST);
        done += len;
        if (done < total) k_mcast(rect, l1 + done - len, l1 + done - len, len, 0, 0, 0, 0);
        else k_mcast(rect, l1 + done - len, l1 + done - len, len, n + 1, state + 16, 0, 0);
      }
    }
  }
  st[0] = n + 1;
  fence();
}
