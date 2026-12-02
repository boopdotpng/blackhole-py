// Resident ERISC1 transparent NoC-over-Ethernet packet bridge.
//
// ERISC0 keeps the vendor base firmware untouched; ERISC1 uses only TT-Link TX queue 2 (already configured
// by base firmware in TT-link mode) and NoC1 for local delivery so it never collides with ERISC0 or worker NoC0.
//
// Workers enqueue cross-device packets (ETH_OP_PUT / ETH_OP_MCAST / ETH_OP_ATOMIC) into a lock-free 64-slot x 2 KiB
// TX ring via NoC atomic INCR_GET on ETH_TX_TICKET. ERISC1 coalesces contiguous ready slots (up to 16 slots = 32 KiB)
// into a single TXQ2 burst to the peer ERISC1's RX ring, delivers incoming RX packets directly into local worker L1
// (pipelining consecutive PUT writes before their completion atomics), and handles CP pre-launch sync barriers.
#include "noc.h"

#define ETH_NOC        1u
#define TXQ(off)       (0xFFB90000u + 2u * 0x1000u + (off))
#define TXQ_CMD        0x04u
#define TXQ_STATUS     0x08u
#define TXQ_SRC        0x14u
#define TXQ_SIZE       0x18u
#define TXQ_DST        0x1Cu
#define CMD_DATA       (1u << 1)
#define MAX_COALESCE   16u   // 16 x 2 KiB = 32 KiB max proven TXQ2 burst

typedef struct {
  u32 op;
  u32 dst_coord;
  u32 dst_addr;
  u32 nbytes;
  u32 flag_addr;
  u32 flag_val;
  u32 pad[9];
  u32 seq;
} EthHdr;

_Static_assert(sizeof(EthHdr) == ETH_HDR_BYTES, "EthHdr size mismatch");

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(ETH_STACK_TOP)
        "j eth_main\n");

INLINE void txq_wait(void) {  // BH-55: touch CMD before polling STATUS.cmd_ongoing (bit 16)
  do { (void)read32(TXQ(TXQ_CMD)); } while ((read32(TXQ(TXQ_STATUS)) >> 16) & 1u);
}

INLINE void txq_send(u32 src, u32 dst, u32 len) {
  txq_wait();
  write32(TXQ(TXQ_SRC), src);
  write32(TXQ(TXQ_DST), dst);
  write32(TXQ(TXQ_SIZE), len);
  write32(TXQ(TXQ_CMD), CMD_DATA);
}

INLINE volatile EthHdr *hdr_tx(u32 slot) { return (volatile EthHdr *)(ETH_TX_HDR + slot * ETH_HDR_BYTES); }
INLINE volatile EthHdr *hdr_rx(u32 slot) { return (volatile EthHdr *)(ETH_RX_HDR + slot * ETH_HDR_BYTES); }

static u32 eth_self_coord;

static void eth_noc_init(void) {
  write32(NOC_REGS(ETH_NOC) + NOC_CLEAR_OUTSTANDING, 0xFFFF);
  eth_self_coord = read32(NODE_ID(ETH_NOC)) & 0xFFFu;
  volatile u32 *w = CMD_BUF(ETH_NOC, WRITE_BUF);
  w[TARG_MID] = 0; w[TARG_COORD] = eth_self_coord;
  w[CTRL] = CTRL_WRITE | CTRL_RESP_MARKED | STATIC_VC(1);
  w[PACKET_TAG] = 2u << 10;
  w[AT_LEN_BE_1] = 0; w[AT_DATA] = 0; w[BRCST_EXCLUDE] = 0;

  volatile u32 *m = CMD_BUF(ETH_NOC, MCAST_BUF);
  m[TARG_MID] = 0; m[TARG_COORD] = eth_self_coord;
  m[PACKET_TAG] = 3u << 10;
  m[AT_LEN_BE_1] = 0; m[AT_DATA] = 0; m[BRCST_EXCLUDE] = 0;

  volatile u32 *a = CMD_BUF(ETH_NOC, ATOMIC_BUF);
  a[TARG_MID] = 0; a[PACKET_TAG] = 1u << 10;
  a[RET_LO] = ETH_ATOMIC_RET; a[RET_MID] = 0; a[RET_COORD] = eth_self_coord;
  a[CTRL] = 1u | CTRL_RESP_MARKED | STATIC_VC(1);
  a[AT_LEN_BE] = (1u << 12) | (31u << 2);
  a[AT_LEN_BE_1] = 0; a[BRCST_EXCLUDE] = 0;
  fence();
}

INLINE void eth_wait_cmd(volatile u32 *c) { while (c[CMD_CTRL]) {} }

static void eth_issue_write(u32 local_src, u32 remote_dst, u32 coord, u32 nbytes) {
  while (read32(OUTSTANDING(ETH_NOC, 2)) >= 16u) {}
  volatile u32 *w = CMD_BUF(ETH_NOC, WRITE_BUF);
  eth_wait_cmd(w);
  w[TARG_LO] = local_src;
  w[RET_LO] = remote_dst;
  w[RET_MID] = 0;
  w[RET_COORD] = coord;
  w[AT_LEN_BE] = nbytes;
  fence();
  w[CMD_CTRL] = 1;
  fence();
}

static void eth_wait_writes(void) {
  eth_wait_cmd(CMD_BUF(ETH_NOC, WRITE_BUF));
  while (read32(OUTGOING(ETH_NOC, 2))) {}
  while (read32(OUTSTANDING(ETH_NOC, 2))) {}
  fence();
}

static void eth_atomic_issue(u32 remote_addr, u32 coord, u32 delta) {
  volatile u32 *a = CMD_BUF(ETH_NOC, ATOMIC_BUF);
  eth_wait_cmd(a);
  a[TARG_LO] = remote_addr;
  a[TARG_COORD] = coord;
  a[AT_DATA] = delta;
  fence();
  a[CMD_CTRL] = 1;
  fence();
}

static void eth_atomic_wait(u32 before, u32 count) {
  eth_wait_cmd(CMD_BUF(ETH_NOC, ATOMIC_BUF));
  while ((u32)(read32(NOC_REGS(ETH_NOC) + NOC_ATOMIC_RESP_RECEIVED) - before) < count) {}
  fence();
}

static void eth_atomic_add(u32 remote_addr, u32 coord, u32 delta) {
  u32 before = read32(NOC_REGS(ETH_NOC) + NOC_ATOMIC_RESP_RECEIVED);
  eth_atomic_issue(remote_addr, coord, delta);
  eth_atomic_wait(before, 1u);
}

static void eth_mcast_write(u32 local_src, u32 remote_dst, u32 phys_rect, u32 nbytes) {
  u32 c0 = (phys_rect >> 12) & 0xFFFu, c1 = phys_rect & 0xFFFu;
  u32 brcst = c0 != c1;
  // NoC1 traverses in the opposite direction of NoC0, so its multicast starts at the far corner (c1).
  u32 mcoord = brcst ? ((ETH_NOC == 1u) ? ((c1 << 12) | c0) : phys_rect) : c0;
  volatile u32 *m = CMD_BUF(ETH_NOC, MCAST_BUF);
  eth_wait_cmd(m);
  m[TARG_LO] = local_src;
  m[RET_LO] = remote_dst;
  m[RET_MID] = 0;
  m[RET_COORD] = mcoord;
  m[CTRL] = CTRL_WRITE | (brcst ? CTRL_BRCST_PACKET : 0u) | STATIC_VC(4);
  m[AT_LEN_BE] = nbytes;
  fence();
  m[CMD_CTRL] = 1;
  fence();
}

static void eth_mcast_flush(void) {
  eth_wait_cmd(CMD_BUF(ETH_NOC, MCAST_BUF));
  while (read32(OUTGOING(ETH_NOC, 3))) {}
  fence();
}

static void drain_rx_batch(u32 from, u32 to) {
  u32 i = from;
  u32 at_before = read32(NOC_REGS(ETH_NOC) + NOC_ATOMIC_RESP_RECEIVED), at_count = 0u;
  while (i != to) {
    volatile EthHdr *h = hdr_rx(i & ETH_RING_MASK);
    u32 op = h->op;
    if (op == ETH_OP_PUT) {
      // Pipeline consecutive PUT data writes on NoC1, wait once for all acks, then pipeline all completion atomics.
      u32 run_end = i;
      u32 has_write = 0;
      while (run_end != to && hdr_rx(run_end & ETH_RING_MASK)->op == ETH_OP_PUT) {
        volatile EthHdr *p = hdr_rx(run_end & ETH_RING_MASK);
        if (p->nbytes) {
          eth_issue_write(ETH_RX_DATA + (run_end & ETH_RING_MASK) * ETH_SLOT_BYTES,
                          p->dst_addr, p->dst_coord, p->nbytes);
          has_write = 1;
        }
        run_end++;
      }
      if (has_write) eth_wait_writes();
      for (u32 k = i; k != run_end; k++) {
        volatile EthHdr *p = hdr_rx(k & ETH_RING_MASK);
        if (p->flag_addr) {
          eth_atomic_issue(p->flag_addr, p->dst_coord, p->flag_val);
          at_count++;
        }
      }
      i = run_end;
    } else if (op == ETH_OP_MCAST) {
      u32 s = i & ETH_RING_MASK;
      if (h->nbytes) eth_mcast_write(ETH_RX_DATA + s * ETH_SLOT_BYTES, h->dst_addr, h->dst_coord, h->nbytes);
      if (h->flag_addr) {
        eth_mcast_flush();
        write32(ETH_MCAST_STAGE, h->flag_val);
        fence();
        eth_mcast_write(ETH_MCAST_STAGE, h->flag_addr, h->dst_coord, 4u);
      }
      eth_mcast_flush();
      i++;
    } else if (op == ETH_OP_ATOMIC) {
      if (h->flag_addr) {
        eth_atomic_issue(h->flag_addr, h->dst_coord, h->flag_val);
        at_count++;
      }
      i++;
    } else {
      i++;
    }
  }
  // Ensure every non-posted atomic issued above has completed before advancing credits.
  if (at_count) eth_atomic_wait(at_before, at_count);
}

// Forward contiguous ready TX ring slots over TT-Link TXQ2 (data burst, header burst, then the RX_WPTR doorbell;
// TXQ2 delivers in order, so the peer never sees a write pointer before the slots it covers).
static u32 forward_tx(u32 tx_tail) {
  u32 avail = ETH_RING_SLOTS - (tx_tail - read32(ETH_PEER_RX_DONE));
  if (avail == 0u) return tx_tail;
  u32 s0 = tx_tail & ETH_RING_MASK;
  if (hdr_tx(s0)->seq != tx_tail + 1u) return tx_tail;
  u32 max_n = MIN(avail, ETH_RING_SLOTS - s0);
  if (max_n > MAX_COALESCE) max_n = MAX_COALESCE;
  u32 n = 1u, any_data = 0u;
  while (n < max_n && hdr_tx(s0 + n)->seq == tx_tail + n + 1u) n++;
  fence();
  for (u32 k = 0u; k < n; k++) {
    if (hdr_tx(s0 + k)->nbytes > 0u) { any_data = 1u; break; }
  }
  if (any_data) {
    u32 dbytes = (n == 1u) ? ((hdr_tx(s0)->nbytes + 15u) & ~15u) : (n * ETH_SLOT_BYTES);
    u32 doff = s0 * ETH_SLOT_BYTES;
    txq_send(ETH_TX_DATA + doff, ETH_RX_DATA + doff, dbytes);
  }
  u32 hoff = s0 * ETH_HDR_BYTES;
  txq_send(ETH_TX_HDR + hoff, ETH_RX_HDR + hoff, n * ETH_HDR_BYTES);
  tx_tail += n;
  write32(ETH_STAT_TX_PKTS, tx_tail);
  fence();
  return tx_tail;
}

NORETURN eth_main(void) {
  // Disable Blackhole's non-snooped L1 data cache (bit 3) and relaxed load/store ordering (bit 0) on ERISC1,
  // matching tt-metal's configure_l1_data_cache(). Otherwise wrapped ETH_TX_HDR / ETH_RX_HDR reads return stale
  // headers from 64 slots earlier.
  fence();
  CFG0_SET(8u | 1u);
  fence();
  eth_noc_init();
  u32 tx_tail = 0, rx_head = 0, rx_credit_sent = 0;
  u32 barrier_local = 0, barrier_done = 0;
  write32(ETH_SELF_COORD, read32(NODE_ID(0)) & 0xFFFu);  // what workers and the CP address us by
  fence();
  write32(ETH_MAGIC_ADDR, ETH_MAGIC);
  fence();

  for (u32 hb = 0;; hb++) {
    write32(ETH_HEARTBEAT, hb);
    fence();

    // Publish peer's drained RX count as TX_DONE so workers never overwrite a TX slot while TXQ2 may still resend it.
    u32 peer_done = read32(ETH_PEER_RX_DONE);
    write32(ETH_TX_DONE, peer_done);

    // 1. Forward ready TX slots
    tx_tail = forward_tx(tx_tail);

    // 2. Deliver incoming RX ring slots (detected via in-header seq, no separate WPTR packet) and return credit.
    u32 rx_wptr = rx_head;
    while ((rx_wptr - rx_head) < ETH_RING_SLOTS && hdr_rx(rx_wptr & ETH_RING_MASK)->seq == rx_wptr + 1u) rx_wptr++;
    if (rx_head != rx_wptr) {
      fence();
      write32(ETH_RX_WPTR, rx_wptr);
      drain_rx_batch(rx_head, rx_wptr);
      rx_head = rx_wptr;
      write32(ETH_STAT_RX_PKTS, rx_head);
      if (rx_head != rx_credit_sent) {
        txq_wait();
        write32(ETH_RX_DONE_SRC, rx_head);
        fence();
        txq_send(ETH_RX_DONE_SRC, ETH_PEER_RX_DONE, 16u);
        rx_credit_sent = rx_head;
      }
    }

    // 3. Pre-launch CP barrier.
    u32 breq = read32(ETH_BARRIER_REQ);
    if (breq != barrier_local && tx_tail == read32(ETH_TX_TICKET)) {
      txq_wait();
      write32(ETH_BARRIER_SRC, breq);
      fence();
      txq_send(ETH_BARRIER_SRC, ETH_PEER_BARRIER, 16u);
      barrier_local = breq;
    }
    if (barrier_local != barrier_done && read32(ETH_PEER_BARRIER) != barrier_done) {
      fence();
      if (hdr_rx(rx_head & ETH_RING_MASK)->seq != rx_head + 1u) {
        barrier_done++;
        write32(ETH_STAT_BARRIERS, barrier_done);
        u32 cp = read32(ETH_CP_COORD);
        if (cp) eth_atomic_add(CP_ETH_BARRIER_DONE, cp, 1u);
      }
    }
  }
}
