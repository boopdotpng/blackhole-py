#include "noc.h"

const unsigned short dram_ports[DRAM_BANKS][3] = DRAM_PORT_COORDS;
u32 dram_banks = DRAM_BANKS;

u32 noc_coord(u32 niu) { return read32(NODE_ID(niu)) & 0xFFF; }

COLD void noc_forget(void) {
  #pragma clang loop unroll(full)
  for (u32 niu = 0; niu < 2; niu++)
    #pragma clang loop unroll(full)
    for (u32 buf = 0; buf < 4; buf++) Q->limit[niu][buf] = Q->pushed[niu][buf];
}

// SYS-1419: the DRAM arbiter drops requests when both NoCs hit one bank endpoint at a high rate, so each endpoint belongs to one
// NoC: 0 to NoC0 (it is also CMFW's telemetry endpoint), 1 to NoC1, and 2 to whichever needs it more in this launch. A NoC with one
// endpoint a bank stops at about 420 GB/s of reads or 300 of writes, with two (by page) at about 500 and 430. Launches don't
// overlap, and the queue cores only use endpoints 0 and 1 (dram_port).
COLD void q_ports(u32 niu, u32 reads) {
  u32 half = (reads != 0) != niu ? 2 : niu;  // the endpoint of every other stripe of pages
  #pragma clang loop unroll(disable)
  for (u32 i = 0; i < 16; i++) Q->port[i] = dram_ports[i & 7][i >> 3 ? half : niu];
  Q->reads = reads;
}

COLD void q_init(u32 niu) {
  #pragma clang loop unroll(disable)
  for (u32 a = LOCAL_MEM; a < LOCAL_MEM + sizeof(Queue); a += 4) write32(a, 0);
  q_ports(niu, 0);
  u32 buf = niu ? WRITE_BUF : READ_BUF;
  Q->niu = niu;
  Q->cmd = (u32)CMD_BUF(niu, buf);
  Q->remote = Q->cmd + 4 * (niu ? RET_LO : TARG_LO);
  Q->local = Q->cmd + 4 * (niu ? TARG_LO : RET_LO);
  Q->count = &Q->pushed[niu][buf];
  Q->outstanding = OUTSTANDING(niu, QTID);
  Q->avail_shift = 8 * buf;
  Q->align = niu ? 15 : 63;
  u32 b = read32(DRAM_BANKS_ADDR);
  Q->banks = dram_banks = (b == 7 || b == 8) ? b : DRAM_BANKS;
}

COLD void noc_init(u32 niu) {
  write32(NOC_REGS(niu) + NOC_CLEAR_OUTSTANDING, 0xFFFF);  // system firmware leaves tid 0 counts behind
  volatile u32 *r = CMD_BUF(niu, READ_BUF), *w = CMD_BUF(niu, WRITE_BUF);
  volatile u32 *a = CMD_BUF(niu, ATOMIC_BUF), *m = CMD_BUF(niu, MCAST_BUF);
  u32 self = noc_coord(niu);
  r[TARG_MID] = 0; r[TARG_COORD] = self;
  r[RET_MID] = 0; r[RET_COORD] = self; r[CTRL] = CTRL_RESP_MARKED | STATIC_VC(1);
  w[TARG_MID] = w[RET_MID] = 0; w[TARG_COORD] = self; w[CTRL] = CTRL_WRITE | CTRL_RESP_MARKED | STATIC_VC(1);
  r[AT_LEN_BE_1] = w[AT_LEN_BE_1] = 0;
  r[AT_DATA] = w[AT_DATA] = 0;
  r[BRCST_EXCLUDE] = w[BRCST_EXCLUDE] = 0;
  a[TARG_MID] = 0; a[PACKET_TAG] = 1 << 10; a[CTRL] = 1 | STATIC_VC(1);
  a[AT_LEN_BE] = (1 << 12) | (31 << 2); a[AT_LEN_BE_1] = 0; a[AT_DATA] = 1; a[BRCST_EXCLUDE] = 0;
  m[TARG_MID] = m[RET_MID] = m[AT_LEN_BE_1] = m[AT_DATA] = m[BRCST_EXCLUDE] = 0;
  m[TARG_COORD] = self;
  write32(NOC_REGS(niu) + NOC_NIU_CFG_0, read32(NOC_REGS(niu) + NOC_NIU_CFG_0) | NIU_CFG_FIFO_EN);
  for (u32 b = 0; b < 4; b++) Q->limit[niu][b] = Q->pushed[niu][b];  // the first noc_issue reads CMD_BUF_AVAIL
}

// All tensor allocations use 4 KiB interleaved pages. Other addresses are a tile's L1 (TILE_ADDR) or pinned PCIe memory.
// The *_MID fields stay 0 between requests, so the DRAM paths needn't write them.
COLD void noc_move_tid(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 size, u32 local) {
  if (!size) return;
  if (write && size <= 16) readback((local + size - 1) & ~3u);  // MemoryOrdering.md: drain L1 store before NIU reads it
  u32 buf = write ? WRITE_BUF : READ_BUF, dram = hi >> 31;
  volatile u32 *c = CMD_BUF(niu, buf);
  c[PACKET_TAG] = tid << 10;
  while (size) {
    u32 remote = lo, mid = dram ? 0 : hi, coord = PCIE_COORD, chunk = MIN(size, NOC_MAX_BURST);
    if (is_tile(hi)) { mid = 0; coord = hi & 0xFFF; }
    if (dram) {
      u32 page = (lo >> 12) | ((hi & 0xFF) << 20), within = lo & 4095, off, bank;
#ifdef WORKER_LIB
      dram_page(page, Q->banks, &off, &bank);
      coord = DRAM_COORD(bank, page);
#else
      dram_page(page, dram_banks, &off, &bank);
      coord = dram_port(niu, bank);
#endif
      remote = off + within;
      chunk = MIN(size, 4096 - within);
    }
    if (cap) {
      fence();
      while (read32(OUTSTANDING(niu, tid)) >= cap) {}
    }
    if (write) { c[TARG_LO] = local; c[RET_LO] = remote; c[RET_MID] = mid; c[RET_COORD] = coord; }
    else { c[TARG_LO] = remote; c[TARG_MID] = mid; c[TARG_COORD] = coord; c[RET_LO] = local; }
    c[AT_LEN_BE] = chunk;
    noc_issue(niu, buf);
    local += chunk;
    size -= chunk;
    lo += chunk;
    hi += lo < chunk;
  }
  c[write ? RET_MID : TARG_MID] = 0;
}

COLD void noc_move(u32 flags, u32 lo, u32 hi, u32 offset, u32 size, u32 local) {
  u32 niu = flags & 1, write = (flags >> 1) & 1, tid = (flags >> 2) & 15, cap = flags >> 8;
  lo += offset;
  hi += lo < offset;
  noc_move_tid(niu, write, tid, cap, lo, hi, size, local);
}

COLD void noc_l1(u32 flags, u32 remote, u32 coord, u32 local, u32 size) {
  u32 niu = flags & 1, write = (flags >> 1) & 1, buf = write ? WRITE_BUF : READ_BUF;
  volatile u32 *c = CMD_BUF(niu, buf);
  c[PACKET_TAG] = (flags >> 2) << 10;
  if (write) { c[RET_MID] = 0; c[RET_COORD] = coord; }
  else { c[TARG_MID] = 0; c[TARG_COORD] = coord; }
  while (size) {
    u32 n = MIN(size, NOC_MAX_BURST);
    c[TARG_LO] = write ? local : remote;
    c[RET_LO] = write ? remote : local;
    c[AT_LEN_BE] = n;
    noc_issue(niu, buf);
    size -= n;
    local += n;
    remote += n;
  }
}

COLD void noc_wait(u32 niu, u32 tid, u32 acked) {
  noc_drain(niu, READ_BUF);
  noc_drain(niu, WRITE_BUF);
  wait_zero(OUTGOING(niu, tid));
  if (acked) wait_zero(OUTSTANDING(niu, tid));
}

// Synchronous NoC0 transfers (tid 0 reads, tid 5 writes)
COLD void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local) {
  noc_move(FLAGS(0, 0, 0, 0), lo, hi, offset, size, local);
  noc_wait(0, 0, 1);
}

COLD void noc_write(u32 lo, u32 hi, u32 local, u32 size) {
  noc_move(FLAGS(0, 1, 5, 0), lo, hi, 0, size, local);
  noc_wait(0, 5, 1);
}

// Posted `*remote += 1` on tile `coord`; constant fields are preconfigured in noc_init.
void noc_atomic_inc(u32 niu, u32 remote, u32 coord) {
  volatile u32 *c = CMD_BUF(niu, ATOMIC_BUF);
  c[TARG_LO] = remote; c[TARG_COORD] = coord;
  noc_issue(niu, ATOMIC_BUF);
}

// PKT_WAIT, PKT_SIGNAL and PKT_TIMESTAMP (hw.h). A NoC read keeps its address's offset in a 64-byte word and a write in a
// 16-byte word, so the u64 is staged at that offset in scratch (reads) or scratch + 64 (writes).
void queue_packet(const u32 *p, u32 scratch) {
  u32 lo = p[2], hi = p[3];
  if (p[0] == PKT_WAIT) {
    u32 stage = scratch + (lo & 63);
    for (;;) {
      noc_read(lo, hi, 0, 8, stage);
      u32 vlo = read32(stage), vhi = read32(stage + 4);
      if ((p[1] & 1) ? (vlo == p[4] && vhi == p[5]) : (vhi > p[5] || (vhi == p[5] && vlo >= p[4]))) return;
      spin(POLL_BACKOFF);
    }
  }
  if (p[0] == PKT_SIGNAL || p[0] == PKT_TIMESTAMP) {
    u32 stamp = p[0] == PKT_TIMESTAMP, stage = scratch + 64 + (lo & 15);
    if (stamp) timestamp(stage);
    else { write32(stage, p[4]); write32(stage + 4, p[5]); }
    fence();
    noc_write(lo, hi, stage, 8);
  }
}

// Retire the ring's command buffers in order: read each into `stage`, `chunk` bytes at a time, and run its packets. `idle`
// (if any) runs while the ring is empty.
NORETURN queue_run(u32 ring, u32 stage, u32 chunk, void (*packet)(const u32 *p), void (*idle)(void)) {
  write32(QUEUE_RPTR, 0);
  fence();
  write32(QUEUE_READY, 1);
  fence();
  for (u32 retired = 0;;) {
    while (read32(QUEUE_WPTR) == retired) {
      if (idle) idle();
      fence();
    }
    fence();
    u32 seq = ++retired, entry = ring + (seq % QUEUE_DEPTH) * QUEUE_ENTRY_BYTES;
    u32 lo = read32(entry), hi = read32(entry + 4), bytes = read32(entry + 8);
    for (u32 off = 0; off < bytes;) {
      u32 n = MIN(bytes - off, chunk);
      noc_read(lo, hi, off, n, stage);
      // An inline EXEC can straddle chunks. Refetch it whole at the start of the next aligned read.
      for (u32 at = 0; at < n;) {
        const u32 *p = (const u32 *)(stage + at);
        u32 len = p[0] == PKT_EXEC && p[1] > 32 ? (32 + p[1] + PKT_BYTES - 1) & -PKT_BYTES : PKT_BYTES;
        if (at + len > n) break;
        packet(p);
        at += len;
        off += len;
      }
    }
    fence();
    write32(QUEUE_RPTR, seq);
    fence();
  }
}

// Translate a virtual X or Y coordinate (0..31) to raw NoC coordinate using the NIU's own translation table.
// Hardware does not translate NOC_BRCST_EXCLUDE, so we translate the exclude corner once here (works on harvested grids too).
static u32 noc_raw_coord(u32 niu, u32 tab_off, u32 v) {
  return (read32(NOC_REGS(niu) + tab_off + (v / 6) * 4) >> ((v % 6) * 5)) & 31;
}

// Single multicast (or unicast for 1 worker) covering the first `workers` column-major workers.
// Routers in cols 8..9 and harvested cols are opted out via ROUTER_CFG_1 and forward packets cleanly;
// any partial trailing column uses NOC_BRCST_EXCLUDE to mask out the unused bottom-right tiles (e.g. CP and DMA).
void worker_rect(WorkerRect *r, u32 workers, u32 niu, u32 vc) {
  u32 cols = workers / GRID_ROWS, rows = workers % GRID_ROWS;
  u32 lo = (2u << 6) | 1u;
  if (!cols && rows <= 1) {
    r->coord = lo;
    r->ctrl = CTRL_WRITE | STATIC_VC(0);
    r->excl = 0;
    return;
  }
  u32 hi_x = noc_x(rows ? cols : cols - 1);
  u32 hi_y = cols ? 11u : (1u + rows);
  u32 hi = (hi_y << 6) | hi_x;
  r->coord = niu ? (hi << 12) | lo : (lo << 12) | hi;
  r->ctrl = CTRL_WRITE | CTRL_BRCST_PACKET | STATIC_VC(vc);
  if (cols && rows) {
    u32 rx = noc_raw_coord(niu, 0x118, hi_x), ry = noc_raw_coord(niu, 0x130, 2u + rows);
    u32 dir = niu ? 0u : 3u;  // NoC0 excludes >= (rx, ry); NoC1 excludes <= (rx, ry)
    r->excl = (rx << 8) | (ry << 14) | (dir << 20) | (1u << 22);
  } else r->excl = 0;
}

void broadcast_rect(const WorkerRect *r, u32 addr, u32 local, u32 size) {
  volatile u32 *c = CMD_BUF(0, MCAST_BUF);
  c[PACKET_TAG] = 2 << 10;
  c[TARG_LO] = local;
  c[RET_LO] = addr;
  c[AT_LEN_BE] = size;
  c[RET_COORD] = r->coord;
  c[CTRL] = r->ctrl;
  c[BRCST_EXCLUDE] = r->excl;
  noc_issue(0, MCAST_BUF);
}

void broadcast_workers(u32 addr, u32 local, u32 size, u32 workers) {
  WorkerRect r;
  worker_rect(&r, workers, 0, 4);
  broadcast_rect(&r, addr, local, size);
}
