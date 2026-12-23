// Dual-engine DMA core (engine 0 = BRISC on NoC0, engine 1 = NCRISC on NoC1).
#include "noc.hpp"
#include "link.hpp"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j _dma_boot\n");

namespace {

inline constexpr u32 NIU = DMA_ENGINE;
inline constexpr u32 DMA_CAP = 32;
constexpr u32 staging(u32 slot) { return DMA_STAGING + slot * DMA_BATCH; }
constexpr u32 rd_tid(u32 s)     { return 8 + s; }
constexpr u32 wr_tid(u32 s)     { return 8 + DMA_SLOTS + s; }
constexpr u32 src_tid(u32 s)    { return 1 + s; }

void dma_copy_parallel(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  constexpr u32 stride = 2 * DMA_BATCH, first = NIU * DMA_BATCH, base = NIU * DMA_SLOTS;
  if (first >= size) return;
  u32 chunks = (size - first + stride - 1) / stride;
  auto at = [](u32 i) { return first + i * stride; };
  auto issue_read = [&](u32 i) {
    noc_move(NIU, 0, rd_tid(i % DMA_SLOTS), DMA_CAP, src_lo, src_hi, at(i), min_v(size - at(i), DMA_BATCH), staging(base + i % DMA_SLOTS));
  };
  for (u32 i = 0; i < DMA_SLOTS - 1 && i < chunks; i++) issue_read(i);
  for (u32 i = 0; i < chunks; i++) {
    u32 ahead = i + DMA_SLOTS - 1;
    if (ahead < chunks) {
      if (i) noc_wait(NIU, wr_tid((i - 1) % DMA_SLOTS), 0);
      issue_read(ahead);
    }
    u32 s = i % DMA_SLOTS;
    noc_wait(NIU, rd_tid(s), 1);
    noc_move(NIU, 1, wr_tid(s), DMA_CAP, dst_lo, dst_hi, at(i), min_v(size - at(i), DMA_BATCH), staging(base + s));
  }
  for (u32 s = 0; s < DMA_SLOTS; s++) noc_wait(NIU, wr_tid(s), 1);
}

// DRAM source: BRISC reads into 4 staging slots, NCRISC writes them out in order.
void dma_copy_dram_src(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  u32 chunks = (size + DMA_BATCH - 1) / DMA_BATCH;
  if constexpr (NIU == 0) {
    auto issue = [&](u32 j) {
      noc_move(0, 0, src_tid(j & 3), DMA_CAP, src_lo, src_hi, j * DMA_BATCH, min_v(size - j * DMA_BATCH, DMA_BATCH), staging(j & 3));
    };
    u32 issued = 0;
    for (u32 i = 0; i < chunks; i++) {
      if (issued == i) {
        WAIT_SLOW(i - read32(DMA_PIPE_CONS) < 4);
        issue(issued++);
      }
      while (issued < chunks && issued < i + 4 && issued - read32(DMA_PIPE_CONS) < 4) issue(issued++);
      noc_wait(0, src_tid(i & 3), 1);
      write32(DMA_PIPE_PROD, i + 1);
      fence();
    }
  } else {
    for (u32 i = 0; i < chunks; i++) {
      WAIT_SLOW(read32(DMA_PIPE_PROD) > i);
      u32 at = i * DMA_BATCH, n = min_v(size - at, DMA_BATCH);
      noc_move(1, 1, 3, DMA_CAP, dst_lo, dst_hi, at, n, staging(i & 3));
      noc_wait(1, 3, 0);
      write32(DMA_PIPE_CONS, i + 1);
      fence();
    }
    noc_wait(1, 3, 1);
  }
}

void dma_copy_bytes(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  if constexpr (NIU == 0) {
    for (u32 at = 0; at < size;) {
      u32 n = min_v(size - at, DMA_BATCH - 64), rd = staging(0) + ((src_lo + at) & 63u), wr = staging(1) + ((dst_lo + at) & 15u);
      noc_move(0, 0, 1, DMA_CAP, src_lo, src_hi, at, n, rd);
      noc_wait(0, 1, 1);
      if (!((rd ^ wr) & 15u)) wr = rd;
      else {
        if ((rd | wr) & 3u) for (u32 i = 0; i < n; i++) write8(wr + i, read8(rd + i));
        else                for (u32 i = 0; i < n; i += 4) write32(wr + i, read32(rd + i));
        readback((wr + n - 1) & ~3u);
      }
      fence();
      noc_move(0, 1, 3, DMA_CAP, dst_lo, dst_hi, at, n, wr);
      noc_wait(0, 3, 1);
      at += n;
    }
  }
}

void dma_copy(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  if (!size) return;
  if ((dst_lo | src_lo) & 63u) dma_copy_bytes(dst_lo, dst_hi, src_lo, src_hi, size);
  else if (src_hi >> 31)       dma_copy_dram_src(dst_lo, dst_hi, src_lo, src_hi, size);
  else                         dma_copy_parallel(dst_lo, dst_hi, src_lo, src_hi, size);
}

inline constexpr u32 MAX_LINK_PEND = 8;
struct LinkPend { u32 eth, seq; };
LinkPend link_pend[MAX_LINK_PEND];
u32 link_n, link_seq, copies;

void drain_links() {
  for (u32 i = 0; i < link_n; i++) {
    do { noc_read(LINK_DONE, link_pend[i].eth, 0, 4, DMA_SCRATCH); } while (read32(DMA_SCRATCH) != link_pend[i].seq);
  }
  link_n = 0;
}

void hcq_copy(const u32 *p) {
  u32 seq = ++copies;
  write32(DMA_PIPE_PROD, 0);
  write32(DMA_PIPE_CONS, 0);
  for (u32 i = 0; i < 5; i++) write32(DMA_COPY_DESC + 4 * i, p[2 + i]);
  fence();
  write32(DMA_COPY_GO, seq);
  dma_copy(p[2], p[3], p[4], p[5], p[6]);
  WAIT_SLOW(read32(DMA_COPY_DONE) == seq);
}

constexpr u32 push_slot(u32 s) { return DMA_STAGING + (s & 7u) * 0x5000; }

// NCRISC (NoC1, dram_port 2): stream 16 KiB DRAM slots into push_slot(0..7) for dma0's NoC0 ERISC push.
[[maybe_unused]] void dma_pull_for_link(u32 lo, u32 hi, u32 size) {
  u32 slots = (size + LINK_BYTES - 1) / LINK_BYTES;
  u32 base_page = (lo >> 12) | ((hi & 255u) << 20);
  auto *rc = cmd_buf(1, READ_BUF);
  u32 issued = 0, rd_end[8] = {};
  for (u32 i = 0; i < slots; i++) {
    if (issued == i) WAIT_FAST(i - read32(DMA_PIPE_CONS) < 8);
    while (issued < slots && issued < i + 4 && issued - read32(DMA_PIPE_CONS) < 8) {
      u32 s = issued & 7u, at = issued * LINK_BYTES, n = min_v(size - at, LINK_BYTES), loc = push_slot(s);
      if (n == LINK_BYTES) {
        u32 page = base_page + (at >> 12);
        noc_room(1, READ_BUF, 4);
        rc->packet_tag = (8u + s) << 10;
        rc->at_len_be = 4096;
        #pragma clang loop unroll(full)
        for (u32 k = 0; k < 4; k++) {
          rc->targ_lo = dram_offset8(page + k);
          rc->targ_coord = dram_ports[dram_bank8(page + k)][2];
          rc->ret_lo = loc + 4096 * k;
          rc->cmd_ctrl = 1;
        }
        Q->pushed[1][READ_BUF] += 4;
        Q->limit[1][READ_BUF] = Q->pushed[1][READ_BUF];
      } else {
        noc_move(1, 0, 8u + s, 0, lo, hi, at, n, loc);
      }
      rd_end[s] = Q->pushed[1][READ_BUF];
      issued++;
    }
    u32 s = i & 7u;
    fence();
    while (!noc_initiated(1, READ_BUF, rd_end[s])) {}
    fence();
    wait_zero(outstanding_reg(1, 8u + s));
    write32(DMA_PIPE_PROD, i + 1);
    fence();
  }
}

// BRISC (NoC0): push slots read by dma1 into ERISC1's TX ring over NoC0 (disjoint from link 0 on NoC1 row y=1).
void dma_push_link(u32 eth_coord, u32 lo, u32 hi, u32 size) {
  u32 eth = tile_addr(eth_coord);
  noc_read(LINK_BOX, eth, 0, 16, DMA_SCRATCH);
  u32 first = read32(DMA_SCRATCH + 12);
  write32(DMA_LINK_CRED, 0);
  write32(DMA_PIPE_PROD, 0);
  write32(DMA_PIPE_CONS, 0);
  // Start NCRISC (dma1) pulling from DRAM on NoC1 (dram_port 2, row y=11).
  u32 copy_seq = ++copies;
  write32(DMA_COPY_DESC + 0, 0);
  write32(DMA_COPY_DESC + 4, 0);  // dst == 0 signals dma_pull_for_link
  write32(DMA_COPY_DESC + 8, lo);
  write32(DMA_COPY_DESC + 12, hi);
  write32(DMA_COPY_DESC + 16, size);
  fence();
  write32(DMA_COPY_GO, copy_seq);

  // Start ERISC1 in pushed TX mode.
  u32 req = ++link_seq;
  write32(DMA_SCRATCH + 0, 1u | (1u << 2));  // tx | pushed
  write32(DMA_SCRATCH + 4, noc_coord(1));
  write32(DMA_SCRATCH + 8, 0);
  write32(DMA_SCRATCH + 12, size);
  fence();
  noc_write(LINK_DESC, eth, DMA_SCRATCH, 16);
  write32(DMA_SCRATCH, req);
  noc_write(LINK_REQ, eth, DMA_SCRATCH, 4);
  link_pend[link_n++] = {eth, req};

  u32 slots = (size + LINK_BYTES - 1) / LINK_BYTES;
  auto *wc = cmd_buf(0, WRITE_BUF);
  u32 cons = 0, sent = 0, wr_end[8] = {};
  auto retire_writes = [&]() {
    while (cons < sent) {
      u32 ws = cons & 7u;
      fence();
      if (!noc_initiated(0, WRITE_BUF, wr_end[ws])) break;
      fence();
      if (read32(outgoing_reg(0, 8u + ws))) break;
      write32(DMA_PIPE_CONS, ++cons);
      fence();
    }
  };
  for (u32 i = 0; i < slots; i++) {
    while (read32(DMA_PIPE_PROD) <= i) { retire_writes(); fence(); }
    while (read32(DMA_LINK_CRED) <= i) { retire_writes(); fence(); }
    u32 s = i & 7u, seq = first + i, es = link_slot(seq), n = min_v(size - i * LINK_BYTES, LINK_BYTES);
    u32 loc = push_slot(s);
    write32(loc + LINK_BYTES + 0,  seq);
    write32(loc + LINK_BYTES + 4,  n);
    write32(loc + LINK_BYTES + 16, seq);
    write32(loc + LINK_BYTES + 32, seq);
    write32(loc + LINK_BYTES + 48, seq);
    readback(loc + LINK_BYTES + 48);
    noc_room(0, WRITE_BUF, 2);
    wc->packet_tag = (8u + s) << 10;
    wc->ret_coord = eth_coord;
    wc->targ_lo = loc;
    wc->ret_lo = link_tx(es);
    wc->at_len_be = n;
    wc->cmd_ctrl = 1;
    wc->targ_lo = loc + LINK_BYTES;
    wc->ret_lo = link_ready(es);
    wc->at_len_be = 64;
    wc->cmd_ctrl = 1;
    Q->pushed[0][WRITE_BUF] += 2;
    Q->limit[0][WRITE_BUF] = Q->pushed[0][WRITE_BUF];
    wr_end[s] = Q->pushed[0][WRITE_BUF];
    sent = i + 1;
    retire_writes();
  }
  while (cons < slots) { retire_writes(); fence(); }
  for (u32 s = 0; s < 8; s++) noc_wait(0, 8u + s, 1);
  WAIT_FAST(read32(DMA_COPY_DONE) == copy_seq);
}

void hcq_link(const u32 *p) {
  if (p[4]) {
    u32 eth = tile_addr(p[5]);
    if (link_n == MAX_LINK_PEND) drain_links();
    for (u32 i = 0; i < link_n; i++) if (link_pend[i].eth == eth) { drain_links(); break; }
    // On a multi-link transmit wave, push the final link over NoC0 from DMA core so two ERISC1s
    // on row y=1 don't share the single NoC1 horizontal link (85 GB/s ceiling -> ~97 GB/s).
    if (link_n && (p[1] & 1u) && !(p[1] & 2u) && dram_banks == 8 && (p[3] >> 31) && !(p[2] & 4095u) && p[4] >= LINK_BYTES) {
      dma_push_link(p[5], p[2], p[3], p[4]);
      drain_links();
      return;
    }
    u32 seq = ++link_seq;
    for (u32 i = 0; i < 4; i++) write32(DMA_SCRATCH + i * 4, p[i + 1]);
    fence();
    noc_write(LINK_DESC, eth, DMA_SCRATCH, 16);
    write32(DMA_SCRATCH, seq);
    noc_write(LINK_REQ, eth, DMA_SCRATCH, 4);
    link_pend[link_n++] = {eth, seq};
  }
  if (!(p[1] & 2u)) drain_links();
}

[[maybe_unused]] void packet(const u32 *p) {
  if (link_n && p[0] != PKT_LINK) drain_links();
  if (p[0] == PKT_COPY)      hcq_copy(p);
  else if (p[0] == PKT_LINK) hcq_link(p);
  else                       queue_packet(p, DMA_SCRATCH);
}

}  // namespace

extern "C" NORETURN _dma_boot() {
  configure_csr(0);
  if constexpr (NIU == 0) invalidate_icache();
  u32 b = read32(DRAM_BANKS_ADDR);
  dram_banks = (b == 7 || b == 8) ? b : DRAM_BANKS;
  noc_init(NIU);
  if constexpr (NIU == 1) {
    write32(DMA_NCRISC_SYNC, 2);
    fence();
    for (u32 seq = 0;;) {
      u32 go;
      WAIT_SLOW((go = read32(DMA_COPY_GO)) != seq);
      seq = go;
      u32 d0 = read32(DMA_COPY_DESC + 0), d1 = read32(DMA_COPY_DESC + 4), d2 = read32(DMA_COPY_DESC + 8),
          d3 = read32(DMA_COPY_DESC + 12), d4 = read32(DMA_COPY_DESC + 16);
      if (!(d0 | d1)) dma_pull_for_link(d2, d3, d4);
      else if (!((d0 | d2) & 63u)) dma_copy(d0, d1, d2, d3, d4);
      fence();
      write32(DMA_COPY_DONE, seq);
    }
  } else {
    write32(DMA_NCRISC_SYNC, 0);
    write32(DMA_COPY_GO, 0);
    write32(DMA_COPY_DONE, 0);
    write32(NCRISC_RESET_PC, DMA_NCRISC_BASE);
    write32(NCRISC_RESET_PC_OVERRIDE, 1);
    fence();
    write32(SOFT_RESET, RESET_ALL & ~(RESET_BRISC | RESET_NCRISC));
    WAIT_FAST(read32(DMA_NCRISC_SYNC) == 2);
    write32(QUEUE_ABI, FW_ABI_VERSION);
    queue_run(DMA_RING, DMA_CMDBUF_STAGE, DMA_CMDBUF_CHUNK, packet);
  }
}
