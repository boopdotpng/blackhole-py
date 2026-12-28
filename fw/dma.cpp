// Dual-engine DMA core (engine 0 = BRISC on NoC0, engine 1 = NCRISC on NoC1).
#include "noc.hpp"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j _dma_boot\n");

namespace {

inline constexpr u32 NIU = DMA_ENGINE;
inline constexpr u32 DMA_CAP = 32;

// Each engine owns four slots and every other batch of an aligned host copy.
static_assert(DMA_STAGING + 2 * DMA_SLOTS * DMA_BATCH <= L1_SIZE);
constexpr bool copy_unaligned(u32 dst, u32 src) { return (dst | src) & 63u; }
constexpr u32 parallel_offset(u32 engine, u32 i) { return (2 * i + engine) * DMA_BATCH; }
constexpr u32 parallel_chunks(u32 engine, u32 size) {
  const u32 first = parallel_offset(engine, 0), stride = 2 * DMA_BATCH;
  return first < size ? (size - first + stride - 1) / stride : 0;
}
constexpr bool single_engine(u32 dst, u32 src, u32 src_hi, u32 size) {
  return copy_unaligned(dst, src) || (!(src_hi >> 31) && size <= DMA_BATCH - 64);
}
constexpr u32 staging(u32 slot) { return DMA_STAGING + slot * DMA_BATCH; }
constexpr u32 rd_tid(u32 s)     { return 8 + s; }
constexpr u32 wr_tid(u32 s)     { return 8 + DMA_SLOTS + s; }

void dma_copy_parallel(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  constexpr u32 base = NIU * DMA_SLOTS;
  if (parallel_offset(NIU, 0) >= size) return;
  const u32 chunks = parallel_chunks(NIU, size);
  auto at = [](u32 i) { return parallel_offset(NIU, i); };
  auto issue_read = [&](u32 i) {
    u32 s = i % DMA_SLOTS;
    noc_move(NIU, 0, rd_tid(s), DMA_CAP, src_lo, src_hi, at(i), min_v(size - at(i), DMA_BATCH), staging(base + s));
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
    for (u32 i = 0, issued = 0; i < chunks; i++) {
      if (issued == i) WAIT_SLOW(i - read32(DMA_PIPE_CONS) < DMA_SLOTS);
      for (; issued < chunks && issued - read32(DMA_PIPE_CONS) < DMA_SLOTS; issued++) {
        u32 s = issued % DMA_SLOTS, at = issued * DMA_BATCH;
        noc_move(0, 0, 1 + s, DMA_CAP, src_lo, src_hi, at, min_v(size - at, DMA_BATCH), staging(s));
      }
      noc_wait(0, 1 + i % DMA_SLOTS, 1);
      write32(DMA_PIPE_PROD, i + 1);
      fence();
    }
  } else {
    for (u32 i = 0; i < chunks; i++) {
      WAIT_SLOW(read32(DMA_PIPE_PROD) > i);
      u32 at = i * DMA_BATCH, n = min_v(size - at, DMA_BATCH);
      noc_move(1, 1, 3, DMA_CAP, dst_lo, dst_hi, at, n, staging(i % DMA_SLOTS));
      noc_wait(1, 3, 0);
      write32(DMA_PIPE_CONS, i + 1);
      fence();
    }
    noc_wait(1, 3, 1);
  }
}

[[maybe_unused]] void dma_copy_bytes(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  if constexpr (NIU == 0) {
    for (u32 at = 0; at < size;) {
      u32 n = min_v(size - at, DMA_BATCH - 64), rd = staging(0) + ((src_lo + at) & 63u), wr = staging(1) + ((dst_lo + at) & 15u);
      noc_move(0, 0, 1, DMA_CAP, src_lo, src_hi, at, n, rd);
      noc_wait(0, 1, 1);
      if (!((rd ^ wr) & 15u)) wr = rd;
      else { copy_l1(wr, rd, n); readback((wr + n - 1) & ~3u); }
      fence();
      noc_move(0, 1, 3, DMA_CAP, dst_lo, dst_hi, at, n, wr);
      noc_wait(0, 3, 1);
      at += n;
    }
  }
}

void dma_copy(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  if (!size) return;
  if (src_hi >> 31) dma_copy_dram_src(dst_lo, dst_hi, src_lo, src_hi, size);
  else dma_copy_parallel(dst_lo, dst_hi, src_lo, src_hi, size);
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

u32 start_copy(u32 dst_lo, u32 dst_hi, u32 src_lo, u32 src_hi, u32 size) {
  write32(DMA_PIPE_PROD, 0);
  write32(DMA_PIPE_CONS, 0);
  write_words(DMA_COPY_DESC, dst_lo, dst_hi, src_lo, src_hi, size);
  fence();
  write32(DMA_COPY_GO, ++copies);
  return copies;
}

void hcq_copy(const CopyPkt &p) {
  if (single_engine(p.dst_lo, p.src_lo, p.src_hi, p.bytes))
    return dma_copy_bytes(p.dst_lo, p.dst_hi, p.src_lo, p.src_hi, p.bytes);
  u32 seq = start_copy(p.dst_lo, p.dst_hi, p.src_lo, p.src_hi, p.bytes);
  dma_copy(p.dst_lo, p.dst_hi, p.src_lo, p.src_hi, p.bytes);
  WAIT_SLOW(read32(DMA_COPY_DONE) == seq);
}

void start_link(u32 eth, u32 flags, u32 lo, u32 hi, u32 size) {
  write_words(DMA_SCRATCH, flags, lo, hi, size);
  fence();
  noc_write(LINK_DESC, eth, DMA_SCRATCH, 16);
  write32(DMA_SCRATCH, ++link_seq);
  noc_write(LINK_REQ, eth, DMA_SCRATCH, 4);
  link_pend[link_n++] = {eth, link_seq};
}

constexpr u32 push_slot(u32 s) { return DMA_STAGING + s * 0x5000; }

// NCRISC (NoC1, dram_port 2): stream 16 KiB DRAM slots into push_slot(0..7) for dma0's NoC0 ERISC push.
[[maybe_unused]] void dma_pull_for_link(u32 lo, u32 hi, u32 size) {
  u32 slots = link_count(size);
  u32 base_page = (lo >> 12) | ((hi & 255u) << 20);
  u32 issued = 0, rd_end[LINK_SLOTS] = {};
  for (u32 i = 0; i < slots; i++) {
    if (issued == i) WAIT_FAST(i - read32(DMA_PIPE_CONS) < LINK_SLOTS);
    while (issued < slots && issued < i + 4 && issued - read32(DMA_PIPE_CONS) < LINK_SLOTS) {
      u32 s = link_slot(issued), at = issued * LINK_BYTES, n = min_v(size - at, LINK_BYTES), loc = push_slot(s);
      if (n == LINK_BYTES) move_link_pages<READ_BUF, 2>(8u + s, base_page + (at >> 12), loc);
      else noc_move(1, 0, 8u + s, 0, lo, hi, at, n, loc);
      rd_end[s] = NOC_FIFO[1][READ_BUF].pushed;
      issued++;
    }
    u32 s = link_slot(i);
    noc_wait_tid(1, READ_BUF, 8u + s, rd_end[s]);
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
  // A zero destination tells NCRISC to feed the link instead of copying to memory.
  u32 copy_seq = start_copy(0, 0, lo, hi, size);
  start_link(eth, LINK_TX | LINK_PUSHED, noc_coord(1), 0, size);

  u32 slots = link_count(size);
  auto *wc = cmd_buf(0, WRITE_BUF);
  u32 cons = 0, sent = 0, wr_end[LINK_SLOTS] = {};
  auto retire_writes = [&]() {
    while (cons < sent) {
      u32 ws = link_slot(cons);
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
    u32 s = link_slot(i), seq = first + i, es = link_slot(seq), n = min_v(size - i * LINK_BYTES, LINK_BYTES);
    u32 loc = push_slot(s);
    write32(loc + LINK_BYTES + 4, n);
    for (u32 off = 0; off < 64; off += 16) write32(loc + LINK_BYTES + off, seq);
    readback(loc + LINK_BYTES + 48);
    noc_room(0, WRITE_BUF, 2);
    wc->packet_tag = (8u + s) << 10;
    wc->ret.coord = eth_coord;
    wc->set_range(loc, link_tx(es), n);
    wc->cmd_ctrl = 1;
    wc->set_range(loc + LINK_BYTES, link_ready(es), 64);
    wc->cmd_ctrl = 1;
    NOC_FIFO[0][WRITE_BUF].commit(2);
    wr_end[s] = NOC_FIFO[0][WRITE_BUF].pushed;
    sent = i + 1;
    retire_writes();
  }
  while (cons < slots) { retire_writes(); fence(); }
  for (u32 s = 0; s < LINK_SLOTS; s++) noc_wait(0, 8u + s, 1);
  WAIT_FAST(read32(DMA_COPY_DONE) == copy_seq);
}

void hcq_link(const LinkPkt &p) {
  const u32 flags = p.flags, lo = p.addr_lo, hi = p.addr_hi, size = p.bytes, coord = p.coord;
  if (size) {
    u32 eth = tile_addr(coord);
    if (link_n == MAX_LINK_PEND) drain_links();
    for (u32 i = 0; i < link_n; i++) if (link_pend[i].eth == eth) { drain_links(); break; }
    // Push the last TX over NoC0 so two ERISCs on row 1 don't share one NoC1 wire.
    bool last_tx = link_n && (flags & LINK_TX) && !(flags & LINK_ASYNC);
    if (last_tx && dram_banks == 8 && (hi >> 31) && !(lo & 4095u) && size >= LINK_BYTES)
      dma_push_link(coord, lo, hi, size);
    else start_link(eth, flags, lo, hi, size);
  }
  if (!(flags & LINK_ASYNC)) drain_links();
}

[[maybe_unused]] void packet(PacketView p) {
  if (link_n && p.opcode() != PKT_LINK) drain_links();
  if (p.opcode() == PKT_COPY)      hcq_copy(p.as<CopyPkt>());
  else if (p.opcode() == PKT_LINK) hcq_link(p.as<LinkPkt>());
  else                             queue_packet(p.as<SyncPkt>(), DMA_SCRATCH);
}

}  // namespace

extern "C" NORETURN _dma_boot() {
  configure_csr(0);
  if constexpr (NIU == 0) invalidate_icache();
  dram_banks = bank_count();
  noc_init(NIU);
  if constexpr (NIU == 1) {
    write32(DMA_NCRISC_SYNC, 2);
    fence();
    for (u32 seq = 0;;) {
      u32 go;
      WAIT_SLOW((go = read32(DMA_COPY_GO)) != seq);
      seq = go;
      u32 dst_lo = read32(DMA_COPY_DESC), dst_hi = read32(DMA_COPY_DESC + 4);
      u32 src_lo = read32(DMA_COPY_DESC + 8), src_hi = read32(DMA_COPY_DESC + 12), size = read32(DMA_COPY_DESC + 16);
      if (!(dst_lo | dst_hi)) dma_pull_for_link(src_lo, src_hi, size);
      else if (!copy_unaligned(dst_lo, src_lo)) dma_copy(dst_lo, dst_hi, src_lo, src_hi, size);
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
    queue_run<Engine::Copy>(packet);
  }
}
