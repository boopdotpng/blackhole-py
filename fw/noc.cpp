#include "noc.hpp"

extern "C" {
COLD void *memcpy(void *dst, const void *src, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  const auto *s = static_cast<const u8 *>(src);
  if (!((reinterpret_cast<uintptr_t>(d) ^ reinterpret_cast<uintptr_t>(s)) & 3u)) {
    while (n && (reinterpret_cast<uintptr_t>(d) & 3u)) { *d++ = *s++; --n; __asm__ volatile("" ::: "memory"); }
    while (n >= 4) { *reinterpret_cast<u32 *>(d) = *reinterpret_cast<const u32 *>(s); d += 4; s += 4; n -= 4; __asm__ volatile("" ::: "memory"); }
  }
  while (n--) { *d++ = *s++; __asm__ volatile("" ::: "memory"); }
  return dst;
}
COLD void *memset(void *dst, int v, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  u8 b = static_cast<u8>(v);
  while (n--) { *d++ = b; __asm__ volatile("" ::: "memory"); }
  return dst;
}
}  // extern "C"

const u16 dram_ports[DRAM_BANKS][3] = {
  {0x391, 0x351, 0x311}, {0x3D1, 0x411, 0x451}, {0x491, 0x4D1, 0x511}, {0x551, 0x591, 0x5D1},
  {0x392, 0x352, 0x312}, {0x452, 0x412, 0x3D2}, {0x512, 0x4D2, 0x492}, {0x5D2, 0x592, 0x552},
};
u32 dram_banks = DRAM_BANKS;

COLD void noc_forget() {
  for (u32 n = 0; n < 2; n++)
    for (u32 b = 0; b < 4; b++) NOC_FIFO[n][b].forget();
}

COLD void noc_init(u32 niu) {
  write32(noc_regs(niu) + NOC_CLEAR_OUTSTANDING, 0xFFFF);
  u32 self = noc_coord(niu);
  for (u32 b = 0; b < 4; b++) {
    auto *c = cmd_buf(niu, b);
    c->targ.mid = 0; c->ret.mid = 0; c->at_len_be_1 = 0; c->at_data = 0; c->brcst_exclude = 0;
    c->targ.coord = self; c->ret.coord = self;
    NOC_FIFO[niu][b].forget();
  }
  cmd_buf(niu, READ_BUF)->ctrl = CTRL_RESP_MARKED | static_vc(1);
  cmd_buf(niu, WRITE_BUF)->set_write_vc();
  auto *a = cmd_buf(niu, ATOMIC_BUF);
  a->packet_tag = 1u << 10; a->ctrl = ATOMIC_CTRL; a->at_len_be = ATOMIC_ADD; a->at_data = 1;
  write32(noc_regs(niu) + NOC_NIU_CFG_0, read32(noc_regs(niu) + NOC_NIU_CFG_0) | NIU_CFG_FIFO_EN);
}

COLD void noc_move_tid(u32 niu, u32 write, u32 tid, u32 cap, u32 lo, u32 hi, u32 size, u32 local, const u16 *ports) {
  if (!size) return;
  if (write && size <= 16) readback((local + size - 1) & ~3u);
  u32 buf = write ? WRITE_BUF : READ_BUF, dram = hi >> 31;
  auto *c = cmd_buf(niu, buf);
  auto &rem = write ? c->ret : c->targ, &loc = write ? c->targ : c->ret;
  c->packet_tag = tid << 10;
  while (size) {
    u32 remote = lo, mid = dram ? 0u : hi, coord = PCIE_COORD, chunk = min_v(size, NOC_MAX_BURST);
    if (is_tile(hi)) { mid = 0; coord = hi & 0xFFFu; }
    if (dram) {
      u32 page = (lo >> 12) | ((hi & 0xFFu) << 20), within = lo & 4095u;
      auto [off, bank] = dram_page(page, dram_banks);
      coord = ports ? ports[bank | (page & 8u)] : dram_port(niu, bank);
      remote = off + within;
      chunk = min_v(size, 4096u - within);
    }
    if (cap) { fence(); while (read32(outstanding_reg(niu, tid)) >= cap) {} }
    if (write && ports) c->set_write_vc(dram ? dram_write_vc(coord) : 1u);
    rem.lo = remote; rem.mid = mid; rem.coord = coord; loc.lo = local;
    c->at_len_be = chunk;
    noc_issue(niu, buf);
    local += chunk; size -= chunk; lo += chunk; hi += lo < chunk;
  }
  rem.mid = 0;
}

COLD void noc_wait(u32 niu, u32 tid, u32 acked) {
  noc_drain(niu, READ_BUF);
  noc_drain(niu, WRITE_BUF);
  wait_zero(outgoing_reg(niu, tid));
  if (acked) wait_zero(outstanding_reg(niu, tid));
}

COLD void noc_read(u32 lo, u32 hi, u32 offset, u32 size, u32 local) {
  noc_move(0, 0, 0, 0, lo, hi, offset, size, local);
  noc_wait(0, 0, 1);
}

COLD void noc_write(u32 lo, u32 hi, u32 local, u32 size) {
  noc_move(0, 1, 5, 0, lo, hi, 0, size, local);
  noc_wait(0, 5, 1);
}

static u32 noc_raw_coord(u32 niu, u32 tab_off, u32 v) {
  return (read32(noc_regs(niu) + tab_off + (v / 6) * 4) >> ((v % 6) * 5)) & 31u;
}

WorkerRect worker_rect(u32 workers, u32 niu, u32 vc) {
  u32 cols = workers / GRID_ROWS, rows = workers % GRID_ROWS;
  u32 lo = (2u << 6) | 1u;
  if (workers <= 1) return {lo, CTRL_WRITE | static_vc(0), 0};
  u32 hi_x = noc_x(rows ? cols : cols - 1);
  u32 hi_y = cols ? 11u : (1u + rows);
  u32 hi = (hi_y << 6) | hi_x;
  u32 coord = niu ? ((hi << 12) | lo) : ((lo << 12) | hi);
  u32 excl = 0;
  if (cols && rows) {
    u32 rx = noc_raw_coord(niu, 0x118, hi_x), ry = noc_raw_coord(niu, 0x130, 2u + rows);
    u32 dir = niu ? 0u : 3u;
    excl = (rx << 8) | (ry << 14) | (dir << 20) | (1u << 22);
  }
  return {coord, CTRL_WRITE | CTRL_BRCST_PACKET | static_vc(vc), excl};
}
