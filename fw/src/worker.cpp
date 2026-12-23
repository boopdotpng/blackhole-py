// Unified resident worker firmware (all 5 RISCs) + NoC library jump table at WORKER_BASE (0x200).
#include "noc.hpp"
#include "link.hpp"

// Jump table at 0x200 (each `j` is 4 bytes in rv32im); ABI version word at +0x20.
__asm__(".section .entry, \"ax\", @progbits\n"
        "j _brisc_boot\n"            // 0x200: boot
        "j fw_wait\n"                // 0x204: FW_WAIT
        "j fw_inc\n"                 // 0x208: FW_INC
        "j fw_atomic\n"              // 0x20C: FW_ATOMIC
        "j fw_bcast\n"               // 0x210: FW_BCAST
        "j fw_send\n"                // 0x214: FW_SEND
        "j fw_stream\n"              // 0x218: FW_STREAM
        "j fw_exchange\n"            // 0x21C: FW_EXCHANGE
        ".word 0x42480003\n"         // 0x220: FW_ABI_VERSION (WORKER_ABI_OFF)
        "_brisc_boot:  " SET_SP(STACK_TOP)       "j brisc_main\n"
        "brisc_ret:    " SET_SP(STACK_TOP)       "j brisc_done\n"
        "ncrisc_entry: " SET_SP(STACK_TOP)       "j ncrisc_main\n"
        "ncrisc_ret:   " SET_SP(STACK_TOP)       "j ncrisc_next\n"
        "trisc0_entry: li a0, 0\n j 1f\n"
        "trisc1_entry: li a0, 1\n j 1f\n"
        "trisc2_entry: li a0, 2\n"
        "1: " SET_SP(TRISC_STACK_TOP) "j trisc_main\n"
        "trisc_ret:    " SET_SP(TRISC_STACK_TOP) "j trisc_next\n"
        ".text\n"
        // loops.cpp uses all registers; save/restore t1..t6 once around fw_stream.
        "fw_stream:\n"
        "  addi sp, sp, -32\n"
        "  sw ra, 0(sp)\n sw t1, 4(sp)\n sw t2, 8(sp)\n sw t3, 12(sp)\n"
        "  sw t4, 16(sp)\n sw t5, 20(sp)\n sw t6, 24(sp)\n"
        "  call stream\n"
        "  lw ra, 0(sp)\n lw t1, 4(sp)\n lw t2, 8(sp)\n lw t3, 12(sp)\n"
        "  lw t4, 16(sp)\n lw t5, 20(sp)\n lw t6, 24(sp)\n"
        "  addi sp, sp, 32\n ret\n");

extern "C" {
extern char brisc_ret[], ncrisc_entry[], ncrisc_ret[], trisc0_entry[], trisc1_entry[], trisc2_entry[], trisc_ret[];
}

// ============================================================================
// Resident NoC library (called by kernels via `jalr ra, FW_*(zero)` and loops.cpp)
// ============================================================================

static u32 flag_line(u32 niu, u32 buf, u32 &tid) {
  u32 idx = Q->flag_idx[niu]++ & 7u, half = idx >> 2;
  tid = 3 + half;
  if (!(idx & 3u)) {
    do fence(); while (!noc_initiated(niu, buf, Q->flag_end[niu][half]));
    wait_zero(outgoing_reg(niu, 3 + half));
  }
  Q->flag_end[niu][half] = Q->pushed[niu][buf] + 1;
  return FLAG_STAGE + niu * 128 + idx * 16;
}

static void bcast_send(u32 addr, u32 size, u32 niu, u32 coord, u32 ctrl, u32 excl, u32 sent, u32 val) {
  u32 buf = MCAST_BUF, pushed = Q->pushed[niu][buf], tid;
  auto *c = cmd_buf(niu, buf);
  c->ret_coord = coord;
  c->ctrl = ctrl;
  if (__builtin_expect(excl != 0, 0)) c->brcst_exclude = excl;
  if (size) {
    if (__builtin_expect(size <= 16 && !(addr & 15u), 0)) {
      u32 line = flag_line(niu, buf, tid);
      #pragma clang loop unroll(disable)
      for (u32 i = 0; i < size; i += 4) write32(line + i, read32(addr + i));
      readback(line + ((size - 1) & ~3u));
      c->targ_lo = line;
      c->ret_lo = addr;
      c->packet_tag = tid << 10;
      c->at_len_be = size;
      noc_issue(niu, buf);
    } else {
      c->packet_tag = 2u << 10;
      for (;;) {
        u32 n = min_v(size, NOC_MAX_BURST);
        c->targ_lo = addr; c->ret_lo = addr;
        c->at_len_be = n;
        noc_push(niu, buf, pushed, Q->limit[niu][buf]);
        if (!(size -= n)) break;
        addr += n;
      }
      Q->pushed[niu][buf] = pushed;
    }
  }
  if (sent) {
    write32(sent, val);
    u32 at = flag_line(niu, buf, tid) + (sent & 15u);
    write32(at, val);
    readback(at);
    c->targ_lo = at;
    c->ret_lo = sent;
    c->packet_tag = tid << 10;
    c->at_len_be = 4;
    noc_issue(niu, buf);
  }
  if (__builtin_expect(excl != 0, 0)) c->brcst_exclude = 0;
}

static COLD void bcast_all_workers(u32 addr, u32 size, u32 niu, u32 sent, u32 val) {
  u32 active = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT))->active;
  if (active <= 1) { if (sent) write32(sent, val); return; }
  WorkerRect r;
  worker_rect(r, active, niu, 5);
  bcast_send(addr, size, niu, r.coord, r.ctrl, r.excl, sent, val);
}

static __attribute__((noinline)) void broadcast(u32 addr, u32 size, u32 rect_niu, u32 sent, u32 val) {
  u32 niu = (rect_niu >> 24) & 1u;
  if (rect_niu & RECT_ALL) { bcast_all_workers(addr, size, niu, sent, val); return; }
  u32 lo = rect_niu & 0xFFFu, hi = (rect_niu >> 12) & 0xFFFu;
  if (lo == hi) { if (sent) write32(sent, val); return; }
  u32 coord = niu ? ((hi << 12) | lo) : ((lo << 12) | hi);
  bcast_send(addr, size, niu, coord, CTRL_WRITE | static_vc(5) | CTRL_BRCST_PACKET, 0, sent, val);
}

__attribute__((noinline)) void q_retire() {
  u32 niu = Q->niu, r = Q->retired;
  while (r != Q->issued && !tbusy(r)) {
    Transfer &t = Q->e[r % QN];
    if (niu && t.rect) {
      fence();
      if (!noc_initiated(1, READ_BUF, t.end)) break;
      fence();
      if (tbusy(r)) break;
    } else if (static_cast<s32>(Q->initiated - t.end) < 0) {
      fence();
      u32 buf = niu ? WRITE_BUF : READ_BUF;
      u32 left = noc_left(niu, buf);
      if (noc_ctrl_busy(niu, buf) || static_cast<s32>(left - t.end) < 0) break;
      Q->initiated = left;
      fence();
      continue;
    }
    Q->retired = ++r;
    if (t.rect) broadcast(t.local, t.size, t.rect, t.addr, t.val);
    else if (t.addr) { write32(t.addr, t.val); fence(); }
  }
}

INLINE void q_poll() {
  u32 r = Q->retired;
  if (r == Q->issued || tbusy(r)) return;
  Transfer &t = Q->e[r % QN];
  if (__builtin_expect(static_cast<s32>(Q->initiated - t.end) < 0 || t.rect, 0)) { q_retire(); return; }
  Q->retired = r + 1;
  if (t.addr) write32(t.addr, t.val);
}

INLINE void q_push(u32 n, u32 end, u32 post_addr, u32 post_val) {
  Transfer &t = Q->e[n % QN];
  t.end = end; t.addr = post_addr; t.val = post_val;
  Q->issued = n + 1;
  q_poll();
}

COLD void q_finish(u32 post_addr, u32 post_val, u32 rect, u32 local, u32 size) {
  Transfer &t = Q->e[Q->issued % QN];
  t.rect = rect; t.local = local; t.size = size;
  q_push(Q->issued, rect ? Q->pushed[Q->niu][READ_BUF] : *Q->count, post_addr, post_val);
}

COLD void copy_l1(u32 dst, u32 src, u32 n) {
  if (!((dst ^ src) & 3u)) {
    for (; n && (dst & 3u); n--) write8(dst++, read8(src++));
    for (; n >= 4; n -= 4, dst += 4, src += 4) write32(dst, read32(src));
  } else if (!((dst ^ src) & 1u)) {
    if (n && (dst & 1u)) { write8(dst++, read8(src++)); n--; }
    for (; n >= 2; n -= 2, dst += 2, src += 2) write16(dst, read16(src));
  }
  for (; n; n--) write8(dst++, read8(src++));
}

COLD void wait_stage() {
  noc_drain(1, WRITE_BUF);
  wait_zero(outgoing_reg(1, Q->stage_tid));
}

COLD void q_move(u32 write, u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  u32 niu = Q->niu;
  if (!((local ^ lo) & ((write || is_tile(hi)) ? 15u : 63u))) {
    noc_move_tid(niu, write, tid, 128, lo, hi, size, local);
    return;
  }
  if (!write) {
    u32 stage = niu ? WRITE_STAGE : READ_STAGE;
    if (niu) wait_stage();
    while (size) {
      u32 sub = lo & 63u, n = min_v(size, READ_STAGE_SIZE - sub);
      noc_move_tid(niu, 0, tid, 0, lo - sub, hi, sub + n, stage);
      noc_wait(niu, tid, 1);
      copy_l1(local, stage + sub, n);
      local += n; size -= n; lo += n; hi += lo < n;
    }
    fence();
    return;
  }
  while (size) {
    u32 at = WRITE_STAGE + (lo & 15u), n = min_v(size, WRITE_STAGE_SIZE - 16);
    wait_stage();
    copy_l1(at, local, n);
    readback((at + n - 1) & ~3u);
    fence();
    noc_move_tid(1, 1, tid, 0, lo, hi, n, at);
    Q->stage_tid = tid;
    local += n; size -= n; lo += n; hi += lo < n;
  }
}

COLD void drain() { while (Q->retired != Q->issued) q_retire(); fence(); }
COLD void q_wait_slot() { while (Q->issued - Q->retired == QN) q_retire(); }

extern "C" {

void fw_wait(u32 addr, u32 target) {
  if (!addr) { drain(); return; }
  while (__builtin_expect(static_cast<s32>(read32(addr) - target) < 0, 0)) {
    q_poll();
    fence();
  }
  fence();
}

void fw_inc(u32 addr, u32 coord_niu) {
  noc_atomic_inc((coord_niu >> 24) & 1u, addr, coord_niu & 0xFFFu);
}

void fw_atomic(u32 addr, u32 delta, u32 response) {
  auto *c = cmd_buf(1, ATOMIC_BUF);
  u32 self = noc_coord(1);
  c->targ_lo = addr; c->targ_coord = self;
  c->ret_lo = response + (addr & 15u); c->ret_mid = 0; c->ret_coord = self;
  c->ctrl = 1u | static_vc(1) | CTRL_RESP_MARKED;
  c->at_len_be = (1u << 12) | (31u << 2) | ((addr >> 2) & 3u);
  c->at_data = delta;
  noc_issue(1, ATOMIC_BUF);
  c->ctrl = 1u | static_vc(1);
  c->at_len_be = (1u << 12) | (31u << 2);
  c->at_data = 1;
  noc_drain(1, ATOMIC_BUF);
  wait_zero(outstanding_reg(1, 1));
}

void fw_bcast(u32 addr, u32 size, u32 rect, u32 sent, u32 val) {
  broadcast(addr, size, rect, sent, val);
  if (size > 16 || (size && (addr & 15u))) {
    u32 niu = (rect >> 24) & 1u;
    noc_drain(niu, MCAST_BUF);
    wait_zero(outgoing_reg(niu, 2));
  }
}

void fw_send(u32 coord, u32 dst, u32 src, u32 size, u32 flag, u32 val) {
  if (__builtin_expect(Q->issued - Q->retired == QN, 0)) q_wait_slot();
  u32 n = Q->issued, pushed = Q->pushed[1][WRITE_BUF], limit = Q->limit[1][WRITE_BUF];
  auto *c = cmd_buf(1, WRITE_BUF);
  u32 stage = SEND_STAGE + (n % QN) * 16 + (flag & 15u);
  if (flag) write32(stage, val);
  c->packet_tag = (QTID + n % QN) << 10;
  c->ret_coord = coord;
  while (size) {
    u32 k = min_v(size, NOC_MAX_BURST);
    c->targ_lo = src; c->ret_lo = dst; c->at_len_be = k;
    noc_push(1, WRITE_BUF, pushed, limit);
    size -= k; src += k; dst += k;
  }
  if (flag) {
    readback(stage);
    c->targ_lo = stage; c->ret_lo = flag; c->at_len_be = 4;
    noc_push(1, WRITE_BUF, pushed, limit);
  }
  Q->pushed[1][WRITE_BUF] = pushed;
  Q->limit[1][WRITE_BUF] = limit;
  Q->e[n % QN].rect = 0;
  q_push(n, pushed, 0, 0);
}

COLD void fw_exchange(u32 src, u32 dst, u32 size, u32 workers, u32 desc) {
  drain();
  u32 links = read32(LINK_LINKS), slot, count;
  if (links <= 1) {
    slot = read32(CORE_ID);
    count = workers;
  } else {
    u32 lane = read32(LINK_LANE);
    slot = read32(LINK_RANK);
    count = (workers + links - 1 - lane) / links;
  }
  write32(desc + 16, 0);
  write32(desc + 0, src);
  write32(desc + 4, dst | (read32(CORE_NOC) << 21));
  write32(desc + 8, size);
  write32(desc + 12, (count << 16) | (desc + 16));
  fence();
  noc_write(link_work(slot), read32(LINK_NOC), desc, 16);
  WAIT_FAST(read32(desc + 16) >= 1);
}

}  // extern "C"

// ============================================================================
// Resident 5-RISC worker runtime, Tensix reset, column barrier, and PMC
// ============================================================================

namespace {

INLINE const DispatchSlot *slot_ptr(u32 ep) {
  return reinterpret_cast<const DispatchSlot *>(DISPATCH_SLOT0 + (ep & 1u) * DISPATCH_SLOT_BYTES);
}

[[noreturn]] INLINE void run(u32 pc, const DispatchSlot *slot, char *ret) {
  register u32 a0 __asm__("a0") = reinterpret_cast<u32>(slot->args);
  register char *ra __asm__("ra") = ret;
  __asm__ volatile("jr %0" :: "r"(pc), "r"(a0), "r"(ra) : "memory");
  __builtin_unreachable();
}

void tensix_idle(u32 i) { fence(); readback(pcbuf(i)); }

COLD void pmc_run(const DispatchSlot *slot) {
  u32 command = slot ? 2u : 1u;
  static constexpr u8 controls[] = {8, 0x14, 0x20, 0x38, 0xF8};
  #pragma clang loop unroll(disable)
  for (u8 off : controls) {
    u32 addr = PERF_DEBUG + off;
    write32(addr, 0);
    write32(addr, command);
  }
  fence();
  if (!slot) return;
  noc_atomic_inc(0, CP_PMC_DONE, read32(CP_NOC));
  WAIT_FAST(read32(PMC_RELEASE));
  write32(PMC_RELEASE, 0);
  u32 n = read32(PMC_TABLE), active = slot->active;
  if (n >= PMC_BYTES / 4) n = active = 0;
  for (u32 i = 0; i < n; i++) {
    u32 field = read32(PMC_TABLE + 4 + 4 * i);
    u32 mode = PERF_DEBUG + (field & 255u), out = PERF_DEBUG + 0x100 + ((field >> 8) & 255u);
    u32 select = (field >> 16) << 8, left = 1024;
    write32(mode, select);
    while (read32(mode) != select && --left) {}
    if (!left) { active = 0; break; }
    write32(PMC_ROW + 4 * i, read32(out));
  }
  u32 bytes = (4 * n + 4 + 63u) & ~63u;
  write32(PMC_ROW + bytes - 4, active);
  readback(PMC_ROW + bytes - 4);
  u32 lo = slot->pmc_lo, addr = lo + read32(CORE_ID) * bytes;
  noc_write(addr, slot->pmc_hi + (addr < lo), PMC_ROW, bytes);
}

__attribute__((noinline)) void reset_shared() {
  write32(TENSIX_CFG + CFG_STATE_RESET * 4, 0);
  write32(TENSIX_CFG + (CFG_BANK_WORDS + CFG_STATE_RESET) * 4, 0);
  write32(CFG_ECC_SCRUBBER, 0x803);
  write32(TENSIX_CFG + 1 * 4, tensix_defaults::MATH_WORD1);
  #pragma clang loop unroll(full)
  for (const auto &c : tensix_defaults::SHARED_CFG) write32(TENSIX_CFG + u32(c.word) * 4, c.value);
  TT(tt_op::CLEARDVALID_RESET);
  TT(tt_op::ZEROSRC_ALL);
  TT(tt_op::ZEROACC_ALL);
  TT(tt_op::SFPENCC_RESET);
  TT(tt_op::NOP);
  TT(tt_op::SFPLOADI_MINUS1);
  TT(tt_op::SFPCONFIG_L11);
  TT(tt_op::SEMINIT_ALL);
}

__attribute__((noinline)) void reset_tensix() {
  #pragma clang loop unroll(full)
  for (u32 a = TENSIX_CFG + 4 * CFG_GLOBAL_BASE; a < TENSIX_CFG + 4 * CFG_BANK_WORDS; a += 4)
    if (a - CFG_RISCV_IC_INVALIDATE >= 8) write32(a, 0);
  write32(CFG_RISC_PREFETCH_CTRL, 0x11F);
  write32(TENSIX_CFG + 220 * 4, tensix_defaults::DEST_ACCESS_WORD220);
}

void release_srcs() {
  WAIT_FAST(read32(TRISC_BOOT) == 1);
  TT(tt_op::CLEARDVALID_RESET);
  TT(tt_op::STALL_UNP_MATH);
  TT(tt_op::UNP_GIVE_SRCA);
  TT(tt_op::UNP_GIVE_SRCB);
}

void boot_subordinates() {
  write32(NCRISC_GO, ~0u);
  write32(NCRISC_RESET_PC, reinterpret_cast<u32>(ncrisc_entry));
  write32(NCRISC_RESET_PC_OVERRIDE, 1);
  write32(TRISC0_RESET_PC + 0, reinterpret_cast<u32>(trisc0_entry));
  write32(TRISC0_RESET_PC + 4, reinterpret_cast<u32>(trisc1_entry));
  write32(TRISC0_RESET_PC + 8, reinterpret_cast<u32>(trisc2_entry));
  write32(TRISC_RESET_PC_OVERRIDE, 7);
  fence();
  write32(SOFT_RESET, 0);
  WAIT_FAST(read32(NCRISC_GO) == 0);
  release_srcs();
  tensix_idle(0); tensix_idle(1); tensix_idle(2);
}

void zero_ctrl(u32 bytes) {
  for (u32 a = KERNEL_CTRL; a < KERNEL_CTRL + bytes; a += 16) {
    write32(a, 0); write32(a + 4, 0); write32(a + 8, 0); write32(a + 12, 0);
  }
  fence();
}

INLINE u32 new_code(const DispatchSlot *slot, u32 last) {
  u32 gen = slot->code_gen;
  u32 stale = (read32(last) != gen) || (slot->flags & SLOT_NEW_CODE);
  write32(last, gen);
  return stale;
}

COLD void set_column(u32 active) {
  u32 x = read32(CORE_X), y = read32(CORE_Y), n = min_v(active - x * GRID_ROWS, GRID_ROWS), right = x >= 7;
  u32 lead = right ? min_v(n, GRID_ROWS - 2) - 1 : n - 1;
  write32(COL_ACTIVE, active);
  write32(COL_MEMBERS, n);
  write32(COL_LEADER, y == lead ? 0u : (((lead + 2) << 6) | (read32(CORE_NOC) & 63u)));
  write32(COL_NIU, y == lead ? !right : (y > lead));
}
INLINE void column(const DispatchSlot *slot) {
  if (slot->active != read32(COL_ACTIVE)) set_column(slot->active);
}

INLINE volatile u32 *arm(u32 remote, u32 coord) {
  u32 niu = read32(COL_NIU);
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  fence();
  while (!noc_free(niu, ATOMIC_BUF)) {}
  c->targ_lo = remote;
  c->targ_coord = coord;
  return &c->cmd_ctrl;
}

INLINE void ports(u32 niu, const DispatchSlot *slot) {
  u32 reads = slot->flags & PROG_READ_PORTS;
  if (reads != Q->reads) q_ports(niu, reads);
}

INLINE void posted_drain(u32 niu, u32 buf) {
  noc_drain(niu, buf);
  for (;;) {
    u32 a = read32(outgoing_reg(niu, 2)), b = read32(outgoing_reg(niu, 3)), c = read32(outgoing_reg(niu, 4));
    if (!(a | b | c)) break;
    fence();
  }
}

NORETURN brisc_launch() {
  u32 ep;
  q_reset(0);
  tensix_idle(0);
  WAIT_FAST((ep = read32(STEP_EPOCH)) != 0);
  const auto *slot = slot_ptr(ep);
  u32 slot_addr = reinterpret_cast<u32>(slot);
  if (new_code(slot, LAST_CODE_GEN)) {
    invalidate_icache();
    readback(CFG_RISCV_IC_INVALIDATE);
  }
  if (slot->pmc_lo | slot->pmc_hi) pmc_run(nullptr);
  if (!(slot->flags & PROG_DMA_ONLY)) {
    u32 go = slot_addr | new_code(slot, TRISC_CODE_GEN);
    for (u32 i = 0; i < 3; i++) write32(pcbuf(i), go);
  }
  write32(NCRISC_GO, slot_addr);
  fence();
  write32(THIS_SLOT, slot_addr);
  column(slot);
  ports(0, slot);
  run(slot->pc[0], slot, brisc_ret);
}

void release_semaphores() {
  for (u32 i = 0; i < 8; i++)
    #pragma clang loop unroll(disable)
    for (u32 n = 0; n < 15; n++) write32(sem_access(i), 1);
  for (u32 i = 0; i < 8; i++) write32(sem_access(i), 0);
  fence();
  write32(TRISC_BOOT, 1);
}

__attribute__((noinline)) void trisc_reset(u32 id) {
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < 64; i++) write32(REGFILE + 4 * i, 0);
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < THD_CFG_RESET; i++)
    if (i != THD_CFG_TTSYNC) TT(tt_op::setc16(i));
  TT(tt_op::SETRWC_ZERO);
  TT(tt_op::SETADCXY_ZERO);
  TT(tt_op::SETADCZW_ZERO);
  if (id == 1) write32(INSTRN_BUF, tt_op::setc16(35, tensix_defaults::TRISC1_ADDR_MOD7_DST));
  else if (id == 2) {
    write32(INSTRN_BUF, tt_op::setc16(38, tensix_defaults::TRISC2_PACK_ADDR_MOD1));
    write32(INSTRN_BUF, tt_op::setc16(39, tensix_defaults::TRISC2_PACK_ADDR_MOD2));
  }
  fence();
}

}  // namespace

extern "C" {

NORETURN brisc_done() {
  const auto *slot = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT));
  bool tensix = !(slot->flags & PROG_DMA_ONLY);
  u32 ctrl = slot->ctrl, leader = read32(COL_LEADER);
  drain();
  posted_drain(0, MCAST_BUF);
  if (tensix) {
    fence();
    for (u32 i = 0; i < 3; i++) readback(pcbuf(i));
  }
  WAIT_FAST(read32(NCRISC_GO) == 0);
  if (slot->pmc_lo | slot->pmc_hi) pmc_run(slot);
  if (tensix) for (u32 i = 0; i < 3; i++) write32(pcbuf(i), 0);
  volatile u32 *fire = leader ? arm(COL_DONE, leader) : nullptr;
  zero_ctrl(ctrl);
  write32(STEP_EPOCH, 0);
  fence();
  if (leader) *fire = 1;
  else { write32(COL_SELF, 1); fence(); }
  noc_forget();
  if (tensix) {
    tensix_idle(0); tensix_idle(1); tensix_idle(2);
    reset_tensix();
    reset_shared();
  }
  brisc_launch();
}

NORETURN brisc_main() {
  configure_csr(0);
  invalidate_icache();
  write32(LAST_CODE_GEN, 0);
  write32(TRISC_CODE_GEN, 0);
  write32(COL_ACTIVE, 0);
  u32 node = read32(node_id_reg(0)), x = node & 63u, y = ((node >> 6) & 63u) - 2;
  x -= x >= 10 ? 3u : 1u;
  write32(CORE_X, x);
  write32(CORE_Y, y);
  write32(CORE_ID, x * GRID_ROWS + y);
  write32(CORE_NOC, node & 0xFFFu);
  write32(GRID_Y, GRID_ROWS);
  q_init(0);
  noc_init(0);
  noc_init(1);
  reset_tensix();
  boot_subordinates();
  reset_shared();
  tensix_idle(0);
  zero_ctrl(CTRL_MAX);
  write32(COL_DONE, 0);
  write32(COL_SELF, 0);
  write32(WORK_READY, 1);
  fence();
  brisc_launch();
}

NORETURN ncrisc_next() {
  drain();
  posted_drain(1, MCAST_BUF);
  fence();
  write32(NCRISC_GO, 0);
  fence();
  noc_forget();
  q_reset(1);
  u32 slot_addr = read32(THIS_SLOT);
  if (slot_addr && !read32(COL_LEADER)) {
    u32 others = read32(COL_MEMBERS) - 1, cp = read32(CP_NOC);
    WAIT_FAST(read32(COL_SELF));
    write32(COL_SELF, 0);
    volatile u32 *fire = arm(CP_WORK_DONE, cp);
    WAIT_FAST(read32(COL_DONE) == others);
    *fire = 1;
    write32(COL_DONE, 0);
    fence();
    noc_forget();
  }
  WAIT_FAST((slot_addr = read32(NCRISC_GO)) != 0);
  const auto *slot = reinterpret_cast<const DispatchSlot *>(slot_addr);
  if (new_code(slot, LAST_CODE_GEN)) spin(10);
  write32(THIS_SLOT, slot_addr);
  column(slot);
  ports(1, slot);
  run(slot->pc[1], slot, ncrisc_ret);
}

NORETURN ncrisc_main() {
  configure_csr(0);
  q_init(1);
  write32(THIS_SLOT, 0);
  write32(COL_ACTIVE, 0);
  write32(LAST_CODE_GEN, 0);
  ncrisc_next();
}

NORETURN trisc_next() {
  u32 id = read32(TRISC_ID), slot_addr;
  while (!(slot_addr = read32(PC_BUF))) trisc_reset(id);
  fence();
  if (slot_addr & 1u) {
    slot_addr &= ~1u;
    write32(CFG_RISCV_IC_INVALIDATE, 2u << id);
    readback(CFG_RISCV_IC_INVALIDATE);
    spin(10);
  }
  const auto *slot = reinterpret_cast<const DispatchSlot *>(slot_addr);
  run(slot->pc[2 + id], slot, trisc_ret);
}

NORETURN trisc_main(u32 id) {
  configure_csr(1);
  write32(TRISC_ID, id);
  if (id == 0) release_semaphores();
  trisc_reset(id);
  trisc_next();
}

}  // extern "C"
