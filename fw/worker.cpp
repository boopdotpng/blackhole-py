// Unified resident worker firmware (all 5 RISCs) + NoC library jump table at WORKER_BASE (0x200).
#include "noc.hpp"

// Jump table at 0x200 (each `j` is 4 bytes in rv32im); ABI version word at +0x1C.
__asm__(".section .entry, \"ax\", @progbits\n"
        "j _brisc_boot\n"            // 0x200: boot
        "j fw_wait\n"                // 0x204: FW_WAIT
        "j fw_atomic\n"              // 0x208: FW_ATOMIC
        "j fw_bcast\n"               // 0x20C: FW_BCAST
        "j fw_send\n"                // 0x210: FW_SEND
        "j fw_dma\n"                 // 0x214: FW_DMA
        "j fw_exchange\n"            // 0x218: FW_EXCHANGE
        ".word " STR(FW_ABI_WORD) "\n"         // 0x21C: FW_ABI_VERSION (WORKER_ABI_OFF)
        "_brisc_boot:  " SET_SP(STACK_TOP)       "j brisc_main\n"
        "brisc_ret:    " SET_SP(STACK_TOP)       "j brisc_done\n"
        "ncrisc_entry: " SET_SP(STACK_TOP)       "j ncrisc_main\n"
        "ncrisc_ret:   " SET_SP(STACK_TOP)       "j ncrisc_next\n"
        "trisc0_entry: li a0, 0\n j 1f\n"
        "trisc1_entry: li a0, 1\n j 1f\n"
        "trisc2_entry: li a0, 2\n"
        "1: " SET_SP(TRISC_STACK_TOP) "j trisc_main\n"
        "trisc_ret:    " SET_SP(TRISC_STACK_TOP) "j trisc_next\n"
        ".text\n");

extern "C" {
extern char brisc_ret[], ncrisc_entry[], ncrisc_ret[], trisc0_entry[], trisc1_entry[], trisc2_entry[], trisc_ret[];
}

// Keep services in this translation unit for cross-function optimization with fixed registers.
#include "worker_services.hpp"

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

// Posted 4-byte write to X280 coherent L3 (addr_hi = X280_ADDR_HI, 16B-aligned src & dst).
INLINE void x280_notify(u32 niu, u32 stage_addr, u32 val, u32 dst_lo, u32 cp_coord) {
  write32(stage_addr, val);
  readback(stage_addr);
  auto *c = cmd_buf(niu, WRITE_BUF);
  noc_room(niu, WRITE_BUF, 1);
  c->packet_tag = 1u << 10;
  c->ctrl = CTRL_WRITE | static_vc(1);
  c->targ.lo = stage_addr;
  c->ret.lo = dst_lo;
  c->ret.mid = X280_ADDR_HI;
  c->ret.coord = cp_coord;
  c->at_len_be = 4u;
  c->cmd_ctrl = 1;
  while (noc_ctrl_busy(niu, WRITE_BUF)) {}
  c->ret.mid = 0;
  c->set_write_vc();
}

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
  u32 cp = read32(CP_NOC), ep = read32(STEP_EPOCH);
  if (cp == ((3u << 6) | 8u)) {
    x280_notify(0, WRITE_STAGE + 32, ep, X280_PMC_DONE_LO + read32(CORE_ID) * 16u, cp);
  } else {
    noc_issue_atomic(0, CP_PMC_DONE, cp);
  }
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
  static constexpr struct { u16 word, value; } shared_cfg[] = {
    {24, 0xFFFFu}, {28, 16u << 8}, {50, 1u << 8}, {70, 1u}, {71, 0xFFFFu},
    {72, 1u << 14}, {73, 1u}, {120, 1u << 14}, {121, 1u},
  };
  write32(TENSIX_CFG + CFG_STATE_RESET * 4, 0);
  write32(TENSIX_CFG + (CFG_BANK_WORDS + CFG_STATE_RESET) * 4, 0);
  write32(CFG_ECC_SCRUBBER, 0x803);
  write32(TENSIX_CFG + 4, (1u << 30) | (1u << 29) | (1u << 16) | (1u << 15));
  #pragma clang loop unroll(full)
  for (const auto &c : shared_cfg) write32(TENSIX_CFG + u32(c.word) * 4, c.value);
  using namespace tt_op;
  emit<CLEARDVALID_RESET, ZEROSRC_ALL, ZEROACC_ALL, SFPENCC_RESET,
       NOP, SFPLOADI_MINUS1, SFPCONFIG_L11, SEMINIT_ALL>();
}

__attribute__((noinline)) void reset_tensix() {
  #pragma clang loop unroll(full)
  for (u32 a = TENSIX_CFG + 4 * CFG_GLOBAL_BASE; a < TENSIX_CFG + 4 * CFG_BANK_WORDS; a += 4)
    if (a - CFG_RISCV_IC_INVALIDATE >= 8) write32(a, 0);
  write32(CFG_RISC_PREFETCH_CTRL, 0x11F);
  write32(TENSIX_CFG + 220 * 4, 3u);
}

void release_srcs() {
  WAIT_FAST(read32(TRISC_BOOT) == 1);
  using namespace tt_op;
  emit<CLEARDVALID_RESET, STALL_UNP_MATH, UNP_GIVE_SRCA, UNP_GIVE_SRCB>();
}

void boot_subordinates() {
  write32(NCRISC_GO, ~0u);
  write32(NCRISC_RESET_PC, reinterpret_cast<u32>(ncrisc_entry));
  write32(NCRISC_RESET_PC_OVERRIDE, 1);
  write_words(TRISC0_RESET_PC, reinterpret_cast<u32>(trisc0_entry), reinterpret_cast<u32>(trisc1_entry),
              reinterpret_cast<u32>(trisc2_entry));
  write32(TRISC_RESET_PC_OVERRIDE, 7);
  fence();
  write32(SOFT_RESET, 0);
  WAIT_FAST(read32(NCRISC_GO) == 0);
  release_srcs();
  tensix_idle(0); tensix_idle(1); tensix_idle(2);
}

void zero_ctrl(u32 bytes) {
  for (u32 a = KERNEL_CTRL; a < KERNEL_CTRL + bytes; a += 16) {
    write_words(a, 0, 0, 0, 0);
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
  bool x280_cp = read32(CP_NOC) == ((3u << 6) | 8u);
  u32 lead = (!x280_cp && right) ? min_v(n, GRID_ROWS - 2) - 1 : n - 1;
  u32 lead_niu = x280_cp ? right : !right;
  write_words(COL_NIU, y == lead ? lead_niu : (y > lead), n,
              y == lead ? 0u : (((lead + 2) << 6) | (read32(CORE_NOC) & 63u)), active);
}
INLINE void column(const DispatchSlot *slot) {
  if (slot->active != read32(COL_ACTIVE)) set_column(slot->active);
}

INLINE volatile u32 *arm(u32 remote, u32 coord) {
  u32 niu = read32(COL_NIU);
  auto *c = cmd_buf(niu, ATOMIC_BUF);
  fence();
  while (!noc_free(niu, ATOMIC_BUF)) {}
  c->targ.lo = remote;
  c->targ.coord = coord;
  return &c->cmd_ctrl;
}

INLINE void ports(u32 niu, const DispatchSlot *slot) {
  u32 reads = slot->flags & PROG_READ_PORTS;
  if (reads != Q->reads) q_ports(niu, reads);
}

INLINE void posted_drain(u32 niu, u32 buf) {
  noc_drain(niu, buf);
  WAIT_FAST(!(read32(outgoing_reg(niu, 2)) | read32(outgoing_reg(niu, 3)) | read32(outgoing_reg(niu, 4))));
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

template <u32 I = 0> INLINE void clear_thread_config() {
  if constexpr (I != THD_CFG_TTSYNC) tt_op::emit<tt_op::setc16(I)>();
  if constexpr (I + 1 < THD_CFG_RESET) clear_thread_config<I + 1>();
}

__attribute__((noinline)) void trisc_reset(u32 id) {
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < 64; i++) write32(REGFILE + 4 * i, 0);
  using namespace tt_op;
  clear_thread_config();
  emit<SETRWC_ZERO, SETADCXY_ZERO, SETADCZW_ZERO>();
  if (id == 1) write32(INSTRN_BUF, setc16(35, 2u));
  else if (id == 2) {
    write32(INSTRN_BUF, setc16(38, (1u << 5) | (1u << 11) | (1u << 13)));
    write32(INSTRN_BUF, setc16(39, (1u << 5) | (1u << 12)));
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
  u32 ep = read32(STEP_EPOCH);
  write32(STEP_EPOCH, 0);
  fence();
  if (leader) *fire = 1;
  else { write32(COL_SELF, ep); fence(); }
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
  write_words(COL_ACTIVE, 0, 0, 0, 0, 0);
  u32 node = read32(node_id_reg(0)), x = node & 63u, y = ((node >> 6) & 63u) - 2;
  x -= x >= 10 ? 3u : 1u;
  write32(CORE_X, x);
  write_words(CORE_Y, y, x * GRID_ROWS + y, node & 0xFFFu);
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
    u32 others = read32(COL_MEMBERS) - 1, cp = read32(CP_NOC), ep;
    WAIT_FAST((ep = read32(COL_SELF)) != 0);
    write32(COL_SELF, 0);
    if (cp == ((3u << 6) | 8u)) {
      WAIT_FAST(read32(COL_DONE) == others);
      x280_notify(read32(COL_NIU), WRITE_STAGE, ep, X280_COL_DONE_LO + read32(CORE_X) * 16u, cp);
    } else {
      volatile u32 *fire = arm(CP_WORK_DONE, cp);
      WAIT_FAST(read32(COL_DONE) == others);
      *fire = 1;
    }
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
  write_words(COL_ACTIVE, 0, 0, 0, 0, 0);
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
