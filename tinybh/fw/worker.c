#include "noc.h"

#define SETC16(reg) (0xB2000000u | (reg) << 16)
#define CP_COORD    ((10u << 6) | (GRID_COLS + 2))  // CP core: (right, 10)

// The data mover API starts at DM_BEGIN. Each entry is one jump at a fixed offset.
__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP) "j brisc_main\n"
        // the return and entry stubs fill the room below DM_BEGIN
        "brisc_ret: " SET_SP(STACK_TOP) "j brisc_done\n"
        "ncrisc_entry: " SET_SP(STACK_TOP) "j ncrisc_main\n"
        "ncrisc_ret: " SET_SP(STACK_TOP) "j ncrisc_next\n"
        "trisc_ret: " SET_SP(TRISC_STACK_TOP) "j trisc_next\n"
        ".org " STR(DM_BEGIN - WORKER_FW_BASE) "\n"
        ".globl dm_begin_entry\n"
        "dm_begin_entry: j dm_begin\n"
        "j dm_slot\n"
        "j dm_wait\n"
        "j dm_end\n"
        "j dm_exchange\n"
        ".text\n"
        "trisc0_entry: li a0, 0\n j 1f\n"
        "trisc1_entry: li a0, 1\n j 1f\n"
        "trisc2_entry: li a0, 2\n"
        "1: " SET_SP(TRISC_STACK_TOP) "j trisc_main\n");
extern char brisc_ret[], ncrisc_entry[], ncrisc_ret[], trisc0_entry[], trisc1_entry[], trisc2_entry[], trisc_ret[];

typedef __attribute__((noreturn)) void (*Kernel)(u32 slot);
#define RUN_KERNEL(pc, slot) ((Kernel)(pc))(slot)

NORETURN brisc_launch(u32 last);

static void noc_boot(u32 niu) {
  write32(NOC_REGS(niu) + NOC_CLEAR_OUTSTANDING, 0xFFFF);  // system firmware leaves tid 0 counts behind
  fence();
}

// Returns once Tensix thread i is idle (a read of its PC buffer).
static void tensix_idle(u32 i) {
  u32 v = read32(PCBUF(i));
  __asm__ volatile("andi %0, %0, 0" : "+r"(v));
}

static void reset_shared(void) {
  write32(TENSIX_CFG + CFG_STATE_RESET * 4, 0);  // any write clears the bank's words 0..179 in hardware
  write32(TENSIX_CFG + (CFG_BANK_WORDS + CFG_STATE_RESET) * 4, 0);
  write32(CFG_ECC_SCRUBBER, 0x803);  // no read-back needed: none of the pushes below reads config
  TT(CLEARDVALID_RESET);
  TT(ZEROSRC_ALL);  // Src register contents too: a kernel never sees what the last one unpacked (the unpackers are idle here)
  TT(ZEROACC_ALL);
  TT(SFPENCC_RESET);
  TT(NOP);
  TT(SFPLOADI_MINUS1);
  TT(SFPCONFIG_L11);
  TT(SEMINIT_ALL);
}

static void reset_tensix(void) {
  for (u32 i = CFG_GLOBAL_BASE; i < CFG_BANK_WORDS; i++)
    if (i - 185 > 1) write32(TENSIX_CFG + 4 * i, 0);  // keep 185 (icache invalidate) and 186 (PRNG seed)
  write32(CFG_RISC_PREFETCH_CTRL, 0x11F);
}

// A hung kernel can leave a STALLWAIT/SEMWAIT latched in a Tensix thread's Wait Gate, and soft reset doesn't clear it
// (SoftReset.md): the thread then never goes idle, so boot (below) or the next launch's reset would wait forever.
// TRISC0 releases semaphore waits (release_semaphores), then BRISC hands math both Src banks, which releases a math
// instruction or STALLWAIT waiting for its operands. The per-launch reset_shared puts the semaphores and banks back.
static void release_srcs(void) {
  WAIT_FAST(read32(TRISC_BOOT) == 1);  // thread 0 may itself be held by a semaphore wait
  TT(CLEARDVALID_RESET);  // every bank to the unpackers, so the two pushes below can't block
  TT(UNP_GIVE_SRCA);
  TT(UNP_GIVE_SRCB);
}

static void boot_subordinates(void) {
  write32(TRISC_BOOT, 0);
  write32(NCRISC_GO, ~0u);
  write32(NCRISC_RESET_PC, (u32)ncrisc_entry);
  write32(NCRISC_RESET_PC_OVERRIDE, 1);
  write32(TRISC0_RESET_PC + 0, (u32)trisc0_entry);
  write32(TRISC0_RESET_PC + 4, (u32)trisc1_entry);
  write32(TRISC0_RESET_PC + 8, (u32)trisc2_entry);
  write32(TRISC_RESET_PC_OVERRIDE, 7);
  fence();
  write32(SOFT_RESET, 0);
  WAIT_FAST(read32(NCRISC_GO) == 0);
  release_srcs();
  for (u32 i = 0; i < 3; i++) tensix_idle(i);
}

static void perf_cmd(u32 cmd) {
  // INSTRN_THREAD, TDMA_UNPACK, FPU, L1 and TDMA_PACK
  static const u8 ctrls[] = {0x08, 0x14, 0x20, 0x38, 0xF8};
  for (u32 i = 0; i < 5; i++) { u32 a = PERF_REGS + ctrls[i]; write32(a, 0); write32(a, cmd); }
}

// A profiled launch (hw.h PMC_*): the CP left the table at the end of the code slot. Snapshot the table's NIU registers and start
// the Tensix banks; once done, stop them and write the record to the start of the code slot, where the CP reads it.
INLINE u32 code_slot(u32 ep) { return CODE_SLOT_BASE + (ep & 1) * CODE_SLOT_BYTES; }

static void pmc_begin(u32 ep) {
  u32 t = code_slot(ep) + CODE_SLOT_BYTES - PMC_TAIL_BYTES, niu = read32(t) & 255;
  for (u32 i = 0; i < niu; i++) write32(t + PMC_SNAP + 4 * i, read32(read32(t + 4 + 4 * i)));
  perf_cmd(1);
}

static void pmc_end(u32 ep) {
  perf_cmd(2);
  u32 rec = code_slot(ep), t = rec + CODE_SLOT_BYTES - PMC_TAIL_BYTES, hdr = read32(t), niu = hdr & 255, n = niu + (hdr >> 8 & 255);
  for (u32 i = 0; i < n; i++) {
    u32 e = read32(t + 4 + 4 * i), v;
    if (i < niu) v = read32(e) - read32(t + PMC_SNAP + 4 * i);
    else if (e >> 29) v = read32(e);
    else {
      u32 mode = PERF_REGS + (e & 1023), sel = e >> 20 << 8;
      write32(mode, sel);
      WAIT_FAST(read32(mode) == sel);
      v = read32(PERF_REGS + (e >> 10 & 1023));
    }
    write32(rec + 4 * i, v);
  }
  fence();
}

static void zero_ctrl(u32 nbytes) {
  if (!nbytes) return;
  u32 end = CTRL_BASE + MIN(nbytes, CTRL_MAX);
  #pragma clang loop unroll_count(4)
  for (u32 a = CTRL_BASE; a < end; a += 4) write32(a, 0);
  fence();
}

NORETURN brisc_main(void) {
  configure_csr();
  invalidate_icache();

  u32 node = read32(NODE_ID(0)), x = node & 63, y = (node >> 6 & 63) - 2;
  x -= x >= 10 ? 3 : 1;
  write32(CORE_X, x);
  write32(CORE_Y, y);
  write32(CORE_NOC, node & 0xFFF);
  write32(STEP_EPOCH, 0);
  write32(COLUMN_DONE, 0);
  write32(COLUMN_DONE + 0x20, 0);
  write32(DONE_SEQ, 0);

  noc_boot(0);
  reset_tensix();
  boot_subordinates();
  zero_ctrl(CTRL_MAX);
  write32(WORK_READY, 1);
  fence();

  write32(RETURN_PC, (u32)brisc_ret);
  write32(MOVER_ROLE, 0);
  brisc_launch(0);
}

INLINE u32 epoch_slot(u32 ep) { return DISPATCH_SLOT0 + (ep & 1) * DISPATCH_SLOT_BYTES; }
INLINE u32 active_triscs(u32 pcs) {
  u32 trisc = 0;
  for (u32 i = 0; i < 3; i++) trisc |= (read32(pcs + 8 + 4 * i) != 0) << i;
  return trisc;
}

NORETURN brisc_launch(u32 last) {
  u32 ep;
  WAIT_FAST((ep = read32(STEP_EPOCH)) != last);
  u32 slot = epoch_slot(ep), pcs = slot + SLOT_PC;
  u32 grid = read32(slot + SLOT_GRID), gy = grid >> 8 & 255;
  write32(GRID_X, grid & 255);
  write32(GRID_Y, gy);
  write32(NUM_WORKERS, grid >> 16);
  write32(CORE_ID, read32(CORE_X) * gy + read32(CORE_Y));
  write32(CUR_EPOCH, ep);
  fence();
  invalidate_icache();  // the CP rewrote this code slot
  if (read32(slot + SLOT_PROFILE)) pmc_begin(ep);
  u32 pc = read32(pcs), trisc = active_triscs(pcs);
  if (read32(pcs + 4)) write32(NCRISC_GO, slot);
  if (trisc) {
    reset_shared();
    tensix_idle(0);  // thread 0 ran the reset
    for (u32 i = 0; i < 3; i++) if (trisc >> i & 1) write32(PCBUF(i), slot);
  }
  fence();
  RUN_KERNEL(pc ? pc : (u32)brisc_ret, slot);
}

NORETURN brisc_done(void) {
  u32 ep = read32(CUR_EPOCH), slot = epoch_slot(ep), pcs = slot + SLOT_PC, trisc = active_triscs(pcs);
  for (u32 i = 0; i < 3; i++) if (trisc >> i & 1) tensix_idle(i);
  if (read32(pcs + 4)) WAIT_FAST(read32(NCRISC_GO) == 0);
  if (read32(slot + SLOT_PROFILE)) pmc_end(ep);
  zero_ctrl(read32(slot + SLOT_CTRL_BYTES));
  // the next launch may already be running elsewhere: count completions per epoch parity
  u32 column_done = COLUMN_DONE + 0x20 * (ep & 1);
  if (read32(slot + SLOT_COLUMN_COMPLETION)) {
    // Logical row 7 (NoC row 9) exists even in the final column, shared with the CP and DMA.
    u32 xcoord = read32(CORE_NOC) & 63;
    if (read32(CORE_Y) != 7) {
      noc_atomic_inc(0, column_done, (9u << 6) | xcoord);
      brisc_launch(ep);
    }
    u32 peers = xcoord == GRID_COLS + 2 ? 7 : 9;
    WAIT_FAST(read32(column_done) == peers);
    write32(column_done, 0);
    fence();
  }
  noc_atomic_inc(0, CP_WORK_DONE + 16 * (ep & 1), CP_COORD);
  brisc_launch(ep);
}

NORETURN ncrisc_next(void) {
  fence();
  write32(NCRISC_GO, 0);
  fence();
  u32 slot;
  WAIT_FAST((slot = read32(NCRISC_GO)) != 0);
  RUN_KERNEL(read32(slot + SLOT_PC + 4), slot);
}

NORETURN ncrisc_main(void) {
  configure_csr();
  noc_boot(1);
  write32(RETURN_PC, (u32)ncrisc_ret);
  write32(MOVER_ROLE, 1);
  ncrisc_next();
}

NORETURN trisc_next(void) {
  u32 id = read32(TRISC_ID);
  fence();
  u32 slot = read32(PC_BUF);  // blocks (clock gated) until BRISC pushes a slot
  fence();  // Complete the blocking PCBuf load before issuing the independent invalidate store.
  // BRISC's invalidate does not reach a TRISC clock gated in the PC_BUF read, which then runs stale kernel code.
  // Invalidate this TRISC after wakeup, before the reset loop and first kernel fetch.
  write32(CFG_RISCV_IC_INVALIDATE, 2u << id);
  #pragma clang loop unroll(disable)
  for (u32 i = 0; i < THD_CFG_RESET; i++) {
    if (i < 64) write32(REGFILE + 4 * i, 0);
    if (i != THD_CFG_TTSYNC) write32(INSTRN_BUF, SETC16(i));
  }
  TT(SETRWC_ZERO);
  TT(SETADCXY_ZERO);
  TT(SETADCZW_ZERO);
  RUN_KERNEL(read32(slot + SLOT_PC + 8 + 4 * id), slot);
}

// Every semaphore to 0, which releases waits on Value >= Max, then to 1, which releases waits on Value == 0 (only the
// TRISCs can reach the semaphores without going through a thread's instruction queue).
static void release_semaphores(void) {
  for (u32 i = 0; i < 8; i++)
    #pragma clang loop unroll(disable)
    for (u32 n = 0; n < 15; n++) write32(SEM_ACCESS(i), 1);  // 15 decrements: the largest value a semaphore holds
  for (u32 i = 0; i < 8; i++) write32(SEM_ACCESS(i), 0);
  fence();
  write32(TRISC_BOOT, 1);
}

NORETURN trisc_main(u32 id) {
  configure_csr();
  write32(TRISC_ID, id);
  write32(RETURN_PC, (u32)trisc_ret);
  if (id == 0) release_semaphores();
  trisc_next();
}
