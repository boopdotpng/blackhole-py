// Resident worker firmware: one image for all 5 RISCs, booted once per Device (never SOFT_RESET between kernels).
//
// Launch protocol (CP = command processor core):
//   CP writes dispatch slot (epoch & 1) while the previous launch runs, then STEP_EPOCH after its barrier.
//   BRISC sees the new epoch, invalidates the worker instruction caches, pushes the slot address to each
//   active TRISC's PCBuf (TRISCs block on PC_BUF) and to NCRISC_GO, runs its own kernel, waits for
//   NCRISC_GO == 0 and for each active TRISC to be back on PC_BUF with its Tensix thread idle (a BRISC read
//   of PCBUF(i)), then signals completion directly or via its column leader.
// Kernel ABI: entered with a0 = dispatch slot (args at a0 + 0); may clobber every register and must end by
// falling into fw.RET_STUB with all of its NoC transactions complete (sent and acked). Firmware does not
// drain the NoC between kernels. Before every launch with an active TRISC, the Tensix starts from the boot state:
// BRISC resets the shared state (reset_shared: config banks, Src bank sync, Dst, SFPU flags and L11, semaphores)
// and each TRISC resets its own thread (reset_thread: ThreadConfig, GPRs, RWCs, ADCs). Not reset: SFPU LRegs 0-7,
// SFPLOADMACRO config, MOP_CFG and REPLAY buffers (kernels load what they use), the global config words >= 180.
#include "noc.h"

#define SETC16(reg) (0xB2000000u | (reg) << 16)
#define CP_COORD    ((10u << 6) | (GRID_COLS + 2))  // CP core: (right, 10)

extern void run_kernel(u32 slot, u32 pc);

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP) "j brisc_main\n"
        ".text\n"
        "ncrisc_entry: " SET_SP(STACK_TOP) "j ncrisc_main\n"
        "trisc0_entry: li a0, 0\n j 1f\n"
        "trisc1_entry: li a0, 1\n j 1f\n"
        "trisc2_entry: li a0, 2\n"
        "1: " SET_SP(TRISC_STACK_TOP) "j trisc_main\n");
extern char ncrisc_entry[], trisc0_entry[], trisc1_entry[], trisc2_entry[];

static void noc_boot(u32 niu) {
  write32(NOC_REGS(niu) + NOC_CLEAR_OUTSTANDING, 0xFFFF);  // system firmware leaves tid 0 counts behind
  fence();
}

// Shared Tensix state, from BRISC into Tensix thread 0 with all three threads idle. Kernels that leave a Src bank
// with the wrong side (or the two sides one bank apart), a semaphore posted, or a Dst offset or config word set
// otherwise break the next kernel: e.g. a math thread that ends holding its Src banks makes the third such launch
// block in UNPACR_NOP. CLEARDVALID's reset is unsafe only with an unpack in flight, and the Tensix is idle here.
static void reset_shared(void) {
  write32(TENSIX_CFG + CFG_STATE_RESET * 4, 0);  // any write clears the bank's words 0..179 in hardware
  write32(TENSIX_CFG + (CFG_BANK_WORDS + CFG_STATE_RESET) * 4, 0);
  write32(CFG_ECC_SCRUBBER, 0x803);  // no read-back needed: none of the pushes below reads config
  TT(CLEARDVALID_RESET);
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

static void boot_subordinates(void) {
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
  for (u32 i = 0; i < 3; i++) { u32 v = read32(PCBUF(i)); __asm__ volatile("andi %0, %0, 0" : "+r"(v)); }
}

#ifdef PERF_COUNTERS
// Profiling build (TINYBH_PERF_COUNTERS=1): bracket each launch on this core with a start (cmd 1) / stop (cmd 2) of
// every Tensix perf counter bank, so the counters cover exactly this core's part of the kernel.
static void perf_cmd(u32 cmd) {
  static const u8 ctrls[] = PERF_CNT_CTRLS;
  for (u32 i = 0; i < 5; i++) { u32 a = DEBUG_REGS + ctrls[i]; write32(a, 0); write32(a, cmd); }
}
#else
#define perf_cmd(cmd)
#endif

// The next kernel's control region (CBs + sflags) must be zero when it starts. Zero it when a kernel *finishes* (and at
// boot), never at kernel start: once released, a fast core may already multicast data + an arrival flag into a peer that
// has not started yet, and a start-of-kernel clear would wipe that flag. The CP releases kernel N+1 only after every
// worker reported kernel N done, so nothing else writes this window in between.
static void zero_ctrl(u32 nbytes) {
  if (!nbytes) return;
  u32 end = CTRL_BASE + MIN(nbytes, CTRL_MAX);
  #pragma clang loop unroll_count(4)
  for (u32 a = CTRL_BASE; a < end; a += 4) write32(a, 0);
  fence();
}

NORETURN brisc_main(void) {
  configure_csr(0);
  invalidate_icache();
  enable_clock_gating();

  u32 node = read32(NODE_ID(0)), x = node & 63, y = (node >> 6 & 63) - 2;
  x -= x >= 10 ? 3 : 1;
  write32(DEVICE_ID, 0);
  write32(NUM_DEVICES, 1);
  write32(ETH_LINK_COUNT, 0);
  write32(CORE_X, x);
  write32(CORE_Y, y);
  write32(CORE_ID, x * 10 + y);
  write32(CORE_NOC, node & 0xFFF);
  write32(GRID_X, GRID_COLS);
  write32(GRID_Y, 10);
  write32(NUM_WORKERS, GRID_COLS * 10 - 2);
  write32(NUM_DRAM_BANKS, BANKS);
  write32(STEP_EPOCH, 0);
  write32(COLUMN_DONE, 0);

  noc_boot(0);
  reset_tensix();
  boot_subordinates();
  zero_ctrl(CTRL_MAX);
  write32(WORK_READY, 1);
  fence();

  for (u32 last = 0;;) {
    u32 ep;
    WAIT_FAST((ep = read32(STEP_EPOCH)) != last);
    last = ep;
    u32 slot = DISPATCH_SLOT0 + (ep & 1) * DISPATCH_SLOT_BYTES, pcs = slot + SLOT_PC;
    if (read32(slot + SLOT_ICACHE_INV)) invalidate_icache();
    perf_cmd(1);
    u32 pc = read32(pcs), nc = read32(pcs + 4), trisc = 0;
    if (nc) write32(NCRISC_GO, slot);
    for (u32 i = 0; i < 3; i++) trisc |= (read32(pcs + 8 + 4 * i) != 0) << i;
    if (trisc) {
      reset_shared();
      u32 v = read32(PCBUF(0));  // returns once Tensix thread 0 (which ran the reset) is idle
      __asm__ volatile("andi %0, %0, 0" : "+r"(v));
      for (u32 i = 0; i < 3; i++) if (trisc >> i & 1) write32(PCBUF(i), slot);
    }
    fence();
    if (pc) run_kernel(slot, pc);
    for (u32 i = 0; i < 3; i++) {
      if (trisc >> i & 1) { u32 v = read32(PCBUF(i)); __asm__ volatile("andi %0, %0, 0" : "+r"(v)); }
    }
    if (nc) WAIT_FAST(read32(NCRISC_GO) == 0);
    perf_cmd(2);
    zero_ctrl(read32(slot + SLOT_CTRL_BYTES));
    if (read32(slot + SLOT_COLUMN_COMPLETION)) {
      // Logical row 7 (NoC row 9) exists even in the final column, shared with the CP and DMA.
      u32 xcoord = read32(CORE_NOC) & 63;
      if (read32(CORE_Y) != 7) {
        noc_atomic_inc(0, COLUMN_DONE, (9u << 6) | xcoord);
        continue;
      }
      u32 peers = xcoord == GRID_COLS + 2 ? 7 : 9;
      WAIT_FAST(read32(COLUMN_DONE) == peers);
      write32(COLUMN_DONE, 0);
      fence();
    }
    noc_atomic_inc(0, CP_WORK_DONE, CP_COORD);
  }
}

NORETURN ncrisc_main(void) {
  configure_csr(0);
  noc_boot(1);
  write32(NCRISC_GO, 0);
  fence();
  for (;;) {
    u32 slot;
    WAIT_FAST((slot = read32(NCRISC_GO)) != 0);
    run_kernel(slot, read32(slot + SLOT_PC + 4));
    fence();
    write32(NCRISC_GO, 0);
  }
}

NORETURN trisc_main(u32 id) {
  configure_csr(1);
  for (;;) {
    fence();
    u32 slot = read32(PC_BUF);  // blocks (clock gated) until BRISC pushes a slot
    fence();  // Complete the blocking PCBuf load before issuing the independent invalidate store.
    // BRISC's invalidate does not reach a TRISC clock gated in the PC_BUF read, which then runs stale kernel code.
    // Invalidate this TRISC after wakeup on a code-cache miss, before the reset loop and first kernel fetch.
    if (read32(slot + SLOT_ICACHE_INV)) write32(CFG_RISCV_IC_INVALIDATE, 2u << id);
    // This thread's private state, which only it can write: ThreadConfig (ADDR_MODs, Dst offsets, CLR_DVALID,
    // SRCA/SRCB_SET, CFG_STATE_ID), its 64 Tensix GPRs, RWCs and ADCs.
    #pragma clang loop unroll(disable)
    for (u32 i = 0; i < THD_CFG_RESET; i++) {
      if (i < 64) write32(REGFILE + 4 * i, 0);
      if (i != THD_CFG_TTSYNC) write32(INSTRN_BUF, SETC16(i));
    }
    TT(SETRWC_ZERO);
    TT(SETADCXY_ZERO);
    TT(SETADCZW_ZERO);
    run_kernel(slot, read32(slot + SLOT_PC + 8 + 4 * id));
  }
}
