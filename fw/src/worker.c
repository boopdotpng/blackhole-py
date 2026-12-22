#include "noc.h"

__asm__(".section .entry, \"ax\", @progbits\n"
        "boot: " SET_SP(STACK_TOP) "j brisc_main\n"
        "brisc_ret: " SET_SP(STACK_TOP) "j brisc_done\n"
        "ncrisc_entry: " SET_SP(STACK_TOP) "j ncrisc_main\n"
        "ncrisc_ret: " SET_SP(STACK_TOP) "j ncrisc_next\n"
        "trisc0_entry: li a0, 0\n j 1f\n"
        "trisc1_entry: li a0, 1\n j 1f\n"
        "trisc2_entry: li a0, 2\n"
        "1: " SET_SP(TRISC_STACK_TOP) "j trisc_main\n"
        "trisc_ret: " SET_SP(TRISC_STACK_TOP) "j trisc_next\n"
        ".text\n");
extern char brisc_ret[], ncrisc_entry[], ncrisc_ret[], trisc0_entry[], trisc1_entry[], trisc2_entry[], trisc_ret[];

#define SETC16(reg) (0xB2000000u | (reg) << 16)
#define SLOT(ep) (DISPATCH_SLOT0 + ((ep) & 1) * DISPATCH_SLOT_BYTES)

// Enter a kernel: a0 = its kernargs, a1 = its program's base, and it returns to `ret`, a stub that resets the stack and
// continues in C from L1 state, so the kernel may clobber every register.
INLINE NORETURN run(u32 pc, u32 slot, char *ret) {
  register u32 a0 __asm__("a0") = slot + SLOT_ARGS, a1 __asm__("a1") = read32(slot + SLOT_BASE);
  register char *ra __asm__("ra") = ret;
  __asm__ volatile("jr %0" :: "r"(pc), "r"(a0), "r"(a1), "r"(ra) : "memory");
  __builtin_unreachable();
}

// ---- Tensix reset and the TRISCs ----

// Returns once Tensix thread i is idle (a read of its PC buffer). A store to PCBUF(i) would push, so drain the store queue
// with a fence instead: earlier instruction pushes are emitted before the read (ManualTTSync.md, MemoryOrdering.md).
static void tensix_idle(u32 i) { fence(); readback(PCBUF(i)); }

static __attribute__((noinline)) void reset_shared(void) {
  write32(TENSIX_CFG + CFG_STATE_RESET * 4, 0);  // any write clears the bank's words 0..179 in hardware
  write32(TENSIX_CFG + (CFG_BANK_WORDS + CFG_STATE_RESET) * 4, 0);
  write32(CFG_ECC_SCRUBBER, 0x803);  // no read-back needed: none of the pushes below reads config
  // Static compiler-invariant TRISC prologue defaults (eliminates ~200 B of RMWCIBs per image):
  //   word 1: MATH.fp32_dst_acc|sfpu_fp32_acc|dst_fmt(F32)|srca_unsigned|srcb_unsigned
  //   words 24,28,70,71: PACK edge_mask=0xffff, reads_per_xy_plane=16, disable_zero_compress=1, downsample_mask=0xffff
  //   words 50,72,73,120,121: UNPACK[0].add_dst_addr_cntr=1, UNPACK[0/1].override_fmt=1 & disable_zero_compress=1
  write32(TENSIX_CFG + 1 * 4, 0x60018000u);
  static const unsigned short init_cfg[][2] = {
    {24, 0xffff}, {28, 0x1000}, {50, 0x100}, {70, 1}, {71, 0xffff}, {72, 0x4000}, {73, 1}, {120, 0x4000}, {121, 1},
  };
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < sizeof(init_cfg) / sizeof(init_cfg[0]); i++) write32(TENSIX_CFG + (u32)init_cfg[i][0] * 4, init_cfg[i][1]);
  TT(CLEARDVALID_RESET);
  TT(ZEROSRC_ALL);
  TT(ZEROACC_ALL);
  TT(SFPENCC_RESET);
  TT(NOP);
  TT(SFPLOADI_MINUS1);
  TT(SFPCONFIG_L11);
  TT(SEMINIT_ALL);
}

static __attribute__((noinline)) void reset_tensix(void) {
  #pragma clang loop unroll(full)
  for (u32 a = TENSIX_CFG + 4 * CFG_GLOBAL_BASE; a < TENSIX_CFG + 4 * CFG_BANK_WORDS; a += 4)
    if (a - CFG_RISCV_IC_INVALIDATE >= 8) write32(a, 0);  // keep 185 (icache invalidate) and 186 (PRNG seed)
  write32(CFG_RISC_PREFETCH_CTRL, 0x11F);
  write32(TENSIX_CFG + 220 * 4, 3);  // DEST_ACCESS: SWIZZLE_32B | REMAP_ADDRS
}

// A hung routine can leave a STALLWAIT/SEMWAIT latched in a Tensix thread's Wait Gate, and soft reset doesn't clear it
// (SoftReset.md): the thread then never goes idle. TRISC0 releases semaphore waits (release_semaphores), then BRISC hands
// math both Src banks, which releases a math instruction or STALLWAIT waiting for its operands.
static void release_srcs(void) {
  WAIT_FAST(read32(TRISC_BOOT) == 1);  // thread 0 may itself be held by a semaphore wait
  TT(CLEARDVALID_RESET);  // every bank to the unpackers, so the two pushes below can't block
  TT(STALL_UNP_MATH);     // Matrix Unit must finish Reset before Unpacker gives Src banks back
  TT(UNP_GIVE_SRCA);
  TT(UNP_GIVE_SRCB);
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
  release_srcs();
  tensix_idle(0); tensix_idle(1); tensix_idle(2);
}

static void zero_ctrl(u32 bytes) {
  // The control region is allocated in 16-byte units.
  for (u32 a = KERNEL_CTRL; a < KERNEL_CTRL + bytes; a += 16) {
    write32(a, 0); write32(a + 4, 0); write32(a + 8, 0); write32(a + 12, 0);
  }
  fence();
}

// Whether code was written since `last` (a private word) was updated: a worker may have sat launches out, and a DMA-only one never
// wakes the TRISCs, so BRISC keeps their generation apart from its own.
INLINE u32 new_code(u32 slot, u32 last) {
  u32 gen = read32(slot + SLOT_CODE_GEN), stale = read32(last) != gen || (read32(slot + SLOT_FLAGS) & SLOT_NEW_CODE);
  write32(last, gen);
  return stale;
}

// This core's place in its column's completion barrier, which rarely changes. NoC0 only goes right and down, NoC1 left and up, both
// wrapping, and the CP is at the right edge, a row above the bottom one. The go reaches a column later the further right it is. So
// - the left columns meet at the bottom and report on NoC1: up one row and around the left edge
// - the right ones meet a row above the CP's, those below going up on NoC1, and report on NoC0: down one row and right
static COLD void set_column(u32 active) {
  u32 x = read32(CORE_X), y = read32(CORE_Y), n = active - x * GRID_ROWS, right = x >= 7;
  n = MIN(n, GRID_ROWS);
  u32 lead = right ? MIN(n, GRID_ROWS - 2) - 1 : n - 1;
  write32(COL_ACTIVE, active);
  write32(COL_MEMBERS, n);
  write32(COL_LEADER, y == lead ? 0 : (lead + 2) << 6 | (read32(CORE_NOC) & 63));
  write32(COL_NIU, y == lead ? !right : y > lead);
}
INLINE void column(u32 slot) {
  u32 active = read32(slot + SLOT_ACTIVE);
  if (active != read32(COL_ACTIVE)) set_column(active);
}

// Count this core in at `remote` of tile `coord`: noc_atomic_inc in two halves, so that sending it takes one store. The other RISC's
// initiator is free by then (BRISC: NCRISC_GO is 0, a leader's NCRISC: COL_SELF is set).
INLINE volatile u32 *arm(u32 remote, u32 coord) {
  u32 niu = read32(COL_NIU);
  volatile u32 *c = CMD_BUF(niu, ATOMIC_BUF);
  fence();
  while (!noc_free(niu, ATOMIC_BUF)) {}
  c[TARG_LO] = remote;
  c[TARG_COORD] = coord;
  return &c[CMD_CTRL];
}

// Which NoC this launch gives the shared DRAM endpoint to.
INLINE void ports(u32 niu, u32 slot) {
  u32 reads = read32(slot + SLOT_FLAGS) & PROG_READ_PORTS;
  if (reads != Q->reads) q_ports(niu, reads);
}

// Everything a launch can have ready is, before this waits: with Tensix reset (thread 0 ran it) and the queue empty.
NORETURN brisc_launch(void) {
  u32 ep;
  q_reset(0);
  tensix_idle(0);
  WAIT_FAST((ep = read32(STEP_EPOCH)) != 0);
  u32 slot = SLOT(ep);
  if (new_code(slot, LAST_CODE_GEN)) {
    invalidate_icache();
    readback(CFG_RISCV_IC_INVALIDATE);
  }
  if (read32(slot + SLOT_PMC) | read32(slot + SLOT_PMC + 4)) ((void (*)(u32))FW_PMC)(0);
  if (!(read32(slot + SLOT_FLAGS) & PROG_DMA_ONLY)) {
    u32 go = slot | new_code(slot, TRISC_CODE_GEN);
    for (u32 i = 0; i < 3; i++) write32(PCBUF(i), go);
  }
  write32(NCRISC_GO, slot);
  fence();
  write32(THIS_SLOT, slot);
  column(slot);
  ports(0, slot);
  run(read32(slot + SLOT_PC), slot, brisc_ret);
}

// The posted multicasts and credits (lib.c fw_bcast) of this RISC on `niu` have left L1: a kernel's own WAIT(0) drains only its
// transfers. Each RISC waits for its own as soon as its kernel returns, usually while others still run.
INLINE void posted_drain(u32 niu, u32 buf) {
  noc_drain(niu, buf);
  for (;;) {  // the loads go out together, 1.5 cycles each instead of 7
    u32 a = read32(OUTGOING(niu, 2)), b = read32(OUTGOING(niu, 3)), c = read32(OUTGOING(niu, 4));
    if (!(a | b | c)) break;
    fence();
  }
}

// Once every role is done, zero the kernel's CB counters, then report this worker done. Not the other way around: the next kernel
// starts on every worker once all have reported, and its peers' NoC credits may then land here.
NORETURN brisc_done(void) {
  u32 slot = read32(THIS_SLOT), tensix = !(read32(slot + SLOT_FLAGS) & PROG_DMA_ONLY), ctrl = read32(slot + SLOT_CTRL);
  u32 leader = read32(COL_LEADER);
  posted_drain(0, MCAST_BUF);
  posted_drain(1, READ_BUF);
  if (tensix) {
    fence();
    for (u32 i = 0; i < 3; i++) readback(PCBUF(i));
  }
  WAIT_FAST(read32(NCRISC_GO) == 0);
  if (read32(slot + SLOT_PMC) | read32(slot + SLOT_PMC + 4)) ((void (*)(u32))FW_PMC)(slot);
  // Meanwhile have all three TRISCs restore their thread-local state.
  if (tensix) for (u32 i = 0; i < 3; i++) write32(PCBUF(i), 0);
  volatile u32 *fire = leader ? arm(COL_DONE, leader) : 0;
  zero_ctrl(ctrl);
  write32(STEP_EPOCH, 0);  // a worker can sit out an arbitrary number of epochs, even across wrap
  fence();
  if (leader) *fire = 1;
  else { write32(COL_SELF, 1); fence(); }
  noc_forget();  // the kernel may have used the initiators behind the library's back
  if (tensix) {
    tensix_idle(0); tensix_idle(1); tensix_idle(2);  // finish the thread resets before resetting shared state
    // Overlap shared reset with the completion barrier. brisc_launch waits for thread 0 before releasing the TRISCs.
    reset_tensix();
    reset_shared();
  }
  brisc_launch();
}

NORETURN brisc_main(void) {
  configure_csr(0);
  invalidate_icache();
  write32(LAST_CODE_GEN, 0);
  write32(TRISC_CODE_GEN, 0);
  write32(COL_ACTIVE, 0);
  u32 node = read32(NODE_ID(0)), x = node & 63, y = (node >> 6 & 63) - 2;
  x -= x >= 10 ? 3 : 1;
  write32(CORE_X, x);
  write32(CORE_Y, y);
  write32(CORE_ID, x * GRID_ROWS + y);
  write32(CORE_NOC, node & 0xFFF);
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

NORETURN ncrisc_next(void) {
  posted_drain(1, MCAST_BUF);
  fence();
  write32(NCRISC_GO, 0);
  fence();
  noc_forget();
  q_reset(1);
  u32 slot = read32(THIS_SLOT);
  if (slot && !read32(COL_LEADER)) {
    // The column's leader: wait for it and count it in at the CP.
    u32 others = read32(COL_MEMBERS) - 1, cp = read32(CP_NOC);
    WAIT_FAST(read32(COL_SELF));
    write32(COL_SELF, 0);
    volatile u32 *fire = arm(CP_WORK_DONE, cp);
    WAIT_FAST(read32(COL_DONE) == others);
    *fire = 1;
    write32(COL_DONE, 0);  // nobody counts again before the next go, which waits for this one
    fence();
    noc_forget();
  }
  WAIT_FAST((slot = read32(NCRISC_GO)) != 0);
  if (new_code(slot, LAST_CODE_GEN)) spin(10);  // drain the pipeline after BRISC's invalidate
  write32(THIS_SLOT, slot);
  column(slot);
  ports(1, slot);
  run(read32(slot + SLOT_PC + 4), slot, ncrisc_ret);
}

NORETURN ncrisc_main(void) {
  configure_csr(0);
  q_init(1);
  write32(THIS_SLOT, 0);
  write32(COL_ACTIVE, 0);
  write32(LAST_CODE_GEN, 0);
  ncrisc_next();
}

static void release_semaphores(void) {
  for (u32 a = SEM_ACCESS(0); a < SEM_ACCESS(8); a += 4)
    #pragma clang loop unroll(disable)
    for (u32 n = 0; n < 15; n++) write32(a, 1);  // 15 decrements: the largest value a semaphore holds
  for (u32 a = SEM_ACCESS(0); a < SEM_ACCESS(8); a += 4) write32(a, 0);
  fence();
  write32(TRISC_BOOT, 1);
}

static __attribute__((noinline)) void trisc_reset(u32 id) {
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < 64; i++) write32(REGFILE + 4 * i, 0);
  // Emit consecutive immediate SETC16 instructions so the TRISC can fuse four pushes at a time.
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < THD_CFG_RESET; i++)
    if (i != THD_CFG_TTSYNC) TT(SETC16(i));
  TT(SETRWC_ZERO);
  TT(SETADCXY_ZERO);
  TT(SETADCZW_ZERO);
  // Static compiler-invariant ThreadConfig defaults (ADDR_MOD[7].dst_incr=2 on TRISC1, PACK_ADDR_MOD[1..2] on TRISC2).
  if (id == 1) write32(INSTRN_BUF, SETC16(35) | 0x2u);
  else if (id == 2) { write32(INSTRN_BUF, SETC16(38) | 0x2820u); write32(INSTRN_BUF, SETC16(39) | 0x1020u); }
  fence();
}

#ifndef TRISC_FUSE
#define TRISC_FUSE 1
#endif

// BRISC's icache invalidate doesn't reach a TRISC clock gated in its PC_BUF read: each invalidates its own after wakeup.
NORETURN trisc_next(void) {
  u32 id = read32(TRISC_ID), slot;
  while (!(slot = read32(PC_BUF))) trisc_reset(id);
  fence();
  if (slot & 1) {  // new code (brisc_launch)
    slot &= ~1u;
    write32(CFG_RISCV_IC_INVALIDATE, 2u << id);
    readback(CFG_RISCV_IC_INVALIDATE);
    spin(10);  // InstructionCache.md: drain 20 instructions already fetched from the old image
  }
  run(read32(slot + SLOT_PC + 8 + 4 * id), slot, trisc_ret);
}

NORETURN trisc_main(u32 id) {
  configure_csr(TRISC_FUSE);
  write32(TRISC_ID, id);
  if (id == 0) release_semaphores();
  trisc_reset(id);
  trisc_next();
}
