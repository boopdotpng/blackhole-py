// Barebones 5-RISC worker stub for libttsim.so (host-driven per-kernel reset).
#include "noc.hpp"

// Jump table at 0x200 matching fw/abi.hpp (preserves t1..t6 via -ffixed-*).
__asm__(".section .entry, \"ax\", @progbits\n"
        "j _brisc_boot\n"            // 0x200: boot
        "j fw_wait\n"                // 0x204: FW_WAIT
        "j fw_atomic\n"              // 0x208: FW_ATOMIC
        "j fw_bcast\n"               // 0x20C: FW_BCAST
        "j fw_send\n"                // 0x210: FW_SEND
        "j fw_dma\n"                 // 0x214: FW_DMA
        "j fw_exchange\n"            // 0x218: FW_EXCHANGE
        "j fw_put\n"                 // 0x21C: FW_PUT
        "j fw_mcast\n"               // 0x220: FW_MCAST
        "_brisc_boot:  " SET_SP(STACK_TOP)       "j brisc_main\n"
        "brisc_ret:    " SET_SP(STACK_TOP)       "j brisc_done\n"
        "ncrisc_entry: " SET_SP(STACK_TOP)       "j ncrisc_main\n"
        "ncrisc_ret:   " SET_SP(STACK_TOP)       "j ncrisc_done\n"
        "trisc0_entry: li a0, 0\n j 1f\n"
        "trisc1_entry: li a0, 1\n j 1f\n"
        "trisc2_entry: li a0, 2\n"
        "1: " SET_SP(TRISC_STACK_TOP) "j trisc_main\n"
        "trisc_ret:    " SET_SP(TRISC_STACK_TOP) "j trisc_done\n"
        ".text\n");

extern "C" {
extern char brisc_ret[], ncrisc_entry[], ncrisc_ret[], trisc0_entry[], trisc1_entry[], trisc2_entry[], trisc_ret[];
}

// Host <-> tile handshakes in unused L1 space [0x180..0x1C0).
inline constexpr u32 SIM_DONE  = 0x180;  // u32[5]: 0=BRISC, 1=NCRISC, 2..4=TRISC0..2
inline constexpr u32 SIM_GO    = 0x194;  // BRISC -> subordinates: start kernel
inline constexpr u32 SIM_READY = 0x198;  // u32[4]: 0=NCRISC, 1..3=TRISC0..2 init done

INLINE void sim_pause() { __asm__ volatile(".word 0x0100000f" ::: "memory"); }
NORETURN sim_halt(u32 slot) {
  fence();
  write32(SIM_DONE + 4 * slot, 1);
  fence();
  for (;;) sim_pause();
}

template<bool loopback> static void sim_bcast_all(u32 addr, u32 size, u32 niu, u32 sent, u32 val, u32 src, u32 peers);

// Include the real worker NoC library (with RECT_ALL routed through sim_bcast_all to avoid noc_brcst_exclude).
#include "worker_services_sim.hpp"

template<bool loopback> static void sim_bcast_all(u32 addr, u32 size, u32 niu, u32 sent, u32 val, u32 src, u32 peers) {
  u32 active = reinterpret_cast<const DispatchSlot *>(read32(THIS_SLOT))->active;
  if (active <= 1) {
    if (loopback && size && addr != src) { copy_l1(addr, src, size); fence(); }
    if (sent) write32(sent, val);
    return;
  }
  u32 cols = active / GRID_ROWS, rows = active % GRID_ROWS;
  auto make_rect = [&](u32 x0, u32 y0, u32 x1, u32 y1) -> WorkerRect {
    u32 lo = (y0 << 6) | x0, hi = (y1 << 6) | x1;
    if (lo == hi) return {lo, CTRL_WRITE | static_vc(5), 0};
    return {niu ? ((hi << 12) | lo) : ((lo << 12) | hi), CTRL_WRITE | CTRL_BRCST_PACKET | static_vc(5), 0};
  };
  if (cols) bcast_send<loopback>(addr, size, niu, make_rect(1, 2, noc_x(cols - 1), 11), sent, val, src, peers);
  if (rows) bcast_send<loopback>(addr, size, niu, make_rect(noc_x(cols), 2, noc_x(cols), 1 + rows), sent, val, src, 0);
}

namespace {

[[noreturn]] INLINE void run(u32 pc, const DispatchSlot *slot, char *ret) {
  register u32 a0 __asm__("a0") = reinterpret_cast<u32>(slot->args);
  register char *ra __asm__("ra") = ret;
  __asm__ volatile("jr %0" :: "r"(pc), "r"(a0), "r"(ra) : "memory");
  __builtin_unreachable();
}

INLINE void ports(u32 niu, const DispatchSlot *slot) {
  u32 reads = slot->flags & PROG_READ_PORTS;
  if (reads != Q->reads) q_ports(niu, reads);
}

INLINE void posted_drain(u32 niu, u32 buf) {
  noc_drain(niu, buf);
  WAIT_FAST(!(read32(outgoing_reg(niu, 2)) | read32(outgoing_reg(niu, 3)) | read32(outgoing_reg(niu, 4))));
}

__attribute__((noinline)) void sim_reset_shared() {
  // Only write TENSIX_CFG words modeled by ttsim (skips word 4 and word 71 Downsample_mask).
  static constexpr struct { u16 word, value; } shared_cfg[] = {
    {24, 0xFFFFu}, {28, 16u << 8}, {50, 1u << 8}, {70, 1u},
    {72, 1u << 14}, {73, 1u}, {120, 1u << 14}, {121, 1u},
  };
  write32(TENSIX_CFG + 4, (1u << 30) | (1u << 29) | (1u << 16) | (1u << 15));
  #pragma clang loop unroll(full)
  for (const auto &c : shared_cfg) write32(TENSIX_CFG + u32(c.word) * 4, c.value);
  write32(TENSIX_CFG + 220 * 4, 3u);
  using namespace tt_op;
  emit<ZEROSRC_ALL, ZEROACC_ALL, SFPENCC_RESET,
       NOP, SFPLOADI_MINUS1, SFPCONFIG_L11>();
  for (u32 i = 0; i < 8; i++) write32(INSTRN_BUF, 0xA3F00000u | ((1u << i) << 2));
}

template <u32... Regs> INLINE void clear_regs() { (tt_op::emit<tt_op::setc16(Regs)>(), ...); }

__attribute__((noinline)) void sim_trisc_reset(u32 id) {
  #pragma clang loop unroll(full)
  for (u32 i = 0; i < 64; i++) write32(REGFILE + 4 * i, 0);
  // Only clear thread config regs present in ttsim's FOR_EACH_THREAD_CFG_REG.
  clear_regs<0, 1, 2, 3, 5, 7, 11, 12, 13, 14, 15, 16, 17, 18, 19,
             28, 29, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41,
             47, 48, 49, 50, 51, 52, 53, 54>();
  using namespace tt_op;
  emit<SETRWC_ZERO, SETADCXY_ZERO, SETADCZW_ZERO>();
  if (id == 1) write32(INSTRN_BUF, setc16(35, 2u));
  else if (id == 2) {
    write32(INSTRN_BUF, setc16(38, (1u << 5) | (1u << 11) | (1u << 13)));
    write32(INSTRN_BUF, setc16(39, (1u << 5) | (1u << 12)));
  }
  fence();
  readback(PC_BUF + 4);  // TENSIX_SYNC: wait for reset instructions to finish
}

}  // namespace

extern "C" {

NORETURN brisc_done() {
  drain();
  posted_drain(0, MCAST_BUF);
  sim_halt(0);
}

NORETURN brisc_main() {
  configure_csr(0);
  invalidate_icache();
  u32 node = read32(node_id_reg(0)), x = node & 63u, y = ((node >> 6) & 63u) - 2;
  x -= x >= 10 ? 3u : 1u;
  write32(CORE_X, x);
  write_words(CORE_Y, y, x * GRID_ROWS + y, node & 0xFFFu);
  q_init(0);
  noc_init(0);
  noc_init(1);
  q_reset(0);
  const auto *slot = reinterpret_cast<const DispatchSlot *>(DISPATCH_SLOT0);
  write32(THIS_SLOT, DISPATCH_SLOT0);
  ports(0, slot);

  write32(NCRISC_RESET_PC, reinterpret_cast<u32>(ncrisc_entry));
  write32(NCRISC_RESET_PC_OVERRIDE, 1);
  bool tensix = !(slot->flags & PROG_DMA_ONLY);
  if (tensix) {
    sim_reset_shared();
    write_words(TRISC0_RESET_PC, reinterpret_cast<u32>(trisc0_entry), reinterpret_cast<u32>(trisc1_entry),
                reinterpret_cast<u32>(trisc2_entry));
    write32(TRISC_RESET_PC_OVERRIDE, 7);
    fence();
    write32(SOFT_RESET, 0);
    while (!(read32(SIM_READY + 0) & read32(SIM_READY + 4) & read32(SIM_READY + 8) & read32(SIM_READY + 12))) sim_pause();
  } else {
    write32(SIM_DONE + 8, 1);
    write32(SIM_DONE + 12, 1);
    write32(SIM_DONE + 16, 1);
    fence();
    write32(SOFT_RESET, 0x7000);  // release BRISC + NCRISC, hold TRISC0..2
    while (!read32(SIM_READY + 0)) sim_pause();
  }
  fence();
  write32(SIM_GO, 1);
  fence();
  run(slot->pc[0], slot, brisc_ret);
}

NORETURN ncrisc_done() {
  drain();
  posted_drain(1, MCAST_BUF);
  sim_halt(1);
}

NORETURN ncrisc_main() {
  configure_csr(0);
  q_init(1);
  q_reset(1);
  const auto *slot = reinterpret_cast<const DispatchSlot *>(DISPATCH_SLOT0);
  write32(THIS_SLOT, DISPATCH_SLOT0);
  ports(1, slot);
  fence();
  write32(SIM_READY + 0, 1);
  fence();
  while (!read32(SIM_GO)) sim_pause();
  fence();
  run(slot->pc[1], slot, ncrisc_ret);
}

NORETURN trisc_done() {
  fence();
  readback(PC_BUF + 4);  // TENSIX_SYNC: wait for thread's Tensix pipeline to drain
  sim_halt(2 + read32(TRISC_ID));
}

NORETURN trisc_main(u32 id) {
  configure_csr(0);
  write32(TRISC_ID, id);
  sim_trisc_reset(id);
  fence();
  write32(SIM_READY + 4 * (1 + id), 1);
  fence();
  while (!read32(SIM_GO)) sim_pause();
  fence();
  const auto *slot = reinterpret_cast<const DispatchSlot *>(DISPATCH_SLOT0);
  run(slot->pc[2 + id], slot, trisc_ret);
}

}  // extern "C"
