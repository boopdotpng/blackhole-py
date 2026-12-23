// Hardware MMIO registers, Tensix reset opcodes, NoC definitions, and low-level helpers.
#pragma once
#include "abi.hpp"

#define INLINE   static inline __attribute__((always_inline))
#define NORETURN [[noreturn]] void
#define COLD     __attribute__((noinline, minsize))

template <typename T> constexpr T min_v(T a, T b) { return a < b ? a : b; }
template <typename T> constexpr T max_v(T a, T b) { return a > b ? a : b; }

// Sequence numbers wrap. Live counters stay less than half a cycle apart.
constexpr bool before(u32 a, u32 b) { return static_cast<s32>(a - b) < 0; }

INLINE void fence() { __asm__ volatile("fence" ::: "memory"); }
INLINE u32 read32(u32 a) { return *reinterpret_cast<volatile u32 *>(a); }
INLINE u16 read16(u32 a) { return *reinterpret_cast<volatile u16 *>(a); }
INLINE u8  read8(u32 a)  { return *reinterpret_cast<volatile u8 *>(a); }
INLINE void write32(u32 a, u32 v) { *reinterpret_cast<volatile u32 *>(a) = v; }
INLINE void write16(u32 a, u16 v) { *reinterpret_cast<volatile u16 *>(a) = v; }
INLINE void write8(u32 a, u8 v)   { *reinterpret_cast<volatile u8 *>(a) = v; }
INLINE void write_words(u32 addr, auto... words) {
  ((write32(addr, words), addr += 4), ...);
}
INLINE void readback(u32 a) { u32 v = read32(a); __asm__ volatile("andi %0, %0, 0" : "+r"(v)); }

INLINE void spin(u32 n) { __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n)); }
inline constexpr u32 POLL_BACKOFF = 64;
#define WAIT_FAST(cond) do { while (!(cond)) fence(); fence(); } while (0)
#define WAIT_SLOW(cond) do { while (!(cond)) { fence(); spin(POLL_BACKOFF); } fence(); } while (0)

// ---- Local RAM, stacks, reset & wall clock ----
inline constexpr u32 LOCAL_MEM                = 0xFFB00000;
inline constexpr u32 LAST_CODE_GEN            = LOCAL_MEM + 0x7F0;
inline constexpr u32 THIS_SLOT                = LOCAL_MEM + 0x7E8;
inline constexpr u32 TRISC_CODE_GEN           = LOCAL_MEM + 0x7E4;
inline constexpr u32 COL_ACTIVE               = LOCAL_MEM + 0x7E0;
inline constexpr u32 COL_LEADER               = LOCAL_MEM + 0x7DC;
inline constexpr u32 COL_MEMBERS              = LOCAL_MEM + 0x7D8;
inline constexpr u32 COL_NIU                  = LOCAL_MEM + 0x7D4;
inline constexpr u32 TRISC_ID                 = LOCAL_MEM + 0x7F4;
#define STACK_TOP_IMM       0xFFB01FF0
#define TRISC_STACK_TOP_IMM 0xFFB00FF0
inline constexpr u32 STACK_TOP                = STACK_TOP_IMM;
inline constexpr u32 TRISC_STACK_TOP          = TRISC_STACK_TOP_IMM;

inline constexpr u32 PERF_DEBUG               = 0xFFB12000;
inline constexpr u32 SOFT_RESET               = 0xFFB121B0;
inline constexpr u32 RESET_BRISC              = 1u << 11;
inline constexpr u32 RESET_NCRISC             = 1u << 18;
inline constexpr u32 RESET_ALL                = 0x47800;
inline constexpr u32 WALL_CLOCK_L             = 0xFFB121F0;
inline constexpr u32 WALL_CLOCK_H             = 0xFFB121F4;
inline constexpr u32 TRISC0_RESET_PC          = 0xFFB12228;
inline constexpr u32 TRISC_RESET_PC_OVERRIDE  = 0xFFB12234;
inline constexpr u32 NCRISC_RESET_PC          = 0xFFB12238;
inline constexpr u32 NCRISC_RESET_PC_OVERRIDE = 0xFFB1223C;

// ---- Tensix MMIO & reset instructions ----
inline constexpr u32 REGFILE                  = 0xFFE00000;
inline constexpr u32 INSTRN_BUF               = 0xFFE40000;
inline constexpr u32 PC_BUF                   = 0xFFE80000;
constexpr u32 pcbuf(u32 i)      { return PC_BUF + i * 0x10000; }
constexpr u32 sem_access(u32 i) { return 0xFFE80020 + 4 * i; }
inline constexpr u32 TENSIX_CFG               = 0xFFEF0000;

inline constexpr u32 CFG_STATE_RESET          = 4;
inline constexpr u32 CFG_GLOBAL_BASE          = 180;
inline constexpr u32 CFG_BANK_WORDS           = 224;
inline constexpr u32 CFG_ECC_SCRUBBER         = TENSIX_CFG + 3 * 4;
inline constexpr u32 CFG_RISCV_IC_INVALIDATE  = TENSIX_CFG + 185 * 4;
inline constexpr u32 CFG_RISC_PREFETCH_CTRL   = TENSIX_CFG + 208 * 4;
inline constexpr u32 THD_CFG_TTSYNC           = 56;
inline constexpr u32 THD_CFG_RESET            = 67;

namespace tt_op {
inline constexpr u32 ZEROACC_ALL       = 0x10180000;
inline constexpr u32 SFPENCC_RESET     = 0x8A00300A;
inline constexpr u32 NOP               = 0x02000000;
inline constexpr u32 SFPLOADI_MINUS1   = 0x7100BF80;
inline constexpr u32 SFPCONFIG_L11     = 0x910000B0;
inline constexpr u32 SEMINIT_ALL       = 0xA3F003FC;
inline constexpr u32 ZEROSRC_ALL       = 0x11000007;
inline constexpr u32 CLEARDVALID_RESET = 0x36000001;
inline constexpr u32 STALL_UNP_MATH    = 0xA2040010;
inline constexpr u32 UNP_GIVE_SRCA     = 0x43000101;
inline constexpr u32 UNP_GIVE_SRCB     = 0x43800101;
inline constexpr u32 SETRWC_ZERO       = 0x3700000F;
inline constexpr u32 SETADCXY_ZERO     = 0x51E0000F;
inline constexpr u32 SETADCZW_ZERO     = 0x54E0000F;
constexpr u32 setc16(u32 reg, u16 val = 0) { return 0xB2000000u | (reg << 16) | val; }

// Each opcode must be an immediate. Rotate its high two bits into the RV32 instruction tag.
template <u32 Word> INLINE void emit_one() {
  __asm__ volatile(".word %0" :: "i"((Word << 2) | (Word >> 30)) : "memory");
}
template <u32... Words> INLINE void emit() { (emit_one<Words>(), ...); }
}  // namespace tt_op

// ---- NoC NIU registers & DRAM topology ----
inline constexpr u32 NOC0_REGS             = 0xFFB20000;
inline constexpr u32 NOC_INSTANCE_OFFSET   = 0x10000;
inline constexpr u32 CMD_BUF_STRIDE        = 0x800;
inline constexpr u32 NOC_MAX_BURST         = 0x4000;
inline constexpr u32 NOC_CLEAR_OUTSTANDING = 0x60;
inline constexpr u32 NOC_CMD_BUF_AVAIL     = 0x64;
inline constexpr u32 NOC_NIU_CFG_0         = 0x100;
inline constexpr u32 NOC_ID_LOGICAL        = 0x148;
inline constexpr u32 NOC_OUTSTANDING       = 0x240;
inline constexpr u32 NOC_OUTGOING          = 0x280;
inline constexpr u32 NIU_CFG_FIFO_EN       = 1u << 16;
inline constexpr u32 CTRL_WRITE            = 1u << 1;
inline constexpr u32 CTRL_RESP_MARKED      = 1u << 4;
inline constexpr u32 CTRL_BRCST_PACKET     = 1u << 5;
inline constexpr u32 CTRL_VC_STATIC        = 1u << 7;
constexpr u32 static_vc(u32 vc) { return CTRL_VC_STATIC | (vc << 13); }

inline constexpr u32 PCIE_COORD = (1u << 24) | (24u << 6) | 19u;

// ---- Common CPU helpers ----
INLINE void timestamp(u32 addr) {
  u32 hi, lo;
  do { hi = read32(WALL_CLOCK_H); lo = read32(WALL_CLOCK_L); } while (hi != read32(WALL_CLOCK_H));
  write_words(addr, lo, hi);
}

static __attribute__((noinline, unused)) void configure_csr(u32 fuse) {
  __asm__ volatile("csrsi 0x7c0, 2" ::: "memory");
  fence();
  if (!fuse) { u32 v = 1u << 18; __asm__ volatile("csrs 0x7c0, %0" :: "r"(v) : "memory"); }
  __asm__ volatile("csrci 0x7c0, 2" ::: "memory");
  fence();
  __asm__ volatile("csrci 0x7c0, 8" ::: "memory");
}

INLINE void invalidate_icache() {
  write32(CFG_RISCV_IC_INVALIDATE, 0x1F);
  fence();
}

#define STR_(x) #x
#define STR(x)  STR_(x)
#define SET_SP(stack) "li sp, " STR(stack##_IMM) "\n"
