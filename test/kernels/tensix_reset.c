// Leaves Tensix state behind (arg 0 = 0) or reports what a launch starts with (arg 0 = 1), for the per-launch reset.
//   trisc0, dirty: give both SrcA and SrcB banks to math (UNPACR_NOP, which waits for the unpacker's own bank). Math
//                  never releases them, so without the firmware's Src bank reset the third launch blocks here.
//   trisc1, dirty: set Tensix GPR 5 and post semaphore 1.
//   trisc1, check: store GPR 5 and semaphore 1 to L1 OUT, OUT + 4 (both 0 after the reset).
#include "common.h"
#define OUT 0x20000
#define UNP_GIVE_A 0x43000121u  // UNPACR_NOP(Unpacker_Select=0, Set_Dvalid=1, Stall_Clr_Cntrl=1, Unpack_Pop=1)
#define UNP_GIVE_B 0x43800121u  // same, unpacker 1
#define SEMPOST_1  0xA4000008u  // SEMPOST(1 << 1)
#define SEM_VALUE(i) (0xFFE80020u + 4 * (i))  // PC_BUF SemaphoreAccess: load = value

__asm__(".section .entry, \"ax\", @progbits\n call body\n j _end\n");

void body(u32 slot) {
  u32 check = read32(slot);
#if ROLE == ROLE_TRISC0
  if (!check) { TT(UNP_GIVE_A); TT(UNP_GIVE_B); }
#elif ROLE == ROLE_TRISC1
  if (!check) {
    write32(REGFILE + 4 * 5, 0xABCD);
    TT(SEMPOST_1);
  } else {
    write32(OUT, read32(REGFILE + 4 * 5));
    write32(OUT + 4, read32(SEM_VALUE(1)));
  }
#endif
}
