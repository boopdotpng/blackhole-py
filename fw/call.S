// void run_kernel(u32 pc, u32 slot): call a kernel with a0 = slot. The kernel may clobber every register;
// it returns by falling into fw.RET_STUB, which jumps through RETURN_PC (return PC, then saved sp).
#include "hw.h"
.text
.global run_kernel
run_kernel:
  addi sp, sp, -64
  sw ra, 0(sp)
  sw gp, 4(sp)
  sw tp, 8(sp)
  sw s0, 12(sp)
  sw s1, 16(sp)
  sw s2, 20(sp)
  sw s3, 24(sp)
  sw s4, 28(sp)
  sw s5, 32(sp)
  sw s6, 36(sp)
  sw s7, 40(sp)
  sw s8, 44(sp)
  sw s9, 48(sp)
  sw s10, 52(sp)
  sw s11, 56(sp)
  li t1, RETURN_PC
  la t2, .Lreturned
  sw t2, 0(t1)
  sw sp, 4(t1)
  mv ra, t2
  mv t0, a0
  mv a0, a1
  jr t0
.Lreturned:
  li t1, RETURN_PC
  lw sp, 4(t1)
  lw ra, 0(sp)
  lw gp, 4(sp)
  lw tp, 8(sp)
  lw s0, 12(sp)
  lw s1, 16(sp)
  lw s2, 20(sp)
  lw s3, 24(sp)
  lw s4, 28(sp)
  lw s5, 32(sp)
  lw s6, 36(sp)
  lw s7, 40(sp)
  lw s8, 44(sp)
  lw s9, 48(sp)
  lw s10, 52(sp)
  lw s11, 56(sp)
  addi sp, sp, 64
  ret
