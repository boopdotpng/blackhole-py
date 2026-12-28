/* 58-byte RNMI hot-reload trampoline placed in L2CPU external peripheral scratch (0x2001_0100).
 * Host asserts RNMI_TRIG (0x2001_0414 = 0xF) to park all 4 harts, writes new firmware into coherent
 * DDR and updates reset vectors (0x2001_0000 + 8*hart), then clears RNMI_TRIG = 0. Each hart flushes
 * its L1I cache and mnret's cleanly into the new entry point with NMIE=1 — zero ASIC resets ever. */
.section .text, "ax"
.global _rnmi
_rnmi:
    csrw  mie, zero
    lui   a0, 0x20010         /* 0x2001_0000 */
    csrr  a1, mhartid
    add   a2, a0, a1
    li    a3, 1
    sb    a3, 0x13c(a2)       /* parked[hartid] = 1 */
1:  lw    a3, 0x414(a0)       /* wait for host to clear RNMI trigger */
    bnez  a3, 1b
    sb    zero, 0x13c(a2)     /* parked[hartid] = 0 */
    fence.i
    slli  a1, a1, 3
    add   a0, a0, a1
    ld    a0, 0(a0)           /* load per-hart reset vector */
    csrw  0x351, a0           /* mnepc = entry PC */
    li    a1, 0x1800          /* mnstatus.MNPP = 3 (M-mode) */
    csrw  0x353, a1
    .word 0x70200073          /* mnret -> PC=mnepc, NMIE=1 */
