// Run the production engine as a kernel with only its FIFO-level input masked.
// This exercises stale-entry handling on a real NIU without leaving stale traffic
// there. The kernel arguments hold the DRAM address followed by the stream table.
#include "noc.h"
#define read32(addr) ((addr) == NOC_REGS(0) + 0x64 ? read32(addr) & read32(CTRL_BASE + 64) : read32(addr))
#define STREAMS_RUN_ONLY
#include "streams.c"

__asm__(".section .entry,\"ax\"\n"
        "mv a1, a0\n addi a0, a0, 8\n li a2, 0\n call streams_run\n"
        "li t0, " STR(RETURN_PC) "\n lw t0, 0(t0)\n jr t0\n .text\n");
