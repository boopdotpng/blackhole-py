// Kernel ABI check: a0 = dispatch slot (args at offset 0); core info is at fixed L1 addresses.
#include "common.h"
#define OUT (0x20000 + 16 * ROLE)

__asm__(".section .entry, \"ax\", @progbits\n call body\n j _end\n");

void body(u32 slot) {
  write32(OUT + 0, read32(CORE_ID));
  write32(OUT + 4, read32(slot + 4 * ROLE));
  write32(OUT + 8, read32(OUT + 8) + 1);
}
