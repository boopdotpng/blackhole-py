#include "mover.h"

static const u32 table[] = {TABLE};
void mover(u32 slot) {
  dm_begin(table, slot);
  u32 core = read32(CORE_ID);
  (void)core;
  u32 limit = 0;
  FEED_LIMIT
#ifdef PROFILE
  u32 cycles, instructions;
  __asm__ volatile("rdcycle %0; rdinstret %1" : "=r"(cycles), "=r"(instructions));
#endif
  for (u32 i = 0; i < limit; i++) { FEED_BODY }
  dm_end();
#ifdef PROFILE
  u32 end, retired;
  __asm__ volatile("rdcycle %0; rdinstret %1" : "=r"(end), "=r"(retired));
  write32(PROFILE, end-cycles);
  write32(PROFILE+4, retired-instructions);
#endif
}
MOVER(mover);
