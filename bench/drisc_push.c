// Standalone Blackhole DRISC, loaded only on idle endpoints by drisc_push.py.
#include "noc.h"
__asm__(".section .entry, \"ax\", @progbits\n" SET_SP(0x4000) "j run\n");
#define MAIL 0x400
#define DMA 0xfc000000u
#define CFG (NOC0_REGS + 0x100)
#define STAGE 0x4000
#define CLOCK read32(WALL_CLOCK_L)
#define WAIT(c)                                                                                                        \
  do {                                                                                                                 \
    while (!(c))                                                                                                       \
      if (CLOCK - start > 100000000u)                                                                                  \
        goto timeout;                                                                                                  \
  } while (0)

INLINE void fetch(u32 src, u32 dst, u32 bytes) {
  write32(DMA + 0x30, src);
  write32(DMA + 0x34, 0);
  write32(DMA + 0x38, dst);
  write32(DMA + 0x50, 0x83000000u | (bytes >> 4));
}

NORETURN run(void) {
  configure_csr();
  volatile u32 *m = (volatile u32 *)MAIL;
  u32 src = m[4], total = m[5], n = m[6], push = m[7], bytes = m[8], depth = m[9];
  u32 cfg = read32(CFG), start = CLOCK;
  volatile u32 *c = CMD_BUF(0, WRITE_BUF);
  u32 generation = 0;
  if (m[10])
    m[0] = 1;
  for (;;) {
    if (m[10]) {
      while (m[1] == generation) {
      }
      generation = m[1];
      start = CLOCK;
    }
    if (push) {
      write32(CFG, cfg & ~(1u << 15));
      fence();
      c[TARG_COORD] = read32(NODE_ID(0)) & 0xfff;
      c[TARG_MID] = c[RET_MID] = c[AT_LEN_BE_1] = c[BRCST_EXCLUDE] = 0;
      c[CTRL] = CTRL_WRITE | CTRL_RESP_MARKED | STATIC_VC(1);
      c[AT_LEN_BE] = bytes;
      fence();
    }
    if (!m[10])
      m[0] = 1;
    u32 steps = m[10], dst = 0x40000;
    volatile u32 *rd = CMD_BUF(0, READ_BUF);
    if (steps) {
      rd[RET_COORD] = c[TARG_COORD];
      rd[RET_MID] = rd[TARG_MID] = rd[AT_LEN_BE_1] = 0;
      rd[CTRL] = CTRL_RESP_MARKED | STATIC_VC(1);
      rd[PACKET_TAG] = 15 << 10;
      rd[AT_LEN_BE] = 4;
    }
    if (!steps) {
      WAIT(m[1]);
      u32 target = m[1];
      WAIT((int)(CLOCK - target) >= 0);
    }
    for (u32 step = 0; step < (steps ? steps : 1); step++) {
      if (steps) {
        // Wait for the first launch, then for all consumers before reusing a ring entry.
        n = step % 4 == 0 ? 6 : 8;
        if (!step || step >= 4) {
          u32 first = !step, count = first ? 1 : n;
          u32 done;
          do {
            for (u32 j = 0; j < count; j++) {
              WAIT(!rd[CMD_CTRL]);
              rd[TARG_LO] = first ? 0x170080 : 0x170040;
              rd[TARG_COORD] = m[16 + j];
              rd[RET_LO] = 0x800 + 64 * j;
              rd[CMD_CTRL] = 1;
              fence();
            }
            WAIT(!rd[CMD_CTRL]);
            WAIT(!read32(OUTSTANDING(0, 15)));
            done = 1;
            for (u32 j = 0; j < count; j++)
              if (read32(0x800 + 64 * j) < (first ? 1 : step - 3))
                done = 0;
          } while (!done && CLOCK - start < 100000000u);
          if (!done)
            goto timeout;
        }
        u32 index = 48 + step * 3;
        src = m[index];
        total = m[index + 1];
        dst = m[index + 2];
        c[AT_LEN_BE] = bytes;
      }
      if (!step) {
        start = CLOCK;
        m[2] = start;
      }
      // Keep two DMA reads outstanding. Each stage has a separate NoC tag.
      u32 put = 0, get = 0, issued = 0;
      for (u32 i = 0; i < total; i++) {
        while (issued < total && issued < i + 2) {
          if (push && issued >= depth)
            WAIT(!read32(OUTGOING(0, put)));
          // NoC-only control replays the six slots already in DRISC L1.
          if (push != 2) fetch(src, STAGE + put * bytes, bytes);
          src += bytes;
          if (++put == depth)
            put = 0;
          issued++;
        }
        read32(DMA + 0x50);
        WAIT(((read32(DMA) >> 8) & 255) < issued - i);
        if (push) {
          WAIT(!c[CMD_CTRL]);
          c[PACKET_TAG] = get << 10;
          c[TARG_LO] = STAGE + get * bytes;
          c[RET_LO] = dst + i / n * bytes;
          c[RET_COORD] = m[16 + i % n];
          c[CMD_CTRL] = 1;
          fence();
        }
        if (++get == depth)
          get = 0;
      }
      WAIT(!(read32(DMA) & 0xff10));
      if (push) {
        WAIT(!c[CMD_CTRL]);
        for (u32 k = 0; k < depth; k++)
          WAIT(!read32(OUTSTANDING(0, k)));
      }
      if (steps) {
        // Send the generation only after all payload writes have been acknowledged.
        write32(0xc00, step + 1);
        fence();
        c[AT_LEN_BE] = 4;
        c[PACKET_TAG] = 14 << 10;
        c[TARG_LO] = 0xc00;
        c[RET_LO] = 0x170000;
        for (u32 j = 0; j < n; j++) {
          WAIT(!c[CMD_CTRL]);
          c[RET_COORD] = m[16 + j];
          c[CMD_CTRL] = 1;
          fence();
        }
        WAIT(!c[CMD_CTRL]);
        WAIT(!read32(OUTSTANDING(0, 14)));
      }
    }
    m[3] = CLOCK;
    if (!steps) {
      m[0] = 2;
      for (;;) {
      }
    }
    // Payloads, notifications and credit reads have all completed. Yield the
    // endpoint for the normal interleaved vocabulary read.
    write32(CFG, cfg);
    fence();
    read32(CFG);
    m[0] = generation + 1;
  }

timeout:
  m[0] = 0xdead;
  for (;;) {
  }
}
