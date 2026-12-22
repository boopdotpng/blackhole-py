#pragma once
// Ethernet L1 below the vendor image at 0x70000. Separate producer/consumer
// rings in each direction. A slot is owned by the sender until TX, by
// the receiver after FLAG, and free again only after CREDIT crosses back.
#define LINK_BOX       0x2C000
#define LINK_DESC      (LINK_BOX + 0x40)
#define LINK_REQ       (LINK_BOX + 0x80)
#define LINK_DONE      (LINK_BOX + 0xC0)
#define LINK_SLOTS     8
#define LINK_BYTES     0x4000
#define LINK_SLOT(seq) ((seq) & (LINK_SLOTS - 1))
#define LINK_READY(s)  (LINK_TX(s) + LINK_BYTES)
#define LINK_FLAG(s)   (LINK_RX(s) + LINK_BYTES)
#define LINK_CREDIT(s) (0x2D000 + (s) * 64)
#define LINK_TX(s)     (0x2E000 + (s) * (LINK_BYTES + 64))
#define LINK_RX(s)     (0x4F000 + (s) * (LINK_BYTES + 64))

_Static_assert(LINK_TX(LINK_SLOTS) <= LINK_RX(0), "overlapping TT-link rings");
_Static_assert(LINK_RX(LINK_SLOTS) <= 0x70000, "TT-link overlaps vendor firmware");

// One 16-byte request per worker. BRISC posts it as a single NoC write.
#define LINK_WORK(i) (LINK_BOX + 0x100 + 16 * (i))
_Static_assert(LINK_WORK(140) <= LINK_CREDIT(0), "overlapping TT-link descriptors");
