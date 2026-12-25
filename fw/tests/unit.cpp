// Host tests compile the production algorithms. No simulated MMIO or card required.
#include "common/queue.hpp"
#include "cp/cache.hpp"
#include "cp/dispatch.hpp"
#include "dma/copy.hpp"
#include "hw/topology.hpp"
#include "abi/link.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
void packets() {
  u32 words[16] = {PKT_EXEC, 0, 0, 0, PROG_HDR_BYTES};
  auto cp = [&] { return decode<Engine::Compute>({words}); };
  auto dma = [&] { return decode<Engine::Copy>({words}); };
  assert(dma().fault == QueueFault::InvalidEngine);
  for (u32 bytes = 0; bytes <= ARG_BYTES + 1; ++bytes) {
    words[1] = bytes;
    words[5] = 0;
    if (bytes <= INLINE_BYTES) {
      assert(cp().fault == QueueFault::None);
      assert(cp().bytes == (bytes <= 32 ? 64 : bytes <= 96 ? 128 : 192));
    } else assert(cp().fault == QueueFault::InvalidArguments);
    words[5] = EXEC_INDIRECT;
    if (bytes <= ARG_BYTES) assert(cp().bytes == 64 && cp().fault == QueueFault::None);
    else assert(cp().fault == QueueFault::InvalidArguments);
  }
  words[1] = UINT32_MAX;
  words[5] = 0;
  assert(cp().fault == QueueFault::InvalidArguments);
  words[1] = 8;
  for (u32 invalid : {0u, PROG_HDR_BYTES - 1, PROG_SLOT_BYTES + 1, UINT32_MAX}) {
    words[4] = invalid;
    assert(cp().fault == QueueFault::InvalidProgram);
  }
  words[4] = PROG_SLOT_BYTES;
  words[5] = 2;
  assert(cp().fault == QueueFault::InvalidFlags);
  for (u32 op : {0u, 2u, 6u, 9u, UINT32_MAX}) {
    words[0] = op;
    assert(cp().fault == QueueFault::InvalidOpcode && dma().fault == QueueFault::InvalidOpcode);
  }
  for (u32 op : {PKT_WAIT, PKT_TIMESTAMP, PKT_SIGNAL}) {
    words[0] = op;
    words[1] = 0;
    assert(cp().bytes == 64 && dma().bytes == 64);
    words[1] = WAIT_EQUAL;
    assert(cp().fault == (op == PKT_WAIT ? QueueFault::None : QueueFault::InvalidFlags));
  }
  words[0] = PKT_COPY;
  words[1] = 0;
  assert(cp().fault == QueueFault::InvalidEngine && dma().fault == QueueFault::InvalidCopy);
  words[2] = 64;
  words[6] = MAX_COPY;
  assert(dma().bytes == PKT_BYTES);
  words[6]++;
  assert(dma().fault == QueueFault::InvalidCopy);
  words[0] = PKT_LINK;
  words[1] = LINK_TX | LINK_ASYNC;
  assert(cp().fault == QueueFault::InvalidEngine && dma().bytes == PKT_BYTES);
  words[1] |= LINK_PUSHED;
  assert(dma().fault == QueueFault::InvalidFlags);
}

void staging() {
  constexpr u32 chunk = CP_CMDBUF_CHUNK;
  for (u32 start : {0u, chunk - 192, chunk - 128, chunk - 64, chunk, 2 * chunk - 64}) {
    std::vector<u32> commands((start + 192) / 4);
    for (u32 i = 0; i < start; i += PKT_BYTES) commands[i / 4] = PKT_WAIT;
    ExecPkt exec{};
    exec.opcode = PKT_EXEC; exec.arg_bytes = 128; exec.prog_bytes = 256;
    std::memcpy(commands.data() + start / 4, &exec, sizeof(exec));
    for (u32 tail : {0u, 1u, 64u, 128u, 192u}) {
      u32 reads = 0, dispatched = 0, last = 0;
      const u32 size = start + tail;
      auto result = consume<Engine::Compute, chunk>(42, size, [&](u32 off, u32 n) {
        assert((!reads || last < off) && n <= chunk && off + n <= size);
        last = off;
        ++reads;
        return commands.data() + off / 4;
      }, [&](PacketView p, u32 off) {
        assert(off == dispatched++ * PKT_BYTES);
        assert(p.opcode() == (off < start ? PKT_WAIT : PKT_EXEC));
      });
      if (tail == 1 || !size) {
        assert(!reads && !dispatched && result.code == QueueFault::InvalidLength);
      } else if (tail == 64 || tail == 128) {
        assert(result.code == QueueFault::InvalidLength && result.sequence == 42);
        assert(result.offset == start && result.expected == 192 && result.remaining == tail);
        assert(result.opcode == PKT_EXEC && dispatched == start / PKT_BYTES);
      } else {
        assert(result.code == QueueFault::None && dispatched == start / PKT_BYTES + (tail != 0));
      }
    }
  }
}

void cache() {
  ProgramCache c;
  c.reset();
  u32 fills = 0;
  auto lookup = [&](u32 id, u32 bytes) {
    // Deliberately put every program in the same bucket, varying only the high word.
    ExecPkt p{};
    p.prog_bytes = bytes; p.id_hi = id;
    return c.lookup(p, [&](u32 addr) {
      assert(addr % 64 == 0 && addr >= CP_CACHE && addr + bytes <= L1_SIZE);
      ++fills;
    });
  };
  for (u32 i = 0; i < c.Capacity; ++i) lookup(i, 64);
  lookup(0, 64);
  lookup(c.Capacity, 64);
  lookup(1, 64);
  assert(fills == c.Capacity + 1);
  lookup(0, 64);
  assert(fills == c.Capacity + 2);
  c.reset();
  // Force repeated byte-ring wraps and padding independently of entry limits.
  u32 wraps = 0, prev = 0;
  for (u32 i = 0; i < 4096; ++i) {
    const u32 bytes = i % 3 ? PROG_SLOT_BYTES : 129 + i;
    auto e = lookup(i, bytes);
    wraps += e.addr < prev;
    prev = e.addr;
    const u32 before = fills;
    assert(lookup(i, bytes).addr == e.addr && fills == before);
    assert(e.span >= bytes && e.span - bytes < 64);
    u32 occupied = 0;
    for (u32 j = 0; j < c.count; ++j) {
      auto &live = c.entries[(c.head + j) % c.Capacity];
      assert(live.id_hi == i + 1 - c.count + j);
      if (live.id_hi != i) assert(live.addr + live.span <= e.addr || e.addr + e.span <= live.addr);
      occupied += live.span;
    }
    assert(occupied <= c.used && c.used <= L1_SIZE - CP_CACHE);
  }
  assert(wraps > 40);
}

void slots() {
  CodeSlots slots{};
  u32 loads = 0;
  auto place = [&](u64 id, bool miss) {
    u32 flags = PROG_DMA_ONLY;
    const u32 base = slots.place(id, flags, [&](u32 dest) {
      assert(dest != PROG_SLOT0 + slots.running * PROG_SLOT_BYTES);
      ++loads;
    });
    assert(flags == (PROG_DMA_ONLY | (miss ? SLOT_NEW_CODE : 0)));
    assert(slots.generation == loads);
    return base;
  };
  const u32 a = place(0, true), b = place(1ull << 32, true);
  assert(a != b && place(0, false) == a && place(0, false) == a);
  assert(place(99, true) == b && place(0, false) == a && loads == 3);
  slots.generation = loads = UINT32_MAX;
  place(100, true);
  assert(!loads);
}

void transfers() {
  assert(single_engine(0, 0, 0, DMA_BATCH - 64));
  assert(!single_engine(0, 0, 0, DMA_BATCH - 63));
  assert(!single_engine(0, 0, 1u << 31, 64));
  assert(single_engine(4, 0, 1u << 31, MAX_COPY));
  for (u32 n : {0u, 1u, DMA_BATCH - 1, DMA_BATCH, DMA_BATCH + 1, 8 * DMA_BATCH, 9 * DMA_BATCH + 1, MAX_COPY}) {
    u32 next = 0;
    for (u32 i = 0; i < parallel_chunks(0, n); ++i) {
      for (u32 engine : {0u, 1u}) {
        if (i >= parallel_chunks(engine, n)) continue;
        assert(next < n && parallel_offset(engine, i) == next);
        next += n - next < DMA_BATCH ? n - next : DMA_BATCH;
      }
    }
    assert(next == n);
  }
  for (u32 skew = 0; skew < 64; ++skew) {
    assert(copy_unaligned(skew, 64) == (skew != 0));
    assert(copy_unaligned(64, skew) == (skew != 0));
  }
  assert(link_count(LINK_BYTES + 1) == 2 && link_slot(UINT32_MAX) == LINK_SLOTS - 1);
  for (u32 banks : {7u, 8u}) {
    for (u32 row = 0; row < 65536; ++row) {
      u32 seen = 0;
      for (u32 i = 0; i < banks; ++i) {
        auto [offset, bank] = dram_page(row * banks + i, banks);
        assert(offset == row * 4096 && bank < banks);
        seen |= 1u << bank;
      }
      assert(seen == (1u << banks) - 1);
    }
  }
}

u32 identity(u32, u32, u32 coord) { return coord; }
void geometry() {
  for (u32 n = 1; n <= 138; ++n) {
    u32 x = (n - 1) / 10, y = (n - 1) % 10;
    assert(completion_columns(n) == x + 1);
    const u32 high_x = x < 7 ? x + 1 : x + 3;
    const u32 lo = 129, hi = ((x ? 11 : 2 + y) << 6) | high_x;
    for (u32 niu : {0u, 1u}) {
      auto r = multicast_rect<identity>(n, niu, 4);
      assert(r.coord == (n == 1 ? lo : niu ? (hi << 12) | lo : (lo << 12) | hi));
      assert(bool(r.ctrl & CTRL_BRCST_PACKET) == (n != 1));
      if (x && y != 9) {
        assert(((r.excl >> 8) & 31) == high_x && ((r.excl >> 14) & 31) == 3 + y);
        assert((r.excl >> 20) == (niu ? 4 : 7));
      } else assert(!r.excl);
    }
  }
}
}  // namespace

int main() {
  packets();
  staging();
  cache();
  slots();
  transfers();
  geometry();
  puts("PASS: packet decoding, staging, cache, dispatch, DMA, links and NoC geometry");
}
