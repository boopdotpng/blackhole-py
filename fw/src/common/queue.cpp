#include "queue.hpp"
#include "noc.hpp"

void queue_packet(const SyncPkt &p, u32 scratch) {
  if (p.opcode == PKT_WAIT) {
    const u32 stage = scratch + (p.addr_lo & 63u);
    for (;;) {
      noc_read(p.addr_lo, p.addr_hi, 0, 8, stage);
      u32 lo = read32(stage), hi = read32(stage + 4);
      if ((p.flags & WAIT_EQUAL) ? (lo == p.value_lo && hi == p.value_hi)
                                 : (hi > p.value_hi || (hi == p.value_hi && lo >= p.value_lo))) return;
      spin(POLL_BACKOFF);
    }
  }
  const u32 stage = scratch + 64 + (p.addr_lo & 15u);
  if (p.opcode == PKT_TIMESTAMP) timestamp(stage);
  else write_words(stage, p.value_lo, p.value_hi);
  fence();
  noc_write(p.addr_lo, p.addr_hi, stage, 8);
}

[[noreturn, gnu::cold, gnu::noinline]] static void fault(const FaultRecord &r) {
  write_words(QUEUE_FAULT + 4, r.sequence, r.offset, r.opcode, r.expected, r.remaining);
  fence();
  write32(QUEUE_FAULT, static_cast<u32>(r.code));
  for (;;) spin(POLL_BACKOFF);
}

template<Engine E> NORETURN queue_run(void (*execute)(PacketView)) {
  constexpr bool cp = E == Engine::Compute;
  constexpr u32 ring = cp ? CP_RING : DMA_RING;
  constexpr u32 stage = cp ? CP_CMDBUF_STAGE : DMA_CMDBUF_STAGE;
  constexpr u32 chunk = cp ? CP_CMDBUF_CHUNK : DMA_CMDBUF_CHUNK;
  write32(QUEUE_RPTR, 0);
  write32(QUEUE_FAULT, 0);
  write32(QUEUE_ABI, FW_ABI_VERSION);
  fence();
  write32(QUEUE_READY, 1);
  fence();
  for (u32 retired = 0;;) {
    WAIT_FAST(read32(QUEUE_WPTR) != retired);
    const u32 seq = ++retired, entry = ring + (seq % QUEUE_DEPTH) * QUEUE_ENTRY_BYTES;
    const u32 lo = read32(entry), hi = read32(entry + 4), bytes = read32(entry + 8);
    auto fetch = [&](u32 off, u32 n) {
      noc_read(lo, hi, off, n, stage);
      return reinterpret_cast<const u32 *>(stage);
    };
    auto dispatch = [&](PacketView p, [[maybe_unused]] u32 off) {
#ifdef FW_QUEUE_DEBUG
      write_words(QUEUE_DEBUG, p.opcode(), off);
      fence();
#endif
      execute(p);
    };
    const FaultRecord result = consume<E, chunk>(seq, bytes, fetch, dispatch);
    if (result.code != QueueFault::None) [[unlikely]] fault(result);
    fence();
    write32(QUEUE_RPTR, seq);
    fence();
  }
}

template void queue_run<Engine::Compute>(void (*)(PacketView));
template void queue_run<Engine::Copy>(void (*)(PacketView));
