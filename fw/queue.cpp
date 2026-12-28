#include "noc.hpp"

void queue_packet(const SyncPkt &p, u32 scratch) {
  if (p.opcode == PKT_WAIT) {
    if (p.flags & SYNC_LOCAL) { WAIT_FAST(!before(read32(p.addr_lo), p.value)); return; }
    const u32 stage = scratch + (p.addr_lo & 63u);
    for (;;) {
      noc_read(p.addr_lo, p.addr_hi, 0, 4, stage);
      if (!before(read32(stage), p.value)) return;
      spin(POLL_BACKOFF);
    }
  }
  if (p.opcode == PKT_SIGNAL && (p.flags & SYNC_LOCAL)) {
    write32(p.addr_lo, p.value);
    fence();
    return;
  }
  const u32 stage = scratch + 64 + (p.addr_lo & 15u);
  if (p.opcode == PKT_TIMESTAMP) {
    timestamp(stage);
    fence();
    noc_write(p.addr_lo, p.addr_hi, stage, 8);
  } else {
    write32(stage, p.value);
    fence();
    noc_write(p.addr_lo, p.addr_hi, stage, 4);
  }
}

template<Engine E> NORETURN queue_run(void (*execute)(PacketView)) {
  constexpr bool cp = E == Engine::Compute;
  constexpr u32 ring = cp ? CP_RING : DMA_RING;
  constexpr u32 stage = cp ? CP_CMDBUF_STAGE : DMA_CMDBUF_STAGE;
  constexpr u32 chunk = cp ? CP_CMDBUF_CHUNK : DMA_CMDBUF_CHUNK;
  write_words(QUEUE_RPTR, 0, 0, 0);
  write32(QUEUE_ABI, FW_ABI_VERSION);
  fence();
  write32(QUEUE_READY, 1);
  fence();
  for (u32 retired = 0;;) {
    WAIT_FAST(read32(QUEUE_WPTR) != retired);
    const u32 seq = ++retired, entry = ring + (seq % QUEUE_DEPTH) * QUEUE_ENTRY_BYTES;
    const u32 lo = read32(entry), hi = read32(entry + 4), bytes = read32(entry + 8);
    for (u32 off = 0; off < bytes;) {
      const u32 align = (lo + off) & 63u;
      const u32 n = min_v(bytes - off, chunk - align);
      noc_read(lo, hi, off, n, stage + align);
      const auto *buf = reinterpret_cast<const u32 *>(stage + align);
      for (u32 at = 0; at < n;) {
        PacketView p{buf + at / sizeof(u32)};
        u32 sz = PKT_BYTES;
        if constexpr (cp) {
          if (p.opcode() == PKT_EXEC) {
            u32 raw = offsetof(ExecPkt, payload) + p.as<ExecPkt>().arg_bytes;
            sz = (raw + PKT_BYTES - 1) & -PKT_BYTES;
          }
        }
        if (sz > n - at) [[unlikely]] break;  // EXEC straddles chunk window; refetch from off
        execute(p);
        at += sz;
        off += sz;
      }
    }
    fence();
    write32(QUEUE_RPTR, seq);
    fence();
  }
}

template void queue_run<Engine::Compute>(void (*)(PacketView));
template void queue_run<Engine::Copy>(void (*)(PacketView));
