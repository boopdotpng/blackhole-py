#pragma once
#include "abi/dispatch.hpp"
#include "abi/packets.hpp"

enum class Engine { Compute, Copy };

// A view into a staged command buffer. Inline args may span up to three packets.
struct PacketView {
  const u32 *words;
  u32 opcode() const { return words[0]; }
  template<class T> const T &as() const {
    static_assert(sizeof(T) == PKT_BYTES && alignof(T) == alignof(u32));
    return *reinterpret_cast<const T *>(words);
  }
};

struct Decoded {
  u32 bytes;
  QueueFault fault = QueueFault::None;
};

template<Engine E> inline Decoded decode(PacketView p) {
  if (p.opcode() == PKT_EXEC) {
    if constexpr (E != Engine::Compute) return {0, QueueFault::InvalidEngine};
    const auto &e = p.as<ExecPkt>();
    if (e.prog_bytes < PROG_HDR_BYTES || e.prog_bytes > PROG_SLOT_BYTES) return {0, QueueFault::InvalidProgram};
    if (e.flags & ~EXEC_INDIRECT) return {0, QueueFault::InvalidFlags};
    const bool indirect = e.flags & EXEC_INDIRECT;
    if (e.arg_bytes > (indirect ? ARG_BYTES : INLINE_BYTES)) return {0, QueueFault::InvalidArguments};
    const u32 bytes = offsetof(ExecPkt, payload) + (indirect ? 0 : e.arg_bytes);
    return {(bytes + PKT_BYTES - 1) & -PKT_BYTES};
  }
  if (p.opcode() == PKT_COPY || p.opcode() == PKT_LINK) {
    if constexpr (E != Engine::Copy) return {0, QueueFault::InvalidEngine};
    if (p.opcode() == PKT_COPY) {
      const auto &c = p.as<CopyPkt>();
      if (c.flags) return {0, QueueFault::InvalidFlags};
      // DMA1 reserves destination zero for the internal link pipeline.
      if (c.bytes > MAX_COPY || !(c.dst_lo | c.dst_hi)) return {0, QueueFault::InvalidCopy};
    } else {
      const auto &l = p.as<LinkPkt>();
      if (l.flags & ~(LINK_TX | LINK_ASYNC)) return {0, QueueFault::InvalidFlags};
      if (l.bytes > MAX_COPY) return {0, QueueFault::InvalidCopy};
    }
  } else {
    if (p.opcode() != PKT_WAIT && p.opcode() != PKT_SIGNAL && p.opcode() != PKT_TIMESTAMP)
      return {0, QueueFault::InvalidOpcode};
    if (p.as<SyncPkt>().flags & ~(p.opcode() == PKT_WAIT ? WAIT_EQUAL : 0u)) return {0, QueueFault::InvalidFlags};
  }
  return {PKT_BYTES};
}

// A short staging window may be refetched, a short submission may not.
// Validate before reading any header. Each iteration consumes a complete
// command, reports a terminal fault, or retries at a strictly later offset.
template<Engine E, u32 Chunk>
inline FaultRecord consume(u32 seq, u32 bytes, auto fetch, auto execute) {
  static_assert(Chunk % PKT_BYTES == 0 && Chunk >= offsetof(ExecPkt, payload) + INLINE_BYTES);
  if (!bytes || bytes % PKT_BYTES) return {QueueFault::InvalidLength, seq, 0, 0, PKT_BYTES, bytes};
  for (u32 off = 0; off < bytes;) {
    const u32 n = bytes - off < Chunk ? bytes - off : Chunk;
    const u32 *stage = fetch(off, n);
    for (u32 at = 0; at < n;) {
      PacketView packet{stage + at / sizeof(u32)};
      const auto d = decode<E>(packet);
      if (d.fault != QueueFault::None) [[unlikely]]
        return {d.fault, seq, off, packet.opcode(), 0, bytes - off};
      if (d.bytes > n - at) [[unlikely]] {
        if (d.bytes > bytes - off) return {QueueFault::InvalidLength, seq, off, packet.opcode(), d.bytes, bytes - off};
        break;
      }
      execute(packet, off);
      at += d.bytes;
      off += d.bytes;
    }
  }
  return {};
}

void queue_packet(const SyncPkt &p, u32 scratch);
template<Engine E> [[noreturn]] void queue_run(void (*execute)(PacketView));
