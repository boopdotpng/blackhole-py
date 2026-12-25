#pragma once
#include "abi/memory.hpp"

// HCQ2 packet opcodes (64-byte aligned packets)
inline constexpr u32 PKT_EXEC          = 1;
inline constexpr u32 PKT_WAIT          = 3;
inline constexpr u32 PKT_SIGNAL        = 4;
inline constexpr u32 PKT_TIMESTAMP     = 5;
inline constexpr u32 PKT_COPY          = 7;
inline constexpr u32 PKT_LINK          = 8;
inline constexpr u32 EXEC_INDIRECT     = 1u << 0;

// The wire structures alias the aligned u32 staging buffer. Keep views in
// place: materializing a 64-byte copy per launch costs an RV32 memcpy call.
struct [[gnu::may_alias]] ExecPkt {
  u32 opcode;      // PKT_EXEC
  u32 arg_bytes;   // 0..ARG_BYTES
  u32 prog_lo;     // program address lo
  u32 prog_hi;     // program address hi
  u32 prog_bytes;  // <= PROG_SLOT_BYTES
  u32 flags;       // 0: inline args at payload[0..], EXEC_INDIRECT: u64 args_addr at payload[0..1]
  u32 id_lo;       // 64-bit program ID
  u32 id_hi;
  u32 payload[8];  // byte offset 32 (32B aligned); inline args may span following packets
};
static_assert(offsetof(ExecPkt, payload) == 32);
static_assert(sizeof(ExecPkt) == PKT_BYTES);

// All shared commands occupy one packet. "value" holds a PMC buffer address
// for a compute TIMESTAMP, a fence target for WAIT and a new value for SIGNAL.
struct [[gnu::may_alias]] SyncPkt {
  u32 opcode, flags, addr_lo, addr_hi, value_lo, value_hi;
  u32 reserved[10];
};
struct [[gnu::may_alias]] CopyPkt {
  u32 opcode, flags, dst_lo, dst_hi, src_lo, src_hi, bytes;
  u32 reserved[9];
};
struct [[gnu::may_alias]] LinkPkt {
  u32 opcode, flags, addr_lo, addr_hi, bytes, coord;
  u32 reserved[10];
};
static_assert(sizeof(SyncPkt) == PKT_BYTES && offsetof(SyncPkt, value_lo) == 16);
static_assert(sizeof(CopyPkt) == PKT_BYTES && offsetof(CopyPkt, bytes) == 24);
static_assert(sizeof(LinkPkt) == PKT_BYTES && offsetof(LinkPkt, coord) == 20);

inline constexpr u32 MAX_COPY = 1u << 30;
inline constexpr u32 LINK_TX = 1, LINK_ASYNC = 2, LINK_PUSHED = 4;
inline constexpr u32 WAIT_EQUAL = 1;

// Only the consumer writes the fault record. Publish the code last, then
// park until reboot. RPTR remains at the last fully consumed submission.
enum class QueueFault : u32 {
  None = 0, InvalidOpcode = 1, InvalidEngine = 2, InvalidLength = 3,
  InvalidProgram = 4, InvalidArguments = 5, InvalidFlags = 6, InvalidCopy = 7,
};
struct FaultRecord {
  QueueFault code;
  u32 sequence, offset, opcode, expected, remaining;
};
static_assert(QUEUE_FAULT + sizeof(FaultRecord) == QUEUE_READY);
static_assert(QUEUE_DEBUG + 8 <= DMA_COPY_DESC);
