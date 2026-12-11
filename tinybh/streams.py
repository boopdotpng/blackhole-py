"""Stream tables for the worker firmware's stream engine (fw/streams.c, KAPI_STREAMS).

A kernel whose BRISC / NCRISC move data only through circular buffers doesn't need data-movement code: its BRISC and
NCRISC programs are `stub(role, table)`, and the firmware reads every stream of the table (role 0, NoC0) and writes
them (role 1, NoC1). See fw/streams.c for the walk, the dealing over cores and the CB protocol."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from . import fw


@dataclass(frozen=True)
class Stream:
  write: bool            # CB -> buffer (NCRISC) instead of buffer -> CB (BRISC)
  arg: int               # kernel argument slot (0..15) holding the buffer's address
  cb: int                # L1 address of slot 0
  slot_bytes: int        # L1 stride between slots
  depth: int             # slots (1..fw.STREAM_MAX_DEPTH); at most fw.STREAMS_PER_ENGINE streams per engine
  counter: int           # L1 address of the CB's full count (freed count at + 32)
  chunk: int             # bytes per chunk
  per_slot: int          # chunks per slot
  total: int             # slots in the whole walk
  cores: int = 0         # deal the slots over this many cores in contiguous runs (<= 1: every core walks them all)
  off: int = 0           # buffer byte offset of chunk 0
  walk: tuple[tuple[int, int], ...] = ()   # (count, byte stride) per dimension, innermost first; a count of 0 is unbounded
  sink: bool = False     # write stream that frees every full slot without sending it (read benchmarks)
  other: bool = False    # run on the other engine (a read on NCRISC / NoC1, a write on BRISC / NoC0)
  xstride: int = 0       # buffer bytes per CORE_X (logical worker column)
  ystride: int = 0       # buffer bytes per CORE_Y (logical worker row)
  members: int = 0       # multicast read: the first `members` cores along the grid's x (axis 0) or y (axis 1) share it
  axis: int = 0
  mstate: int = 0        # multicast: 256 B of the zeroed control region (arrival words, credits)
  xmax: int = 0          # clamp of CORE_X * xstride (0: none): the last cores' windows shift back to the buffer's end
  ymax: int = 0          # clamp of CORE_Y * ystride (0: none)
  group: bool = False    # multicast: the row / column splits into consecutive groups of `members`, each its own
  queue: bool = False    # slots come from the kernel's KAPI_FETCH calls (fw/kapi.h), not the walk; chunk / per_slot / total
                         # / walk are unused (chunk = slot_bytes), cores only marks a many-core stream

  def words(self) -> list[int]:
    if not 0 <= self.arg < 16: raise ValueError("a stream argument index must be 0..15")
    if self.chunk <= 0 or self.per_slot <= 0: raise ValueError("chunk and per_slot must be positive")
    if self.sink and not self.write: raise ValueError("a sink is a write stream")
    if not 0 <= self.members <= 255 or self.axis not in (0, 1): raise ValueError("invalid multicast members or axis (255: the whole row / column)")
    if len(self.walk) > 4: raise ValueError("a stream walks at most 4 dimensions")
    if not 1 <= self.depth <= fw.STREAM_MAX_DEPTH: raise ValueError(f"stream depth {self.depth} is not 1..{fw.STREAM_MAX_DEPTH}")
    if self.chunk * self.per_slot > self.slot_bytes: raise ValueError("a slot's chunks exceed slot_bytes")
    walk = list(self.walk) + [(1, 0)] * (4 - len(self.walk))
    w = [int(self.write) | (fw.S_SINK if self.sink else 0) | (fw.S_OTHER if self.other else 0) | (fw.S_QUEUE if self.queue else 0) | self.arg << 8, self.cb, self.slot_bytes, self.depth, self.counter, self.chunk, self.per_slot,
         self.total, self.cores, self.off, *(c for c, _ in walk), *(s & 0xFFFFFFFF for _, s in walk),
         self.xstride & 0xFFFFFFFF, self.ystride & 0xFFFFFFFF, self.members | self.axis << 8 | (fw.S_MGROUP if self.group else 0), self.mstate, self.xmax, self.ymax]
    if self.members > 1 and (self.write or not self.mstate): raise ValueError("a multicast is a read with mstate")
    return w + [0] * (fw.STREAM_WORDS - len(w))


def table(streams: list[Stream], *, fifo: bool = True) -> bytes:
  words = [0 if fifo else fw.STREAMS_NO_FIFO, len(streams), 0, 0] + [x for s in streams for x in s.words()]
  return struct.pack(f"<{len(words)}I", *words)


def _i(imm: int, rs1: int, rd: int, funct3: int, op: int) -> int: return (imm & 0xFFF) << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | op


def stub(role: int, tbl: bytes) -> bytes:
  """BRISC (role 0) or NCRISC (1) program: KAPI_STREAMS(table, slot, role), then return to the firmware. The table
  follows the code, found PC-relative (either code slot)."""
  A0, A1, A2, RA = 10, 11, 12, 1
  code = [_i(0, A0, A1, 0, 0x13),               # addi a1, a0, 0     the dispatch slot (kernel arguments)
          A0 << 7 | 0x17,                       # auipc a0, 0
          _i(7 * 4, A0, A0, 0, 0x13),           # addi a0, a0, 28    the table, 7 words after the auipc
          _i(role, 0, A2, 0, 0x13),             # addi a2, zero, role
          _i(fw.KAPI_STREAMS, 0, RA, 0, 0x67)]  # jalr ra, KAPI_STREAMS(zero)
  return struct.pack("<5I", *code) + fw.RET_STUB + tbl


def images(streams: list[Stream], *, fifo: bool = True) -> dict[str, bytes]:
  tbl = table(streams, fifo=fifo)
  out = {}
  if any(s.write == s.other for s in streams): out["brisc"] = stub(0, tbl)
  if any(s.write != s.other for s in streams): out["ncrisc"] = stub(1, tbl)
  return out


def program(src, tbl: bytes, **defines: int) -> bytes:
  """A BRISC / NCRISC data-mover program in C (fw/kapi.h): `src` with the table as `static const u32 table[] = {TABLE};`
  and each define as an unsigned -D. Position-independent, so it runs from either code slot."""
  from pathlib import Path
  words = struct.unpack(f"<{len(tbl) // 4}I", tbl)
  flags = ("-flto", "-mcmodel=medany", f"-DTABLE={','.join(f'{w}u' for w in words)}",
           *(f"-D{k}={v & 0xFFFFFFFF}u" for k, v in defines.items()))
  return fw.compile([Path(src).resolve()], 0, fw.CODE_SLOT_BYTES, flags)


def queue_index(streams_: list[Stream], i: int) -> int:
  """The queue number (fw/kapi.h eng_fetch's j) of table entry i: its rank among the queue streams of its engine."""
  engine = streams_[i].write != streams_[i].other
  return sum(1 for s in streams_[:i] if s.queue and (s.write != s.other) == engine)
