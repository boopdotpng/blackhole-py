"""Generate BRISC and NCRISC programs that feed the firmware DMA queues."""
from __future__ import annotations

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
  queue: bool = False    # the caller supplies the address loop for this CB

  def words(self) -> list[int]:
    if not 0 <= self.arg < 16 or self.chunk <= 0 or self.per_slot <= 0: raise ValueError("invalid DMA argument or transfer size")
    return [int(self.write) | fw.S_SINK * self.sink | fw.S_OTHER * self.other, self.cb, self.slot_bytes, self.depth, self.counter,
            self.members | self.axis << 8 | fw.S_MGROUP * self.group, self.mstate, 0]


def queue_index(desc: list[Stream], i: int) -> int:
  return sum((s.write != s.other) == (desc[i].write != desc[i].other) for s in desc[:i])


def _bounds(s: Stream) -> tuple[str, str]:
  if s.cores <= 1: return "0", str(s.total)
  q, r = divmod(s.total, s.cores)
  return f"(core*{q}u+MIN(core,{r}u))", f"(core<{s.cores}u ? {q}u+(core<{r}u) : 0u)"


def _feed(s: Stream, j: int) -> str:
  """Emit a slot as strided DMA entries, breaking at a carry of the innermost digit."""
  start, n = _bounds(s)
  offset = str(s.off) + "u"
  for coord, stride, top in (("CORE_X", s.xstride, s.xmax), ("CORE_Y", s.ystride, s.ymax)):
    if stride:
      pos = f"(read32({coord})*{stride}u)"
      offset += "+" + (f"MIN({pos},{top}u)" if top else pos)
  digits = [(c,k) for c,k in s.walk if c != 1] or [(0,0)]
  divisor = 1
  for count,stride in digits:
    digit = f"(g/{divisor}u)"
    if count: digit = f"({digit}%{count}u)"
    offset += f"+{digit}*{stride & 0xffffffff}u"
    if not count: break
    divisor *= count
  count, stride = digits[0]
  avail = f"MIN(left,{count}u-g%{count}u)" if count else "left"
  # The engine encodes a run length in 20 bits and a run count in 7.
  contiguous = stride == s.chunk
  limit = ((1 << 20)-1)//s.chunk if contiguous else 127
  if not limit: raise ValueError("DMA run exceeds entry length")
  return (f"if (i<{n}) {{ u32 g=({start}+i)*{s.per_slot}u, left={s.per_slot}u; while(left) {{ "
          f"u32 take=MIN({avail},{limit}u), off={offset}; left-=take; "
          f"eng_entry({j},{s.arg},off,{s.chunk}u{'*take' if contiguous else ''},{'1' if contiguous else 'take'},"
          f"{stride & 0xffffffff}u,left?Q_MORE:0); g+=take; }} }}")


def program(src, desc: list[Stream], *, ROLE: int, fifo: bool=True, **defines: int) -> bytes:
  """Compile the role's local address program. Only queue geometry is passed to eng_begin."""
  from pathlib import Path
  selected = [(queue_index(desc,i),s) for i,s in enumerate(desc) if (s.write != s.other) == bool(ROLE)]
  automatic = [(j,s) for j,s in selected if not s.queue]
  steps = " ".join(_feed(s,j) for j,s in automatic) if len(selected) <= fw.QUEUES_PER_ENGINE else ""
  bounds = " ".join(f"limit=MAX(limit,{count});" for count in dict.fromkeys(_bounds(s)[1] for _,s in automatic))
  words = [0 if fifo else fw.STREAMS_NO_FIFO,len(desc),0,0,*(w for s in desc for w in s.words())]
  flags = ("-flto", "-mcmodel=medany", f"-DTABLE={','.join(f'{w}u' for w in words)}", f"-DROLE={ROLE}",
           f"-DFEED_BODY={steps}", f"-DFEED_LIMIT={bounds}", *(f"-D{k}={v & 0xffffffff}u" for k,v in defines.items()))
  return fw.compile([Path(src).resolve()], 0, fw.CODE_SLOT_BYTES, flags)


def mover(role: int, desc: list[Stream], *, fifo: bool=True, **defines: int) -> bytes:
  from pathlib import Path
  return program(Path(__file__).with_name("mover.c"), desc, ROLE=role, fifo=fifo, **defines)


def images(desc: list[Stream], *, fifo: bool=True) -> dict[str, bytes]:
  return {name:mover(i,desc,fifo=fifo) for i,name in enumerate(("brisc","ncrisc")) if any((s.write != s.other) == bool(i) for s in desc)}
