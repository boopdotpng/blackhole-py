"""Generate BRISC and NCRISC data mover programs (fw/mover.h) and their CB tables for the firmware's DMA engine."""
from __future__ import annotations

from dataclasses import dataclass
from . import fw

SHARES = {"": 0, "row": fw.DM_ROW, "col": fw.DM_COL, "all": fw.DM_ALL}


@dataclass(frozen=True)
class Stream:
  write: bool            # CB -> buffer (NCRISC) instead of buffer -> CB (BRISC)
  arg: int               # kernel argument slot (0..15) holding the buffer's address
  cb: int                # L1 address of slot 0
  slot_bytes: int        # L1 stride between slots
  depth: int             # slots (reads 1..fw.DM_MAX_DEPTH, writes 1..255); at most fw.DM_MAX_CBS CBs per RISC
  ctrl: int              # L1 control block (fw.DM_CTRL_BYTES, 16-byte aligned): full count at +0, freed count at +32
  chunk: int             # bytes per chunk
  per_slot: int          # chunks per slot
  total: int             # slots in the whole walk
  cores: int = 0         # deal the slots over this many cores in contiguous runs (<= 1: every core walks them all)
  off: int = 0           # buffer byte offset of chunk 0
  walk: tuple[tuple[int, int], ...] = ()   # (count, byte stride) per dimension, innermost first; a count of 0 is unbounded
  xstride: int = 0       # buffer bytes per CORE_X (logical worker column)
  ystride: int = 0       # buffer bytes per CORE_Y (logical worker row)
  xmax: int = 0          # clamp of CORE_X * xstride (0: none): the last cores' windows shift back to the buffer's end
  ymax: int = 0          # clamp of CORE_Y * ystride (0: none)
  share: str = ""        # a read every member queues identically, multicast: "row", "col" or "all" (the launch's workers)
  group: int = 0         # "row" / "col": consecutive groups of this many members, each its own multicast (0: the line)
  queue: bool = False    # the caller supplies the address loop for this CB

  def words(self) -> list[int]:
    if not 0 <= self.arg < 16 or self.chunk <= 0 or self.per_slot <= 0: raise ValueError("invalid DMA argument or transfer size")
    if self.share not in SHARES or (self.share and self.write) or not 0 <= self.group < 256: raise ValueError("invalid share")
    mode = self.depth | fw.DM_WRITE * self.write | SHARES[self.share] | self.group << 16
    return [self.cb, self.slot_bytes, mode, self.ctrl]


def cb_index(desc: list[Stream], i: int) -> int:
  """The CB's index on its RISC (dm_slot's first argument): reads on BRISC, writes on NCRISC, in table order."""
  return sum(s.write == desc[i].write for s in desc[:i])


def ctrl_bytes(desc: list[Stream]) -> int:
  """Control-region bytes the kernel's CBs use (load_code zeroes them after the kernel)."""
  return max(s.ctrl + fw.DM_CTRL_BYTES for s in desc) - fw.CTRL_BASE if desc else 0


def table(desc: list[Stream], *, fifo: bool=True, window: int=0) -> list[int]:
  return [len(desc) | (0 if fifo else fw.DM_NO_FIFO), window, *(w for s in desc for w in s.words())]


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
          f"dm_slot({j},{s.arg},off,{s.chunk}u{'*take' if contiguous else ''}|(left?DM_MORE:0),{'1' if contiguous else 'take'},"
          f"{stride & 0xffffffff}u); g+=take; }} }}")


def program(src, desc: list[Stream], *, ROLE: int, fifo: bool=True, window: int=0, **defines: int) -> bytes:
  """Compile the role's address program (0: BRISC, 1: NCRISC) with the kernel's table."""
  from pathlib import Path
  selected = [(cb_index(desc,i),s) for i,s in enumerate(desc) if s.write == bool(ROLE)]
  automatic = [(j,s) for j,s in selected if not s.queue]
  steps = " ".join(_feed(s,j) for j,s in automatic) if len(selected) <= fw.DM_MAX_CBS else ""
  bounds = " ".join(f"limit=MAX(limit,{count});" for count in dict.fromkeys(_bounds(s)[1] for _,s in automatic))
  words = table(desc, fifo=fifo, window=window)
  flags = ("-flto", "-mcmodel=medany", f"-DTABLE={','.join(f'{w}u' for w in words)}", f"-DROLE={ROLE}",
           f"-DFEED_BODY={steps}", f"-DFEED_LIMIT={bounds}", *(f"-D{k}={v & 0xffffffff}u" for k,v in defines.items()))
  return fw.compile([Path(src).resolve()], 0, fw.CODE_SLOT_BYTES, flags)


def mover(role: int, desc: list[Stream], *, fifo: bool=True, window: int=0, **defines: int) -> bytes:
  from pathlib import Path
  return program(Path(__file__).with_name("mover.c"), desc, ROLE=role, fifo=fifo, window=window, **defines)


def roles(desc: list[Stream]) -> list[int]:
  """The RISCs a kernel's movers run on: BRISC for reads, NCRISC for writes and the member side of shared reads."""
  return [r for r in (0, 1) if any(s.write == bool(r) or (r and s.share) for s in desc)]


def images(desc: list[Stream], *, fifo: bool=True, window: int=0) -> dict[str, bytes]:
  return {("brisc", "ncrisc")[r]: mover(r, desc, fifo=fifo, window=window) for r in roles(desc)}
