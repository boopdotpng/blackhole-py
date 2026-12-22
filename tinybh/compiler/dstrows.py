"""Which rows of Dst's one 1024 x 16 x 16 bit memory a buffer covers, and what they hold at each point of the program.

Dst.md: a 32 bit row is two physical rows, and the address swizzles (both on, set by the firmware) permute rows within blocks of 64, so
whether a 16 and a 32 bit buffer overlap is not a comparison of their logical rows."""
from __future__ import annotations
from typing import Any, Callable
from tinybh.dtype import DType, dtypes
from tinybh.ir.ops import Ops, UOp

HALF = 512  # physical rows

def adj16(r:int) -> int: return (r & 0x3c7) ^ ((r & 0x30) >> 1) ^ ((r & 8) << 2)
def adj32(r:int) -> int:
  r = adj16(r)
  r = (r & 0x3f3) ^ ((r & 0x18) >> 1) ^ ((r & 4) << 1)
  return ((r & 0x1f8) << 1) | (r & 0x207)

def wide(dtype:DType) -> bool: return dtype.itemsize == 4
def tiles_per_half(dtype:DType) -> int: return 16 if wide(dtype) else 32
def half_rows(dtype:DType) -> int: return 16 * tiles_per_half(dtype)  # the logical rows between the halves

def physical(at:int, tiles:int, rows:int, dtype:DType) -> frozenset[int]:
  """The physical rows, in the first slot of the ring, of `tiles` tiles of `rows` rows 16 apart from slot `at`"""
  logical = [16*(at+t) + r for t in range(tiles) for r in range(rows)]
  return frozenset(p for r in logical for p in ((adj32(r), adj32(r)+8) if wide(dtype) else (adj16(r),)))

Held = frozenset[tuple[tuple[Any, UOp|None], frozenset[tuple[UOp, bool]]]]
class State:
  """What each physical row may hold and of which buffer: None if never written, a dtype, or the op that only marked it as 0 with ZEROACC, each with
  the when()s that were taken or not for it to be so"""
  def __init__(self, fail:Callable[[str], None]):
    self.rows:dict[int, Held] = {}
    self.fail = fail
  def held(self, r:int) -> Held: return self.rows.get(r, UNWRITTEN)
  def write(self, rows:frozenset[int], what:Any, by:UOp):
    for r in rows: self.rows[r] = frozenset({((what, by), frozenset())})
  @staticmethod
  def sided(cond:UOp) -> tuple[UOp, bool]:
    """A condition without the NOTs around it, and which way it then has to be"""
    side = True
    while cond.op in (Ops.CMPNE, Ops.CMPEQ) and cond.src[0].dtype is dtypes.bool and cond.src[1].op is Ops.CONST:
      cond, side = cond.src[0], side is (bool(cond.src[1].arg) is (cond.op is Ops.CMPEQ))
    return cond, side
  def assume(self, cond:UOp):
    """What a when() finds, that runs only where cond is true"""
    cond, side = self.sided(cond)
    self.rows = {r:frozenset(x for x in hs if (cond, not side) not in x[1]) or UNWRITTEN for r,hs in self.rows.items()}
  def either(self, cond:UOp, before:dict[int, Held]):
    """After a when(): the rows it wrote hold that if cond, else what they held before"""
    def tag(hs:Held, taken:bool) -> Held: return frozenset((h, c | {(cond, taken)}) for h,c in hs if (cond, not taken) not in c)
    cond, side = self.sided(cond)
    self.rows = {**before, **{r:tag(hs, side) | tag(before.get(r, UNWRITTEN), not side) for r,hs in self.rows.items()
                              if {h for h,_ in hs} != {h for h,_ in before.get(r, UNWRITTEN)}}}
  def join(self, o:dict[int, Held]): self.rows = {r:self.held(r) | o.get(r, UNWRITTEN) for r in {**self.rows, **o}}
  def forget(self, changes:Callable[[UOp], bool]):
    """The when()s that may go the other way the next time around"""
    self.rows = {r:frozenset((h, frozenset(x for x in c if not changes(x[0]))) for h,c in hs) for r,hs in self.rows.items()}
  def read(self, rows:frozenset[int], dtype:DType, what:str, bitcast:bool=False) -> tuple[set[Any], set[UOp]]:
    """Returns the ops that only marked some of the rows, and the buffers that they were written as"""
    all_held = {h for r in rows for h,_ in self.held(r)}
    held = {h for h,_ in all_held}
    maybe = ", if the loop or when() that writes them doesn't run" if len(held) > 1 else ""
    for h in (h for h in held if isinstance(h, DType)):
      if wide(h) != wide(dtype): self.fail(f"{what} reads {dtype} from Dst rows that hold {h}: the widths have different layouts")
      if h is not dtype and not bitcast: self.fail(f"{what} reads {dtype} from Dst rows that hold {h}, use dst_bitcast if you mean it")
    if None in held: self.fail(f"{what} reads Dst rows nothing wrote{maybe}")
    return {h for h in held if h is not None and not isinstance(h, DType)}, {by for _,by in all_held if by is not None}
UNWRITTEN:Held = frozenset({((None, None), frozenset())})

FORMATS = (dtypes.float32, dtypes.bfloat16, dtypes.float16, dtypes.int32)
