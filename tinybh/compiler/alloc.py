"""Allocation for one kernel: Dst faces for the Dst values (alloc_dst, a rewrite of the worker's instructions), and L1
for the rings and their counters (Rings, as the split makes them)."""
from __future__ import annotations
from dataclasses import dataclass, field
from tinygrad.uop.ops import Ops, UOp
from .. import fw
from ..dtype import DType
from .ttops import FPU_MOVES, MATH, SFPU_ROW, TO_DST, Ring, TTOps, after, code, dst_reg, imm, is_tt, operands, param_of, ring, src0, tt, value

@dataclass
class Layout:
  """What a kernel's images need from the allocation besides their instructions: the hot L1 control window the rings'
  counters take ([CTRL_BASE, ctrl_end), zeroed after each kernel), the end of L1 data, and the arguments' formats."""
  ctrl_end: int = fw.CTRL_BASE
  l1_end: int = fw.CTRL_BASE
  args: dict = field(default_factory=dict)               # PARAM slot -> uir.Arg

  @property
  def ctrl_bytes(self) -> int: return self.ctrl_end - fw.CTRL_BASE
  def fmt(self, u: UOp) -> DType:
    """The storage format of the argument an instruction (UNPACK, PACK, DMA) reads or writes."""
    return self.args[param_of(src0(u)).arg.slot].dtype

def _align(x: int, a: int) -> int: return (x + a - 1) & ~(a - 1)

def alloc_dst(worker: list[UOp]) -> UOp:
  """Dst for the worker's linear program, as a rewrite of it: each instruction making a value in Dst gets its register
  (d, ttops.dst_reg) and each SFPU instruction the inputs it reads for the last time (last). A value lives from its
  instruction to its last reader; one made before a loop and read in it lives through the loop (and no read in the loop
  is its last). First fit over the 64 FP32 faces: an instruction's inputs are read before its output is written, so an
  output may take the faces of an input read for the last time there."""
  first: dict[UOp, int] = {}
  last: dict[UOp, int] = {}
  loops: list[int] = []
  for p, u in enumerate(worker):
    if u.op is Ops.RANGE: loops.append(p)
    elif u.op is Ops.END:
      start = loops.pop()
      for v, e in list(last.items()):
        if first[v] < start <= e: last[v] = p
    elif is_tt(u):
      for o in operands(u):
        if o in first: last[o] = max(last[o], p)
      if code(u) in TO_DST: first[u] = last[u] = p

  base: dict[UOp, int] = {}
  active: list[tuple[int, int, int]] = []   # (last position, first face, end face)
  for v in sorted(first, key=lambda v: (first[v], last[v])):
    n = 1 if code(v) in SFPU_ROW else int(value(operands(v)[-1]))   # faces: a row reduction's one, else the last operand
    active = [x for x in active if x[0] > first[v]]
    def fits(b: int) -> bool: return b + n <= 64 and all(not (b < e and s < b + n) for _, s, e in active)
    b = next((b for b in range(0, 65 - n, 2 if n % 2 == 0 else 1) if fits(b)), None)
    if b is None: b = next((b for b in range(0, 65 - n) if fits(b)), None)
    if b is None: raise ValueError(f"{code(v)}: {n} faces don't fit in the 64-face FP32 Dst")
    base[v] = b
    active.append((last[v], b, b + n))

  new: dict[UOp, UOp] = {}
  for p, u in enumerate(worker):
    if not is_tt(u):
      new[u] = u.replace(src=tuple(new.get(s, s) for s in u.src))
      continue
    ops = [new.get(o, o) for o in operands(u)]
    if code(u) in TO_DST: ops.append(dst_reg(base[u], 1 if code(u) in SFPU_ROW else int(value(operands(u)[-1]))))
    if code(u) in MATH and code(u) not in FPU_MOVES and code(u) not in (TTOps.SFPU_FILL, TTOps.SFPU_COL_INDEX):
      ops.append(imm(sum(1 << i for i, o in enumerate(operands(u)) if last.get(o) == p)))
    new[u] = tt(code(u), src0(u), *ops, after=tuple(new[a] for a in after(u)))
  return new[worker[-1]]

class Rings:
  """L1 for the rings, as the split makes them: the counters (32 B a ring) in the hot control window, so they sit in one
  4 KiB GP_L1 window (one-instruction lw / sw), and the slots after the window."""
  def __init__(self): self.ctrl, self.data = fw.CTRL_BASE, fw.CTRL_BASE + fw.CTRL_MAX
  def new(self, nbytes: int, depth: int = 2) -> UOp:
    r = Ring(self.data, self.ctrl, _align(nbytes, 64), depth)
    self.ctrl, self.data = self.ctrl + 32, self.data + r.ring
    if self.ctrl - fw.CTRL_BASE > fw.CTRL_MAX: raise MemoryError(f"ring counters exceed CTRL_MAX ({fw.CTRL_MAX} B)")
    if self.data > fw.L1_SIZE: raise MemoryError(f"rings end at {self.data:#x}, past worker L1 ({fw.L1_SIZE:#x})")
    return ring(r)
  def layout(self, args: dict) -> Layout:
    return Layout(ctrl_end=_align(self.ctrl, 64), l1_end=self.data, args=args)
