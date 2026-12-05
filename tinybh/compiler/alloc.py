"""Allocation for one kernel: Dst faces for the Dst values (alloc_dst, a rewrite of the worker's instructions), and L1
addresses of the rings and their counters (hot control words first)."""
from __future__ import annotations
from dataclasses import dataclass, field
from tinygrad.uop.ops import Ops, UOp
from .. import fw
from ..dtype import DType
from .ttops import MATH, TO_DST, Ring, Role, TTOps, after, code, dst_reg, imm, is_tt, operands, param_of, src0, tt, value

@dataclass
class Layout:
  l1_addr: dict[str, int] = field(default_factory=dict)
  cb_addr: dict[str, int] = field(default_factory=dict)   # (1 + n_cons)*16B per ring: prod at +0, cons[i] at +16*(1+i)
  cb_prod_role: dict[str, Role] = field(default_factory=dict)
  cb_cons_roles: dict[str, tuple[Role, ...]] = field(default_factory=dict)
  ctrl_end: int = fw.CTRL_BASE                       # hot L1 control region [CTRL_BASE..ctrl_end)
  l1_end: int = fw.CTRL_BASE
  rings: dict[UOp, Ring] = field(default_factory=dict)   # ring PARAM -> ring
  args: dict = field(default_factory=dict)               # PARAM slot -> uir.Arg

  @property
  def ctrl_bytes(self) -> int: return self.ctrl_end - fw.CTRL_BASE

  def ring(self, u: UOp) -> Ring:
    """The ring of a ring PARAM or of a slot (RING_RESERVE / RING_WAIT)."""
    return self.rings[u if u in self.rings else operands(u)[0]]
  def fmt(self, u: UOp) -> DType:
    """The storage format of the argument an instruction (UNPACK, PACK, DMA) reads or writes."""
    return self.args[param_of(src0(u)).arg.slot].dtype

  def cb_cons_offsets(self, name: str) -> tuple[int, ...]:
    n = max(1, len(self.cb_cons_roles.get(name, ())))
    return tuple(16 * (1 + i) for i in range(n))

  def cb_cons_offset(self, name: str, role: Role | None) -> int:
    cons = self.cb_cons_roles.get(name, ())
    if len(cons) <= 1 or role not in cons: return 16
    return 16 * (1 + cons.index(role))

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
    n = int(value(operands(v)[-1]))   # faces: the last operand of every Dst-making instruction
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
    if code(u) in TO_DST: ops.append(dst_reg(base[u], int(value(operands(u)[-1]))))
    if code(u) in MATH and code(u) is not TTOps.SRCA_TO_DST and code(u) is not TTOps.SFPU_FILL:
      ops.append(imm(sum(1 << i for i, o in enumerate(operands(u)) if last.get(o) == p)))
    new[u] = tt(code(u), src0(u), *ops, after=tuple(new[a] for a in after(u)))
  return new[worker[-1]]

def alloc_layout(rings: dict[UOp, Ring], args: dict) -> Layout:
  """L1 for the rings: counters in the hot control window, data after it."""
  lay = Layout(rings=rings, args=args)
  for r in rings.values(): lay.cb_prod_role[r.name], lay.cb_cons_roles[r.name] = r.prod, (r.cons,)
  used: list[tuple[int, int, str]] = []
  def reserve(addr: int, size: int, name: str):
    end = addr + size
    if addr < fw.CTRL_BASE or end > fw.L1_SIZE:
      raise MemoryError(f"{name} [{addr:#x}..{end:#x}) outside worker L1 [{fw.CTRL_BASE:#x}..{fw.L1_SIZE:#x})")
    for a, b, prev in used:
      if addr < b and a < end: raise MemoryError(f"L1 overlap between {name} [{addr:#x}..{end:#x}) and {prev} [{a:#x}..{b:#x})")
    used.append((addr, end, name))

  cursor = fw.CTRL_BASE
  def alloc_next(size: int, align: int, name: str) -> int:
    nonlocal cursor
    cursor = _align(cursor, align)
    reserve(cursor, size, name)
    addr, cursor = cursor, cursor + size
    return addr

  # Ring counters first so they sit in one 4 KiB GP_L1 window (1-insn lw/sw)
  for r in rings.values(): lay.cb_addr[r.name] = alloc_next((1 + len(lay.cb_cons_roles[r.name])) * 16, 16, f"cb:{r.name}")
  lay.ctrl_end = _align(cursor, 64)
  if lay.ctrl_end - fw.CTRL_BASE > fw.CTRL_MAX:
    raise MemoryError(f"control region ({lay.ctrl_end - fw.CTRL_BASE} B of ring counters) exceeds CTRL_MAX ({fw.CTRL_MAX} B)")
  cursor = max(cursor, fw.CTRL_BASE + fw.CTRL_MAX)   # data stays clear of the control window zeroed after each kernel
  for r in rings.values(): lay.l1_addr[r.name] = alloc_next(r.unit * r.depth, 64, f"l1:{r.name}")
  lay.l1_end = cursor
  return lay
