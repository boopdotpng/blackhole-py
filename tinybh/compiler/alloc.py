"""Allocation for one kernel: L1 addresses of the rings and their counters (hot control words first), and Dst faces
for the Dst values (first-fit linear scan over their live ranges in the worker's linear program)."""
from __future__ import annotations
from dataclasses import dataclass, field
from tinygrad.uop.ops import Ops, UOp
from .. import fw
from ..dtype import DType, dtypes
from .ttops import TO_DST, Ring, Role, code, is_tt, operands, param_of, src0, value

@dataclass(eq=False)
class Dst:
  """A value in Dst: `faces` 8x16 FP32 faces from face `base` (set by the allocation)."""
  name: str; faces: int; base: int | None = None; fmt: DType = dtypes.fp32
  def __repr__(self) -> str: return f"{self.name}({self.faces}f" + (f"@{self.base}" if self.base is not None else "") + ")"

@dataclass
class Layout:
  l1_addr: dict[str, int] = field(default_factory=dict)
  cb_addr: dict[str, int] = field(default_factory=dict)   # (1 + n_cons)*16B per ring: prod at +0, cons[i] at +16*(1+i)
  cb_prod_role: dict[str, Role] = field(default_factory=dict)
  cb_cons_roles: dict[str, tuple[Role, ...]] = field(default_factory=dict)
  dst_reads: dict[str, int] = field(default_factory=dict) # total reads across kernel (1<<30 = loop/branch-external)
  ctrl_end: int = fw.CTRL_BASE                       # hot L1 control region [CTRL_BASE..ctrl_end)
  l1_end: int = fw.CTRL_BASE
  rings: dict[UOp, Ring] = field(default_factory=dict)   # ring PARAM -> ring
  dsts: dict[UOp, Dst] = field(default_factory=dict)     # a Dst value (its instruction, or a RECV of it) -> its Dst
  args: dict = field(default_factory=dict)               # PARAM slot -> uir.Arg

  @property
  def ctrl_bytes(self) -> int: return self.ctrl_end - fw.CTRL_BASE

  def ring(self, u: UOp) -> Ring:
    """The ring of a ring PARAM or of a slot (RING_RESERVE / RING_WAIT)."""
    return self.rings[u if u in self.rings else operands(u)[0]]
  def dst(self, u: UOp) -> Dst: return self.dsts[u]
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

def dst_values(program: list[UOp]) -> dict[UOp, Dst]:
  """A Dst for every instruction of the worker program that makes a value in Dst."""
  out: dict[UOp, Dst] = {}
  for u in program:
    if is_tt(u) and code(u) in TO_DST: out[u] = Dst(f"d_{len(out)}", int(value(operands(u)[-1])))   # faces: the last operand
  return out

def _alloc_dst(dsts: dict[UOp, Dst], program: list[UOp], lay: Layout) -> None:
  first_pos: dict[str, int] = {}
  last_pos: dict[str, int] = {}
  read_cnt: dict[str, int] = {}
  external: set[str] = set()
  loops: list[int] = []      # start positions of the open loops
  branches: list[int] = []   # start positions of the open ifs

  def touch(d: Dst, p: int, is_read: bool):
    # A read inside an if of a value defined before the if may not execute, so its read count is unreliable; values
    # both defined and consumed inside keep exact counts (their Dst slot is reused afterwards).
    if is_read and branches and first_pos.get(d.name, p) < branches[0]: external.add(d.name)
    if d.name not in first_pos: first_pos[d.name] = p
    last_pos[d.name] = max(last_pos.get(d.name, p), p)
    if is_read: read_cnt[d.name] = read_cnt.get(d.name, 0) + 1

  for p, u in enumerate(program):
    if u.op is Ops.RANGE: loops.append(p + 1)
    elif u.op is Ops.END:
      start_p = loops.pop()
      for nm, lp in list(last_pos.items()):   # a value from before the loop, read in it: live through the loop
        if first_pos.get(nm, p) < start_p and lp >= start_p:
          last_pos[nm] = max(lp, p)
          external.add(nm)
    elif u.op is Ops.IF: branches.append(p)
    elif u.op is Ops.ENDIF: branches.pop()
    elif is_tt(u):
      for o in operands(u):
        if o in dsts: touch(dsts[o], p, True)
      if u in dsts: touch(dsts[u], p, False)

  end, values = len(program), list({id(d): d for d in dsts.values()}.values())   # several UOps name one Dst
  for d in values: lay.dst_reads[d.name] = (1 << 30) if d.name in external else read_cnt.get(d.name, 0)
  # First-fit linear-scan coloring; at op s, inputs are read before the output is written, so end_pos <= s can reuse
  todo = sorted(((first_pos.get(d.name, end), last_pos.get(d.name, first_pos.get(d.name, end)), d) for d in values),
                key=lambda t: (t[0], t[1], t[2].name))
  active: list[tuple[int, int, int]] = []  # (end_pos, base, end_face)
  def fits(base: int, n: int) -> bool:
    return base + n <= 64 and all(not (base < b and a < base + n) for _, a, b in active)
  for s, e, d in todo:
    active = [x for x in active if x[0] > s]
    step = 2 if d.faces % 2 == 0 else 1
    chosen = next((b for b in range(0, 65 - d.faces, step) if fits(b, d.faces)), None)
    if chosen is None and step == 2: chosen = next((b for b in range(0, 65 - d.faces) if fits(b, d.faces)), None)
    if chosen is None: raise ValueError(f"Dst value {d.name} ({d.faces} faces) exceeds 64-face FP32 Dst")
    d.base = chosen
    active.append((e, chosen, chosen + d.faces))

def alloc_layout(rings: dict[UOp, Ring], dsts: dict[UOp, Dst], program: list[UOp], args: dict) -> Layout:
  """L1 for the rings (counters in the hot control window, data after it) and Dst for the worker program's values."""
  lay = Layout(rings=rings, dsts=dsts, args=args)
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

  _alloc_dst(dsts, program, lay)
  return lay
