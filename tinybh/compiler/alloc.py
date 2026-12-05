"""Allocation for one kernel: L1 addresses of buffers, ring counters and flags (hot control words first), and Dst
faces for virtual Dst values (first-fit linear scan over their live ranges in a core's op list)."""
from __future__ import annotations
from dataclasses import dataclass, field
from .. import fw
from . import mops

FPU_OPS = (mops.Zero, mops.Mvmul, mops.FpuElw, mops.Move)
SFPU_OPS = (mops.VImm, mops.VUnary, mops.VBin, mops.VSel, mops.VRowReduce, mops.VExpand)

@dataclass
class Layout:
  l1_addr: dict[str, int] = field(default_factory=dict)
  cb_addr: dict[str, int] = field(default_factory=dict)   # (1 + n_cons)*16B per CB: prod at +0, cons[i] at +16*(1+i)
  cb_prod_role: dict[str, mops.Role] = field(default_factory=dict)
  cb_cons_roles: dict[str, tuple[mops.Role, ...]] = field(default_factory=dict)
  sf_addr: dict[str, int] = field(default_factory=dict)
  dst_base: dict[str, int] = field(default_factory=dict)
  dst_reads: dict[str, int] = field(default_factory=dict) # total reads across kernel (1<<30 = loop/branch-external)
  ctrl_end: int = fw.CTRL_BASE                       # hot L1 control region [CTRL_BASE..ctrl_end)
  l1_end: int = fw.CTRL_BASE

  @property
  def ctrl_bytes(self) -> int: return self.ctrl_end - fw.CTRL_BASE

  def cb_cons_offsets(self, buf_name: str) -> tuple[int, ...]:
    n = max(1, len(self.cb_cons_roles.get(buf_name, ())))
    return tuple(16 * (1 + i) for i in range(n))

  def cb_cons_offset(self, buf_name: str, role: mops.Role | None) -> int:
    cons = self.cb_cons_roles.get(buf_name, ())
    if len(cons) <= 1 or role not in cons: return 16
    return 16 * (1 + cons.index(role))


def _align(x: int, a: int) -> int: return (x + a - 1) & ~(a - 1)

def _alloc_dst(dst_bufs: list[mops.DstBuf], ops: list, lay: Layout) -> None:
  pos, first_pos, last_pos, read_cnt = [0], {}, {}, {}
  external: set[str] = set()

  def touch(d: mops.DstBuf, p: int, is_read: bool, branch_start: int | None):
    # A read inside an If body of a value defined before the If may not execute, so its read count is unreliable;
    # values both defined and consumed inside the body keep exact counts (their Dst slot is reused afterwards).
    if is_read and branch_start is not None and first_pos.get(d.name, p) < branch_start: external.add(d.name)
    if d.name not in first_pos: first_pos[d.name] = p
    last_pos[d.name] = max(last_pos.get(d.name, p), p)
    if is_read: read_cnt[d.name] = read_cnt.get(d.name, 0) + 1

  def scan(seq: list, branch_start: int | None):
    for op in seq:
      p = pos[0]; pos[0] += 1
      if isinstance(op, mops.Loop):
        start_p = pos[0]
        scan(op.body, branch_start)
        end_p = pos[0]
        for nm, lp in list(last_pos.items()):
          if first_pos.get(nm, end_p) < start_p and lp >= start_p:
            last_pos[nm] = max(lp, end_p)
            external.add(nm)
      elif isinstance(op, mops.If):
        bs = p if branch_start is None else branch_start
        scan(op.then_body, bs)
        scan(op.else_body, bs)
      else:
        for d in _dst_reads(op): touch(d, p, True, branch_start)
        for d in _dst_writes(op): touch(d, p, False, branch_start)

  scan(ops, None)
  for d in dst_bufs:
    lay.dst_reads[d.name] = (1 << 30) if d.name in external else read_cnt.get(d.name, 0)

  # Reserve pinned DstBufs permanently
  pinned: list[tuple[int, int, str]] = []
  unpinned: list[tuple[int, int, mops.DstBuf]] = []
  for d in dst_bufs:
    if d.base is not None:
      end = d.base + d.faces
      if d.base < 0 or end > 64: raise ValueError(f"Dst buffer {d.name} [{d.base}..{end}) exceeds 64-face FP32 Dst")
      lay.dst_base[d.name] = d.base
      pinned.append((d.base, end, d.name))
    else:
      s = first_pos.get(d.name, pos[0])
      e = last_pos.get(d.name, s)
      unpinned.append((s, e, d))

  # First-fit linear-scan coloring; at op s, inputs are read before output is written, so end_pos <= s can reuse!
  unpinned.sort(key=lambda t: (t[0], t[1], t[2].name))
  active: list[tuple[int, int, int]] = []  # (end_pos, base, end_face)

  def fits(base: int, n: int) -> bool:
    end = base + n
    if end > 64: return False
    for a, b, _ in pinned:
      if base < b and a < end: return False
    for _, a, b in active:
      if base < b and a < end: return False
    return True

  dmax = max((b for _, b, _ in pinned), default=0)
  for s, e, d in unpinned:
    active = [x for x in active if x[0] > s]
    step = 2 if d.faces % 2 == 0 else 1
    chosen = next((b for b in range(0, 65 - d.faces, step) if fits(b, d.faces)), None)
    if chosen is None and step == 2:
      chosen = next((b for b in range(0, 65 - d.faces) if fits(b, d.faces)), None)
    if chosen is None:
      raise ValueError(f"Dst buffer {d.name} ({d.faces} faces) exceeds 64-face FP32 Dst")
    lay.dst_base[d.name] = chosen
    active.append((e, chosen, chosen + d.faces))
    dmax = max(dmax, chosen + d.faces)


def alloc_layout(l1_bufs: list[mops.L1Buf], sflags: list[mops.SFlag], dst_bufs: list[mops.DstBuf], ops: list, cb_prod_role: dict[str, mops.Role] | None = None,
                 cb_cons_roles: dict[str, tuple[mops.Role, ...]] | None = None) -> Layout:
  lay = Layout()
  if cb_prod_role: lay.cb_prod_role.update(cb_prod_role)
  if cb_cons_roles: lay.cb_cons_roles.update(cb_cons_roles)
  used: list[tuple[int, int, str]] = []
  def reserve(addr: int, size: int, name: str):
    end = addr + size
    if addr < fw.CTRL_BASE or end > fw.L1_SIZE:
      raise MemoryError(f"{name} [{addr:#x}..{end:#x}) outside worker L1 [{fw.CTRL_BASE:#x}..{fw.L1_SIZE:#x})")
    for a, b, prev in used:
      if addr < b and a < end: raise MemoryError(f"L1 overlap between {name} [{addr:#x}..{end:#x}) and {prev} [{a:#x}..{b:#x})")
    used.append((addr, end, name))

  cursor = fw.CTRL_BASE
  # Place fixed-address allocations first
  for b in l1_bufs:
    if b.at is not None:
      reserve(b.at, _align(b.nbytes, 64) * b.depth, f"l1:{b.name}")
      lay.l1_addr[b.name] = b.at
  for f in sflags:
    if f.at is not None:
      reserve(f.at, f.count * 16, f"sf:{f.name}")
      lay.sf_addr[f.name] = f.at

  def alloc_next(size: int, align: int, name: str) -> int:
    nonlocal cursor
    cursor = _align(cursor, align)
    while any(cursor < b and a < cursor + size for a, b, _ in used):
      cursor = _align(max(b for a, b, _ in used if cursor < b and a < cursor + size), align)
    reserve(cursor, size, name)
    addr, cursor = cursor, cursor + size
    return addr

  # Place hot control words (CBs, SFlags) first so they sit in one 4 KiB GP_L1 window (1-insn lw/sw)
  for b in l1_bufs:
    if cb_prod_role is None or b.name in cb_prod_role:
      n_cons = max(1, len(lay.cb_cons_roles.get(b.name, ())))
      lay.cb_addr[b.name] = alloc_next((1 + n_cons) * 16, 16, f"cb:{b.name}")
  for f in sflags:
    if f.at is None: lay.sf_addr[f.name] = alloc_next(f.count * 16, 16, f"sf:{f.name}")
  lay.ctrl_end = _align(cursor, 64)
  if lay.ctrl_end - fw.CTRL_BASE > fw.CTRL_MAX:
    raise MemoryError(f"control region ({lay.ctrl_end - fw.CTRL_BASE} B of CBs + sflags) exceeds CTRL_MAX ({fw.CTRL_MAX} B)")
  cursor = max(cursor, fw.CTRL_BASE + fw.CTRL_MAX)   # data stays clear of the control window zeroed after each kernel
  for b in l1_bufs:
    if b.at is None: lay.l1_addr[b.name] = alloc_next(_align(b.nbytes, 64) * b.depth, 64, f"l1:{b.name}")
  lay.l1_end = cursor

  _alloc_dst(dst_bufs, ops, lay)
  return lay

def _dst_reads(op) -> list[mops.DstBuf]:
  if isinstance(op, mops.VUnary): return [op.src]
  if isinstance(op, mops.VBin): return [op.a] + ([op.b] if isinstance(op.b, mops.DstBuf) else [])
  if isinstance(op, mops.VSel): return [x for x in (op.lhs, op.rhs, op.t, op.f) if isinstance(x, mops.DstBuf)]
  if isinstance(op, (mops.VRowReduce, mops.VExpand)): return [op.src]
  if isinstance(op, mops.Store): return [op.src]
  if isinstance(op, mops.Mvmul): return [op.dst]   # accumulates
  if isinstance(op, mops.Move) and isinstance(op.src, mops.DstBuf): return [op.src]
  return []

def _dst_writes(op) -> list[mops.DstBuf]:
  if isinstance(op, (mops.Zero, mops.Mvmul, mops.FpuElw) + SFPU_OPS): return [op.dst]
  if isinstance(op, (mops.Load, mops.Move)) and isinstance(op.dst, mops.DstBuf): return [op.dst]
  return []
