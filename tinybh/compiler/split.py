"""Pass 1 & 2: L1/Dst layout allocation (with Dst liveness reuse), 1 -> 5 core projection, scalar DCE, and mechanical sync derivation."""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field, replace
from .. import fw
from ..dtype import dtypes
from . import ir

FPU_OPS = (ir.Zero, ir.MatmulTile, ir.Mvmul, ir.FpuElw, ir.Move)
SFPU_OPS = (ir.VImm, ir.VUnary, ir.VBin, ir.VSel, ir.VReduce, ir.VTileReduce, ir.VColMask,
            ir.VColInsert, ir.VColBcast, ir.VBcast, ir.VRelativeShift, ir.VRowReduce, ir.VExpand)
SCALAR_DEFS = (ir.SImm, ir.SMov, ir.SArg, ir.SCore, ir.SBin, ir.SLd)

@dataclass
class Layout:
  l1_addr: dict[str, int] = field(default_factory=dict)
  cb_addr: dict[str, int] = field(default_factory=dict)   # (1 + n_cons)*16B per CB: prod at +0, cons[i] at +16*(1+i)
  cb_prod_role: dict[str, ir.Role] = field(default_factory=dict)
  cb_cons_roles: dict[str, tuple[ir.Role, ...]] = field(default_factory=dict)
  sf_addr: dict[str, int] = field(default_factory=dict)
  dst_base: dict[str, int] = field(default_factory=dict)
  dst_reads: dict[str, int] = field(default_factory=dict) # total reads across kernel (1<<30 = loop/branch-external)
  uses_remote_device: bool = False
  ctrl_end: int = fw.CTRL_BASE                       # hot L1 control region [CTRL_BASE..ctrl_end)
  l1_end: int = fw.CTRL_BASE

  @property
  def ctrl_bytes(self) -> int: return self.ctrl_end - fw.CTRL_BASE

  def cb_cons_offsets(self, buf_name: str) -> tuple[int, ...]:
    n = max(1, len(self.cb_cons_roles.get(buf_name, ())))
    return tuple(16 * (1 + i) for i in range(n))

  def cb_cons_offset(self, buf_name: str, role: ir.Role | None) -> int:
    cons = self.cb_cons_roles.get(buf_name, ())
    if len(cons) <= 1 or role not in cons: return 16
    return 16 * (1 + cons.index(role))

@dataclass
class SplitProgram:
  kernel: ir.Kernel
  layout: Layout
  streams: dict[ir.Role, list]

def _align(x: int, a: int) -> int: return (x + a - 1) & ~(a - 1)

def _bodies(op) -> tuple[list, ...]:
  if isinstance(op, (ir.Loop, ir.Raw)): return (op.body,)
  if isinstance(op, ir.If): return (op.then_body, op.else_body)
  return ()

def _deep(ops: list, raw: bool = True):
  """Leaf ops through loops, ifs and scopes; through `core` blocks too unless raw=False."""
  for op in ops:
    if isinstance(op, ir.Raw) and not raw: continue
    if bodies := _bodies(op):
      for b in bodies: yield from _deep(b, raw)
    else: yield op

def _deep_raw(ops: list):
  """`core` blocks, wherever they sit in traced control flow."""
  for op in ops:
    if isinstance(op, ir.Raw): yield op
    else:
      for b in _bodies(op): yield from _deep_raw(b)

def _deep_uses(ops: list) -> set[int]:
  """Every scalar read in ops, including loop bounds and if conditions."""
  ids: set[int] = set()
  for op in ops:
    ids |= _scalar_uses(op)
    for b in _bodies(op): ids |= _deep_uses(b)
  return ids

def _alloc_dst(k: ir.Kernel, ops: list, lay: Layout) -> None:
  pos, first_pos, last_pos, read_cnt = [0], {}, {}, {}
  external: set[str] = set()

  def touch(d: ir.DstBuf, p: int, is_read: bool, branch_start: int | None):
    # A read inside an If body of a value defined before the If may not execute, so its read count is unreliable;
    # values both defined and consumed inside the body keep exact counts (their Dst slot is reused afterwards).
    if is_read and branch_start is not None and first_pos.get(d.name, p) < branch_start: external.add(d.name)
    if d.name not in first_pos: first_pos[d.name] = p
    last_pos[d.name] = max(last_pos.get(d.name, p), p)
    if is_read: read_cnt[d.name] = read_cnt.get(d.name, 0) + 1

  def scan(seq: list, branch_start: int | None):
    for op in seq:
      p = pos[0]; pos[0] += 1
      if isinstance(op, ir.Loop):
        start_p = pos[0]
        scan(op.body, branch_start)
        end_p = pos[0]
        for nm, lp in list(last_pos.items()):
          if first_pos.get(nm, end_p) < start_p and lp >= start_p:
            last_pos[nm] = max(lp, end_p)
            external.add(nm)
      elif isinstance(op, ir.If):
        bs = p if branch_start is None else branch_start
        scan(op.then_body, bs)
        scan(op.else_body, bs)
      elif isinstance(op, ir.Raw):
        for sub in _deep(op.body): raw_dsts.update(d.name for d in (*_dst_reads(sub), *_dst_writes(sub)))
      else:
        for d in _dst_reads(op): touch(d, p, True, branch_start)
        for d in _dst_writes(op): touch(d, p, False, branch_start)

  # A Dst value used in a `core` block is live for the whole kernel: the order cores reach it is the user's sync.
  raw_dsts: set[str] = set()
  scan(ops, None)
  for nm in raw_dsts: first_pos[nm], last_pos[nm] = 0, pos[0]
  external |= raw_dsts
  for d in k.dst_bufs:
    lay.dst_reads[d.name] = (1 << 30) if d.name in external else read_cnt.get(d.name, 0)

  # Reserve pinned DstBufs permanently
  pinned: list[tuple[int, int, str]] = []
  unpinned: list[tuple[int, int, ir.DstBuf]] = []
  for d in k.dst_bufs:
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


def alloc_layout(k: ir.Kernel, ops: list | None = None, cb_prod_role: dict[str, ir.Role] | None = None,
                 cb_cons_roles: dict[str, tuple[ir.Role, ...]] | None = None) -> Layout:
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
  for b in k.l1_bufs:
    if b.at is not None:
      reserve(b.at, _align(b.nbytes, 64) * b.depth, f"l1:{b.name}")
      lay.l1_addr[b.name] = b.at
  for f in k.sflags:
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
  lay.uses_remote_device = _has_remote_device(k.body if ops is None else ops)
  for b in k.l1_bufs:
    if cb_prod_role is None or b.name in cb_prod_role:
      n_cons = max(1, len(lay.cb_cons_roles.get(b.name, ())))
      lay.cb_addr[b.name] = alloc_next((1 + n_cons) * 16, 16, f"cb:{b.name}")
  for f in k.sflags:
    if f.at is None: lay.sf_addr[f.name] = alloc_next(f.count * 16, 16, f"sf:{f.name}")
  lay.ctrl_end = _align(cursor, 64)
  if lay.ctrl_end - fw.CTRL_BASE > fw.CTRL_MAX:
    raise MemoryError(f"control region ({lay.ctrl_end - fw.CTRL_BASE} B of CBs + sflags) exceeds CTRL_MAX ({fw.CTRL_MAX} B)")
  cursor = max(cursor, fw.CTRL_BASE + fw.CTRL_MAX)   # data stays clear of the control window zeroed after each kernel
  for b in k.l1_bufs:
    if b.at is None: lay.l1_addr[b.name] = alloc_next(_align(b.nbytes, 64) * b.depth, 64, f"l1:{b.name}")
  lay.l1_end = cursor

  _alloc_dst(k, k.body if ops is None else ops, lay)
  return lay

def _has_remote_device(ops: list) -> bool:
  for op in ops:
    if isinstance(op, (ir.DmaPut, ir.DmaMcast, ir.SyncAdd)) and op.device is not None: return True
    if isinstance(op, (ir.Loop, ir.Raw)) and _has_remote_device(op.body): return True
    if isinstance(op, ir.If) and (_has_remote_device(op.then_body) or _has_remote_device(op.else_body)): return True
  return False

def _fpu_elementwise(ops: list) -> list:
  """`c = a (+|-|*) b` on bf16 tiles that were just loaded from L1 and are used nowhere else runs on the FPU: both
  operands unpack straight into SrcA / SrcB and one ELW op writes c in Dst, instead of moving each into Dst and
  running the SFPU (two MOVA2D and an SFPU pass saved). Up to 8 faces (one Src bank); block formats in whole 16x16
  faces (even face counts). fp32 stays on the SFPU: Src registers hold 19 bits."""
  reads: dict[str, int] = {}
  writes: dict[str, int] = {}
  for op in _deep(ops, raw=True):
    for d in {d.name for d in _dst_reads(op)}: reads[d] = reads.get(d, 0) + 1
    for d in {d.name for d in _dst_writes(op)}: writes[d] = writes.get(d, 0) + 1
  fpu = {ir.VecBin.ADD: ir.FpuOp.ADD, ir.VecBin.SUB: ir.FpuOp.SUB, ir.VecBin.MUL: ir.FpuOp.MUL}
  def rewrite(seq: list) -> list:
    out: list = []
    loads: dict[str, int] = {}   # Dst name -> index in out of the Load that wrote it (still untouched since)
    for op in seq:
      if isinstance(op, ir.Loop): out.append(ir.Loop(op.iv, op.start, op.end, op.step, rewrite(op.body))); loads.clear(); continue
      if isinstance(op, ir.If): out.append(ir.If(op.cond, rewrite(op.then_body), rewrite(op.else_body))); loads.clear(); continue
      if (isinstance(op, ir.VBin) and op.op in fpu and isinstance(op.b, ir.DstBuf) and op.a.name in loads
          and op.b.name in loads and op.n <= 8 and all(reads.get(d, 0) == 1 and writes.get(d, 0) == 1 for d in {op.a.name, op.b.name})):
        la, lb = out[loads[op.a.name]], out[loads[op.b.name]]
        if la.n == lb.n == op.n:
          for i in sorted({loads[op.a.name], loads[op.b.name]}, reverse=True): out.pop(i)
          loads = {k: v - sum(i < v for i in {loads[op.a.name], loads[op.b.name]}) for k, v in loads.items()
                   if k not in (op.a.name, op.b.name)}
          out.append(ir.Load(ir.SrcReg.A, la.l1, la.off, la.fmt, op.n, la.xpose, la.stride))
          out.append(ir.Load(ir.SrcReg.B, lb.l1, lb.off, lb.fmt, op.n, lb.xpose, lb.stride))
          out.append(ir.FpuElw(fpu[op.op], op.dst, op.n))
          continue
      touched = {d.name for d in _dst_reads(op)} | {d.name for d in _dst_writes(op)}
      for d in touched: loads.pop(d, None)
      if (isinstance(op, ir.Load) and isinstance(op.dst, ir.DstBuf) and op.n <= 8
          and (op.fmt is dtypes.bf16 or op.fmt in (dtypes.bfp8, dtypes.bfp4) and op.n % 2 == 0)):
        loads.pop(op.dst.name, None); loads[op.dst.name] = len(out)
      out.append(op)
    return out
  return rewrite(ops)

def _lower_ops(ops: list) -> list:
  sfpu_first: set[str] = set()
  zeroed: set[str] = set()
  def scan(seq: list):
    for op in seq:
      if isinstance(op, ir.Zero): zeroed.add(op.dst.name)
      elif isinstance(op, SFPU_OPS):
        for d in _dst_reads(op):
          if d.name in zeroed: sfpu_first.add(d.name); zeroed.discard(d.name)
      elif isinstance(op, FPU_OPS):
        for d in _dst_writes(op): zeroed.discard(d.name)
      elif isinstance(op, ir.Loop): scan(op.body)
      elif isinstance(op, ir.If): scan(op.then_body); scan(op.else_body)
  scan(ops)

  def rewrite(seq: list) -> list:   # `core` blocks (ir.Raw) are left exactly as written
    out = []
    for op in seq:
      if isinstance(op, ir.Loop): out.append(ir.Loop(op.iv, op.start, op.end, op.step, rewrite(op.body)))
      elif isinstance(op, ir.If): out.append(ir.If(op.cond, rewrite(op.then_body), rewrite(op.else_body)))
      elif isinstance(op, ir.Zero) and op.dst.name in sfpu_first: out.append(ir.VImm(op.dst, 0.0, op.n, op.dst.fmt))
      elif isinstance(op, ir.Load) and isinstance(op.dst, ir.DstBuf) and op.fmt not in (dtypes.fp32, dtypes.i32, dtypes.u32):
        # 16-bit and block formats reach Dst through SrcA (one bank holds 8 faces), then MOVA2D.
        if op.fmt in (dtypes.bfp8, dtypes.bfp4) and op.n % 2: raise ValueError(f"block-format Load->Dst needs whole 16x16 faces, got {op.n} 8x16 faces")
        face_bytes = 128 * op.fmt.itemsize if op.fmt not in (dtypes.bfp8, dtypes.bfp4) else None
        if op.n > 8 and face_bytes is None: raise ValueError("block-format Load->Dst of more than 8 faces")
        for f0 in range(0, op.n, 8):
          n = min(8, op.n - f0)
          out.append(ir.Load(ir.SrcReg.A, op.l1, op.off + f0 * (face_bytes or 0), op.fmt, n, op.xpose, op.stride))
          out.append(ir.Move(op.dst, ir.SrcReg.A, n, f0))
      else: out.append(op)
    return out
  return rewrite(ops)

def _dst_reads(op) -> list[ir.DstBuf]:
  if isinstance(op, ir.VUnary): return [op.src]
  if isinstance(op, ir.VBin): return [op.a] + ([op.b] if isinstance(op.b, ir.DstBuf) else [])
  if isinstance(op, ir.VSel): return [x for x in (op.lhs, op.rhs, op.t, op.f) if isinstance(x, ir.DstBuf)]
  if isinstance(op, (ir.VReduce, ir.VTileReduce, ir.VColBcast, ir.VBcast, ir.VRowReduce, ir.VExpand)): return [op.src]
  if isinstance(op, ir.VRelativeShift): return [op.dst, op.previous]
  if isinstance(op, ir.VColInsert): return [op.dst, op.src]
  if isinstance(op, ir.VColMask): return [op.dst]
  if isinstance(op, ir.Store): return [op.src]
  if isinstance(op, ir.Mvmul): return [op.dst]   # accumulates
  if isinstance(op, ir.Move) and isinstance(op.src, ir.DstBuf): return [op.src]
  return []

def _dst_writes(op) -> list[ir.DstBuf]:
  if isinstance(op, (ir.Zero, ir.MatmulTile, ir.Mvmul, ir.FpuElw) + SFPU_OPS): return [op.dst]
  if isinstance(op, (ir.Load, ir.Move)) and isinstance(op.dst, ir.DstBuf): return [op.dst]
  return []

def _op_role(op) -> ir.Role | None:
  if isinstance(op, ir.StreamFill): return "brisc"
  if isinstance(op, (ir.DmaRd, ir.DmaWait)): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.DmaWr): return "ncrisc" if op.noc == 1 else "brisc"
  if isinstance(op, (ir.DmaMcast, ir.DmaPut)): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.SyncSet): return op.role
  if isinstance(op, ir.SyncAdd): return "ncrisc" if op.remote is not None and op.noc == 1 else "brisc"
  if isinstance(op, (ir.SSt, ir.L1Copy)): return op.role
  if isinstance(op, ir.CbOp): return op.role
  if isinstance(op, ir.Load): return "trisc0"
  if isinstance(op, FPU_OPS + SFPU_OPS + (ir.StallOp, ir.SemOp)): return "trisc1"
  if isinstance(op, ir.Store): return "trisc2"
  return None

def _scalar_uses(op) -> set[int]:
  ids: set[int] = set()
  def add(v):
    if isinstance(v, ir.SVal): ids.add(v.id)
    elif isinstance(v, ir.Rect):
      for x in (v.x0, v.y0, v.x1, v.y1): add(x)
    elif isinstance(v, tuple):
      for x in v: add(x)
  for f in getattr(op, "__slots__", ()):
    if f in ("dst", "iv", "body", "then_body", "else_body"): continue
    add(getattr(op, f))
  return ids

def _sval_roles(ops: list) -> dict[int, set[ir.Role]]:
  needed: dict[int, set[ir.Role]] = {}
  def add_uses(op, roles: set[ir.Role]) -> bool:
    changed = False
    for sid in _scalar_uses(op):
      s = needed.setdefault(sid, set())
      before = len(s); s.update(roles)
      if len(s) > before: changed = True
    return changed

  def walk(seq: list) -> tuple[set[ir.Role], bool]:
    active: set[ir.Role] = set()
    changed = False
    for op in reversed(seq):
      if isinstance(op, SCALAR_DEFS):
        if (rs := needed.get(op.dst.id)):
          if isinstance(op, ir.SMov): active.update(rs)
          if add_uses(op, rs): changed = True
      elif isinstance(op, ir.Loop):
        sub_r, c = walk(op.body)
        if c: changed = True
        if sub_r:
          active.update(sub_r)
          if add_uses(op, sub_r): changed = True
      elif isinstance(op, ir.If):
        er, c1 = walk(op.else_body)
        tr, c2 = walk(op.then_body)
        if c1 or c2: changed = True
        sub_r = tr | er
        if sub_r:
          active.update(sub_r)
          s = needed.setdefault(op.cond.id, set())
          before = len(s); s.update(sub_r)
          if len(s) > before: changed = True
      elif isinstance(op, ir.Raw):
        active.add(op.role)
        for sid in _deep_uses(op.body):
          s = needed.setdefault(sid, set())
          if op.role not in s: s.add(op.role); changed = True
      elif isinstance(op, ir.Wait):
        rs = set(ir.ROLES) if op.role is None else {op.role}
        active.update(rs)
        if add_uses(op, rs): changed = True
      else:
        role = _op_role(op)
        if role is not None:
          active.add(role)
          if add_uses(op, {role}): changed = True
    return active, changed

  while True:
    _, changed = walk(ops)
    if not changed: break
  return needed

def _buf_accesses(op, buf_name: str, sval_roles: dict[int, set[ir.Role]]) -> tuple[set[ir.Role], set[ir.Role]]:
  if isinstance(op, ir.DmaRd): return ({"brisc" if op.noc == 0 else "ncrisc"}, set()) if op.l1.name == buf_name else (set(), set())
  if isinstance(op, ir.StreamFill): return ({"brisc"}, set()) if op.l1.name == buf_name else (set(), set())
  if isinstance(op, ir.DmaWait):
    role: ir.Role = "brisc" if op.noc == 0 else "ncrisc"
    w = {role} if any(b.name == buf_name for b in op.bufs) else set()
    r = {role} if any(b.name == buf_name for b in op.rd_bufs) else set()
    return w, r
  if isinstance(op, ir.SSt): return ({op.role}, set()) if op.buf.name == buf_name else (set(), set())
  if isinstance(op, ir.L1Copy):
    w = {op.role} if op.dst.name == buf_name else set()
    r = {op.role} if op.src is not None and op.src.name == buf_name else set()
    return w, r
  if isinstance(op, ir.Store): return ({"trisc2"}, set()) if op.l1.name == buf_name else (set(), set())
  if isinstance(op, ir.DmaWr): return (set(), {"ncrisc" if op.noc == 1 else "brisc"}) if op.l1.name == buf_name else (set(), set())
  if isinstance(op, ir.DmaPut): return (set(), {"brisc" if op.noc == 0 else "ncrisc"}) if op.l1_src.name == buf_name else (set(), set())
  if isinstance(op, ir.Load): return (set(), {"trisc0"}) if op.l1.name == buf_name else (set(), set())
  if isinstance(op, ir.SLd): return (set(), set(sval_roles.get(op.dst.id, ()))) if op.buf.name == buf_name else (set(), set())
  if isinstance(op, ir.Raw):   # one access by the block's core
    w = r = False
    for sub in _deep(op.body):
      sw, sr = _buf_accesses(sub, buf_name, sval_roles)
      w, r = w or bool(sw), r or bool(sr) or (isinstance(sub, ir.SLd) and sub.buf.name == buf_name)
    return ({op.role} if w else set()), ({op.role} if r else set())
  if isinstance(op, ir.Loop):
    w: set[ir.Role] = set(); r: set[ir.Role] = set()
    for sub in op.body:
      sw, sr = _buf_accesses(sub, buf_name, sval_roles)
      w.update(sw); r.update(sr)
    return w, r
  if isinstance(op, ir.If):
    w = set(); r = set()
    for sub in (*op.then_body, *op.else_body):
      sw, sr = _buf_accesses(sub, buf_name, sval_roles)
      w.update(sw); r.update(sr)
    return w, r
  return set(), set()

def _l1_names(op) -> set[str]:
  out: set[str] = set()
  for f in getattr(op, "__slots__", ()):
    v = getattr(op, f)
    out.update(x.name for x in (v if isinstance(v, tuple) else (v,)) if isinstance(x, ir.L1Buf))
  return out

def _insert_l1_sync(k: ir.Kernel, ops: list) -> tuple[list, dict[str, ir.Role], dict[str, tuple[ir.Role, ...]]]:
  sval_roles = _sval_roles(ops)
  cb_prod_role: dict[str, ir.Role] = {}
  cb_cons_roles: dict[str, tuple[ir.Role, ...]] = {}
  # Only buffers traced ops touch are synced here; one used only in `core` blocks is the user's to sync.
  traced = {name for op in _deep(ops, raw=False) for name in _l1_names(op)}
  manual_cb = {op.buf.name for op in _deep(ops) if isinstance(op, ir.CbOp)}
  if both := traced & manual_cb:
    raise ValueError(f"L1 buffer(s) {sorted(both)} have cb() calls in a `core` block but traced ops use them too, and the "
                     "compiler syncs those: drop the cb() calls, or use grid=True and sync it all by hand")
  cur = ops
  for b in list(k.l1_bufs):
    if b.grid or b.name not in traced: continue
    def rewrite_seq(seq: list, in_loop: bool) -> list:
      # First recurse into blocks that internally contain both a write and a remote read of `b`.
      items: list[tuple[object, set[ir.Role], set[ir.Role], bool]] = []
      for op in seq:
        w, r = _buf_accesses(op, b.name, sval_roles)
        if isinstance(op, (ir.Loop, ir.If)) and w and (r - w):
          if isinstance(op, ir.Loop):
            op = ir.Loop(op.iv, op.start, op.end, op.step, rewrite_seq(op.body, True))
          else:
            op = ir.If(op.cond, rewrite_seq(op.then_body, in_loop), rewrite_seq(op.else_body, in_loop))
          items.append((op, set(), set(), True))
        else:
          items.append((op, w, r, False))

      # Partition non-neutral items into alternating write phases (by one role W, including same-role reads)
      # and remote read phases (roles R != W), then attach reserve/push/wait/pop at exact boundaries.
      phases: list[tuple[ir.Role, int, int, dict[ir.Role, int], dict[ir.Role, int]]] = []
      n = len(items)
      i = 0
      while i < n:
        _, w, r, internal = items[i]
        if internal or not w:
          i += 1
          continue
        if len(w) > 1:
          raise ValueError(f"non-grid L1 buffer {b.name} written by multiple roles {sorted(w)}; use grid=True")
        W: ir.Role = next(iter(w))
        w_start = w_end = i
        j = i + 1
        while j < n:
          _, wj, rj, intj = items[j]
          if intj: break
          if not wj and not rj: j += 1; continue
          if wj and wj != {W}: break
          if rj - {W}: break
          w_end = j; j += 1
        # Now collect following remote read phase (up to next write or internal block)
        first_for_role: dict[ir.Role, int] = {}
        last_for_role: dict[ir.Role, int] = {}
        while j < n:
          _, wj, rj, intj = items[j]
          if intj or wj: break
          if not rj: j += 1; continue
          rem = rj - {W}
          if rem:
            for rr in rem:
              first_for_role.setdefault(rr, j)
              last_for_role[rr] = j
          j += 1
        if first_for_role:
          phases.append((W, w_start, w_end, first_for_role, last_for_role))
        i = j

      before: dict[int, list] = {}
      after: dict[int, list] = {}
      multi_phase = in_loop or b.depth > 1 or len(phases) > 1 or b.name in cb_prod_role
      for W, w_start, w_end, first_for_role, last_for_role in phases:
        remote_roles = tuple(sorted(first_for_role))
        if len(remote_roles) == 1:
          R = remote_roles[0]
          prev_w = cb_prod_role.get(b.name)
          if prev_w is not None and prev_w != W:
            raise ValueError(f"non-grid L1 buffer {b.name} switches writer role {prev_w} -> {W}; use grid=True")
          if len(cb_cons_roles.get(b.name, ())) > 1:
            raise ValueError(f"non-grid L1 buffer {b.name} mixes multi-consumer and single-consumer phases; use grid=True")
          cb_prod_role[b.name] = W
          before.setdefault(w_start, []).append(ir.CbOp("reserve", b, W))
          after.setdefault(w_end, []).append(ir.CbOp("push", b, W))
          before.setdefault(first_for_role[R], []).append(ir.CbOp("wait", b, R))
          after.setdefault(last_for_role[R], []).append(ir.CbOp("pop", b, R))
        elif not multi_phase:
          sf = k.sflag(name=f"_bc_{b.name}")
          after.setdefault(w_end, []).append(ir.SyncSet(sf, 0, 1, role=W))
          for rr in remote_roles:
            before.setdefault(first_for_role[rr], []).append(ir.Wait(sf, 0, ir.WaitMode.GE, 1, role=rr))
        else:
          prev_w = cb_prod_role.get(b.name)
          if prev_w is not None and prev_w != W:
            raise ValueError(f"non-grid L1 buffer {b.name} switches writer role {prev_w} -> {W}; use grid=True")
          prev_c = cb_cons_roles.get(b.name)
          if prev_w is not None and prev_c != remote_roles:
            raise ValueError(f"non-grid L1 buffer {b.name} changes consumer roles {prev_c} -> {remote_roles}; use grid=True")
          cb_prod_role[b.name] = W
          cb_cons_roles[b.name] = remote_roles
          before.setdefault(w_start, []).append(ir.CbOp("reserve", b, W))
          after.setdefault(w_end, []).append(ir.CbOp("push", b, W))
          for rr in remote_roles:
            before.setdefault(first_for_role[rr], []).append(ir.CbOp("wait", b, rr))
            after.setdefault(last_for_role[rr], []).append(ir.CbOp("pop", b, rr))

      out: list = []
      for idx, (op, _, _, _) in enumerate(items):
        if idx in before: out.extend(before[idx])
        out.append(op)
        if idx in after: out.extend(after[idx])
      return out

    cur = rewrite_seq(cur, False)
  return cur, cb_prod_role, cb_cons_roles

def _check_raw(ops: list) -> None:
  # Ops whose core is fixed by what they are (unpack, math, pack, a NoC) must be written in that core's block.
  for raw in _deep_raw(ops):
    for o in _deep(raw.body):
      if isinstance(o, (ir.SyncSet, ir.SSt, ir.L1Copy, ir.CbOp, ir.Wait, ir.SemOp, ir.StallOp, ir.BankOp)): continue   # any core
      if (r := _op_role(o)) is not None and r != raw.role:
        raise ValueError(f"{type(o).__name__} runs on {r} but is written in `with k.core({raw.role!r})`"
                         + (" (mvmul's a=/b= shortcut emits the loads: write them in the trisc0 block)" if isinstance(o, ir.Load) else ""))
  # A scalar made inside a `core` block exists only on that core.
  owner: dict[int, tuple[ir.Role, ir.SVal]] = {}
  def defs(seq: list, role: ir.Role):
    for op in seq:
      if isinstance(op, SCALAR_DEFS): owner[op.dst.id] = (role, op.dst)
      if isinstance(op, ir.Loop): owner[op.iv.id] = (role, op.iv)
      for b in _bodies(op): defs(b, role)
  def uses(seq: list, role: ir.Role | None):
    for op in seq:
      if isinstance(op, ir.Raw):
        if role is None: defs(op.body, op.role)
        uses(op.body, op.role); continue
      for sid in _scalar_uses(op):
        if sid in owner and owner[sid][0] != role:
          r, v = owner[sid]
          raise ValueError(f"scalar {v} is made inside `with k.core({r!r})` and exists only there, but is used "
                           f"{'in traced code' if role is None else f'in a {role} block'}; make it outside the block")
      for b in _bodies(op): uses(b, role)
  uses(ops, None)

def _raw_dst_kind(op: ir.Raw) -> str | None:
  """How a `core` block takes part in the Dst handoff between unpack, math and pack."""
  leaves = list(_deep(op.body))
  if op.role == "trisc0" and any(isinstance(o, ir.Load) and isinstance(o.dst, ir.DstBuf) for o in leaves): return "dst_load"
  if op.role == "trisc1" and any(isinstance(o, FPU_OPS + SFPU_OPS) for o in leaves): return "math"
  if op.role == "trisc2" and any(isinstance(o, ir.Store) for o in leaves): return "pack"
  return None

def _flatten_raw(seq: list) -> list:
  out: list = []
  for op in seq:
    if isinstance(op, ir.Raw): out.extend(op.body)
    elif isinstance(op, ir.Loop): out.append(ir.Loop(op.iv, op.start, op.end, op.step, _flatten_raw(op.body)))
    elif isinstance(op, ir.If): out.append(ir.If(op.cond, _flatten_raw(op.then_body), _flatten_raw(op.else_body)))
    else: out.append(op)
  return out

# ---- Multicast overlap check ----
# Two cores multicasting at once on the same NoC to overlapping rectangles can deadlock the NoC. For every core of the
# launch grid this evaluates each dma_mcast's guard and rectangle (core_x / core_y / core_id, constants, and the
# iterations of short loops with constant bounds) and rejects two different cores that certainly multicast to
# overlapping rectangles with no wait between them: a wait, on the issuing role, that every core runs. A multicast
# whose guard or rectangle depends on runtime values (args, L1 loads) can't be checked here.

_MCAST_UNROLL = 16   # loops up to this many iterations are evaluated per iteration; longer ones as "any iteration"
_SBIN_EVAL = {
  "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
  "div": lambda a, b: a // b if b else None, "rem": lambda a, b: a % b if b else None,
  "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b,
  "shl": lambda a, b: a << b if 0 <= b < 32 else None, "shr": lambda a, b: a >> b if 0 <= b < 32 else None,
  "eq": lambda a, b: int(a == b), "ne": lambda a, b: int(a != b), "lt": lambda a, b: int(a < b),
  "le": lambda a, b: int(a <= b), "gt": lambda a, b: int(a > b), "ge": lambda a, b: int(a >= b),
}

def _grid_cores(grid: tuple[int, ...] | None) -> list[tuple[int, int]]:
  """Logical (x, y) of each launched worker, column-major as Device.launch_grid / grid_workers lay them out."""
  gx, gy, n = (14, 10, 138) if grid is None else (14, 10, grid[0]) if len(grid) == 1 else (grid[0], grid[1], grid[0] * grid[1])
  return [(x, y) for x in range(gx) for y in range(gy)][:n]

def _mcast_trace(ops: list, x: int, y: int) -> list[tuple]:
  """One core's run of `ops` as ("send", noc, key, rect | None, certain, op) and ("wait", role, key, certain) events.
  key = (op identity, loop iterations; None for an iteration not evaluated)."""
  env: dict[int, int | None] = {}
  events: list[tuple] = []
  def ev(v) -> int | None: return v if isinstance(v, int) else env.get(v.id) if isinstance(v, ir.SVal) else None
  def mutated(seq: list) -> set[int]: return {op.dst.id for op in _deep(seq) if isinstance(op, ir.SMov)}
  def walk(seq: list, certain: bool, iters: tuple):
    for op in seq:
      if isinstance(op, ir.SImm): env[op.dst.id] = op.val
      elif isinstance(op, ir.SMov): env[op.dst.id] = ev(op.val)
      elif isinstance(op, ir.SCore): env[op.dst.id] = {"x": x, "y": y, "id": x * 10 + y}.get(op.field)
      elif isinstance(op, (ir.SArg, ir.SLd)): env[op.dst.id] = None
      elif isinstance(op, ir.SBin):
        a, b = ev(op.a), ev(op.b)
        env[op.dst.id] = None if a is None or b is None else _SBIN_EVAL[op.op](a, b)
      elif isinstance(op, ir.Loop):
        s, e = ev(op.start), ev(op.end)
        trips = range(s, e, op.step) if s is not None and e is not None else None
        if trips is not None and len(trips) == 0: continue
        if trips is not None and len(trips) <= _MCAST_UNROLL and any(isinstance(o, ir.DmaMcast) for o in _deep(op.body)):
          for v in trips:
            env[op.iv.id] = v
            walk(op.body, certain, (*iters, v))
        else:
          kill = mutated(op.body)
          for sid in kill: env[sid] = None
          env[op.iv.id] = None
          walk(op.body, certain and trips is not None, (*iters, None))
          for sid in kill: env[sid] = None
      elif isinstance(op, ir.If):
        if (c := ev(op.cond)) is not None: walk(op.then_body if c else op.else_body, certain, iters); continue
        before = dict(env)
        walk(op.then_body, False, iters)
        then_env = dict(env); env.clear(); env.update(before)
        walk(op.else_body, False, iters)
        for sid in set(env) | set(then_env):
          if env.get(sid) != then_env.get(sid): env[sid] = None
      elif isinstance(op, ir.Raw): walk(op.body, certain, iters)
      elif isinstance(op, ir.Wait): events.append(("wait", op.role, (id(op), iters), certain))
      elif isinstance(op, ir.StreamFill):
        if (ev(op.leader[0]), ev(op.leader[1])) == (x, y):
          r = tuple(ev(v) for v in (op.rect.x0, op.rect.y0, op.rect.x1, op.rect.y1))
          events.append(("send", 0, (id(op), iters), None if None in r else r, certain, op))
      elif isinstance(op, ir.DmaMcast) and op.device is None:
        r = tuple(ev(v) for v in (op.rect.x0, op.rect.y0, op.rect.x1, op.rect.y1))
        events.append(("send", op.noc, (id(op), iters), None if None in r else r, certain, op))
  walk(ops, True, ())
  return events

def check_mcast_overlap(k: ir.Kernel, ops: list | None = None) -> None:
  ops = k.body if ops is None else ops
  if not any(isinstance(op, ir.DmaMcast) and op.device is None for op in _deep(ops)): return
  traces = {c: _mcast_trace(ops, *c) for c in _grid_cores(k.grid)[:k.worker_count]}
  for noc, role in ((0, "brisc"), (1, "ncrisc")):
    # A wait splits the multicasts before it from those after it only if every core certainly runs it.
    def bounds(ev: list) -> set:
      return {e[2] for e in ev if e[0] == "wait" and e[1] in (None, role) and e[3] and None not in e[2][1]}
    common = set.intersection(*(bounds(ev) for ev in traces.values()))
    sends: dict[int, dict[tuple, ir.DmaMcast]] = {}   # epoch -> {(core, rect): op}
    for core, ev in traces.items():
      epoch = 0
      for e in ev:
        if e[0] == "wait" and e[2] in common: epoch += 1
        elif e[0] == "send" and e[1] == noc and e[3] is not None and e[4]:
          sends.setdefault(epoch, {}).setdefault((core, e[3]), e[5])
    for group in sends.values():
      items = list(group.items())
      for i, ((ca, (ax0, ay0, ax1, ay1)), op_a) in enumerate(items):
        for (cb, (bx0, by0, bx1, by1)), op_b in items[i + 1:]:
          if ca != cb and ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1:
            raise ValueError(
              f"{k.name}: cores {ca} and {cb} can multicast at once on NoC{noc} to overlapping rectangles "
              f"({ax0},{ay0})..({ax1},{ay1}) and ({bx0},{by0})..({bx1},{by1}) ({op_a.flag and op_a.flag.name} / {op_b.flag and op_b.flag.name}), "
              f"which can deadlock the NoC: make the rectangles disjoint, or put a wait every core runs (on {role} or "
              "all roles) between the two multicasts")

def _route_copies(ops: list) -> list:
  """For a scalar copy kernel, keep synchronous writes on the reader's core. This eliminates
  the producer/consumer handshake and preserves program order when external buffers alias."""
  reads = set()
  writes = []
  for op in _deep(ops):
    if isinstance(op, ir.DmaRd) and op.tid is None and op.l1.depth == 1: reads.add(op.noc)
    elif isinstance(op, ir.DmaWr) and op.auto_route and op.l1.depth == 1: writes.append(op)
    elif not isinstance(op, SCALAR_DEFS + (ir.SSt, ir.L1Copy)): return ops
  if not writes or len(reads) != 1 or any(_deep_raw(ops)): return ops
  noc = next(iter(reads))
  role = "brisc" if noc == 0 else "ncrisc"
  if any(isinstance(op, (ir.SSt, ir.L1Copy)) and op.role != role for op in _deep(ops)): return ops
  def place(seq):
    out = []
    for op in seq:
      if isinstance(op, ir.DmaWr): op = replace(op, noc=noc)
      elif isinstance(op, ir.Loop): op = replace(op, body=place(op.body))
      elif isinstance(op, ir.If): op = replace(op, then_body=place(op.then_body), else_body=place(op.else_body))
      out.append(op)
    return out
  return place(ops)

def _route_broadcasts(ops: list) -> list:
  """Place each ready-buffer multicast and its publication on one issuer. Prefer a fabric
  with fewer potentially overlapping multicast sites. The overlap check validates the placed program."""
  if not any(isinstance(op, ir.BroadcastReady) for op in _deep(ops)): return ops
  rects = [[], []]
  for op in _deep(ops):
    if isinstance(op, ir.DmaMcast) and op.device is None: rects[op.noc].append(op.rect)

  def overlaps(a, b):
    for hi, lo in ((a.x1, b.x0), (b.x1, a.x0), (a.y1, b.y0), (b.y1, a.y0)):
      if isinstance(hi, int) and isinstance(lo, int) and hi < lo: return False
    return True

  def route(seq):
    out = []
    for op in seq:
      if isinstance(op, ir.BroadcastReady):
        noc = min((0, 1), key=lambda i: sum(overlaps(op.rect, r) for r in rects[i]))
        role = "brisc" if noc == 0 else "ncrisc"
        out.append(ir.Wait(op.after, 0, ir.WaitMode.GE, op.epoch, role))
        send = ir.DmaMcast(op.buf, op.buf, op.rect, op.nbytes, op.delivered, op.epoch, noc=noc, include_self=False)
        if isinstance(op.multiple, ir.SVal): out.append(ir.If(op.multiple, [send]))
        elif op.multiple: out.append(send)
        out.append(ir.SyncSet(op.delivered, 0, op.epoch, role=role))
        rects[noc].append(op.rect)
      elif isinstance(op, ir.Loop): out.append(replace(op, body=route(op.body)))
      elif isinstance(op, ir.Raw):
        if any(isinstance(x, ir.BroadcastReady) for x in _deep(op.body)): raise ValueError("broadcast requires traced control flow")
        out.append(op)
      elif isinstance(op, ir.If): out.append(replace(op, then_body=route(op.then_body), else_body=route(op.else_body)))
      else: out.append(op)
    return out
  return route(ops)

def _batch_dma(ops: list) -> list:
  """Share a wait across independent transfers. A wait participates in normal buffer handoff analysis."""
  arithmetic = (ir.SArg, ir.SCore, ir.SBin, ir.SImm)
  def streaming_transfer(loop):
    # A simple transfer loop can wait once after all iterations if its destination advances
    # by at least a transfer each time. Scalar values defined outside the loop are invariant here.
    transfers = [op for op in loop.body if not isinstance(op, arithmetic)]
    if len(transfers) != 1: return None
    dma = transfers[0]
    if not isinstance(dma, (ir.DmaRd, ir.DmaWr)) or dma.tid is not None: return None
    off = dma.l1_off if isinstance(dma, ir.DmaRd) else dma.ext_off
    if not isinstance(dma.nbytes, int) or not isinstance(off, ir.SVal): return None
    slopes = {loop.iv.id: 1}
    def slope(v): return slopes.get(v.id, 0) if isinstance(v, ir.SVal) else 0
    for op in loop.body:
      if not isinstance(op, ir.SBin): continue
      a, b = slope(op.a), slope(op.b)
      if a is None or b is None: value = None
      elif op.op == "add": value = a + b
      elif op.op == "sub": value = a - b
      elif op.op == "mul" and isinstance(op.b, int): value = a * op.b
      elif op.op == "mul" and isinstance(op.a, int): value = b * op.a
      else: value = None if a or b else 0
      slopes[op.dst.id] = value
    stride = slope(off)
    return dma if stride is not None and abs(stride * loop.step) >= dma.nbytes else None

  def disjoint(a, b):
    if type(a) is not type(b) or a.noc != b.noc: return False
    if isinstance(a, ir.DmaRd):
      if a.l1 != b.l1: return a.l1.at is None and b.l1.at is None
      x, y = a.l1_off, b.l1_off
    else:
      if a.ext != b.ext: return False  # two launch arguments may refer to overlapping buffer views
      x, y = a.ext_off, b.ext_off
    return all(isinstance(v, int) for v in (x, y, a.nbytes, b.nbytes)) and (x + a.nbytes <= y or y + b.nbytes <= x)

  def batch_tid(op): return ir.BatchTid.READ if isinstance(op, ir.DmaRd) else ir.BatchTid.WRITE

  def wait(transfers, tid):
    write = isinstance(transfers[0], ir.DmaWr)
    bufs = tuple(dict.fromkeys(op.l1 for op in transfers if not op.l1.grid))
    return ir.DmaWait(tid, transfers[0].noc, () if write else bufs, bufs if write else (), write)

  def visit(seq):
    out, pending = [], []
    def flush():
      if len(pending) > 1:
        transfers = [out[i] for i in pending]
        tid = batch_tid(transfers[0])
        for i in pending: out[i] = replace(out[i], tid=tid)
        out.append(wait(transfers, tid))
      pending.clear()
    for op in seq:
      if isinstance(op, (ir.DmaRd, ir.DmaWr)) and op.tid is None:
        if any(not disjoint(out[i], op) for i in pending): flush()
        pending.append(len(out))
      elif not isinstance(op, arithmetic):
        flush()
        if isinstance(op, ir.Loop):
          if (dma := streaming_transfer(op)) is not None:
            tid = batch_tid(dma)
            out.append(replace(op, body=[replace(x, tid=tid) if x is dma else x for x in op.body]))
            out.append(wait([dma], tid))
            continue
          op = replace(op, body=visit(op.body))
        elif isinstance(op, ir.If): op = replace(op, then_body=visit(op.then_body), else_body=visit(op.else_body))
      out.append(op)
    flush()
    return out
  return visit(ops)

def split_kernel(k: ir.Kernel) -> SplitProgram:
  _check_raw(k.body)
  ops = _route_broadcasts(_route_copies(k.body))
  check_mcast_overlap(k, ops)
  ops = _batch_dma(_lower_ops(_fpu_elementwise(ops)))
  ops, cb_prod_role, cb_cons_roles = _insert_l1_sync(k, ops)
  # cb() calls written in `core` blocks
  man_cons: dict[str, set[ir.Role]] = {}
  for op in _deep(ops):
    if not isinstance(op, ir.CbOp) or op.buf.name in cb_cons_roles: continue
    if op.kind in ("reserve", "push"):
      if cb_prod_role.setdefault(op.buf.name, op.role) != op.role:
        raise ValueError(f"CB {op.buf.name} has two producers ({cb_prod_role[op.buf.name]}, {op.role})")
    else: man_cons.setdefault(op.buf.name, set()).add(op.role)
  cb_cons_roles |= {b: tuple(r for r in ir.ROLES if r in rs) for b, rs in man_cons.items()}
  lay = alloc_layout(k, ops, cb_prod_role=cb_prod_role, cb_cons_roles=cb_cons_roles)
  # With traced Dst work the compiler owns semaphores 0..2 and runs `core` blocks through the same Dst handoff.
  traced_dst = any(isinstance(o, FPU_OPS + SFPU_OPS + (ir.Store,)) or (isinstance(o, ir.Load) and isinstance(o.dst, ir.DstBuf))
                   for o in _deep(ops, raw=False))
  if traced_dst and any(isinstance(o, ir.SemOp) and o.sem <= 2 for o in _deep(ops)):
    raise ValueError("semaphores 0..2 carry the compiler's Dst handoff in a kernel with traced unpack/math/pack ops; "
                     "use semaphores 3+ in `core` blocks")

  trisc1_unit: list[str | None] = [None]   # "fpu" | "sfpu"
  dst_dirty_t1: list[bool] = [False]       # TRISC1 wrote Dst since last TRISC2 handoff
  dst_pending_t0: list[bool] = [False]     # TRISC0 wrote Dst since last TRISC1 wait

  def finish_unpack(out):
    if dst_pending_t0[0]:
      out["trisc0"].extend([ir.StallOp("sync", "unpack0"), ir.SemOp("post", 2)])
      out["trisc1"].extend([ir.SemOp("wait_zero", 2, "math|sfpu|sync"), ir.SemOp("get", 2)])
      dst_pending_t0[0] = False

  def project(seq: list) -> dict[ir.Role, list]:
    out: dict[ir.Role, list] = {r: [] for r in ir.ROLES}
    for op in seq:
      if isinstance(op, SCALAR_DEFS):
        for r in ir.ROLES: out[r].append(op)
      elif isinstance(op, ir.Loop):
        # An unpack before the loop cannot share a handoff with an unpack inside it:
        # later iterations must also wait for math to finish reading the previous tile.
        finish_unpack(out)
        dst_dirty_t1[0] = False
        trisc1_unit[0] = "unknown"
        sub = project(op.body)
        finish_unpack(sub)
        dst_dirty_t1[0] = False
        trisc1_unit[0] = "unknown"
        for r in ir.ROLES: out[r].append(ir.Loop(op.iv, op.start, op.end, op.step, sub[r]))
      elif isinstance(op, ir.If):
        finish_unpack(out)
        u_in, d_in = trisc1_unit[0], dst_dirty_t1[0]
        t_sub = project(op.then_body)
        finish_unpack(t_sub)
        d_t = dst_dirty_t1[0]
        trisc1_unit[0], dst_dirty_t1[0] = u_in, d_in
        e_sub = project(op.else_body)
        finish_unpack(e_sub)
        trisc1_unit[0] = "unknown"
        dst_dirty_t1[0] = d_t and dst_dirty_t1[0]
        for r in ir.ROLES: out[r].append(ir.If(op.cond, t_sub[r], e_sub[r]))
      elif isinstance(op, ir.Wait):
        for r in ir.ROLES if op.role is None else (op.role,): out[r].append(op)
      elif isinstance(op, ir.Raw):
        _emit_with_sync(op, op.role, out, trisc1_unit, dst_dirty_t1, dst_pending_t0, _raw_dst_kind(op) if traced_dst else None)
      else:
        role = _op_role(op)
        assert role is not None, f"unhandled op {op}"
        _emit_with_sync(op, role, out, trisc1_unit, dst_dirty_t1, dst_pending_t0)
    return out

  raw = project(ops)
  _verify_raw_balance(raw, lay)
  raw = {r: _pipeline_dma(k, seq, r) for r, seq in raw.items()}
  pruned = {r: _flatten_raw(_prune_role(raw[r])) for r in ir.ROLES}
  sp = SplitProgram(k, lay, pruned)
  verify_split(sp)
  return sp

def dma_cap(k: ir.Kernel) -> int:
  """DRAM transfers a core keeps in flight. Measured on p150a (boop-docs dram_layout FINDINGS, research.md rule 2):
  routers serve inputs round-robin by packet, so uncapped readers near the DRAM columns starve the rest (452 GB/s,
  ~10x per-core spread at 139 cores); 1-2 in flight per core gives 511 GB/s at any transfer size from 1 to 16 KB.
  Fewer cores need more in flight to cover the ~0.35 us DRAM round trip."""
  if k.dma_cap is not None: return k.dma_cap
  n = k.worker_count
  return 2 if n >= 88 else 4 if n >= 42 else 8

def _pipeline_dma(k: ir.Kernel, seq: list, role: ir.Role) -> list:
  """Keep DRAM transfers in flight across loop iterations (BRISC reads, NCRISC writes).

  In a loop body, a whole-buffer transfer framed by its CB handshake (`reserve, read, push` / `wait, write, pop`) is
  issued asynchronously and published L iterations later: the push of a read (the pop of a write) waits for that
  transfer's NoC transaction id first. Each stream rotates through L + 1 ids and addresses its slot `ahead` bytes past
  the CB pointer. All of an iteration's transfers are issued before any is completed, so with L = 0 they still overlap.
  The core keeps at most streams x (L + 1) transfers in flight, chosen to stay within dma_cap(k). The consumer side is
  unchanged: it sees pushes in order, at most L iterations later. Loops whose data-movement core also waits on another
  core (other than its own CB handshakes) are left alone: a delayed push could hold up the data it is waiting for."""
  if role not in ("brisc", "ncrisc"): return seq
  read = role == "brisc"
  frame = ("reserve", "push") if read else ("wait", "pop")
  xfer = ir.DmaRd if read else ir.DmaWr

  def triples(body: list) -> list[int] | None:
    found, i, rest = [], 0, []
    while i < len(body):
      if _is_triple(body, i): found.append(i); i += 3
      else: rest.append(body[i]); i += 1
    blocking = any(isinstance(o, (ir.Wait, ir.SemOp, ir.SLd, ir.Raw)) or isinstance(o, ir.CbOp) and o.kind in ("wait", "reserve")
                   for o in _deep(rest))
    return None if blocking else found

  def _is_triple(body, i):
    a, x, b = body[i:i + 3] if i + 2 < len(body) else (None, None, None)
    return (isinstance(a, ir.CbOp) and a.kind == frame[0] and a.role == role and a.n is None and isinstance(x, xfer)
            and x.l1 is a.buf and x.tid is None and x.l1_off == 0 and x.nbytes == a.buf.nbytes and a.buf.nbytes == a.buf.unit
            and x.stride is None and isinstance(b, ir.CbOp) and b.kind == frame[1] and b.buf is a.buf and b.n is None)

  def var() -> ir.SVal:
    d = k._new_s(); d.mut = True; return d
  def sbin(out: list, op: str, a, b) -> ir.SVal:
    d = k._new_s(); out.append(ir.SBin(d, op, a, b)); return d

  def loop(op: ir.Loop) -> list:
    body = walk(op.body)
    idx = triples(body)
    if not idx: return [ir.Loop(op.iv, op.start, op.end, op.step, body)]
    n = len(idx)
    per = max(1, dma_cap(k) // n)
    lp1 = 1 << (per.bit_length() - 1)                                     # L + 1, a power of two
    lp1 = min(lp1, *(1 << (body[i].buf.depth.bit_length() - 1) for i in idx))
    try: tid0 = k.alloc_tids(n * lp1, noc=0 if read else 1)
    except ValueError: return [ir.Loop(op.iv, op.start, op.end, op.step, body)]
    L = lp1 - 1
    pre: list = []
    cnt = var(); pre.append(ir.SMov(cnt, 0))
    ahead = [var() for _ in idx]
    for v in ahead: pre.append(ir.SMov(v, 0))
    new_body, done = [], []
    slot = sbin(new_body, "and", cnt, L) if L else 0
    pos = 0
    for s, i in enumerate(idx):
      new_body.extend(body[pos:i]); pos = i + 3
      a, x, b = body[i:i + 3]
      u, tb = a.buf.unit, tid0 + s * lp1
      tid = sbin(new_body, "add", slot, tb) if L else tb
      av = ahead[s]
      if L:
        need = sbin(new_body, "add", av, u)
        new_body.append(ir.CbOp(a.kind, a.buf, role, need))
        new_body.append(dataclasses.replace(x, tid=tid, ahead=av))
        new_body.append(ir.SMov(av, need))
        old = sbin(done, "add", sbin(done, "and", sbin(done, "add", cnt, 1), L), tb)   # issued L iterations ago
        full = sbin(done, "gt", av, L * u)
        dec = [ir.DmaWait(old, x.noc, (), (), not read, sent_only=True), ir.CbOp(b.kind, b.buf, role)]   # slot reuse: sent
        dec.append(ir.SMov(av, sbin(dec, "sub", av, u)))
        done.append(ir.If(full, dec, []))
      else:
        new_body.append(a)
        new_body.append(dataclasses.replace(x, tid=tid))
        done.append(ir.DmaWait(tid, x.noc, (), (), not read, sent_only=True))
        done.append(b)
    new_body.extend(body[pos:])
    new_body.extend(done)
    if L: new_body.append(ir.SMov(cnt, sbin(new_body, "add", cnt, 1)))
    post: list = []
    if L:
      for s, i in enumerate(idx):
        x, b = body[i + 1], body[i + 2]
        for t in range(lp1): post.append(ir.DmaWait(tid0 + s * lp1 + t, x.noc, (), (), not read))
        post.append(ir.CbOp(b.kind, b.buf, role, ahead[s]))
    return [*pre, ir.Loop(op.iv, op.start, op.end, op.step, new_body), *post]

  def walk(ops: list) -> list:
    out = []
    for op in ops:
      if isinstance(op, ir.Loop): out.extend(loop(op))
      elif isinstance(op, ir.If): out.append(ir.If(op.cond, walk(op.then_body), walk(op.else_body)))
      else: out.append(op)
    return out
  return walk(seq)

def _emit_with_sync(op, role: ir.Role, out: dict[ir.Role, list],
                    t1_unit: list, dst_dirty_t1: list, dst_pending_t0: list, raw_kind: str | None = None):
  # A `core` block (ir.Raw) is one op of its core and nothing inside it is touched. With traced unpack/math/pack ops
  # around it (raw_kind set) it goes through the same Dst handoff as the traced op it stands in for.
  if isinstance(op, ir.Raw) and raw_kind is None:
    out[role].append(op)
    return
  dst_load = raw_kind == "dst_load" or (isinstance(op, ir.Load) and isinstance(op.dst, ir.DstBuf))

  if isinstance(op, ir.CbOp):
    if op.kind == "push" and role == "trisc2": out[role].append(ir.BankOp("drain"))
    if op.kind == "pop" and role == "trisc0": out[role].extend([ir.StallOp("sync", "unpack0|unpack1"), ir.BankOp("drain")])
    out[role].append(op)
    return

  if isinstance(op, ir.Load) and not dst_load:
    out["trisc0"].extend([ir.StallOp("unpack", "srca_clr" if op.dst is ir.SrcReg.A else "srcb_clr"), op])
    return

  if dst_load:
    if dst_dirty_t1[0]:
      out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("post", 0)])
      out["trisc0"].extend([ir.SemOp("wait_zero", 0, "unpack|sync"), ir.SemOp("get", 0)])
      dst_dirty_t1[0] = False
    elif not dst_pending_t0[0]:
      # Gate TRISC0 behind TRISC1 draining any math/sfpu and waiting for any in-flight TRISC2 pack (sem 1).
      out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("wait_max", 1, "math|sfpu|sync"), ir.SemOp("post", 0)])
      out["trisc0"].extend([ir.SemOp("wait_zero", 0, "unpack|sync"), ir.SemOp("get", 0)])
    out["trisc0"].append(op)
    dst_pending_t0[0] = True
    return

  if role == "trisc1":
    if not dst_dirty_t1[0]:
      out["trisc1"].append(ir.SemOp("wait_max", 1, "math|sfpu|sync"))
    if dst_pending_t0[0]:
      out["trisc0"].extend([ir.StallOp("sync", "unpack0"), ir.SemOp("post", 2)])
      out["trisc1"].extend([ir.SemOp("wait_zero", 2, "math|sfpu|sync"), ir.SemOp("get", 2)])
      dst_pending_t0[0] = False
    is_sfpu = isinstance(op, SFPU_OPS)
    unit = "unknown" if isinstance(op, ir.Raw) else "sfpu" if is_sfpu else "fpu"
    if t1_unit[0] is not None and t1_unit[0] != unit:
      out["trisc1"].append(ir.StallOp("math|sfpu", "math|sfpu") if unit == "unknown" else
                           ir.StallOp("sfpu", "math") if is_sfpu else ir.StallOp("math", "sfpu"))
    t1_unit[0] = unit
    if isinstance(op, (ir.MatmulTile, ir.Mvmul, ir.FpuElw)):
      out["trisc1"].append(ir.StallOp("math", "srca_vld|srcb_vld"))
      out["trisc1"].append(op)
      if not op.keep_a: out["trisc1"].append(ir.BankOp("rel_a"))
      if not op.keep_b: out["trisc1"].append(ir.BankOp("rel_b"))
    elif isinstance(op, ir.Move) and op.src in (ir.SrcReg.A, ir.SrcReg.B):
      w = "srca_vld" if op.src is ir.SrcReg.A else "srcb_vld"
      out["trisc1"].extend([ir.StallOp("math", w), op, ir.BankOp("rel_a" if op.src is ir.SrcReg.A else "rel_b")])
    else:
      out["trisc1"].append(op)
    dst_dirty_t1[0] = True
    return

  if isinstance(op, ir.Store) or raw_kind == "pack":
    if dst_pending_t0[0]:
      out["trisc0"].extend([ir.StallOp("sync", "unpack0"), ir.SemOp("post", 2)])
      out["trisc1"].extend([ir.SemOp("wait_zero", 2, "math|sfpu|sync"), ir.SemOp("get", 2)])
      dst_pending_t0[0] = False
    if dst_dirty_t1[0]:
      out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("post", 1)])
      dst_dirty_t1[0] = False
    else:
      out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("wait_max", 1, "math|sfpu|sync"), ir.SemOp("post", 1)])
    out["trisc2"].extend([
      ir.SemOp("wait_zero", 1, "tdma|pack|sync"),
      op,
      ir.StallOp("sync", "pack0"),
      ir.SemOp("get", 1),
    ])
    return

  if isinstance(op, ir.SyncSet) and role in ("trisc0", "trisc1", "trisc2"):
    if role == "trisc0": out[role].append(ir.StallOp("sync", "unpack0|unpack1"))
    elif role == "trisc2": out[role].append(ir.StallOp("sync", "pack0"))
    else: out[role].append(ir.StallOp("sync", "math|sfpu"))
    out[role].append(ir.BankOp("drain"))
    out[role].append(op)
    return

  out[role].append(op)

def _has_real_work(seq: list) -> bool:
  for op in seq:
    if isinstance(op, SCALAR_DEFS + (ir.Wait,)): continue
    if isinstance(op, ir.Loop):
      if _has_real_work(op.body): return True
    elif isinstance(op, ir.If):
      if _has_real_work(op.then_body) or _has_real_work(op.else_body): return True
    else: return True
  return False

def _prune_role(seq: list) -> list:
  def has_wait(ops: list) -> bool:
    return any(isinstance(op, ir.Wait) or (isinstance(op, ir.Loop) and has_wait(op.body))
               or (isinstance(op, ir.If) and (has_wait(op.then_body) or has_wait(op.else_body))) for op in ops)

  def has_grid_wait(ops: list) -> bool:
    return any((isinstance(op, ir.Wait) and op.flag.grid) or (isinstance(op, ir.Loop) and has_grid_wait(op.body))
               or (isinstance(op, ir.If) and (has_grid_wait(op.then_body) or has_grid_wait(op.else_body))) for op in ops)

  def has_smov(ops: list) -> bool:
    return any(isinstance(op, ir.SMov) or (isinstance(op, ir.Loop) and has_smov(op.body))
               or (isinstance(op, ir.If) and (has_smov(op.then_body) or has_smov(op.else_body))) for op in ops)

  def drop_empty(ops: list, top: bool) -> list:
    # Waits nested in loops/ifs order later work (the next iteration, or code after the block), so they are kept;
    # only waits (or wait-only blocks) trailing the whole role program have no consumer.
    out = []
    for op in ops:
      if isinstance(op, ir.Loop):
        body = drop_empty(op.body, False)
        if _has_real_work(body) or has_wait(body) or has_smov(body): out.append(ir.Loop(op.iv, op.start, op.end, op.step, body))
      elif isinstance(op, ir.If):
        t, e = drop_empty(op.then_body, False), drop_empty(op.else_body, False)
        if _has_real_work(t) or _has_real_work(e) or has_wait(t) or has_wait(e) or has_smov(t) or has_smov(e):
          out.append(ir.If(op.cond, t, e))
      else: out.append(op)
    if top:   # waits on grid flags stay: remote writes must land before the firmware zeroes the control region on return
      while out and not _has_real_work(out[-1:]) and not isinstance(out[-1], SCALAR_DEFS) and not has_grid_wait(out[-1:]):
        out.pop()
    return out

  cleaned = drop_empty(seq, True)
  if not _has_real_work(cleaned): return []

  needed: set[int] = set()
  def mark(ops: list) -> list:
    kept = []
    for op in reversed(ops):
      if isinstance(op, SCALAR_DEFS):
        if op.dst.id in needed:
          needed.update(_scalar_uses(op))
          kept.append(op)
      elif isinstance(op, ir.Loop):
        while True:
          before_n = len(needed)
          body = mark(op.body)
          if len(needed) == before_n: break
        if body:
          needed.update(_scalar_uses(op))
          kept.append(ir.Loop(op.iv, op.start, op.end, op.step, body))
      elif isinstance(op, ir.If):
        e = mark(op.else_body)
        t = mark(op.then_body)
        if t or e:
          needed.add(op.cond.id)
          kept.append(ir.If(op.cond, t, e))
      elif isinstance(op, ir.Raw):   # kept as written, with every scalar it reads
        needed.update(_deep_uses(op.body))
        kept.append(op)
      else:
        needed.update(_scalar_uses(op))
        kept.append(op)
    kept.reverse()
    return kept
  return mark(cleaned)

def _verify_raw_balance(raw: dict[ir.Role, list], lay: Layout) -> None:
  def check_block(seqs: dict[ir.Role, list], ctx: str):
    posts: dict[int, int] = {}
    gets: dict[int, int] = {}
    cb_cnt: dict[tuple[str, ir.Role, str], int] = {}
    dvalid_a = rel_a = dvalid_b = rel_b = 0
    cf_nodes: dict[ir.Role, list] = {r: [] for r in ir.ROLES}

    for r in ir.ROLES:
      # `core` blocks are counted flat: their loops are per core, so they can't be matched across cores like traced ones.
      for op in (o for top in seqs[r] for o in (_deep(top.body) if isinstance(top, ir.Raw) else (top,))):
        if isinstance(op, (ir.Loop, ir.If)):
          cf_nodes[r].append(op)
        elif isinstance(op, ir.SemOp):
          if op.kind == "post": posts[op.sem] = posts.get(op.sem, 0) + 1
          elif op.kind == "get": gets[op.sem] = gets.get(op.sem, 0) + 1
        elif isinstance(op, ir.CbOp):
          k = (op.buf.name, r, op.kind)
          cb_cnt[k] = cb_cnt.get(k, 0) + 1
        elif r == "trisc0" and isinstance(op, ir.Load):
          if op.dst is ir.SrcReg.A: dvalid_a += 1
          elif op.dst is ir.SrcReg.B: dvalid_b += 1
        elif r == "trisc0" and isinstance(op, ir.BankOp):
          if op.kind == "dvalid_a": dvalid_a += 1
          elif op.kind == "dvalid_b": dvalid_b += 1
        elif r == "trisc1" and isinstance(op, ir.BankOp):
          if op.kind == "rel_a": rel_a += 1
          elif op.kind == "rel_b": rel_b += 1

    for sem in set(posts) | set(gets):
      if posts.get(sem, 0) != gets.get(sem, 0):
        raise AssertionError(f"{ctx}: semaphore {sem} imbalanced (posts={posts.get(sem, 0)}, gets={gets.get(sem, 0)})")
    if dvalid_a != rel_a:
      raise ValueError(f"{ctx}: SrcReg.A dvalid/release imbalanced (loads={dvalid_a}, releases={rel_a}; check keep_a=)")
    if dvalid_b != rel_b:
      raise ValueError(f"{ctx}: SrcReg.B dvalid/release imbalanced (loads={dvalid_b}, releases={rel_b}; check keep_b=)")

    bufs_here = {b for b, _, _ in cb_cnt}
    for bname in sorted(bufs_here):
      prod = lay.cb_prod_role.get(bname)
      res = cb_cnt.get((bname, prod, "reserve"), 0) if prod else 0
      psh = cb_cnt.get((bname, prod, "push"), 0) if prod else 0
      if res != psh:
        raise AssertionError(f"{ctx}: CB {bname} producer {prod} imbalanced (reserve={res}, push={psh})")
      cons_roles = lay.cb_cons_roles.get(bname, ())
      if len(cons_roles) > 1:
        for cr in cons_roles:
          w = cb_cnt.get((bname, cr, "wait"), 0)
          p = cb_cnt.get((bname, cr, "pop"), 0)
          if w != p or p != psh:
            raise AssertionError(f"{ctx}: multi-consumer CB {bname} consumer {cr} imbalanced (push={psh}, wait={w}, pop={p})")
      else:
        tot_w = sum(v for (bn, _, kind), v in cb_cnt.items() if bn == bname and kind == "wait")
        tot_p = sum(v for (bn, _, kind), v in cb_cnt.items() if bn == bname and kind == "pop")
        if tot_w != tot_p or tot_p != psh:
          raise AssertionError(f"{ctx}: CB {bname} imbalanced (push={psh}, wait={tot_w}, pop={tot_p})")

    n_cf = len(cf_nodes["brisc"])
    for idx in range(n_cf):
      node0 = cf_nodes["brisc"][idx]
      if isinstance(node0, ir.Loop):
        check_block({r: cf_nodes[r][idx].body for r in ir.ROLES}, f"{ctx}/loop({node0.iv})")
      else:
        check_block({r: cf_nodes[r][idx].then_body for r in ir.ROLES}, f"{ctx}/if({node0.cond}).then")
        check_block({r: cf_nodes[r][idx].else_body for r in ir.ROLES}, f"{ctx}/if({node0.cond}).else")

  check_block(raw, "kernel")

def verify_split(sp: SplitProgram) -> None:
  posts: dict[int, int] = {}
  gets: dict[int, int] = {}
  mcast_flags: set[str] = set()
  waited_flags: set[str] = set()
  def walk(ops: list, role: ir.Role):
    for op in ops:
      if isinstance(op, ir.SemOp):
        if op.kind == "post": posts[op.sem] = posts.get(op.sem, 0) + 1
        elif op.kind == "get": gets[op.sem] = gets.get(op.sem, 0) + 1
      elif isinstance(op, (ir.DmaRd, ir.DmaWr)) and isinstance(op.tid, int):
        if not isinstance(op.tid, ir.BatchTid) and not 4 <= op.tid <= 15:
          raise ValueError(f"async dma tid={op.tid} must be in 4..15 (0..3 reserved)")
      elif isinstance(op, ir.Wait):
        if role in ("brisc", "ncrisc"): waited_flags.add(op.flag.name)
      elif isinstance(op, ir.DmaPut):
        if not op.l1_dst.grid:
          raise ValueError(f"dma_put target {op.l1_dst} must have grid=True")
        if op.flag is not None:
          if not op.flag.grid:
            raise ValueError(f"dma_put flag {op.flag} must have grid=True")
          if isinstance(op.idx, int) and not 0 <= op.idx < op.flag.count:
            raise ValueError("dma_put flag index is out of range")
        for buf, off in ((op.l1_src, op.off), (op.l1_dst, op.off if op.dst_off is None else op.dst_off)):
          if isinstance(off, int) and isinstance(op.nbytes, int) and not 0 <= off <= buf.nbytes - op.nbytes:
            raise ValueError(f"dma_put exceeds {buf.name}")
      elif isinstance(op, ir.SyncAdd):
        if op.device is not None and op.remote is None:
          raise ValueError("sync_add with device= requires remote=(x, y)")
        if op.device is not None and not op.flag.grid:
          raise ValueError(f"sync_add flag {op.flag} with device= must have grid=True")
      elif isinstance(op, ir.DmaMcast):
        if not op.l1_dst.grid or op.flag is not None and not op.flag.grid:
          raise ValueError(f"dma_mcast target {op.l1_dst} and flag {op.flag} must have grid=True")
        if isinstance(op.rect.x0, int) and isinstance(op.rect.x1, int) and op.rect.x0 > op.rect.x1:
          raise ValueError(f"dma_mcast rect x0={op.rect.x0} > x1={op.rect.x1}")
        if isinstance(op.rect.y0, int) and isinstance(op.rect.y1, int) and op.rect.y0 > op.rect.y1:
          raise ValueError(f"dma_mcast rect y0={op.rect.y0} > y1={op.rect.y1}")
        if isinstance(op.nbytes, int) and not 0 < op.nbytes <= fw.NOC_MAX_BURST:
          raise ValueError("dma_mcast requires a nonempty payload within one NoC burst")
        if op.flag is not None and isinstance(op.idx, int) and not 0 <= op.idx < op.flag.count:
          raise ValueError("dma_mcast arrival flag index is out of range")
        for buf, off in ((op.l1_src, op.off), (op.l1_dst, op.off if op.dst_off is None else op.dst_off)):
          if isinstance(off, int) and isinstance(op.nbytes, int) and not 0 <= off <= buf.nbytes - op.nbytes:
            raise ValueError(f"dma_mcast exceeds {buf.name}")
        if op.device is None and op.flag is not None:
          mcast_flags.add(op.flag.name)
      elif isinstance(op, ir.Loop): walk(op.body, role)
      elif isinstance(op, ir.If): walk(op.then_body, role); walk(op.else_body, role)
  for r in ir.ROLES: walk(sp.streams[r], r)
  for sem in set(posts) | set(gets):
    if posts.get(sem, 0) != gets.get(sem, 0):
      raise AssertionError(f"semaphore {sem} imbalanced: posts={posts.get(sem, 0)} gets={gets.get(sem, 0)}")
  if undrained := mcast_flags - waited_flags:
    raise ValueError(f"dma_mcast flag(s) {sorted(undrained)} have no wait on BRISC/NCRISC (late arrivals corrupt next kernel)")

def dump_split(sp: SplitProgram) -> str:
  parts = [f"=== {sp.kernel.name} (L1 end={sp.layout.l1_end:#x}) ==="]
  for r in ir.ROLES:
    if not sp.streams[r]: continue
    parts.append(f"--- {r.upper()} ---")
    parts.append(ir.format_ops(sp.streams[r], 2))
  return "\n".join(parts)
