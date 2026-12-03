"""Pass 1 & 2: L1/Dst layout allocation (with Dst liveness reuse), 1 -> 5 core projection, scalar DCE, and mechanical sync derivation."""
from __future__ import annotations
from dataclasses import dataclass, field
from .. import fw
from ..dtype import dtypes
from . import ir

FPU_OPS = (ir.Zero, ir.Matmul, ir.MatmulTile, ir.FpuElw, ir.Move)
SFPU_OPS = (ir.VImm, ir.VUnary, ir.VBin, ir.VMad, ir.VSel, ir.VReduce, ir.VTileReduce, ir.VColMask,
            ir.VColInsert, ir.VColBcast, ir.VBcast, ir.VRelativeShift)
SCALAR_DEFS = (ir.SImm, ir.SMov, ir.SArg, ir.SCore, ir.SBin, ir.SLd)

ETH_STAGE_BYTES = 80   # one role's cross-device staging: 64B EthHdr + 16B INCR_GET/TX_DONE return word

@dataclass
class Layout:
  l1_addr: dict[str, int] = field(default_factory=dict)
  cb_addr: dict[str, int] = field(default_factory=dict)   # (1 + n_cons)*16B per CB: prod at +0, cons[i] at +16*(1+i)
  cb_prod_role: dict[str, ir.Role] = field(default_factory=dict)
  cb_cons_roles: dict[str, tuple[ir.Role, ...]] = field(default_factory=dict)
  sf_addr: dict[str, int] = field(default_factory=dict)
  dst_base: dict[str, int] = field(default_factory=dict)
  dst_reads: dict[str, int] = field(default_factory=dict) # total reads across kernel (1<<30 = loop/branch-external)
  double_dst: bool = False
  uses_remote_device: bool = False
  mcast_stage: int = fw.CTRL_BASE                    # 16B-aligned staging word for ordered VC4 flag mcasts
  eth_stage: int = fw.CTRL_BASE                      # 2 x ETH_STAGE_BYTES (one per NIU/role: 64B EthHdr + 16B return) when uses_remote_device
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
  if isinstance(op, (ir.Loop, ir.DstScope, ir.Raw)): return (op.body,)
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
      elif isinstance(op, ir.DstScope):
        scan(op.body, branch_start)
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

  lay.double_dst = _has_double_scope(k.body) and dmax <= 32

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

  # Place hot control words (mcast stage, optional eth stage, CBs, SFlags) first so they sit in one 4 KiB GP_L1 window (1-insn lw/sw)
  lay.mcast_stage = alloc_next(16 * 8, 16, "mcast_stage")   # noc.MCAST_STAGES words, 16 B apart
  lay.uses_remote_device = _has_remote_device(k.body if ops is None else ops)
  if lay.uses_remote_device:
    lay.eth_stage = alloc_next(2 * ETH_STAGE_BYTES, 16, "eth_stage")  # BRISC (NoC0) and NCRISC (NoC1) each get one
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

def _has_double_scope(ops: list) -> bool:
  for op in ops:
    if isinstance(op, ir.DstScope) and op.mode is ir.DstMode.DOUBLE: return True
    if isinstance(op, ir.Loop) and _has_double_scope(op.body): return True
    if isinstance(op, ir.If) and (_has_double_scope(op.then_body) or _has_double_scope(op.else_body)): return True
  return False

def _has_remote_device(ops: list) -> bool:
  for op in ops:
    if isinstance(op, (ir.DmaPut, ir.DmaMcast, ir.SyncAdd)) and op.device is not None: return True
    if isinstance(op, (ir.Loop, ir.DstScope, ir.Raw)) and _has_remote_device(op.body): return True
    if isinstance(op, ir.If) and (_has_remote_device(op.then_body) or _has_remote_device(op.else_body)): return True
  return False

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
      elif isinstance(op, (ir.Loop, ir.DstScope)): scan(op.body)
      elif isinstance(op, ir.If): scan(op.then_body); scan(op.else_body)
  scan(ops)

  def rewrite(seq: list) -> list:   # `core` blocks (ir.Raw) are left exactly as written
    out = []
    for op in seq:
      if isinstance(op, ir.Loop): out.append(ir.Loop(op.iv, op.start, op.end, op.step, rewrite(op.body)))
      elif isinstance(op, ir.If): out.append(ir.If(op.cond, rewrite(op.then_body), rewrite(op.else_body)))
      elif isinstance(op, ir.DstScope): out.append(ir.DstScope(op.mode, rewrite(op.body)))
      elif isinstance(op, ir.Zero) and op.dst.name in sfpu_first: out.append(ir.VImm(op.dst, 0.0, op.n, op.dst.fmt))
      elif isinstance(op, ir.Load) and isinstance(op.dst, ir.DstBuf) and op.fmt not in (dtypes.fp32, dtypes.i32, dtypes.u32):
        if op.n % 2 != 0 or op.n > 8: raise ValueError(f"bf16/bfp Load->Dst requires even n <= 8 (8x16 faces), got {op.n}")
        out.append(ir.Load(ir.SrcReg.A, op.l1, op.off, op.fmt, op.n // 2, op.xpose, op.stride))
        out.append(ir.Move(op.dst, ir.SrcReg.A, op.n))
      else: out.append(op)
    return out
  return rewrite(ops)

def _dst_reads(op) -> list[ir.DstBuf]:
  if isinstance(op, ir.VUnary): return [op.src]
  if isinstance(op, ir.VBin): return [op.a] + ([op.b] if isinstance(op.b, ir.DstBuf) else [])
  if isinstance(op, ir.VMad): return [op.a, op.b, op.c]
  if isinstance(op, ir.VSel): return [x for x in (op.lhs, op.rhs, op.t, op.f) if isinstance(x, ir.DstBuf)]
  if isinstance(op, (ir.VReduce, ir.VTileReduce, ir.VColBcast, ir.VBcast)): return [op.src]
  if isinstance(op, ir.VRelativeShift): return [op.dst, op.previous]
  if isinstance(op, ir.VColInsert): return [op.dst, op.src]
  if isinstance(op, ir.VColMask): return [op.dst]
  if isinstance(op, ir.Store): return [op.src]
  if isinstance(op, ir.Move) and isinstance(op.src, ir.DstBuf): return [op.src]
  return []

def _dst_writes(op) -> list[ir.DstBuf]:
  if isinstance(op, (ir.Zero, ir.Matmul, ir.MatmulTile, ir.FpuElw) + SFPU_OPS): return [op.dst]
  if isinstance(op, (ir.Load, ir.Move)) and isinstance(op.dst, ir.DstBuf): return [op.dst]
  return []

def _op_role(op) -> ir.Role | None:
  if isinstance(op, (ir.DmaRd, ir.DmaWait)): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.DmaWr): return "ncrisc" if op.noc == 1 else "brisc"
  if isinstance(op, (ir.DmaMcast, ir.DmaPut)): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.SyncSet): return op.role
  if isinstance(op, ir.SyncAdd): return "ncrisc" if op.remote is not None and op.noc == 1 else "brisc"
  if isinstance(op, (ir.SSt, ir.L1Copy, ir.L1Zero)): return op.role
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
      elif isinstance(op, ir.DstScope):
        sub_r, c = walk(op.body)
        if c: changed = True
        active.update(sub_r)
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
  if isinstance(op, ir.DmaWait):
    role: ir.Role = "brisc" if op.noc == 0 else "ncrisc"
    w = {role} if any(b.name == buf_name for b in op.bufs) else set()
    r = {role} if any(b.name == buf_name for b in op.rd_bufs) else set()
    return w, r
  if isinstance(op, ir.SSt): return ({op.role}, set()) if op.buf.name == buf_name else (set(), set())
  if isinstance(op, ir.L1Copy):
    w = {op.role} if op.dst.name == buf_name else set()
    r = {op.role} if op.src.name == buf_name else set()
    return w, r
  if isinstance(op, ir.L1Zero): return ({op.role}, set()) if op.dst.name == buf_name else (set(), set())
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
  if isinstance(op, (ir.Loop, ir.DstScope)):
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
        if isinstance(op, (ir.Loop, ir.If, ir.DstScope)) and w and (r - w):
          if isinstance(op, ir.Loop):
            op = ir.Loop(op.iv, op.start, op.end, op.step, rewrite_seq(op.body, True))
          elif isinstance(op, ir.If):
            op = ir.If(op.cond, rewrite_seq(op.then_body, in_loop), rewrite_seq(op.else_body, in_loop))
          else:
            op = ir.DstScope(op.mode, rewrite_seq(op.body, in_loop))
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
      if isinstance(o, (ir.SyncSet, ir.SSt, ir.L1Copy, ir.L1Zero, ir.CbOp, ir.Wait, ir.SemOp, ir.StallOp, ir.BankOp)): continue   # any core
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

def split_kernel(k: ir.Kernel) -> SplitProgram:
  _check_raw(k.body)
  ops = _lower_ops(k.body)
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
      elif isinstance(op, ir.DstScope):
        sub = project(op.body)
        for r in ir.ROLES: out[r].extend(sub[r])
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
  pruned = {r: _flatten_raw(_prune_role(raw[r])) for r in ir.ROLES}
  sp = SplitProgram(k, lay, pruned)
  verify_split(sp)
  return sp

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
    if isinstance(op, (ir.Matmul, ir.MatmulTile, ir.FpuElw)):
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
        if not 4 <= op.tid <= 15:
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
        if not op.l1_dst.grid or not op.flag.grid:
          raise ValueError(f"dma_mcast target {op.l1_dst} and flag {op.flag} must have grid=True")
        if isinstance(op.rect.x0, int) and isinstance(op.rect.x1, int) and op.rect.x0 > op.rect.x1:
          raise ValueError(f"dma_mcast rect x0={op.rect.x0} > x1={op.rect.x1}")
        if isinstance(op.rect.y0, int) and isinstance(op.rect.y1, int) and op.rect.y0 > op.rect.y1:
          raise ValueError(f"dma_mcast rect y0={op.rect.y0} > y1={op.rect.y1}")
        if isinstance(op.nbytes, int) and not 0 < op.nbytes <= fw.NOC_MAX_BURST:
          raise ValueError("dma_mcast requires a nonempty payload within one NoC burst")
        if isinstance(op.idx, int) and not 0 <= op.idx < op.flag.count:
          raise ValueError("dma_mcast arrival flag index is out of range")
        for buf, off in ((op.l1_src, op.off), (op.l1_dst, op.off if op.dst_off is None else op.dst_off)):
          if isinstance(off, int) and isinstance(op.nbytes, int) and not 0 <= off <= buf.nbytes - op.nbytes:
            raise ValueError(f"dma_mcast exceeds {buf.name}")
        if op.device is None:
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
  parts = [f"=== {sp.kernel.name} (L1 end={sp.layout.l1_end:#x}, double_dst={sp.layout.double_dst}) ==="]
  for r in ir.ROLES:
    if not sp.streams[r]: continue
    parts.append(f"--- {r.upper()} ---")
    parts.append(ir.format_ops(sp.streams[r], 2))
  return "\n".join(parts)
