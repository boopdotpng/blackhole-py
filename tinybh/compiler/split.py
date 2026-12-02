"""Pass 1 & 2: L1/Dst layout allocation (with Dst liveness reuse), 1 -> 5 core projection, scalar DCE, and mechanical sync derivation."""
from __future__ import annotations
from dataclasses import dataclass, field
from .. import fw
from ..dtype import dtypes
from . import ir

FPU_OPS = (ir.Zero, ir.Matmul, ir.MatmulTile, ir.FpuElw, ir.Move)
SFPU_OPS = (ir.VImm, ir.VUnary, ir.VBin, ir.VMad, ir.VSel, ir.VReduce, ir.VTileReduce, ir.VColMask, ir.VBcast)
SCALAR_DEFS = (ir.SImm, ir.SArg, ir.SCore, ir.SBin, ir.SLd)

@dataclass
class Layout:
  l1_addr: dict[str, int] = field(default_factory=dict)
  cb_addr: dict[str, int] = field(default_factory=dict)   # 32B per CB: [prod, cons] at +0, +16
  sf_addr: dict[str, int] = field(default_factory=dict)
  dst_base: dict[str, int] = field(default_factory=dict)
  dst_reads: dict[str, int] = field(default_factory=dict) # total reads across kernel (1<<30 = loop/branch-external)
  double_dst: bool = False
  mcast_stage: int = fw.CTRL_BASE                    # 16B-aligned staging word for ordered VC4 flag mcasts
  ctrl_end: int = fw.CTRL_BASE                       # hot L1 control region [CTRL_BASE..ctrl_end)
  l1_end: int = fw.CTRL_BASE

  @property
  def ctrl_bytes(self) -> int: return self.ctrl_end - fw.CTRL_BASE

@dataclass
class SplitProgram:
  kernel: ir.Kernel
  layout: Layout
  streams: dict[ir.Role, list]

def _align(x: int, a: int) -> int: return (x + a - 1) & ~(a - 1)

def _alloc_dst(k: ir.Kernel, ops: list, lay: Layout) -> None:
  """Liveness-based Dst register allocator (64 x 8x16 FP32 faces; respects explicit base= pins)."""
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
      else:
        for d in _dst_reads(op): touch(d, p, True, branch_start)
        for d in _dst_writes(op): touch(d, p, False, branch_start)

  scan(ops, None)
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

def alloc_layout(k: ir.Kernel, ops: list | None = None) -> Layout:
  """Assign deterministic L1 addresses (64B-aligned from CTRL_BASE) and liveness-packed Dst face bases."""
  lay = Layout()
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

  # Place hot control words (mcast stage, CBs, SFlags) first so they sit in one 4 KiB GP_L1 window (1-insn lw/sw)
  lay.mcast_stage = alloc_next(16 * 8, 16, "mcast_stage")   # noc.MCAST_STAGES words, 16 B apart
  for b in k.l1_bufs:
    lay.cb_addr[b.name] = alloc_next(32, 16, f"cb:{b.name}")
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

def _lower_ops(ops: list) -> list:
  """Expand bf16/bfp8 Load->Dst into SrcA+Move, and upgrade Zero->SFPU to VImm(0.0) (Dst.md:52)."""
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

  def rewrite(seq: list) -> list:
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
  if isinstance(op, (ir.VReduce, ir.VTileReduce, ir.VBcast)): return [op.src]
  if isinstance(op, ir.VColMask): return [op.dst]
  if isinstance(op, ir.Store): return [op.src]
  if isinstance(op, ir.Move) and isinstance(op.src, ir.DstBuf): return [op.src]
  return []

def _dst_writes(op) -> list[ir.DstBuf]:
  if isinstance(op, (ir.Zero, ir.Matmul, ir.MatmulTile, ir.FpuElw, ir.VImm, ir.VUnary, ir.VBin, ir.VMad, ir.VSel, ir.VReduce, ir.VTileReduce, ir.VColMask, ir.VBcast)): return [op.dst]
  if isinstance(op, (ir.Load, ir.Move)) and isinstance(op.dst, ir.DstBuf): return [op.dst]
  return []

def _op_role(op) -> ir.Role | None:
  if isinstance(op, (ir.DmaRd, ir.DmaWait)): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.DmaWr): return "ncrisc" if op.noc == 1 else "brisc"
  if isinstance(op, ir.DmaMcast): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.SyncSet): return op.role
  if isinstance(op, ir.SyncAdd): return "ncrisc" if op.remote is not None and op.noc == 1 else "brisc"
  if isinstance(op, ir.SSt): return op.role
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

def _contains_store(ops: list) -> bool:
  for op in ops:
    if isinstance(op, ir.Store): return True
    if isinstance(op, (ir.Loop, ir.DstScope)) and _contains_store(op.body): return True
    if isinstance(op, ir.If) and (_contains_store(op.then_body) or _contains_store(op.else_body)): return True
  return False

def _contains_load_dst(ops: list) -> bool:
  for op in ops:
    if isinstance(op, ir.Load) and isinstance(op.dst, ir.DstBuf): return True
    if isinstance(op, (ir.Loop, ir.DstScope)) and _contains_load_dst(op.body): return True
    if isinstance(op, ir.If) and (_contains_load_dst(op.then_body) or _contains_load_dst(op.else_body)): return True
  return False

def split_kernel(k: ir.Kernel) -> SplitProgram:
  """Project 1 sequential stream onto 5 core streams with mechanical sync and scalar DCE."""
  ops = _lower_ops(k.body)
  lay = alloc_layout(k, ops)

  l1_pending: dict[str, ir.Role] = {}      # non-grid L1Buf awaiting CbOp("push") on writer role
  trisc1_unit: list[str | None] = [None]   # "fpu" | "sfpu"
  dst_dirty_t1: list[bool] = [False]       # TRISC1 wrote Dst since last TRISC2 handoff
  dst_pending_t0: list[bool] = [False]     # TRISC0 wrote Dst since last TRISC1 wait

  def project(seq: list) -> dict[ir.Role, list]:
    out: dict[ir.Role, list] = {r: [] for r in ir.ROLES}
    for op in seq:
      if isinstance(op, SCALAR_DEFS):
        for r in ir.ROLES: out[r].append(op)
      elif isinstance(op, ir.Loop):
        # If a loop contains Store, iterations > 0 start after TRISC2 received sem 1 (dst_dirty_t1=False),
        # so force wait_max(1) on entry to prevent iteration i+1 from overwriting Dst while TRISC2 packs iter i.
        if _contains_store(op.body):
          if dst_dirty_t1[0] and _contains_load_dst(op.body):
            out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("post", 0)])
            out["trisc0"].extend([ir.SemOp("wait_zero", 0, "unpack|sync"), ir.SemOp("get", 0)])
          dst_dirty_t1[0] = False
        trisc1_unit[0] = None
        sub = project(op.body)
        trisc1_unit[0] = None
        for r in ir.ROLES: out[r].append(ir.Loop(op.iv, op.start, op.end, op.step, sub[r]))
      elif isinstance(op, ir.If):
        u_in = trisc1_unit[0]
        t_sub = project(op.then_body)
        trisc1_unit[0] = u_in
        e_sub = project(op.else_body)
        trisc1_unit[0] = None
        for r in ir.ROLES: out[r].append(ir.If(op.cond, t_sub[r], e_sub[r]))
      elif isinstance(op, ir.DstScope):
        sub = project(op.body)
        for r in ir.ROLES: out[r].extend(sub[r])
      elif isinstance(op, ir.Wait):
        for r in ir.ROLES if op.role is None else (op.role,): out[r].append(op)
      else:
        role = _op_role(op)
        assert role is not None, f"unhandled op {op}"
        _emit_with_sync(op, role, out, l1_pending, trisc1_unit, dst_dirty_t1, dst_pending_t0)
    return out

  raw = project(ops)
  pruned = {r: _prune_role(raw[r]) for r in ir.ROLES}
  sp = SplitProgram(k, lay, pruned)
  verify_split(sp)
  return sp

def _emit_with_sync(op, role: ir.Role, out: dict[ir.Role, list], l1_pending: dict[str, ir.Role],
                    t1_unit: list, dst_dirty_t1: list, dst_pending_t0: list):
  if isinstance(op, ir.DmaRd):
    if op.l1.grid:
      out[role].append(op)
    else:
      if l1_pending.get(op.l1.name) != role: out[role].append(ir.CbOp("reserve", op.l1))
      out[role].append(op)
      l1_pending[op.l1.name] = role
    return
  if isinstance(op, ir.DmaWr):
    if not op.l1.grid and (w := l1_pending.pop(op.l1.name, None)) is not None and w != role:
      if w == "trisc2": out[w].append(ir.BankOp("drain"))
      out[w].append(ir.CbOp("push", op.l1))
      out[role].extend([ir.CbOp("wait", op.l1), op, ir.CbOp("pop", op.l1)])
    else:
      out[role].append(op)
    return

  if isinstance(op, ir.Load):
    has_cb = (not op.l1.grid) and (w := l1_pending.pop(op.l1.name, None)) is not None and w != "trisc0"
    if has_cb:
      if w == "trisc2": out[w].append(ir.BankOp("drain"))
      out[w].append(ir.CbOp("push", op.l1))
      out["trisc0"].append(ir.CbOp("wait", op.l1))
    if op.dst is ir.SrcReg.A:
      out["trisc0"].extend([ir.StallOp("unpack", "srca_clr"), op])
    elif op.dst is ir.SrcReg.B:
      out["trisc0"].extend([ir.StallOp("unpack", "srcb_clr"), op])
    else:
      if dst_dirty_t1[0]:
        out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("post", 0)])
        out["trisc0"].extend([ir.SemOp("wait_zero", 0, "unpack|sync"), ir.SemOp("get", 0)])
        dst_dirty_t1[0] = False
      elif not dst_pending_t0[0]:
        # Gate TRISC0 behind TRISC1 waiting for any in-flight TRISC2 pack (sem 1) to complete before unpacking into Dst.
        out["trisc1"].extend([ir.SemOp("wait_max", 1, "math|sfpu|sync"), ir.SemOp("post", 0)])
        out["trisc0"].extend([ir.SemOp("wait_zero", 0, "unpack|sync"), ir.SemOp("get", 0)])
      out["trisc0"].append(op)
      dst_pending_t0[0] = True
    if has_cb: out["trisc0"].extend([ir.StallOp("sync", "unpack0|unpack1"), ir.BankOp("drain"), ir.CbOp("pop", op.l1)])
    return

  if role == "trisc1":
    if not dst_dirty_t1[0]:
      out["trisc1"].append(ir.SemOp("wait_max", 1, "math|sfpu|sync"))
    if dst_pending_t0[0]:
      out["trisc0"].extend([ir.StallOp("sync", "unpack0"), ir.SemOp("post", 2)])
      out["trisc1"].extend([ir.SemOp("wait_zero", 2, "math|sfpu|sync"), ir.SemOp("get", 2)])
      dst_pending_t0[0] = False
    is_sfpu = isinstance(op, SFPU_OPS)
    unit = "sfpu" if is_sfpu else "fpu"
    if t1_unit[0] is not None and t1_unit[0] != unit:
      out["trisc1"].append(ir.StallOp("sfpu", "math") if is_sfpu else ir.StallOp("math", "sfpu"))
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

  if isinstance(op, ir.Store):
    if dst_dirty_t1[0]:
      out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("post", 1)])
      dst_dirty_t1[0] = False
    else:
      out["trisc1"].extend([ir.SemOp("wait_max", 1, "math|sfpu|sync"), ir.SemOp("post", 1)])
    if not op.l1.grid and l1_pending.get(op.l1.name) != "trisc2":
      out["trisc2"].append(ir.CbOp("reserve", op.l1))
    out["trisc2"].extend([
      ir.SemOp("wait_zero", 1, "tdma|pack|sync"),
      op,
      ir.StallOp("sync", "pack0"),
      ir.SemOp("get", 1),
    ])
    if not op.l1.grid: l1_pending[op.l1.name] = "trisc2"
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
  """Drop empty control blocks, trailing local-flag Waits with no consumer, and dead scalar defs (backward slice)."""
  def has_wait(ops: list) -> bool:
    return any(isinstance(op, ir.Wait) or (isinstance(op, ir.Loop) and has_wait(op.body))
               or (isinstance(op, ir.If) and (has_wait(op.then_body) or has_wait(op.else_body))) for op in ops)

  def has_grid_wait(ops: list) -> bool:
    return any((isinstance(op, ir.Wait) and op.flag.grid) or (isinstance(op, ir.Loop) and has_grid_wait(op.body))
               or (isinstance(op, ir.If) and (has_grid_wait(op.then_body) or has_grid_wait(op.else_body))) for op in ops)

  def drop_empty(ops: list, top: bool) -> list:
    # Waits nested in loops/ifs order later work (the next iteration, or code after the block), so they are kept;
    # only waits (or wait-only blocks) trailing the whole role program have no consumer.
    out = []
    for op in ops:
      if isinstance(op, ir.Loop):
        body = drop_empty(op.body, False)
        if _has_real_work(body) or has_wait(body): out.append(ir.Loop(op.iv, op.start, op.end, op.step, body))
      elif isinstance(op, ir.If):
        t, e = drop_empty(op.then_body, False), drop_empty(op.else_body, False)
        if _has_real_work(t) or _has_real_work(e) or has_wait(t) or has_wait(e): out.append(ir.If(op.cond, t, e))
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
        body = mark(op.body)
        needed.update(_scalar_uses(op))
        kept.append(ir.Loop(op.iv, op.start, op.end, op.step, body))
      elif isinstance(op, ir.If):
        e = mark(op.else_body)
        t = mark(op.then_body)
        needed.add(op.cond.id)
        kept.append(ir.If(op.cond, t, e))
      else:
        needed.update(_scalar_uses(op))
        kept.append(op)
    kept.reverse()
    return kept
  return mark(cleaned)

def verify_split(sp: SplitProgram) -> None:
  """Static safety checks: credit/semaphore balance and NoC multicast rules."""
  posts: dict[int, int] = {}
  gets: dict[int, int] = {}
  def walk(ops: list):
    for op in ops:
      if isinstance(op, ir.SemOp):
        if op.kind == "post": posts[op.sem] = posts.get(op.sem, 0) + 1
        elif op.kind == "get": gets[op.sem] = gets.get(op.sem, 0) + 1
      elif isinstance(op, ir.DmaMcast):
        if not op.l1_dst.grid or not op.flag.grid:
          raise ValueError(f"dma_mcast target {op.l1_dst} and flag {op.flag} must have grid=True")
        if isinstance(op.nbytes, int) and not 0 < op.nbytes <= fw.NOC_MAX_BURST:
          raise ValueError("dma_mcast requires a nonempty payload within one NoC burst")
        if isinstance(op.idx, int) and not 0 <= op.idx < op.flag.count:
          raise ValueError("dma_mcast arrival flag index is out of range")
        for buf, off in ((op.l1_src, op.off), (op.l1_dst, op.off if op.dst_off is None else op.dst_off)):
          if isinstance(off, int) and isinstance(op.nbytes, int) and not 0 <= off <= buf.nbytes - op.nbytes:
            raise ValueError(f"dma_mcast exceeds {buf.name}")
      elif isinstance(op, ir.Loop): walk(op.body)
      elif isinstance(op, ir.If): walk(op.then_body); walk(op.else_body)
  for r in ir.ROLES: walk(sp.streams[r])
  for sem in set(posts) | set(gets):
    if posts.get(sem, 0) != gets.get(sem, 0):
      raise AssertionError(f"semaphore {sem} imbalanced: posts={posts.get(sem, 0)} gets={gets.get(sem, 0)}")

def dump_split(sp: SplitProgram) -> str:
  parts = [f"=== {sp.kernel.name} (L1 end={sp.layout.l1_end:#x}, double_dst={sp.layout.double_dst}) ==="]
  for r in ir.ROLES:
    if not sp.streams[r]: continue
    parts.append(f"--- {r.upper()} ---")
    parts.append(ir.format_ops(sp.streams[r], 2))
  return "\n".join(parts)
