"""Pass 1 & 2: L1/Dst layout allocation, 1 -> 5 core projection, scalar DCE, and mechanical sync derivation."""
from __future__ import annotations
from dataclasses import dataclass, field
import fw
from . import ir

FPU_OPS = (ir.Zero, ir.Matmul, ir.FpuElw, ir.Move)
SFPU_OPS = (ir.VImm, ir.VUnary, ir.VBin, ir.VMad, ir.VSel, ir.VReduce, ir.VBcast)
SCALAR_DEFS = (ir.SImm, ir.SArg, ir.SCore, ir.SBin, ir.SLd)

@dataclass
class Layout:
  l1_addr: dict[str, int] = field(default_factory=dict)
  cb_addr: dict[str, int] = field(default_factory=dict)   # 32B per CB: [prod, cons] at +0, +16
  sf_addr: dict[str, int] = field(default_factory=dict)
  dst_base: dict[str, int] = field(default_factory=dict)
  double_dst: bool = False
  mcast_stage: int = fw.CODE_CACHE_END                    # 16B-aligned staging word for ordered VC4 flag mcasts
  ctrl_end: int = fw.CODE_CACHE_END                       # hot L1 control region [CODE_CACHE_END..ctrl_end)
  l1_end: int = fw.CODE_CACHE_END

@dataclass
class SplitProgram:
  kernel: ir.Kernel
  layout: Layout
  streams: dict[ir.Role, list]

def _align(x: int, a: int) -> int: return (x + a - 1) & ~(a - 1)

def alloc_layout(k: ir.Kernel) -> Layout:
  """Assign deterministic L1 addresses (64B-aligned from CODE_CACHE_END) and Dst face bases."""
  lay = Layout()
  used: list[tuple[int, int, str]] = []
  def reserve(addr: int, size: int, name: str):
    end = addr + size
    if addr < fw.CODE_CACHE_END or end > fw.L1_SIZE:
      raise MemoryError(f"{name} [{addr:#x}..{end:#x}) outside worker L1 [{fw.CODE_CACHE_END:#x}..{fw.L1_SIZE:#x})")
    for a, b, prev in used:
      if addr < b and a < end: raise MemoryError(f"L1 overlap between {name} [{addr:#x}..{end:#x}) and {prev} [{a:#x}..{b:#x})")
    used.append((addr, end, name))

  cursor = fw.CODE_CACHE_END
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
  lay.mcast_stage = alloc_next(16, 16, "mcast_stage")
  for b in k.l1_bufs:
    lay.cb_addr[b.name] = alloc_next(32, 16, f"cb:{b.name}")
  for f in k.sflags:
    if f.at is None: lay.sf_addr[f.name] = alloc_next(f.count * 16, 16, f"sf:{f.name}")
  lay.ctrl_end = _align(cursor, 64)
  for b in k.l1_bufs:
    if b.at is None: lay.l1_addr[b.name] = alloc_next(_align(b.nbytes, 64) * b.depth, 64, f"l1:{b.name}")
  lay.l1_end = cursor

  # Dst allocation (64 x 8x16 f32 faces total; <=32 per half when double-buffered)
  dcur, dmax = 0, 0
  for d in k.dst_bufs:
    base = dcur if d.base is None else d.base
    end = base + d.faces
    if end > 64: raise ValueError(f"Dst buffer {d.name} [{base}..{end}) exceeds 64-face FP32 Dst")
    lay.dst_base[d.name] = base
    dcur, dmax = max(dcur, end), max(dmax, end)
  lay.double_dst = _has_double_scope(k.body) and dmax <= 32
  return lay

def _has_double_scope(ops: list) -> bool:
  for op in ops:
    if isinstance(op, ir.DstScope) and op.mode == "double": return True
    if isinstance(op, ir.Loop) and _has_double_scope(op.body): return True
    if isinstance(op, ir.If) and (_has_double_scope(op.then_body) or _has_double_scope(op.else_body)): return True
  return False

def _lower_ops(ops: list) -> list:
  """Expand bf16/bfp8 Load->Dst into SrcA+Move, and upgrade Zero->SFPU to VImm(0.0) (Dst.md:52)."""
  # Find DstBufs whose first use after Zero is SFPU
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
      elif isinstance(op, ir.Load) and isinstance(op.dst, ir.DstBuf) and op.fmt not in ("fp32", "i32", "u32"):
        out.append(ir.Load("srca", op.l1, op.off, op.fmt, op.n, op.xpose, op.stride))
        out.append(ir.Move(op.dst, "srca", op.n))
      else: out.append(op)
    return out
  return rewrite(ops)

def _dst_reads(op) -> list[ir.DstBuf]:
  if isinstance(op, ir.VUnary): return [op.src]
  if isinstance(op, ir.VBin): return [op.a] + ([op.b] if isinstance(op.b, ir.DstBuf) else [])
  if isinstance(op, ir.VMad): return [op.a, op.b, op.c]
  if isinstance(op, ir.VSel): return [x for x in (op.lhs, op.rhs, op.t, op.f) if isinstance(x, ir.DstBuf)]
  if isinstance(op, (ir.VReduce, ir.VBcast)): return [op.src]
  if isinstance(op, ir.Store): return [op.src]
  if isinstance(op, ir.Move) and isinstance(op.src, ir.DstBuf): return [op.src]
  return []

def _dst_writes(op) -> list[ir.DstBuf]:
  if isinstance(op, (ir.Zero, ir.Matmul, ir.FpuElw, ir.VImm, ir.VUnary, ir.VBin, ir.VMad, ir.VSel, ir.VReduce, ir.VBcast)): return [op.dst]
  if isinstance(op, (ir.Load, ir.Move)) and isinstance(op.dst, ir.DstBuf): return [op.dst]
  return []

def _op_role(op) -> ir.Role | None:
  if isinstance(op, ir.DmaRd): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.DmaWr): return "ncrisc" if op.noc == 1 else "brisc"
  if isinstance(op, ir.DmaMcast): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, ir.SyncSet): return "brisc"
  if isinstance(op, ir.SyncAdd): return "ncrisc" if op.remote is not None else "brisc"
  if isinstance(op, ir.SSt): return "brisc"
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

def split_kernel(k: ir.Kernel) -> SplitProgram:
  """Project 1 sequential BHTPU stream onto 5 core streams with mechanical sync and scalar DCE."""
  lay = alloc_layout(k)
  ops = _lower_ops(k.body)

  # Track cross-core resource ownership during projection to synthesize sync mechanically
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
        sub = project(op.body)
        for r in ir.ROLES: out[r].append(ir.Loop(op.iv, op.start, op.end, op.step, sub[r]))
      elif isinstance(op, ir.If):
        t_sub, e_sub = project(op.then_body), project(op.else_body)
        for r in ir.ROLES: out[r].append(ir.If(op.cond, t_sub[r], e_sub[r]))
      elif isinstance(op, ir.DstScope):
        sub = project(op.body)
        for r in ir.ROLES: out[r].extend(sub[r])
      elif isinstance(op, ir.Wait):
        for r in ir.ROLES: out[r].append(op)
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
  # 1. DMA / L1 window credits (local non-grid buffers only; grid buffers sync via explicit SFlags)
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

  # 2. TRISC0 Loads (L1 -> SrcA/SrcB/Dst)
  if isinstance(op, ir.Load):
    has_cb = (not op.l1.grid) and (w := l1_pending.pop(op.l1.name, None)) is not None and w != "trisc0"
    if has_cb:
      out[w].append(ir.CbOp("push", op.l1))
      out["trisc0"].append(ir.CbOp("wait", op.l1))
    if op.dst == "srca":
      out["trisc0"].extend([ir.StallOp("unpack", "srca_clr"), op])
    elif op.dst == "srcb":
      out["trisc0"].extend([ir.StallOp("unpack", "srcb_clr"), op])
    else:
      # Direct unpack to Dst shares write port with TRISC1 FPU (Dst.md:122)
      if dst_dirty_t1[0]:
        out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("post", 0)])
        out["trisc0"].extend([ir.SemOp("wait_zero", 0, "unpack|sync"), ir.SemOp("get", 0)])
        dst_dirty_t1[0] = False
      out["trisc0"].append(op)
      dst_pending_t0[0] = True
    if has_cb: out["trisc0"].extend([ir.StallOp("sync", "unpack0|unpack1"), ir.BankOp("drain"), ir.CbOp("pop", op.l1)])
    return

  # 3. TRISC1 FPU / SFPU ops
  if role == "trisc1":
    if not dst_dirty_t1[0]:
      # Wait for TRISC2 to finish packing previous Dst half before writing Dst again (sem1 max=1)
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
    if isinstance(op, (ir.Matmul, ir.FpuElw)):
      out["trisc1"].append(ir.StallOp("math", "srca_vld|srcb_vld"))
      out["trisc1"].append(op)
      if not op.keep_a: out["trisc1"].append(ir.BankOp("rel_a"))
      if not op.keep_b: out["trisc1"].append(ir.BankOp("rel_b"))
    elif isinstance(op, ir.Move) and op.src in ("srca", "srcb"):
      w = "srca_vld" if op.src == "srca" else "srcb_vld"
      out["trisc1"].extend([ir.StallOp("math", w), op, ir.BankOp("rel_a" if op.src == "srca" else "rel_b")])
    else:
      out["trisc1"].append(op)
    dst_dirty_t1[0] = True
    return

  # 4. TRISC2 Store (Dst -> L1; consecutive Stores with acc=True stay owned by TRISC2 until DmaWr)
  if isinstance(op, ir.Store):
    if dst_dirty_t1[0]:
      out["trisc1"].extend([ir.StallOp("sync", "math|sfpu"), ir.SemOp("post", 1)])
      dst_dirty_t1[0] = False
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
  """Drop empty control blocks, trailing Waits with no consumer, and dead scalar defs (backward slice)."""
  def drop_empty(ops: list) -> list:
    out = []
    for op in ops:
      if isinstance(op, ir.Loop):
        body = drop_empty(op.body)
        if _has_real_work(body): out.append(ir.Loop(op.iv, op.start, op.end, op.step, body))
      elif isinstance(op, ir.If):
        t, e = drop_empty(op.then_body), drop_empty(op.else_body)
        if _has_real_work(t) or _has_real_work(e): out.append(ir.If(op.cond, t, e))
      else: out.append(op)
    # Trim Wait ops that have no subsequent non-scalar consumer in this block
    while out and isinstance(out[-1], ir.Wait): out.pop()
    return out

  cleaned = drop_empty(seq)
  if not _has_real_work(cleaned): return []

  # Backward liveness over structured tree for scalar DCE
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
