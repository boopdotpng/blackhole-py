"""The TT backend: a tiled kernel (the B form: tile.tile's output, or a traced @bh.kernel) -> one program per core of a
Tensix worker -> RV32IM + Tensix images.

  1. One program for the whole worker, built from the graph. Scalars (index math, core ids, loop bounds) become SBin /
     SCore / SArg ops, each placed in the outermost loop its operands allow. LOOP ranges become loops. Every tile STORE
     becomes its pipeline, with its rings made where producer and consumer are known:
       each load   BRISC reserve, DMA DRAM -> L1, push   |  TRISC0 wait, unpack L1 -> Dst (via SrcA for 16-bit), pop
       the math    TRISC1 SFPU ops on Dst
       the store   TRISC2 reserve, pack Dst -> L1 (edge mask on a partial last column tile), push  |  NCRISC wait, DMA, pop
     A condition on the core alone (the last core's tiles) wraps the whole pipeline in an `if` on every core.
  2. That program split per core: each op to its core, the TRISCs' Dst handoff (semaphores 0..2) between them, then
     per core only the scalars and loops it uses.
  3. L1 / Dst allocation (alloc.py) and the emitters (rv, noc, tensix, sfpu).

Tiles are T(8) / T(16) (rows x 16 columns). Not yet: reductions, selects, matmul, DMA pipelining, multicast."""
from __future__ import annotations
import math
from tinygrad.dtype import dtypes as tdt
from tinygrad.uop.ops import AxisType, Ops, UOp
from .. import fw
from ..dtype import DType, dtypes
from . import alloc, mops, noc, rv, sfpu, tensix
from .uir import Arg, BlockDType

FROM_TG: dict = {tdt.bfloat16: dtypes.bf16, tdt.float32: dtypes.fp32, tdt.half: dtypes.fp16, tdt.int32: dtypes.i32, tdt.uint32: dtypes.u32}
_SBIN = {Ops.ADD: "add", Ops.SUB: "sub", Ops.MUL: "mul", Ops.AND: "and", Ops.OR: "or", Ops.XOR: "xor", Ops.SHL: "shl",
         Ops.SHR: "shr", Ops.CMPLT: "lt", Ops.CMPNE: "ne", Ops.CMPEQ: "eq"}
_VBIN = {Ops.ADD: mops.VecBin.ADD, Ops.SUB: mops.VecBin.SUB, Ops.MUL: mops.VecBin.MUL, Ops.MAX: mops.VecBin.MAX}
_LOG2E = 1.4426950408889634
_CORE = {"core_id": "id", "core_x": "x", "core_y": "y"}

def storage(d) -> DType:
  if isinstance(d, BlockDType): return {"bfp8_b": dtypes.bfp8, "bfp4_b": dtypes.bfp4}[d.name]
  return FROM_TG[d]

class Builder:
  """Builds the whole worker's program (one stream, per-core ops tagged by kind) from a tiled kernel."""
  def __init__(self, args: dict[int, Arg]):
    self.args = args
    self.params = {a.slot: mops.Param(a.name, 8 * a.slot, mops.Space.ARG if a.layout is None else mops.Space.HOST if a.host else mops.Space.DRAM,
                                      a.dtype) for a in args.values()}
    self.body: list = []
    self.stack: list[list] = [self.body]
    self.loops: list[tuple[UOp, mops.Loop]] = []   # open LOOP ranges, outermost first
    self.scalars: dict[UOp, tuple[mops.Scalar, int]] = {}
    self.l1_bufs: list[mops.L1Buf] = []
    self.dst_bufs: list[mops.DstBuf] = []
    self.cb_prod: dict[str, mops.Role] = {}
    self.cb_cons: dict[str, tuple[mops.Role, ...]] = {}
    self._n = 0

  # ---- scalars ----
  def _new(self, name: str = "") -> mops.SVal:
    self._n += 1
    return mops.SVal(self._n, name or f"s{self._n}")
  def _level(self, u: UOp) -> int:
    """How deep in the open loops u can be computed: past the innermost loop whose range it uses."""
    deps = set(u.toposort())
    return max((i + 1 for i, (r, _) in enumerate(self.loops) if r in deps), default=0)
  def _emit_at(self, level: int, op):
    if level == len(self.loops): self.stack[-1].append(op)
    else:   # hoisted: just before the loop that opened level + 1
      body, node = self.stack[level], self.loops[level][1]
      body.insert(max(i for i, x in enumerate(body) if x is node), op)
  def _sbin(self, level: int, op: str, a: mops.Scalar, b: mops.Scalar) -> mops.SVal:
    d = self._new()
    self._emit_at(level, mops.SBin(d, op, a, b))
    return d
  def scalar(self, u: UOp) -> mops.Scalar:
    """u (an index / count / condition in core ids, loop ranges, scalar arguments and constants) as a scalar register,
    computed once at the outermost loop level it can be."""
    if u.op is Ops.CONST: return int(u.arg)
    if (hit := self.scalars.get(u)) is not None: return hit[0]
    lv = self._level(u)
    if u.op is Ops.RANGE:
      if (node := next((n for r, n in self.loops if r is u), None)) is None: raise RuntimeError(f"range {u.arg} used outside its loop")
      return node.iv
    if u.op is Ops.SPECIAL:
      d = self._new(u.arg)
      self._emit_at(0, mops.SCore(d, _CORE[u.arg]))
    elif u.op is Ops.PARAM:
      d = self._new(self.args[u.arg.slot].name)
      self._emit_at(0, mops.SArg(d, 8 * u.arg.slot))
    elif u.op is Ops.CAST: d = self.scalar(u.src[0])
    elif u.op in _SBIN: d = self._sbin(lv, _SBIN[u.op], self.scalar(u.src[0]), self.scalar(u.src[1]))
    elif u.op in (Ops.DIV, Ops.MOD):
      a, b = self.scalar(u.src[0]), self.scalar(u.src[1])
      if not isinstance(b, int) or b <= 0: raise NotImplementedError(f"{u.op} by {u.src[1]}")
      if u.src[0].vmin < 0:   # floor division: trunc((a - (b - 1) * (a < 0)) / b)
        a = self._sbin(lv, "sub", a, self._sbin(lv, "mul", self._sbin(lv, "lt", a, 0), b - 1))
        q = self._sbin(lv, "div", a, b)
        d = q if u.op is Ops.DIV else self._sbin(lv, "sub", self.scalar(u.src[0]), self._sbin(lv, "mul", q, b))
      else: d = self._sbin(lv, "div" if u.op is Ops.DIV else "rem", a, b)
    elif u.op is Ops.MAX:   # a + (b - a) * (a < b)
      a, b = self.scalar(u.src[0]), self.scalar(u.src[1])
      d = self._sbin(lv, "add", a, self._sbin(lv, "mul", self._sbin(lv, "sub", b, a), self._sbin(lv, "lt", a, b)))
    elif u.op is Ops.WHERE:   # f + (t - f) * c
      c, t, f = (self.scalar(s) for s in u.src)
      d = self._sbin(lv, "add", f, self._sbin(lv, "mul", self._sbin(lv, "sub", t, f), c))
    elif u.op is Ops.NEG: d = self._sbin(lv, "sub", 0, self.scalar(u.src[0]))
    else: raise NotImplementedError(f"scalar {u.op}")
    if isinstance(d, mops.SVal): self.scalars[u] = (d, lv)
    return d

  # ---- loops ----
  def open_loop(self, r: UOp):
    n = self.scalar(r.src[0])
    node = mops.Loop(self._new(f"i{r.arg[1]}"), 0, n, 1)
    self.stack[-1].append(node)
    self.loops.append((r, node))
    self.stack.append(node.body)
  def close_loop(self):
    self.loops.pop(); self.stack.pop()
    depth = len(self.loops)
    self.scalars = {u: v for u, v in self.scalars.items() if v[1] <= depth}
  def iv(self, r: UOp) -> mops.SVal: return next(node.iv for rr, node in self.loops if rr is r)

  # ---- effects ----
  def effect(self, u: UOp):
    if u.op is Ops.END:
      loops = sorted((r for r in u.src[1:] if r.op is Ops.RANGE and r.arg[0] is not AxisType.UPCAST), key=lambda r: r.arg[1])
      for r in loops: self.open_loop(r)
      self.effect(u.src[0])
      for _ in loops: self.close_loop()
    elif u.op is Ops.AFTER:
      for s in u.src: self.effect(s)
    elif u.op is Ops.STACK and not u.src: pass
    elif u.op is Ops.STORE: self.tile_store(u)
    else: raise NotImplementedError(f"effect {u.op}")

  def _tile(self, ix: UOp) -> tuple[Arg, UOp, UOp | None, UOp | None, list[UOp]]:
    """An INDEX into an argument: (arg, the index of its tile's first element, its row range, its column range, its
    conditions)."""
    arg = self.args[ix.src[0].arg.slot]
    idx, valid = ix.src[1].get_idx(), ix.src[1].get_valid()
    ups = [r for r in idx.toposort() if r.op is Ops.RANGE and r.arg[0] is AxisType.UPCAST]
    cols = arg.shape[-1]
    zero = {r: r.const_like(0) for r in ups}
    base = idx.substitute(zero).simplify()
    rr = cr = None
    for r in ups:
      step = (idx.substitute({**zero, r: r.const_like(1)}) - base).simplify()
      if step.op is not Ops.CONST: raise NotImplementedError(f"{arg.name}: a tile dim with stride {step}")
      if step.arg == 1: cr = r
      elif step.arg == cols: rr = r
      else: raise NotImplementedError(f"{arg.name}: a tile dim with stride {step.arg} (columns {cols})")
    conds = [] if valid.op is Ops.CONST else _terms(valid)
    return arg, base, rr, cr, conds

  def _tile_offset(self, arg: Arg, base: UOp, rr: UOp | None, cr: UOp | None) -> tuple[mops.Scalar, mops.Scalar, int, int]:
    """(byte offset of the first tile, its column tile index, tiles across, faces) of a block starting at `base`."""
    lay, cols = arg.layout, arg.shape[-1]
    th = lay.rows
    if rr is not None and rr.src[0].arg != th: raise NotImplementedError(f"{arg.name}: blocks of {rr.src[0].arg} rows in T({th}) tiles")
    w = (cr.src[0].arg // 16) if cr is not None else 1
    row0, col0 = (base // cols).simplify(), (base % cols).simplify()
    if (row0 % th).simplify().op is not Ops.CONST or (row0 % th).simplify().arg != 0 or (col0 % 16).simplify().arg != 0:
      raise NotImplementedError(f"{arg.name}: a block not on a tile boundary ({row0}, {col0})")
    tiles_c = -(-cols // 16)
    rt, ct = (row0 // th).simplify(), (col0 // 16).simplify()
    tb = lay.elems * arg.dtype.itemsize if arg.dtype not in (dtypes.bfp8, dtypes.bfp4) else arg.dtype.tile_bytes * lay.elems // 1024
    off = self.scalar((rt * tiles_c + ct) * tb)
    return off, self.scalar(ct), w, w * th // 8

  def _ring(self, nbytes: int, dtype: DType, prod: mops.Role, cons: mops.Role, depth: int = 2) -> mops.L1Buf:
    b = mops.L1Buf(f"l1_{len(self.l1_bufs)}", nbytes, depth, dtype=dtype)
    self.l1_bufs.append(b)
    self.cb_prod[b.name], self.cb_cons[b.name] = prod, (cons,)
    return b
  def _dst(self, faces: int) -> mops.DstBuf:
    d = mops.DstBuf(f"d_{len(self.dst_bufs)}", faces)
    self.dst_bufs.append(d)
    return d

  def tile_store(self, st: UOp):
    arg, base, rr, cr, conds = self._tile(st.src[0])
    core_conds = [c for c in conds if not _uses_upcast(c)]   # this core has no tile here: skip the whole pipeline
    if core_conds:
      guard = mops.If(self.scalar(_and(core_conds)))
      self.stack[-1].append(guard)
      self.stack.append(guard.then_body)
    off, ct, w, faces = self._tile_offset(arg, base, rr, cr)
    memo: dict[UOp, object] = {}
    v = st.src[1]
    out_dt = arg.dtype
    if v.op is Ops.CAST: v = v.src[0]
    d = self.value(v, faces, memo)
    if not isinstance(d, mops.DstBuf):   # a constant stored: put it in Dst
      c = d
      d = self._dst(faces)
      self.stack[-1].append(mops.VImm(d, c, faces))
    edge = None
    if (r := arg.shape[-1] % 16):
      m, tiles_c = (1 << r) - 1, -(-arg.shape[-1] // 16)
      if isinstance(ct, int): edge = m if ct + w == tiles_c else None
      else:
        last = self._sbin(len(self.loops), "eq", self._sbin(len(self.loops), "add", ct, w), tiles_c)
        edge = self._sbin(len(self.loops), "xor", self._sbin(len(self.loops), "mul", last, 0xFFFF ^ m), 0xFFFF)
    tb = arg.layout.elems * arg.dtype.itemsize
    buf = self._ring(w * tb, out_dt, "trisc2", "ncrisc")
    p = self.params[arg.slot]
    self.stack[-1] += [mops.CbOp("reserve", buf, "trisc2"), mops.Store(buf, 0, d, out_dt, faces, edge=edge), mops.CbOp("push", buf, "trisc2"),
                       mops.CbOp("wait", buf, "ncrisc"), mops.DmaWr(p, off, buf, 0, w * tb), mops.CbOp("pop", buf, "ncrisc")]
    if core_conds: self.stack.pop()

  def value(self, u: UOp, faces: int, memo: dict):
    """A tile value in Dst (or a Python constant), emitting the loads and math that make it."""
    if u in memo: return memo[u]
    if u.op is Ops.CONST: out = float(u.arg)
    elif u.op is Ops.CAST: out = self.value(u.src[0], faces, memo)   # widening on load / narrowing on pack: the formats
    elif u.op is Ops.INDEX: out = self.tile_load(u, faces)
    elif u.op in _VBIN:
      a, b = self.value(u.src[0], faces, memo), self.value(u.src[1], faces, memo)
      op = _VBIN[u.op]
      if not isinstance(a, mops.DstBuf):
        if op is mops.VecBin.SUB:   # c - x = -x + c
          neg = self._dst(faces); self.stack[-1].append(mops.VUnary(mops.VecUnary.NEG, neg, b, faces))
          a, b, op = neg, a, mops.VecBin.ADD
        else: a, b = b, a
      out = self._dst(faces)
      self.stack[-1].append(mops.VBin(op, out, a, b, faces))
    elif u.op is Ops.EXP2:
      x = u.src[0]   # exp2(x * log2 e) = exp(x)
      if x.op is Ops.MUL and x.src[1].op is Ops.CONST and abs(x.src[1].arg - _LOG2E) < 1e-12: src = self.value(x.src[0], faces, memo)
      else:
        src = self._dst(faces); self.stack[-1].append(mops.VBin(mops.VecBin.MUL, src, self.value(x, faces, memo), math.log(2), faces))
      out = self._dst(faces); self.stack[-1].append(mops.VUnary(mops.VecUnary.EXP, out, src, faces))
    elif u.op in (Ops.RECIP, Ops.SQRT, Ops.NEG):
      if u.op is Ops.RECIP and u.src[0].op is Ops.SQRT: op, x = mops.VecUnary.RSQRT, u.src[0].src[0]
      else: op, x = {Ops.RECIP: mops.VecUnary.RCP, Ops.SQRT: mops.VecUnary.SQRT, Ops.NEG: mops.VecUnary.NEG}[u.op], u.src[0]
      out = self._dst(faces); self.stack[-1].append(mops.VUnary(op, out, self.value(x, faces, memo), faces))
    else: raise NotImplementedError(f"tile value {u.op}")
    memo[u] = out
    return out

  def tile_load(self, ix: UOp, faces: int) -> mops.DstBuf:
    arg, base, rr, cr, _ = self._tile(ix)
    off, _, w, f = self._tile_offset(arg, base, rr, cr)
    if f != faces: raise NotImplementedError(f"{arg.name}: a {f}-face block in a {faces}-face tile")
    tb = arg.layout.elems * arg.dtype.itemsize
    buf = self._ring(w * tb, arg.dtype, "brisc", "trisc0")
    d = self._dst(faces)
    p = self.params[arg.slot]
    load = [mops.Load(d, buf, 0, arg.dtype, faces)] if arg.dtype in (dtypes.fp32, dtypes.i32, dtypes.u32) else \
           [mops.Load(mops.SrcReg.A, buf, 0, arg.dtype, faces), mops.Move(d, mops.SrcReg.A, faces)]   # 16-bit / block: via SrcA
    self.stack[-1] += [mops.CbOp("reserve", buf, "brisc"), mops.DmaRd(buf, 0, p, off, w * tb), mops.CbOp("push", buf, "brisc"),
                       mops.CbOp("wait", buf, "trisc0"), *load, mops.CbOp("pop", buf, "trisc0")]
    return d

def _terms(c: UOp) -> list[UOp]: return _terms(c.src[0]) + _terms(c.src[1]) if c.op is Ops.AND else [c]
def _and(cs: list[UOp]) -> UOp:
  out = cs[0]
  for c in cs[1:]: out = out & c
  return out
def _uses_upcast(u: UOp) -> bool: return any(r.op is Ops.RANGE and r.arg[0] is AxisType.UPCAST for r in u.toposort())

# ---- the worker program, split per core (from the previous compiler's split.py) ----

FPU_OPS = (mops.Zero, mops.Mvmul, mops.FpuElw, mops.Move)
SFPU_OPS = alloc.SFPU_OPS
SCALAR_DEFS = (mops.SMov, mops.SArg, mops.SCore, mops.SBin)

def _role(op) -> mops.Role:
  if isinstance(op, mops.DmaRd): return "brisc" if op.noc == 0 else "ncrisc"
  if isinstance(op, mops.DmaWr): return "ncrisc" if op.noc == 1 else "brisc"
  if isinstance(op, mops.CbOp): return op.role
  if isinstance(op, mops.Load): return "trisc0"
  if isinstance(op, FPU_OPS + SFPU_OPS): return "trisc1"
  if isinstance(op, mops.Store): return "trisc2"
  raise NotImplementedError(f"no core for {op}")

class Split:
  """Per-core streams from the worker program, with the TRISCs' Dst handoff: semaphore 0 (math -> unpack: Dst free to
  unpack into), 2 (unpack -> math: unpacked), 1 (math -> pack: computed, and pack -> math: packed)."""
  def __init__(self): self.unit, self.dirty, self.pending = None, False, False
  def finish_unpack(self, out):
    if self.pending:
      out["trisc0"] += [mops.StallOp("sync", "unpack0"), mops.SemOp("post", 2)]
      out["trisc1"] += [mops.SemOp("wait_zero", 2, "math|sfpu|sync"), mops.SemOp("get", 2)]
      self.pending = False
  def project(self, seq: list) -> dict:
    out: dict = {r: [] for r in mops.ROLES}
    for op in seq:
      if isinstance(op, SCALAR_DEFS):
        for r in mops.ROLES: out[r].append(op)
      elif isinstance(op, mops.Loop):
        self.finish_unpack(out); self.dirty, self.unit = False, "unknown"
        sub = self.project(op.body)
        self.finish_unpack(sub); self.dirty, self.unit = False, "unknown"
        for r in mops.ROLES: out[r].append(mops.Loop(op.iv, op.start, op.end, op.step, sub[r]))
      elif isinstance(op, mops.If):
        self.finish_unpack(out)
        u_in, d_in = self.unit, self.dirty
        t = self.project(op.then_body); self.finish_unpack(t)
        d_t = self.dirty
        self.unit, self.dirty = u_in, d_in
        e = self.project(op.else_body); self.finish_unpack(e)
        self.unit, self.dirty = "unknown", d_t and self.dirty
        for r in mops.ROLES: out[r].append(mops.If(op.cond, t[r], e[r]))
      else: self.emit(op, _role(op), out)
    return out
  def emit(self, op, role: mops.Role, out: dict):
    dst_load = isinstance(op, mops.Load) and isinstance(op.dst, mops.DstBuf)
    if isinstance(op, mops.CbOp):
      if op.kind == "push" and role == "trisc2": out[role].append(mops.BankOp("drain"))
      if op.kind == "pop" and role == "trisc0": out[role] += [mops.StallOp("sync", "unpack0|unpack1"), mops.BankOp("drain")]
      out[role].append(op)
    elif isinstance(op, mops.Load) and not dst_load:
      out["trisc0"] += [mops.StallOp("unpack", "srca_clr" if op.dst is mops.SrcReg.A else "srcb_clr"), op]
    elif dst_load:
      if self.dirty:
        out["trisc1"] += [mops.StallOp("sync", "math|sfpu"), mops.SemOp("post", 0)]
        out["trisc0"] += [mops.SemOp("wait_zero", 0, "unpack|sync"), mops.SemOp("get", 0)]
        self.dirty = False
      elif not self.pending:
        out["trisc1"] += [mops.StallOp("sync", "math|sfpu"), mops.SemOp("wait_max", 1, "math|sfpu|sync"), mops.SemOp("post", 0)]
        out["trisc0"] += [mops.SemOp("wait_zero", 0, "unpack|sync"), mops.SemOp("get", 0)]
      out["trisc0"].append(op)
      self.pending = True
    elif role == "trisc1":
      if not self.dirty: out["trisc1"].append(mops.SemOp("wait_max", 1, "math|sfpu|sync"))
      self.finish_unpack(out)
      is_sfpu = isinstance(op, SFPU_OPS)
      unit = "sfpu" if is_sfpu else "fpu"
      if self.unit is not None and self.unit != unit:
        out["trisc1"].append(mops.StallOp("sfpu", "math") if is_sfpu else mops.StallOp("math", "sfpu"))
      self.unit = unit
      if isinstance(op, mops.Move) and op.src in (mops.SrcReg.A, mops.SrcReg.B):
        w = "srca_vld" if op.src is mops.SrcReg.A else "srcb_vld"
        out["trisc1"] += [mops.StallOp("math", w), op, mops.BankOp("rel_a" if op.src is mops.SrcReg.A else "rel_b")]
      else: out["trisc1"].append(op)
      self.dirty = True
    elif isinstance(op, mops.Store):
      self.finish_unpack(out)
      if self.dirty:
        out["trisc1"] += [mops.StallOp("sync", "math|sfpu"), mops.SemOp("post", 1)]
        self.dirty = False
      else: out["trisc1"] += [mops.StallOp("sync", "math|sfpu"), mops.SemOp("wait_max", 1, "math|sfpu|sync"), mops.SemOp("post", 1)]
      out["trisc2"] += [mops.SemOp("wait_zero", 1, "tdma|pack|sync"), op, mops.StallOp("sync", "pack0"), mops.SemOp("get", 1)]
    else: out[role].append(op)

def _uses(op) -> set[int]:
  ids: set[int] = set()
  def add(v):
    if isinstance(v, mops.SVal): ids.add(v.id)
    elif isinstance(v, tuple):
      for x in v: add(x)
  for f in getattr(op, "__slots__", ()):
    if f not in ("dst", "iv", "body", "then_body", "else_body"): add(getattr(op, f))
  return ids

def prune(seq: list) -> list:
  """Drop loops / ifs with no work in them for this core, then every scalar it doesn't use."""
  def work(ops) -> bool:
    return any(work(o.body) if isinstance(o, mops.Loop) else work(o.then_body) or work(o.else_body) if isinstance(o, mops.If)
               else not isinstance(o, SCALAR_DEFS) for o in ops)
  def drop(ops):
    out = []
    for o in ops:
      if isinstance(o, mops.Loop):
        if work(b := drop(o.body)): out.append(mops.Loop(o.iv, o.start, o.end, o.step, b))
      elif isinstance(o, mops.If):
        t, e = drop(o.then_body), drop(o.else_body)
        if work(t) or work(e): out.append(mops.If(o.cond, t, e))
      else: out.append(o)
    return out
  seq = drop(seq)
  if not work(seq): return []
  needed: set[int] = set()
  def mark(ops):
    kept = []
    for o in reversed(ops):
      if isinstance(o, SCALAR_DEFS):
        if o.dst.id in needed: needed.update(_uses(o)); kept.append(o)
      elif isinstance(o, mops.Loop):
        while True:
          n = len(needed); body = mark(o.body)
          if len(needed) == n: break
        if body: needed.update(_uses(o)); kept.append(mops.Loop(o.iv, o.start, o.end, o.step, body))
      elif isinstance(o, mops.If):
        e, t = mark(o.else_body), mark(o.then_body)
        if t or e: needed.add(o.cond.id); kept.append(mops.If(o.cond, t, e))
      else: needed.update(_uses(o)); kept.append(o)
    kept.reverse()
    return kept
  return mark(seq)

# ---- images (from the previous compiler's __init__.py) ----

def _leaves(ops):
  for op in ops:
    if isinstance(op, mops.Loop): yield from _leaves(op.body)
    elif isinstance(op, mops.If): yield from _leaves(op.then_body); yield from _leaves(op.else_body)
    else: yield op

def _noc_clobbers(op) -> tuple[int, ...]:
  return noc.CALL_CLOBBERS if isinstance(op, (mops.DmaRd, mops.DmaWr, mops.DmaWait, mops.DmaMcast, mops.StreamFill)) else ()

def _pinned(build) -> bytes:
  """Build an image twice: once to count its constants, once with the best ones pinned in free registers."""
  info: dict = {}
  img = build(info=info)
  if not (pins := rv.choose_pins(info)): return img
  return min(img, build(pins=pins), key=len)

def images(streams: dict, lay: alloc.Layout, tile_rows: int = 32) -> dict[str, bytes]:
  out: dict[str, bytes] = {}
  for role, niu in (("brisc", 0), ("ncrisc", 1)):
    if not (ops := streams[role]): continue
    has_noc = any(_noc_clobbers(op) for op in _leaves(ops))
    def low(a, op, n=niu, role=role):
      if isinstance(op, (mops.DmaRd, mops.DmaWr)): noc.emit_dma(a, op, lay, n)
      elif isinstance(op, mops.DmaMcast): noc.emit_mcast(a, op, lay, n)
      elif isinstance(op, mops.StreamFill): noc.emit_stream_fill(a, op, lay, n)
      elif isinstance(op, mops.DmaWait): noc.emit_dma_wait(a, op, n)
      else: raise NotImplementedError(f"{role} cannot emit {op}")
    out[role] = _pinned(lambda ops=ops, role=role, niu=niu, has_noc=has_noc, low=low, **kw:
      rv.emit_role(ops, lay, low, prologue=(lambda a, n=niu: noc.emit_noc_init(a, n)) if has_noc else None,
                   clobbers=_noc_clobbers, role=role, calls_fw=has_noc, **kw))
  if streams["trisc0"]:
    def t0(**kw):
      upk = tensix.UnpackEmitter(lay)
      return rv.emit_role(streams["trisc0"], lay, upk.emit, mmio_base=fw.INSTRN_BUF,
                          clobbers=lambda op: (rv.RA,) if isinstance(op, mops.Load) else (), flow=upk, role="trisc0", **kw)
    out["trisc0"] = _pinned(t0)
  if streams["trisc1"]:
    def t1(**kw):
      fpu = tensix.FpuEmitter(lay)
      ve = sfpu.SfpuEmitter(lay, tile_rows, fpu.st)
      def seq(a, s, i) -> int:   # contiguous same-size SFPU runs fuse into 32-lane REPLAY loops
        if not isinstance(s[i], sfpu.FUSABLE_SFPU): return 0
        n, j, sv0 = s[i].n, i + 1, sfpu._op_sval(s[i])
        while j < len(s) and isinstance(s[j], sfpu.FUSABLE_SFPU) and s[j].n == n:
          if (sv := sfpu._op_sval(s[j])) is not None:
            if sv0 is None: sv0 = sv
            elif sv.id != sv0.id: break
          j += 1
        fpu.emit_prologue(a); ve.emit_run(a, s[i:j])
        return j - i
      def op1(a, op):
        if isinstance(op, (mops.VRowReduce, mops.VExpand)):
          fpu.emit_prologue(a); (ve.emit_row_reduce if isinstance(op, mops.VRowReduce) else ve.emit_expand)(a, op)
        else: fpu.emit(a, op)
      uses_exp = any(isinstance(op, mops.VUnary) and op.op is mops.VecUnary.EXP for op in _leaves(streams["trisc1"]))
      return rv.emit_role(streams["trisc1"], lay, op1, lower_seq=seq, mmio_base=fw.INSTRN_BUF,
                          prologue=ve.init_exp if uses_exp else None, flow=fpu, role="trisc1", **kw)
    out["trisc1"] = _pinned(t1)
  if streams["trisc2"]:
    def t2(**kw):
      pk = tensix.PackEmitter(lay)
      counts = {pk.pacr_count(op) for op in _leaves(streams["trisc2"]) if isinstance(op, mops.Store)} - {1}
      if len(counts) == 1: pk.fixed_mop = counts.pop()
      return rv.emit_role(streams["trisc2"], lay, pk.emit, prologue=pk.init_mop, mmio_base=fw.INSTRN_BUF,
                          clobbers=lambda op: (rv.RA,) if isinstance(op, mops.Store) else (), flow=pk, role="trisc2", **kw)
    out["trisc2"] = _pinned(t2)
  return out

def lower(sink: UOp, args: list[Arg]) -> tuple[dict[str, bytes], alloc.Layout, dict[str, list], list[mops.Param], list]:
  """A tiled kernel -> (images, L1 / Dst layout, per-core streams, kernel params, the worker program)."""
  b = Builder({a.slot: a for a in args})
  for e in sink.src: b.effect(e)
  streams = {r: prune(s) for r, s in Split().project(b.body).items()}
  lay = alloc.alloc_layout(b.l1_bufs, [], b.dst_bufs, b.body, cb_prod_role=b.cb_prod, cb_cons_roles=b.cb_cons)
  return images(streams, lay), lay, streams, [b.params[a.slot] for a in args], b.body
