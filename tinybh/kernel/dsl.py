"""Zero-UOp Python @kernel DSL emitting structured TileIR directly.

Keeps the clean Python kernel syntax while automating boilerplate:
  - Auto-placed, auto-depth L1 and Dst rings (l1_floor-aware)
  - Auto-staging DRAM <-> L1 when passing DRAM views to dst(), mvmul(), elw*(), or storing Dst -> DRAM
  - Auto-zeroing on `d = mvmul(a, b)` (acc=False) and dtype-default fidelity phases
  - Direct SFPU arithmetic on Dst views (`d[:] = silu(a) * b`, `d += 1.0`, `reduce_sum(a * b, rows=1)`)
  - Hardware collectives: `share`, `mcast_rows`, `bcast_all`, `send`, `ring_shift`, `gather`, `exchange`"""
from __future__ import annotations
import contextlib, functools, inspect, itertools, re
from dataclasses import dataclass
from typing import Any, Callable, Iterator
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import TT_GRID, prod
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import GRID_ROWS, Grid, L1_END, worker_x, worker_y
from tinybh.kernel.emit import assemble_tile_kernel, compile_tile_kernel
from tinybh.kernel.ir import (BRISC, DstBcast, DstReduce, DmaRead, DmaWrite, Elw, Exchange, FillDst, Gather, Group, Kernel,
                              LBinary, LCast, LConst, LParam, LSf, LUnary, LWhere, LaneExpr, Loop, MATH, Mvmul, NCRISC, Node,
                              PACK, Pack, RawRV32, RawTensix, Send, SfpMacro, Sfpu, Share, Stmt, UNPACK, UnpackToDst, When,
                              ZeroDst)
from tinybh.kernel.lregs import (arecip, at as lreg_at, exp, exp2, exp2_fast, exp_fast, exexp, exman, fabs, gelu, lane, log2,
                                 lreg, lut6, recip, recip_fast, ror8, rsqrt, rsqrt_fast, setexp, sigmoid, sigmoid_fast, silu,
                                 silu_fast, sqrt, tanh, tanh_fast, transpose4)
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.view import Buf, View, _stored_rows, tiled_view
from tinybh.queue import Program

Broadcast = tt.Broadcast

# **** Grid & hardware coordinates ****

def grid() -> Grid:
  if TT_GRID:
    cols, banks = map(int, TT_GRID.value.split(","))
    if not (1 <= cols <= Grid.cols and 1 <= banks <= Grid.banks): raise ValueError(f"invalid TT_GRID={TT_GRID.value}")
    return Grid(cols, banks)
  try:
    from tinybh.card import Card
    return Card.probe_grid() if hasattr(Card, "probe_grid") else Grid()
  except Exception:
    return Grid()

def _worker_x(x:Sym|int) -> Sym:
  if isinstance(x, int): return Const(worker_x(x))
  return x + (x < 7).where(1, 3)

def _worker_y(y:Sym|int) -> Sym: return sym(y) + 2

def core_id(n:int|None=None) -> Var:
  if n is None and _traces and _traces[-1].cores is not None:
    c = _traces[-1].cores
    n = c if isinstance(c, int) else int(c.vmax)
  cnt = grid().workers if n is None else n
  return Var("core_id", 0, max(0, cnt - 1), "special")

def core_x(n:int|None=None) -> Var:
  if n is None and _traces and isinstance(_traces[-1].cores, int):
    n = min(grid().cols, -(-_traces[-1].cores // GRID_ROWS))
  cnt = grid().cols if n is None else n
  return Var("core_x", 0, max(0, cnt - 1), "special")

def core_y(n:int=GRID_ROWS) -> Var:
  return Var("core_y", 0, max(0, n - 1), "special")

def coord(x:Sym|int, y:Sym|int) -> Sym:
  return _worker_y(y) * 64 + _worker_x(x)

def mcast(x0, y0, w, h, lead_x, lead_y, noc:int=0) -> Group:
  x0, y0, w, h, lead_x, lead_y = map(sym, (x0, y0, w, h, lead_x, lead_y))
  return Group(n=w * h, me=(core_y() - y0) * w + (core_x() - x0), lead=(lead_y - y0) * w + (lead_x - x0),
               coord=coord(lead_x, lead_y),
               rect=coord(x0, y0) + coord(x0 + w - 1, y0 + h - 1) * 4096 + (noc << 24), kind="rect", noc=noc)

def mcast_row(cols:int) -> Group: return mcast(0, core_y(), cols, 1, core_y() % cols, core_y(), 0)

def mcast_rows(x, n:int|None=None):
  if isinstance(x, int):
    full, more = divmod(x, GRID_ROWS)
    w = (core_y() < more).where(full + 1, max(full, 1)) if more else sym(full)
    lead = core_y() if full >= GRID_ROWS else core_y() % w
    return mcast(0, core_y(), w, 1, lead, core_y(), 0)
  cnt = n if n is not None else _trace().cores
  if not isinstance(cnt, int): raise ValueError("mcast_rows(view) needs a fixed integer core count")
  return share(x, mcast_rows(cnt))

def mcast_col(rows:int) -> Group: return mcast(core_x(), 0, 1, rows, core_x(), (core_x() + 1) % rows, 1)

def mcast_all(n:int|None=None, noc:int=1) -> Group:
  cnt = grid().workers if n is None else n
  return Group(n=sym(cnt), me=core_id(cnt), lead=Const(0), coord=coord(0, 0),
               rect=Const(cfg.RECT_ALL | (noc << 24)), kind="all", noc=noc)

# **** Deferred op & SFPU expression markers ****

@dataclass(frozen=True, slots=True)
class _OpVal:
  kind: str
  data: Any
  shape: tuple[int|Sym, ...]|None = None
  dtype: DType|None = None

class DstExpr:
  """Deferred SFPU expression over Dst TileViews (lowered to LaneExpr + Sfpu on store)."""
  __slots__ = ("op", "args", "dtype", "shape")
  def __init__(self, op:str, args:tuple[Any, ...], dtype:DType, shape:tuple[int|Sym, ...]|None):
    self.op, self.args, self.dtype, self.shape = op, args, dtype, shape
  def _b(self, op:str, o, dt:DType|None=None) -> DstExpr:
    shp = self.shape or (o.shape if isinstance(o, (TileView, DstExpr)) else None)
    return DstExpr(op, (self, o), dt or self.dtype, shp)
  def _rb(self, op:str, o, dt:DType|None=None) -> DstExpr:
    return DstExpr(op, (o, self), dt or self.dtype, self.shape)
  def __neg__(self) -> DstExpr: return DstExpr("neg", (self,), self.dtype, self.shape)
  def __invert__(self) -> DstExpr: return DstExpr("not", (self,), self.dtype, self.shape)
  def __add__(self, o) -> DstExpr: return self._b("add", o)
  def __radd__(self, o) -> DstExpr: return self._rb("add", o)
  def __sub__(self, o) -> DstExpr: return self._b("sub", o)
  def __rsub__(self, o) -> DstExpr: return self._rb("sub", o)
  def __mul__(self, o) -> DstExpr: return self._b("mul", o)
  def __rmul__(self, o) -> DstExpr: return self._rb("mul", o)
  def __and__(self, o) -> DstExpr: return self._b("and", o)
  def __or__(self, o) -> DstExpr: return self._b("or", o)
  def __xor__(self, o) -> DstExpr: return self._b("xor", o)
  def __lshift__(self, o) -> DstExpr: return self._b("shl", o)
  def __rshift__(self, o) -> DstExpr: return self._b("shr", o)
  def __lt__(self, o) -> DstExpr: return self._b("lt", o, dtypes.bool)
  def __gt__(self, o) -> DstExpr: return self._rb("lt", o, dtypes.bool)
  def __le__(self, o) -> DstExpr: return ~self._rb("lt", o, dtypes.bool)
  def __ge__(self, o) -> DstExpr: return ~self._b("lt", o, dtypes.bool)
  def eq(self, o) -> DstExpr: return self._b("eq", o, dtypes.bool)
  def ne(self, o) -> DstExpr: return self._b("ne", o, dtypes.bool)
  def maximum(self, o) -> DstExpr: return self._b("max", o)
  def minimum(self, o) -> DstExpr: return self._b("min", o)
  def where(self, t, f) -> DstExpr:
    dt = t.dtype if isinstance(t, (TileView, DstExpr)) else (f.dtype if isinstance(f, (TileView, DstExpr)) else dtypes.float32)
    shp = self.shape or (t.shape if isinstance(t, (TileView, DstExpr)) else (f.shape if isinstance(f, (TileView, DstExpr)) else None))
    return DstExpr("where", (self, t, f), dt, shp)
  def cast(self, dt:DType) -> DstExpr: return DstExpr("cast", (self, dt, False), dt, self.shape)
  def bitcast(self, dt:DType) -> DstExpr: return DstExpr("cast", (self, dt, True), dt, self.shape)
  def abs(self) -> DstExpr: return DstExpr("sf_abs", (self,), dtypes.float32, self.shape)
  def recip(self) -> DstExpr: return DstExpr("recip", (self,), dtypes.float32, self.shape)
  def exp2(self) -> DstExpr: return DstExpr("exp2", (self,), dtypes.float32, self.shape)
  def log2(self) -> DstExpr: return DstExpr("log2", (self,), dtypes.float32, self.shape)
  def sqrt(self) -> DstExpr: return DstExpr("sqrt", (self,), dtypes.float32, self.shape)

def _compile_dst_expr(e:Any) -> tuple[LaneExpr, tuple[View|Sym, ...]]:
  args: list[View|Sym] = []
  arg_map: dict[Any, int] = {}
  def add_arg(k:View|Sym, dt:DType) -> LParam:
    if k not in arg_map:
      arg_map[k] = len(args)
      args.append(k)
    return LParam(arg_map[k], dt)
  def go(x:Any, hint_dt:DType=dtypes.float32) -> LaneExpr:
    if isinstance(x, TileView):
      if not x.v.buf.dst: raise TypeError(f"SFPU arithmetic requires Dst views, got {x.v.render()}")
      return add_arg(x.v, x.dtype)
    if isinstance(x, Sym):
      if isinstance(x, Const): return LConst(x.val, dtypes.bool if x.is_bool else dtypes.int32)
      return add_arg(x, dtypes.int32).ne(0) if x.is_bool else add_arg(x, dtypes.int32)
    if isinstance(x, bool): return LConst(x, dtypes.bool)
    if isinstance(x, int): return LConst(x, dtypes.int32 if dtypes.is_int(hint_dt) else hint_dt)
    if isinstance(x, float): return LConst(x, dtypes.float32)
    if isinstance(x, LaneExpr): return x
    if isinstance(x, DstExpr):
      op, a, dt = x.op, x.args, x.dtype
      if op in ("neg", "not", "recip", "exp2", "log2", "sqrt"): return LUnary(op, go(a[0], dt), dt)
      if op == "sf_abs": return fabs(go(a[0], dtypes.float32))
      if op == "cast": return LCast(go(a[0], a[1]), a[1], a[2])
      if op == "where": return LWhere(go(a[0], dtypes.bool), go(a[1], dt), go(a[2], dt), dt)
      if op in ("add", "sub", "mul", "and", "or", "xor", "shl", "shr", "lt", "eq", "ne", "max", "min"):
        lh = a[0].dtype if isinstance(a[0], (TileView, DstExpr)) else (a[1].dtype if isinstance(a[1], (TileView, DstExpr)) else dt)
        return LBinary(op, go(a[0], lh), go(a[1], lh), dt)
      if op == "fn": return a[0](*(go(v, dt) for v in a[1:]))
      raise TypeError(f"unsupported DstExpr op {op}")
    raise TypeError(f"unsupported SFPU operand {type(x).__name__}")
  return go(e), tuple(args)

# **** TileView (user-facing view in @kernel) ****

class TileView:
  """User-facing DRAM, L1, or Dst view inside @kernel."""
  __slots__ = ("v",)
  def __init__(self, v:View): self.v = v
  @property
  def buf(self) -> Buf: return self.v.buf
  @property
  def shape(self) -> tuple[int|Sym, ...]: return self.v.shape
  @property
  def dtype(self) -> DType: return self.v.dtype
  @property
  def space(self) -> AddrSpace: return self.v.space
  @property
  def numel(self) -> int|Sym: return self.v.numel
  @property
  def nbytes(self) -> int|Sym: return self.v.nbytes

  def __getitem__(self, idx) -> TileView:
    if isinstance(idx, slice) and idx == slice(None): return self
    return TileView(self.v[idx])
  def reshape(self, *shape) -> TileView: return TileView(self.v.reshape(*shape))
  def permute(self, *order) -> TileView:
    ord_ = order[0] if len(order) == 1 and isinstance(order[0], (tuple, list)) else order
    return TileView(self.v.permute(tuple(ord_)))
  def bitcast(self, dtype:DType) -> TileView: return TileView(self.v.bitcast(dtype))

  def __setitem__(self, idx, val):
    out = self if isinstance(idx, slice) and idx == slice(None) else self[idx]
    if out is val: return
    _trace().store(out, val)

  def __iadd__(self, val):
    t = _trace()
    if self.space is AddrSpace.LOCAL:
      if isinstance(val, _OpVal) and val.kind == "pack":
        p = val.data
        t.store(self, _OpVal("pack", {**p, "l1_acc": True}, p["src"].shape, p["src"].dtype))
      elif isinstance(val, TileView) and val.space is AddrSpace.REG:
        t.store(self, _OpVal("pack", {"src": val, "relu": False, "cols": 16, "fill": 0.0, "l1_acc": True, "untileize": False}, val.shape, val.dtype))
      else: raise TypeError("only Pack can accumulate into L1: buf += dst_view or pack(dst_view, ...)")
      return self
    if self.space is AddrSpace.REG:
      if isinstance(val, _OpVal) and val.kind == "mvmul":
        t.store(self, _OpVal("mvmul", {**val.data, "acc": True}, self.shape, self.dtype))
      elif isinstance(val, _OpVal) and val.kind == "elw":
        t.store(self, _OpVal("elw", {**val.data, "acc": True}, self.shape, self.dtype))
      else:
        t.store(self, self + val)
      return self
    raise TypeError(f"cannot += into {self.space} view")

  def __isub__(self, val):
    if self.space is not AddrSpace.REG: raise TypeError("only Dst views support -=")
    _trace().store(self, self - val)
    return self

  def __imul__(self, val):
    if self.space is not AddrSpace.REG: raise TypeError("only Dst views support *=")
    _trace().store(self, self * val)
    return self

  # SFPU expression builders on Dst views
  def _e(self) -> DstExpr:
    if self.space is not AddrSpace.REG: raise TypeError(f"arithmetic runs in Dst, not {self.space}; load with dst(...) first")
    return DstExpr("add", (self, 0), self.dtype, self.shape) if False else None  # helper below
  def _bin(self, op:str, o, dt:DType|None=None) -> DstExpr:
    if self.space is not AddrSpace.REG: raise TypeError(f"arithmetic runs in Dst, not {self.space}; load with dst(...) first")
    return DstExpr(op, (self, o), dt or self.dtype, self.shape)
  def _rbin(self, op:str, o, dt:DType|None=None) -> DstExpr:
    if self.space is not AddrSpace.REG: raise TypeError(f"arithmetic runs in Dst, not {self.space}; load with dst(...) first")
    return DstExpr(op, (o, self), dt or self.dtype, self.shape)
  def __neg__(self) -> DstExpr: return DstExpr("neg", (self,), self.dtype, self.shape)
  def __invert__(self) -> DstExpr: return DstExpr("not", (self,), self.dtype, self.shape)
  def __add__(self, o) -> DstExpr: return self._bin("add", o)
  def __radd__(self, o) -> DstExpr: return self._rbin("add", o)
  def __sub__(self, o) -> DstExpr: return self._bin("sub", o)
  def __rsub__(self, o) -> DstExpr: return self._rbin("sub", o)
  def __mul__(self, o) -> DstExpr: return self._bin("mul", o)
  def __rmul__(self, o) -> DstExpr: return self._rbin("mul", o)
  def __and__(self, o) -> DstExpr: return self._bin("and", o)
  def __or__(self, o) -> DstExpr: return self._bin("or", o)
  def __xor__(self, o) -> DstExpr: return self._bin("xor", o)
  def __lshift__(self, o) -> DstExpr: return self._bin("shl", o)
  def __rshift__(self, o) -> DstExpr: return self._bin("shr", o)
  def __lt__(self, o) -> DstExpr: return self._bin("lt", o, dtypes.bool)
  def __gt__(self, o) -> DstExpr: return self._rbin("lt", o, dtypes.bool)
  def __le__(self, o) -> DstExpr: return ~self._rbin("lt", o, dtypes.bool)
  def __ge__(self, o) -> DstExpr: return ~self._bin("lt", o, dtypes.bool)
  def eq(self, o) -> DstExpr: return self._bin("eq", o, dtypes.bool)
  def ne(self, o) -> DstExpr: return self._bin("ne", o, dtypes.bool)
  def maximum(self, o) -> DstExpr: return self._bin("max", o)
  def minimum(self, o) -> DstExpr: return self._bin("min", o)
  def cast(self, dt:DType) -> DstExpr: return DstExpr("cast", (self, dt, False), dt, self.shape)
  def abs(self) -> DstExpr: return DstExpr("sf_abs", (self,), dtypes.float32, self.shape)
  def recip(self) -> DstExpr: return DstExpr("recip", (self,), dtypes.float32, self.shape)
  def exp2(self) -> DstExpr: return DstExpr("exp2", (self,), dtypes.float32, self.shape)
  def log2(self) -> DstExpr: return DstExpr("log2", (self,), dtypes.float32, self.shape)
  def sqrt(self) -> DstExpr: return DstExpr("sqrt", (self,), dtypes.float32, self.shape)

# **** Trace recorder ****

class _Trace:
  def __init__(self, name:str):
    self.name = name
    self.stack: list[list[Node]] = [[]]
    self.bufs: list[Buf] = []
    self.cores: int|Sym|None = None
    self._bid = itertools.count(1)
    self._vid = itertools.count(0)
    self._in_loop = 0

  @property
  def depth(self) -> int: return 2 if self._in_loop > 0 else 1

  def emit(self, node:Node): self.stack[-1].append(node)

  def new_buf(self, space:AddrSpace, dtype:DType, shape:tuple[int, ...], *, name:str="", depth:int=1, at:int|None=None) -> TileView:
    b = Buf(next(self._bid), space, dtype, shape, name=name, depth=depth, at=at)
    self.bufs.append(b)
    return TileView(b.view())

  def _stage_operand(self, x:Any) -> tuple[View, bool, bool]:
    """Unwrap transpose/tileize modifiers and auto-stage DRAM operands to L1."""
    tr = tl = False
    while isinstance(x, _OpVal) and x.kind in ("transpose", "tileize"):
      if x.kind == "transpose": tr = True
      else: tl = True
      x = x.data
    if isinstance(x, _OpVal) and x.kind == "share":
      x = l1(x, depth=self.depth)
    if not isinstance(x, TileView): raise TypeError(f"expected TileView operand, got {type(x).__name__}")
    if x.space is AddrSpace.GLOBAL:
      x = l1(x, depth=self.depth)
    return x.v, tr, tl

  def store(self, out:TileView, val:Any):
    dst_v = out.v
    # Scalar constant / Sym fill to Dst
    if isinstance(val, (int, float)):
      if dst_v.space is not AddrSpace.REG: raise TypeError("only Dst views can be filled with a scalar")
      self.emit(ZeroDst(dst_v) if val == 0 else FillDst(dst_v, float(val) if dtypes.is_float(dst_v.dtype) else int(val)))
      return
    if isinstance(val, Sym):
      if dst_v.space is not AddrSpace.REG: raise TypeError("only Dst views can be filled with a scalar")
      self.emit(FillDst(dst_v, val))
      return
    if isinstance(val, DstExpr):
      if dst_v.space is not AddrSpace.REG: raise TypeError("SFPU expressions must be stored to Dst, then packed to L1")
      expr, args = _compile_dst_expr(val)
      self.emit(Sfpu(dst_v, expr, args))
      return
    if isinstance(val, TileView):
      src_v = val.v
      if dst_v.space is AddrSpace.LOCAL and src_v.space is AddrSpace.GLOBAL:
        self.emit(DmaRead(dst_v, src_v)); return
      if dst_v.space is AddrSpace.GLOBAL and src_v.space is AddrSpace.LOCAL:
        self.emit(DmaWrite(dst_v, src_v)); return
      if dst_v.space is AddrSpace.REG and src_v.space is AddrSpace.LOCAL:
        self.emit(UnpackToDst(dst_v, src_v)); return
      if dst_v.space is AddrSpace.LOCAL and src_v.space is AddrSpace.REG:
        self.emit(Pack(dst_v, src_v)); return
      if dst_v.space is AddrSpace.REG and src_v.space is AddrSpace.GLOBAL:
        tmp = l1(val, depth=self.depth)
        self.emit(UnpackToDst(dst_v, tmp.v)); return
      if dst_v.space is AddrSpace.GLOBAL and src_v.space is AddrSpace.REG:
        tmp = l1(val, dtype=dst_v.dtype, depth=self.depth)
        self.emit(DmaWrite(dst_v, tmp.v)); return
      if dst_v.space is AddrSpace.REG and src_v.space is AddrSpace.REG:
        self.emit(Sfpu(dst_v, LParam(0, src_v.dtype), (src_v,))); return
      raise TypeError(f"unsupported transfer {src_v.space} -> {dst_v.space}")
    if isinstance(val, _OpVal):
      k, d = val.kind, val.data
      if k == "mvmul":
        a_v, ta, tla = self._stage_operand(d["a"])
        b_v, tb, tlb = self._stage_operand(d["b"])
        self.emit(Mvmul(dst_v, a_v, b_v, acc=d["acc"], phases=d["phases"], transpose_a=ta, transpose_b=tb, tileize_a=tla, tileize_b=tlb))
        return
      if k == "elw":
        a_v, ta, tla = self._stage_operand(d["a"])
        b_v, tb, tlb = self._stage_operand(d["b"])
        self.emit(Elw(d["op"], dst_v, a_v, b_v, acc=d["acc"], bcast=int(d["bcast"]), phases=d["phases"],
                      transpose_a=ta, transpose_b=tb, tileize_a=tla, tileize_b=tlb))
        return
      if k == "pack":
        if dst_v.space is AddrSpace.GLOBAL:
          tmp = l1(val, dtype=dst_v.dtype, depth=self.depth)
          self.emit(DmaWrite(dst_v, tmp.v)); return
        self.emit(Pack(dst_v, d["src"].v, relu=d["relu"], l1_acc=d["l1_acc"], cols=d["cols"], fill=d["fill"], untileize=d["untileize"]))
        return
      if k in ("transpose", "tileize"):
        src_v, tr, tl = self._stage_operand(val)
        self.emit(UnpackToDst(dst_v, src_v, transpose=tr, tileize=tl)); return
      if k == "sfpu":
        self.emit(Sfpu(dst_v, d["expr"], d["args"], thread=d["thread"], span=d["span"])); return
      if k == "dst_reduce":
        self.emit(DstReduce(dst_v, d["src"].v, d["op"], d["axis"], d["thread"])); return
      if k == "dst_bcast":
        self.emit(DstBcast(dst_v, d["src"].v, d["kind"], d["row"])); return
      if k == "share":
        self.emit(Share(dst_v, d["src"].v, d["group"])); return
      if k == "send":
        self.emit(Send(dst_v, d["src"].v, sym(d["to"]), sym(d["frm"]))); return
      if k == "gather":
        self.emit(Gather(dst_v, d["src"].v, sym(d["to"]), sym(d["count"]))); return
      if k == "exchange":
        self.emit(Exchange(dst_v, d["src"].v)); return
      if k == "sfpmacro":
        self.emit(SfpMacro(dst_v, (d["src"].v,), d["words"], d["templates"], d["seqs"], d["setup"], int(d["store_format"]), d["thread"]))
        return
    raise TypeError(f"unsupported store value {type(val).__name__}")

_traces: list[_Trace] = []
def _trace() -> _Trace:
  if not _traces: raise RuntimeError("DSL ops must run inside a @kernel function")
  return _traces[-1]

# **** Public DSL constructs ****

def cores(n:int|Sym) -> Var:
  t = _trace()
  if t.cores is not None: raise SyntaxError("cores() can only be set once")
  t.cores = n
  return core_id(n if isinstance(n, int) else int(n.vmax))

def loop(n:int|Sym) -> Iterator[Var]:
  t = _trace()
  hi = max(0, (n if isinstance(n, int) else int(n.vmax)) - 1)
  v = Var(f"i{next(t._vid)}", 0, hi, "loop")
  body: list[Node] = []
  t.stack.append(body)
  t._in_loop += 1
  try: yield v
  finally:
    t._in_loop -= 1
    t.stack.pop()
  if not body: raise SyntaxError("empty loop()")
  t.emit(Loop(v, n, body))

@contextlib.contextmanager
def when(cond:Sym|bool) -> Iterator[None]:
  t = _trace()
  body: list[Node] = []
  t.stack.append(body)
  try: yield
  finally: t.stack.pop()
  if not body: raise SyntaxError("empty when()")
  t.emit(When(sym(cond), body))

def l1(*n, dtype:DType|None=None, depth:int|None=None, rows:int=16, at:int|None=None, name:str="") -> TileView:
  t = _trace()
  if n and isinstance(n[0], (TileView, _OpVal)):
    val = n[0]
    shp = tuple(int(d) for d in val.shape)
    dt = dtype or val.dtype
    assert dt is not None
    buf = t.new_buf(AddrSpace.LOCAL, dt, shp, name=name, depth=(0 if depth is None else depth), at=at)
    buf[:] = val
    return buf
  if dtype is None: dtype = dtypes.float32
  shp = (*map(int, n), _stored_rows(rows, dtype), 16)
  return t.new_buf(AddrSpace.LOCAL, dtype, shp, name=name, depth=(1 if depth is None else depth), at=at)

def dst(*n, dtype:DType|None=None, depth:int|None=None, rows:int=16, at:int|None=None, name:str="") -> TileView:
  t = _trace()
  if n and isinstance(n[0], (TileView, _OpVal, DstExpr)):
    val = n[0]
    if isinstance(val, TileView) and val.space is AddrSpace.GLOBAL:
      val = l1(val, depth=t.depth)
    elif isinstance(val, _OpVal) and val.kind == "share":
      val = l1(val, depth=t.depth)
    shp = tuple(int(d) for d in val.shape)
    dt = dtype or val.dtype or dtypes.float32
    buf = t.new_buf(AddrSpace.REG, dt, shp, name=name, depth=(0 if depth is None else depth), at=at)
    buf[:] = val
    return buf
  if dtype is None: dtype = dtypes.float32
  shp = (*map(int, n), rows, 16)
  return t.new_buf(AddrSpace.REG, dtype, shp, name=name, depth=(0 if depth is None else depth), at=at)

def tiles(v:TileView, *n:int, rows:int=16, dtype:DType|None=None) -> TileView:
  return TileView(tiled_view(v.v, *n, rows=rows, dtype=dtype))

def scalar(v:TileView, *idx) -> Var:
  if idx: v = v.reshape(-1)[idx[0]] if len(idx) == 1 else v[idx]
  if v.space is not AddrSpace.LOCAL or int(v.numel) != 1 or v.dtype.itemsize != 4:
    raise ValueError(f"scalar() takes a single 32-bit element from L1, got {v.v.render()}")
  return Var(f"sc_{v.buf.id}", -(1 << 31), (1 << 31) - 1, "scalar", ref=v.v)

def addr(v:TileView) -> Var:
  if v.space is not AddrSpace.LOCAL: raise ValueError("addr() takes an L1 view")
  return Var(f"addr_{v.buf.id}", 0, L1_END, "addr", ref=v.v)

# **** Compute & NoC ops ****

def transpose(x:TileView|_OpVal) -> _OpVal: return _OpVal("transpose", x, x.shape, x.dtype)
def tileize(x:TileView) -> _OpVal: return _OpVal("tileize", x, (x.shape[1], x.shape[0], 16), x.dtype)

def mvmul(a, b, *, phases:int=0, acc:bool=False) -> _OpVal:
  return _OpVal("mvmul", {"a": a, "b": b, "phases": phases, "acc": acc}, None, dtypes.float32)

def elwadd(a, b, *, bcast:int|Broadcast=0, acc:bool=False) -> _OpVal:
  return _OpVal("elw", {"op": "add", "a": a, "b": b, "bcast": bcast, "acc": acc, "phases": 0}, a.shape, dtypes.float32)

def elwsub(a, b, *, bcast:int|Broadcast=0, acc:bool=False) -> _OpVal:
  return _OpVal("elw", {"op": "sub", "a": a, "b": b, "bcast": bcast, "acc": acc, "phases": 0}, a.shape, dtypes.float32)

def elwmul(a, b, *, bcast:int|Broadcast=0, phases:int=0) -> _OpVal:
  return _OpVal("elw", {"op": "mul", "a": a, "b": b, "bcast": bcast, "acc": True, "phases": phases}, a.shape, dtypes.float32)

def pack(x:TileView, *, relu:bool=False, cols:int=16, fill:float=0.0, l1_acc:bool|Sym=False, untileize:bool=False) -> _OpVal:
  shp = (x.shape[-2], int(prod(x.shape[:-2])), 1, 16) if untileize else x.shape
  return _OpVal("pack", {"src": x, "relu": relu, "cols": cols, "fill": fill, "l1_acc": l1_acc, "untileize": untileize}, shp, x.dtype)

def share(src:TileView, group:Group) -> _OpVal:
  return _OpVal("share", {"src": src, "group": group}, src.shape, src.dtype)

def send(src:TileView, to:Sym|int, frm:Sym|int) -> _OpVal:
  return _OpVal("send", {"src": src, "to": to, "frm": frm}, src.shape, src.dtype)

def gather(src:TileView, to:Sym|int, count:Sym|int) -> _OpVal:
  return _OpVal("gather", {"src": src, "to": to, "count": count}, src.shape, src.dtype)

def exchange(src:TileView) -> _OpVal:
  return _OpVal("exchange", {"src": src}, src.shape, src.dtype)

def sfpu(fn:Callable[..., LaneExpr], *args:TileView|Sym|int|float, thread:int=MATH, span:int=1) -> _OpVal:
  largs: list[LaneExpr] = []
  vargs: list[View|Sym] = []
  shp = None
  for a in args:
    if isinstance(a, TileView):
      largs.append(LParam(len(vargs), a.dtype))
      vargs.append(a.v)
      if shp is None or int(prod(a.shape)) > int(prod(shp)): shp = a.shape
    elif isinstance(a, Sym):
      if isinstance(a, Const): largs.append(LConst(a.val, dtypes.int32))
      else:
        largs.append(LParam(len(vargs), dtypes.int32))
        vargs.append(a)
    elif isinstance(a, (int, float)):
      largs.append(LConst(a, dtypes.float32 if isinstance(a, float) else dtypes.int32))
    else: raise TypeError(f"unsupported sfpu arg {type(a).__name__}")
  expr = fn(*largs)
  return _OpVal("sfpu", {"expr": expr, "args": tuple(vargs), "thread": thread, "span": span}, shp, expr.dtype)

def dst_bcast(x:TileView, kind:Broadcast|str, *, row:int=0) -> _OpVal:
  k = kind.name if isinstance(kind, Broadcast) else kind
  return _OpVal("dst_bcast", {"src": x, "kind": k, "row": row}, x.shape, x.dtype)

def _reduce(x:TileView|DstExpr, op:str, *, axis:tuple[int, ...]=(1, 2), rows:int|None=None, thread:int=MATH) -> _OpVal:
  if isinstance(x, DstExpr): x = dst(x)
  nt, in_rows = (int(prod(x.shape[:-2])) if len(x.shape) > 2 else 1), int(x.shape[-2])
  out_rows = in_rows if rows is None else rows
  if nt > 1:
    tmp = dst(1, rows=in_rows, dtype=x.dtype)
    tmp[:] = sfpu(lambda v: functools.reduce(lambda a, b: (a + b) if op == "add" else a.maximum(b),
                                             (lreg_at(v, t_i) for t_i in range(nt))), x, thread=thread)
    x = tmp
  return _OpVal("dst_reduce", {"src": x, "op": op, "axis": axis, "thread": thread}, (1, out_rows, 16), x.dtype)

def reduce_sum(x:TileView|DstExpr, *, axis:tuple[int, ...]=(1, 2), rows:int|None=None, thread:int=MATH) -> _OpVal:
  return _reduce(x, "add", axis=axis, rows=rows, thread=thread)

def reduce_max(x:TileView|DstExpr, *, axis:tuple[int, ...]=(1, 2), rows:int|None=None, thread:int=MATH) -> _OpVal:
  return _reduce(x, "max", axis=axis, rows=rows, thread=thread)

def _math_wrap(fn:Callable[[LaneExpr], LaneExpr]):
  def wrapped(x):
    if isinstance(x, LaneExpr): return fn(x)
    if isinstance(x, (TileView, DstExpr)): return DstExpr("fn", (fn, x), dtypes.float32, x.shape)
    raise TypeError(f"expected TileView, DstExpr, or LaneExpr, got {type(x).__name__}")
  return wrapped

dsl_exp, dsl_exp2, dsl_log2 = _math_wrap(exp), _math_wrap(exp2), _math_wrap(log2)
dsl_sqrt, dsl_rsqrt, dsl_recip = _math_wrap(sqrt), _math_wrap(rsqrt), _math_wrap(recip)
dsl_sigmoid, dsl_tanh, dsl_silu, dsl_gelu = _math_wrap(sigmoid), _math_wrap(tanh), _math_wrap(silu), _math_wrap(gelu)
dsl_relu = _math_wrap(lambda v: v.maximum(0.0))

# **** Higher-level helpers & collectives ****

def grid_jobs(n:int, *, blk:int=1, row_balanced:bool=False):
  if n < 1 or blk < 1: raise ValueError("grid_jobs needs positive counts")
  t = _trace()
  nc = t.cores
  if nc is None:
    nc = min(grid().workers, n)
    if row_balanced:
      cols = next(k for k in range(max(1, nc // GRID_ROWS), 0, -1) if n % k == 0)
      nc = min(n, GRID_ROWS * cols)
    cores(nc)
  if not isinstance(nc, int): raise ValueError("grid_jobs requires a fixed core count")
  c, (base, more) = core_id(nc), divmod(n, nc)
  if row_balanced and nc > GRID_ROWS:
    cols, tail = divmod(nc, GRID_ROWS)
    if tail or n % cols: raise ValueError("row-balanced jobs require full columns divisible by job count")
    c = (GRID_ROWS - 1 - core_y()) * cols + core_x()
  for i in loop((c < more).where(base + 1, base)):
    yield (c + i * nc) * blk

def bcast_all(x:TileView) -> TileView:
  nc = _trace().cores
  if not isinstance(nc, int): raise ValueError("bcast_all needs a fixed integer core count")
  x[:] = share(x, mcast_all(nc, noc=1))
  return x

def ring_shift(src:TileView, step:int=1, *, dst_buf:TileView|None=None) -> TileView:
  """Shift L1 buffer around the active worker ring by `step` cores over NoC1."""
  nc = _trace().cores
  if not isinstance(nc, int) or nc < 1: raise ValueError("ring_shift needs a fixed core count")
  c = core_id(nc)
  to_c = (c + step) % nc
  fr_c = (c - step) % nc
  to = coord(to_c // GRID_ROWS, to_c % GRID_ROWS)
  frm = coord(fr_c // GRID_ROWS, fr_c % GRID_ROWS)
  if dst_buf is not None:
    dst_buf[:] = send(src, to, frm)
    return dst_buf
  return l1(send(src, to, frm))

def gemv_add(d:TileView, W:TileView, x:TileView, *, depth:int=4, phases:int=0):
  n_o, n_i = int(W.shape[0]), int(W.shape[1])
  xr = x.reshape(n_o, n_i, *x.shape[-2:])
  if n_o == 1:
    w = l1(W[0])
    for i in loop(n_i): d += mvmul(transpose(w[i]) if w.dtype in dtypes.bfps else w[i], xr[0, i], phases=phases)
  else:
    for o in loop(n_o):
      w = l1(W[o], depth=min(depth, n_o))
      for i in loop(n_i): d += mvmul(transpose(w[i]) if w.dtype in dtypes.bfps else w[i], xr[o, i], phases=phases)

def gemv(d:TileView, W:TileView, x:TileView, *, depth:int=4, phases:int=0):
  d[:] = 0
  gemv_add(d, W, x, depth=depth, phases=phases)

# **** @kernel decorator ****

@dataclass(frozen=True, slots=True)
class ArgSpec:
  """Parameter specification for compiling a @kernel without Tensor wrappers."""
  shape: tuple[int, ...]
  dtype: DType = dtypes.float32
  space: AddrSpace = AddrSpace.GLOBAL
  name: str = ""

class KernelDef:
  def __init__(self, fxn:Callable[..., None], *, cores:int|Callable[..., int|Sym]|None=None):
    self.fxn = fxn
    self.cores = cores
    self.sig = inspect.signature(fxn)
    self._cache: dict[tuple, Program] = {}

  def trace(self, *specs:ArgSpec|tuple[tuple[int, ...], DType]|int, **cfg) -> Kernel:
    params_ir: list[Buf|Var] = []
    call_args: list[Any] = []
    for slot, sp in enumerate(specs):
      if isinstance(sp, ArgSpec):
        b = Buf(slot + 1, sp.space, sp.dtype, sp.shape, name=sp.name or f"p{slot}", slot=slot)
        params_ir.append(b); call_args.append(TileView(b.view()))
      elif isinstance(sp, tuple) and len(sp) == 2:
        b = Buf(slot + 1, AddrSpace.GLOBAL, sp[1], tuple(sp[0]), name=f"p{slot}", slot=slot)
        params_ir.append(b); call_args.append(TileView(b.view()))
      elif isinstance(sp, int):
        v = Var(f"s{slot}", -(1 << 31), (1 << 31) - 1, "param", slot=slot)
        params_ir.append(v); call_args.append(v)
      else:
        raise TypeError(f"unsupported kernel arg spec {sp!r}")
    name = re.sub(r"\W+", "_", "_".join([self.fxn.__name__, *(str(v) for v in cfg.values())])).strip("_")
    tr = _Trace(name)
    _traces.append(tr)
    try:
      if self.cores is not None:
        tr.cores = self.cores(*call_args, **cfg) if callable(self.cores) else self.cores
      self.fxn(*call_args, **cfg)
    finally:
      _traces.pop()
    if len(tr.stack) != 1: raise SyntaxError(f"{name}: unclosed loop() or when()")
    if not tr.stack[0] or tr.cores is None: raise SyntaxError(f"{name}: needs at least one statement and cores()")
    return Kernel(name, tuple(params_ir), tr.cores, tr.stack[0], tuple(tr.bufs))

  def compile(self, *specs:ArgSpec|tuple[tuple[int, ...], DType]|int, l1_limit:int=L1_END, **cfg) -> Program:
    key = (specs, l1_limit, tuple(sorted(cfg.items())))
    if key not in self._cache:
      self._cache[key] = compile_tile_kernel(self.trace(*specs, **cfg), l1_limit=l1_limit)
    return self._cache[key]

  def assemble(self, *specs:ArgSpec|tuple[tuple[int, ...], DType]|int, l1_limit:int=L1_END, **cfg):
    return assemble_tile_kernel(self.trace(*specs, **cfg), l1_limit=l1_limit)

  def __call__(self, *args, **cfg):
    from tinybh.tensor import Tensor
    from tinybh.queue import CommandGraph
    if any(isinstance(a, Tensor) for a in args):
      specs = tuple(a.arg_spec() if isinstance(a, Tensor) else int(a) for a in args)
      card = next(a.card for a in args if isinstance(a, Tensor))
      prog = self.compile(*specs, l1_limit=card.l1_floor, **cfg)
      g = CommandGraph()
      g.exec(card, prog, [a.mem if isinstance(a, Tensor) else a for a in args])
      g.compile().run(wait=True)
      return prog
    return self.compile(*args, **cfg)

def kernel(fxn:Callable[..., None]|None=None, *, cores:int|Callable[..., int|Sym]|None=None):
  if fxn is None: return lambda f: KernelDef(f, cores=cores)
  return KernelDef(fxn, cores=cores)

# Friendly math aliases (work on both TileView/DstExpr and LaneExpr)
exp = dsl_exp; exp2 = dsl_exp2; log2 = dsl_log2; sqrt = dsl_sqrt; rsqrt = dsl_rsqrt; recip = dsl_recip
sigmoid = dsl_sigmoid; tanh = dsl_tanh; silu = dsl_silu; gelu = dsl_gelu; relu = dsl_relu
