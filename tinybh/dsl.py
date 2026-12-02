"""Pallas/NKI-style traced Python DSL for writing Blackhole kernels without AST parsing."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import builtins, inspect, struct
from typing import TYPE_CHECKING, Any, Callable, Sequence, get_type_hints
from . import compiler, fw
from .compiler import ir
from .compiler.ir import (Axis, Broadcast, Cmp, DstBuf, DstMode, FpuOp, Kernel, L1Buf, Param, Rect, Reduce,
                          SFlag, SVal, Scalar, Space, SrcReg, VecBin, VecSrc, VecUnary, WaitMode)
from .dtype import DType, dtypes
from .symbolic import BufVar, SymInt

if TYPE_CHECKING:
  from .device import Buffer, Device, Event
  from .pci import Core, CoreRect

_ACTIVE_KERNEL: ContextVar[Kernel | None] = ContextVar("tinybh_active_kernel", default=None)

def _k() -> Kernel:
  k = _ACTIVE_KERNEL.get()
  if k is None: raise RuntimeError("tinybh kernel ops must run inside trace() or dev.compile()")
  return k

# ---- Parameter annotations for traced kernel functions (real types for ty/mypy/pyright) ----

class _ParamSpec:
  __slots__ = ("space", "dtype")
  def __init__(self, space: Space, dtype: DType): self.space, self.dtype = space, dtype
  def __repr__(self) -> str: return f"{self.space.name}[{self.dtype}]"

class DRAM(Param):
  """Type annotation for a DRAM Buffer parameter in a traced kernel (`x: DRAM`)."""
  _space = Space.DRAM
  def __class_getitem__(cls, dtype: DType) -> _ParamSpec:
    if not isinstance(dtype, DType): raise TypeError(f"expected a DType (e.g. dtypes.bf16), got {dtype!r}")
    return _ParamSpec(Space.DRAM, dtype)

class Host(Param):
  """Type annotation for a pinned Host Buffer parameter in a traced kernel (`table: Host`)."""
  _space = Space.HOST
  def __class_getitem__(cls, dtype: DType) -> _ParamSpec:
    if not isinstance(dtype, DType): raise TypeError(f"expected a DType (e.g. dtypes.u32), got {dtype!r}")
    return _ParamSpec(Space.HOST, dtype)

class U32(SVal):
  """Type annotation for a 32-bit scalar kernel argument (`n: U32`)."""
  _space = Space.ARG

# ---- Core identity proxy ----

class _CoreProxy:
  @property
  def x(self) -> SVal: return _k().core_x
  @property
  def y(self) -> SVal: return _k().core_y
  @property
  def id(self) -> SVal: return _k().core_id
  @property
  def grid_x(self) -> SVal: return _k().grid_x
  @property
  def grid_y(self) -> SVal: return _k().grid_y

core = _CoreProxy()

# ---- Declarations & structured control flow ----

def l1(nbytes: int, *, depth: int = 1, grid: bool = False, at: int | None = None, name: str | None = None) -> L1Buf:
  return _k().l1(nbytes, depth=depth, grid=grid, at=at, name=name)

def dst(faces: int, *, base: int | None = None, dtype: DType = dtypes.fp32, name: str | None = None) -> DstBuf:
  return _k().dst(faces, base=base, fmt=dtype, name=name)

def zeros(faces: int, *, base: int | None = None, dtype: DType = dtypes.fp32, name: str | None = None) -> DstBuf:
  d = _k().dst(faces, base=base, fmt=dtype, name=name)
  _k().zero(d)
  return d

def sflag(count: int = 1, *, grid: bool = False, at: int | None = None, name: str | None = None) -> SFlag:
  return _k().sflag(count, grid=grid, at=at, name=name)

def loop(start: Scalar, end: Scalar, step: int = 1, name: str = ""):
  return _k().loop(start, end, step, name)

def if_(cond: SVal): return _k().if_(cond)
def else_(if_node: ir.If): return _k().else_(if_node)
def dst_scope(mode: DstMode = DstMode.DOUBLE): return _k().dst_scope(mode)

# ---- Scalar & DMA & Sync ----

def imm(val: int, name: str = "") -> SVal: return _k().imm(val, name)
def sld(buf: L1Buf, off: Scalar = 0, name: str = "") -> SVal: return _k().sld(buf, off, name, width=32)
def sld16(buf: L1Buf, off: Scalar = 0, name: str = "") -> SVal: return _k().sld(buf, off, name, width=16)
def sst(buf: L1Buf, off: Scalar, val: Scalar, *, role: ir.Role = "brisc"): return _k().sst(buf, off, val, width=32, role=role)
def sst16(buf: L1Buf, off: Scalar, val: Scalar, *, role: ir.Role = "brisc"): return _k().sst(buf, off, val, width=16, role=role)

def dma_read(l1_buf: L1Buf, ext: Param, nbytes: Scalar, *, l1_off: Scalar = 0, ext_off: Scalar = 0, stride=None, noc: int = 0,
             tid: Scalar | None = None):
  """Read nbytes into L1. Synchronous by default; with tid (a NoC transaction id in 3..15, may be runtime) the read is
  only issued, and dma_wait(tid) waits for every read issued with that id (grid buffers only: sync is manual)."""
  return _k().dma_rd(l1_buf, ext, nbytes, l1_off=l1_off, ext_off=ext_off, stride=stride, noc=noc, tid=tid)

def dma_wait(tid: Scalar, *, noc: int = 0): return _k().dma_wait(tid, noc=noc)

def dma_write(ext: Param, l1_buf: L1Buf, nbytes: Scalar, *, ext_off: Scalar = 0, l1_off: Scalar = 0, stride=None, noc: int = 1):
  return _k().dma_wr(ext, l1_buf, nbytes, ext_off=ext_off, l1_off=l1_off, stride=stride, noc=noc)

def dma_mcast(l1_dst: L1Buf, l1_src: L1Buf, rect: Rect, nbytes: Scalar, flag: SFlag, val: Scalar, *, noc: int = 0,
              include_self: bool = True, off: Scalar = 0, idx: Scalar = 0, dst_off: Scalar | None = None):
  return _k().dma_mcast(l1_dst, l1_src, rect, nbytes, flag, val, noc=noc, include_self=include_self, off=off, idx=idx,
                        dst_off=dst_off)

def sync_set(flag: SFlag, val: Scalar, idx: Scalar = 0, *, role: ir.Role = "brisc"):
  return _k().sync_set(flag, val, idx, role=role)
def sync_add(flag: SFlag, delta: Scalar = 1, *, idx: Scalar = 0, remote=None, noc: int = 1):
  """flag[idx] += delta locally (BRISC) or, with remote=(x, y), as a NoC atomic on that worker (NCRISC on NoC1, or BRISC
  on NoC0 with noc=0)."""
  return _k().sync_add(flag, delta, idx=idx, remote=remote, noc=noc)
def wait(flag: SFlag, val: Scalar, *, idx: Scalar = 0, mode: WaitMode = WaitMode.GE, role: ir.Role | None = None):
  """Spin until flag[idx] reaches val. Every role waits (ordering all later work) unless role names a single one."""
  return _k().wait(flag, val, idx=idx, mode=mode, role=role)

# ---- L1 <-> Register <-> Register ----

def load(l1_buf: L1Buf, fmt: DType = dtypes.bf16, *, faces: int | None = None, off: Scalar = 0,
         xpose: bool = False, stride: Scalar = 0, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  if out is None:
    if faces is None: raise ValueError("load() needs faces= when out= is not given")
    out = k.dst(faces)
  k.ld(out, l1_buf, fmt=fmt, n=faces, off=off, xpose=xpose, stride=stride)
  return out

def load_srca(l1_buf: L1Buf, fmt: DType, faces: int, *, off: Scalar = 0, xpose: bool = False, stride: Scalar = 0):
  return _k().ld(SrcReg.A, l1_buf, fmt=fmt, n=faces, off=off, xpose=xpose, stride=stride)

def load_srcb(l1_buf: L1Buf, fmt: DType, faces: int, *, off: Scalar = 0, stride: Scalar = 0):
  return _k().ld(SrcReg.B, l1_buf, fmt=fmt, n=faces, off=off, stride=stride)

def store(l1_buf: L1Buf, src: DstBuf, fmt: DType = dtypes.bf16, *, faces: int | None = None, off: Scalar = 0,
          acc: bool = False, untilize: bool = False, datums: Scalar | None = None):
  return _k().st(l1_buf, src, fmt=fmt, n=faces, off=off, acc=acc, untilize=untilize, datums=datums)

def mov(target: DstBuf | SrcReg, src: DstBuf | SrcReg, faces: int | None = None):
  return _k().mov(target, src, faces)

# ---- Matrix / FPU ----

def zero(d: DstBuf, faces: int | None = None): return _k().zero(d, faces)

def mvmul(acc: DstBuf, bm: int, bn: int, *, a: tuple[L1Buf, Scalar, DType] | None = None,
          b: tuple[L1Buf, Scalar, DType] | None = None, fid: int | None = None,
          keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False) -> DstBuf:
  _k().mvmul(acc, bm, bn, a=a, b=b, fid=fid, keep_a=keep_a, keep_b=keep_b, xpose_a=xpose_a)
  return acc

def mvmul_tile(acc: DstBuf, *, a: tuple[L1Buf, Scalar, DType] | None = None,
               b: tuple[L1Buf, Scalar, DType] | None = None, fid: int | None = None,
               keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False) -> DstBuf:
  _k().mvmul_tile(acc, a=a, b=b, fid=fid, keep_a=keep_a, keep_b=keep_b, xpose_a=xpose_a)
  return acc

def fpu_elw(op: FpuOp, target: DstBuf, *, faces: int | None = None, bcast: Broadcast = Broadcast.NONE,
            acc: bool = False, keep_a: bool = False, keep_b: bool = False) -> DstBuf:
  _k().fpu_elw(op, target, faces, bcast=bcast, acc=acc, keep_a=keep_a, keep_b=keep_b)
  return target

# ---- Vector / SFPU ----

def _unary(op: VecUnary, x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vunary(op, res, x, x.faces)
  return res

def _binary(op: VecBin, a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(a.faces, fmt=a.fmt) if out is None else out
  k.vbin(op, res, a, b, a.faces)
  return res

def vimm(val: float | int | SVal, faces: int, *, dtype: DType = dtypes.fp32, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(faces, fmt=dtype) if out is None else out
  k.vimm(res, val, faces, dtype)
  return res

def exp(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.EXP, x, out)
def rcp(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.RCP, x, out)
def rsqrt(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.RSQRT, x, out)
def sqrt(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.SQRT, x, out)
def vabs(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.ABS, x, out)
def neg(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.NEG, x, out)
def rnd_bf16(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.RND_BF16, x, out)
def cast_f32(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.CAST_F32, x, out)

def sigmoid(x: DstBuf) -> DstBuf: return rcp(1.0 + exp(minimum(-x, 80.0)))
def tanh(x: DstBuf) -> DstBuf: return 1.0 - 2.0 * rcp(1.0 + exp(minimum(x * 2.0, 80.0)))

def maximum(a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf: return _binary(VecBin.MAX, a, b, out)
def minimum(a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf: return _binary(VecBin.MIN, a, b, out)

def mad(a: DstBuf, b: DstBuf, c: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(a.faces, fmt=a.fmt) if out is None else out
  k.vmad(res, a, b, c, a.faces)
  return res

def where(cmp: Cmp, lhs: DstBuf, rhs: VecSrc, t: VecSrc, f: VecSrc, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(lhs.faces, fmt=lhs.fmt) if out is None else out
  k.vsel(res, cmp, lhs, rhs, t, f, lhs.faces)
  return res

def reduce_sum(x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vreduce(Reduce.ADD, axis, res, x, x.faces)
  return res

def reduce_max(x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vreduce(Reduce.MAX, axis, res, x, x.faces)
  return res

def tile_sum(x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(8, fmt=x.fmt) if out is None else out
  k.vtile_reduce(Reduce.ADD, 32, res, x)
  return res

def tile_max(x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(8, fmt=x.fmt) if out is None else out
  k.vtile_reduce(Reduce.MAX, 32, res, x)
  return res

def face_sum(x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(8, fmt=x.fmt) if out is None else out
  k.vtile_reduce(Reduce.ADD, 16, res, x)
  return res

def col_mask(x: DstBuf, cmp: Cmp, bound: Scalar, fill: float = float("-inf"), *, causal: bool = False) -> DstBuf:
  _k().vcol_mask(x, cmp, bound, fill, causal=causal)
  return x

def bcast(x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vbcast(axis, res, x, x.faces)
  return res

# ---- Tracing a plain Python function into an IR Kernel ----

@contextmanager
def build_kernel(name: str = "kernel", grid: tuple[int, ...] | None = (14, 10)):
  """Context manager that activates a Kernel for module-level DSL ops."""
  k = Kernel(name, grid)
  tok = _ACTIVE_KERNEL.set(k)
  try: yield k
  finally: _ACTIVE_KERNEL.reset(tok)

def _resolve_spec(ann: Any) -> _ParamSpec | None:
  if isinstance(ann, _ParamSpec): return ann
  if ann is DRAM: return _ParamSpec(Space.DRAM, dtypes.fp32)
  if ann is Host: return _ParamSpec(Space.HOST, dtypes.u32)
  if ann is U32: return _ParamSpec(Space.ARG, dtypes.u32)
  return None

def trace(fn: Callable[..., Any], *, grid: tuple[int, ...] | None = None, name: str | None = None, **consts: Any) -> Kernel:
  """Trace a plain Python kernel function into an IR Kernel (zero AST parsing).
  Annotated DRAM/Host/U32 parameters become kernel args; keyword constants specialize the kernel."""
  sig = inspect.signature(fn)
  try: hints = get_type_hints(fn)
  except Exception: hints = fn.__annotations__

  fn_name = getattr(fn, "__name__", "kernel")
  k = Kernel(name or fn_name, grid)
  tok = _ACTIVE_KERNEL.set(k)
  try:
    call_args: list[Any] = []
    call_kwargs: dict[str, Any] = {}
    used_consts: set[str] = set()
    for pname, p in sig.parameters.items():
      spec = _resolve_spec(hints.get(pname, p.annotation))
      if spec is not None:
        if pname in consts: raise TypeError(f"{fn_name}(): runtime parameter {pname!r} cannot be passed as a compile-time constant")
        val: Any = k.arg_u32(pname) if spec.space is Space.ARG else k.param(pname, spec.space, spec.dtype)
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD): call_args.append(val)
        else: call_kwargs[pname] = val
      elif pname in consts:
        used_consts.add(pname)
        if p.kind is inspect.Parameter.POSITIONAL_ONLY: call_args.append(consts[pname])
        else: call_kwargs[pname] = consts[pname]
      elif p.default is not inspect.Parameter.empty:
        continue
      else:
        raise TypeError(f"{fn_name}(): missing compile-time constant {pname!r} (or annotate with DRAM/Host/U32)")
    if extra := set(consts) - used_consts:
      raise TypeError(f"{fn_name}(): unexpected compile-time constant(s): {sorted(extra)}")
    fn(*call_args, **call_kwargs)
  finally:
    _ACTIVE_KERNEL.reset(tok)
  return k

# ---- Compiled executable kernel bound to a Device ----

class CompiledKernel:
  """Compiled 5-core program uploaded once to a Device; callable in both eager mode and inside `with dev.graph():`."""
  def __init__(self, device: Device, kernel: Kernel, *, cores: Sequence[Core | CoreRect] | None = None):
    self.device = device
    self.kernel = kernel
    self.name = kernel.name
    self.params = tuple(kernel.params)
    self._param_map = {p.name: p for p in self.params}
    self.images, self.layout = compiler.compile_with_layout(kernel)
    self.ctrl_bytes = self.layout.ctrl_bytes
    self.prog_addr, self.prog_bytes, self.prog_key = device.upload_program(self.images, ctrl_bytes=self.ctrl_bytes)
    self.cores = self._resolve_cores(device, kernel.grid, cores)
    self.args_bytes = builtins.max((p.offset + 8 for p in self.params), default=0)
    if self.args_bytes > fw.ARG_BYTES: raise ValueError(f"kernel {self.name} args ({self.args_bytes} B) exceed {fw.ARG_BYTES} B")

  @staticmethod
  def _resolve_cores(device: Device, grid: tuple[int, ...] | None,
                     cores: Sequence[Core | CoreRect] | None) -> Sequence[Core | CoreRect] | None:
    if cores is not None: return cores
    if grid is None: return None
    if len(grid) == 1:
      n = grid[0]
      if not 1 <= n <= len(device.workers): raise ValueError(f"grid ({n},) exceeds {len(device.workers)} workers")
      return device.workers[:n]
    if len(grid) == 2:
      gx, gy = grid
      if gx == device.cols and gy == 10: return None  # full grid (138 workers on P150 / 118 on P100a)
      return device.worker_grid(gx, gy)
    raise ValueError(f"unsupported grid shape {grid!r}")

  def bind(self, *pos_args: Any, **kw_args: Any) -> tuple[bytes, list[tuple[int, SymInt | BufVar, bool]]]:
    """Pack concrete args into a 128B-compatible byte block + collect symbolic patches `(byte_off, expr, is_u64)`."""
    if len(pos_args) > len(self.params):
      raise TypeError(f"{self.name}() takes {len(self.params)} arguments, got {len(pos_args)}")
    bound: dict[str, Any] = {}
    for p, v in zip(self.params, pos_args): bound[p.name] = v
    for k, v in kw_args.items():
      if k in bound: raise TypeError(f"{self.name}() got multiple values for argument {k!r}")
      if k not in self._param_map: raise TypeError(f"{self.name}() got unexpected argument {k!r}")
      bound[k] = v
    if missing := [p.name for p in self.params if p.name not in bound]:
      raise TypeError(f"{self.name}() missing required argument(s): {missing}")

    block = bytearray(self.args_bytes)
    patches: list[tuple[int, SymInt | BufVar, bool]] = []
    for p in self.params:
      v = bound[p.name]
      if p.space is Space.ARG:
        if isinstance(v, SymInt):
          patches.append((p.offset, v, False))
        elif isinstance(v, int):
          struct.pack_into("<Q", block, p.offset, v & 0xFFFFFFFF)
        else:
          raise TypeError(f"{self.name}({p.name}): expected int or Variable, got {type(v).__name__}")
      else:
        want_host = p.space is Space.HOST
        if isinstance(v, BufVar):
          if v.host != want_host:
            raise TypeError(f"{self.name}({p.name}): expected a {'host' if want_host else 'DRAM'} BufVar")
          patches.append((p.offset, v, True))
        elif hasattr(v, "addr") and hasattr(v, "host"):
          buf: Buffer = v
          if buf.host != want_host:
            raise TypeError(f"{self.name}({p.name}): expected a {'host' if want_host else 'DRAM'} Buffer")
          if buf.device is not self.device:
            raise ValueError(f"{self.name}({p.name}): Buffer belongs to another Device")
          struct.pack_into("<Q", block, p.offset, buf.addr)
        else:
          raise TypeError(f"{self.name}({p.name}): expected Buffer or BufVar, got {type(v).__name__}")
    return bytes(block), patches

  def __call__(self, *args: Any, cores: Sequence[Core | CoreRect] | None = None, **kwargs: Any) -> Event:
    from .device import Event
    block, patches = self.bind(*args, **kwargs)
    target_cores = self.cores if cores is None else cores
    if self.device._capture is not None:
      self.device._capture.record(self, block, patches, target_cores)
      return Event(self.device, 0)
    if patches:
      raise TypeError(f"symbolic arguments {[e for _, e, _ in patches]} can only be passed inside `with dev.graph():`")
    return self.device._launch_compiled(self, block, target_cores)
