"""Kernel compiler for Tenstorrent Blackhole: a @bh.kernel traces into the UIR (uir.py, a tinygrad UOp graph with logical
shapes), which lowers to one RV32IM + Tensix image per core of a Tensix worker (BRISC, NCRISC, TRISC0-2).

  uir.py        tracing: kernel code -> UOp graph (+ argument layouts and placement opts outside the graph)
  frontend.py   the AST rewrite that makes Python control flow in kernels trace into device loops
  ttops.py      the TT instructions as tinygrad UOps (CALL(NATIVE(TTOps.X, src0), ...)), src0 the graph op implemented
  lower.py      instruction selection, the split per core, linearize, then the emitters
  mops.py       the emitters' op records, decoded from each core's linear instructions
  alloc.py      L1 / Dst allocation
  rv.py         RV32IM assembler and per-core program emission
  noc.py, tensix.py, sfpu.py, sfpu_lat.py   NoC DMA, unpack / FPU / pack and SFPU emitters
  isa.py, cfg.py, listing.py   instruction encodings, Tensix config registers, disassembly

The previous compiler (a linear walk over a traced op stream) is at git tag legacy-compiler."""
import inspect, struct
from typing import Any
from ..helpers import debug
from . import frontend, isa, listing, mops, ttops, uir
from .uir import Kernel

class Program:
  """A compiled kernel: one RV32IM + Tensix image per core, the per-core op streams and the L1 / Dst layout. Made by the
  lowering; never touches a card. What the runtime (device.py, hcq.py) uses: images, layout.ctrl_bytes, params (name,
  offset, space), args_bytes, pack(), kernel.grid, name."""
  def __init__(self, kernel: Kernel, images: dict[str, bytes], layout, streams: dict[str, list], params: list[mops.Param],
               instructions: dict[str, list] | None = None):
    self.kernel, self.name, self.params = kernel, kernel.name, tuple(params)
    self.instructions = instructions or {}   # per core: the linear UOps (ttops instructions, scalars, RANGE / END)
    self.images, self.layout, self.streams = images, layout, streams
    self.args_bytes = max((p.offset + 8 for p in params), default=0)
    self.uses_remote_device = False   # read by device.py / hcq.py: no kernel op reaches another card's cores

  @property
  def nbytes(self) -> int: return sum(len(b) for b in self.images.values())

  def pack(self, bound: dict[str, Any]) -> bytes:
    block = bytearray(self.args_bytes)
    for p in self.params:
      v = bound[p.name]
      struct.pack_into("<Q", block, p.offset, (v & 0xFFFFFFFF) if p.space is mops.Space.ARG else v.addr)
    return bytes(block)

  def listing(self, level: int = 4, *, cores: int | None = None, color: bool | None = None) -> str:
    """DEBUG-style listing: 1 summary, 2 + the UIR, 3 + each core's ops, 4 + each core's disassembly."""
    return listing.format_kernel(self.kernel, self.streams, self.images, level, args_bytes=self.args_bytes, cores=cores, color=color)

  def ins(self, core: str) -> str:
    """One core's TT instructions (ttops.py) after the split and linearize: loops indented, scalars left out."""
    from tinygrad.uop.ops import Ops
    from .ttops import is_tt, render
    out, depth = [], 0
    for u in self.instructions.get(core, []):
      if u.op in (Ops.END, Ops.ENDIF): depth -= 1
      if u.op in (Ops.RANGE, Ops.IF, Ops.END, Ops.ENDIF): out.append("  " * depth + u.op.name.lower())
      elif is_tt(u): out.append("  " * depth + render(u))
      if u.op in (Ops.RANGE, Ops.IF): depth += 1
    return "\n".join(out)

  def asm(self, core: str | None = None, *, color: bool | None = None) -> str:
    """Disassembly (RV32IM + inline Tensix) of one core ("trisc1") or of all five."""
    roles = [core] if core else [r for r in mops.ROLES if self.images.get(r)]
    out = []
    for r in roles:
      if r not in mops.ROLES: raise ValueError(f"unknown core {r!r}; expected one of {mops.ROLES}")
      if len(roles) > 1: out.append(listing.colored(f"── {r.upper()} ──", bold=True, on=color))
      out += listing.disassemble(self.images.get(r, b""), color=color) + [""]
    return "\n".join(out).rstrip()

  def __str__(self) -> str: return self.listing(3)
  def __repr__(self) -> str:
    sizes = " ".join(f"{r} {len(self.images[r])}" for r in mops.ROLES if r in self.images)
    return f"<Program {self.name} {self.nbytes} B code ({sizes}), {self.args_bytes} B args>"

def compile(k: Kernel) -> Program:
  """Lower a traced kernel (lower.py) to one image per core. Cached on the kernel."""
  if getattr(k, "_program", None) is None:
    from .lower import lower
    imgs, lay, streams, params, ins = lower(k.sink, k.args)
    k._program = Program(k, imgs, lay, streams, params, ins)
    if (level := debug()) >= 1: print(k._program.listing(level))
  return k._program

class TracedKernel:
  """`@bh.kernel`: `fn(k, *runtime, **consts)`. Parameters before `*` are runtime (a tiled Buffer becomes a tensor, an int
  a u32 argument); keyword-only ones are compile-time constants. Python control flow in the body works on device values
  (frontend.py). Each new (grid, Buffer dtypes / layouts / shapes, constants) traces once; int values are not part of it."""
  def __init__(self, fn, grid: tuple[int, ...] | None):
    self.fn, self.grid, self.cache, self._body = fn, grid, {}, None
    self.sig = inspect.signature(fn)
    self.runtime = [p.name for p in list(self.sig.parameters.values())[1:] if p.kind is not p.KEYWORD_ONLY]

  def _bind(self, args, kw) -> tuple[dict[str, Any], dict[str, Any]]:
    ba = self.sig.bind(None, *args, **kw)
    ba.apply_defaults()
    vals = dict(list(ba.arguments.items())[1:])
    return {n: vals.pop(n) for n in self.runtime}, vals

  def trace(self, *args, grid=None, dev=None, **kw) -> Kernel:
    rt, consts = self._bind(args, kw)
    grid = self.grid if grid is None else grid
    if isinstance(grid, int): grid = (grid,)
    device = dev if dev is not None else next((v.device for v in rt.values() if hasattr(v, "device")), None)
    if grid is None and device is not None: grid = (device.cols, 10)
    workers = device.launch_grid(grid)[2] if device is not None else None
    key = (grid, workers, tuple(int if isinstance(v, int) else (v.host, v.dtype, getattr(v, "layout", None), v.shape) for v in rt.values()),
           tuple(consts.items()))
    if (k := self.cache.get(key)) is None:
      if self._body is None: self._body = frontend.rewrite(self.fn)
      k = Kernel(self.fn.__name__, grid, worker_count=workers)
      def arg(n, v):
        if isinstance(v, int): return k.arg_u32(n)
        if getattr(v, "layout", None) is None: raise NotImplementedError(f"{n}: untiled Buffer arguments")
        return k.tensor(n, v.dtype, v.layout, v.shape, host=v.host)
      with frontend.tracing(k): self._body(k, *[arg(n, v) for n, v in rt.items()], **consts)
      self.cache[key] = k
    return k

  def __call__(self, *args, dev=None, tag: str | None = None, profile: bool = False, grid=None, **kw):
    from ..device import launch
    k = self.trace(*args, grid=grid, dev=dev, **kw)
    return launch(compile(k), self._bind(args, kw)[0], dev=dev, tag=tag, profile=profile)

def kernel(fn=None, *, grid: tuple[int, ...] | int | None = None):
  """Decorator (`@bh.kernel` or `@bh.kernel(grid=...)`); see TracedKernel."""
  if isinstance(grid, int): grid = (grid,)
  return TracedKernel(fn, grid) if fn is not None else (lambda f: TracedKernel(f, grid))

__all__ = ["Kernel", "Program", "TracedKernel", "compile", "frontend", "isa", "kernel", "listing", "mops", "ttops", "uir"]
