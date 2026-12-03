"""Single-stream compiler for Tenstorrent Blackhole (1 Python IR -> 5 RV32IM + Tensix binaries)."""
import inspect, struct
from typing import Any
from .. import fw
from ..helpers import debug
from ..dtype import dtypes
from . import cfg, ir, isa, listing, noc, rv, sfpu, sfpu_lat, split, tensix
from .ir import Kernel, Rect
from .split import SplitProgram, dump_split, split_kernel

def _noc_clobbers(op) -> tuple[int, ...]:
  return (rv.RA, *noc.NOC_SCRATCH) if isinstance(op, (ir.DmaRd, ir.DmaWr, ir.DmaMcast, ir.DmaPut, ir.SyncAdd, ir.L1Copy)) else ()

def _leaves(ops):
  for op in ops:
    if isinstance(op, ir.Loop): yield from _leaves(op.body)
    elif isinstance(op, ir.If):
      yield from _leaves(op.then_body)
      yield from _leaves(op.else_body)
    else: yield op

def _compile(k: Kernel) -> tuple[dict[str, bytes], split.Layout, SplitProgram]:
  sp = split_kernel(k)
  lay = sp.layout
  images: dict[str, bytes] = {}

  # BRISC (NoC0) and NCRISC (NoC1)
  for role, niu in (("brisc", 0), ("ncrisc", 1)):
    ops = sp.streams[role]
    if not ops: continue
    has_noc = _uses_noc(ops)
    def _noc_lower(a, op, n=niu):
      if isinstance(op, (ir.DmaRd, ir.DmaWr)): noc.emit_dma(a, op, lay, n)
      elif isinstance(op, ir.DmaMcast): noc.emit_mcast(a, op, lay, n)
      elif isinstance(op, ir.DmaPut): noc.emit_dma_put(a, op, lay, n)
      elif isinstance(op, ir.SyncAdd): noc.emit_sync_add(a, op, lay, n)
      elif isinstance(op, ir.DmaWait): noc.emit_dma_wait(a, op, n)
      elif isinstance(op, ir.L1Copy): noc.emit_l1_copy(a, op, lay)
      else: raise NotImplementedError(f"{role} cannot emit {op}")
    images[role] = rv.emit_role(
      ops, lay, _noc_lower,
      prologue=(lambda a, n=niu: noc.emit_noc_init(a, n)) if has_noc else None,
      clobbers=_noc_clobbers,
      mmio_base=noc._noc_base(niu) if has_noc else None,
      role=role,
    )

  # TRISC0 (Unpacker)
  if sp.streams["trisc0"]:
    upk = tensix.UnpackEmitter(lay)
    images["trisc0"] = rv.emit_role(sp.streams["trisc0"], lay, upk.emit, mmio_base=fw.INSTRN_BUF,
                                    clobbers=lambda op: (rv.RA,) if isinstance(op, ir.Load) else (),
                                    flow=upk, role="trisc0")

  # TRISC1 (FPU + SFPU, fusing contiguous same-n SFPU runs into 32-lane REPLAY loops)
  if sp.streams["trisc1"]:
    fpu = tensix.FpuEmitter(lay, k.tile_rows)
    ve = sfpu.SfpuEmitter(lay, k.tile_rows)
    def _t1_seq(a, seq, i) -> int:
      op = seq[i]
      if (isinstance(op, ir.VBin) and op.op is ir.VecBin.MUL and op.n == 8 and isinstance(op.b, ir.DstBuf)
          and op.a.fmt is dtypes.fp32 and op.b.fmt is dtypes.fp32 and op.dst.fmt is dtypes.fp32
          and i + 1 < len(seq) and isinstance(red := seq[i + 1], ir.VTileReduce) and red.width == 32
          and red.src is op.dst and lay.dst_reads[op.dst.name] == 1):
        fpu.emit_prologue(a)
        fpu.st.misc.pop("mm_replay", None)
        ve.emit_tile_reduce(a, red, product=(op.a, op.b))
        return 2
      if not isinstance(seq[i], sfpu.FUSABLE_SFPU): return 0
      n, j = seq[i].n, i + 1
      sv0 = sfpu._op_sval(seq[i])
      while j < len(seq) and isinstance(seq[j], sfpu.FUSABLE_SFPU) and seq[j].n == n:
        sv = sfpu._op_sval(seq[j])
        if sv is not None:
          if sv0 is None: sv0 = sv
          elif sv.id != sv0.id: break
        j += 1
      fpu.emit_prologue(a)
      fpu.st.misc.pop("mm_replay", None)
      ve.emit_run(a, seq[i:j])
      return j - i
    def _t1_op(a, op):
      if isinstance(op, (ir.VReduce, ir.VBcast)):
        fpu.emit_prologue(a)
        fpu.st.misc.pop("mm_replay", None)
        ve.emit_collective(a, op)
      elif isinstance(op, ir.VTileReduce):
        fpu.emit_prologue(a)
        fpu.st.misc.pop("mm_replay", None)
        ve.emit_tile_reduce(a, op)
      elif isinstance(op, ir.VRelativeShift):
        fpu.emit_prologue(a)
        ve.emit_relative_shift(a, op)
      elif isinstance(op, ir.VColMask):
        fpu.emit_prologue(a)
        fpu.st.misc.pop("mm_replay", None)
        ve.emit_col_mask(a, op)
      elif isinstance(op, (ir.VColInsert, ir.VColBcast)):
        fpu.emit_prologue(a)
        fpu.st.misc.pop("mm_replay", None)
        ve.emit_column(a, op)
      else:
        fpu.emit(a, op)
    uses_exp = any(isinstance(op, ir.VUnary) and op.op is ir.VecUnary.EXP for op in _leaves(sp.streams["trisc1"]))
    images["trisc1"] = rv.emit_role(sp.streams["trisc1"], lay, _t1_op, lower_seq=_t1_seq, mmio_base=fw.INSTRN_BUF,
                                    prologue=ve.init_exp if uses_exp else None, flow=fpu, role="trisc1")

  # TRISC2 (Packer)
  if sp.streams["trisc2"]:
    pk = tensix.PackEmitter(lay)
    counts = {pk.pacr_count(op) for op in _leaves(sp.streams["trisc2"]) if isinstance(op, ir.Store)} - {1}
    if len(counts) == 1: pk.fixed_mop = counts.pop()
    images["trisc2"] = rv.emit_role(sp.streams["trisc2"], lay, pk.emit, prologue=pk.init_mop, mmio_base=fw.INSTRN_BUF,
                                    clobbers=lambda op: (rv.RA,) if isinstance(op, ir.Store) else (),
                                    flow=pk, role="trisc2")

  return images, lay, sp

class Program:
  """A compiled kernel: one RV32IM + Tensix image per core, the per-core op streams and the L1/Dst layout.
  Made by Kernel.compile(); never touches a card. Calling the Kernel uploads it to a device on first use."""
  def __init__(self, k: Kernel):
    self.kernel, self.name, self.params = k, k.name, tuple(k.params)
    self.images, self.layout, sp = _compile(k)
    self.streams: dict[str, list] = sp.streams
    self.args_bytes = max((p.offset + 8 for p in k.params), default=0)
    if self.args_bytes > fw.ARG_BYTES: raise ValueError(f"kernel {self.name} args ({self.args_bytes} B) exceed {fw.ARG_BYTES} B")
    self.uses_remote_device = self.layout.uses_remote_device
    self._pmap = {p.name: p for p in self.params}
    if (level := debug()) >= 1: print(self.listing(level))

  @property
  def nbytes(self) -> int: return sum(len(b) for b in self.images.values())

  def bind(self, *pos_args: Any, **kw_args: Any) -> dict[str, Any]:
    """Match call args to the kernel's params (by position, then name) and check their kinds."""
    if len(pos_args) > len(self.params): raise TypeError(f"{self.name}() takes {len(self.params)} arguments, got {len(pos_args)}")
    bound: dict[str, Any] = {p.name: v for p, v in zip(self.params, pos_args)}
    for name, v in kw_args.items():
      if name in bound: raise TypeError(f"{self.name}() got multiple values for argument {name!r}")
      if name not in self._pmap: raise TypeError(f"{self.name}() got unexpected argument {name!r}")
      bound[name] = v
    if missing := [p.name for p in self.params if p.name not in bound]:
      raise TypeError(f"{self.name}() missing required argument(s): {missing}")
    for p in self.params:
      v = bound[p.name]
      if p.space is ir.Space.ARG:
        if not isinstance(v, int): raise TypeError(f"{self.name}({p.name}): expected int, got {type(v).__name__}")
      elif not (hasattr(v, "addr") and hasattr(v, "host")):
        raise TypeError(f"{self.name}({p.name}): expected Buffer, got {type(v).__name__}")
      elif v.host != (p.space is ir.Space.HOST):
        raise TypeError(f"{self.name}({p.name}): expected a {'host' if p.space is ir.Space.HOST else 'DRAM'} Buffer")
      elif v.dtype is not p.fmt:
        raise TypeError(f"{self.name}({p.name}): expected a {p.fmt} Buffer, got {v.dtype}")
      elif p.shape is not None and tuple(v.shape) != p.shape:
        raise TypeError(f"{self.name}({p.name}): expected shape {p.shape}, got {tuple(v.shape)}")
    return bound

  def pack(self, bound: dict[str, Any]) -> bytes:
    block = bytearray(self.args_bytes)
    for p in self.params:
      v = bound[p.name]
      struct.pack_into("<Q", block, p.offset, (v & 0xFFFFFFFF) if p.space is ir.Space.ARG else v.addr)
    return bytes(block)

  def listing(self, level: int = 4, *, cores: int | None = None, color: bool | None = None) -> str:
    """DEBUG-style listing: 1 summary, 2 + traced IR, 3 + each core's IR, 4 + each core's disassembly."""
    return listing.format_kernel(self.kernel, self.streams, self.images, level, args_bytes=self.args_bytes, cores=cores,
                                 color=color)

  def asm(self, core: str | None = None, *, color: bool | None = None) -> str:
    """Disassembly (RV32IM + inline Tensix) of one core (Core.TRISC1 or "trisc1") or of all five."""
    roles = [core] if core else [r for r in ir.ROLES if self.images.get(r)]
    out = []
    for r in roles:
      if r not in ir.ROLES: raise ValueError(f"unknown core {r!r}; expected one of {ir.ROLES}")
      if len(roles) > 1: out.append(listing.colored(f"── {r.upper()} ──", bold=True, on=color))
      out += listing.disassemble(self.images.get(r, b""), color=color) + [""]
    return "\n".join(out).rstrip()

  def __str__(self) -> str: return self.listing(3)   # the IR; .asm() / .listing(4) for the machine code
  def __repr__(self) -> str:
    sizes = " ".join(f"{r} {len(self.images[r])}" for r in ir.ROLES if r in self.images)
    return f"<Program {self.name} {self.nbytes} B code ({sizes}), {self.args_bytes} B args>"

class TracedKernel:
  """`@bh.kernel`: `fn(k, *runtime, **consts)`. Parameters before `*` are runtime (a Buffer becomes a param, an int a u32
  arg); keyword-only ones are compile-time constants. Each new (grid, tile_rows, Buffer dtypes/shapes, constants) traces
  and compiles once."""
  def __init__(self, fn, grid: tuple[int, ...] | None, tile_rows: int):
    self.fn, self.grid, self.tile_rows, self.cache = fn, grid, tile_rows, {}
    self.sig = inspect.signature(fn)
    self.runtime = [p.name for p in list(self.sig.parameters.values())[1:] if p.kind is not p.KEYWORD_ONLY]

  def _bind(self, args, kw) -> tuple[dict[str, Any], dict[str, Any]]:
    ba = self.sig.bind(None, *args, **kw)
    ba.apply_defaults()
    vals = dict(list(ba.arguments.items())[1:])
    return {n: vals.pop(n) for n in self.runtime}, vals

  def trace(self, *args, grid=None, tile_rows=None, **kw) -> Kernel:
    rt, consts = self._bind(args, kw)
    grid, rows = self.grid if grid is None else grid, self.tile_rows if tile_rows is None else tile_rows
    key = (grid, rows, tuple(v if isinstance(v, int) else (v.host, v.dtype, tuple(v.shape)) for v in rt.values()),
           tuple(consts.items()))
    if (k := self.cache.get(key)) is None:
      k = self.cache[key] = Kernel(self.fn.__name__, grid, tile_rows=rows)
      vals = [k.arg_u32(n) if isinstance(v, int) else k.param(n, ir.Space.HOST if v.host else ir.Space.DRAM, v.dtype, v.shape)
              for n, v in rt.items()]
      self.fn(k, *vals, **consts)
    return k

  def __call__(self, *args, dev=None, tag: str | None = None, profile: bool = False, grid=None, tile_rows=None, **kw):
    from ..device import launch
    rt, _ = self._bind(args, kw)
    return launch(self.trace(*args, grid=grid, tile_rows=tile_rows, **kw).compile(), (), rt, dev=dev, tag=tag, profile=profile)

def kernel(fn=None, *, grid: tuple[int, ...] | None = (14, 10), tile_rows: int = 32):
  """Decorator (`@bh.kernel` or `@bh.kernel(grid=..., tile_rows=...)`); see TracedKernel."""
  return TracedKernel(fn, grid, tile_rows) if fn is not None else (lambda f: TracedKernel(f, grid, tile_rows))

def _uses_noc(ops: list) -> bool:
  return any(isinstance(op, (ir.DmaRd, ir.DmaWr, ir.DmaMcast, ir.DmaPut, ir.DmaWait)) or
             (isinstance(op, ir.SyncAdd) and op.remote is not None) for op in _leaves(ops))

__all__ = ["Kernel", "Program", "TracedKernel", "kernel", "Rect", "SplitProgram", "cfg", "dump_split", "ir", "isa", "listing", "noc", "rv", "sfpu", "sfpu_lat", "split",
           "split_kernel", "tensix"]
