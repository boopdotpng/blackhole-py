"""Single-stream compiler for Tenstorrent Blackhole (1 Python IR -> 5 RV32IM + Tensix binaries)."""
import inspect, struct
from typing import Any
from .. import fw
from ..helpers import debug
from ..dtype import dtypes
from . import cfg, frontend, ir, isa, listing, noc, rv, sfpu, sfpu_lat, split, tensix
from .ir import Kernel, Rect
from .split import SplitProgram, dump_split, split_kernel

def _noc_clobbers(op) -> tuple[int, ...]:
  calls = isinstance(op, (ir.DmaRd, ir.DmaWr, ir.DmaWait, ir.DmaMcast, ir.DmaPut, ir.L1Copy, ir.StreamFill)) or \
          (isinstance(op, ir.SyncAdd) and op.remote is not None)
  return noc.CALL_CLOBBERS if calls else ()

def _leaves(ops):
  for op in ops:
    if isinstance(op, ir.Loop): yield from _leaves(op.body)
    elif isinstance(op, ir.If):
      yield from _leaves(op.then_body)
      yield from _leaves(op.else_body)
    else: yield op

def _pinned(build) -> bytes:
  """Build an image twice: once to count its constants, once with the best ones pinned in free registers."""
  info: dict = {}
  img = build(info=info)
  if not (pins := rv.choose_pins(info)): return img
  return min(img, build(pins=pins), key=len)

def _compile(k: Kernel) -> tuple[dict[str, bytes], split.Layout, SplitProgram]:
  sp = split_kernel(k)
  lay = sp.layout
  images: dict[str, bytes] = {}

  # BRISC (NoC0) and NCRISC (NoC1)
  for role, niu in (("brisc", 0), ("ncrisc", 1)):
    ops = sp.streams[role]
    if not ops: continue
    has_noc = _uses_noc(ops)
    calls_fw = has_noc or any(_noc_clobbers(op) for op in _leaves(ops))
    def _noc_lower(a, op, n=niu):
      if isinstance(op, (ir.DmaRd, ir.DmaWr)): noc.emit_dma(a, op, lay, n)
      elif isinstance(op, ir.DmaMcast): noc.emit_mcast(a, op, lay, n)
      elif isinstance(op, ir.StreamFill): noc.emit_stream_fill(a, op, lay, n)
      elif isinstance(op, ir.DmaPut): noc.emit_dma_put(a, op, lay, n)
      elif isinstance(op, ir.SyncAdd): noc.emit_sync_add(a, op, lay, n)
      elif isinstance(op, ir.DmaWait): noc.emit_dma_wait(a, op, n)
      elif isinstance(op, ir.L1Copy): noc.emit_l1_copy(a, op, lay)
      else: raise NotImplementedError(f"{role} cannot emit {op}")
    images[role] = _pinned(lambda ops=ops, role=role, niu=niu, has_noc=has_noc, calls_fw=calls_fw, low=_noc_lower, **kw:
      rv.emit_role(ops, lay, low, prologue=(lambda a, n=niu: noc.emit_noc_init(a, n)) if has_noc else None,
                   clobbers=_noc_clobbers, role=role, calls_fw=calls_fw, **kw))

  # TRISC0 (Unpacker)
  if sp.streams["trisc0"]:
    def _t0(**kw):
      upk = tensix.UnpackEmitter(lay)
      return rv.emit_role(sp.streams["trisc0"], lay, upk.emit, mmio_base=fw.INSTRN_BUF,
                          clobbers=lambda op: (rv.RA,) if isinstance(op, ir.Load) else (), flow=upk, role="trisc0", **kw)
    images["trisc0"] = _pinned(_t0)

  # TRISC1 (FPU + SFPU, fusing contiguous same-n SFPU runs into 32-lane REPLAY loops)
  if sp.streams["trisc1"]:
    def _t1(**kw):
      fpu = tensix.FpuEmitter(lay, k.tile_rows)
      ve = sfpu.SfpuEmitter(lay, k.tile_rows, fpu.st)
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
        elif isinstance(op, (ir.VRowReduce, ir.VExpand)):
          fpu.emit_prologue(a)
          fpu.st.misc.pop("mm_replay", None)
          (ve.emit_row_reduce if isinstance(op, ir.VRowReduce) else ve.emit_expand)(a, op)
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
      return rv.emit_role(sp.streams["trisc1"], lay, _t1_op, lower_seq=_t1_seq, mmio_base=fw.INSTRN_BUF,
                          prologue=ve.init_exp if uses_exp else None, flow=fpu, role="trisc1", **kw)
    images["trisc1"] = _pinned(_t1)

  # TRISC2 (Packer)
  if sp.streams["trisc2"]:
    def _t2(**kw):
      pk = tensix.PackEmitter(lay)
      counts = {pk.pacr_count(op) for op in _leaves(sp.streams["trisc2"]) if isinstance(op, ir.Store)} - {1}
      if len(counts) == 1: pk.fixed_mop = counts.pop()
      return rv.emit_role(sp.streams["trisc2"], lay, pk.emit, prologue=pk.init_mop, mmio_base=fw.INSTRN_BUF,
                          clobbers=lambda op: (rv.RA,) if isinstance(op, ir.Store) else (), flow=pk, role="trisc2", **kw)
    images["trisc2"] = _pinned(_t2)

  return images, lay, sp

class Program:
  """A compiled kernel: one RV32IM + Tensix image per core, the per-core op streams and the L1/Dst layout.
  Made by Kernel.compile(); never touches a card. Calling the Kernel uploads it to a device on first use."""
  def __init__(self, k: Kernel):
    self.kernel, self.name, self.params = k, k.name, tuple(k.params)
    self.images, self.layout, sp = _compile(k)
    self.streams: dict[str, list] = dict(sp.streams)
    self.args_bytes = max((p.offset + 8 for p in k.params), default=0)
    if self.args_bytes > fw.ARG_BYTES: raise ValueError(f"kernel {self.name} args ({self.args_bytes} B) exceed {fw.ARG_BYTES} B")
    self.uses_remote_device = self.layout.uses_remote_device
    if (level := debug()) >= 1: print(self.listing(level))

  @property
  def nbytes(self) -> int: return sum(len(b) for b in self.images.values())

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
  arg); keyword-only ones are compile-time constants. The body's `if` / `for i in range(...)` / comparisons / and / or
  / not work on device values (frontend.py). Each new (grid, tile_rows, Buffer dtypes, constants) traces and compiles
  once; shapes of tiled Buffers are part of the key (kernels see them), int values and untiled shapes are not."""
  def __init__(self, fn, grid: tuple[int, ...] | None, tile_rows: int):
    self.fn, self.grid, self.tile_rows, self.cache, self._body = fn, grid, tile_rows, {}, None
    self.sig = inspect.signature(fn)
    self.runtime = [p.name for p in list(self.sig.parameters.values())[1:] if p.kind is not p.KEYWORD_ONLY]

  def _bind(self, args, kw) -> tuple[dict[str, Any], dict[str, Any]]:
    ba = self.sig.bind(None, *args, **kw)
    ba.apply_defaults()
    vals = dict(list(ba.arguments.items())[1:])
    return {n: vals.pop(n) for n in self.runtime}, vals

  def trace(self, *args, grid=None, tile_rows=None, dev=None, **kw) -> Kernel:
    rt, consts = self._bind(args, kw)
    grid, rows = self.grid if grid is None else grid, self.tile_rows if tile_rows is None else tile_rows
    if isinstance(grid, int): grid = (grid,)
    device = dev if dev is not None else next((v.device for v in rt.values() if hasattr(v, "device")), None)
    if grid is None and device is not None: grid = (device.cols, 10)
    workers = device.launch_grid(grid)[2] if device is not None else None
    key = (grid, workers, rows, tuple(int if isinstance(v, int) else (v.host, v.dtype, getattr(v, "layout", None),
                                      v.shape if getattr(v, "layout", None) is not None else None) for v in rt.values()),
           tuple(consts.items()))
    if (k := self.cache.get(key)) is None:
      if self._body is None: self._body = frontend.rewrite(self.fn)
      k = Kernel(self.fn.__name__, grid, tile_rows=rows, worker_count=workers)
      with frontend.tracing(k): self._body(k, *[k.arg_u32(n) if isinstance(v, int) else
                                                k.tensor(n, v.dtype, v.layout, v.shape) if getattr(v, "layout", None) is not None else
                                                k.param(n, ir.Space.HOST if v.host else ir.Space.DRAM, v.dtype)
                                                for n, v in rt.items()], **consts)
      self.cache[key] = k
    return k

  def __call__(self, *args, dev=None, tag: str | None = None, profile: bool = False, grid=None, tile_rows=None, **kw):
    from ..device import launch
    k = self.trace(*args, grid=grid, tile_rows=tile_rows, dev=dev, **kw)
    return launch(k.compile(), self._bind(args, kw)[0], dev=dev, tag=tag, profile=profile)

def kernel(fn=None, *, grid: tuple[int, ...] | int | None = None, tile_rows: int = 32):
  """Decorator (`@bh.kernel` or `@bh.kernel(grid=..., tile_rows=...)`); see TracedKernel."""
  if isinstance(grid, int): grid = (grid,)
  return TracedKernel(fn, grid, tile_rows) if fn is not None else (lambda f: TracedKernel(f, grid, tile_rows))

def _uses_noc(ops: list) -> bool:
  return any(isinstance(op, (ir.DmaRd, ir.DmaWr, ir.DmaMcast, ir.DmaPut, ir.DmaWait, ir.StreamFill)) or
             (isinstance(op, ir.SyncAdd) and op.remote is not None) for op in _leaves(ops))

__all__ = ["Kernel", "Program", "TracedKernel", "kernel", "frontend", "Rect", "SplitProgram", "cfg", "dump_split", "ir", "isa", "listing", "noc", "rv", "sfpu", "sfpu_lat", "split",
           "split_kernel", "tensix"]
