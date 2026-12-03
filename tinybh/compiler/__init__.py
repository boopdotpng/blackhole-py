"""Single-stream compiler for Tenstorrent Blackhole (1 Python IR -> 5 RV32IM + Tensix binaries)."""
from .. import fw
from ..dtype import dtypes
from . import cfg, ir, isa, listing, noc, rv, sfpu, sfpu_lat, split, tensix
from .ir import Kernel, Rect
from .split import SplitProgram, dump_split, split_kernel

def _noc_clobbers(op) -> tuple[int, ...]:
  return (rv.RA, *noc.NOC_SCRATCH) if isinstance(op, (ir.DmaRd, ir.DmaWr, ir.DmaMcast, ir.DmaPut, ir.SyncAdd, ir.L1Copy, ir.L1Zero)) else ()

def _leaves(ops):
  for op in ops:
    if isinstance(op, ir.Loop): yield from _leaves(op.body)
    elif isinstance(op, ir.If):
      yield from _leaves(op.then_body)
      yield from _leaves(op.else_body)
    else: yield op

def compile_with_layout(k: Kernel) -> tuple[dict[str, bytes], split.Layout]:
  """Compile a single-stream BHTPU Kernel into ({role: rv32_bytes}, Layout)."""
  images, lay, _ = compile_split(k)
  return images, lay

def compile_split(k: Kernel) -> tuple[dict[str, bytes], split.Layout, SplitProgram]:
  """compile_with_layout, also returning the per-core op streams (for listings)."""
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
      elif isinstance(op, ir.L1Zero): noc.emit_l1_zero(a, op, lay)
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
                                    on_cf=upk.st.invalidate, on_loop=upk.hoist_loop, role="trisc0")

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
                                    prologue=ve.init_exp if uses_exp else None, on_cf=fpu.st.invalidate, on_loop=fpu.hoist_loop, role="trisc1")

  # TRISC2 (Packer)
  if sp.streams["trisc2"]:
    pk = tensix.PackEmitter(lay)
    counts = {pk.pacr_count(op) for op in _leaves(sp.streams["trisc2"]) if isinstance(op, ir.Store)} - {1}
    if len(counts) == 1: pk.fixed_mop = counts.pop()
    images["trisc2"] = rv.emit_role(sp.streams["trisc2"], lay, pk.emit, prologue=pk.init_mop, mmio_base=fw.INSTRN_BUF,
                                    clobbers=lambda op: (rv.RA,) if isinstance(op, ir.Store) else (),
                                    on_cf=pk.st.invalidate, on_loop=pk.hoist_loop, role="trisc2")

  return images, lay, sp

def compile(k: Kernel) -> dict[str, bytes]:
  """Compile a single-stream BHTPU Kernel into {role: rv32_bytes} ready for Device.run() / fw.pack_kernel()."""
  return compile_with_layout(k)[0]

def _uses_noc(ops: list) -> bool:
  return any(isinstance(op, (ir.DmaRd, ir.DmaWr, ir.DmaMcast, ir.DmaPut, ir.DmaWait)) or
             (isinstance(op, ir.SyncAdd) and op.remote is not None) for op in _leaves(ops))

__all__ = ["Kernel", "Rect", "SplitProgram", "cfg", "compile", "compile_split", "compile_with_layout", "dump_split", "ir", "isa", "listing", "noc", "rv", "sfpu", "sfpu_lat", "split",
           "split_kernel", "tensix"]
