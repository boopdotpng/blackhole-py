"""Lowering: from traced ops to five scheduled instruction streams.

select   turns each TRISC op into an instruction plan (config writes, base addresses, Tensix words).
place    ties values that can share storage, assigns Dst rows and L1 bytes, then schedules
         the handshakes two processes need whenever they touch the same slot.
split    projects the ops onto the five processes and gives every handshake a channel.
"""
from __future__ import annotations
import functools, itertools, struct
from collections import defaultdict
from dataclasses import dataclass, fields, replace
from itertools import count
from math import ceil, prod
from typing import Any
from tinybh.runtime.abi import DST_F32_FACES
from tinybh.autogen import cfg, tensix as tt
from tinygrad.dtype import DType, dtypes
from tinybh.helpers import round_up
from tinybh.runtime.abi import CTRL_MAX, DATA_BASE, KERNEL_CTRL, NOC_QUEUE_DEPTH, L1Overflow
from . import sfpu as lr
from .ir import MATH, PACK, ROLES, TX, UNPACK, Base, Bcast, DstCoord, Lanes, MemRef, Multicast, Op, Pack, ProgramIndex, Reduce, Region, Row, Scalar, Stack, Val
from .ir import BRISC, NCRISC, Barrier, Gather, Port, Push, RemoteRead, Route, Send, Shuffle, Store, has_param, load_refs, node, op_load_refs, opener_of, val

# **** Instruction selection: one plan per TRISC op ****

_FMT_NAMES = {
  dtypes.f32: "float", dtypes.tf32: "float", dtypes.bf16: "bfloat16",
  dtypes.f16: "half", dtypes.i32: "int", dtypes.u32: "uint",
}

def fmt(dt: DType) -> str:
  return _FMT_NAMES.get(dt, dt.name)

@dataclass(frozen=True)
class InstPlan:
  kind: str
  cfg: tuple = ()
  setup: tuple = ()
  body: tuple = ()
  release: int = 0
  inplace: bool = False
  uses_sfpu: bool = False

  def __repr__(self) -> str:
    if isinstance(self, (UnpackPlan, PackPlan, WidenPlan)): return f"{self.kind} {self.source.name}->{self.target.name}"
    return self.kind

@dataclass(frozen=True, repr=False, kw_only=True)
class UnpackPlan(InstPlan):
  source: DType
  target: DType
  unit: int = 0

@dataclass(frozen=True, repr=False, kw_only=True)
class PackPlan(InstPlan):
  source: DType
  target: DType
  relu: bool | float = False
  accumulate: Val | None = None
  mask: tuple[int, int] | None = None
  fill: float = 0.0

@dataclass(frozen=True, repr=False, kw_only=True)
class MatrixPlan(InstPlan):
  fidelity: int
  bcast: int = 0

  def __repr__(self) -> str:
    bc = ("", " bcast=col", " bcast=row", " bcast=scalar")[self.bcast]
    return f"{self.kind} fidelity={self.fidelity}{bc} release={('-', 'A', 'B', 'AB')[self.release]}"

@dataclass(frozen=True, repr=False, kw_only=True)
class WidenPlan(InstPlan):
  source: DType
  target: DType
  bcast: int = 0
  row: int = 0

@dataclass(frozen=True, repr=False)
class ZeroAccPlan(InstPlan): pass

@dataclass(frozen=True, repr=False)
class SfpuPlan(InstPlan):
  exprs: tuple[lr.LaneExpr, ...] = ()  # what a compiled lane pass computes, one expression per value it stores
  origins: tuple[str, ...] = ()
  approx: tuple[str, ...] = ()
  repeat: tuple[int, int, int | None] | None = None
  macro: bool = False  # a load macro computes the pass: a fast function's coarser form
  members: tuple[int, ...] = ()  # the trace ops a compiled lane pass covers, in program order
  lane_row: bool = False
  scalar: Val | None = None
  shuffle: Shuffle | None = None
  bcast: Bcast | None = None
  reduce: Reduce | None = None

  def __repr__(self) -> str: return self.kind if self.repeat is None else f"{self.kind} ({len(self.body)} SFPU instructions)"

# TRISC0: the unpackers

def _unpack_plan(op) -> UnpackPlan:
  if not op.src:
    (y,) = op.dst
    unit = int(y.space == "B")
    up, f = cfg.UNPACK[unit], cfg.DTYPE_FMT[fmt(y.dtype)]
    target = cfg.DF.TF32 if y.dtype is dtypes.tf32 else f.l1_fmt
    sets = [up.in_fmt(f.l1_fmt), up.out_fmt(target), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](target), up.lf8_e4m3(f.lf8_e4m3)]
    if unit == 0: sets.append(up.unpack_to_dst[0](0))
    fill = 2 if op.arg == "ones" else 0
    body = (tt.UNPACR_NOP(unpacker=unit, set_dvalid=1, stall_own_bank=1, fill_neg_inf=fill, mode=1),)
    return UnpackPlan(op.arg, cfg=tuple(sets), body=body, source=y.dtype, target=y.dtype, unit=unit)
  x, y = op.src[0], op.dst[0]
  if fmt(x.dtype) not in cfg.DTYPE_FMT: raise TypeError(f"unsupported unpack format {x.dtype}")
  target_dt = dtypes.tf32 if y.space != "Dst" and x.dtype is dtypes.f32 else x.dtype
  unit, direct = int(y.space == "B"), y.space == "Dst"
  up, adc = cfg.UNPACK[unit], (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit]
  f = cfg.DTYPE_FMT[fmt(x.dtype)]
  target = cfg.DF.TF32 if target_dt is dtypes.tf32 else cfg.DTYPE_FMT[fmt(target_dt)].l1_fmt
  size = 2 if target in (cfg.DF.FLOAT16, cfg.DF.FLOAT16_B) else f.itemsize
  nc = x.face_grid[-1] if x.row_major else 1
  if x.row_major and nc > 1 and x.rows > 1:
    strips = x.faces // nc
    if x.pitch != 1 or f.bfp_face_bytes or nc > 64 or strips > 255:
      raise ValueError("unsupported row-major unpack shape or format")
    w = nc * 16
    sets = [
      up.in_fmt(f.l1_fmt), up.out_fmt(target), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](target),
      up.lf8_e4m3(f.lf8_e4m3), up.x_dim(w), up.y_dim(x.rows), up.z_dim(strips), up.w_dim(0),
      up.transpose(int(op.arg == "transpose")), up.row_stride(16 * size),
      up.face_stride(256 * size), up.unpack_to_dst[0](direct),
    ]
    dst_base = None
    if unit == 0:
      sets += [up.tile_x_dim[0](w), up.tileize_mode(0), up.tileize_row_pitch(0), cfg.THREAD.srca_override_addr(not direct)]
      if direct:
        sets.append(up.w_stride(16 * 256 * size))
        dst_base = Base(up.dst_addr[0], y)
      else: sets.append(up.dst_addr[0](64))
    rm_body: list[Any] = [*( (dst_base,) if dst_base is not None else () ), Base(up.base_addr[0], x), tt.SETADCZW(counters=adc, mask=15)]
    for s in range(strips):
      for fc in range(nc):
        rm_body.append(tt.SETADCXX(counters=adc, x_start=fc * 16, x_end=fc * 16 + 15))
        rm_body.append(tt.SETADCXY(counters=adc, mask=0b1010))
        last_face = s == strips - 1 and fc == nc - 1
        for r in range(x.rows):
          last_r = r == x.rows - 1
          steps = 0 if (last_r and last_face) else ((0x11 if fc == nc - 1 else 0x10) if last_r else 0x44)
          rm_body.append(tt.UNPACR(unpacker=unit, steps=steps, per_ctx=1, set_dvalid=int(last_r and last_face and not direct), last=1))
    return UnpackPlan(op.arg, cfg=tuple(sets), body=tuple(rm_body), source=x.dtype, target=target_dt, unit=unit)
  count = max(i for i in range(1, 5) if x.faces % i == 0) if x.rows == 16 else 1
  if x.pitch != 1:
    if direct or f.bfp_face_bytes or x.rows != 16 or x.pitch > 255: raise ValueError("unsupported unpack stride")
    count = 1
  n, pieces = count * x.rows * 16, x.faces // count
  if f.bfp_face_bytes and pieces > 1: raise ValueError("BFP unpack requires one group")
  sets = [
    up.in_fmt(f.l1_fmt), up.out_fmt(target), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](target),
    up.lf8_e4m3(f.lf8_e4m3), up.x_dim(n), up.y_dim(x.pitch), up.z_dim(pieces), up.w_dim(0),
    up.transpose(int(op.arg == "transpose")), up.row_stride(16 * size),
    up.face_stride((n if pieces == 1 else count * 256) * size), up.unpack_to_dst[0](direct),
  ]
  dst_base = None
  if unit == 0:
    sets += [up.tile_x_dim[0](n), up.tileize_mode(0), up.tileize_row_pitch(0), cfg.THREAD.srca_override_addr(not direct)]
    if direct:
      sets.append(up.w_stride(16 * 256 * size))
      dst_base = Base(up.dst_addr[0], y)
    else: sets.append(up.dst_addr[0](64))
  base = Base(up.base_addr[0], x)
  zw, xy, xx = tt.SETADCZW(counters=adc, mask=15), tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=n - 1)
  reads = tuple(
    tt.UNPACR(unpacker=unit, steps=0 if i == pieces - 1 else 0x11, per_ctx=1, set_dvalid=int(i == pieces - 1 and not direct), last=1)
    for i in range(pieces)
  )
  body = (*( (dst_base,) if dst_base is not None else () ), base, zw, xy, xx, *reads)
  return UnpackPlan(op.arg, cfg=tuple(sets), body=body, source=x.dtype, target=target_dt, unit=unit)

# TRISC1: the FPU

def _zeroacc_plan(out) -> ZeroAccPlan:
  zero = tt.ZEROACC(mode=1, fp32=1)
  body = tuple(TX(zero, tt.ZeroAcc.where, DstCoord(out, "face", i)) for i in range(out.faces))
  return ZeroAccPlan("zeroacc", cfg=(cfg.MATH.fp32_dst_acc(1),), body=body)

def _widen_plan(op, source_dt: DType) -> WidenPlan:
  x, y = op.src[0], op.dst[0]
  sets = (cfg.MATH.fp32_dst_acc(1),)
  body: list[Any]
  if op.scope and x.rows == 16:
    sets += cfg.addr_mod_sets(1, srca_incr=8, dst_incr=8) + cfg.addr_mod_sets(2, srca_clear=1, dst_clear=1)
    body = [TX(tt.MOVA2D(rows=2, addr_mod=1), tt.MovSrcDst.dst, Row(y))] * (2 * x.faces - 1)
    body.append(TX(tt.MOVA2D(rows=2, addr_mod=2), tt.MovSrcDst.dst, Row(y)))
  else:
    sets += cfg.addr_mod_sets(0)
    body = [TX(tt.MOVA2D(src=16 * i + j, rows=2), tt.MovSrcDst.dst, Row(y, 16 * i + j)) for i in range(x.faces) for j in range(0, x.rows, 8)]
  body.append(tt.SETRWC(release=1))
  return WidenPlan("widen", cfg=sets, body=tuple(body), release=1, source=source_dt, target=dtypes.f32)

def _widen_b_plan(op, source_dt: DType) -> WidenPlan:
  x, y, bcast, row = op.src[0], op.dst[0], op.arg.bcast, op.arg.row
  sets = (cfg.MATH.fp32_dst_acc(1),)
  body: list[Any]
  if bcast in (2, 3):
    mode = 3 if bcast == 3 else 2
    if op.scope and y.rows == 16 and x.faces == 1 and row == 0:
      sets += cfg.addr_mod_sets(1, dst_incr=8) + cfg.addr_mod_sets(2, srcb_clear=1, dst_clear=1)
      body = [TX(tt.MOVB2D(mode=mode, addr_mod=1), tt.MovB2D.dst, Row(y))] * (2 * y.faces - 1)
      body.append(TX(tt.MOVB2D(mode=mode, addr_mod=2), tt.MovB2D.dst, Row(y)))
    else:
      sets += cfg.addr_mod_sets(0)
      body = [TX(tt.MOVB2D(src=16 * (0 if x.faces == 1 else i) + row, mode=mode), tt.MovB2D.dst, Row(y, 16 * i + j))
              for i in range(y.faces) for j in range(0, y.rows, 8)]
  elif y.rows >= 4:
    mode = 5 if bcast == 1 else 4
    if op.scope and y.rows == 16:
      sets += cfg.addr_mod_sets(1, srcb_incr=4, dst_incr=4) + cfg.addr_mod_sets(2, srcb_clear=1, dst_clear=1)
      body = [TX(tt.MOVB2D(mode=mode, addr_mod=1), tt.MovB2D.dst, Row(y))] * (4 * y.faces - 1)
      body.append(TX(tt.MOVB2D(mode=mode, addr_mod=2), tt.MovB2D.dst, Row(y)))
    else:
      sets += cfg.addr_mod_sets(0)
      body = [TX(tt.MOVB2D(src=16 * i + j, mode=mode), tt.MovB2D.dst, Row(y, 16 * i + j))
              for i in range(y.faces) for j in range(0, y.rows, 4)]
  else:
    mode = 1 if bcast == 1 else 0
    sets += cfg.addr_mod_sets(0)
    body = [TX(tt.MOVB2D(src=16 * i + j, mode=mode), tt.MovB2D.dst, Row(y, 16 * i + j)) for i in range(y.faces) for j in range(y.rows)]
  body.append(tt.SETRWC(release=2))
  return WidenPlan("widen_b", cfg=sets, body=tuple(body), release=2, source=source_dt, target=dtypes.f32, bcast=bcast, row=row)

def _movd2src_plan(op) -> WidenPlan:
  x = op.src[0]
  to_b = op.arg.kind == "movd2b"
  inst = tt.MOVD2B if to_b else tt.MOVD2A
  sets = (cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0))
  wait_w = tt.STALLWAIT(stall=tt.Stall.MATH, wait=tt.Wait.SRCB_VLD if to_b else tt.Wait.SRCA_VLD)
  if x.rows >= 4:
    moves = [TX(inst(src=16 * i + j, rows=2), tt.MovSrcDst.dst, Row(x, 16 * i + j)) for i in range(x.faces) for j in range(0, x.rows, 4)]
  else:
    moves = [TX(inst(src=16 * i + j, rows=0), tt.MovSrcDst.dst, Row(x, 16 * i + j)) for i in range(x.faces) for j in range(x.rows)]
  return WidenPlan(op.arg.kind, cfg=sets, body=(wait_w, *moves), release=0, source=x.dtype, target=dtypes.tf32)

ELEMENTWISE = {"add": tt.ELWADD, "sub": tt.ELWSUB, "mul": tt.ELWMUL}
ACCUMULATING = ("mma", "mul", "gmpool", "sum_rows")  # these add/reduce into the Dst value they are given; the other kinds write a fresh one

def _matrix_plan(op, release: int) -> MatrixPlan:
  kind, bcast = op.arg.kind, op.arg.bcast
  b, a = op.src[::-1] if kind == "sub" else op.src[-2:]
  (out,) = op.dst
  half = 2 if out.rows > 8 else 1
  af, bf = fmt(a.dtype), fmt(b.dtype)
  if cfg.DTYPE_FMT[af].exp_bits != cfg.DTYPE_FMT[bf].exp_bits: raise ValueError("incompatible source exponents")
  best, incr = cfg.fidelity_plan(af, bf)
  phases = best if op.arg.fidelity is None else op.arg.fidelity
  if type(phases) is not int or not 1 <= phases <= 4: raise ValueError("fidelity must be 1..4")
  sets = (cfg.MATH.fp32_dst_acc(1),)
  if kind in ELEMENTWISE:
    # Each word covers eight rows of both sources (1 word/face for rows <= 8, 2 words/face for rows == 16).
    if kind != "mul": phases = 1
    bc = tt.Broadcast(bcast)
    step = lambda mod: TX(ELEMENTWISE[kind](addr_mod=mod, broadcast=bc), tt.Elw.dst, Row(out))  # noqa: E731
    sets += cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1)
    stride = 8 if half == 2 else 16
    if bc is tt.Broadcast.NONE or (bc is tt.Broadcast.COLUMN and b.faces == out.faces):
      sets += cfg.addr_mod_sets(1, srca_incr=stride, srcb_incr=stride, dst_incr=stride)
      body = [step(1)] * (half * out.faces)
    elif bc is tt.Broadcast.COLUMN:
      if half == 1:
        sets += cfg.addr_mod_sets(1, srca_incr=16, srcb_incr=0, dst_incr=16)
        body = [step(1)] * out.faces
      else:
        sets += cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8, dst_incr=8) + cfg.addr_mod_sets(3, srca_incr=8, srcb_clear=1, dst_incr=8)
        body = [step(1), step(3)] * out.faces
    elif b.faces == 1:
      sets += cfg.addr_mod_sets(1, srca_incr=stride, srcb_incr=0, dst_incr=stride)
      body = [step(1)] * (half * out.faces)
    else:
      if half == 1:
        sets += cfg.addr_mod_sets(1, srca_incr=16, srcb_incr=16, dst_incr=16)
        body = [step(1)] * out.faces
      else:
        sets += cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=0, dst_incr=8) + cfg.addr_mod_sets(3, srca_incr=8, srcb_incr=16, dst_incr=8)
        body = [step(1), step(3)] * out.faces
    if phases > 1:
      sets += cfg.addr_mod_sets(6, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_incr=incr)
      body[-1] = step(6)
      body *= phases
  elif kind == "gmpool":
    phases = 1
    step = lambda mod: TX(tt.GMPOOL(mode=1, addr_mod=mod), tt.Pool.dst, Row(out))  # noqa: E731
    sets += cfg.addr_mod_sets(1, srca_incr=16, dst_incr=16) + cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1)
    body = [step(1)] * out.faces
  elif kind == "sum_rows":
    phases = 1 if cfg.DTYPE_FMT[af].man_bits <= 4 else 2
    step = lambda mod: TX(tt.MVMUL(addr_mod=mod), tt.MvMul.dst, Row(out))  # noqa: E731
    sets += cfg.addr_mod_sets(1, srca_incr=16, dst_incr=16) + cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1)
    body = [step(1)] * out.faces
    if phases > 1:
      sets += cfg.addr_mod_sets(6, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_incr=1)
      body[-1] = step(6)
      body *= phases
  else:
    if out.rows == 4: raise NotImplementedError("4-row matrix multiply requires GAPOOL")
    sets += cfg.mvmul_addr_sets(max(phases, 2), half, incr)
    step = {i: TX(tt.MVMUL(addr_mod=i), tt.MvMul.dst, Row(out)) for i in (3, 4, 5, 6)}
    row = ([step[4], step[5]] if half == 2 else [step[5]]) * a.faces
    row[-1] = step[3]
    body = row * b.faces
    body[-1] = step[6]
    body *= phases
  body[-1] = replace(body[-1], word=body[-1].word.replace(addr_mod=2, release=release))
  return MatrixPlan(kind, cfg=sets, body=tuple(body), release=release, inplace=kind in ACCUMULATING, fidelity=phases, bcast=bcast)

# TRISC1: the SFPU, as fixed sequences

def _dst_format(x) -> tt.SfpuFormat:
  return tt.SfpuFormat.INT32 if x.dtype in (dtypes.i32, dtypes.u32, dtypes.bool) else tt.SfpuFormat.FP32

def _load_format(x, dst) -> tt.SfpuFormat:
  return tt.SfpuFormat.INT32_ALL if x.faces != dst.faces else _dst_format(x)

def _mem(op, reg: int, x, off: int) -> TX:
  return TX(op(lreg=reg, format=_dst_format(x)), tt.SfpuMem.addr, Row(x, off))

def _vector_plan(kind: str, body) -> SfpuPlan:
  return SfpuPlan(kind, cfg=(cfg.MATH.fp32_dst_acc(1),), body=tuple(body), uses_sfpu=True)

def _scalar_plan(out, v: Val) -> SfpuPlan:
  if out.dtype is not dtypes.i32: raise TypeError("splat requires i32 Dst")
  body: list[Any]
  if v.op == "const": body = list(lr.loadi(0, v.arg))
  else:
    # Keep the immediate templates in the body for scheduling and instruction counts.
    modes = (tt.LoadImm.USHORT,) if 0 <= v.vmin and v.vmax <= 65535 else (tt.LoadImm.UPPER, tt.LoadImm.LOWER)
    body = [tt.SFPLOADI(lreg=0, mode=m) for m in modes]
  body.extend(_mem(tt.SFPSTORE, 0, out, 16 * i + j) for i in range(out.faces) for j in range(0, max(out.rows, 4), 2))
  return replace(_vector_plan("splat", body), scalar=v)

def _stack_plan(xs, out, kind: str = "stack") -> SfpuPlan:
  return _vector_plan(kind, [
    w for k, x in enumerate(xs) for i in range(x.faces) for j in range(0, max(x.rows, 4), 2)
    for off in (i * 16 + j,) for w in (_mem(tt.SFPLOAD, 0, x, off), _mem(tt.SFPSTORE, 0, out, k * x.faces * 16 + off))
  ])

def _pred(cond, *ws) -> tuple: return (tt.SFPENCC(imm=1, mode=2), cond, *ws, tt.SFPENCC(imm=0, mode=2))

def _col_mask(col: int) -> tuple:
  return (tt.SFPIADD(src=15, imm=-(col & 14) & 15, dest=2, mode=5), tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=14), tt.SFPAND(src=3, dest=2))

def _fold_lanes(combine):
  for n in (1, 2, 4):
    for i in range(n): yield tt.SFPSHFT2(src=int(i != 0), dest=1, mode=3)
    yield combine

def _shuffle_plan(op):
  """An LReg holds four rows of either even or odd columns. Load both parities before overwriting either."""
  (x,), a = op.src, op.arg
  raw, fmt_, stride = [], _dst_format(x), 4
  def shift(reg, n, mode=3):
    for _ in range(n): raw.extend((tt.SFPSHFT2(src=reg, dest=reg, mode=mode), tt.SFPNOP()))
  def masked(mask, mode, *words, bias=0):
    raw.extend((tt.SFPLOADI(lreg=6, mode=tt.LoadImm.USHORT, imm=mask), tt.SFPAND(src=tt.LReg.LANE_X2, dest=6)))
    if bias: raw.append(tt.SFPIADD(src=6, dest=6, imm=bias & 0xfff, mode=5))
    raw.extend(_pred(tt.SFPSETCC(src=6, mode=mode), *words))
  def load(r, off): raw.append(tt.SFPLOAD(lreg=r, addr=off, format=fmt_))
  def store(r, off): raw.append(tt.SFPSTORE(lreg=r, addr=off, format=fmt_))
  if a.kind == "shift_rows":
    # TRANSPOSE puts the four rows of a subvector in L0..3. Chained COPY4 moves
    # all 16 rows up by one, with zero at the end. Reverse the walk to move down.
    stride = 16
    blocks, tail = divmod(abs(a.by), 4)
    order = (3, 2, 1, 0) if a.by > 0 else (0, 1, 2, 3)
    swap = (tt.SFPSWAP(src=0, dest=3), tt.SFPSWAP(src=1, dest=2)) if a.by > 0 else ()
    for h in (0, 2):
      for reg, group in enumerate(order):
        row = 4 * (group + (-blocks if a.by > 0 else blocks))
        if 0 <= row < x.rows: load(reg, row + h)
        else: raw.append(tt.SFPMOV(src=tt.LReg.ZERO, dest=reg))
      if tail:
        raw.append(tt.SFPTRANSP())
        raw.extend(tt.SFPMOV(src=tt.LReg.ZERO, dest=r) for r in range(x.rows, 4))
        raw.extend((*swap, *([tt.SFPSHFT2(mode=1)] * tail), *swap, tt.SFPTRANSP()))
      for reg, group in enumerate(order):
        if 4 * group < x.rows: store(reg, 4 * group + h)
  else:
    load(0, 0)
    load(1, 2)
    if a.kind == "shift_cols":
      for p in (0, 1):
        q, r = divmod(p - a.by, 2)
        if abs(q) >= 8: store(tt.LReg.ZERO, 2 * p)
        else:
          # Right shifts zero fill on Blackhole. A left shift rotates and masks the wrapped lanes.
          if q <= 0: shift(r, -q, 4)
          else:
            shift(r, 8 - q)
            masked(14, 4, tt.SFPMOV(src=tt.LReg.ZERO, dest=r), bias=2 * (q - 8))
          store(r, 2 * p)
    else:
      if a.kind == "sort_step":
        d = a.by
        # For d>1, compare in the high lane of each pair, then rotate the
        # low result back to its own lane. The size bit alternates runs.
        pairs = ((0, 1),) if d == 1 else ((0, 2), (1, 3))
        mode = 1 if (d == 1) != a.descending else 9
        for lo, hi in pairs:
          if d > 1:
            raw.append(tt.SFPMOV(src=lo, dest=hi))
            shift(hi, d // 2)
          raw.append(tt.SFPSWAP(src=hi, dest=lo, mode=mode))
        if a.size < 16: masked(a.size, 2, *(tt.SFPSWAP(src=j, dest=i) for i, j in pairs))
        if d > 1:
          for _, j in pairs: shift(j, 8 - d // 2)
          masked(d, 6, *(tt.SFPMOV(src=j, dest=i) for i, j in pairs))
      else:
        raw.append(tt.SFPSWAP(src=1, dest=0))
        if a.kind == "rotate_pairs": raw.append(tt.SFPMOV(src=0, dest=0, mode=1))
      store(0, 0)
      store(1, 2)
  body = _to_symbolic_sfpu(tt.insert_sfp_nops(raw, cyclic=True), op.src, op.dst)
  sets = (cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(7, dst_incr=stride))
  return SfpuPlan(a.kind, cfg=sets, body=body, uses_sfpu=True, repeat=(stride, 0, None), shuffle=a)

def _broadcast_plan(op) -> SfpuPlan:
  (x,), (out,), row, col = op.src, op.dst, op.arg.row, op.arg.col
  fmt_, name = _dst_format(x), f"broadcast row={row} col={col}"
  def col_fold(load_w): return (load_w, *_pred(tt.SFPSETCC(src=2, mode=2), tt.SFPMOV(src=9, dest=0)), *_fold_lanes(tt.SFPOR(src=1, dest=0)))
  if col is not None and row is None:
    setup = tuple(tt.insert_sfp_nops(_col_mask(col)))
    if out.rows == 16 and x.faces == out.faces:
      raw = [
        *col_fold(tt.SFPLOAD(lreg=0, format=fmt_, addr=2 * (col % 2))),
        tt.SFPSTORE(lreg=0, format=fmt_, addr=0), tt.SFPSTORE(lreg=0, format=fmt_, addr=2),
      ]
      body = _to_symbolic_sfpu(tt.insert_sfp_nops(raw, cyclic=True), (x,), (out,))
      sets = (cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(7, dst_incr=4))
      return SfpuPlan(name, cfg=sets, setup=setup, body=body, uses_sfpu=True, repeat=(4, 0, None), bcast=op.arg)
    body = [
      w for i in range(x.faces) for j in range(0, x.rows, 4) for off in (16 * i + j,)
      for w in (*col_fold(_mem(tt.SFPLOAD, 0, x, off + 2 * (col % 2))), *(_mem(tt.SFPSTORE, 0, out, off + h) for h in (0, 2)))
    ]
    return replace(_vector_plan(name, body), setup=setup, bcast=op.arg)
  body = []
  for i in range(x.faces):
    start = 16 * i
    if col is not None:
      # SFPTRANSP clobbers L2/L3, so rebuild the column mask for each face.
      body.extend((*_col_mask(col), *col_fold(_mem(tt.SFPLOAD, 0, x, start + (row & ~3) + 2 * (col % 2)))))
    for base in ((0, 4) if col is None else (0,)):
      if col is None: body.append(_mem(tt.SFPLOAD, base, x, start + (row & ~3) + base // 2))
      body.extend(tt.SFPMOV(src=base, dest=base + k) for k in (1, 2, 3))
    body.append(tt.SFPTRANSP())
    body.extend(_mem(tt.SFPSTORE, row % 4 + (2 * (j % 4) if col is None else 0), out, start + j) for j in range(0, max(out.rows, 4), 2))
  return replace(_vector_plan(name, body), bcast=op.arg)

def _reduce_plan(op) -> SfpuPlan:
  (x,), (out,), kind = op.src, op.dst, op.arg.kind
  def combine(reg: int = 1): return tt.SFPSWAP(src=reg, dest=0, mode=9) if "max" in kind else tt.SFPMAD(src_a=10, src_b=0, src_c=reg, dest=0)
  if kind in ("col_sum", "col_max"):
    body = []
    for i in range(x.faces):
      for h in (0, 2):
        off = 16 * i + h
        body.append(_mem(tt.SFPLOAD, 0, x, off))
        for row in range(4, x.rows, 4): body.extend((_mem(tt.SFPLOAD, 1, x, off + row), combine(1)))
        body.extend((*(tt.SFPMOV(src=0, dest=k) for k in (1, 2, 3)), tt.SFPTRANSP(),
                     *(combine(k) for k in range(1, min(x.rows, 4))), _mem(tt.SFPSTORE, 0, out, off)))
    return replace(_vector_plan(kind, body), reduce=op.arg)
  full = kind in ("sum_all", "max_all")
  if full and x.rows != 1: raise ValueError("sum(over=all) expects row faces")
  if x.valid and (not full or len(x.tiles) != 2 or x.valid[0] != 1): raise ValueError("partial reduction requires a single logical row")
  raw = []
  for i in range(x.faces if full else 1):
    live = min(16, x.valid[1] - 16 * i) if x.valid else 16
    if live <= 0: break
    for h in range(2):
      reg = int(i > 0 or h > 0)
      raw.append(tt.SFPLOAD(lreg=reg, format=tt.SfpuFormat.FP32, addr=16 * i + 2 * h))
      if live < 16:
        pad = tt.SFPLOADI(lreg=reg, mode=tt.LoadImm.FLOATB, imm=0xFF80) if kind == "max_all" else tt.SFPMOV(src=9, dest=reg)
        raw += [
          tt.SFPIADD(src=15, imm=h, dest=2, mode=5), tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=15),
          tt.SFPAND(src=3, dest=2), tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=live),
          *_pred(tt.SFPLE(src=2, dest=3, mode=1), pad),
        ]
      if reg: raw.append(combine())
  per_chunk = tt.insert_sfp_nops([*raw, *_fold_lanes(combine())], cyclic=True)
  body = [
    w for i in range(out.faces) for j in range(0, out.rows, 4) for off in (16 * i + j,)
    for w in (*(TX(w, tt.SfpuMem.addr, Row(x, off + w.addr)) if isinstance(w, tt.SfpuMem) else w for w in per_chunk),
              *(TX(tt.SFPSTORE(format=tt.SfpuFormat.FP32), tt.SfpuMem.addr, Row(out, off + h)) for h in (0, 2)))
  ]
  return replace(_vector_plan(kind, body), reduce=op.arg)

# TRISC1: the SFPU, as compiled lane expressions

def _expr(kind, args) -> lr.LaneExpr:
  if isinstance(kind, lr.LaneExpr): return lr.map_lane(kind, lambda u, _: args[u.slot] if isinstance(u, lr.LParam) else u)
  return lr.LConst(0.0) if kind == "zero" else lr.LUnary(kind, args[0], dtypes.f32)

def _to_symbolic_sfpu(words, sources, dsts) -> tuple:
  out = []
  for w in words:
    if isinstance(w, tt.SfpuMem):
      slot, delta = divmod(w.addr, 16)
      out.append(TX(w, tt.SfpuMem.addr, Row((sources if w.op == tt.TensixOp.SFPLOAD else dsts)[slot], delta)))
    else: out.append(w)
  return tuple(out)

def _simple_map(expr, sources, dst):
  if isinstance(expr, lr.LConst) and expr.dtype is dtypes.f32 and lr.bits(expr.val, expr.dtype) == 0:
    return (_mem(tt.SFPSTORE, tt.LReg.ZERO, dst, 0),), 2
  if not dtypes.is_float(expr.dtype): return None
  match expr:
    case lr.LBinary("mul", a, b): args = a, b, tt.LReg.ZERO
    case lr.LBinary("add", lr.LBinary("mul", a, b), c) | lr.LBinary("add", c, lr.LBinary("mul", a, b)): args = a, b, c
    case lr.LBinary("add", a, b): args = tt.LReg.ONE, a, b
    case _: return None
  if any(not isinstance(x, (lr.LParam, tt.LReg)) for x in args): return None
  regs = {x: i for i, x in enumerate(dict.fromkeys(x for x in args if isinstance(x, lr.LParam)))}
  n = len(regs)
  loads = [TX(tt.SFPLOAD(lreg=b + r, format=_load_format(sources[x.slot], dst)), tt.SfpuMem.addr, Row(sources[x.slot], off))
           for x, r in regs.items() for b, off in ((0, 0), (n, 2))]
  def reg_of(x: lr.LaneExpr | tt.LReg, b: int) -> int:
    return b + regs[x] if isinstance(x, lr.LParam) else int(x) if isinstance(x, tt.LReg) else 0
  mads = [tt.SFPMAD(src_a=reg_of(args[0], b), src_b=reg_of(args[1], b), src_c=reg_of(args[2], b), dest=b) for b in (0, n)]
  return (*loads, *mads, _mem(tt.SFPSTORE, 0, dst, 0), _mem(tt.SFPSTORE, n, dst, 2)), 4

def _lane_group(group, outs, inplace: bool):
  """Compile the lane ops of `group`, in program order, as one SFPU pass that stores the results of `outs`."""
  sources, env = [], {}
  for o in group:
    for x in o.src:
      if id(x) not in env:
        env[id(x)] = lr.LParam(len(sources), dtypes.i32) != 0 if x.dtype is dtypes.bool else lr.LParam(len(sources), x.dtype)
        sources.append(x)
    env[id(o.dst[0])] = _expr(o.arg.fn, [env[id(x)] for x in o.src])
  dsts = [o.dst[0] for o in outs]
  exprs = [env[id(x)] for x in dsts]
  if len(sources) >= 64 or len(dsts) >= 64: raise lr.SFPUError("an SFPU pass addresses at most 63 Dst values")
  name = " -> ".join(o.arg.fn if isinstance(o.arg.fn, str) else "custom" for o in group)
  dst = dsts[0]
  lane_row = is_macro = False
  if len(dsts) == 1 and (simple := _simple_map(exprs[0], sources, dst)):
    body, stride = simple
    setup, approx, drain, lane = (), (), 0, None
  else:
    approx = tuple(u.op for u in lr.iter_lane(*exprs) if isinstance(u, lr.LUnary) and u.op.endswith("_fast"))
    if inplace and len(group) == 1 and (macro := lr.sfpu_macro(name, dst.rows)):
      setup, raw_words, drain, span = macro
      stride, lane, is_macro = 2 * span, None, True
    else:
      stored = [lr.where(e, 1, 0) if e.dtype is dtypes.bool else e for e in exprs]
      compiled = lr.compile_sfpu(stored, [i * 16 for i in range(len(sources))], [_load_format(x, dst) for x in sources],
                                 [((i * 16,), _dst_format(x)) for i, x in enumerate(dsts)])
      lane_row = "lane_row" in compiled.lane_ops
      pair = lr.interleave2(compiled) if compiled.lane is None else None
      if compiled.lane is not None and compiled.lane_ops == {"lane_col"}:
        # Both column parities together repeat unchanged every four rows.
        pair = []
        for parity in (0, 1):
          pair.append(tt.SFPIADD(imm=parity, src=tt.LReg.LANE_X2, dest=compiled.lane, mode=5))
          pair.extend(w.replace(addr=w.addr + 2 * parity) if isinstance(w, tt.SfpuMem) else w for w in compiled.body)
      raw_words = tuple(tt.insert_sfp_nops(pair or compiled.body, cyclic=True))
      setup = tuple(tt.insert_sfp_nops(compiled.setup))
      stride, drain, lane = (4 if pair else 2), 0, None if pair else compiled.lane
    body = _to_symbolic_sfpu(raw_words, sources, dsts)
  sets = [cfg.MATH.fp32_dst_acc(1)]
  if any(x.faces != dst.faces for x in sources): sets.extend(cfg.addr_mod_sets(7, dst_incr=16))
  elif dst.rows == 16 and lane is None and len(body) * dst.faces * 16 // stride >= 48 and len(body) > 1:
    sets.extend(cfg.addr_mod_sets(7, dst_incr=stride))
  plan = SfpuPlan(
    name, cfg=tuple(sets), setup=setup, body=body, uses_sfpu=True, exprs=tuple(exprs),
    origins=tuple(x.origin for x in group), approx=approx, repeat=(stride, drain, lane), macro=is_macro,
    members=tuple(x.id for x in group), lane_row=lane_row,
  )
  return replace(group[-1], src=tuple(sources), dst=tuple(dsts), arg=plan)

# What one pass costs beyond its words, in cycles: its configuration writes and the REPLAY that issues it. Measured on the card,
# where a loop of k passes over 4 or 16 faces takes 7 cycles a trip more for each pass past the second.
PASS_OVERHEAD = 7

def pass_cost(o) -> int:
  """Tensix words a compiled lane pass issues. Its words already hold the SFPNOPs the pipeline needs, so this tracks its cycles."""
  plan, x = o.arg, o.dst[0]
  stride, drain, lane = plan.repeat
  return len(plan.setup) + (len(plan.body) + (lane is not None)) * x.faces * ceil(max(x.rows, 4) / stride) + drain + PASS_OVERHEAD

def _partition(lanes, users):
  """Split one run of lane operations into SFPU passes: the compiled pass ops, in the order they run.

  The run is a DAG: an operation reads Dst values the run was given and values other operations in it made. A pass is any
  set of operations whose results agree in faces. It loads each Dst value it reads once, keeps what its own members make in
  LRegs, and stores every result that is read outside it. So passes are found by search, not by adjacency: starting from one
  pass per operation, the merge that saves the most words is taken until none saves any. A merge is priced by compiling it,
  so the eight LRegs, constant placement, SFPNOPs and two-way interleaving all count, and a merge that does not fit the LRegs
  is simply not taken.

  A fast function alone in a pass, whose operand dies there, runs as a load macro. That is cheaper and coarser than the same
  function compiled into LRegs, so the search trades precision for words here. The plan records it for the precision report.

  Operations that carry a `group` are passes already decided, by `fuse` or by hand: the search leaves them as they are.
  """
  n, at = len(lanes), {o.id: i for i, o in enumerate(lanes)}
  made = {id(o.dst[0]): i for i, o in enumerate(lanes)}
  made_id = {o.dst[0].id: i for i, o in enumerate(lanes)}
  feeds, apart, shares = [set() for _ in range(n)], set(), defaultdict(set)
  for j, o in enumerate(lanes):
    for x in o.src:
      if (i := made.get(id(x))) is not None:
        feeds[i].add(j)
        if lanes[i].arg.pinned: apart.add((i, j))
      elif (i := made_id.get(x.id)) is not None: apart.add((i, j))  # reads part of the value: it must be in Dst first
      else: shares[x.id].add(j)
  inside = [{made_id[x.id] for x in o.src if x.id in made_id} for o in lanes]

  def stored(members) -> list[int]:
    """The members whose result something outside the pass reads, so it has to reach Dst."""
    def leaves(i: int) -> bool:
      readers = users.get(lanes[i].dst[0].id, ())
      return lanes[i].arg.pinned or not readers or any(at.get(u.id) not in members for u in readers)
    return [i for i in members if leaves(i)]

  def dies_here(i: int) -> bool:
    """Whether operation `i` is the last reader of its one operand, so a load macro could overwrite it in place."""
    o = lanes[i]
    if len(o.src) != 1: return False
    x = o.src[0]
    return x.offset.op == "const" and not x.offset.arg and x.scope == o.scope and users[x.id][-1].id == o.id

  @functools.cache
  def build(members: tuple[int, ...], macro: bool = True):
    group = [lanes[i] for i in members]
    outs = [lanes[i] for i in stored(members)]
    if len({(x.dst[0].faces, x.dst[0].rows) for x in outs}) != 1: return None
    try: return _lane_group(group, outs, macro and len(members) == 1 and dies_here(members[0]))
    except lr.SFPUError:
      if len(group) == 1: raise
      return None

  cluster, owner, fixed = {}, list(range(n)), set()  # the pass each operation is in, keyed by its last member
  given = defaultdict(list)
  for i, o in enumerate(lanes): given[i if o.arg.group is None else ("group", o.arg.group)].append(i)
  for key, members in given.items():
    cluster[members[-1]] = tuple(members)
    for i in members: owner[i] = members[-1]
    if isinstance(key, tuple): fixed.add(members[-1])

  def own_of(extra: tuple[int, ...] = ()) -> list[int]:
    return owner if not extra else [extra[-1] if i in extra else owner[i] for i in range(n)]

  def valid(members) -> bool:
    return len({lanes[i].dst[0].faces for i in members}) == 1 and not any((i, j) in apart for i in members for j in members)

  def order(extra: tuple[int, ...] = ()) -> list[int] | None:
    """Passes in an order that runs every producer first, or None when two passes would each need the other."""
    own = own_of(extra)
    keys = sorted(set(own))
    needs = {k: {own[i] for j in range(n) if own[j] == k for i in inside[j]} - {k} for k in keys}
    out, done = [], set()
    while len(out) < len(keys):
      if (k := next((k for k in keys if k not in done and needs[k] <= done), None)) is None: return None
      out.append(k)
      done.add(k)
    return out

  def peak(extra: tuple[int, ...] = ()) -> int | None:
    """Most Dst faces the run holds at once under a clustering, or None when its passes cannot be ordered.

    A value the run reads is there from the start. A result is there from the pass that stores it. Either one leaves after
    its last reader, if every reader is in this run. Storage reuse is ignored, so this is an upper bound that compares.
    """
    if (seq := order(extra)) is None: return None
    own, when = own_of(extra), {k: t for t, k in enumerate(seq)}
    born, dies, faces = {}, {}, {}
    for j, o in enumerate(lanes):
      for x in o.src:
        if (i := made_id.get(x.id)) is not None and own[i] == own[j] and made.get(id(x)) == i: continue  # stays in LRegs
        faces[x.id] = max(faces.get(x.id, 0), x.faces if i is None else lanes[i].dst[0].faces)
        born.setdefault(x.id, -1 if i is None else when[own[i]])
        dies[x.id] = max(dies.get(x.id, -1), when[own[j]])
        if i is None and any(u.id not in at for u in users.get(x.id, ())): dies[x.id] = len(seq)
      x, readers = o.dst[0], users.get(o.dst[0].id, ())
      if o.arg.pinned or not readers or any(u.id not in at for u in readers):
        faces[x.id], dies[x.id] = x.faces, len(seq)
        born.setdefault(x.id, when[own[j]])
    return max((sum(f for v, f in faces.items() if born[v] <= t <= dies[v]) for t in range(len(seq))), default=0)

  def resident(members) -> int:
    """Dst faces one pass needs at once: every value it loads and stores, less the results that take over an operand's rows."""
    read = {x.id: x for i in members for x in lanes[i].src if made.get(id(x)) not in members}
    outs = [lanes[i].dst[0] for i in stored(members)]
    dying = sum(x.faces == outs[0].faces and all(at.get(u.id) in members for u in users.get(x.id, ())) for x in read.values()) if outs else 0
    return sum(x.faces for x in read.values()) + sum(x.faces for x in outs[min(dying, len(outs)):])

  def merged(a: int, b: int, held: int) -> tuple[int, ...] | None:
    members = tuple(sorted((*cluster[a], *cluster[b])))
    # No spill can make room inside a pass, so a merge may not need more of Dst at once than Dst holds. And it may raise
    # what the whole run keeps there only while that stays within half of Dst.
    if not valid(members) or resident(members) > max(DST_F32_FACES, resident(cluster[a]), resident(cluster[b])): return None
    return members if (after := peak(members)) is not None and after <= max(DST_F32_FACES // 2, held) else None

  for k in sorted(fixed):
    if not valid(cluster[k]) or build(cluster[k]) is None:
      raise lr.SFPUError(f"{lanes[k].origin}: pass {lanes[k].arg.group} is not one SFPU pass: its operations differ in faces, "
                         "read part of each other's results, or need more than the LRegs hold")
  if order() is None: raise lr.SFPUError(f"{lanes[-1].origin}: the passes assigned here each need a result of another")
  while True:
    held = peak()
    assert held is not None
    pairs = {tuple(sorted((owner[i], owner[j]))) for i in range(n) for j in feeds[i] if owner[i] != owner[j]}
    pairs |= {tuple(sorted((owner[i], owner[j]))) for js in shares.values() for i in js for j in js if owner[i] < owner[j]}
    best = None
    for a, b in sorted(pairs):
      if a in fixed or b in fixed: continue
      if (members := merged(a, b, held)) is None or (o := build(members)) is None: continue
      gain = pass_cost(build(cluster[a])) + pass_cost(build(cluster[b])) - pass_cost(o)
      if gain > 0 and (best is None or gain > best[0]): best = gain, a, b, members
    if best is None: break
    _, a, b, members = best
    del cluster[a], cluster[b]
    cluster[members[-1]] = members
    for i in members: owner[i] = members[-1]
  seq = order()
  assert seq is not None
  passes = [o for k in seq if (o := build(cluster[k])) is not None]
  for at_, o in enumerate(passes):
    # A load macro works in place, so its operand has to die there. A later pass that still reads it rules the macro out.
    if o.arg.macro and any(x.id == o.src[0].id for later in passes[at_ + 1:] for x in later.src):
      rebuilt = build(cluster[at[o.id]], False)
      assert rebuilt is not None
      passes[at_] = rebuilt
  return passes

def _run_passes(ops, users, *, skip_single: bool = False):
  """Yield `(positions, lanes, passes)` for each run of lane ops; runs break at other Dst ops and region boundaries."""
  run, runs = 0, defaultdict(list)
  for at, o in enumerate(ops):
    if isinstance(o.arg, Lanes): runs[run].append(at)
    elif isinstance(o.arg, Region) or any(x.space == "Dst" for x in (*o.src, *o.dst)): run += 1
  for where in runs.values():
    if skip_single and len(where) == 1: continue
    lanes = [ops[at] for at in where]
    try: yield where, lanes, _partition(lanes, users)
    except lr.SFPUError as e: raise lr.SFPUError(f"{lanes[-1].origin}: {e}") from e

def fuse(p):
  """Decide the SFPU passes of a trace and write the decision into it.

  Every lane operation gets the `group` of its pass, and the lane operations of a run are reordered so that each pass is
  contiguous and passes stand in the order they run. The result is still a trace: it prints as UIR, where `pass=` shows the
  assignment, and selection then compiles exactly these passes. A run of one operation has nothing to
  decide and stays unmarked.
  """
  ops, users = list(p.ops), ProgramIndex(p.ops).users
  taken = {o.arg.group for o in ops if isinstance(o.arg, Lanes) and o.arg.group is not None}
  fresh = (g for g in count() if g not in taken)
  for where, lanes, passes in _run_passes(ops, users, skip_single=True):
    by_id, group = {o.id: o for o in lanes}, {}
    for o in passes:
      given = by_id[o.arg.members[0]].arg.group
      group.update(dict.fromkeys(o.arg.members, next(fresh) if given is None else given))
    order = [by_id[i] for o in passes for i in o.arg.members]
    for at, i, o in zip(where, sorted(by_id), order): ops[at] = replace(o, id=i, arg=replace(o.arg, group=group[o.id]))
  return replace(p, ops=tuple(ops))

def _fuse(ops, users):
  """Turn each run of lane operations into SFPU passes.

  A run ends at anything else that touches Dst, so no pass moves across an unpack, a reduction or a pack. `_partition`
  chooses the passes of a run. They take the places of the operations that ended them, in dependency order.
  """
  placed = {}
  for where, _, passes in _run_passes(ops, users):
    last = sorted(at for at in where if any(ops[at].id == o.arg.members[-1] for o in passes))
    for at in where: placed[at] = None
    for at, o in zip(last, passes): placed[at] = replace(o, id=ops[at].id)
  for at, o in enumerate(ops):
    if at not in placed: yield o
    elif placed[at] is not None: yield placed[at]

# TRISC2: the packer

def _edge_mask_cfg(pk, x, y, mask: tuple[int, int] | None, fill: float) -> tuple:
  if mask is None:
    return (pk.edge_mode(0), pk.edge_mask[0](0xFFFF), pk.row_set_select(0), pk.row_set_mapping[0](0), pk.face_set_en(0), pk.reads_per_plane(16))
  mh, mw = mask
  nr, nc = y.face_grid[-2:]
  h = nr * x.rows
  edge_masks: list[int] = []
  def mask_id(m: int) -> int:
    if m not in edge_masks:
      if len(edge_masks) >= 4: raise ValueError("pack edge mask needs at most 4 distinct column masks")
      edge_masks.append(m)
    return edge_masks.index(m)
  if y.row_major:
    if nc > 16: raise ValueError("row-major pack edge mask supports at most 16 faces wide")
    if mh < h and h > 16 and fill != 0.0:
      raise ValueError("row-major pack fill=-inf row masking supports at most 16 rows")
    valid_map = sum(mask_id((1 << max(0, min(16, mw - fc * 16))) - 1) << (2 * fc) for fc in range(nc))
    sets = [pk.edge_mode(int(fill != 0.0)), pk.reads_per_plane(nc), pk.row_set_mapping[0](valid_map)]
    if mh == h or fill == 0.0:
      sets += [pk.face_set_en(0), pk.row_set_select(0)]
    else:
      zero_id = mask_id(0)
      zero_map = sum(zero_id << (2 * fc) for fc in range(nc))
      fmap = sum((0 if r < mh else 1) << (2 * r) for r in range(h))
      sets += [pk.row_set_mapping[1](zero_map), pk.face_set_en(1), pk.face_set_select(0), pk.face_set_mapping[0](fmap)]
    return tuple([*(pk.edge_mask[i](m) for i, m in enumerate(edge_masks)), *sets])
  row_maps: list[int] = []
  face_rmaps: list[int] = []
  for f in range(x.faces):
    fr, fc = (f // nc) % nr, f % nc
    cm = (1 << max(0, min(16, mw - fc * 16))) - 1
    rk = max(0, min(x.rows, mh - fr * x.rows))
    rm = sum(mask_id(cm if r < rk else 0) << (2 * r) for r in range(x.rows))
    if rm not in row_maps:
      if len(row_maps) >= 4: raise ValueError("pack edge mask needs at most 4 distinct face row patterns")
      row_maps.append(rm)
    face_rmaps.append(row_maps.index(rm))
  sets = [pk.edge_mode(int(fill != 0.0)), pk.reads_per_plane(x.rows),
          *(pk.edge_mask[i](m) for i, m in enumerate(edge_masks)),
          *(pk.row_set_mapping[i](rm) for i, rm in enumerate(row_maps))]
  if len(row_maps) == 1:
    sets += [pk.face_set_en(0), pk.row_set_select(0)]
  else:
    if x.faces > 16: raise ValueError("pack edge mask supports at most 16 distinct faces")
    fmap = sum(rm_i << (2 * f) for f, rm_i in enumerate(face_rmaps))
    sets += [pk.face_set_en(1), pk.face_set_select(0), pk.face_set_mapping[0](fmap)]
  return tuple(sets)

def pack_plan(x, y, relu: bool | float = False, accumulate: Val | None = None, mask: tuple[int, int] | None = None,
              fill: float = 0.0, *, start: int = 0) -> PackPlan:
  if y.dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.i32, dtypes.u32, *dtypes.bfps):
    raise TypeError("unsupported pack format")
  is_int = y.dtype in (dtypes.i32, dtypes.u32)
  if is_int and (x.dtype not in (dtypes.i32, dtypes.u32) or relu or accumulate is not None or fill != 0.0):
    raise TypeError("integer pack requires i32/u32 Dst without relu, -inf fill, or L1 accumulation")
  if fill != 0.0 and y.dtype not in (dtypes.f32, dtypes.bf16):
    raise TypeError(f"pack fill=-inf requires f32 or bf16 (Blackhole {y.dtype.name} has no -inf)")
  if y.dtype in dtypes.bfps and (y.row_major or x.rows != 16 or x.faces > 4):
    raise ValueError("BFP pack needs one group of up to four full tiled faces")
  if cfg.pack_write_bytes(x.faces * x.rows * 16, fmt(x.dtype), fmt(y.dtype), accumulates=accumulate is not None) > y.nbytes:
    raise ValueError("pack overrun")
  pk, pc, adc = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
  of = cfg.DTYPE_FMT[fmt(y.dtype)]
  width = 2 if of.lf8_e4m3 else 4
  if relu is False: relu_mode, relu_thresh = 0, 0
  elif relu is True: relu_mode, relu_thresh = 1, 0
  else: relu_mode, relu_thresh = 3, struct.unpack("<I", struct.pack("<f", float(relu)))[0] >> 16
  nc = y.face_grid[-1] if y.row_major else 1
  strips = x.faces // nc if y.row_major else 1
  need_z_clear = y.row_major and any((start + s * nc) % 4 + nc > 4 or nc > 4 for s in range(strips))
  sets = (
    *_edge_mask_cfg(pk, x, y, mask, fill),
    pc.in_fmt(cfg.DF.INT32 if is_int else cfg.DF.FLOAT16 if of.lf8_e4m3 else cfg.DF.FLOAT32),
    pc.out_fmt(of.l1_fmt), pk.lf8_e4m3(of.lf8_e4m3), pk.round_10b(int(y.dtype in (dtypes.f16, dtypes.fp8e4m3))),
    pk.read_unsigned(0), pc.exp_section_size(x.faces if of.bfp_face_bytes else 0),
    pc.disable_pack_zero_flags(int(accumulate is not None)), pk.read_32b(1), pk.y_stride(16 * width),
    pk.z_stride(width * (1024 if y.row_major else 256)), pk.w_stride(width * (256 if y.row_major else 1024)),
    cfg.MATH.relu_mode(relu_mode), cfg.MATH.relu_threshold(relu_thresh), pk.l1_z_stride(0),
    cfg.PACK_ADDR_MOD[0].ysrc_incr(0 if y.row_major else 4), cfg.PACK_ADDR_MOD[0].ydst_incr(0 if y.row_major else 4),
    cfg.PACK_ADDR_MOD[2].ysrc_clear(int(not y.row_major)), cfg.PACK_ADDR_MOD[2].ysrc_incr(int(y.row_major)),
    cfg.PACK_ADDR_MOD[2].zsrc_incr(int(not y.row_major)), cfg.PACK_ADDR_MOD[2].zsrc_clear(int(need_z_clear)),
  )
  if accumulate is None or accumulate.op == "const": sets += (pc.l1_acc(0 if accumulate is None else accumulate.arg),)
  l1_base = Base(pc.l1_dest_addr, y)
  xx, xy = tt.SETADCXX(counters=adc, x_end=15), tt.SETADCXY(counters=adc, mask=11)
  zw = tt.SETADCZW(counters=adc, mask=5) if y.row_major else TX(tt.SETADCZW(counters=adc, mask=5), tt.AdcZW.ch0_z, DstCoord(x, "z"))
  src_w = TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face" if y.row_major else "w"))
  dst_w = tt.SETADC(counters=adc, channel=1, dim=3)
  packs: list = []
  if y.row_major:
    need_am3 = False
    for s in range(strips):
      base_face = s * nc
      s0 = (start + base_face) % 4
      first = 4 - s0
      split = bool(s0 and nc > first)
      if s > 0:
        packs += [tt.SETADCXY(counters=adc, mask=2), tt.SETADCZW(counters=adc, mask=1),
                  TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face", base_face))]
      single_face = mask is not None and (split or nc > 4)
      for row in range(x.rows):
        last_row = s == strips - 1 and row + 1 == x.rows
        zero_row = int(mask is not None and fill == 0.0 and (s * x.rows + row) >= mask[0])
        if single_face and not zero_row:
          for fc in range(nc):
            if fc > 0: packs.append(TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face", base_face + fc)))
            end = fc + 1 == nc
            last = end and last_row
            packs.append(tt.PACR(strided=1, rows=1, addr_mod=1 if last else 2 if end else 0, last=int(last)))
          if row + 1 < x.rows and nc > 1:
            packs.append(TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face", base_face)))
        else:
          if split:
            packs += [tt.PACR(strided=1, zero=zero_row, rows=(1 << first) - 1, addr_mod=0),
                      TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face", base_face + first))]
          for i in range(first if split else 0, nc, 4):
            end = i + 4 >= nc
            last = end and last_row
            if not end: need_am3 = True
            packs.append(tt.PACR(strided=1, zero=zero_row, rows=(1 << min(4, nc - i)) - 1, addr_mod=1 if last else 2 if end else 3, last=int(last)))
          if split and row + 1 < x.rows:
            packs.append(src_w if s == 0 else TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face", base_face)))
    if need_am3: sets += (cfg.PACK_ADDR_MOD[3].zsrc_incr(1),)
  else:
    packs = [
      tt.PACR(rows=(1 << min(x.rows, 4)) - 1,
              addr_mod=1 if (last := i == x.faces - 1 and j + 4 >= x.rows) else 2 if x.rows < 16 and j + 4 >= x.rows else 0, last=int(last))
      for i in range(x.faces) for j in range(0, x.rows, 4)
    ]
  body = (l1_base, xx, xy, zw, src_w, dst_w, *packs)
  return PackPlan("pack", cfg=sets, body=body, source=x.dtype, target=y.dtype, relu=relu, accumulate=accumulate, mask=mask, fill=fill)

def _named(o, fn: str) -> bool:
  """Whether `o` is the lane function called `fn`."""
  return isinstance(o.arg, Lanes) and isinstance(o.arg.fn, str) and o.arg.fn == fn

def _hoist_pack_rounding(ops):
  ops = list(ops)
  for i, loop in enumerate(ops):
    if loop.kind != "RANGE" or loop.arg.optional or i + 2 >= len(ops): continue
    op, pack = ops[i + 1 : i + 3]
    if (not _named(op, "round_bf16") or pack.kind != "PACK"
        or pack.src[0] is not op.dst[0] or op.src[0].scope == op.scope or op.src[0].offset.op != "const"):
      continue
    rounded = replace(op.dst[0], scope=loop.scope)
    ops[i], ops[i + 1], ops[i + 2] = replace(op, scope=loop.scope, dst=(rounded,)), loop, replace(pack, src=(rounded, *pack.src[1:]))
  return ops

# Selection

_SFPU_PLANS = {
  Bcast: _broadcast_plan, Scalar: lambda op: _scalar_plan(op.dst[0], op.arg.val),
  Stack: lambda op: _stack_plan(op.src, op.dst[0]), Shuffle: _shuffle_plan, Reduce: _reduce_plan,
}

def select(p):
  ops_in = _hoist_pack_rounding(p.ops)
  idx = ProgramIndex(ops_in)
  users = idx.users

  def virtual_zero(x) -> bool:
    def is_acc(u, v, scope): return u.kind == "FPU" and u.arg.kind in ACCUMULATING and u.src[0] is v and u.scope == scope
    if len(users.get(x.id, ())) != 1: return False
    (user,) = users[x.id]
    if user.scope != x.scope or not any(a is x for a in user.src): return False
    if is_acc(user, x, x.scope): return True
    if user.kind == "RANGE" and not user.arg.optional:
      a = next(a for v, a in zip(user.src, user.dst) if v is x)
      return len(users.get(a.id, ())) == 1 and is_acc(users[a.id][0], a, user.scope + (user.id,))
    return False

  following = {(op.id, key): nxt for key, uses in users.items() for op, nxt in itertools.pairwise(uses)}
  selected, banks, ops = {}, {}, []
  for op in ops_in:
    match op.kind:
      case "FPU" if op.arg.kind in ("widen", "widen_b"):
        bank = "B" if op.arg.kind == "widen_b" else "A"
        src = banks.pop(bank, None)
        if src is None or src.dst[0] is not op.src[0]:
          raise ValueError(f"{op.origin}: {op.arg.kind}() needs the Src{bank} token unpacked last, and Src{bank} no longer holds it")
        dt = selected[src.id].target or src.dst[0].dtype
        selected[op.id] = _widen_b_plan(op, dt) if bank == "B" else _widen_plan(op, dt)
      case "FPU" if op.arg.kind in ("movd2a", "movd2b"):
        bank = "B" if op.arg.kind == "movd2b" else "A"
        src = banks.get(bank)
        if src is None or src.dst[0] is not op.src[1]:
          raise ValueError(f"{op.origin}: {op.arg.kind}() needs the empty Src{bank} bank token")
        banks[bank] = op
        selected[op.id] = _movd2src_plan(op)
      case "UNPACK":
        (x,) = op.dst
        if x.space in ("A", "B"):
          if x.space in banks:
            raise ValueError(f"{op.origin}: Src{x.space} holds one token and the last one is unconsumed. Feed it to an FPU op first")
          if x.id not in users:
            raise ValueError(f"{op.origin}: nothing consumes this Src{x.space} token, so it would stay in the register. Remove the unpack or use it")
          banks[x.space] = op
        selected[op.id] = _unpack_plan(op)
      case "PACK":
        a = op.arg
        selected[op.id] = pack_plan(op.src[0], op.dst[0], a.relu, a.accumulate, a.mask, a.fill) if isinstance(a, Pack) else pack_plan(op.src[0], op.dst[0], *a)
      case "SFPU" if _named(op, "zero") and virtual_zero(op.dst[0]): selected[op.id] = _zeroacc_plan(op.dst[0])
      case "SFPU" if (fn := _SFPU_PLANS.get(type(op.arg))) is not None: selected[op.id] = fn(op)
      case "FPU":
        release = 0
        for x in op.src[-2:]:
          bit = 2 if x.space == "B" else 1
          if x.space not in banks or banks[x.space].dst[0] is not x:
            raise ValueError(f"{op.origin}: this Src{x.space} token is no longer in the register. Unpack it again just before this op")
          if (op.id, x.id) not in following:
            release |= bit
            del banks[x.space]
        selected[op.id] = _matrix_plan(op, release)
      case "RANGE" | "IF" | "END" | "ELSE" if banks:
        held = " and ".join(f"Src{k}" for k in sorted(banks))
        raise ValueError(f"{op.origin}: {held} still holds a token where a loop or branch begins or ends. Unpack and consume it on one side")
    if op.role == MATH or op.kind in ("UNPACK", "PACK"):
      for x in (*op.src, *op.dst):
        if x.space == "Dst" and x.dtype is not dtypes.f32:
          if op.kind in ("UNPACK", "PACK") and x.dtype in (dtypes.i32, dtypes.u32): continue
          if op.kind != "SFPU": raise TypeError("current Dst path requires f32")
        if x.valid and ((op.kind == "PACK" and selected[op.id].mask is None) or isinstance(selected.get(op.id), MatrixPlan)):
          raise NotImplementedError("mask padded faces before FPU or PACK")
    ops.append(replace(op, arg=selected[op.id]) if op.id in selected else op)
  if banks:
    held = " and ".join(f"Src{k}" for k in sorted(banks))
    raise ValueError(f"{p.name}: {held} still holds an unconsumed token at kernel exit")
  return replace(p, stage="select", ops=tuple(_fuse(ops, users)))

# **** Placement: coalescing and storage ****

@dataclass(frozen=True)
class Slot:
  at: int
  size: int
  index: Val | None = None
  depth: int = 1
  output: int | None = None
  ring: tuple[int, ...] = ()
  @property
  def end(self) -> int: return self.at + self.size

def _can_rotate_dst(k: int, owner: int | None, scope: tuple[int, ...], busy: list, loop_dst: dict, uses: list[Op]) -> bool:
  """Whether a loop's accumulator may alternate between the two Dst halves, so the packer drains one trip while the FPU fills the next.

  It needs the half to itself: zero, matrix products, then a pack in the same loop, with at most one in-place SFPU pass before the pack.
  """
  if owner is None or scope[-1] != owner or busy or loop_dst[owner] != {k} or len(uses) < 3: return False
  compute = uses[1:-1]
  if compute and isinstance(compute[-1].arg, SfpuPlan):
    ep = compute[-1]
    if ep.scope == scope and len(ep.src) == 1 and ep.arg.repeat is not None and ep.arg.repeat[1:] == (0, None) and not ep.arg.setup:
      compute = compute[:-1]
  return bool(
    compute and isinstance(uses[0].arg, ZeroAccPlan) and uses[-1].kind == "PACK" and uses[-1].scope == scope
    and not uses[-1].dst[0].row_major and all(isinstance(u.arg, MatrixPlan) and u.arg.kind in ACCUMULATING for u in compute)
  )

def _reads_first(plan, x, out) -> bool:
  """Whether a pass has loaded every row of `x` by the time it stores that row of `out`, so `out` may take the rows of `x`."""
  stored = set()
  for it in plan.body:
    if not isinstance(it, TX) or not isinstance(it.operand, Row): continue
    if it.operand.ref is out: stored.add(it.operand.off)
    elif it.operand.ref is x and it.operand.off in stored: return False
  return True

@dataclass(frozen=True)
class Step:
  """Parallel register moves, before the handoffs that let the next trip reuse L1."""
  opener: int
  values: tuple[Val, ...]

def _coalesce(p):
  """Decide which values share storage. A result takes over an operand that dies at its op; an operand that lives on is copied first.

  Returns the ops with those copies inserted, and `groups`, which maps a value id to the id whose storage it reuses.
  A loop's carried value, its body argument and the value its END hands back form one group, so an accumulator stays in place across trips.
  The sources of an ELSE or END are what the arm it closes hands to the join, so their copies go at the end of that arm.
  """
  idx = ProgramIndex(p.ops)
  last = {x.id: o.id for o in p.ops for x in o.src}
  ids, groups, headers, ops = count(-1, -1), {}, {}, []
  roles = {o.role for o in p.ops if o.role is not None}
  if any(o.kind in ("RANGE", "END") and o.src for o in p.ops): roles.add(MATH)  # join copies

  def group(x): return groups.get(x.id, x.id)

  def copy(x, o: Op, into=None):
    i = next(ids)
    y = replace(x, id=i, offset=val(0), scope=o.scope)
    if into is not None: groups[i] = group(into)
    ops.append(Op(i, "SFPU", (x,), (y,), _stack_plan((x,), y, "copy"), MATH, o.origin, o.scope))
    return y

  def remap_plan(plan, old_ref, new_ref):
    if not isinstance(plan, InstPlan) or old_ref is new_ref: return plan
    body = tuple(
      replace(it, operand=replace(it.operand, ref=new_ref)) if isinstance(it, TX) and it.operand.ref is old_ref else it
      for it in plan.body
    )
    return replace(plan, body=body)

  def dies(x, o: Op) -> bool:
    return last[x.id] == o.id and x.scope == o.scope and x.offset is val(0)

  for o in p.ops:
    match o.kind:
      case "RANGE":
        args = []
        for x, a, y in zip(o.src, o.dst, idx.end_ops[o.id].dst):
          unique = sum(v.id == x.id for v in o.src) == 1
          init = x if dies(x, o) and unique else copy(x, o)
          groups[a.id] = groups[y.id] = group(init)
          args.append(init)
        headers[o.id] = o.dst
        o = replace(o, src=tuple(args))
      case "IF":
        end = idx.end_ops[o.id]
        headers[o.id] = end.dst
        # A conditional that returns the entire loop carry can join both arms in the carry's own slot.
        if len(end.dst) == 1 and idx.ends[o.id] + 1 < len(p.ops):
          after = p.ops[idx.ends[o.id] + 1]
          if after.kind == "END" and after.arg.opener in idx.loops and after.src == end.dst:
            groups[end.dst[0].id] = group(headers[after.arg.opener][0])
      case "ELSE" | "END" if o.src:
        opener, targets = o.arg.opener, headers[o.arg.opener]
        arm = replace(o, scope=o.scope + (opener if o.kind == "ELSE" or opener in idx.loops else ~opener,))
        prev = ops[-1]
        if len(targets) == 1 and targets[0].space == "Dst" and prev.dst == o.src and prev.scope == arm.scope:
          # A single-output lane pass can store directly to the join if it reads each aliased row first.
          target, out = group(targets[0]), o.src[0]
          if prev.kind == "UNPACK" or (isinstance(prev.arg, SfpuPlan) and prev.arg.exprs and not prev.arg.inplace and all(
              group(x) != target or (x.faces == out.faces and x.offset is val(0) and _reads_first(prev.arg, x, out)) for x in prev.src)):
            groups[out.id] = target
        # Write destinations whose old values are dead first. Each cycle (including a swap) needs one temporary.
        values = list(o.src)
        moves = {i: group(y) for i, (x, y) in enumerate(zip(values, targets)) if group(x) != group(y)}
        while moves:
          live = {group(values[i]) for i in moves}
          if (i := next((k for k, dest in moves.items() if dest not in live), None)) is None:
            i = next(iter(moves))
            values[i] = copy(values[i], arm)
          else:
            values[i] = copy(values[i], arm, targets[i])
            del moves[i]
        o = replace(o, src=tuple(values))
      case _ if isinstance(o.arg, InstPlan) and o.arg.inplace and o.src and o.src[0].space == "Dst":
        x, *rest = o.src
        acc = x if dies(x, o) else copy(x, o)
        groups[o.dst[0].id] = group(acc)
        o = replace(o, src=(acc, *rest), arg=remap_plan(o.arg, x, acc))
      case "COMM" if isinstance(o.arg, Multicast):
        x = o.src[0]
        if dies(x, o) and x.depth in (None, 1) and x.pitch == 1 and (x.depth == 1 or any(p.kind == "PACK" and p.dst[0].id == x.id for p in ops)):
          groups[o.dst[0].id] = group(x)
      case "SFPU" if o.arg.kind != "stack" and not o.arg.kind.endswith("_all"):
        taken = set()
        for out in o.dst:
          for x in o.src:
            if (x.id not in taken and dies(x, o) and all(v.faces == out.faces for v in o.src if v.id == x.id)
                and (len(o.dst) == 1 or _reads_first(o.arg, x, out))):
              groups[out.id] = group(x)
              taken.add(x.id)
              break
    if o.kind == "END" and isinstance(o.arg, Region) and (o.arg.scalars or load_refs(o.arg.test)):
      # A scalar result can feed a process even if it has no tile ops in the loop.
      # Its reads are explicit here so they participate in allocation and scheduling.
      r = o.arg
      refs = tuple(x for v in (*r.scalars, r.test) for x in load_refs(v))
      for role in sorted(roles):
        ops.append(Op(next(ids), "SCALAR", refs, (), Step(r.opener, r.scalars), role, o.origin, o.scope + (r.opener,)))
    ops.append(o)
  return ops, groups

def _allocate(p, ops, groups):
  """Give every storage group an L1 address or Dst rows for the span of ops it is live, and every automatic L1 ring its depth.

  Rings start as deep as their loop allows. When L1 overflows, the largest ring loses one stage and allocation runs again.
  """
  idx = ProgramIndex(ops)
  args = {x.id for x in p.inputs}
  outputs = {groups.get(x.id, x.id): x for x in p.outputs if x.space == "L1"}
  scratch = {x.id: x for x in p.scratch}
  spans, values, users, loop_dst = {}, {}, defaultdict(list), defaultdict(set)
  for i, o in enumerate(ops):
    for x in (*o.dst, *o.src, *op_load_refs(o)):
      if x.space not in ("L1", "Dst") or x.id in args: continue
      k = groups.get(x.id, x.id)
      values[x.id] = k
      if k not in spans and (whole := scratch.get(k)) is not None:
        # A scratch buffer first packed inside a region must outlive every trip: it is live from the outermost region it did not declare.
        inner = o.scope[len(whole.scope):]
        spans[k] = [idx.pos[opener_of(inner[0])] if inner else i, i, whole, whole.scope]
      a = spans.setdefault(k, [i, i, x, o.scope])
      a[1] = max(i, a[1], *(idx.ends[l] for l in o.scope if l in idx.loops and l not in a[3]))
      if type(o.arg) is Barrier: a[1] = len(ops)  # peers can still be pulling after our last local use
      if isinstance(o.arg, Port) and x is o.arg.buffers(o)[0]: a[:2] = 0, len(ops)  # the sender can run ahead
    if o.role is not None:
      for k in {values[x.id] for x in (*o.src, *o.dst) if x.space == "Dst"}:
        users[k].append(o)
        for l in o.scope: loop_dst[l].add(k)
  spans = dict(sorted(spans.items(), key=lambda kv: kv[1][0]))
  # Try the real lifetime allocator before reducing any pipeline. Sequential loops can reuse L1.
  pack_groups = {values[o.dst[0].id] for o in ops if o.kind == "PACK" and o.dst[0].id in values}
  write_groups = {values[o.src[0].id] for o in ops if o.kind == "DMA" and o.arg == "write" and o.src[0].id in values}
  depths = {}
  for k, (_, _, x, scope) in spans.items():
    if x.space != "L1" or x.depth or k in outputs: continue
    if k in pack_groups and k not in write_groups: continue
    owner = next((l for l in reversed(scope) if l in idx.loops), None)
    if owner is not None: depths[k] = max(1, min(NOC_QUEUE_DEPTH, idx.loops[owner].bound.vmax))
  while True:
    try:
      slots = _assign(spans, outputs, idx, users, loop_dst, depths, p.l1_limit)
      break
    except L1Overflow:
      candidates = [k for k, d in depths.items() if d > 2]
      if not candidates:
        if 2 in depths.values():
          raise L1Overflow("L1 cannot fit double buffering. Reduce the block size or explicitly request depth=1") from None
        raise
      victim = max(candidates, key=lambda k: depths[k] * round_up(spans[k][2].nbytes, 64))
      depths[victim] -= 1
  placement = {i: slots[k] for i, k in values.items()}
  # Each mutated argument has a separate symbolic base address.
  for _, arg in p.updates:
    x = p.inputs[arg]
    placement[x.id] = Slot(0, x.nbytes, output=x.id)
  return placement

def _assign(spans, outputs, idx, users, loop_dst, depths, limit):
  """Place each group clear of the groups still live, in order of first use. Dst takes the lowest free rows. L1 goes above
  everything placed so far while that fits under `limit`, and reuses the lowest free gap only once it does not."""
  slots, active, l1_high = {}, [], DATA_BASE
  for k, (i, end, x, scope) in spans.items():
    if k in outputs:
      slots[k] = Slot(0, outputs[k].nbytes, output=outputs[k].id)
      continue
    owner = next((l for l in reversed(scope) if l in idx.loops), None)
    depth = 2 if x.space == "Dst" else depths.get(k, x.depth or 1)
    if x.space == "L1" and depth > 1 and owner is not None: end = max(end, idx.ends[owner])
    active = [a for a in active if a[0] >= i]
    busy = sorted((s.at, s.end) for _, space, s in active if space == x.space)
    if x.space == "Dst":
      at, size, loop_idx = 0, x.faces * 16, None
      if _can_rotate_dst(k, owner, scope, busy, loop_dst, users[k]):
        size, loop_idx = DST_F32_FACES * 16, idx.loops[owner].index
    else:
      loop_idx = idx.loops[owner].index if owner is not None else None
      size = round_up(x.nbytes, 64) * (depth if loop_idx is not None else 1)
      at = l1_high if l1_high + size <= limit else DATA_BASE
    for lo, hi in busy:
      if at < hi and lo < at + size: at = round_up(hi, 16)
    if x.space == "Dst" and at + size > DST_F32_FACES * 16:
      live = sum(hi - lo for lo, hi in busy) // 16
      raise ValueError(f"{idx.ops[i].origin}: Dst is full. This value needs {size // 16} faces and {live} of {DST_F32_FACES} hold other live values. "
                       "Pack one to L1 or consume it before making this one")
    if x.space == "L1" and at + size > limit: raise L1Overflow("L1 scratch exhausted")
    ring: tuple[int, ...] = ()
    if loop_idx is not None and depth > 1:
      ring = (owner,)  # type: ignore[assignment]
      if scope[-1] == owner and loop_idx.vmax and all(
          l in idx.loops and idx.loops[l].bound.op == "const" and idx.loops[l].test is None for l in scope):
        ring, loop_idx = scope, val(0)
        for l in ring: loop_idx = loop_idx * idx.loops[l].bound.arg + idx.loops[l].index
    slots[k] = Slot(at, size, loop_idx, depth if loop_idx is not None else 1, ring=ring)
    if x.space == "L1": l1_high = max(l1_high, round_up(at + size, 16))
    active.append((end, x.space, slots[k]))
  return slots

# **** Scheduling: handshakes between processes ****

@dataclass(frozen=True)
class Sync:
  """`dst` may not pass this point until `src` has reached it. With `credits`, `dst` may run that many trips ahead.

  `split` picks the channel: `via` is "sem" for hardware semaphore `slot`, or "counter" for the pair of L1 counters at address `slot`.
  """
  src: int
  dst: int
  reason: str
  credits: int = 0
  via: str | None = None
  slot: int = 0
  def __repr__(self) -> str: return f"{ROLES[self.src]} -> {ROLES[self.dst]} {self.reason} credits={self.credits}"

def _block_loops(p, idx: ProgramIndex) -> dict[int, set[int]]:
  """Find loops that pack disjoint slices of an L1 scratch allocation."""
  out, inits = defaultdict(set), {x.id: x for x in p.scratch}
  for o in p.ops:
    if o.kind != "PACK" or not o.dst or o.dst[0].id not in inits: continue
    buf, dst_ref = inits[o.dst[0].id], o.dst[0]
    inner = [l for l in o.scope[len(buf.scope):] if l in idx.loops and idx.loops[l].bound.op == "const" and idx.loops[l].test is None]
    for cut in range(len(inner)):
      tail = tuple(inner[cut:])
      if buf.tiles == (*(idx.loops[l].bound.arg for l in tail), *dst_ref.tiles):
        expected = val(0)
        for i, l in enumerate(tail): expected += idx.loops[l].index * prod(buf.tiles[i + 1:])
        if expected is dst_ref.offset:
          out[buf.id].update(tail)
          break
  return out

@dataclass(frozen=True)
class Access:
  """One process touching bytes `[start, end)` of a store."""
  op: Op
  space: str
  start: int
  end: int
  write: bool
  value: int

def _accesses(p, idx: ProgramIndex):
  """Every read and write in program order. A region whose bound loads an L1 scalar reads it in each process that runs the region."""
  participants = None
  def emit_acc(op, x, write: bool = False):
    if (s := p.placement.get(x.id)) is not None:
      yield Access(op, x.space if s.output is None else f"output {s.output}", s.at, s.end, write, x.id)
      if write and x.space == "Dst": yield Access(op, "Dst ports", 0, 1, True, x.id)
  for op in p.ops:
    if type(op.arg) is Barrier: continue  # schedule fences every process on both sides
    if op.role is None:
      if op.kind in ("RANGE", "IF") and (refs := op_load_refs(op)):
        if participants is None: participants = idx.region_participants()
        for role in sorted(participants[op.id]):
          rop = replace(op, role=role)
          for x in refs: yield from emit_acc(rop, x)
      continue
    for write, refs in enumerate(((*op.src, *op_load_refs(op)), op.dst)):
      for x in refs:
        if not (isinstance(op.arg, Port) and x is op.arg.buffers(op)[0]): yield from emit_acc(op, x, bool(write))

def _common(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], bool]:
  """The scope two ops share, and whether they then part into the two arms of one branch."""
  i = 0
  while i < min(len(a), len(b)) and a[i] == b[i]: i += 1
  return a[:i], i < min(len(a), len(b)) and a[i] == ~b[i]

def _channels(p):
  """Find every handoff the storage plan implies: two processes touching the same bytes, at least one of them writing.

  Within a trip the later access waits for the earlier one. Around a loop the earlier access of the next trip waits for
  the later one of this trip, with `depth - 1` credits when the bytes are a ring. Returns `{op id: {(src, dst): (start, Sync)}}`,
  the syncs wanted just before each op.
  """
  idx = ProgramIndex(p.ops)
  loops = {lid for lid, r in idx.loops.items() if r.bound.vmax > 1}
  end_ids = {opener: o.id for opener, o in idx.end_ops.items()}
  packed = {o.dst[0].id: o for o in p.ops if o.kind == "PACK"}
  blocks = _block_loops(p, idx)
  pending: dict[int, dict[tuple[int, int], tuple[int, Sync]]] = defaultdict(dict)

  def request(before: int, a: Access, b: Access, reason: str, cred: int = 0):
    assert a.op.role is not None and b.op.role is not None
    edges, key, start = pending[before], (a.op.role, b.op.role), idx.pos[a.op.id]
    if key in edges:
      prev, sync = edges[key]
      if start <= prev and cred >= sync.credits: return
      start, cred = max(prev, start), min(sync.credits, cred)
    edges[key] = start, Sync(*key, reason, cred)

  accesses = list(_accesses(p, idx))
  cuts: dict[str, set[int]] = defaultdict(set)
  for a in accesses: cuts[a.space].update((a.start, a.end))
  indices = {space: {x: i for i, x in enumerate(sorted(xs))} for space, xs in cuts.items()}

  def key_of(a: Access, scope: tuple[int, ...]):
    slot = p.placement[a.value]
    tag = a.value if a.value in blocks or any(l in scope for l in slot.ring) else None
    return scope, a.op.role, a.write, tag

  def merge(last: dict, k, first: int, seq: int, a: Access):
    if k in last:
      old, s_idx, prev = last[k]
      if s_idx > seq: seq, a = s_idx, prev
      first = min(first, old)
    last[k] = first, seq, a

  history: dict = {}
  for seq, b in enumerate(accesses):
    slot, ix, sources = p.placement[b.value], indices[b.space], {}
    for part in range(ix[b.start], ix[b.end]):
      scope, last = history.get((b.space, part), (b.op.scope, {}))
      if scope != b.op.scope:
        closed, last = last, {}
        for first, s_idx, a in closed.values():
          shared, opposite = _common(a.op.scope, b.op.scope)
          merge(last, key_of(a, a.op.scope[:len(shared) + 1] if opposite else shared), first, s_idx, a)
      for first, s_idx, a in last.values():
        if a.op.role != b.op.role and (a.write or b.write): sources[first, s_idx] = a
      merge(last, key_of(b, b.op.scope), seq, seq, b)
      history[b.space, part] = b.op.scope, last
    for k in sorted(sources):
      a = sources[k]
      scope, opposite = _common(a.op.scope, b.op.scope)
      producer = packed.get(b.value)
      if (not b.write and b.op.dma and a.op.role == PACK and producer is not None
          and producer.scope == b.op.scope and a.op.id < producer.id and len(scope) < len(b.op.scope) and loops.isdisjoint(scope)):
        continue
      if not opposite:
        before = b.op.id if scope == b.op.scope else opener_of(b.op.scope[len(scope)])
        request(before, a, b, "dataflow" if a.value == b.value else "alias" if b.space == "L1" else "Dst")
      for l in scope:
        if l not in loops or (a.value == b.value and l in blocks.get(a.value, ())): continue
        if opposite: request(end_ids[l], a, b, "branch reuse")
        ring = slot.ring if slot is p.placement[a.value] and not opposite else ()
        if ring and l in ring and (l != ring[-1] or slot.index.vmax < slot.depth): continue
        request(end_ids[l], b, a, "ring_credit" if b.space == "L1" else "Dst release", slot.depth - 1 if l in ring else 0)
  return pending

def schedule(p):
  """Insert one `SYNC` op for each handoff that is not already implied by the others.

  The forward pass keeps a vector clock per process and scope, so a sync that orders A before B and B before C covers A before C.
  The backward pass then drops every sync whose ordering no later reader needs.
  """
  pending = _channels(p)
  clocks = defaultdict(lambda: [[-1] * len(ROLES) for _ in ROLES])
  timeline, sent = [], set()
  for i, o in enumerate(p.ops):
    if edges := pending.get(o.id):
      scope = o.scope + (o.arg.opener,) if o.kind == "END" else o.scope
      clock, batch = clocks[scope], []
      for (src, dst), (start, sync) in edges.items():
        if (src, dst) in sent and not sync.credits: continue
        if not sync.credits: sent.add((src, dst))
        sender = clock[src].copy()
        sender[src] = i - 1
        batch.append((sender, clock[dst], sync))
        if not sync.credits: clock[dst] = list(map(max, clock[dst], sender))
      timeline.append((o, scope, batch, edges))
    if o.kind in ("RANGE", "IF", "END", "ELSE"): sent.clear()
    elif o.role is not None: sent = {s for s in sent if s[0] != o.role}
  live = defaultdict(lambda: [{} for _ in ROLES])
  keep: dict[int, list[tuple[tuple[int, ...], Sync]]] = defaultdict(list)
  for o, scope, batch, edges in reversed(timeline):
    inputs = live[scope]
    for (src, dst), (start, sync) in edges.items():
      key = src, sync.credits
      inputs[dst][key] = max(inputs[dst].get(key, -1), start)
    for sender, prior, sync in reversed(batch):
      wants = inputs[sync.dst]
      if not any(prior[r] < start <= sender[r] and cred >= sync.credits for (r, cred), start in wants.items()): continue
      keep[o.id].append((scope, sync))
      for (r, cred), start in list(wants.items()):
        if sender[r] >= start and cred >= sync.credits:
          del wants[r, cred]
          if r != sync.src:
            key = r, cred - sync.credits
            inputs[sync.src][key] = max(inputs[sync.src].get(key, -1), start)
  serial = count(min(o.id for o in p.ops) - 1, -1)
  roles = sorted({o.role for o in p.ops if o.role is not None})
  def mk_sync(sync, scope, origin): return Op(next(serial), "SYNC", arg=sync, scope=scope, origin=origin)
  for o in p.ops:
    if o.id in keep:
      for scope, sync in reversed(keep[o.id]): yield mk_sync(sync, scope, o.origin)
    if type(o.arg) is Barrier:
      for r in roles:
        if r != o.role: yield mk_sync(Sync(r, o.role, "arrive"), o.scope, o.origin)
    yield o
    if type(o.arg) is Barrier:
      for r in roles:
        if r != o.role: yield mk_sync(Sync(o.role, r, "release"), o.scope, o.origin)

def place(p):
  """Coalesce, allocate, then schedule: after this every value has storage and every cross-process dependency is a `SYNC`."""
  ops, groups = _coalesce(p)
  slots = _allocate(p, ops, groups)
  for i, o in enumerate(ops):
    if isinstance(o.arg, PackPlan) and o.dst[0].row_major:
      x = o.src[0]
      if x.offset.op != "const": raise ValueError("dynamic Dst indexing")
      start = (slots[x.id].at // 16 + x.offset.arg) % 4
      if start: ops[i] = replace(o, arg=pack_plan(x, o.dst[0], o.arg.relu, o.arg.accumulate, o.arg.mask, o.arg.fill, start=start))
  p = replace(p, stage="place", ops=tuple(ops), placement=slots)
  return replace(p, ops=tuple(schedule(p)))

# **** Stream split: one op list per process, one channel per handshake ****

# Pairs of producer/consumer counters in KERNEL_CTRL.
COUNTERS = KERNEL_CTRL

def _sem_bound(p, target, idx: ProgramIndex | None = None) -> int:
  """An upper bound on how far a sync's posts can run ahead of its waits. A hardware semaphore holds 15, so anything above uses an L1 counter."""
  s = target.arg
  if min(s.src, s.dst) < UNPACK: return 16
  if not target.scope: return 1
  idx = ProgramIndex(p.ops) if idx is None else idx
  trips = idx.trips(target.scope) + s.credits
  if trips <= 15: return trips
  edges = []
  for o in p.ops:
    if o.scope != target.scope: continue
    match o.kind:
      case "SYNC": edges.append((o.arg.src, o.arg.dst, o.arg.credits))
      case "UNPACK" if o.dst[0].space in ("A", "B"):
        edges.extend(((UNPACK, MATH, 0), (MATH, UNPACK, 2)))
  dist = {s.dst: 0}
  for _ in range(5):
    for u, v, w in edges:
      if u in dist and dist[u] + w < dist.get(v, 16): dist[v] = dist[u] + w
  return min(trips, s.credits + dist.get(s.src, 16) + 1)

def _alloc_credits(p, ops, addr: int) -> tuple[dict[int | str, int], int]:
  """Assign KERNEL_CTRL credit/flag slots for all communication ops after SYNC counters."""
  def alloc(n: int) -> int:
    nonlocal addr
    at, addr = addr, addr + n
    return at
  slots: dict[int | str, int] = {}
  ports: dict[int, int] = {}
  if any(isinstance(o.arg, (Port, RemoteRead)) for o in ops): slots["pull"] = alloc(16)
  for o in ops:
    if o.kind not in ("DMA", "COMM") or isinstance(o.arg, RemoteRead) or o.arg == "l1_copy": continue
    if isinstance(o.arg, Port):
      key = o.arg.buffers(o)[0].id
      if key not in ports: ports[key] = alloc(16 * max(len(o.arg.sources), len(o.arg.targets)))
      slots[o.id] = ports[key]
    elif isinstance(o.arg, Barrier): slots[o.id] = alloc(48 if isinstance(o.arg, Route) else 32)
    elif o.kind == "COMM":
      if o.arg != "exchange": slots[o.id] = alloc(32)
    elif isinstance(o.arg, Multicast): slots[o.id] = alloc(16 * (1 + p.placement[o.dst[0].id].depth))
  return slots, addr

def split(p):
  """Give each process its own op list. A region appears in every process that has work inside it. Each `SYNC` gets its channel,
  a hardware semaphore (TRISC to TRISC, while eight last) or an L1 counter, and appears in both of its processes."""
  idx = ProgramIndex(p.ops)
  streams = [[] for _ in ROLES]
  sem, addr = 0, COUNTERS
  active = {o.id: set() for o in p.ops if o.kind in ("RANGE", "IF")}
  ops = []
  for o in p.ops:
    roles = () if o.role is None else (o.role,)
    if o.kind == "SYNC":
      s = o.arg
      roles = s.src, s.dst
      if min(roles) >= UNPACK and sem < 8 and _sem_bound(p, o, idx) <= 15:
        o = replace(o, arg=replace(s, via="sem", slot=sem))
        sem += 1
      else:
        o = replace(o, arg=replace(s, via="counter", slot=addr))
        addr += 16
    for key in o.scope: active[opener_of(key)].update(roles)
    ops.append(o)
  if addr > KERNEL_CTRL + CTRL_MAX: raise L1Overflow("SYNC counters exceed control region")
  credit_slots, ctrl_end = _alloc_credits(p, ops, addr)
  if ctrl_end > KERNEL_CTRL + CTRL_MAX: raise L1Overflow("communication credits exceed control region")
  for o in ops:
    match o.kind:
      case "SYNC":
        for role in (o.arg.src, o.arg.dst): streams[role].append(replace(o, role=role))
      case "RANGE" | "IF" | "ELSE" | "END":
        for role in active[o.arg.opener]: streams[role].append(o)
      case _ if o.role is not None: streams[o.role].append(o)
  out = replace(p, stage="streams", ops=tuple(ops), streams=tuple(map(tuple, streams)),
                credit_slots=credit_slots, ctrl_end=ctrl_end)
  from tinybh.verify.safety import check_safe_program
  check_safe_program(out)
  return out

def semaphore(o) -> tuple:
  mask = 1 << o.arg.slot
  if o.role == o.arg.src: return (tt.SEMPOST(sems=mask),)
  return (tt.SEMWAIT(stall=tt.Stall.THREAD, sems=mask, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=mask))


# **** Dst pressure fitting: pass splitting and L1 auto-spilling on traced IR ****

def _lane_passes(selected):
  """The trace lane ops each selected SFPU pass covers, keyed by the id of every member."""
  by_id = {o.id: o for o in selected.trace.ops}
  passes = [[by_id[i] for i in o.arg.members] for o in selected.ops if o.kind == "SFPU" and getattr(o.arg, "members", ())]
  return {o.id: group for group in passes for o in group}

def _split_pass(p, group, reason):
  """Cut a pass in two after its middle operation: the first half keeps the pass, the rest becomes a new one."""
  cut = (len(group) - 1) // 2
  fresh = 1 + max((o.arg.group for o in p.ops if isinstance(o.arg, Lanes) and o.arg.group is not None), default=-1)
  later = {o.id for o in group[cut + 1:]}
  ops = tuple(replace(o, arg=replace(o.arg, group=fresh)) if o.id in later else o for o in p.ops)
  cut = group[cut]
  note = f"auto-split SFPU at {cut.dst[0]} ({reason})"
  return replace(p, ops=ops, lowering_notes=(*p.lowering_notes, note))

def _pressure(selected, reloads):
  """First-fit Dst intervals, with exactly the backend's join copies and aliases."""
  ops, groups = _coalesce(selected)
  idx = ProgramIndex(ops)
  spans, required = {}, []
  for i, o in enumerate(ops):
    need = set()
    for x in (*o.dst, *o.src):
      if x.space != "Dst": continue
      key = groups.get(x.id, x.id)
      need.add(key)
      span = spans.setdefault(key, [i, i, x.faces, o.scope])
      span[1] = max(i, span[1], *(idx.ends[l] for l in o.scope if l in idx.loops and l not in span[3]))
    need.update(groups[x.id] for l in o.scope if l in idx.loops for x in idx.by_id[l].dst)
    if o.id < 0 and o.scope and (arm := opener_of(o.scope[-1])) in idx.branches:
      need.update(groups.get(x.id, x.id) for x in idx.end_ops[arm].dst)
    required.append(need)
  active = {}
  for key, (i, end, size, _) in spans.items():
    active = {k: slot for k, slot in active.items() if slot[2] >= i}
    at = 0
    for lo, hi, _ in sorted(active.values()):
      if at < hi and lo < at + size: at = hi
    if at + size > DST_F32_FACES:
      op = next(o for o in ops[i:] if o.id >= 0)
      if ops[i].id < 0 and op.kind in ("END", "ELSE") and op.arg.opener in idx.branches: return op, None
      candidates = {k: x for o in ops[:i] for x in o.dst if (k := groups.get(x.id, x.id)) in active and k not in required[i]
                    and x.id >= 0 and x.id not in reloads and x.dtype is dtypes.f32 and not x.valid}
      choices = []
      def reads(sequence, loop=None):
        for user in sequence:
          for x in user.src:
            k = groups.get(x.id, x.id)
            if k in candidates and candidates[k].id == x.id and loop not in x.scope:
              choices.append(candidates.pop(k))
      reads(ops[i:])
      for l in reversed(ops[i].scope):
        if l in idx.loops: reads(ops[idx.pos[l]:i], l)
      if choices: return op, choices[-1]
      raise ValueError(f"{op.origin}: Dst cannot fit the simultaneous operands of {op.kind}")
    active[key] = at, at + size, end

def _renumber(p, ops):
  """Inserting ops shifts region ids. Preserve reference identity for fusion and UIR."""
  ids = {o.id: i for i, o in enumerate(ops) if o.kind in ("RANGE", "IF")}
  refs = {}
  def scope(s): return tuple(ids[k] if k >= 0 else ~ids[~k] for k in s)
  def remap(x: Any) -> Any:
    if isinstance(x, tuple): return tuple(map(remap, x))
    if isinstance(x, MemRef):
      if id(x) not in refs: refs[id(x)] = replace(x, scope=scope(x.scope), offset=remap(x.offset))
      return refs[id(x)]
    if isinstance(x, Val):
      if x.op in ("state", "result"): arg = (ids[x.arg[0]], x.arg[1])
      else: arg = ids[x.arg] if x.op == "index" else remap(x.arg)
      return node(x.op, remap(x.src), arg, x.vmin, x.vmax)
    if isinstance(x, Region): return Region(ids[x.opener], remap(x.bound), remap(x.index), remap(x.scalars), remap(x.test))
    if isinstance(x, (Pack, Scalar, Gather, Send, Multicast, Store, RemoteRead, Barrier, Port)):
      return replace(x, **{f.name: remap(getattr(x, f.name)) for f in fields(x)})
    return x
  result = tuple(Op(i, o.kind, remap(o.src), remap(o.dst), remap(o.arg), o.role, o.origin, scope(o.scope)) for i, o in enumerate(ops))
  hints = tuple(replace(h, opener=ids[h.opener]) for h in p.hints)
  return replace(p, ops=result, inputs=remap(p.inputs), outputs=remap(p.outputs), scratch=remap(p.scratch), hints=hints)

def _spill_join(p, op, t):
  """Let both arms pack the widest result to one scratch slot before closing."""
  idx = ProgramIndex(p.ops)
  end = idx.end_ops[op.arg.opener]
  slot = max(range(len(end.dst)), key=lambda i: end.dst[i].faces)
  x = end.dst[slot]
  buf = t.like(x, "L1", scope=end.scope)
  def omit(xs): return xs[:slot] + xs[slot+1:]
  ops = []
  for o in p.ops:
    if o.kind not in ("ELSE", "END") or o.arg.opener != end.arg.opener:
      ops.append(o)
      continue
    arm = o.arg.opener if o.kind == "ELSE" else ~o.arg.opener
    ops.append(Op(-1, "PACK", (o.src[slot],), (buf,), Pack(), PACK, o.origin, o.scope + (arm,)))
    ops.append(replace(o, src=omit(o.src), dst=omit(o.dst)))
    if o is end: ops.append(Op(-1, "UNPACK", (buf,), (x,), "unpack", UNPACK, o.origin, o.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf} across branch join"
  return _renumber(replace(p, scratch=(*p.scratch, buf), lowering_notes=(*p.lowering_notes, note)), ops)

def _spill(p, x, t, passes):
  """Pack once and reload in the consuming arm, before its fused lane pass."""
  buf, idx = t.like(x, "L1", scope=x.scope), ProgramIndex(p.ops)
  starts = {i: group[0].id for i, group in passes.items()}
  definition = next(o.id for o in p.ops if any(v.id == x.id for v in o.dst))
  before, replacements = {}, {}
  for user in idx.users[x.id]:
    scope = user.scope + ((user.arg.opener if user.kind == "ELSE" or user.arg.opener in idx.loops else ~user.arg.opener,)
                          if user.kind in ("ELSE", "END") else ())
    start = max(definition + 1, starts.get(user.id, user.id))
    if start not in before: before[start] = t.like(x, scope=scope)
    replacements[user.id] = before[start]
  ops = []
  for o in p.ops:
    if (y := before.get(o.id)) is not None: ops.append(Op(-1, "UNPACK", (buf,), (y,), "unpack", UNPACK, o.origin, y.scope))
    if (y := replacements.get(o.id)) is not None:
      o = replace(o, src=tuple(v if v.id != x.id else (y if v is x else replace(v, id=y.id, scope=y.scope)) for v in o.src))
    ops.append(o)
    if o.id == definition: ops.append(Op(-1, "PACK", (x,), (buf,), Pack(), PACK, o.origin, x.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf}"
  return _renumber(replace(p, lowering_notes=(*p.lowering_notes, note)), ops)

def _hoist(p):
  """Move broadcasts/reductions up to the pass boundary after their last input."""
  ops = list(p.ops)
  for i, o in enumerate(ops):
    if o.kind != "SFPU" or isinstance(o.arg, Lanes) or not o.src or any(x.space != "Dst" for x in o.src): continue
    srcs, j = {x.id for x in o.src}, i
    while j and isinstance(ops[j-1].arg, Lanes) and ops[j-1].scope == o.scope and not srcs & {x.id for x in ops[j-1].dst}: j -= 1
    while 0 < j < i and isinstance(ops[j-1].arg, Lanes) and ops[j-1].arg.group is not None and ops[j-1].arg.group == ops[j].arg.group: j += 1
    if j < i: ops[j:i+1] = [replace(x, id=k) for k, x in enumerate((o, *ops[j:i]), j)]
  return replace(p, ops=tuple(ops))

def fit(p, t):
  """Fuse SFPU passes and insert any needed L1 spills/splits so the trace fits in 16 Dst faces."""
  p = _hoist(fuse(p))
  if sum(x.faces for o in p.ops for x in o.dst if x.space == "Dst") <= min(8, DST_F32_FACES): return p
  reloads = set()
  while True:
    selected = select(replace(p, trace=p))
    passes = _lane_passes(selected)
    if (grp := next((g for op in selected.ops if op.kind == "SFPU" and len({x.id for x in op.src}) > 8
                     and len(g := passes.get(op.arg.members[-1], ()) if getattr(op.arg, "members", ()) else ()) > 1), None)):
      p = _split_pass(p, grp, "Dst operands")
      continue
    if (overflow := _pressure(selected, reloads)) is None: return p
    (op, victim), start = overflow, t.next_id
    p = _spill_join(p, op, t) if victim is None else _spill(p, victim, t, passes)
    reloads.update(range(start, t.next_id))
