"""Lowering: from traced ops to five scheduled instruction streams (`select` -> `place` -> `split`)."""
from __future__ import annotations
import functools, itertools, struct
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import count
from math import ceil
from typing import Any
from tinybh.runtime.abi import CTRL_MAX, DATA_BASE, DST_F32_FACES, KERNEL_CTRL, NOC_QUEUE_DEPTH, L1Overflow
from tinybh.autogen import cfg, tensix as tt
from tinygrad.dtype import DType, dtypes
from tinybh.helpers import round_up
from . import sfpu as lr
from .ir import MATH, PACK, ROLES, TX, UNPACK, Base, Bcast, DstCoord, Lanes, MemRef, Multicast, Op, Pack, ProgramIndex, Reduce, Region, Row, Scalar, Stack, Val
from .ir import Barrier, Gather, RemoteRead, Send, Shuffle, Store, load_refs, op_load_refs, opener_of, val

# **** Instruction selection: one plan per TRISC op ****

_FMT_NAMES = {dtypes.f32: "float", dtypes.tf32: "float", dtypes.bf16: "bfloat16", dtypes.f16: "half", dtypes.i32: "int", dtypes.u32: "uint"}
def fmt(dt: DType) -> str: return _FMT_NAMES.get(dt, dt.name)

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
    return f"{self.kind} {self.source.name}->{self.target.name}" if isinstance(self, (UnpackPlan, PackPlan, WidenPlan)) else self.kind

@dataclass(frozen=True, repr=False, kw_only=True)
class UnpackPlan(InstPlan):
  source: DType
  target: DType
  unit: int = 0
  invariant: int = 0  # Prefix length for repeated reads at a fixed address.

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
    return f"{self.kind} fidelity={self.fidelity}{('', ' bcast=col', ' bcast=row', ' bcast=scalar')[self.bcast]} release={('-', 'A', 'B', 'AB')[self.release]}"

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
  exprs: tuple[lr.LaneExpr, ...] = ()
  origins: tuple[str, ...] = ()
  repeat: tuple[int, int, int | None] | None = None
  macro: bool = False
  members: tuple[int, ...] = ()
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
    if op.arg not in ("zero", "ones") or y.space not in ("A", "B"): raise ValueError("expected a source bank fill")
    unit = int(y.space == "B")
    up, f = cfg.UNPACK[unit], cfg.DTYPE_FMT[fmt(y.dtype)]
    sets = (up.in_fmt(f.l1_fmt), up.out_fmt(f.l1_fmt), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](f.l1_fmt), up.lf8_e4m3(f.lf8_e4m3))
    fill = tt.UNPACR_NOP(unpacker=unit, set_dvalid=1, stall_own_bank=1, fill_neg_inf=2 if op.arg == "ones" else 0, mode=1)
    return UnpackPlan(op.arg, cfg=sets, body=(fill,), source=y.dtype, target=y.dtype, unit=unit)
  x, y = op.src[0], op.dst[0]
  if fmt(x.dtype) not in cfg.DTYPE_FMT: raise TypeError(f"unsupported unpack format {x.dtype}")
  target_dt = dtypes.tf32 if y.space != "Dst" and x.dtype is dtypes.f32 else x.dtype
  unit, direct = int(y.space == "B"), y.space == "Dst"
  up, adc, f = cfg.UNPACK[unit], (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit], cfg.DTYPE_FMT[fmt(x.dtype)]
  target = cfg.DF.TF32 if target_dt is dtypes.tf32 else cfg.DTYPE_FMT[fmt(target_dt)].l1_fmt
  size, nc = (2 if target in (cfg.DF.FLOAT16, cfg.DF.FLOAT16_B) else f.itemsize), (x.face_grid[-1] if x.row_major else 1)
  rm_2d = nc > 1 and x.rows > 1
  # Native tilize steps the pitch every 16 byte-format datums, but every 32 wider datums (two faces).
  tilize = rm_2d and f.itemsize == 1
  if rm_2d:
    strips = x.faces // nc
    if x.pitch != 1 or f.bfp_face_bytes or nc > 64 or strips > 255: raise ValueError("unsupported row-major unpack shape or format")
    x_dim, y_dim = (16, nc * x.rows) if tilize else (nc * 16, x.rows)
    z_dim, face_stride = strips, 256 * size
  else:
    count = max(i for i in range(1, 5) if x.faces % i == 0) if x.rows == 16 else 1
    if x.pitch != 1:
      if direct or f.bfp_face_bytes or x.rows != 16 or x.pitch > 255: raise ValueError("unsupported unpack stride")
      count = 1
    x_dim, y_dim, z_dim = count * x.rows * 16, x.pitch, x.faces // count
    if f.bfp_face_bytes and z_dim > 1: raise ValueError("BFP unpack requires one group")
    face_stride = (x_dim if z_dim == 1 else count * 256) * size
  sets = [up.in_fmt(f.l1_fmt), up.out_fmt(target), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](target),
          up.lf8_e4m3(f.lf8_e4m3), up.x_dim(x_dim), up.y_dim(y_dim), up.z_dim(z_dim), up.w_dim(0),
          up.tileize_mode(int(tilize)), up.tileize_row_pitch(nc if tilize else 0),
          up.transpose(int(op.arg == "transpose")), up.row_stride(16 * size), up.face_stride(face_stride), up.unpack_to_dst[0](direct)]
  prefix: list[Any] = []
  if unit == 0:
    sets += [up.tile_x_dim[0](x_dim), cfg.THREAD.srca_override_addr(not direct)]
    if direct: sets.append(up.w_stride(16 * 256 * size)); prefix.append(Base(up.dst_addr[0], y))
    else: sets.append(up.dst_addr[0](64))
  prefix.append(Base(up.base_addr[0], x))
  body = [tt.SETADCZW(counters=adc, mask=15)]
  def read(steps, last=False):
    return tt.UNPACR(unpacker=unit, steps=0 if last else steps, per_ctx=1, set_dvalid=int(last and not direct), last=1)
  if tilize:
    prefix.append(tt.SETADCXX(counters=adc, x_end=x.rows * 16 - 1))
    for strip in range(z_dim):
      body.append(tt.SETADCXY(counters=adc, mask=11))
      body += [read(0x14)] * (nc - 1)
      body.append(read(0x11, strip == z_dim - 1))
  elif rm_2d:
    for face in range(x.faces):
      col = face % nc
      body += [tt.SETADCXX(counters=adc, x_start=col * 16, x_end=col * 16 + 15), tt.SETADCXY(counters=adc, mask=10)]
      body += [read(0x44)] * (x.rows - 1)
      body.append(read(0x11 if col == nc - 1 else 0x10, face == x.faces - 1))
  else:
    prefix += [tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=x_dim - 1)]
    body += [read(0x11, i == z_dim - 1) for i in range(z_dim)]
  invariant = len(prefix) + int(not rm_2d and z_dim == 1)
  return UnpackPlan(op.arg, cfg=tuple(sets), body=(*prefix, *body), source=x.dtype, target=target_dt, unit=unit, invariant=invariant)

# TRISC1: the FPU

def _zeroacc_plan(out) -> ZeroAccPlan:
  zero = tt.ZEROACC(mode=1, fp32=1)
  return ZeroAccPlan("zeroacc", cfg=(cfg.MATH.fp32_dst_acc(1),),
                     body=tuple(TX(zero, tt.ZeroAcc.where, DstCoord(out, "face", i)) for i in range(out.faces)))

def _widen_plan(op, source_dt: DType, is_b: bool) -> WidenPlan:
  x, y = op.src[0], op.dst[0]
  if is_b:
    bcast, row = op.arg.bcast, op.arg.row
    if bcast in (2, 3): mode, step, incr, scoped = 2 + (bcast == 3), 8, dict(dst_incr=8), bool(op.scope and y.rows == 16 and x.faces == 1 and row == 0)
    elif y.rows >= 4: mode, step, incr, scoped = 4 + (bcast == 1), 4, dict(srcb_incr=4, dst_incr=4), bool(op.scope and y.rows == 16)
    else: mode, step, incr, scoped = int(bcast == 1), 1, {}, False
    mk, fld, clear = (lambda **k: tt.MOVB2D(mode=mode, **k)), tt.MovB2D.dst, dict(srcb_clear=1, dst_clear=1)
    src_off = lambda i, j: 16 * (0 if bcast in (2, 3) and x.faces == 1 else i) + (row if bcast in (2, 3) else j)
  else:
    bcast, row, step, incr, scoped = 0, 0, 8, dict(srca_incr=8, dst_incr=8), bool(op.scope and x.rows == 16)
    mk, fld, clear = (lambda **k: tt.MOVA2D(rows=2, **k)), tt.MovSrcDst.dst, dict(srca_clear=1, dst_clear=1)
    src_off = lambda i, j: 16 * i + j
  if scoped:
    am = cfg.addr_mod_sets(1, **incr) + cfg.addr_mod_sets(2, **clear)
    body = [TX(mk(addr_mod=1), fld, Row(y))] * ((16 // step) * y.faces - 1) + [TX(mk(addr_mod=2), fld, Row(y))]
  else:
    am = cfg.addr_mod_sets(0)
    body = [TX(mk(src=src_off(i, j)), fld, Row(y, 16 * i + j)) for i in range(y.faces) for j in range(0, y.rows, step)]
  return WidenPlan("widen_b" if is_b else "widen", cfg=(cfg.MATH.fp32_dst_acc(1), *am), body=(*body, tt.SETRWC(release=1 + is_b)),
                   release=1 + is_b, source=source_dt, target=dtypes.f32, bcast=bcast, row=row)

ELEMENTWISE = {"add": tt.ELWADD, "sub": tt.ELWSUB, "mul": tt.ELWMUL}
ACCUMULATING = ("mma", "mul", "gmpool", "sum_rows")

def _matrix_plan(op, release: int) -> MatrixPlan:
  kind, bcast, (out,) = op.arg.kind, op.arg.bcast, op.dst
  b, a = op.src[::-1] if kind == "sub" else op.src[-2:]
  half, af, bf = (2 if out.rows > 8 else 1), fmt(a.dtype), fmt(b.dtype)
  if cfg.DTYPE_FMT[af].exp_bits != cfg.DTYPE_FMT[bf].exp_bits: raise ValueError("incompatible source exponents")
  best, incr = cfg.fidelity_plan(af, bf)
  phases = best if op.arg.fidelity is None else op.arg.fidelity
  if type(phases) is not int or not 1 <= phases <= 4: raise ValueError("fidelity must be 1..4")
  sets = (cfg.MATH.fp32_dst_acc(1),)
  if kind == "mma":
    if out.rows == 4: raise NotImplementedError("4-row matrix multiply requires GAPOOL")
    sets += cfg.mvmul_addr_sets(max(phases, 2), half, incr)
    step = {i: TX(tt.MVMUL(addr_mod=i), tt.MvMul.dst, Row(out)) for i in (3, 4, 5, 6)}
    row = ([step[4], step[5]] if half == 2 else [step[5]]) * a.faces
    row[-1] = step[3]
    body = row * b.faces
    body[-1] = step[6]
    body *= phases
  else:
    sets += cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1)
    if kind in ELEMENTWISE:
      if kind != "mul": phases = 1
      bc, stride = tt.Broadcast(bcast), 8 if half == 2 else 16
      step = lambda mod: TX(ELEMENTWISE[kind](addr_mod=mod, broadcast=bc), tt.Elw.dst, Row(out))
      same_b = bc is tt.Broadcast.NONE or (bc is tt.Broadcast.COLUMN and b.faces == out.faces)
      if same_b or (b.faces == 1 and bc is not tt.Broadcast.COLUMN) or half == 1:
        b_inc = stride if (same_b or (bc is not tt.Broadcast.COLUMN and b.faces != 1)) else 0
        sets += cfg.addr_mod_sets(1, srca_incr=stride, srcb_incr=b_inc, dst_incr=stride)
        body = [step(1)] * (half * out.faces)
      else:
        sets += cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8 if bc is tt.Broadcast.COLUMN else 0, dst_incr=8)
        sets += cfg.addr_mod_sets(3, srca_incr=8, dst_incr=8, **(dict(srcb_clear=1) if bc is tt.Broadcast.COLUMN else dict(srcb_incr=16)))
        body = [step(1), step(3)] * out.faces
    else:
      phases, incr = (1 if kind == "gmpool" or cfg.DTYPE_FMT[af].man_bits <= 4 else 2), 1
      step = (lambda mod: TX(tt.GMPOOL(mode=1, addr_mod=mod), tt.Pool.dst, Row(out))) if kind == "gmpool" else (lambda mod: TX(tt.MVMUL(addr_mod=mod), tt.MvMul.dst, Row(out)))
      sets += cfg.addr_mod_sets(1, srca_incr=16, dst_incr=16)
      body = [step(1)] * out.faces
    if phases > 1:
      sets += cfg.addr_mod_sets(6, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_incr=incr)
      body[-1] = step(6)
      body *= phases
  body[-1] = replace(body[-1], word=body[-1].word.replace(addr_mod=2, release=release))
  return MatrixPlan(kind, cfg=sets, body=tuple(body), release=release, inplace=kind in ACCUMULATING, fidelity=phases, bcast=bcast)

# TRISC1: the SFPU, as fixed sequences

def _dst_format(x) -> tt.SfpuFormat: return tt.SfpuFormat.INT32 if x.dtype in (dtypes.i32, dtypes.u32, dtypes.bool) else tt.SfpuFormat.FP32
def _load_format(x, dst) -> tt.SfpuFormat: return tt.SfpuFormat.INT32_ALL if x.faces != dst.faces else _dst_format(x)
def _mem(op, reg: int, x, off: int) -> TX: return TX(op(lreg=reg, format=_dst_format(x)), tt.SfpuMem.addr, Row(x, off))
def _vector_plan(kind: str, body, **kw) -> SfpuPlan: return SfpuPlan(kind, cfg=(cfg.MATH.fp32_dst_acc(1),), body=tuple(body), uses_sfpu=True, **kw)

def _scalar_plan(out, v: Val) -> SfpuPlan:
  if out.dtype is not dtypes.i32: raise TypeError("splat requires i32 Dst")
  imm_w = list(lr.loadi(0, v.arg)) if v.op == "const" else [
    tt.SFPLOADI(lreg=0, mode=m) for m in ((tt.LoadImm.USHORT,) if 0 <= v.vmin and v.vmax <= 65535 else (tt.LoadImm.UPPER, tt.LoadImm.LOWER))]
  return _vector_plan("splat", [*imm_w, *(_mem(tt.SFPSTORE, 0, out, 16 * i + j) for i in range(out.faces) for j in range(0, max(out.rows, 4), 2))], scalar=v)

def _stack_plan(xs, out) -> SfpuPlan:
  return _vector_plan("stack", [w for k, x in enumerate(xs) for i in range(x.faces) for j in range(0, max(x.rows, 4), 2)
                             for off in (i * 16 + j,) for w in (_mem(tt.SFPLOAD, 0, x, off), _mem(tt.SFPSTORE, 0, out, k * x.faces * 16 + off))])

def _pred(cond, *ws) -> tuple: return (tt.SFPENCC(imm=1, mode=2), cond, *ws, tt.SFPENCC(imm=0, mode=2))
def _col_mask(col: int) -> tuple:
  return (tt.SFPIADD(src=15, imm=-(col & 14) & 15, dest=2, mode=5), tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=14), tt.SFPAND(src=3, dest=2))
def _fold_lanes(combine):
  for n in (1, 2, 4):
    for i in range(n): yield tt.SFPSHFT2(src=int(i != 0), dest=1, mode=3)
    yield combine

def _repeat_sfpu(kind: str, raw, srcs, dsts, stride: int, **kw) -> SfpuPlan:
  body = _to_symbolic_sfpu(tt.insert_sfp_nops(raw, cyclic=True), srcs, dsts)
  return SfpuPlan(kind, cfg=(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(7, dst_incr=stride)), body=body, uses_sfpu=True, repeat=(stride, 0, None), **kw)

def _shuffle_plan(op):
  (x,), a = op.src, op.arg
  raw, fmt_, stride = [], _dst_format(x), 4
  def shift(reg, n, mode=3): raw.extend((tt.SFPSHFT2(src=reg, dest=reg, mode=mode), tt.SFPNOP()) * n)
  def masked(mask, mode, *words, bias=0):
    raw.extend((tt.SFPLOADI(lreg=6, mode=tt.LoadImm.USHORT, imm=mask), tt.SFPAND(src=tt.LReg.LANE_X2, dest=6)))
    if bias: raw.append(tt.SFPIADD(src=6, dest=6, imm=bias & 0xfff, mode=5))
    raw.extend(_pred(tt.SFPSETCC(src=6, mode=mode), *words))
  def load(r, off): raw.append(tt.SFPLOAD(lreg=r, addr=off, format=fmt_))
  def store(r, off): raw.append(tt.SFPSTORE(lreg=r, addr=off, format=fmt_))
  if a.kind == "shift_rows":
    stride, (blocks, tail) = 16, divmod(abs(a.by), 4)
    order = (3, 2, 1, 0) if a.by > 0 else (0, 1, 2, 3)
    swap = (tt.SFPSWAP(src=0, dest=3), tt.SFPSWAP(src=1, dest=2)) if a.by > 0 else ()
    for h in (0, 2):
      for reg, group in enumerate(order):
        row = 4 * (group + (-blocks if a.by > 0 else blocks))
        if 0 <= row < x.rows: load(reg, row + h)
        else: raw.append(tt.SFPMOV(src=tt.LReg.ZERO, dest=reg))
      if tail:
        raw.extend((tt.SFPTRANSP(), *(tt.SFPMOV(src=tt.LReg.ZERO, dest=r) for r in range(x.rows, 4)), *swap, *([tt.SFPSHFT2(mode=1)] * tail), *swap, tt.SFPTRANSP()))
      for reg, group in enumerate(order):
        if 4 * group < x.rows: store(reg, 4 * group + h)
  else:
    load(0, 0); load(1, 2)
    if a.kind == "shift_cols":
      for p in (0, 1):
        q, r = divmod(p - a.by, 2)
        if abs(q) >= 8: store(tt.LReg.ZERO, 2 * p)
        else:
          if q <= 0: shift(r, -q, 4)
          else: shift(r, 8 - q); masked(14, 4, tt.SFPMOV(src=tt.LReg.ZERO, dest=r), bias=2 * (q - 8))
          store(r, 2 * p)
    elif a.kind == "sort_step":
      d, pairs, mode = a.by, ((0, 1),) if a.by == 1 else ((0, 2), (1, 3)), 1 if (a.by == 1) != a.descending else 9
      for lo, hi in pairs:
        if d > 1: raw.append(tt.SFPMOV(src=lo, dest=hi)); shift(hi, d // 2)
        raw.append(tt.SFPSWAP(src=hi, dest=lo, mode=mode))
      if a.size < 16: masked(a.size, 2, *(tt.SFPSWAP(src=j, dest=i) for i, j in pairs))
      if d > 1:
        for _, j in pairs: shift(j, 8 - d // 2)
        masked(d, 6, *(tt.SFPMOV(src=j, dest=i) for i, j in pairs))
      store(0, 0); store(1, 2)
    else:
      raw.append(tt.SFPSWAP(src=1, dest=0))
      if a.kind == "rotate_pairs": raw.append(tt.SFPMOV(src=0, dest=0, mode=1))
      store(0, 0); store(1, 2)
  return _repeat_sfpu(a.kind, raw, op.src, op.dst, stride, shuffle=a)

def _broadcast_plan(op) -> SfpuPlan:
  (x,), (out,), row, col = op.src, op.dst, op.arg.row, op.arg.col
  fmt_, name = _dst_format(x), f"broadcast row={row} col={col}"
  def col_fold(load_w): return (load_w, *_pred(tt.SFPSETCC(src=2, mode=2), tt.SFPMOV(src=9, dest=0)), *_fold_lanes(tt.SFPOR(src=1, dest=0)))
  if col is not None and row is None:
    setup = tuple(tt.insert_sfp_nops(_col_mask(col)))
    if out.rows == 16 and x.faces == out.faces:
      raw = [*col_fold(tt.SFPLOAD(lreg=0, format=fmt_, addr=2 * (col % 2))), tt.SFPSTORE(lreg=0, format=fmt_, addr=0), tt.SFPSTORE(lreg=0, format=fmt_, addr=2)]
      return _repeat_sfpu(name, raw, (x,), (out,), 4, setup=setup, bcast=op.arg)
    return _vector_plan(name, [w for i in range(x.faces) for j in range(0, x.rows, 4) for off in (16 * i + j,)
                               for w in (*col_fold(_mem(tt.SFPLOAD, 0, x, off + 2 * (col % 2))), *(_mem(tt.SFPSTORE, 0, out, off + h) for h in (0, 2)))],
                        setup=setup, bcast=op.arg)
  body = []
  for i in range(x.faces):
    start = 16 * i
    if col is not None: body.extend((*_col_mask(col), *col_fold(_mem(tt.SFPLOAD, 0, x, start + (row & ~3) + 2 * (col % 2)))))
    for base in ((0, 4) if col is None else (0,)):
      if col is None: body.append(_mem(tt.SFPLOAD, base, x, start + (row & ~3) + base // 2))
      body.extend(tt.SFPMOV(src=base, dest=base + k) for k in (1, 2, 3))
    body.append(tt.SFPTRANSP())
    body.extend(_mem(tt.SFPSTORE, row % 4 + (2 * (j % 4) if col is None else 0), out, start + j) for j in range(0, max(out.rows, 4), 2))
  return _vector_plan(name, body, bcast=op.arg)

def _reduce_plan(op) -> SfpuPlan:
  (x,), (out,), kind = op.src, op.dst, op.arg.kind
  def combine(reg: int = 1): return tt.SFPSWAP(src=reg, dest=0, mode=9) if "max" in kind else tt.SFPMAD(src_a=10, src_b=0, src_c=reg, dest=0)
  if kind in ("col_sum", "col_max"):
    body = [w for i in range(x.faces) for h in (0, 2) for off in (16 * i + h,) for w in (
      _mem(tt.SFPLOAD, 0, x, off), *(w for r in range(4, x.rows, 4) for w in (_mem(tt.SFPLOAD, 1, x, off + r), combine(1))),
      *(tt.SFPMOV(src=0, dest=k) for k in (1, 2, 3)), tt.SFPTRANSP(), *(combine(k) for k in range(1, min(x.rows, 4))), _mem(tt.SFPSTORE, 0, out, off))]
    return _vector_plan(kind, body, reduce=op.arg)
  full = kind in ("sum_all", "max_all")
  if full and x.rows != 1: raise ValueError("sum(over=all) expects row faces")
  if x.valid and (not full or len(x.tiles) != 2 or x.valid[0] != 1): raise ValueError("partial reduction requires a single logical row")
  raw = []
  for i in range(x.faces if full else 1):
    if (live := (min(16, x.valid[1] - 16 * i) if x.valid else 16)) <= 0: break
    for h in range(2):
      reg = int(i > 0 or h > 0)
      raw.append(tt.SFPLOAD(lreg=reg, format=tt.SfpuFormat.FP32, addr=16 * i + 2 * h))
      if live < 16:
        pad = tt.SFPLOADI(lreg=reg, mode=tt.LoadImm.FLOATB, imm=0xFF80) if kind == "max_all" else tt.SFPMOV(src=9, dest=reg)
        raw += [tt.SFPIADD(src=15, imm=h, dest=2, mode=5), tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=15),
                tt.SFPAND(src=3, dest=2), tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=live), *_pred(tt.SFPLE(src=2, dest=3, mode=1), pad)]
      if reg: raw.append(combine())
  per_chunk = tt.insert_sfp_nops([*raw, *_fold_lanes(combine())], cyclic=True)
  body = [w for i in range(out.faces) for j in range(0, out.rows, 4) for off in (16 * i + j,)
          for w in (*(TX(w, tt.SfpuMem.addr, Row(x, off + w.addr)) if isinstance(w, tt.SfpuMem) else w for w in per_chunk),
                    *(TX(tt.SFPSTORE(format=tt.SfpuFormat.FP32), tt.SfpuMem.addr, Row(out, off + h)) for h in (0, 2)))]
  return _vector_plan(kind, body, reduce=op.arg)

# TRISC1: the SFPU, as compiled lane expressions

def _expr(kind, args) -> lr.LaneExpr:
  if isinstance(kind, lr.LaneExpr): return lr.map_lane(kind, lambda u, _: args[u.slot] if isinstance(u, lr.LParam) else u)
  return lr.LConst(0.0) if kind == "zero" else lr.LUnary(kind, args[0], dtypes.f32)

def _to_symbolic_sfpu(words, sources, dsts) -> tuple:
  return tuple(TX(w, tt.SfpuMem.addr, Row((sources if w.op == tt.TensixOp.SFPLOAD else dsts)[w.addr // 16], w.addr % 16))
               if isinstance(w, tt.SfpuMem) else w for w in words)

def _lane_group(group, outs, inplace: bool):
  sources, env = [], {}
  for o in group:
    for x in o.src:
      if id(x) not in env:
        env[id(x)] = lr.LParam(len(sources), dtypes.i32) != 0 if x.dtype is dtypes.bool else lr.LParam(len(sources), x.dtype)
        sources.append(x)
    env[id(o.dst[0])] = _expr(o.arg.fn, [env[id(x)] for x in o.src])
  dsts, exprs = [o.dst[0] for o in outs], [env[id(o.dst[0])] for o in outs]
  if len(sources) >= 64 or len(dsts) >= 64: raise lr.SFPUError("an SFPU pass addresses at most 63 Dst values")
  name, dst, lane_row, is_macro = " -> ".join(o.arg.fn if isinstance(o.arg.fn, str) else "custom" for o in group), dsts[0], False, False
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
      pair = [w for p in (0, 1) for w in (tt.SFPIADD(imm=p, src=tt.LReg.LANE_X2, dest=compiled.lane, mode=5),
              *(w.replace(addr=w.addr + 2 * p) if isinstance(w, tt.SfpuMem) else w for w in compiled.body))]
    raw_words, setup = tuple(tt.insert_sfp_nops(pair or compiled.body, cyclic=True)), tuple(tt.insert_sfp_nops(compiled.setup))
    stride, drain, lane = (4 if pair else 2), 0, None if pair else compiled.lane
  body = _to_symbolic_sfpu(raw_words, sources, dsts)
  sets = [cfg.MATH.fp32_dst_acc(1)]
  if any(x.faces != dst.faces for x in sources): sets.extend(cfg.addr_mod_sets(7, dst_incr=16))
  elif dst.rows == 16 and lane is None and len(body) * dst.faces * 16 // stride >= 48 and len(body) > 1:
    sets.extend(cfg.addr_mod_sets(7, dst_incr=stride))
  plan = SfpuPlan(name, cfg=tuple(sets), setup=setup, body=body, uses_sfpu=True, exprs=tuple(exprs),
                  origins=tuple(x.origin for x in group), repeat=(stride, drain, lane), macro=is_macro,
                  members=tuple(x.id for x in group), lane_row=lane_row)
  return replace(group[-1], src=tuple(sources), dst=tuple(dsts), arg=plan)

PASS_OVERHEAD = 7

def pass_cost(o) -> int:
  plan, x = o.arg, o.dst[0]
  stride, drain, lane = plan.repeat
  return len(plan.setup) + (len(plan.body) + (lane is not None)) * x.faces * ceil(max(x.rows, 4) / stride) + drain + PASS_OVERHEAD

def _partition(lanes, users):
  n, at = len(lanes), {o.id: i for i, o in enumerate(lanes)}
  made, made_id = {id(o.dst[0]): i for i, o in enumerate(lanes)}, {o.dst[0].id: i for i, o in enumerate(lanes)}
  feeds, apart, shares = [set() for _ in range(n)], set(), defaultdict(set)
  for j, o in enumerate(lanes):
    for x in o.src:
      if (i := made.get(id(x))) is not None:
        feeds[i].add(j)
        if lanes[i].arg.pinned: apart.add((i, j))
      elif (i := made_id.get(x.id)) is not None: apart.add((i, j))
      else: shares[x.id].add(j)
  inside = [{made_id[x.id] for x in o.src if x.id in made_id} for o in lanes]

  def stored(members) -> list[int]:
    return [i for i in members if lanes[i].arg.pinned or not (rs := users.get(lanes[i].dst[0].id, ())) or any(at.get(u.id) not in members for u in rs)]

  def dies_here(i: int) -> bool:
    o = lanes[i]
    return len(o.src) == 1 and (x := o.src[0]).offset.op == "const" and not x.offset.arg and x.scope == o.scope and users[x.id][-1].id == o.id

  @functools.cache
  def build(members: tuple[int, ...], macro: bool = True):
    group, outs = [lanes[i] for i in members], [lanes[i] for i in stored(members)]
    if len({(x.dst[0].faces, x.dst[0].rows) for x in outs}) != 1: return None
    try: return _lane_group(group, outs, macro and len(members) == 1 and dies_here(members[0]))
    except lr.SFPUError:
      if len(group) == 1: raise
      return None

  cluster, owner = {i: (i,) for i in range(n)}, list(range(n))
  def own_of(extra: tuple[int, ...] = ()) -> list[int]: return owner if not extra else [extra[-1] if i in extra else owner[i] for i in range(n)]

  def order(extra: tuple[int, ...] = ()) -> list[int] | None:
    own = own_of(extra)
    keys = sorted(set(own))
    needs = {k: {own[i] for j in range(n) if own[j] == k for i in inside[j]} - {k} for k in keys}
    out, done = [], set()
    while len(out) < len(keys):
      if (k := next((k for k in keys if k not in done and needs[k] <= done), None)) is None: return None
      out.append(k); done.add(k)
    return out

  def peak(extra: tuple[int, ...] = ()) -> int | None:
    if (seq := order(extra)) is None: return None
    own, when, born, dies, faces = own_of(extra), {k: t for t, k in enumerate(seq)}, {}, {}, {}
    for j, o in enumerate(lanes):
      for x in o.src:
        if (i := made_id.get(x.id)) is not None and own[i] == own[j] and made.get(id(x)) == i: continue
        faces[x.id] = max(faces.get(x.id, 0), x.faces if i is None else lanes[i].dst[0].faces)
        born.setdefault(x.id, -1 if i is None else when[own[i]])
        dies[x.id] = len(seq) if i is None and any(u.id not in at for u in users.get(x.id, ())) else max(dies.get(x.id, -1), when[own[j]])
      x, rs = o.dst[0], users.get(o.dst[0].id, ())
      if o.arg.pinned or not rs or any(u.id not in at for u in rs):
        faces[x.id], dies[x.id] = x.faces, len(seq)
        born.setdefault(x.id, when[own[j]])
    return max((sum(f for v, f in faces.items() if born[v] <= t <= dies[v]) for t in range(len(seq))), default=0)

  def ext_reads(members) -> dict[int, MemRef]: return {x.id: x for i in members for x in lanes[i].src if made.get(id(x)) not in members}

  def resident(members) -> int:
    read, outs = ext_reads(members), [lanes[i].dst[0] for i in stored(members)]
    dying = sum(x.faces == outs[0].faces and all(at.get(u.id) in members for u in users.get(x.id, ())) for x in read.values()) if outs else 0
    return sum(x.faces for x in read.values()) + sum(x.faces for x in outs[min(dying, len(outs)):])

  while True:
    assert (held := peak()) is not None
    pairs = ({tuple(sorted((owner[i], owner[j]))) for i in range(n) for j in feeds[i] if owner[i] != owner[j]}
             | {tuple(sorted((owner[i], owner[j]))) for js in shares.values() for i in js for j in js if owner[i] < owner[j]})
    best = None
    for a, b in sorted(pairs):
      members = tuple(sorted((*cluster[a], *cluster[b])))
      if (len({lanes[i].dst[0].faces for i in members}) != 1 or any((i, j) in apart for i in members for j in members)
          or len(ext_reads(members)) > 8 or resident(members) > max(DST_F32_FACES, resident(cluster[a]), resident(cluster[b]))
          or (after := peak(members)) is None or after > max(DST_F32_FACES // 2, held) or (o := build(members)) is None):
        continue
      gain = pass_cost(build(cluster[a])) + pass_cost(build(cluster[b])) - pass_cost(o)
      if gain > 0 and (best is None or gain > best[0]): best = gain, a, b, members
    if best is None: break
    _, a, b, members = best
    del cluster[a], cluster[b]
    cluster[members[-1]] = members
    for i in members: owner[i] = members[-1]
  assert (seq := order()) is not None
  passes = [o for k in seq if (o := build(cluster[k])) is not None]
  for at_, o in enumerate(passes):
    if o.arg.macro and any(x.id == o.src[0].id for later in passes[at_ + 1:] for x in later.src):
      assert (rebuilt := build(cluster[at[o.id]], False)) is not None
      passes[at_] = rebuilt
  return passes

def _fuse(ops, users):
  run, runs, placed = 0, defaultdict(list), {}
  for at, o in enumerate(ops):
    if isinstance(o.arg, Lanes): runs[run].append(at)
    elif isinstance(o.arg, Region) or any(x.space == "Dst" for x in (*o.src, *o.dst)): run += 1
  for where in runs.values():
    lanes = [ops[at] for at in where]
    try: passes = _partition(lanes, users)
    except lr.SFPUError as e: raise lr.SFPUError(f"{lanes[-1].origin}: {e}") from e
    ends = {o.arg.members[-1] for o in passes}
    for at in where: placed[at] = None
    for at, o in zip((at for at in where if ops[at].id in ends), passes): placed[at] = replace(o, id=ops[at].id)
  for at, o in enumerate(ops):
    if at not in placed: yield o
    elif placed[at] is not None: yield placed[at]

# TRISC2: the packer

def _edge_mask_cfg(pk, x, y, mask: tuple[int, int] | None, fill: float) -> tuple:
  if mask is None:
    return (pk.edge_mode(0), pk.edge_mask[0](0xFFFF), pk.row_set_select(0), pk.row_set_mapping[0](0), pk.face_set_en(0), pk.reads_per_plane(16))
  mh, mw, (nr, nc) = *mask, y.face_grid[-2:]
  h, edge_masks, row_maps = nr * x.rows, [], []
  def intern(table: list[int], val_: int, msg: str) -> int:
    if val_ not in table:
      if len(table) >= 4: raise ValueError(msg)
      table.append(val_)
    return table.index(val_)
  mask_id = lambda m: intern(edge_masks, m, "pack edge mask needs at most 4 distinct column masks")
  if y.row_major:
    if nc > 16 or (mh < h and h > 16 and fill != 0.0): raise ValueError("unsupported row-major pack edge mask")
    row_maps = [sum(mask_id((1 << max(0, min(16, mw - fc * 16))) - 1) << (2 * fc) for fc in range(nc))]
    face_rmaps = [] if mh == h or fill == 0.0 else [0 if r < mh else 1 for r in range(h)]
    if face_rmaps: row_maps.append(sum(mask_id(0) << (2 * fc) for fc in range(nc)))
    reads = nc
  else:
    face_rmaps = [intern(row_maps, sum(mask_id(((1 << max(0, min(16, mw - (f % nc) * 16))) - 1) if r < max(0, min(x.rows, mh - ((f // nc) % nr) * x.rows)) else 0)
                                       << (2 * r) for r in range(x.rows)), "pack edge mask needs at most 4 distinct face row patterns")
                  for f in range(x.faces)]
    if len(row_maps) > 1 and x.faces > 16: raise ValueError("pack edge mask supports at most 16 distinct faces")
    reads = x.rows
  sets = [pk.edge_mode(int(fill != 0.0)), pk.reads_per_plane(reads),
          *(pk.edge_mask[i](m) for i, m in enumerate(edge_masks)), *(pk.row_set_mapping[i](rm) for i, rm in enumerate(row_maps))]
  if len(row_maps) == 1: sets += [pk.face_set_en(0), pk.row_set_select(0)]
  else: sets += [pk.face_set_en(1), pk.face_set_select(0), pk.face_set_mapping[0](sum(r << (2 * i) for i, r in enumerate(face_rmaps)))]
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
  pk, pc, adc, of = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK, cfg.DTYPE_FMT[fmt(y.dtype)]
  width = 2 if of.lf8_e4m3 else 4
  relu_mode, relu_thresh = (int(relu), 0) if type(relu) is bool else (3, struct.unpack("<I", struct.pack("<f", float(relu)))[0] >> 16)
  nc, strips = (y.face_grid[-1], x.faces // y.face_grid[-1]) if y.row_major else (1, 1)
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
  set_face = lambda off=0: TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face", off))
  zw = tt.SETADCZW(counters=adc, mask=5) if y.row_major else TX(tt.SETADCZW(counters=adc, mask=5), tt.AdcZW.ch0_z, DstCoord(x, "z"))
  src_w = set_face() if y.row_major else TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "w"))
  packs: list = []
  if y.row_major:
    need_am3 = False
    for s in range(strips):
      base_face, s0 = s * nc, (start + s * nc) % 4
      first, split = 4 - s0, bool(s0 and nc > 4 - s0)
      if s > 0: packs += [tt.SETADCXY(counters=adc, mask=2), tt.SETADCZW(counters=adc, mask=1), set_face(base_face)]
      single_face = mask is not None and (split or nc > 4)
      for row in range(x.rows):
        last_row, zero_row = s == strips - 1 and row + 1 == x.rows, int(mask is not None and fill == 0.0 and (s * x.rows + row) >= mask[0])
        if single_face and not zero_row:
          for fc in range(nc):
            if fc > 0: packs.append(set_face(base_face + fc))
            end = fc + 1 == nc
            packs.append(tt.PACR(strided=1, rows=1, addr_mod=1 if end and last_row else 2 if end else 0, last=int(end and last_row)))
          if row + 1 < x.rows and nc > 1: packs.append(set_face(base_face))
        else:
          if split: packs += [tt.PACR(strided=1, zero=zero_row, rows=(1 << first) - 1, addr_mod=0), set_face(base_face + first)]
          for i in range(first if split else 0, nc, 4):
            end = i + 4 >= nc
            need_am3 = need_am3 or not end
            packs.append(tt.PACR(strided=1, zero=zero_row, rows=(1 << min(4, nc - i)) - 1,
                                 addr_mod=1 if end and last_row else 2 if end else 3, last=int(end and last_row)))
          if split and row + 1 < x.rows: packs.append(src_w if s == 0 else set_face(base_face))
    if need_am3: sets += (cfg.PACK_ADDR_MOD[3].zsrc_incr(1),)
  else:
    packs = [tt.PACR(rows=(1 << min(x.rows, 4)) - 1,
                     addr_mod=1 if (last := i == x.faces - 1 and j + 4 >= x.rows) else 2 if x.rows < 16 and j + 4 >= x.rows else 0, last=int(last))
             for i in range(x.faces) for j in range(0, x.rows, 4)]
  body = (Base(pc.l1_dest_addr, y), tt.SETADCXX(counters=adc, x_end=15), tt.SETADCXY(counters=adc, mask=11), zw, src_w,
          tt.SETADC(counters=adc, channel=1, dim=3), *packs)
  return PackPlan("pack", cfg=sets, body=body, source=x.dtype, target=y.dtype, relu=relu, accumulate=accumulate, mask=mask, fill=fill)

def _named(o, fn: str) -> bool: return isinstance(o.arg, Lanes) and isinstance(o.arg.fn, str) and o.arg.fn == fn

_SFPU_PLANS = {
  Bcast: _broadcast_plan, Scalar: lambda op: _scalar_plan(op.dst[0], op.arg.val),
  Stack: lambda op: _stack_plan(op.src, op.dst[0]), Shuffle: _shuffle_plan, Reduce: _reduce_plan,
}

def _hoist(ops):
  ops = list(ops)
  for i, o in enumerate(ops):
    if o.kind == "SFPU" and not isinstance(o.arg, Lanes) and o.src and all(x.space == "Dst" for x in o.src):
      srcs, j = {x.id for x in o.src}, i
      while j and isinstance(ops[j - 1].arg, Lanes) and ops[j - 1].scope == o.scope and not srcs & {x.id for x in ops[j - 1].dst}: j -= 1
      if j < i: ops[j:i + 1] = [replace(x, id=k) for k, x in enumerate((o, *ops[j:i]), j)]
  for i, loop in enumerate(ops):
    if loop.kind == "RANGE" and not loop.arg.optional and i + 2 < len(ops):
      op, pack = ops[i + 1:i + 3]
      if _named(op, "round_bf16") and pack.kind == "PACK" and pack.src[0] is op.dst[0] and op.src[0].scope != op.scope and op.src[0].offset.op == "const":
        rounded = replace(op.dst[0], scope=loop.scope)
        ops[i:i + 3] = [replace(op, scope=loop.scope, dst=(rounded,)), loop, replace(pack, src=(rounded, *pack.src[1:]))]
  return ops

def select(p):
  ops_in = _hoist(p.ops)
  users = ProgramIndex(ops_in).users

  def virtual_zero(x) -> bool:
    is_acc = lambda u, v, sc: u.kind == "FPU" and u.arg.kind in ACCUMULATING and u.src[0] is v and u.scope == sc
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
        is_b = op.arg.kind == "widen_b"
        if (src := banks.pop("B" if is_b else "A", None)) is None or src.dst[0] is not op.src[0]:
          raise ValueError(f"{op.origin}: {op.arg.kind}() needs the last unpacked Src{'B' if is_b else 'A'} token")
        selected[op.id] = _widen_plan(op, selected[src.id].target or src.dst[0].dtype, is_b)
      case "UNPACK":
        (x,) = op.dst
        if x.space in ("A", "B"):
          if x.space in banks: raise ValueError(f"{op.origin}: Src{x.space} holds one token and the last one is unconsumed")
          if x.id not in users: raise ValueError(f"{op.origin}: nothing consumes this Src{x.space} token")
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
          if x.space not in banks or banks[x.space].dst[0] is not x:
            raise ValueError(f"{op.origin}: this Src{x.space} token is no longer in the register")
          if (op.id, x.id) not in following: release |= (2 if x.space == "B" else 1); del banks[x.space]
        selected[op.id] = _matrix_plan(op, release)
      case "RANGE" | "IF" | "END" | "ELSE" if banks:
        raise ValueError(f"{op.origin}: {' and '.join(f'Src{k}' for k in sorted(banks))} still holds a token across a loop or branch boundary")
    if op.role == MATH or op.kind in ("UNPACK", "PACK"):
      for x in (*op.src, *op.dst):
        if x.space == "Dst" and x.dtype is not dtypes.f32 and op.kind != "SFPU" and not (op.kind in ("UNPACK", "PACK") and x.dtype in (dtypes.i32, dtypes.u32)):
          raise TypeError("current Dst path requires f32")
        if x.valid and ((op.kind == "PACK" and selected[op.id].mask is None) or isinstance(selected.get(op.id), MatrixPlan)):
          raise NotImplementedError("mask padded faces before FPU or PACK")
    ops.append(replace(op, arg=selected[op.id]) if op.id in selected else op)
  if banks: raise ValueError(f"{p.name}: {' and '.join(f'Src{k}' for k in sorted(banks))} still holds an unconsumed token at kernel exit")
  return replace(p, stage="select", ops=tuple(_fuse(ops, users)))

# **** Placement: coalescing and storage ****

@dataclass(frozen=True, slots=True)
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
  if owner is None or scope[-1] != owner or busy or loop_dst[owner] != {k} or len(uses) < 3: return False
  compute = uses[1:-1]
  if compute and isinstance((ep := compute[-1]).arg, SfpuPlan) and ep.scope == scope and len(ep.src) == 1 and ep.arg.repeat is not None and ep.arg.repeat[1:] == (0, None) and not ep.arg.setup:
    compute = compute[:-1]
  return bool(compute and isinstance(uses[0].arg, ZeroAccPlan) and uses[-1].kind == "PACK" and uses[-1].scope == scope
              and not uses[-1].dst[0].row_major and all(isinstance(u.arg, MatrixPlan) and u.arg.kind in ACCUMULATING for u in compute))

def _reads_first(plan, x, out) -> bool:
  stored = set()
  for it in plan.body:
    if isinstance(it, TX) and isinstance(it.operand, Row):
      if it.operand.ref is out: stored.add(it.operand.off)
      elif it.operand.ref is x and it.operand.off in stored: return False
  return True

@dataclass(frozen=True, slots=True)
class Step:
  opener: int
  values: tuple[Val, ...]

def _remap_plan(plan, ref_map: dict[int, MemRef]):
  if not isinstance(plan, InstPlan) or not ref_map: return plan
  def sub(it):
    if isinstance(it, TX) and id(it.operand.ref) in ref_map: return replace(it, operand=replace(it.operand, ref=ref_map[id(it.operand.ref)]))
    return replace(it, ref=ref_map[id(it.ref)]) if isinstance(it, Base) and id(it.ref) in ref_map else it
  return replace(plan, body=tuple(map(sub, plan.body)))

def _coalesce(p):
  idx, last = ProgramIndex(p.ops), {x.id: o.id for o in p.ops for x in o.src}
  ids, groups, headers, ops = count(-1, -1), {}, {}, []
  roles = {o.role for o in p.ops if o.role is not None} | ({MATH} if any(o.kind in ("RANGE", "END") and o.src for o in p.ops) else set())
  group = lambda x: groups.get(x.id, x.id)
  dies = lambda x, o: last[x.id] == o.id and x.scope == o.scope and x.offset is val(0)

  def copy(x, o: Op, into=None):
    i = next(ids)
    y = replace(x, id=i, offset=val(0), scope=o.scope)
    if into is not None: groups[i] = group(into)
    plan = _repeat_sfpu("copy", (tt.SFPLOAD(format=_dst_format(x)), tt.SFPSTORE(format=_dst_format(y))), (x,), (y,), 2)
    ops.append(Op(i, "SFPU", (x,), (y,), plan, MATH, o.origin, o.scope))
    return y

  for o in p.ops:
    match o.kind:
      case "RANGE":
        args = []
        for x, a, y in zip(o.src, o.dst, idx.end_ops[o.id].dst):
          init = x if dies(x, o) and sum(v.id == x.id for v in o.src) == 1 else copy(x, o)
          groups[a.id] = groups[y.id] = group(init)
          args.append(init)
        headers[o.id], o = o.dst, replace(o, src=tuple(args))
      case "IF":
        end = idx.end_ops[o.id]
        headers[o.id] = end.dst
        if len(end.dst) == 1 and idx.ends[o.id] + 1 < len(p.ops):
          after = p.ops[idx.ends[o.id] + 1]
          if after.kind == "END" and after.arg.opener in idx.loops and after.src == end.dst:
            groups[end.dst[0].id] = group(headers[after.arg.opener][0])
      case "ELSE" | "END" if o.src:
        opener, targets = o.arg.opener, headers[o.arg.opener]
        arm, prev = replace(o, scope=o.scope + (opener if o.kind == "ELSE" or opener in idx.loops else ~opener,)), ops[-1]
        if len(targets) == 1 and targets[0].space == "Dst" and prev.dst == o.src and prev.scope == arm.scope:
          target, out = group(targets[0]), o.src[0]
          if prev.kind == "UNPACK" or (isinstance(prev.arg, SfpuPlan) and prev.arg.exprs and not prev.arg.inplace and all(
              group(x) != target or (x.faces == out.faces and x.offset is val(0) and _reads_first(prev.arg, x, out)) for x in prev.src)):
            groups[out.id] = target
        values = list(o.src)
        moves = {i: group(y) for i, (x, y) in enumerate(zip(values, targets)) if group(x) != group(y)}
        while moves:
          live = {group(values[i]) for i in moves}
          if (i := next((k for k, dest in moves.items() if dest not in live), None)) is None:
            i = next(iter(moves)); values[i] = copy(values[i], arm)
          else: values[i] = copy(values[i], arm, targets[i]); del moves[i]
        o = replace(o, src=tuple(values))
      case _ if isinstance(o.arg, InstPlan) and o.arg.inplace and o.src and o.src[0].space == "Dst":
        x, *rest = o.src
        acc = x if dies(x, o) else copy(x, o)
        groups[o.dst[0].id] = group(acc)
        o = replace(o, src=(acc, *rest), arg=_remap_plan(o.arg, {} if x is acc else {id(x): acc}))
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
              groups[out.id] = group(x); taken.add(x.id); break
    if o.kind == "END" and isinstance(r := o.arg, Region) and (r.scalars or load_refs(r.test)):
      refs = tuple(x for v in (*r.scalars, r.test) for x in load_refs(v))
      for role in sorted(roles): ops.append(Op(next(ids), "SCALAR", refs, (), Step(r.opener, r.scalars), role, o.origin, o.scope + (r.opener,)))
    ops.append(o)
  return ops, groups

class _DstOverflow(ValueError):
  def __init__(self, idx, i, active, size):
    self.idx, self.i, self.active = idx, i, {k for k, (_, space, _) in active.items() if space == "Dst"}
    live = sum(active[k][2].size for k in self.active) // 16
    super().__init__(f"{idx.ops[i].origin}: Dst is full ({size // 16} faces needed, {live}/{DST_F32_FACES} live)")

def _allocate(p, ops, groups):
  idx, args = ProgramIndex(ops), {x.id for x in p.inputs}
  outputs, scratch = {groups.get(x.id, x.id): x for x in p.outputs if x.space == "L1"}, {x.id: x for x in p.scratch}
  spans, values, users, loop_dst = {}, {}, defaultdict(list), defaultdict(set)
  for i, o in enumerate(ops):
    for x in (*o.dst, *o.src, *op_load_refs(o)):
      if x.space != "Dst" and (x.space != "L1" or x.id in args): continue
      values[x.id] = k = groups.get(x.id, x.id)
      if k not in spans and (whole := scratch.get(k)) is not None:
        inner = o.scope[len(whole.scope):]
        spans[k] = [idx.pos[opener_of(inner[0])] if inner else i, i, whole, whole.scope]
      a = spans.setdefault(k, [i, i, x, o.scope])
      a[1] = len(ops) if type(o.arg) is Barrier else max(i, a[1], *(idx.ends[l] for l in o.scope if l in idx.loops and l not in a[3]))
    if o.role is not None:
      for k in {values[x.id] for x in (*o.src, *o.dst) if x.space == "Dst"}:
        users[k].append(o)
        for l in o.scope: loop_dst[l].add(k)
  spans = dict(sorted(spans.items(), key=lambda kv: kv[1][0]))
  pack_groups = {values[o.dst[0].id] for o in ops if o.kind == "PACK" and o.dst[0].id in values}
  write_groups = {values[o.src[0].id] for o in ops if o.kind == "DMA" and o.arg == "write" and o.src[0].id in values}
  depths = {k: max(1, min(NOC_QUEUE_DEPTH, idx.loops[owner].bound.vmax))
            for k, (_, _, x, scope) in spans.items()
            if x.space == "L1" and not x.depth and k not in outputs and not (k in pack_groups and k not in write_groups)
            and (owner := next((l for l in reversed(scope) if l in idx.loops), None)) is not None}
  while True:
    try: slots = _assign(spans, outputs, idx, users, loop_dst, depths, p.l1_limit); break
    except L1Overflow:
      if not (candidates := [k for k, d in depths.items() if d > 2]):
        if 2 in depths.values(): raise L1Overflow("L1 cannot fit double buffering. Reduce the block size or explicitly request depth=1") from None
        raise
      depths[max(candidates, key=lambda k: depths[k] * round_up(spans[k][2].nbytes, 64))] -= 1
  return {i: slots[k] for i, k in values.items()} | {p.inputs[arg].id: Slot(0, p.inputs[arg].nbytes, output=p.inputs[arg].id) for _, arg in p.updates}

def _assign(spans, outputs, idx, users, loop_dst, depths, limit):
  slots, active, l1_high = {}, {}, DATA_BASE
  for k, (i, end, x, scope) in spans.items():
    if k in outputs: slots[k] = Slot(0, outputs[k].nbytes, output=outputs[k].id); continue
    owner = next((l for l in reversed(scope) if l in idx.loops), None)
    depth = 2 if x.space == "Dst" else depths.get(k, x.depth or 1)
    if x.space == "L1" and depth > 1 and owner is not None: end = max(end, idx.ends[owner])
    active = {key: a for key, a in active.items() if a[0] >= i}
    busy = sorted((s.at, s.end) for _, space, s in active.values() if space == x.space)
    if x.space == "Dst":
      rot = _can_rotate_dst(k, owner, scope, busy, loop_dst, users[k])
      at, size, loop_idx = 0, (DST_F32_FACES if rot else x.faces) * 16, (idx.loops[owner].index if rot else None)
    else:
      loop_idx = idx.loops[owner].index if owner is not None else None
      size = round_up(x.nbytes, 64) * (depth if loop_idx is not None else 1)
      at = l1_high if l1_high + size <= limit else DATA_BASE
    for lo, hi in busy:
      if at < hi and lo < at + size: at = round_up(hi, 16)
    if x.space == "Dst" and at + size > DST_F32_FACES * 16: raise _DstOverflow(idx, i, active, size)
    if x.space == "L1" and at + size > limit: raise L1Overflow("L1 scratch exhausted")
    ring: tuple[int, ...] = ()
    if loop_idx is not None and depth > 1:
      ring = (owner,)  # type: ignore[assignment]
      if scope[-1] == owner and loop_idx.vmax and all(l in idx.loops and idx.loops[l].bound.op == "const" and idx.loops[l].test is None for l in scope):
        ring, loop_idx = scope, functools.reduce(lambda acc, l: acc * idx.loops[l].bound.arg + idx.loops[l].index, scope, val(0))
    slots[k] = Slot(at, size, loop_idx, depth if loop_idx is not None else 1, ring=ring)
    if x.space == "L1": l1_high = max(l1_high, round_up(at + size, 16))
    active[k] = end, x.space, slots[k]
  return slots

# **** Scheduling: handshakes between processes ****

@dataclass(frozen=True, slots=True)
class Sync:
  src: int
  dst: int
  reason: str
  credits: int = 0
  via: str | None = None
  slot: int = 0
  def __repr__(self) -> str: return f"{ROLES[self.src]} -> {ROLES[self.dst]} {self.reason} credits={self.credits}"

def _accesses(p, idx: ProgramIndex):
  participants = None
  def emit_acc(op, x, write: bool = False):
    if (s := p.placement.get(x.id)) is not None:
      yield (op, x.space if s.output is None else f"output {s.output}", s.at, s.end, write, x.id)
      if write and x.space == "Dst": yield (op, "Dst ports", 0, 1, True, x.id)
  for op in p.ops:
    if type(op.arg) is Barrier: continue
    if op.role is None:
      if op.kind in ("RANGE", "IF") and (refs := op_load_refs(op)):
        if participants is None: participants = idx.region_participants()
        for role in sorted(participants[op.id]):
          rop = replace(op, role=role)
          for x in refs: yield from emit_acc(rop, x)
      continue
    for write, refs in enumerate(((*op.src, *op_load_refs(op)), op.dst)):
      for x in refs: yield from emit_acc(op, x, bool(write))

def _common(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], bool]:
  i = 0
  while i < min(len(a), len(b)) and a[i] == b[i]: i += 1
  return a[:i], i < min(len(a), len(b)) and a[i] == ~b[i]

def _channels(p):
  idx = ProgramIndex(p.ops)
  loops = {lid for lid, r in idx.loops.items() if r.bound.vmax > 1}
  end_ids = {opener: o.id for opener, o in idx.end_ops.items()}
  packed = {o.dst[0].id: o for o in p.ops if o.kind == "PACK"}
  pending: dict[int, dict[tuple[int, int], tuple[int, Sync]]] = defaultdict(dict)

  def request(before: int, a, b, reason: str, cred: int = 0):
    edges, key, start = pending[before], (a[0].role, b[0].role), idx.pos[a[0].id]
    if key in edges:
      prev, sync = edges[key]
      if start <= prev and cred >= sync.credits: return
      start, cred = max(prev, start), min(sync.credits, cred)
    edges[key] = start, Sync(*key, reason, cred)

  accesses = list(_accesses(p, idx))
  cuts: dict[str, set[int]] = defaultdict(set)
  for _, sp, st, en, _, _ in accesses: cuts[sp].update((st, en))
  indices = {space: {x: i for i, x in enumerate(sorted(xs))} for space, xs in cuts.items()}
  key_of = lambda a, sc: (sc, a[0].role, a[4], a[5] if any(l in sc for l in p.placement[a[5]].ring) else None)
  def merge(last: dict, k, first: int, seq: int, a):
    if k in last:
      old, s_idx, prev = last[k]
      if s_idx > seq: seq, a = s_idx, prev
      first = min(first, old)
    last[k] = first, seq, a

  history: dict = {}
  for seq, b in enumerate(accesses):
    b_op, b_space, b_start, b_end, b_write, b_val = b
    slot, ix, sources = p.placement[b_val], indices[b_space], {}
    for part in range(ix[b_start], ix[b_end]):
      scope, last = history.get((b_space, part), (b_op.scope, {}))
      if scope != b_op.scope:
        closed, last = last, {}
        for first, s_idx, a in closed.values():
          shared, opposite = _common(a[0].scope, b_op.scope)
          merge(last, key_of(a, a[0].scope[:len(shared) + 1] if opposite else shared), first, s_idx, a)
      for first, s_idx, a in last.values():
        if a[0].role != b_op.role and (a[4] or b_write): sources[first, s_idx] = a
      merge(last, key_of(b, b_op.scope), seq, seq, b)
      history[b_space, part] = b_op.scope, last
    for k in sorted(sources):
      a = sources[k]
      scope, opposite = _common(a[0].scope, b_op.scope)
      producer = packed.get(b_val)
      if (not b_write and b_op.dma and a[0].role == PACK and producer is not None
          and producer.scope == b_op.scope and a[0].id < producer.id and len(scope) < len(b_op.scope) and loops.isdisjoint(scope)):
        continue
      if not opposite:
        request(b_op.id if scope == b_op.scope else opener_of(b_op.scope[len(scope)]), a, b,
                "dataflow" if a[5] == b_val else "alias" if b_space == "L1" else "Dst")
      for l in scope:
        if l not in loops: continue
        if opposite: request(end_ids[l], a, b, "branch reuse")
        ring = slot.ring if slot is p.placement[a[5]] and not opposite else ()
        if ring and l in ring and (l != ring[-1] or slot.index.vmax < slot.depth): continue
        request(end_ids[l], b, a, "ring_credit" if b_space == "L1" else "Dst release", slot.depth - 1 if l in ring else 0)
  return pending

def schedule(p):
  pending, clocks = _channels(p), defaultdict(lambda: [[-1] * len(ROLES) for _ in ROLES])
  timeline, sent = [], set()
  for i, o in enumerate(p.ops):
    if edges := pending.get(o.id):
      scope = o.scope + (o.arg.opener,) if o.kind == "END" else o.scope
      clock, batch = clocks[scope], []
      for (src, dst), (start, sync) in edges.items():
        if (src, dst) in sent and not sync.credits: continue
        if not sync.credits: sent.add((src, dst))
        sender = clock[src].copy(); sender[src] = i - 1
        batch.append((sender, clock[dst], sync))
        if not sync.credits: clock[dst] = list(map(max, clock[dst], sender))
      timeline.append((o, scope, batch, edges))
    if o.kind in ("RANGE", "IF", "END", "ELSE"): sent.clear()
    elif o.role is not None: sent = {s for s in sent if s[0] != o.role}
  live, keep = defaultdict(lambda: [{} for _ in ROLES]), defaultdict(list)
  for o, scope, batch, edges in reversed(timeline):
    inputs = live[scope]
    for (src, dst), (start, sync) in edges.items():
      inputs[dst][src, sync.credits] = max(inputs[dst].get((src, sync.credits), -1), start)
    for sender, prior, sync in reversed(batch):
      wants = inputs[sync.dst]
      if not any(prior[r] < start <= sender[r] and cred >= sync.credits for (r, cred), start in wants.items()): continue
      keep[o.id].append((scope, sync))
      for (r, cred), start in list(wants.items()):
        if sender[r] >= start and cred >= sync.credits:
          del wants[r, cred]
          if r != sync.src: inputs[sync.src][r, cred - sync.credits] = max(inputs[sync.src].get((r, cred - sync.credits), -1), start)
  serial, roles = count(min(o.id for o in p.ops) - 1, -1), sorted({o.role for o in p.ops if o.role is not None})
  mk = lambda s, sc, org: Op(next(serial), "SYNC", arg=s, scope=sc, origin=org)
  for o in p.ops:
    for scope, sync in reversed(keep.get(o.id, ())): yield mk(sync, scope, o.origin)
    if type(o.arg) is Barrier:
      for r in roles:
        if r != o.role: yield mk(Sync(r, o.role, "arrive"), o.scope, o.origin)
    yield o
    if type(o.arg) is Barrier:
      for r in roles:
        if r != o.role: yield mk(Sync(o.role, r, "release"), o.scope, o.origin)

def _spill_target(overflow, groups, reloads):
  idx, i = overflow.idx, overflow.i
  ops, current = idx.ops, idx.ops[i]
  op = next(o for o in ops[i:] if o.id >= 0)
  if current.id < 0 and op.kind in ("END", "ELSE") and op.arg.opener in idx.branches: return op, None
  need = ({groups.get(x.id, x.id) for x in (*current.dst, *current.src) if x.space == "Dst"}
          | {groups[x.id] for l in current.scope if l in idx.loops for x in idx.by_id[l].dst})
  if current.id < 0 and current.scope and (arm := opener_of(current.scope[-1])) in idx.branches:
    need.update(groups.get(x.id, x.id) for x in idx.end_ops[arm].dst)
  candidates = {k: x for o in ops[:i] for x in o.dst if (k := groups.get(x.id, x.id)) in overflow.active and k not in need
                and x.id >= 0 and x.id not in reloads and x.dtype is dtypes.f32 and not x.valid}
  choices = []
  def reads(seq, loop=None):
    for user in seq:
      for x in user.src:
        if (k := groups.get(x.id, x.id)) in candidates and candidates[k].id == x.id and loop not in x.scope:
          choices.append(candidates.pop(k))
  reads(ops[i:])
  for l in reversed(ops[i].scope):
    if l in idx.loops: reads(ops[idx.pos[l]:i], l)
  if choices: return op, choices[-1]
  raise ValueError(f"{op.origin}: Dst cannot fit the simultaneous operands of {op.kind}")

def _spill_op(op_id, kind, src, dst, origin, scope):
  op = Op(op_id, kind, (src,), (dst,), "unpack" if kind == "UNPACK" else None, UNPACK if kind == "UNPACK" else PACK, origin, scope)
  return replace(op, arg=_unpack_plan(op) if kind == "UNPACK" else pack_plan(src, dst))

def _spill_join(p, op, ref_ids, op_ids):
  end = ProgramIndex(p.ops).end_ops[op.arg.opener]
  slot = max(range(len(end.dst)), key=lambda i: end.dst[i].faces)
  x = end.dst[slot]
  buf, ops = replace(x, id=next(ref_ids), space="L1", offset=val(0), scope=end.scope, depth=None), []
  for o in p.ops:
    if o.kind not in ("ELSE", "END") or o.arg.opener != end.arg.opener: ops.append(o); continue
    arm = o.arg.opener if o.kind == "ELSE" else ~o.arg.opener
    ops += [_spill_op(next(op_ids), "PACK", o.src[slot], buf, o.origin, o.scope + (arm,)),
            replace(o, src=o.src[:slot] + o.src[slot + 1:], dst=o.dst[:slot] + o.dst[slot + 1:])]
    if o is end: ops.append(_spill_op(next(op_ids), "UNPACK", buf, x, o.origin, o.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf} across branch join"
  return replace(p, ops=tuple(ops), scratch=(*p.scratch, buf), lowering_notes=(*p.lowering_notes, note)), set()

def _spill(p, x, ref_ids, op_ids):
  buf, idx = replace(x, id=next(ref_ids), space="L1", offset=val(0), scope=x.scope, depth=None), ProgramIndex(p.ops)
  definition = next(o.id for o in p.ops if any(v.id == x.id for v in o.dst))
  before, replacements = {}, {}
  for user in idx.users[x.id]:
    scope = user.scope + ((user.arg.opener if user.kind == "ELSE" or user.arg.opener in idx.loops else ~user.arg.opener,)
                          if user.kind in ("ELSE", "END") else ())
    anchor = user.id
    if user.kind == "FPU":
      src_ids = {s.id for s in user.src if s.space in ("A", "B")}
      anchor = min((o.id for o in p.ops if o.scope == user.scope and o.kind == "UNPACK" and o.dst and o.dst[0].id in src_ids),
                   key=idx.pos.__getitem__, default=user.id)
    replacements[user.id] = before.setdefault(anchor, replace(x, id=next(ref_ids), offset=val(0), scope=scope))
  ops = []
  for o in p.ops:
    if (y := before.get(o.id)) is not None: ops.append(_spill_op(next(op_ids), "UNPACK", buf, y, o.origin, y.scope))
    if (y := replacements.get(o.id)) is not None:
      ref_map = {id(v): (y if v is x else replace(v, id=y.id, scope=y.scope)) for v in o.src if v.id == x.id}
      o = replace(o, src=tuple(ref_map.get(id(v), v) for v in o.src), arg=_remap_plan(o.arg, ref_map))
    ops.append(o)
    if o.id == definition: ops.append(_spill_op(next(op_ids), "PACK", x, buf, o.origin, x.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf}"
  return replace(p, ops=tuple(ops), lowering_notes=(*p.lowering_notes, note)), {y.id for y in before.values()}

def place(p):
  reloads: set[int] = set()
  ref_ids = count(max((x.id for x in (*p.inputs, *p.outputs, *p.scratch, *(v for o in p.ops for v in (*o.src, *o.dst)))), default=-1) + 1)
  op_ids = count(max((o.id for o in p.ops), default=-1) + 1)
  while True:
    ops, groups = _coalesce(p)
    try: slots = _allocate(p, ops, groups); break
    except _DstOverflow as overflow:
      op, victim = _spill_target(overflow, groups, reloads)
      p, added = _spill_join(p, op, ref_ids, op_ids) if victim is None else _spill(p, victim, ref_ids, op_ids)
      reloads |= added
  for i, o in enumerate(ops):
    if isinstance(o.arg, PackPlan) and o.dst[0].row_major:
      if (x := o.src[0]).offset.op != "const": raise ValueError("dynamic Dst indexing")
      if start := (slots[x.id].at // 16 + x.offset.arg) % 4:
        ops[i] = replace(o, arg=pack_plan(x, o.dst[0], o.arg.relu, o.arg.accumulate, o.arg.mask, o.arg.fill, start=start))
  p = replace(p, stage="place", ops=tuple(ops), placement=slots)
  return replace(p, ops=tuple(schedule(p)))

# **** Stream split: one op list per process, one channel per handshake ****

COUNTERS = KERNEL_CTRL

def _sem_bound(p, target, idx: ProgramIndex | None = None) -> int:
  s = target.arg
  if min(s.src, s.dst) < UNPACK: return 16
  if not target.scope: return 1
  idx = ProgramIndex(p.ops) if idx is None else idx
  if (trips := idx.trips(target.scope) + s.credits) <= 15: return trips
  edges = [e for o in p.ops if o.scope == target.scope for e in (
    ((o.arg.src, o.arg.dst, o.arg.credits),) if o.kind == "SYNC"
    else ((UNPACK, MATH, 0), (MATH, UNPACK, 2)) if o.kind == "UNPACK" and o.dst[0].space in ("A", "B") else ())]
  dist = {s.dst: 0}
  for _ in range(5):
    for u, v, w in edges:
      if u in dist and dist[u] + w < dist.get(v, 16): dist[v] = dist[u] + w
  return min(trips, s.credits + dist.get(s.src, 16) + 1)

def split(p):
  idx, streams, sem, addr, ops = ProgramIndex(p.ops), [[] for _ in ROLES], 0, COUNTERS, []
  active = {o.id: set() for o in p.ops if o.kind in ("RANGE", "IF")}
  for o in p.ops:
    roles = () if o.role is None else (o.role,)
    if o.kind == "SYNC":
      roles = o.arg.src, o.arg.dst
      if min(roles) >= UNPACK and sem < 8 and _sem_bound(p, o, idx) <= 15:
        o, sem = replace(o, arg=replace(o.arg, via="sem", slot=sem)), sem + 1
      else: o, addr = replace(o, arg=replace(o.arg, via="counter", slot=addr)), addr + 16
    for key in o.scope: active[opener_of(key)].update(roles)
    ops.append(o)
  if addr > KERNEL_CTRL + CTRL_MAX: raise L1Overflow("SYNC counters exceed control region")
  credit_slots: dict[int | str, int] = {}
  if any(isinstance(o.arg, RemoteRead) for o in ops): credit_slots["pull"], addr = addr, addr + 16
  for o in ops:
    if o.kind == "COMM" and not isinstance(o.arg, RemoteRead) and o.arg != "exchange": credit_slots[o.id], addr = addr, addr + 32
    elif o.kind == "DMA" and isinstance(o.arg, Multicast): credit_slots[o.id], addr = addr, addr + 16 * (1 + p.placement[o.dst[0].id].depth)
  if addr > KERNEL_CTRL + CTRL_MAX: raise L1Overflow("communication credits exceed control region")
  for o in ops:
    if o.kind == "SYNC":
      for role in (o.arg.src, o.arg.dst): streams[role].append(replace(o, role=role))
    elif o.kind in ("RANGE", "IF", "ELSE", "END"):
      for role in active[o.arg.opener]: streams[role].append(o)
    elif o.role is not None: streams[o.role].append(o)
  out = replace(p, stage="streams", ops=tuple(ops), streams=tuple(map(tuple, streams)), credit_slots=credit_slots, ctrl_end=addr)
  from tinybh.verify.safety import check_safe_program
  check_safe_program(out)
  return out
