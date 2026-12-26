"""Select bank lifetimes, fidelity and relocatable instruction bodies before placement."""

import itertools
from dataclasses import dataclass, replace

from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes

from . import lregs as lr
from .dsl import RawOp
from .hazard import check_words
from .uop import MATH, PACK, UNPACK


def fmt(dt):
  return {dtypes.f32: "float", dtypes.tf32: "float", dtypes.bf16: "bfloat16", dtypes.f16: "half"}.get(dt, dt.name)


@dataclass(frozen=True)
class MatrixPlan:
  kind: str
  fidelity: int
  release: int
  config: tuple
  words: tuple
  custom: bool = False

  def __repr__(self):
    tag = " custom" if self.custom else ""
    return f"{self.kind} fidelity={self.fidelity} release={('-', 'A', 'B', 'AB')[self.release]}{tag}"


class TxBuilder:
  """Raw Tensix + CFG builder for tx.* and impl= overrides across TRISC0/1/2."""

  def __init__(self, role, *, row=0, src_rows=(), release=0, faces=1, rows=16, fidelity=1, unit=0):
    self.role, self.row, self._src_rows = role, row, src_rows
    self.release, self.faces, self.rows, self.fidelity, self.unit = release, faces, rows, fidelity, unit
    self.actions = []

  def src(self, i=0):
    return self._src_rows[i]

  def cfg(self, *settings):
    self.actions.append(("cfg", settings))

  def base(self, field, src_idx=0):
    self.actions.append(("base", field, src_idx))

  def tx(self, *words):
    self.actions.append(("tx", words))


@dataclass(frozen=True)
class RawPlan:
  kind: str
  fn: object
  release: int = 0
  inplace: bool = False
  config: tuple = ()
  cfg_fields: tuple = ()
  custom: bool = True

  def __repr__(self):
    rel = f" release={('-', 'A', 'B', 'AB')[self.release]}" if self.release else ""
    return f"raw {self.kind}{rel}"


def _check_raw(op, fn, role, *, release=0, following=None, fidelity=1, base_config=(), inplace=False, kind="raw"):
  (out,) = op.dst
  following = following or {}
  src_dsts = sum(x.space == "Dst" for x in op.src)
  b = TxBuilder(role, row=0, src_rows=(0,) * src_dsts, release=release, faces=out.faces, rows=out.rows, fidelity=fidelity, unit=int(out.space == "B"))
  fn(b)
  words, cfg_fields, released, non_nops, sets_dvalid = [], [], 0, 0, False
  max_off = out.faces * 16
  for act in b.actions:
    if act[0] == "cfg":
      for f, _ in act[1]:
        if f.space is cfg.C and f.owner not in (-1, role - 2):
          raise ValueError(f"{op.origin}: wrong owner for {f.name}")
        cfg_fields.append(f)
    elif act[0] == "base":
      cfg_fields.append(act[1])
    else:
      for word in act[1]:
        if not isinstance(word, tt.Tensix):
          raise ValueError(f"{op.origin}: invalid TX {word!r}")
        words.append(word)
        if word == tt.NOP():
          continue
        non_nops += 1
        if getattr(word, "set_dvalid", 0):
          sets_dvalid = True
        w_rel = getattr(word, "release", 0)
        if role == MATH:
          if extra := w_rel & ~release:
            nxt = following["B" if extra & 2 else "A"]
            raise ValueError(f"{op.origin}: early release before mvmul #{nxt.id} at {nxt.origin}")
          if released & w_rel:
            raise ValueError(f"{op.origin}: duplicate bank release in impl")
          released |= w_rel
          if out.space == "Dst" and hasattr(word, "dst") and not 0 <= word.dst < max_off:
            raise ValueError(f"{op.origin}: dst {word.dst} outside [p.row, p.row+{max_off})")
  if not non_nops:
    raise ValueError(f"{op.origin}: impl changes fidelity phases, address modifiers or bank release")
  if role == MATH and released != release:
    raise ValueError(f"{op.origin}: impl changes fidelity phases, address modifiers or bank release")
  if role == UNPACK and out.space in ("A", "B") and not sets_dvalid:
    raise ValueError(f"{op.origin}: raw unpack into Src{out.space} must set DValid")
  check_words(words)
  return RawPlan(kind, fn, release=release, inplace=inplace, config=base_config, cfg_fields=tuple(cfg_fields))


def matrix(op, release, following):
  b, a = op.src[-2:]
  (out,) = op.dst
  half = 2 if out.rows > 8 else 1
  af, bf = fmt(a.dtype), fmt(b.dtype)
  if cfg.DTYPE_FMT[af].exp_bits != cfg.DTYPE_FMT[bf].exp_bits:
    raise ValueError("incompatible source exponents")
  best, incr = cfg.fidelity_plan(af, bf)
  phases = best if op.arg.fidelity is None else op.arg.fidelity
  if type(phases) != int or not 1 <= phases <= 4:
    raise ValueError("fidelity must be 1..4")
  config = (cfg.MATH.fp32_dst_acc(1), *cfg.mvmul_addr_sets(max(phases, 2), half, incr))
  if op.arg.kind == "add":
    config += cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8, dst_incr=8)
    body = [tt.ELWADD(addr_mod=1)] * (2 * out.faces)
  else:
    if out.rows == 4 and not op.arg.impl:
      raise NotImplementedError("4-row matrix multiply requires GAPOOL")
    blocks = out.faces * half
    body = [
      tt.MVMUL(addr_mod=4 if i % half else 5 if i % (half * a.faces) else 3 if i < blocks else 6) for i in range(1, blocks + 1)
    ] * phases
  body[-1] = body[-1].replace(addr_mod=2, release=release)
  if op.arg.impl:
    return _check_raw(op, op.arg.impl, MATH, release=release, following=following, fidelity=phases, base_config=config, inplace=op.arg.kind == "mma", kind=op.arg.kind)
  return MatrixPlan(op.arg.kind, phases, release, config, tuple(body))


@dataclass(frozen=True)
class MovePlan:
  transform: str
  source: DType
  target: DType


def select(p):
  selected = {}
  users = {}
  for o in p.ops:
    for x in o.src:
      users.setdefault(x.id, []).append(o)

  def virtual_zero(x):
    # ZEROACC clears validity bits. SFPU loads bypass those bits and would read stale data.
    if len(users.get(x.id, ())) != 1:
      return False
    (user,) = users[x.id]
    if user.scope != x.scope or x not in user.src:
      return False
    if user.kind == "FPU":
      return user.arg.kind == "mma"
    if user.kind == "RANGE" and user.arg.bound.vmin > 0:
      a = user.dst[user.src.index(x)]
      if len(users.get(a.id, ())) != 1:
        return False
      (body,) = users[a.id]
      return body.kind == "FPU" and body.arg.kind == "mma" and body.src[0] is a and body.scope == user.scope + (user.id,)
    return False

  # For each bank use, retain the next borrower for diagnostics and release on last use.
  following = {(op.id, key): nxt for key, uses in users.items() for op, nxt in itertools.pairwise(uses)}
  banks, ops = {}, []
  for op in p.ops:
    if op.kind == "MOVE" and op.arg == "widen":
      src = banks.pop("A", None)
      if src is None or src.dst[0] is not op.src[0]:
        raise ValueError("expected current SrcA")
      selected[op.id] = MovePlan("widen", selected[src.id].target, dtypes.f32)
    elif op.kind == "MAP":
      if isinstance(op.arg, str) and op.arg == "zero" and virtual_zero(op.dst[0]):
        selected[op.id] = "zeroacc"
    elif op.kind == "REDUCE":
      selected[op.id] = reduce_plan(op.src[0], op.arg)
    elif op.kind == "MOVE":
      (x,) = op.dst
      if x.space in ("A", "B"):
        if x.space in banks:
          raise ValueError(f"{op.origin}: overwriting live Src{x.space}")
        if x.id not in users:
          raise ValueError(f"{op.origin}: unused Src{x.space} would leave DValid set")
        banks[x.space] = op
      if isinstance(op.arg, RawOp):
        selected[op.id] = _check_raw(op, op.arg.fn, UNPACK, kind="unpack")
      else:
        if fmt(x.dtype) not in cfg.DTYPE_FMT:
          raise TypeError(f"unsupported unpack format {x.dtype}")
        target = dtypes.tf32 if x.space != "Dst" and x.dtype is dtypes.f32 else x.dtype
        selected[op.id] = MovePlan(op.arg, x.dtype, target)
    elif op.kind == "PACK" and isinstance(op.arg, RawOp):
      selected[op.id] = _check_raw(op, op.arg.fn, PACK, kind="pack")
    elif op.kind == "RAW_TX":
      release, borrowed = 0, {}
      for x in op.src:
        if x.space in ("A", "B"):
          bit = 2 if x.space == "B" else 1
          if x.space not in banks or banks[x.space].dst[0] is not x:
            raise ValueError(f"{op.origin}: expected current Src{x.space} handle")
          if (op.id, x.id) in following:
            borrowed[x.space] = following[op.id, x.id]
          else:
            release |= bit
            del banks[x.space]
      (out,) = op.dst
      if out.space in ("A", "B"):
        if out.space in banks:
          raise ValueError(f"{op.origin}: overwriting live Src{out.space}")
        if out.id not in users:
          raise ValueError(f"{op.origin}: unused Src{out.space} would leave DValid set")
        banks[out.space] = op
      selected[op.id] = _check_raw(op, op.arg.fn, MATH, release=release, following=borrowed, inplace=op.arg.inplace, kind="math")
    elif op.kind == "FPU":
      release, borrowed = 0, {}
      for x, bit in zip(op.src[-2:], (2, 1)):
        if x.space not in banks or banks[x.space].dst[0] is not x:
          raise ValueError(f"{op.origin}: expected current Src{x.space} handle")
        if (op.id, x.id) in following:
          borrowed[x.space] = following[op.id, x.id]
        else:
          release |= bit
          del banks[x.space]
      selected[op.id] = matrix(op, release, borrowed)
    elif banks and op.kind in ("RANGE", "IF", "END", "ELSE"):
      raise ValueError(f"{op.origin}: bank lifetime crosses control boundary")
    if op.role == MATH or op.kind in ("MOVE", "PACK"):
      is_raw = isinstance(selected.get(op.id), RawPlan)
      for x in (*op.src, *op.dst):
        if not is_raw and x.space == "Dst" and x.dtype is not dtypes.f32:
          raise TypeError("current Dst path requires f32")
        if not is_raw and x.valid and op.kind in ("FPU", "PACK"):
          raise NotImplementedError("mask padded faces before FPU or PACK")
    ops.append(replace(op, arg=selected[op.id]) if op.id in selected else op)
  return replace(p, stage="select", ops=tuple(_fuse(ops, users)))


@dataclass(frozen=True)
class LanePlan:
  kind: str
  words: tuple
  expr: lr.LaneExpr | None = None
  setup: tuple = ()
  stride: int = 2
  drain: int = 0
  lane: int | None = None
  origins: tuple = ()
  approx: tuple = ()

  def __repr__(self):
    return f"{self.kind} ({len(self.words)} SFPU instructions)"


def _expr(kind, args):
  if isinstance(kind, lr.LaneExpr):
    return lr.map_lane(kind, lambda u, _: args[u.slot] if isinstance(u, lr.LParam) else u)
  if kind == "zero":
    return lr.LConst(0.0)
  if kind == "maximum":
    return lr.maximum(*args)
  if len(args) == 2:
    return lr.LBinary(kind, *args, dtypes.f32)
  return lr.LUnary(kind, args[0], dtypes.f32)


def _lane_group(group, inplace):
  sources, env = [], {}
  for o in group:
    for x in o.src:
      if x not in env:
        env[x] = lr.LParam(len(sources), x.dtype)
        sources.append(x)
    expr = env[o.dst[0]] = _expr(o.arg, [env[x] for x in o.src])
  names = tuple(o.arg if isinstance(o.arg, str) else "custom" for o in group)
  name = " -> ".join(names)
  approx = tuple(u.op for u in lr.iter_lane(expr) if isinstance(u, lr.LUnary) and u.op.endswith("_fast"))
  dst = o.dst[0]
  if inplace and len(group) == 1 and (macro := lr.sfpu_macro_for(name, dst.rows)):
    setup, words, drain = lr.macro_words(macro)
    plan = LanePlan(name, words, expr, setup, 2 * macro.span, drain)
  else:
    # Synthetic face i encodes input slot i. Low four address bits survive interleaving.
    fmt = tt.SfpuFormat.FP32
    compiled = lr.compile_sfpu(expr, [i * 16 for i in range(len(sources))], [fmt] * len(sources), [0], fmt)
    pair = lr.interleave2(compiled) if len(sources) < 64 and compiled.lane is None else None
    body = tuple(tt.insert_sfp_nops(pair or compiled.body, cyclic=True))
    plan = LanePlan(name, body, expr, tuple(tt.insert_sfp_nops(compiled.setup)), 4 if pair else 2, lane=compiled.lane)
  return replace(o, src=tuple(sources), arg=replace(plan, origins=tuple(x.origin for x in group), approx=approx))


def _fuse(ops, users):

  def compile_group(group):
    first = group[0]
    x = first.src[0] if len(first.src) == 1 else None
    inplace = (
      x is not None and x.offset.op == "const" and not x.offset.arg and x.scope == first.scope and users[x.id][-1].id == first.id
    )
    try:
      yield _lane_group(group, inplace)
    except lr.SFPUError:
      if len(group) == 1:
        raise
      mid = len(group) // 2
      yield from compile_group(group[:mid])
      yield from compile_group(group[mid:])

  group = []
  for o in ops:
    candidate = o.kind == "MAP" and not (isinstance(o.arg, str) and o.arg == "zeroacc")
    if group and (not candidate or len(users[group[-1].dst[0].id]) != 1 or group[-1].dst[0] not in o.src):
      yield from compile_group(group)
      group = []
    if candidate:
      group.append(o)
    else:
      yield o
  if group:
    yield from compile_group(group)


def _mad(d, a, b, c, mode=0):
  return tt.SFPMAD(a=a, b=b, c=c, dest=d, mode=mode)


def reduce_plan(x, kind):
  """Reduce each 16-column row, or an entire vector of 1x16 faces."""
  full = kind == "sum_all"
  if full and x.rows != 1:
    raise ValueError("sum(over=all) expects row faces")
  if x.valid and (not full or len(x.shape) != 2 or x.valid[0] != 1):
    raise ValueError("partial reduction requires a single logical row")

  def combine():
    return tt.SFPSWAP(src=1, dest=0, mode=9) if kind == "row_max" else _mad(0, 10, 0, 1)

  words = []
  for i in range(x.faces if full else 1):
    live = min(16, x.valid[1] - 16 * i) if x.valid else 16
    if live <= 0:
      break
    for h in range(2):
      reg = int(i > 0 or h > 0)
      words.append(tt.SFPLOAD(lreg=reg, format=tt.SfpuFormat.FP32, addr=16 * i + 2 * h))
      if live < 16:
        # L15 is twice the lane number. The two halves hold even/odd columns.
        words += [
          tt.SFPIADD(src=15, imm=h, dest=2, mode=5),
          tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=15),
          tt.SFPAND(src=3, dest=2),
          tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=live),
          tt.SFPENCC(imm=1, mode=2),
          tt.SFPLE(src=2, dest=3, mode=1),
          tt.SFPMOV(src=9, dest=reg),
          tt.SFPENCC(imm=0, mode=2),
        ]
      if reg:
        words.append(combine())
  for n in (1, 2, 4):
    words.extend(tt.SFPSHFT2(src=int(i != 0), dest=1, mode=3) for i in range(n))
    words.append(combine())
  return LanePlan(kind, tuple(tt.insert_sfp_nops(words, cyclic=True)))
