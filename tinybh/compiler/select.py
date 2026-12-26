"""Select bank lifetimes, fidelity and relocatable instruction bodies before placement."""

import itertools
from dataclasses import dataclass, replace

from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes

from . import lregs as lr
from .hazard import check_words
from .uop import MATH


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


class Expansion:
  """Raw Tensix builder for impl= overrides. p.row is relocated to the allocated Dst row."""

  row = 1024

  def __init__(self, release, *, faces=1, rows=16, fidelity=1):
    self.release, self.faces, self.rows, self.fidelity = release, faces, rows, fidelity
    self.words, self.cfgs = [], []

  def tx(self, *words):
    self.words.extend(words)

  def cfg(self, *settings):
    self.cfgs.extend(settings)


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
  custom = False
  if op.arg.impl:
    p = Expansion(release, faces=out.faces, rows=out.rows, fidelity=phases)
    op.arg.impl(p)
    released, relocated, non_nops = 0, [], 0
    max_off = out.faces * 16
    for word in p.words:
      if not isinstance(word, tt.Tensix):
        raise ValueError(f"{op.origin}: invalid TX {word!r}")
      if word == tt.NOP():
        relocated.append(word)
        continue
      non_nops += 1
      w_rel = getattr(word, "release", 0)
      if extra := w_rel & ~release:
        nxt = following["B" if extra & 2 else "A"]
        raise ValueError(f"{op.origin}: early release before mvmul #{nxt.id} at {nxt.origin}")
      if released & w_rel:
        raise ValueError(f"{op.origin}: duplicate bank release in impl")
      released |= w_rel
      if hasattr(word, "dst"):
        if not p.row <= word.dst < p.row + max_off:
          raise ValueError(f"{op.origin}: dst {word.dst} outside [p.row, p.row+{max_off})")
        word = word.replace(dst=word.dst - p.row)
      elif isinstance(word, tt.SfpuMem) and word.addr >= p.row:
        if word.addr >= p.row + max_off:
          raise ValueError(f"{op.origin}: sfpu addr {word.addr} outside [p.row, p.row+{max_off})")
        word = word.replace(addr=word.addr - p.row)
      relocated.append(word)
    if not non_nops or released != release:
      raise ValueError(f"{op.origin}: impl changes fidelity phases, address modifiers or bank release")
    check_words(relocated)
    config = (*config, *p.cfgs)
    body = relocated
    custom = True
  return MatrixPlan(op.arg.kind, phases, release, config, tuple(body), custom=custom)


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
      if fmt(x.dtype) not in cfg.DTYPE_FMT:
        raise TypeError(f"unsupported unpack format {x.dtype}")
      target = dtypes.tf32 if x.space != "Dst" and x.dtype is dtypes.f32 else x.dtype
      selected[op.id] = MovePlan(op.arg, x.dtype, target)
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
      for x in (*op.src, *op.dst):
        if x.space == "Dst" and x.dtype is not dtypes.f32:
          raise TypeError("current Dst path requires f32")
        if x.valid and op.kind in ("FPU", "PACK"):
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
