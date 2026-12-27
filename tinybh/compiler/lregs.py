from __future__ import annotations
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes
from .lane import (
  BIG, GELU_LUT, LOG2E, RSQRT_FAST_C0, RSQRT_FAST_C1, RSQRT_POLY, SIG_LUT, SILU_LUT, TANH_LUT, _UNARY_MATH,
  LaneExpr, LBinary, LCast, LConst, LParam, LSf, LUnary, LWhere, SFPUError, arecip, exexp, exman, expand_lane,
  exp, exp2, exp2_fast, exp_fast, fold_cols, fold_rows, gelu, gelu_fast, iter_lane, lane, log2, lreg, lut6,
  lut6_regs, map_lane, maximum, minimum, poly, recip, recip_fast, ror8, rsqrt, rsqrt_fast, scale2, setexp,
  sigmoid, sigmoid_fast, silu, silu_fast, sqrt, tanh, tanh_fast, tile_idx, transpose4, where,
)
from .macros import SFPU_MACRO_OPS, SfpMacro, SfpSeq, bits, loadi, macro_words, sfpu_macro_for

__all__ = [
  "BIG", "GELU_LUT", "LOG2E", "RSQRT_FAST_C0", "RSQRT_FAST_C1", "RSQRT_POLY", "SIG_LUT", "SILU_LUT", "TANH_LUT",
  "SFPU_MACRO_OPS", "Compiled", "FMT", "FIXED", "Ins", "LaneExpr", "LBinary", "LCast", "LConst", "LParam", "LSf",
  "LUnary", "LWhere", "SFPUError", "Select", "SfpMacro", "SfpSeq", "VReg", "allocate", "arecip", "bits",
  "compile_sfpu", "exexp", "exman", "exp", "exp2", "exp2_fast", "exp_fast", "expand_lane", "fold_cols",
  "fold_rows", "gelu", "gelu_fast", "interleave2", "iter_lane", "lane", "loadi", "log2", "lreg", "lregs_written",
  "lut6", "lut6_regs", "macro_words", "map_lane", "maximum", "minimum", "mov", "poly", "recip", "recip_fast",
  "ror8", "rsqrt", "rsqrt_fast", "scale2", "setexp", "sfpu_macro_for", "sigmoid", "sigmoid_fast", "silu",
  "silu_fast", "sqrt", "tanh", "tanh_fast", "tile_idx", "transpose4", "where",
]

@dataclass(eq=False)
class VReg:
  name: str
  const: int | None = None
  reg: int | None = None

@dataclass(eq=False)
class Ins:
  emit: Callable[..., Sequence[tt.Tensix]]
  outs: list[VReg]
  src: list[VReg]
  tied: bool = False
  pins: tuple[int, ...] | None = None
  clobbers: frozenset[int] = frozenset()
  swap: int = 0
  vd: tuple[int, ...] = ()

FIXED = {0: tt.LReg.ZERO, 0x3F800000: tt.LReg.ONE, 0xBF800000: tt.LReg.NEG_ONE}
FMT: dict[DType, tt.SfpuFormat] = {
  dtypes.float32: tt.SfpuFormat.FP32, dtypes.bfloat16: tt.SfpuFormat.BF16,
  dtypes.float16: tt.SfpuFormat.FP16, dtypes.int32: tt.SfpuFormat.INT32,
}

def mov(d: int, s: int, neg: bool = False) -> list[tt.Tensix]:
  return [] if d == s and not neg else [tt.SFPMOV(src=s, dest=d, mode=int(neg))]

def lregs_written(ws: Sequence[tt.Tensix]) -> set[int]:
  regs = [1 << (w.lreg & 3) if isinstance(w, tt.SfpuMem) and w.op is tt.TensixOp.SFPLOADMACRO else w.lreg_writes for w in ws]
  return {r for m in regs for r in range(8) if m >> r & 1} | {w.target for w in ws if isinstance(w, tt.SfpuConfig) and 11 <= w.target <= 14}

def _const_val(u: LaneExpr) -> float | int | bool | None:
  while isinstance(u, LCast) and not u.bitcast: u = u.x
  return u.val if isinstance(u, LConst) else None

def _is_const(u: LaneExpr, v: float) -> bool:
  cv = _const_val(u)
  return cv is not None and cv == v

def _nonneg_int(u: LaneExpr) -> bool:
  if isinstance(u, LConst) and not isinstance(u.val, float): return int(u.val) >= 0
  return isinstance(u, LSf) and u.op == "lane"

def _zeros(a: LaneExpr, b: LaneExpr) -> tuple[LaneExpr, LaneExpr]:
  # SFPGT orders bits, so it finds -0.0 < 0.0. Rule out that one pair.
  u, v = _const_val(a), _const_val(b)
  if u is None and v is None:
    plus = (isinstance(a, LBinary) and a.op in ("add", "sub") and any(_const_val(x) for x in (a.a, a.b))) or (
      isinstance(a, LSf) and a.op == "abs"
    )
    return (a if plus else a + 0.0), b
  return (LConst(0.0, a.dtype) if u == 0 else a), (LConst(-0.0, b.dtype) if v == 0 else b)

_SF_UNARY = {
  "ror8": lambda d, a: [tt.SFPSHFT2(src=a, dest=d, mode=3)],
  "arecip": lambda d, a: [tt.SFPARECIP(src=a, dest=d)],
  "exexp": lambda d, a: [tt.SFPEXEXP(src=a, dest=d)],
  "exman": lambda d, a: [tt.SFPEXMAN(src=a, dest=d)],
  "abs": lambda d, a: [tt.SFPSETSGN(src=a, dest=d, mode=1)],
}
_BITWISE = {"and": tt.SFPAND, "or": tt.SFPOR, "xor": tt.SFPXOR}

class Select:
  def __init__(self, addrs: Sequence[int], formats: Sequence[tt.SfpuFormat]):
    self.addrs, self.formats = addrs, formats
    self.code: list[Ins] = []
    self.memo: dict[LaneExpr, VReg] = {}
    self.consts: dict[int, VReg] = {}
    self.held: dict[int, VReg] = {}
    self.lane: VReg | None = None
    self.table: dict[int, int] = {}
    self.loads: set[tuple[int, int]] = set()
    self.uses: dict[LaneExpr, int] = {}
    self.groups: dict[tuple[LaneExpr, ...], list[VReg]] = {}

  def const(self, v: int) -> VReg:
    v &= 0xFFFFFFFF
    if v not in self.consts: self.consts[v] = VReg(f"{v:#x}", v, int(FIXED[v]) if v in FIXED else None)
    return self.consts[v]

  def add(self, name: str, emit, *src: VReg, **kw) -> VReg:
    self.code.append(Ins(emit, [out := VReg(name)], list(src), **kw))
    return out

  def mad(self, a: VReg, b: VReg, c: VReg, mode: int = 0) -> VReg:
    return self.add("mad", lambda d, x, y, z: [tt.SFPMAD(a=x, b=y, c=z, dest=d, mode=mode)], a, b, c)

  def copy(self, v: VReg) -> VReg:
    return self.add(v.name, lambda d, s: mov(d, s), v)

  def two(self, name: str, word: Callable[[int, int], tt.Tensix], a: VReg, b: VReg) -> VReg:
    return self.add(name, lambda d, x, y: [word(d, y)], a, b, tied=True)

  def cond(self, c: LaneExpr, neg: bool = False) -> list[list[tuple[LBinary, bool]]]:
    match c:
      case LConst(v): return [[]] if bool(v) != neg else []
      case LUnary("not", x): return self.cond(x, not neg)
      case LBinary("and" | "or" as op, a, b):
        x, y = self.cond(a, neg), self.cond(b, neg)
        return x + y if (op == "or") != neg else [p + q for p in x for q in y]
      case LWhere(cc, t, f):
        return [p + q for n, x in ((False, t), (True, f)) for p in self.cond(cc, n) for q in self.cond(x, neg)]
      case LBinary("ne" | "eq" | "xor" as op, a, b) if a.dtype is dtypes.bool:
        same = (op == "eq") != neg
        return [p + q for n in (False, True) for p in self.cond(a, n) for q in self.cond(b, n if same else not n)]
      case LCast(x) if x.dtype is not dtypes.bool: return self.cond(x != 0, neg)
      case LBinary("ne" | "eq" | "lt"): return [[(c, neg)]]
      case _: raise SFPUError(f"no SFPU condition for {c}")

  def test(self, c: LBinary, neg: bool) -> tuple[Callable[..., tt.Tensix], list[VReg], int | None]:
    a, b = c.a, c.b
    if c.op == "lt":
      if dtypes.is_float(a.dtype): a, b = _zeros(a, b)
      x, y = (self(a), self(b)) if dtypes.is_float(a.dtype) else self.ordered(a, b)[:2]
      return (lambda x, y: (tt.SFPLE if neg else tt.SFPGT)(src=x, dest=y, mode=1)), [x, y], 1
    x, y, flt = self(a), self(b), dtypes.is_float(a.dtype)
    if x.const is not None: x, y = y, x
    if y.const == 0: x = self.add("abs", lambda d, s: [tt.SFPSETSGN(src=s, dest=d, mode=1)], x) if flt else x
    else:
      if flt and y.const is None: x, y = (self.mad(self.const(0x3F800000), v, self.const(0)) for v in (x, y))
      x = self.two("xor", lambda d, y: tt.SFPXOR(src=y, dest=d), x, y)
    return (lambda x: tt.SFPSETCC(src=x, mode=2 if (c.op == "ne") != neg else 6)), [x], None

  def where(self, c: LaneExpr, t: VReg, f: VReg) -> VReg:
    for terms in self.cond(c):
      src, words, vd = [f, t], list[tuple[Callable[..., tt.Tensix], slice]](), list[int]()
      for x in terms:
        word, xs, i = self.test(*x)
        if i is not None:
          if (xs[i].reg or 0) >= 12: xs[i] = self.copy(xs[i])
          vd.append(len(src) + i)
        words.append((word, slice(len(src), len(src) + len(xs))))
        src += xs
      def emit(d: int, *r: int, words=words) -> list[tt.Tensix]:
        return [tt.SFPENCC(imm=1, mode=2), *(w(*r[at_]) for w, at_ in words), *mov(d, r[1]), tt.SFPENCC(imm=0, mode=2)]
      f = self.add("where", emit, *src, tied=True, vd=tuple(vd)) if terms else t
    return f

  def ordered(self, a: LaneExpr, b: LaneExpr) -> tuple[VReg, VReg, bool]:
    def signmag(x: LaneExpr) -> VReg:
      if (v := self(x)).const is not None:
        return self.const(v.const if v.const < (1 << 31) else (1 << 31) | (-v.const & 0x7FFFFFFF))
      return self.add("signmag", lambda d, s: [tt.SFPCAST(src=s, dest=d, mode=3)], v)
    if _nonneg_int(a) or _nonneg_int(b): return self(a), self(b), False
    return signmag(a), signmag(b), True

  def minmax(self, a: LaneExpr, b: LaneExpr, big: bool) -> VReg:
    x, y, conv = (self(a), self(b), False) if dtypes.is_float(a.dtype) else self.ordered(a, b)
    if x.const is not None: x, y = y, x
    def emit(d: int, _: int, y: int) -> list[tt.Tensix]:
      return [tt.SFPENCC(imm=1, mode=2), tt.SFPGT(src=d, dest=y, mode=1) if big else tt.SFPGT(src=y, dest=d, mode=1), *mov(d, y),
              tt.SFPENCC(imm=0, mode=2)]
    r = self.add("max" if big else "min", emit, x, y, tied=True, swap=9 if big else 1)
    return self.add("int", lambda d, s: [tt.SFPCAST(src=s, dest=d, mode=3)], r) if conv else r

  def __call__(self, u: LaneExpr) -> VReg:
    if u not in self.memo: self.memo[u] = self.select(u)
    return self.memo[u]

  def _select_flt_addsub(self, u: LBinary) -> VReg:
    def product(m: LaneExpr, neg: int = 0) -> tuple[LaneExpr, LaneExpr, int] | None:
      if isinstance(m, LUnary) and m.op == "neg" and self.uses.get(m, 0) == 1: return product(m.x, neg ^ 1)
      if not (isinstance(m, LBinary) and m.op == "mul") or m in self.memo or self.uses.get(m, 0) != 1: return None
      if _is_const(m.b, -1.0) and (inner := product(m.a, neg ^ 1)) is not None: return inner
      return m.a, m.b, neg
    sub = 2 if u.op == "sub" else 0
    for m, c, mode in ((u.a, u.b, sub), (u.b, u.a, sub // 2)):
      if (p := product(m)) is None: continue
      if isinstance(c, LUnary) and c.op == "neg": c, mode = c.x, mode ^ 2
      elif isinstance(c, LBinary) and c.op == "mul" and _is_const(c.b, -1.0): c, mode = c.a, mode ^ 2
      if isinstance(c, LBinary) and c.op == "add" and all(isinstance(x, LParam) for x in p[:2]): self(c)
      return self.mad(self(p[0]), self(p[1]), self(c), mode ^ p[2])
    return self.mad(self.const(0x3F800000), self(u.a), self(u.b), sub)

  def _select_int_bin(self, u: LBinary) -> VReg:
    if u.op == "mul" and _is_const(u.b, -1): return self.two("neg", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(u.a), self.const(0))
    by = _const_val(u.b) if u.op in ("add", "sub", "mul") else None
    if u.op == "mul" and isinstance(by, int) and by > 0 and by.bit_count() == 1: return self(u.a << (by.bit_length() - 1))
    if isinstance(by, int) and u.op != "mul" and -2048 <= (n := by if u.op == "add" else -by) < 2048:
      return self.add("iadd", lambda d, a, n=n: [tt.SFPIADD(imm=n & 0xFFF, src=a, dest=d, mode=5)], self(u.a))
    match u.op:
      case "add": return self.two("iadd", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=4), self(u.a), self(u.b))
      case "sub": return self.two("isub", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(u.b), self(u.a))
      case "and" | "or" | "xor":
        wcls = _BITWISE[u.op]
        return self.two(u.op, lambda d, y, wcls=wcls: wcls(src=y, dest=d), self(u.a), self(u.b))
      case "shl" | "shr" if (sh := self(u.b)).const is not None:
        n12, m = (sh.const if u.op == "shl" else -sh.const) & 0xFFF, 5 if u.op == "shl" else 7
        return self.add("shift", lambda d, a, n12=n12, m=m: [tt.SFPSHFT(imm=n12, src=a, dest=d, mode=m)], self(u.a))
    raise SFPUError(f"no SFPU binary op {u.op} of {u.dtype}")

  def select(self, u: LaneExpr) -> VReg:
    flt = dtypes.is_float(u.dtype)
    match u:
      case LConst(v, dt): return self.const(bits(v, dt))
      case LParam(slot):
        self.loads.add((slot, 0))
        return self.add(f"x{slot}", lambda d: [tt.SFPLOAD(lreg=d, format=self.formats[slot], addr=self.addrs[slot])])
      case LCast(x, dt, bitcast):
        if bitcast or (flt and dtypes.is_float(x.dtype)): return self(x)
        if isinstance(x, LConst): return self.const(bits(x.val, dt))
        if flt and x.dtype is dtypes.int32:
          return self.add("float", lambda d, a: [tt.SFPCAST(src=a, dest=d, mode=3), tt.SFPCAST(src=d, dest=d, mode=0)], self(x))
        if x.dtype is dtypes.bool: return self.where(x, self.const(bits(1, dt)), self.const(0))
        if dt is dtypes.int32 and dtypes.is_float(x.dtype):
          def trunc(d: int, e: int, xv: int) -> list[tt.Tensix]:
            return [
              tt.SFPMOV(src=tt.LReg.ZERO, dest=d), tt.SFPENCC(imm=1, mode=2), tt.SFPEXEXP(src=xv, dest=e, mode=10),
              tt.SFPEXMAN(src=xv, dest=d), tt.SFPIADD(imm=-23 & 0xFFF, src=e, dest=e, mode=5), tt.SFPSHFT(src=e, dest=d),
              tt.SFPSETCC(src=xv), tt.SFPIADD(src=tt.LReg.ZERO, dest=d, mode=6), tt.SFPENCC(imm=0, mode=2),
            ]
          self.code.append(Ins(trunc, [out := VReg("int"), VReg("exponent")], [self(x)]))
          return out
        raise SFPUError(f"no SFPU cast from {x.dtype} to {dt}")
      case LWhere(cc, t, f): return self.where(cc, self(t), self(f))
      case LUnary(op, x, dt):
        match op:
          case "round_bf16": return self.add(op, lambda d, a: [tt.SFP_STOCH_RND(rounding=0, b=9, src=a, dest=d, mode=1)], self(x))
          case "stoch_round":
            return self.add(op, lambda d, a: [tt.SFP_STOCH_RND(rounding=1, b=9, src=a, dest=d, mode=int(dt is dtypes.bf16))], self(x))
          case "neg":
            return self.add("neg", lambda d, a: mov(d, a, True), self(x)) if flt else (
              self.two("neg", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(x), self.const(0)))
          case "not" if dt is dtypes.int32:
            return self.two("not", lambda d, y: tt.SFPXOR(src=y, dest=d), self(x), self.const(0xFFFFFFFF))
          case "trunc": return self(x.cast(dtypes.int32).cast(dt)) if flt else self(x)
          case _ if flt and (fn := _UNARY_MATH.get(op)) is not None: return self(fn(x))
        raise SFPUError(f"no SFPU unary op {op} of {dt}")
      case LBinary(op, a, b, dt):
        if op in ("max", "min"): return self.minmax(a, b, op == "max")
        if op in ("lt", "eq", "ne") and dt is dtypes.bool: return self.where(u, self.const(1), self.const(0))
        if flt and op in ("add", "sub"): return self._select_flt_addsub(u)
        if flt and op == "mul": return self.mad(self(a), self(b), self.const(0))
        if dt is dtypes.int32: return self._select_int_bin(u)
        raise SFPUError(f"no SFPU binary op {op} of {dt}")
      case LSf(op, s):
        match op:
          case "lreg":
            n = int(s[0].val)  # type: ignore[attr-defined]
            return self.held.setdefault(n, VReg(f"lreg({n})", reg=n))
          case "lane":
            if self.lane is None: self.lane = VReg("lane")
            return self.lane
          case _ if (fn := _SF_UNARY.get(op)) is not None: return self.add(op, fn, self(s[0]))
          case "setexp":
            e = int(s[1].val)  # type: ignore[attr-defined]
            return self.add("setexp", lambda d, a, e=e: [tt.SFPSETEXP(imm=e, src=a, dest=d, mode=1)], self(s[0]))
          case "lut":
            regs, mode = dict(zip((0, 1, 2, 4, 5, 6), (int(x.val) for x in s[1:7]))), int(s[7].val)  # type: ignore[attr-defined]
            if self.table not in ({}, regs): raise SFPUError("two lut6 tables in one expression, the LRegs hold one")
            self.table = regs
            self.code.append(
              Ins(lambda *_, mode=mode: [tt.SFPLUTFP32(dest=3 | (mode << 12), mode=mode)], [out := VReg("lut")], [self(s[0])], pins=(3,))
            )
            return out
          case "transpose":
            key, i = s[:-1], int(s[-1].val)  # type: ignore[attr-defined]
            if key not in self.groups:
              xs = [self(x) for x in key]
              xs = [self.copy(x) if x in xs[:j] else x for j, x in enumerate(xs)]
              outs = [VReg(f"t{j}") for j in range(len(xs))]
              self.code.append(Ins(lambda *_: [tt.SFPTRANSP()], outs, xs, pins=tuple(range(len(xs))), clobbers=frozenset(range(len(xs), 8))))
              self.groups[key] = outs
            return self.groups[key][i]
    raise SFPUError(f"no SFPU instruction for {u}")

  def run(self, body: LaneExpr) -> VReg:
    body = expand_lane(body)
    self.groups.clear()
    self.uses = Counter(c for u in iter_lane(body) for c in u.children())
    return self(body)

def allocate(code: list[Ins], resident: list[VReg], base: dict[VReg, int]) -> tuple[list[tt.Tensix], list[int]] | None:
  last = {v: i for i, ins in enumerate(code) for v in ins.src}
  avoid: dict[VReg, set[int]] = {}
  want: dict[VReg, int] = {}
  pinned: set[int] = set()
  pins = [(i, ins) for i, ins in enumerate(code) if ins.pins]
  if pins: born = {v: i for i, ins in enumerate(code) for v in ins.outs}
  for i, ins in pins:
    for p, v in zip(ins.pins, ins.src): want.setdefault(v, p)  # type: ignore[arg-type]
    clobbers = ins.clobbers | set(ins.pins)  # type: ignore[arg-type]
    pinned.update(clobbers)
    for v, b in born.items():
      if b < i < last.get(v, b): avoid.setdefault(v, set()).update(clobbers)
  free = set(range(8)) - set(base.values())
  apart = sorted(free - pinned, reverse=True)[:len(resident)]
  if len(apart) < len(resident): return None
  reg = base | dict(zip(resident, apart))
  free.difference_update(apart)
  out: list[tt.Tensix] = []
  for i, ins in enumerate(code):
    dying = {v for v in ins.src if last[v] == i and v not in resident and v not in base}
    if ins.pins is not None:
      at_ = {v: reg[v] for v in ins.src}
      for p, v in zip(ins.pins, ins.src):
        if at_[v] == p: continue
        if (other := next((o for o in ins.src if at_[o] == p), None)) is not None and at_[v] < 8 and v in dying:
          out.append(tt.SFPSWAP(src=at_[v], dest=p, mode=0))
          at_[other] = at_[v]
        elif other is None: out += mov(p, at_[v])
        else: return None
        at_[v] = p
      if any(v not in dying and reg[v] in ins.pins for v in ins.src): return None
      for v in dying: free.add(reg[v])
      for p, v in zip(ins.pins, ins.outs): reg[v] = p
      free -= set(ins.pins)
      out += ins.emit()
    else:
      srcs = [reg[v] for v in ins.src]
      free.update(reg[v] for v in dying)
      if ins.outs:
        d = ins.outs[0]
        ok = free - avoid[d] if d in avoid else free
        if ins.tied or len(ins.outs) > 1: ok = ok - set(srcs[1:] if ins.tied else srcs)
        if not ok: return None
        if ins.tied and srcs[0] in ok: pick = srcs[0]
        elif not want: pick = min(ok)
        elif want.get(d) in ok: pick = want[d]
        else: pick = min(ok, key=lambda r: (r in want.values(), r))
        if ins.tied: out += mov(pick, srcs[0])
        reg[d] = pick
        free.discard(pick)
        if len(ins.outs) > 1:
          tmp = sorted(free - set(srcs))
          if len(ins.outs) - 1 > len(tmp): return None
          reg.update(zip(ins.outs[1:], tmp))
        if ins.swap and (srcs[1] >= 8 or ins.src[1] in dying): out.append(tt.SFPSWAP(src=srcs[1], dest=pick, mode=ins.swap))
        elif len(ins.outs) == 1: out += ins.emit(pick, *srcs)
        else: out += ins.emit(pick, *(reg[v] for v in ins.outs[1:]), *srcs)
      else: out += ins.emit(*srcs)
    for v in ins.outs:
      if v not in last: free.add(reg[v])
  return out, apart

@dataclass
class Compiled:
  setup: list[tt.Tensix]
  body: list[tt.Tensix]
  lane: int | None = None
  loads: set[tuple[int, int]] = field(default_factory=set)
  resident: frozenset[int] = frozenset()

def compile_sfpu(
  body: LaneExpr, addrs: Sequence[int], formats: Sequence[tt.SfpuFormat],
  out_addrs: Sequence[int], out_format: tt.SfpuFormat, *, avoid: frozenset[int] = frozenset(), prefer_interleave: bool = False,
) -> Compiled:
  sel = Select(addrs, formats)
  res = sel.run(body)
  held = {v: n for n, v in sel.held.items()}
  if res in held and held[res] >= 12: res = sel.copy(res)
  reserved = set(held.values()) | set(avoid)
  for ins in sel.code:
    if ins.pins and (lost := sorted({*reserved, *sel.table} & {*ins.pins, *ins.clobbers})):
      what = "transpose writes all of LReg 0 to 7" if len(ins.pins) > 1 else "lut6 takes LReg 3"
      raise SFPUError(f"a {what}, also LReg {lost[0]}, which this kernel holds live")
  if lost := sorted(reserved & set(sel.table)):
    raise SFPUError(f"a lut6 table needs LReg {lost[0]}, which this kernel holds live")
  code = [*sel.code, Ins(lambda a: [tt.SFPSTORE(lreg=a, format=out_format, addr=x) for x in out_addrs], [], [res])]
  count = Counter(v for ins in code for v in ins.src)
  consts = sorted((v for v in sel.consts.values() if count[v] and v.reg is None), key=lambda v: (v is res, -count[v]))
  free_c = [] if 0 in reserved else [r for r in (12, 13, 14) if r not in reserved]
  cregs = dict(zip((v for v in consts if v is not res and not any(ins.src[i] is v for ins in code for i in ins.vd)), free_c))
  base = (
    {v: v.reg for v in sel.consts.values() if v.reg is not None}
    | cregs | held | {VReg(f"avoid{r}"): r for r in avoid if r < 8 and r not in held.values()}
    | {VReg(f"table{r}"): r for r in sel.table}
  )
  setup = [w for v in cregs for w in (*loadi(0, v.const or 0), tt.SFPCONFIG(target=base[v]))]
  if setup: setup.append(tt.SFPNOP())
  setup += [w for r, v in sel.table.items() for w in loadi(r, v)]
  rest = [v for v in consts if v not in cregs]

  def _est_1way(ws: list[tt.Tensix]) -> int:
    cyc, prev_mad = 0, 0
    for w in tt.insert_sfp_nops(ws, cyclic=True):
      cyc += 1
      if prev_mad and (prev_mad & sum(1 << r for r in _word_lregs(w))): cyc += 1
      prev_mad = w.lreg_late_writes
    return cyc

  def _compile_k(k: int) -> Compiled | None:
    code_k = code
    if k < len(rest):
      code_k = []
      for ins in code:
        sub = {v: VReg(v.name) for v in rest[k:] if v in ins.src}
        code_k += [Ins(lambda d, c=v.const: loadi(d, c or 0), [n], []) for v, n in sub.items()]
        code_k.append(replace(ins, src=[sub.get(v, v) for v in ins.src]) if sub else ins)
    lane_ = [] if sel.lane is None else [sel.lane]
    if (fit := allocate(code_k, [*lane_, *rest[:k]], base)) is None: return None
    words, regs = fit
    return Compiled(
      [*setup, *(w for r, v in zip(regs[len(lane_):], rest[:k]) for w in loadi(r, v.const or 0))],
      words, regs[0] if lane_ else None, sel.loads, frozenset(regs[len(lane_):]),
    )

  for k in range(len(rest), -1, -1):
    if (best := _compile_k(k)) is None: continue
    if not prefer_interleave or sel.lane or sel.table or interleave2(best, avoid=reserved): return best
    limit = max(0, 4 - len(reserved & set(range(8))))
    for j in range(min(k - 1, limit), -1, -1):
      if (cand := _compile_k(j)) and (pair := interleave2(cand, avoid=reserved)):
        return cand if len(pair) // 2 < _est_1way(best.body) else best
    return best
  live, peak = set[VReg](), list[str]()
  for ins in reversed(code):
    live = (live - set(ins.outs)) | {v for v in ins.src if v not in base}
    if len(live) > len(peak): peak = [v.name for v in live]
  n = 8 - len((reserved & set(range(8))) | set(sel.table))
  raise SFPUError(f"SFPU: {len(peak)} values live at once in {n} open LRegs ({', '.join(peak)}). Nothing is spilled for you: store some to Dst")

_NO_INTERLEAVE = frozenset({
  tt.TensixOp.SFPENCC, tt.TensixOp.SFPSETCC, tt.TensixOp.SFPPUSHC, tt.TensixOp.SFPPOPC, tt.TensixOp.SFPCOMPC,
  tt.TensixOp.SFPGT, tt.TensixOp.SFPLE, tt.TensixOp.SFPLZ, tt.TensixOp.SFPLUTFP32, tt.TensixOp.SFPLUT,
  tt.TensixOp.SFPTRANSP, tt.TensixOp.SFPLOADMACRO, tt.TensixOp.SFPCONFIG,
})
_REG_FIELDS = {
  tt.SfpuMem: ("lreg",), tt.SfpuLoadImm: ("lreg",), tt.SfpuMad: ("a", "b", "c", "dest"),
  tt.SfpuImm16: ("dest",), tt.SfpuAlu: ("src", "dest"), tt.SfpuCast: ("src", "dest"), tt.SfpuStochRnd: ("b", "src", "dest"),
}

def _operands(w) -> dict[str, int]:
  regs = {key: int(getattr(w, key)) for key in _REG_FIELDS.get(type(w), ())}
  if w.op in (tt.TensixOp.SFPAND, tt.TensixOp.SFPOR, tt.TensixOp.SFPARECIP) and w.mode & 1: regs["imm"] = w.imm & 15
  return regs

def _word_lregs(w) -> set[int]:
  return {r for r in _operands(w).values() if r < 8}

def _remap_word(w, rmap: dict[int, int], d_addr: int):
  if w.op is tt.TensixOp.SFPNOP: return w
  if not (regs := _operands(w)): return None
  fields = {k: rmap.get(r, r) for k, r in regs.items()}
  if "imm" in fields: fields["imm"] |= w.imm & ~15
  if isinstance(w, tt.SfpuMem): fields["addr"] = (w.addr + d_addr) & 1023
  return w.replace(**fields)

def interleave2(sf: Compiled, *, avoid: frozenset[int] = frozenset(), d_addr: int = 2) -> list[tt.Tensix] | None:
  if sf.lane is not None or any(w.op in _NO_INTERLEAVE for w in sf.body): return None
  written = lregs_written(sf.body) & set(range(8))
  if not written or (written & sf.resident): return None
  used = set().union(*(_word_lregs(w) for w in sf.body)) - sf.resident
  free = [r for r in range(8) if r not in used and r not in sf.resident and r not in avoid]
  if len(written) > len(free): return None
  if 2 * len(sf.body) > tt.REPLAY_LEN + 1 and len(sf.body) <= tt.REPLAY_LEN + 1: return None
  rmap = dict(zip(sorted(written), free))
  out: list[tt.Tensix] = []
  for w in sf.body:
    if (wb := _remap_word(w, rmap, d_addr)) is None: return None
    out.extend((w, wb))
  return out
