"""Tile views and ordered stores to loops of hardware operations."""
from __future__ import annotations
import contextlib, heapq, itertools
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, cast
from tinybh.dtype import AddrSpace, dtypes
from tinybh.helpers import prod
from tinybh.compiler import (ADDR, adds, BCAST, BFP, BRISC, ELW, GATHER, MATH, MVMUL, NCRISC, PACK, PACKER, RAW, SCALAR, SEND, EXCHANGE,
                             SFPMACRO, SFPU, SHARE, TILEIZE, TRANSPOSE, UNPACK, faces, tileize)
from tinybh.compiler.tensix import code
from tinybh.hw import tensix as tt
from tinybh.hw.program import L1Overflow
from tinybh.ir.ops import AxisType, exec_alu, Ops, Ring, UOp, sint

DST_HALF = 512  # physical rows per Dst half

FMT_NAME = {dtypes.float32: "float", dtypes.bfloat16: "bfloat16", dtypes.float16: "half", dtypes.fp8e4m3: "fp8e4m3", dtypes.int32: "int"}

class Unsupported(NotImplementedError): pass
def check(cond, msg:str):
  if not cond: raise Unsupported(f"TT: {msg}")
@contextlib.contextmanager
def written(line:str|None, name:str=""):
  """What is refused in here is refused for the statement on that line of the author's, in the kernel of that name"""
  try: yield
  except (Unsupported, L1Overflow) as e:
    if name: raise type(e)(str(e).replace("\n  at ", f"\n  in kernel {name} at ") if "\n  at " in str(e) else f"{e}\n  in kernel {name}") from None
    if line is None or "\n  at " in str(e): raise
    raise type(e)(f"{e}\n  at {line}") from None

# ***** views *****

VIEWS = (Ops.AFTER, Ops.RESHAPE, Ops.PERMUTE, Ops.SHRINK, Ops.INDEX, Ops.BITCAST)

def base(u:UOp) -> UOp:
  while u.op in VIEWS: u = u.src[0]
  return u
def merged(shape:Iterable[sint], strides:Iterable[int]) -> list[tuple[int, int]]:
  """(count, stride) of a view's elements, of the runs they make, and so on: one if it's contiguous"""
  out:list[tuple[int, int]] = []
  for n,st in reversed([*zip(map(int, shape), strides)]):
    if out and out[-1][0]*out[-1][1] == st: out[-1] = (out[-1][0]*n, out[-1][1])
    elif n != 1: out.append((n, st))
  return out or [(1, 1)]
def strides(u:UOp) -> tuple[int, ...]:
  """The elements of its buffer from one to the next, along each axis of a view"""
  if u.op not in VIEWS: return (1,)
  st, old = strides(u.src[0]), u.src[0].shape
  if u.op is Ops.INDEX: return st[len(u.src)-1:]
  if u.op is Ops.PERMUTE: return tuple(st[i] for i in u.marg)
  if u.op in (Ops.AFTER, Ops.SHRINK) or u.shape == old: return st
  check(u.op is Ops.RESHAPE, f"a view can't read {u.src[0].dtype} as {u.dtype}, of another size")
  out, left = list[int](), merged(old, st)
  for n in map(int, reversed(u.shape)):
    out.append(left[0][1] if left else 1)
    if n == 1: continue
    check(left[0][0] % n == 0, f"{u.shape} of {old}: a reshape across the gaps of a view that isn't contiguous")
    left = [(left[0][0]//n, left[0][1]*n), *left[1:]] if left[0][0] != n else left[1:]
  return tuple(out[::-1])
def runs(u:UOp) -> list[tuple[int, int]]: return merged(u.shape, strides(u))
def offset(u:UOp) -> UOp:
  """The offset of a view's first element in its buffer, in RANGEs and SPECIALs, from the start of a slot"""
  off:UOp|int = 0
  while u.op in VIEWS:
    starts = u.src[1:] if u.op is Ops.INDEX else tuple(m[0] for m in u.marg) if u.op is Ops.SHRINK else ()
    for s,st in zip(starts, strides(u.src[0]) if starts else ()): off = off + cast(UOp, s)*st
    u = u.src[0]
  check(u.op in (Ops.PARAM, Ops.ALLOC), f"a view must index a buffer, got {u.op}")
  return plain(off) if isinstance(off, UOp) else num(off)
def extent(u:UOp) -> int:
  """The bytes from a view's first element to the end of its last"""
  return (sum((n-1)*st for n,st in runs(u)) + 1) * u.dtype.itemsize
def whole(u:UOp) -> UOp:
  check(len(runs(u)) == 1, f"a view must be contiguous here, got {u.shape} of {base(u).shape}")
  return u
def counter(r:UOp) -> UOp:
  """A loop's RANGE without the ordering edges on its bound: the tree has the order, and simplifying an index drops them"""
  return num(UOp.range(bound(r), r.arg[1], r.axis_type, dtype=dtypes.int))
def l1_ref(u:UOp) -> bool: return u.op is Ops.CALL and isinstance(u.body.arg.code, (ADDR, SCALAR))
def stripped(u:UOp, seen:dict[UOp, UOp]) -> UOp:
  """u without ordering edges, down to the buffers: its loops are counter()s, the view of an addr() or scalar() is (buffer, element offset)"""
  if (ret:=seen.get(u)) is None:
    if u.op is Ops.AFTER: ret = stripped(u.src[0], seen)
    elif u.op is Ops.RANGE and u.dtype is not dtypes.void: ret = counter(u)
    elif l1_ref(u): ret = u if len(u.src) == 3 else u.replace(src=(u.body, base(u.src[1]), offset(u.src[1])))
    elif u.op in (Ops.PARAM, Ops.ALLOC, Ops.NATIVE): ret = u
    else: ret = u.replace(src=tuple(stripped(s, seen) for s in u.src))
    seen[u] = ret
  return ret
def plain(u:UOp) -> UOp: return num(stripped(u, {}))
def refs(*us:UOp) -> list[UOp]:
  """The addr()s and scalar()s that u is computed from, or indexed with, those inside the views of others last"""
  out, seen, todo = list[UOp](), set[UOp](), list(us)
  while todo:
    if (u:=todo.pop()) in seen: continue
    seen.add(u)
    if l1_ref(u): out.append(u)
    todo += u.src[:1] if u.op is Ops.AFTER else u.src_without_body
  return out
def num(x:UOp|int) -> UOp:
  v = x.ssimplify() if isinstance(x, UOp) else x
  return v if isinstance(v, UOp) else UOp.const(v, dtypes.int)
def const(u:UOp) -> int|None: return int(u.vmin) if u.vmin == u.vmax else None
def mul(u:UOp, n:int|UOp) -> UOp: return num(u*n)
def plus(a:UOp, b) -> UOp: return num(a+b)
def nbytes(u:UOp) -> int: return int(prod(u.shape)) * u.dtype.itemsize
def bound(r:UOp) -> int|UOp:
  """A loop's trip count: an int when constant, else a non-negative UOp (symbolic Variable, SPECIAL or outer RANGE expr)."""
  b = plain(r.src[0].without_after)
  if b.dtype is not dtypes.int: b = num(b.cast(dtypes.int))
  if (c:=const(b)) is not None: return c
  if b.vmin < 0 and refs(b): b = num((b < 0).where(0, b))  # what L1 holds is only known then
  check(b.vmin >= 0, f"loop bound must be non-negative, got {b.render()}")
  return b
def condition(r:UOp) -> UOp|None:
  """What a when()'s RANGE depends on, None if r is a loop's"""
  if r.axis_type is not AxisType.IF: return None
  b = plain(r.src[0].without_after)
  while b.op is Ops.CAST: b = b.src[0]
  return b if b.dtype is dtypes.bool else b.ne(0)
def evaluate(u:UOp, at:dict[str, int]) -> int:
  """Integer arithmetic on SPECIALs, on the core where they have these values"""
  vals = dict[UOp, Any]()
  for x in u.toposort():
    vals[x] = x.arg if x.op is Ops.CONST else at[x.arg] if x.op is Ops.SPECIAL else int(vals[x.src[0]]) if x.op is Ops.CAST else \
      exec_alu(x.op, x.dtype, [vals[s] for s in x.src])
  return int(vals[u])
def max_trips(n:int|UOp) -> int: return n if isinstance(n, int) else int(n.vmax)
def prod_n(ns:Iterable[int|UOp]) -> int|UOp:
  out:int|UOp = 1
  for n in ns: out = out * n if isinstance(out, int) and isinstance(n, int) else num(out * n)
  return out

class Affine(dict):
  """sum(coef * term), the constant under None. An address in this form shows what each loop adds to it"""
  @staticmethod
  def of(u:UOp, k:int=1) -> Affine:
    if (c:=const(u)) is not None: return Affine({None: c*k})
    if u.op is Ops.CAST: return Affine.of(u.src[0], k)
    if u.op is Ops.ADD: return Affine.of(u.src[0], k) + Affine.of(u.src[1], k)
    if u.op is Ops.MUL and (c:=const(u.src[1])) is not None: return Affine.of(u.src[0], c*k)
    return Affine({u: k})
  def __add__(self, o:dict) -> Affine: return Affine({t:c for t in {**self, **o} if (c:=self.get(t, 0) + o.get(t, 0))})
  def without(self, *ts) -> Affine: return Affine({t:c for t,c in self.items() if t not in ts})
  def over(self, n:int) -> Affine|None: return Affine({t:c//n for t,c in self.items()}) if all(c % n == 0 for c in self.values()) else None
  @property
  def uop(self) -> UOp: return num(sum((t*c for t,c in self.items() if t is not None), start=UOp.const(self.get(None, 0), dtypes.int)))

# ***** the program: a tree of loops and hardware ops, in the order one core would run it *****

@dataclass(eq=False)
class Op:
  kind: str
  risc: int
  reads: tuple
  writes: tuple
  out: UOp
  args: tuple = ()
  code: Any = None
  expr: UOp|None = None
  scalars: tuple[UOp, ...] = ()  # what its RISC loads for its operands and the loops around it
  # sets, not `in` a tuple: == on UOps builds a UOp
  def __post_init__(self):
    self.uses, self.loads = frozenset((*self.reads, *self.writes)), frozenset(base(s.src[1]) for s in self.scalars)
    self.bufs = self.uses | self.loads
@dataclass(eq=False)
class Loop:
  """n trips of its body, or with a cond, a when()'s, one or none"""
  r: UOp|None
  n: int|UOp
  cond: UOp|None = None
  body: list = field(default_factory=list)
def raw_words(o:Op) -> list[tt.Tensix]:
  """What a raw op of a TRISC runs, without the values the RISC ors into some"""
  ws = [tt.decode(w) for w in o.code.words]
  check(all(w is not None for w in ws), "raw words are Tensix instructions, and config goes in config=")
  return [*cast(list, ws), *(c for u in statements(o.args) if isinstance(c:=code(u), tt.Tensix))]
def ops(x) -> list[Op]: return [x] if isinstance(x, Op) else [o for b in x.body for o in ops(b)]

# what these make isn't a value but how another op reads its operand, and which
ONLY_IN = {TRANSPOSE: "transpose() is how mvmul and elw* read their first operand", BFP: "bfp() is how an unpack reads L1, to Dst or for the FPU",
           TILEIZE: "tileize() is how an unpack reads L1, to Dst or for the FPU"}
def operand(a:UOp) -> tuple[UOp, str, bool, bool]:
  """What the unpacker reads for it, as which format (of cfg.DTYPE_FMT), and whether it transposes the faces and tileizes rows"""
  if (t:=a.op is Ops.CALL and isinstance(a.body.arg.code, TRANSPOSE)): a = a.src_without_body[0]
  if a.op is Ops.CALL and isinstance(a.body.arg.code, BFP): return whole(a.src_without_body[0]), f"bfp{a.body.arg.code.bits}", t, False
  if (rows:=a.op is Ops.CALL and isinstance(a.body.arg.code, TILEIZE)): a = a.src_without_body[0]
  check(a.op is not Ops.CALL, ONLY_IN.get(type(a.body.arg.code), "an operand is a view of L1 or Dst: store this value to one first") if a.op is Ops.CALL else "")
  check(a.dtype in FMT_NAME, f"can't unpack {a.dtype}")
  return a if rows else whole(a), FMT_NAME[a.dtype], t, rows
def same_tiles(out:UOp, val:UOp) -> tuple[UOp, UOp]:
  """A store broadcasts its value to the target's shape. Where that only adds or drops axes of 1, tiles(x, n)[i] to an l1(1), it's the target
  that is viewed in the value's shape. A value that really repeats stays an EXPAND, which has no lowering"""
  v, expands = val, False
  while v.op in (Ops.EXPAND, Ops.RESHAPE) and prod(v.src[0].shape) == prod(v.shape): v, expands = v.src[0], expands or v.op is Ops.EXPAND
  return (out.reshape(v.shape), v) if v is not val and (expands or v.without_after.op is Ops.CALL) else (out, val)
def fill(out:UOp, v, stored:SFPU=SFPU()) -> Op: return Op("sfpu", stored.thread, (), (base(out),), out, (), stored, UOp.const(v, out.dtype))
def through_srca(out:UOp, val:UOp) -> list[Op]:
  """The unpacker makes no 32 bits of Dst of 16 in L1, but SrcA takes them and the FPU moves that to Dst, 4 tiles at a time"""
  n, of = int(prod(out.shape[:-2])), faces(val)
  rows = of.op is Ops.CALL and isinstance(of.body.arg.code, TILEIZE)
  check(n <= 4 or of.op is not Ops.CALL or rows, f"{n} faces of block floats go to Dst at once, 4 at most")
  ret = list[Op]()
  for i in range(0, n, 4):
    sl = slice(i, min(i+4, n))
    d = out if n <= 4 else out.reshape(n, *out.shape[-2:])[sl]
    a = of if n <= 4 else tileize(of.src_without_body[0][:,sl]) if rows else of.reshape(n, *of.shape[-2:])[sl]
    src = operand(a)
    ret += [Op("unpack", UNPACK, (base(src[0]),), (), src[0], (0, *src[1:])), Op("srca", MATH, (), (base(out),), d)]
  return ret
def lower_store(st:UOp) -> list[Op]:
  out, val = st.src
  # an op without a shape of its own has the target's
  whose = val
  while whose.op in (Ops.EXPAND, Ops.RESHAPE): whose = whose.src[0]
  if whose.op is Ops.CALL and whose.shape == () and isinstance(whose.body.arg.code, (SFPU, MVMUL, ELW)): val = whose
  else: out, val = same_tiles(out, val)
  db, space = base(out), base(out).addrspace
  L1, REG = AddrSpace.LOCAL, AddrSpace.REG
  v = val.without_after if val.op is Ops.AFTER and val.without_after.op is Ops.CALL else val
  v = faces(v) if space is REG else v
  if v.op is Ops.CALL:
    c, args = v.body.arg.code, v.src_without_body
    if isinstance(c, PACKER):
      check((space, base(args[0]).addrspace) == (L1, REG), "pack moves Dst to L1")
      acc = args[1:]
      return [Op("pack", PACK, (base(args[0]), *((db,) if acc else ())), (db,), out if c.untileize else whole(out), (whole(args[0]), *acc), c)]
    if isinstance(c, (BFP, TILEIZE)):
      check((space, base(args[0]).addrspace) == (REG, L1), ONLY_IN[type(c)])
      check(isinstance(c, TILEIZE) or out.dtype in (dtypes.bfloat16, dtypes.float32) and prod(out.shape) == prod(v.shape),
            f"{prod(v.shape)} block floats unpack to as many floats of Dst, not {out.dtype} {out.shape}")
      if v.dtype is dtypes.bfloat16 and (out.dtype is dtypes.float32 or isinstance(c, TILEIZE)): return through_srca(out, v)
      return [Op("todst", UNPACK, (base(args[0]),), (db,), out, (args[0], *operand(v)[1:]))]
    if isinstance(c, EXCHANGE):
      check((space, base(args[0]).addrspace) == (L1, L1) and out.shape == args[0].shape and out.dtype is args[0].dtype,
            "exchange needs matching L1 views")
      return [Op("exchange", BRISC, (base(args[0]),), (db,), whole(out), (whole(args[0]),), c)]
    if isinstance(c, SEND):
      check((space, base(args[0]).addrspace) == (L1, L1) and out.shape == args[0].shape and out.dtype is args[0].dtype,
            f"send moves L1 to L1 as it is, not {args[0].dtype} {args[0].shape} to {out.dtype} {out.shape}")
      return [Op("send", NCRISC, (base(args[0]),), (db,), whole(out), (whole(args[0]), *args[1:]), c)]
    if isinstance(c, GATHER):
      check((space, base(args[0]).addrspace) == (L1, L1) and out.shape == args[0].shape and out.dtype is args[0].dtype,
            f"gather moves L1 to L1 as it is, not {args[0].dtype} {args[0].shape} to {out.dtype} {out.shape}")
      return [Op("gather", NCRISC, (base(args[0]),), (db,), whole(out), (whole(args[0]), *args[1:]), c)]
    if isinstance(c, SHARE):
      if base(args[0]).addrspace is L1:
        check(space is L1 and base(args[0]) is db and out.shape == args[0].shape and out.dtype is args[0].dtype,
              "L1 share() multicasts an L1 view in place (buf[:] = share(buf, group))")
        return [Op("bcast_l1", NCRISC, (db,), (db,), whole(out), (whole(args[0]), *args[1:]), c)]
      check(space is L1 and base(args[0]).op is Ops.PARAM and base(args[0]).addrspace is AddrSpace.GLOBAL, "share reads DRAM to L1")
      return [Op("read", BRISC, (), (db,), whole(out), (args[0], *args[1:]), c)]
    if isinstance(c, RAW):
      reads = tuple(base(a) for a in args[:c.reads])
      for r in refs(*args[c.reads:]):
        check(isinstance(r.body.arg.code, SCALAR) or base(r.src[1]) in {db, *reads}, "a raw block is given the buffers whose addr() it takes")
      return [Op("raw", c.risc, reads, (db,) if db.addrspace in (L1, REG) else (), out, args[c.reads:], c)]
    check(type(c) not in ONLY_IN, ONLY_IN.get(type(c), ""))
    check(space is REG, "a hardware op writes Dst: store it to a dst(), then pack that")
    if isinstance(c, SFPU):
      expr = v.body.src[0].src[0] if v.body.src[0].op is Ops.EXPAND else v.body.src[0]
      check(dtypes.is_float(expr.dtype) == dtypes.is_float(out.dtype), f"an sfpu() of {expr.dtype} doesn't go to {out.dtype} Dst: cast() or bitcast() it")
      return [Op("sfpu", c.thread, tuple(base(a) for a in args if a.shape != ()), (db,), out, args, c, expr)]
    if isinstance(c, SFPMACRO): return [Op("sfpu", c.thread, tuple(map(base, args)), (db,), out, args, c)]
    if isinstance(c, BCAST): return [Op("fill", UNPACK, (), (), out, (1, args[0].dtype)), Op("bcast", MATH, (base(args[0]),), (db,), out, args, c)]
    check(isinstance(c, (MVMUL, ELW)), f"no lowering for {c}")
    if len(args) == 2:
      check(not adds(c), "mvmul and elwmul add to what Dst holds: give them that buffer as acc, in tinybh.dsl with d += mvmul(a, b)")
      args = (*args, out)
    check(base(args[2]) is db, "the FPU works in place: store into the Dst buffer it was given")
    unpacks = list[Op]()
    reads = (db,) if adds(c) else ()
    for i,(a,fmt,t,rows) in enumerate(map(operand, args[:2])):
      in_dst = base(a).addrspace is REG
      check(in_dst or base(a).addrspace is L1, "the FPU's operands come from L1 or Dst")
      check(i == 0 or not isinstance(c, MVMUL) or args[i].shape[-2] == out.shape[-2],
            f"MVMUL makes as many rows as SrcB's tiles have, not {out.shape} of {args[i].shape}")
      check(not t or i == 0 and not in_dst, "only SrcA, the first operand, can be transposed on the way, from L1")
      check(not in_dst or dtypes.is_float(a.dtype), f"the FPU takes floats from Dst, not {a.dtype}")
      if in_dst: reads = (base(a), *reads)
      unpacks.append(Op("fill", UNPACK, (), (), a, (i, a.dtype)) if in_dst else Op("unpack", UNPACK, (base(a),), (), a, (i, fmt, t, rows)))
    return [*unpacks, Op("mvmul" if isinstance(c, MVMUL) else "elw", MATH, reads, (db,), out, args, c)]
  while v.op in (Ops.EXPAND, Ops.RESHAPE, Ops.CAST) and v.src[0].addrspace in (None, AddrSpace.ALU): v = v.src[0]
  if v.op is Ops.CONST:
    check(space is REG, "a constant is stored to Dst: pack that to have it in L1")
    # marks the rows as zero, which is all the FPU and the packer need. check_dst makes it a fill() if the SFPU reads them
    return [Op("zero", MATH, (), (db,), out)] if v.arg == 0 else [fill(out, v.arg)]
  check(v.addrspace is not None and base(v).op in (Ops.PARAM, Ops.ALLOC), f"no lowering for a STORE of {v.op}, use a NATIVE")
  sb, move = base(v), (space, base(v).addrspace)
  if move == (REG, REG):
    check(out.dtype is v.dtype, "a Dst copy needs the same dtype")
    return [Op("sfpu", MATH, (sb,), (db,), out, (v,), SFPU(), UOp.param(0, v.dtype, (), addrspace=AddrSpace.ALU))]
  if move == (L1, REG): return [Op("pack", PACK, (sb,), (db,), whole(out), (whole(v),), PACKER())]
  if move == (REG, L1) and out.dtype is dtypes.float32 and v.dtype is dtypes.bfloat16: return through_srca(out, v)
  check(nbytes(out) == nbytes(v) or move == (REG, L1), f"can't move {v.dtype} {v.shape} to {out.dtype} {out.shape}")
  if move == (REG, L1): return [Op("todst", UNPACK, (sb,), (db,), whole(out), (v, *operand(v)[1:]))]
  check(out.dtype is v.dtype, f"a DRAM transfer can't convert {v.dtype} to {out.dtype}")
  if move == (L1, AddrSpace.GLOBAL): return [Op("read", BRISC, (), (db,), out, (v,))]
  if move == (AddrSpace.GLOBAL, L1): return [Op("write", NCRISC, (sb,), (), out, (v,))]
  raise Unsupported(f"TT: no data path {move[1]} -> {move[0]}")

def statements(args:tuple[UOp, ...]) -> tuple[UOp, ...]:
  """A raw block's, if they aren't fixed words: the LINEAR after the buffers it reads"""
  return args[-1].src if args and args[-1].op is Ops.LINEAR else ()
def build(ordered:list[UOp], stores:dict[Op,UOp], lines:dict[UOp, str], structured:bool=False) -> Loop:
  root = Loop(None, 1)
  temps = itertools.count(-2, -1)
  stack, loaded, around = [root], list[tuple[UOp, ...]]([()]), list[UOp]()
  own = {x for u in ordered if u.op is Ops.LINEAR for x in u.src}
  for u in ordered:
    if u in own: continue
    if u.op is Ops.RANGE:
      stack.append(Loop(counter(u), bound(u), condition(u)))
      around.append(u)
      loaded.append((*loaded[-1], *(s for s in refs(u.src[0]) if isinstance(s.body.arg.code, SCALAR))))
      stack[-2].body.append(stack[-1])
    elif u.op is Ops.END:
      check(len(stack) > 1 and u.src[1] is around[-1], "unmatched END")
      loaded.pop()
      around.pop()
      done = stack.pop()
      check(done.body or done.cond is None,
            "empty when() block: attach .after(g) to the op(s) inside it or pass the STORE to when(cond, store)")
    elif u.op is Ops.STORE:
      with written(lines.get(u)):
        if structured:
          check({r.arg for r in u.ranges} <= {r.arg for r in around}, "loop index used outside its loop")
        else: check(all(r in u.ranges for r in around), "an op that isn't in a loop was put there: tie one of the two to the other with .after()")
        lowered = lower_store(u)
      for o in lowered:
        mine = [s for s in refs(o.out, *(a for a in o.args if isinstance(a, UOp))) if isinstance(s.body.arg.code, SCALAR)]
        # numbers the RISC works out, as opposed to views and what the unpacker does with them
        nums = [isinstance(a, UOp) and o.kind != "raw" and a.shape == () and a.addrspace in (None, AddrSpace.ALU) for a in o.args]
        stack[-1].body.append(o:=replace(o, args=tuple(plain(a) if n else a for a,n in zip(o.args, nums)), scalars=(*loaded[-1], *mine)))
        stores[o] = u
  check(len(stack) == 1, "unterminated RANGE")
  hoist_row_bcast(root, stores, temps)
  return root

def hoist_row_bcast(root:Loop, stores:dict[Op,UOp], temps:itertools.count):
  """Broadcast rows=1 Dst operands of SFPU ops via SrcB once at the outermost loop where they are invariant (chunking >4 tiles)."""
  cache:dict[tuple, UOp] = {}
  inserts:dict[tuple[Loop, Any], list[Op]] = {}
  def walk(l:Loop, path:tuple[Loop, ...]):
    for i,x in enumerate(l.body):
      if isinstance(x, Loop):
        walk(x, (*path, x))
        continue
      if not (x.kind == "sfpu" and x.expr is not None and x.out.shape[-2] > 1): continue
      args, changed = list(x.args), False
      out_rows = int(x.out.shape[-2])
      for ai,a in enumerate(args):
        if not a.shape or int(a.shape[-2]) != 1: continue
        ab = base(a)
        depth = len(path) - 1
        while depth > 0:
          cur = path[depth]
          if cur.cond is not None or cur.r in a.ranges or any(ab in o.writes for o in ops(cur)): break
          depth -= 1
        tloop = path[depth]
        anchor = path[depth + 1] if depth + 1 < len(path) else x
        aidx = tloop.body.index(anchor)
        last_w = max((j for j in range(aidx) if any(ab in o.writes for o in ops(tloop.body[j]))), default=-1)
        key = (tloop, last_w, a, out_rows)
        if (tmp:=cache.get(key)) is None:
          nt = int(prod(a.shape[:-2]))
          shape = (*a.shape[:-2], out_rows, 16)
          tmp = UOp.alloc((prod(shape),), a.dtype, next(temps), AddrSpace.REG)
          tmp = tmp.replace(arg=replace(tmp.arg, ring=Ring(shape, 0, None))).reshape(shape)
          moves:list[Op] = []
          for t0 in range(0, nt, 4):
            t1 = min(t0 + 4, nt)
            sa = a if nt <= 4 else a.reshape(nt, 1, 16)[t0:t1]
            st = tmp if nt <= 4 else tmp.reshape(nt, out_rows, 16)[t0:t1]
            moves += [Op("fill", UNPACK, (), (), st, (1, a.dtype)),
                      Op("bcast", MATH, (ab,), (base(tmp),), st, (sa,), BCAST(tt.Broadcast.ROW))]
          for m in moves: stores[m] = stores[x]
          inserts.setdefault((tloop, anchor), []).extend(moves)
          cache[key] = tmp
        args[ai], changed = tmp, True
      if changed:
        nx = replace(x, args=tuple(args), reads=tuple(base(a) for a in args if a.shape))
        stores[nx] = stores[x]
        l.body[i] = nx
        if (l, x) in inserts: inserts[(l, nx)] = inserts.pop((l, x))
  walk(root, (root,))
  for (tloop, anchor), moves in inserts.items():
    idx = tloop.body.index(anchor)
    tloop.body[idx:idx] = moves

@dataclass(eq=False)
class Buf:
  """Where a buffer is: the L1 address or Dst row of its slot 0, and the loops around its epoch, outermost first"""
  u: UOp
  path: tuple[Loop, ...]
  at: int = -1
  phys: frozenset[int] = frozenset()
  depth: int = -1
  def __post_init__(self):
    if self.depth < 0: self.depth = 1 if self.is_param else self.u.arg.ring.depth
  @property
  def is_param(self) -> bool: return self.u.op is Ops.PARAM
  @property
  def ring(self) -> Ring|None: return None if self.is_param else self.u.arg.ring
  @property
  def shape(self) -> tuple[int, ...]: return tuple(map(int, self.u.shape)) if self.is_param else self.u.arg.ring.shape
  @property
  def l1(self) -> bool: return self.u.addrspace is AddrSpace.LOCAL
  @property
  def slot_size(self) -> int: return self.u.max_numel() * self.u.dtype.itemsize
  @property
  def size(self) -> int: return self.depth * self.slot_size
  @property
  def name(self) -> str:
    if self.is_param: return f"L1 param p{self.u.arg.slot} ({self.u.dtype.name} {self.shape})"
    where = self.u.arg.name or f"{self.u.arg.slot}"
    return f"{'L1' if self.l1 else 'Dst'} buffer {where} ({self.u.dtype.name} {self.shape}{f' x {self.depth}' if self.depth > 1 else ''})"
  def overlaps(self, o:Buf) -> bool:
    if self.l1 != o.l1 or self.is_param or o.is_param: return False
    return self.at < o.at + o.size and o.at < self.at + self.size if self.l1 else bool(self.all_phys & o.all_phys)
  @property
  def all_phys(self) -> frozenset[int]: return self.phys if self.depth == 1 else self.phys | {p + DST_HALF for p in self.phys}

def linearize_dag(sink:UOp) -> list[UOp]:
  """Order a legacy unstructured DAG sink (from raw kernel() / put() tests) into a linear UOp list with control-flow deps."""
  deps: dict[UOp, dict[UOp, None]] = {}
  nesting: dict[UOp, UOp] = {}
  for u in sink.toposort():
    deps[u] = {}
    for s in u.src_without_body: deps[u] |= deps[s]
    if u.op is Ops.LINEAR: deps[u] = {x:None for x in deps[u] if x not in u.src}
    if u.op in (Ops.END, Ops.BACKEDGE, Ops.SINK):
      nesting |= {x:u for x in deps[u] if x.op in (Ops.END, Ops.BACKEDGE) and (u.op is Ops.SINK or u.src[1] in deps[x]) and x not in nesting}
    if u.op in (Ops.RANGE, Ops.END, Ops.BACKEDGE): deps[u][u] = None
  edges, siblings = {}, defaultdict(list)
  for k, vv in nesting.items(): siblings[vv].append(k)
  for k, v in siblings.items():
    order = sorted(v, key=lambda x: len([u for u in v if u in deps[x]]))
    for x, y in (zip(order, order[1:]) if k.op is Ops.SINK else zip([k.src[1]] + order, order)):
      r = y.src[1]
      assert r not in deps[x]
      edges[r] = r.replace(src=(r.src[0].after(x),))
  sink = sink.substitute(edges, name="add control flow")
  out_degree: defaultdict[UOp, int] = defaultdict(int)
  priorities: dict[UOp, tuple[int, int, Any]] = {}
  for u in sink.toposort():
    for s in u.src_without_body: out_degree[s] += 1
    extra = u.arg.slot if u.op is Ops.PARAM else None
    prio = (-20 if u.op is Ops.PARAM else (-17 if u.addrspace == AddrSpace.LOCAL else -18) if u.op is Ops.BUFFER else
            -1 if u.op is Ops.LOAD else 1 if u.op is Ops.STORE else 5 if u.op is Ops.RANGE else -5 if u.op in (Ops.END, Ops.BACKEDGE) else 0)
    priorities[u] = (len(u.ranges), prio, extra)
  nkey = {u:i for i,u in enumerate(sorted(priorities, key=priorities.__getitem__))}
  heap, out = [(-nkey[sink], sink)], []
  while heap:
    out.append(u:=heapq.heappop(heap)[1])
    for v in u.src_without_body:
      out_degree[v] -= 1
      if out_degree[v] == 0: heapq.heappush(heap, (-nkey[v], v))
  return out[::-1]

def around(root:Loop, *bufs:UOp) -> tuple[Loop, ...]:
  """The loops around everything that touches one of bufs, outermost first"""
  path, want = [root], frozenset(bufs)
  while len(c:=[x for x in path[-1].body if any(want & o.bufs for o in ops(x))]) == 1 and isinstance(c[0], Loop): path.append(c[0])
  return tuple(path)
def items(l:Loop, b:UOp) -> list[int]: return [i for i,x in enumerate(l.body) if any(b in o.bufs for o in ops(x))]
def may_skip(x:Loop|Op) -> bool: return isinstance(x, Loop) and (x.n if isinstance(x.n, int) else x.n.vmin) < 1
def passed_in(l:Loop, b:UOp) -> list[Loop]:
  """The loops in the items of l in which b goes from one RISC to another, though l is the innermost around all its uses"""
  return [y for x in l.body if isinstance(x, Loop) and len({o.risc for o in ops(x) if b in o.uses}) > 1 for y in (x, *passed_in(x, b))]
def interleaved(root:Loop, x:UOp, y:UOp) -> bool:
  """Whether one of two buffers is used again after the other was"""
  l = around(root, x, y)[-1]
  ix, iy = items(l, x), items(l, y)
  return not (max(ix) < min(iy) or max(iy) < min(ix))
