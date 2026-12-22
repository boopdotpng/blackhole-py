"""Stage A: a kernel (see __init__.py) to one stream of instruction UOps per RISC. Linearize, place, sync, then the instructions of each op.

Sync is one rule. Every buffer is a ring of `depth` slots, Dst halves included. Its epoch is one iteration of the innermost loop around all
its accesses. In an epoch a slot passes along a chain of RISCs, and the last hands it back to the first for the epoch `depth` later. Two
buffers in the same place are a second chain: the later one waits for the earlier. Each hand-over is an Edge, a counted post and wait:
Tensix semaphores between uses of Dst, counters in L1 for the rest. SrcA and SrcB have the hardware's data valid bits. The RISCs that load a
buffer's scalars do so side by side, not in the chain. And whatever they are for, the FPU's writes to Dst and the unpacker's take turns."""
from __future__ import annotations
import contextlib, itertools, struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Callable, cast
from tinybh.dtype import AddrSpace, dtypes
from tinybh.helpers import DEBUG, VIZ, prod, round_up
from tinybh.compiler.linearizer import add_control_flow, linearize
from tinybh.compiler.base import Estimates
from tinybh.compiler import rv32
from tinybh.compiler.rv32 import FENCE, RV32Renderer, RVOps, fw_call, mem_ld, mem_st, rodata
from tinybh.compiler import (ADDR, adds, BCAST, BFP, BRISC, ELW, FIRST, L2, MATH, MVMUL, NCRISC, PACK, PACKER, RAW, SCALAR, SEND, EXCHANGE, SFPMACRO, SFPU,
                                  SHARE, TILEIZE, TRANSPOSE, UNPACK, Role, Seq, dstrows as D, faces, load_lreg)
from tinybh.compiler.lregs import FMT as SFPU_FMT, Compiled, SFPUError, compile_sfpu, lreg, lregs_of, written as lregs_written
from tinybh.compiler.tensix import SETTLE, code, config, config_dyn, consumed, dyn, lower_trisc, tx
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import CTRL_MAX, DATA_BASE, GRID_ROWS, KERNEL_CTRL, L1_END, PROG_EXCHANGE, PROG_READ_PORTS, Image, L1Overflow, kernarg_offsets
from tinybh.ir.ops import AxisType, exec_alu, GroupOp, Ops, PatternMatcher, Ring, UOp, graph_rewrite, sint, smin, tracing
from tinybh.ir.uir import render_uir

NAMES = {BRISC: "BRISC", NCRISC: "NCRISC", UNPACK: "TRISC0 unpack", MATH: "TRISC1 math", PACK: "TRISC2 pack"}
FW_SHARE, FW_STREAM = 0x220, 0x224
S = tt.Stall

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
           TILEIZE: "tileize() is how an unpack reads L1, to Dst or for the FPU", FIRST: "first() is for DRAM reads and writes, a store's whole value"}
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
  wrap = of.op is Ops.CALL  # block floats or rows, in one piece
  check(n <= 4 or not wrap, f"{n} faces of block floats or rows go to a 32 bit Dst at once, 4 at most")
  ret = list[Op]()
  for i in range(0, n, 4):
    a, d = (of, out) if n <= 4 else (x.reshape((n, *x.shape[-2:]))[i:min(i+4, n)] for x in (of, out))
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
  v, some = faces(v) if space is REG else v, tuple[UOp, ...]()
  if v.op is Ops.CALL and isinstance(v.body.arg.code, FIRST):
    v, some = v.src_without_body[0], v.src_without_body[1:]
    check({space, base(v).addrspace} == {L1, AddrSpace.GLOBAL}, "first is for DRAM reads and writes")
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
      if out.dtype is dtypes.float32 and v.dtype is dtypes.bfloat16: return through_srca(out, v)
      return [Op("todst", UNPACK, (base(args[0]),), (db,), out, (args[0], *operand(v)[1:]))]
    if isinstance(c, EXCHANGE):
      check((space, base(args[0]).addrspace) == (L1, L1) and out.shape == args[0].shape and out.dtype is args[0].dtype,
            "exchange needs matching L1 views")
      return [Op("exchange", BRISC, (base(args[0]),), (db,), whole(out), (whole(args[0]),), c)]
    if isinstance(c, SEND):
      check((space, base(args[0]).addrspace) == (L1, L1) and out.shape == args[0].shape and out.dtype is args[0].dtype,
            f"send moves L1 to L1 as it is, not {args[0].dtype} {args[0].shape} to {out.dtype} {out.shape}")
      return [Op("send", NCRISC, (base(args[0]),), (db,), whole(out), (whole(args[0]), *args[1:]), c)]
    if isinstance(c, SHARE):
      check(space is L1 and base(args[0]).op is Ops.PARAM, "share reads DRAM to L1")
      return [Op("read", BRISC, (), (db,), whole(out), (whole(args[0]), *args[1:]), c)]
    if isinstance(c, RAW):
      reads = tuple(base(a) for a in args[:c.reads])
      for r in refs(*args[c.reads:]):
        check(isinstance(r.body.arg.code, SCALAR) or base(r.src[1]) in {db, *reads}, "a raw block is given the buffers whose addr() it takes")
      return [Op("raw", c.risc, reads, (db,) if db.op is Ops.ALLOC else (), out, args[c.reads:], c)]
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
  if move == (L1, REG): return [Op("pack", PACK, (sb,), (db,), whole(out), (whole(v),), PACKER())]
  if move == (REG, L1) and out.dtype is dtypes.float32 and v.dtype is dtypes.bfloat16: return through_srca(out, v)
  check(nbytes(out) == nbytes(v) or move == (REG, L1), f"can't move {v.dtype} {v.shape} to {out.dtype} {out.shape}")
  if move == (REG, L1): return [Op("todst", UNPACK, (sb,), (db,), whole(out), (v, *operand(v)[1:]))]
  check(out.dtype is v.dtype, f"a DRAM transfer can't convert {v.dtype} to {out.dtype}")
  if move == (L1, AddrSpace.GLOBAL): return [Op("read", BRISC, (), (db,), out, (v, *some))]
  if move == (AddrSpace.GLOBAL, L1): return [Op("write", NCRISC, (sb,), (), out, (v, *some))]
  raise Unsupported(f"TT: no data path {move[1]} -> {move[0]}")

def statements(args:tuple[UOp, ...]) -> tuple[UOp, ...]:
  """A raw block's, if they aren't fixed words: the LINEAR after the buffers it reads"""
  return args[-1].src if args and args[-1].op is Ops.LINEAR else ()
def build(ordered:list[UOp], stores:dict[Op,UOp], lines:dict[UOp, str]) -> Loop:
  root = Loop(None, 1)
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
      loaded.pop()
      around.pop()
      done = stack.pop()
      check(done.body or done.cond is None,
            "empty when() block: attach .after(g) to the op(s) inside it or pass the STORE to when(cond, store)")
    elif u.op is Ops.STORE:
      with written(lines.get(u)):
        check(all(r in u.ranges for r in around), "an op that isn't in a loop was put there: tie one of the two to the other with .after()")
        lowered = lower_store(u)
      for o in lowered:
        mine = [s for s in refs(o.out, *(a for a in o.args if isinstance(a, UOp))) if isinstance(s.body.arg.code, SCALAR)]
        # numbers the RISC works out, as opposed to views and what the unpacker does with them
        nums = [isinstance(a, UOp) and o.kind != "raw" and a.shape == () and a.addrspace in (None, AddrSpace.ALU) for a in o.args]
        stack[-1].body.append(o:=replace(o, args=tuple(plain(a) if n else a for a,n in zip(o.args, nums)), scalars=(*loaded[-1], *mine)))
        stores[o] = u
  return root

@dataclass(eq=False)
class Buf:
  """Where a buffer is: the L1 address or Dst row of its slot 0, and the loops around its epoch, outermost first"""
  u: UOp
  path: tuple[Loop, ...]
  at: int = -1
  phys: frozenset[int] = frozenset()
  @property
  def ring(self) -> Ring: return self.u.arg.ring
  @property
  def shape(self) -> tuple[int, ...]: return self.ring.shape
  @property
  def depth(self) -> int: return self.ring.depth
  @property
  def l1(self) -> bool: return self.u.addrspace is AddrSpace.LOCAL
  @property
  def slot_size(self) -> int: return self.u.max_numel() * self.u.dtype.itemsize
  @property
  def size(self) -> int: return self.depth * self.slot_size
  @property
  def name(self) -> str:
    where = self.u.arg.name or f"{self.u.arg.slot}"
    return f"{'L1' if self.l1 else 'Dst'} buffer {where} ({self.u.dtype.name} {self.shape}{f' x {self.depth}' if self.depth > 1 else ''})"
  def overlaps(self, o:Buf) -> bool:
    if self.l1 != o.l1: return False
    return self.at < o.at + o.size and o.at < self.at + self.size if self.l1 else bool(self.all_phys & o.all_phys)
  @property
  def all_phys(self) -> frozenset[int]: return self.phys if self.depth == 1 else self.phys | {p + D.HALF for p in self.phys}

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

# ***** sync *****

@dataclass(frozen=True, eq=False)
class Edge:
  """`post` by p after item `at_p` of the last loop of path, `wait` by c before item `at_c`. The nth wait takes post n - lag. sem: a semaphore,
  not a counter in L1"""
  name: str
  p: int
  c: int
  at_p: int
  at_c: int
  path: tuple[Loop, ...]
  lag: int = 0
  sem: bool = False
  ring: Buf|None = None

@dataclass(frozen=True)
class Use:
  """An item of a loop, or a run of them, as whoever needs the same thing before or after sees it: the RISCs that have it first and last, each with
  the item where it does. whose: the first and the last buffer in it. through: it may not run, and then nobody in it passes on what came before"""
  first: tuple[tuple[int, int], ...]
  last: tuple[tuple[int, int], ...]
  whose: tuple[Any, Any] = (None, None)
  through: bool = False
def pass_on(uses:list[Use], again:bool) -> Iterator[tuple[int, int, int, int, bool]]:
  """The hand-overs from each use to the next, and past one that may not run to those after it: who posts after which item, who waits before which,
  and whether that is in the next iteration, of a loop that has one"""
  for n,a in enumerate(uses):
    for m,z in enumerate(uses[n+1:] + (uses[:n+1] if again else [])):
      if a.whose[1] is None or a.whose[1] is not z.whose[0]:
        yield from ((p, c, at_p, at_c, n+1+m >= len(uses)) for p,at_p in a.last for c,at_c in z.first if p != c)
      if not z.through: break

def edges(root:Loop, bufs:dict[UOp, Buf], apart:Callable[[tuple[Loop, ...], Buf, Buf], bool]) -> list[Edge]:
  ret:list[Edge] = []
  for u,b in bufs.items():
    loop = b.path[-1]
    def chain(l:Loop, path:tuple[Loop, ...], lag:int) -> tuple[int, int]:
      """Hands b on along its uses in l, and in the loops in there. Returns the RISCs that have it first and last"""
      uses = list[Use]()
      for i,x in enumerate(l.body):
        if not (riscs:=list(dict.fromkeys(o.risc for o in ops(x) if u in o.uses))): continue
        # one RISC waits before the loop it uses b in and posts after it, whether that runs or not
        first, last = (riscs[0], riscs[0]) if len(riscs) == 1 else chain(cast(Loop, x), (*path, cast(Loop, x)), 1)
        uses.append(Use(((first, i),), ((last, i),), through=first != last and may_skip(x)))
      # in the loops further in b keeps its slot, so there the first waits for the last of the iteration before
      again = max_trips(l.n) > 1 if l is not loop else prod(max_trips(x.n) for x in b.path) > b.depth
      ret.extend(Edge(b.name, p, c, at_p, at_c, path, lag if nxt else 0, not b.l1, b) for p,c,at_p,at_c,nxt in pass_on(uses, again))
      return (uses[0].first[0][0], uses[-1].last[0][0]) if uses else (-1, -1)
    chain(loop, b.path, b.depth)
    # by item the RISC that writes, by RISC the items where it uses the buffer, and where it loads scalars from it
    writes, used, loads = dict[int, int](), dict[int, list[int]](), dict[int, list[int]]()
    for i,x in enumerate(loop.body):
      riscs = list(dict.fromkeys(o.risc for o in ops(x) if u in o.uses))
      writes.update((i, o.risc) for o in ops(x) if u in o.writes)
      for r in riscs: used.setdefault(r, []).append(i)
      for r in sorted({o.risc for o in ops(x) if u in o.loads}): loads.setdefault(r, []).append(i)
      check(not (i in writes and any(i in at for at in loads.values())),
            f"{b.name} is written and its scalars are loaded in an inner loop, and it's also used outside that: use a second buffer there, at the "
            "same place if it holds the same data")
    # RISCs that load scalars do so at the same time: each waits for the write, and the next write for each. No edge where the chain has one
    for r,at in sorted(loads.items()):
      check(not writes or min(at) > min(writes), f"a scalar of {b.name} is loaded before it's written")
      for w,nxt in zip(sorted(writes), [*sorted(writes)[1:], None]):
        if not (mine:=[i for i in at if w < i and (nxt is None or i < nxt)]): continue
        if writes[w] == r or not any(w < i <= mine[0] for i in used.get(r, ())):
          ret.append(Edge(b.name, writes[w], r, w, mine[0], b.path, 0, False, b))
        to = min(writes) if nxt is None else nxt
        if writes[to] == r or any(mine[-1] <= i and (nxt is None or i < nxt) for i in used.get(r, ())): continue
        if nxt is not None or prod(max_trips(l.n) for l in b.path) > b.depth:
          ret.append(Edge(b.name, r, writes[to], mine[-1], to, b.path, 0 if nxt is not None else b.depth, False, b))
  # buffers in the same place: all of the earlier one's use, then the later one's. Those in Dst may also take turns, see check_dst
  seen:list[tuple[Buf, Buf]] = []
  bs = sorted(bufs.values(), key=lambda b: min(i for i,o in enumerate(ops(root)) if b.u in o.bufs))
  for j,y in enumerate(bs):
    for x in reversed(bs[:j]):
      if not x.overlaps(y) or any(a is x and any(c is z and d is y for c,d in seen) for a,z in seen): continue
      path = around(root, x.u, y.u)
      if interleaved(root, x.u, y.u):
        slots = [min(b.depth, prod(max_trips(l.n) for l in b.path)) for b in (x, y)]  # that are ever used
        check(not x.l1 and (slots == [1, 1] or x.path == y.path and x.depth == y.depth),
              f"{x.name} and {y.name} overlap and are in use at the same time" + ("" if x.l1 else ": to take turns both need a depth of 1"))
        def turns(l:Loop, path:tuple[Loop, ...], x:Buf=x, y:Buf=y) -> Use:
          """Hands the place on wherever its user changes in l, and in the loops in there. Returns l as a use of it"""
          uses = list[Use]()
          for i,z in enumerate(l.body):
            if not (mine:=[(b.u, o.risc) for o in ops(z) for b in (x, y) if b.u in o.uses]): continue
            if len({b for b,_ in mine}) > 1 and isinstance(z, Loop):
              inner = turns(z, (*path, z))
              use = Use(((inner.first[0][0], i),), ((inner.last[0][0], i),), inner.whose, may_skip(z))
            else: use = Use(((mine[0][1], i),), ((mine[-1][1], i),), (mine[0][0], mine[-1][0]))
            uses.append(use)
          lag = x.depth if x.path == y.path == path else 1
          ret.extend(Edge(f"{x.name} / {y.name}", p, c, at_p, at_c, path, lag if nxt else 0, True)
                     for p,c,at_p,at_c,nxt in pass_on(uses, prod(max_trips(q.n) for q in (path if lag > 1 else path[-1:])) > lag))
          return Use(uses[0].first, uses[-1].last, (uses[0].whose[0], uses[-1].whose[1]))
        turns(path[-1], path)
        continue
      seen.append((x, y))
      def ends(b:Buf, last:bool) -> list[tuple[int, int]]:
        """The RISCs at that end of the buffer's chain, and those that load scalars there, each with its item"""
        acc = [(i, o) for i,z in enumerate(path[-1].body) for o in ops(z) if b.u in o.bufs][::-1 if last else 1]
        written = next((n for n,(_,o) in enumerate(acc) if b.u in o.writes), len(acc))
        riscs = dict.fromkeys([o.risc for _,o in acc if b.u in o.uses][:1] + sorted({o.risc for _,o in acc[:written] if b.u in o.loads}))
        return [(r, next(i for i,o in acc if o.risc == r)) for r in riscs]
      same = x.path == y.path == path and x.depth == y.depth
      for a,z,lag in ((x, y, 0), (y, x, x.depth if same else 1)):
        if lag and apart(path, x, y) or prod(max_trips(l.n) for l in path) <= lag: continue
        ret += [Edge(f"{x.name} / {y.name}", p, c, at_p, at_c, path, lag, same and not x.l1)
                for p,at_p in ends(a, True) for c,at_c in ends(z, False) if p != c]
  return ret

def implied(e:Edge, o:Edge) -> bool:
  """Whether c, once it's through with o, knows that what e stands for is done: o is a later post, for an earlier wait"""
  return (o.p, o.c) == (e.p, e.c) and o.path[-1] is e.path[-1] and o.at_p >= e.at_p and (o.lag < e.lag or o.lag == e.lag and o.at_c <= e.at_c)
def write_port(root:Loop, es:list[Edge]) -> list[Edge]:
  """What keeps the unpacks to Dst and the FPU's writes, ZEROACC too, apart: they share a path into it, and two in the same cycle corrupt each
  other whichever rows or half they are for (Dst.md)"""
  ret:list[Edge] = []
  def user(o:Op) -> int|None:
    fpu = o.kind in ("mvmul", "elw", "zero", "bcast", "srca") or o.kind == "raw" and o.risc == MATH and any(
      isinstance(w, tt.Tensix) and w.unit & tt.Wait.MATH for w in (*map(tt.decode, o.code.words), *map(code, statements(o.args))))
    to_dst = o.kind == "todst" or o.kind == "raw" and o.risc == UNPACK and any(w.addrspace is AddrSpace.REG for w in o.writes)
    return MATH if fpu else UNPACK if to_dst else None
  def go(l:Loop, path:tuple[Loop, ...]) -> tuple[int, int]|None:
    """The first and the last to use it in l"""
    uses = list[Use]()
    for i,x in enumerate(l.body):
      if (u:=go(x, (*path, x)) if isinstance(x, Loop) else None if (r:=user(x)) is None else (r, r)) is not None:
        uses.append(Use(((u[0], i),), ((u[1], i),), through=u[0] != u[1] and may_skip(x)))
    for p,c,at_p,at_c,nxt in pass_on(uses, max_trips(l.n) > 1):
      e = Edge("Dst's write port", p, c, at_p, at_c, path, int(nxt), True)
      if not any(implied(e, o) for o in (*es, *ret)): ret.append(e)
    return (uses[0].first[0][0], uses[-1].last[0][0]) if uses else None
  go(root, (root,))
  return ret
def semaphores(root:Loop, es:list[Edge]) -> list[list[Edge]]:
  """The hand-overs each semaphore counts: one each if there are enough. Else those from one RISC to another take turns on one where both see them
  in the same order, as the nth wait is then for the nth post, and where it never has to hold more than its 15. Leaves out what others imply"""
  if len(es) <= 8: return [[e] for e in es]
  for e in list(es):
    if any(implied(e, o) for o in es if o is not e): es.remove(e)
  groups = [[e] for e in es]
  def at(e:Edge, post:bool) -> tuple[float, ...]:
    return (*(p.body.index(l) for p,l in zip(e.path, e.path[1:])), e.at_p + .5 if post else e.at_c - .5)
  def events(r:int, l:Loop) -> list[tuple[Edge, bool]]:
    """r's posts and waits in order. As a hand-over lags by at most 2, three times around a loop show all there is"""
    once = [ev for i,x in enumerate(l.body) for ev in (*((e, False) for e in es if e.c == r and e.path[-1] is l and e.at_c == i),
                                                       *(events(r, x) if isinstance(x, Loop) else ()),
                                                       *((e, True) for e in es if e.p == r and e.path[-1] is l and e.at_p == i))]
    return once * min(max_trips(l.n), 3)
  held = dict[Edge, list[int]]()  # the most posts of each that are waiting, for every place its consumer can be in
  for p,c in {(e.p, e.c) for e in es}:
    ahead, behind, x = events(p, root), events(c, root), 0
    posted, waited, held_ = dict.fromkeys(es, 0), dict.fromkeys(es, 0), {e:[0] for e in es if (e.p, e.c) == (p, c)}
    for y in range(len(behind)+1):
      # as far as p gets without c
      while x < len(ahead) and (ahead[x][1] or ahead[x][0].p != c or waited[ahead[x][0]] - ahead[x][0].lag < posted[ahead[x][0]]):
        if (e:=ahead[x][0]) in held_ and ahead[x][1]: held_[e][-1] += 1
        elif not ahead[x][1]: waited[e] += 1
        x += 1
      if y == len(behind): break
      e, post = behind[y]
      for v in held_.values(): v.append(v[-1])
      if post: posted[e] += 1
      elif e in held_: held_[e][-1] -= 1
    held.update(held_)
  for across in (False, True):  # hand-overs of one loop first: of several, the credits are those of the loop with the fewest
    if len(groups) <= 8: break
    groups = []
    for e in sorted(es, key=lambda e: (at(e, True), at(e, False))):
      for g in groups:
        if (g[0].p, g[0].c, g[0].lag) == (e.p, e.c, e.lag) and (across or g[0].path[-1] is e.path[-1]) and \
           all(at(o, False) <= at(e, False) for o in g) and max(map(sum, zip(*(held[o] for o in (*g, e))))) + e.lag*(len(g)+1) <= 15:
          g.append(e)
          break
      else: groups.append([e])
  return groups

# ***** instructions *****

FMT_NAME = {dtypes.float32: "float", dtypes.bfloat16: "bfloat16", dtypes.float16: "half", dtypes.fp8e4m3: "fp8e4m3", dtypes.int32: "int"}
class Loops:
  """Makes the loops of a program that its author didn't write, numbered apart from theirs"""
  def __init__(self): self.ids = itertools.count(1 << 20)
  def gate(self, cond:UOp, body:list[UOp]) -> list[UOp]:
    if (c:=const(cond)) is not None: return body if c else []
    r = UOp.range(cond.cast(dtypes.int), next(self.ids), AxisType.IF, dtype=dtypes.int)
    return [r, *body, UOp(Ops.NOOP).end(r)]
  def loop(self, n:int|UOp, body:Callable[[UOp], list[UOp]]) -> list[UOp]:
    if isinstance(n, int) and n <= 0: return []
    r = UOp.range(n, next(self.ids), dtype=dtypes.int)
    return [r, *body(r), UOp(Ops.NOOP).end(r)]
def ptr(slot:int) -> UOp: return UOp.ins(RVOps.ADDI, (rv32.S0, UOp.cconst(slot, dtypes.int32)), dtypes.uint32)

class Lower(Loops):
  def __init__(self, sink:UOp, params:tuple[UOp, ...]):
    super().__init__()
    self.cores_uop = next(u.src[0] for u in sink.src if u.op is Ops.SPECIAL and u.arg == "cores")
    self.cores = int(self.cores_uop.vmax)
    self.ordered, self.stores = linearize(add_control_flow(sink)), dict[Op,UOp]()
    stores = [u for u in self.ordered if u.op is Ops.STORE]
    lines = dict(zip(stores, sink.arg.lines)) if len(stores) == len(sink.arg.lines) else {}
    self.root, self.kernargs = build(self.ordered, self.stores, lines), kernarg_offsets(params)
    self.lines = {o:lines.get(u) for o,u in self.stores.items()}
    self.bufs:dict[UOp, Buf] = {}
    for o in ops(self.root):
      for u in (*o.reads, *o.writes, *(base(x.src[1]) for x in o.scalars)):
        if u not in self.bufs: self.bufs[u] = Buf(u, around(self.root, u))
    self.place_dst()
    while more:=self.check_dst():
      for o in more: o.__dict__.update(fill(o.out, 0).__dict__)
    self.place_l1()
    self.path:dict[Op, tuple[Loop, ...]] = {}
    self.counts, self.lds = dict[Loop, int](), dict[UOp, UOp]()
    self.t = 0  # the RISC whose stream is being made
    self.has_refs = any(l1_ref(u) for u in self.ordered)
    varying = list[Loop]()  # loops around a buffer's epoch whose trip count isn't the same each time they run
    def walk(l:Loop, path:tuple[Loop, ...]):
      for x in l.body:
        if isinstance(x, Loop):
          if isinstance(x.n, UOp) and (x.n.ranges or any(len(self.bufs[s.src[1]].path) > 1 for s in refs(x.n))): varying.append(x)
          walk(x, (*path, x))
        else: self.path[x] = path
    walk(self.root, (self.root,))
    self.check_loads()
    # each RISC counts their iterations in a word of its own, 32 bytes a loop
    self.counts = {l:KERNEL_CTRL + 32*i for i,l in enumerate(l for l in varying if any(l in path for path in
                   (*(b.path for b in self.bufs.values()), *(passed_in(b.path[-1], b.u) for b in self.bufs.values() if b.l1),
                    *(self.path[o] for o in self.path if isinstance(o.code, (SHARE, SEND))))))}
    self.es = edges(self.root, self.bufs, self.apart)
    self.es += write_port(self.root, self.es)
    self.check_lregs()
    self.check_groups()
    # L1 counters 16 B apart, then a line that stays 0, each multicast's count of what landed and its credits, and the argument of a FW_STREAM
    # for BRISC and NCRISC
    groups = semaphores(self.root, [e for e in self.es if e.sem])
    self.es = [e for e in self.es if not e.sem or any(e in g for g in groups)]
    # there are 8 semaphores. The rarest of more hand-overs take a counter in L1, for which the RISCs wait themselves, if they can tell its epoch
    def often(g:list[Edge]) -> int: return sum(prod(max_trips(l.n) for l in e.path) for e in g)
    able = sorted((g for g in groups if not any(l in varying and l not in self.counts for e in g for l in e.path)), key=often)
    for g in able[:max(0, len(groups) - 8)]:
      groups.remove(g)
      self.es = [replace(e, sem=False) if e in g else e for e in self.es]
    check(len(groups) <= 8, f"{sum(map(len, groups))} Dst hand-overs in {len(groups)} different orders, the hardware has 8 semaphores")
    self.sem = {e:i for i,g in enumerate(groups) for e in g}
    self.ctr, at = dict[Edge, int](), KERNEL_CTRL + 32*len(self.counts)
    for i,e in enumerate(self.es):
      if e.sem: continue
      # one counter for all that wait for the same thing
      same = next((o for o in self.es[:i] if e.ring is not None and o.ring is e.ring and (o.p, o.at_p, o.path[-1]) == (e.p, e.at_p, e.path[-1])
                   and o in self.ctr), None)
      if same is not None: self.ctr[e] = self.ctr[same]
      else: self.ctr[e], at = at, at + 16
    self.zero = at
    at += 16
    self.credits, self.posts_itself = dict[Op, int](), set[Op]()
    for o in ops(self.root):
      # the only read into its buffer in an epoch: the library posts the buffer's counter, on every core, as it lands
      if isinstance(o.code, SHARE) and self.path[o] == self.bufs[o.writes[0]].path and sum(o.writes[0] in x.writes for x in ops(self.root)) == 1:
        self.posts_itself.add(o)
      if isinstance(o.code, SHARE): self.credits[o], at = at, at + 16*(1 + int(o.args[1].vmax))
    self.sent = dict[Op, int]()  # each send's credits
    for o in ops(self.root):
      if o.kind != "send": continue
      check(self.path[o] == self.bufs[o.writes[0]].path and sum(o.writes[0] in x.writes for x in ops(self.root)) == 1,
            f"what another core sends to {self.bufs[o.writes[0]].name} fills a whole slot of it, which nothing else writes")
      self.sent[o], at = at, at + 16
    self.stream_args = round_up(at, 64)
    self.exchange_bytes = self.rounds = 0
    for o,path in self.path.items():
      if o.kind != "exchange": continue
      check(self.cores > 0 and const(self.cores_uop) is not None and all(isinstance(l.n, int) and l.cond is None for l in path),
            "exchange needs fixed cores and unconditional, fixed-trip loops")
      n = nbytes(o.out)
      check(n > 0 and n % 64 == 0 and self.exchange_bytes in (0, n), "exchange needs one size per kernel, in multiples of 64 bytes")
      self.exchange_bytes = n
      self.rounds += prod(int(l.n) for l in path)
    self.exchange_ctrl = self.stream_args + 128
    self.ctrl = self.exchange_ctrl + (32 if self.exchange_bytes else 0) - KERNEL_CTRL
    check(self.ctrl <= CTRL_MAX, "too many L1 hand-overs")

  def check_loads(self):
    """A scalar is loaded where it's used, so that has to be before anything else is written there"""
    after = dict[UOp, dict]()
    for i,o in enumerate(prog:=ops(self.root)):
      for s in o.scalars:
        b, w = self.bufs[base(s.src[1])], next((w for w in reversed(prog[:i]) if base(s.src[1]) in w.writes), None)
        if s not in after: after[s] = s.toposort()
        if w is not None: check(self.stores[w] in after[s], f"a scalar of {b.name} is used after it has been overwritten")
        else: check(b.ring.at is not None and any(b.overlaps(x) for x in self.bufs.values() if x is not b),
                    f"nothing wrote {b.name}, whose scalar is used")

  # ***** placement *****

  def place_dst(self):
    for b in self.bufs.values():
      if b.l1: continue
      at, dt = cast(int, b.ring.at), b.u.dtype
      check(dt in D.FORMATS, f"Dst doesn't hold {dt}: {b.name}")
      check(b.depth in (1, 2), f"Dst has two halves: a depth of 1 or 2, not {b.name}")
      n, rows, limit = int(prod(b.shape[:-2])), b.shape[-2], 2*D.tiles_per_half(dt)//b.depth
      check(rows <= 16 and at + n <= limit, f"{b.name} in slots {at} to {at+n-1}, {limit} fit at depth {b.depth}")
      b.at, b.phys = 16*at, D.physical(at, n, rows, dt)
  def check_dst(self) -> set[Op]:
    """What each op reads was written, in that format, by the op before it. Returns the stores of 0 whose rows an SFPU op reads: ZEROACC only marks
    them, which that doesn't see"""
    def fail(msg): raise Unsupported(f"TT: {msg}")
    st, unseen = D.State(fail), set[Op]()
    def visit(o:Op):
      for u,view in [(u, next((a for a in (o.out, *o.args) if isinstance(a, UOp) and a.op in VIEWS and base(a) is u),
                              u)) for u in o.reads if u in self.bufs]:
        if (b:=self.bufs[u]).l1: continue
        marked, by = st.read(b.phys, view.dtype, f"{o.kind} of {b.name}", bitcast=view.dtype is not u.dtype)
        # what lies there may be read as another buffer, but not where the two take turns: then it's one that was overwritten
        for w in by - {u}: check(not interleaved(self.root, u, w), f"{o.kind} of {b.name} reads what {self.bufs[w].name} has overwritten")
        if o.kind == "sfpu": unseen.update(marked)
      for u in o.writes:
        if not self.bufs[u].l1: st.write(self.bufs[u].phys, o if o.kind == "zero" else u.dtype, u)
    def walk(l:Loop):
      for x in l.body:
        if isinstance(x, Op):
          with written(self.lines[x]): visit(x)
        elif (cond:=x.cond) is not None and const(cond) is None:
          before = dict(st.rows)
          st.assume(cond)
          walk(x)
          st.either(cond, before)
        elif max_trips(x.n) > 0:
          # once around after another until nothing new gets to the top, then on from there or, if it may not run, from before it
          before = dict(st.rows)
          while True:
            top = dict(st.rows)
            walk(x)
            end = dict(st.rows)
            if max_trips(x.n) < 2: break
            st.forget(lambda c: cast(UOp, x.r) in c.ranges or bool(refs(c)))
            st.join(top)
            if st.rows == top: break
          st.rows = end
          if not isinstance(x.n, int) and x.n.vmin < 1: st.join(before)
    walk(self.root)
    return unseen

  def check_groups(self):
    """A multicast waits for all of its rectangle, so every core of that has to be in the launch"""
    if (cores:=const(self.cores_uop)) is None: return
    for o in ops(self.root):
      if not isinstance(o.code, SHARE): continue
      n, _, _, coord, rect = o.args[1:]
      if any(u.op not in GroupOp.ALU and u.op not in (Ops.CONST, Ops.CAST, Ops.SPECIAL) for u in UOp.sink(n, coord, rect).toposort() if u.op is not Ops.SINK):
        continue  # groups that change from one time to the next
      groups = dict[tuple[int, int], list[int]]()  # by leader and rectangle: how many cores there should be, and are
      for c in range(cores):
        at = {"core_id": c, "core_x": c // GRID_ROWS, "core_y": c % GRID_ROWS}
        want, *key = (evaluate(x, at) for x in (n, coord, rect))
        groups.setdefault(tuple(key), [want, 0])[1] += 1
      for want,got in groups.values():
        with written(self.lines[o]):
          check(got >= want, f"share() to groups of {want} cores, but only {got} of one are among the {cores} this runs on: it would wait for the rest "
                             "for ever. mcast_rows(n) makes groups of the first n cores")

  def check_lregs(self):
    """What an lreg() reads is what raw words left there, with no other SFPU op since that writes that LReg"""
    sf = [o for o in ops(self.root) if o.kind == "sfpu" or o.kind == "raw" and o.risc < BRISC and any(w.is_sfpu for w in raw_words(o))]
    if not any(o.expr is not None and lregs_of(o.expr) for o in sf): return
    check(len({o.risc for o in sf}) == 1, "lreg() in a kernel where two threads use the SFPU: they share the LRegs, in no order")
    last:dict[int, Op] = {}
    def walk(l:Loop):
      for x in l.body:
        if isinstance(x, Loop):
          # twice, for what the end of an iteration leaves to the next
          before = set(last)
          for _ in range(1 if x.cond is not None or x.n == 1 else 2): walk(x)
          if may_skip(x):  # what is only filled in there may not be
            for r in set(last) - before: del last[r]
        elif x in sf:
          with written(self.lines[x]):
            for r in sorted(lregs_of(x.expr)) if x.expr is not None else ():
              if 8 <= r <= 11 or r == 15: continue
              check(r in last, f"an sfpu() reads LReg {r}, which nothing wrote: fill it with raw_tensix on the same thread")
              check(last[r].kind == "raw", f"an sfpu() reads LReg {r}, but the {last[r].kind} op into {self.bufs[last[r].writes[0]].name} used it "
                                           "since your raw words: fill it again, or name another")
            if x.kind == "raw": ws, lane = raw_words(x), None
            else:
              load, sf_, tail = self.sfpu_words(x)
              ws, lane = [*load, *sf_.setup, *sf_.body, *tail], sf_.lane
          for r in lregs_written(ws) | ({lane} if lane is not None else set()): last[r] = x
    walk(self.root)

  def place_l1(self):
    bs = [b for b in self.bufs.values() if b.l1]
    for b in bs:
      if (at:=b.ring.at) is not None:
        check(at % 64 == 0 and DATA_BASE <= at and at + b.size <= L1_END,
              f"{b.name} at {at:#x}: L1 for buffers is {DATA_BASE:#x} to {L1_END:#x}, by 64")
        b.at = at
    todo = sorted((b for b in bs if b.at < 0), key=lambda b: -b.size)
    if not todo: return
    scope = around(self.root, *(b.u for b in bs))
    def life(b:Buf) -> tuple[int, int]:
      its, first = items(scope[-1], b.u), next(o for o in ops(self.root) if b.u in o.bufs)
      # a ring's slots, and what a buffer keeps, outlive the iteration
      keeps = scope[-1].r is not None and ((b.depth > 1 and b.path == scope) or b.u in first.reads or b.u in first.loads)
      return (0, len(scope[-1].body)) if keeps else (its[0], its[-1])
    lives = {b:life(b) for b in bs}
    # Share only when they don't all fit: a buffer that takes another's place waits for it. Those too large for a W counter's window go to the top,
    # which keeps the rings together at the bottom, unless they only fit one after another
    for sharing,top in ((False, True), (False, False), (True, True), (True, False)):
      placed = [b for b in bs if b not in todo]
      for b in todo:
        others = sorted((o for o in placed if not sharing or (lives[o][0] <= lives[b][1] and lives[b][0] <= lives[o][1])), key=lambda o: o.at)
        if top and b.size > 1 << 18:
          at = (L1_END - b.size) // 64 * 64
          for o in reversed(others):
            if at >= o.at + o.size: break
            at = min(at, (o.at - b.size) // 64 * 64)
        else:
          at = DATA_BASE
          for o in others:
            if at + b.size <= o.at: break
            at = max(at, round_up(o.at + o.size, 64))
        b.at = at
        placed.append(b)
      if all(DATA_BASE <= b.at and b.at + b.size <= L1_END for b in todo): return
    table = "\n".join(f"  {b.size:>9} bytes, steps {lives[b][0]} to {lives[b][1]}: {b.name}" for b in sorted(bs, key=lambda b: lives[b]))
    raise L1Overflow(f"TT L1: {L1_END - DATA_BASE} bytes of buffers fit at once, these need more:\n{table}")

  def epoch(self, path:tuple[Loop, ...]) -> UOp:
    """The iterations of the path's loops so far, as one number"""
    n = UOp.const(0, dtypes.int)
    for l in path[1:]:
      if l in self.counts: n = plus(self.count(l), 0 if l.cond is not None else l.r)
      elif l.cond is None: n = plus(mul(n, l.n), l.r)
    return n
  def count(self, l:Loop) -> UOp:
    """The iterations of a loop in all the times it ran before, as this RISC counts them"""
    return mem_ld(self.counts[l] + 4*self.t, dt=dtypes.int32)
  def resolve(self, us:list[UOp]) -> list[UOp]:
    """addr() and scalar() as what the RISC runs. Here and not when it's assembled, as the loops around it are gone by then"""
    if not self.has_refs or not (rs:=refs(*(a for u in us for a in u.src_without_body))): return us
    for r in reversed(rs):
      buf, off = r.src[1:]
      at = plus((Affine.of(off, buf.dtype.itemsize) + Affine.of(self.slot(self.bufs[buf]), self.bufs[buf].slot_size) +
                 {None: self.bufs[buf].at}).uop, 0).substitute(self.lds)
      self.lds[r] = mem_ld(at, dt=r.dtype) if isinstance(r.body.arg.code, SCALAR) else at.cast(dtypes.int32)
    return list(UOp(Ops.LINEAR, src=tuple(us)).substitute(self.lds).src)
  def slot(self, b:Buf) -> UOp:
    n, d = self.epoch(b.path), b.depth
    if d == 1 or const(n) == 0: return UOp.const(0, dtypes.int)
    if n.vmax < d: return n
    return num(n & (d-1) if d & (d-1) == 0 else n.alu(Ops.TRUNCMOD, UOp.const(d, dtypes.int)))
  def l1_addr(self, u:UOp) -> Affine:
    """From the start of the buffer"""
    b = self.bufs[base(u)]
    return Affine.of(offset(u), u.dtype.itemsize) + Affine.of(self.slot(b), b.slot_size)
  def addr(self, u:UOp) -> UOp: return (self.l1_addr(u) + {None: self.bufs[base(u)].at}).uop
  def apart(self, path:tuple[Loop, ...], *bufs:Buf) -> bool:
    """Whether each iteration of the path's last loop has its own stretch of L1 for all it does with bufs"""
    if not all(b.l1 for b in bufs) or (r:=path[-1].r) is None: return False
    steps, lo, hi = set[int](), list[int](), list[int]()
    for b in bufs:
      for o in ops(path[-1]):
        if b.u not in o.bufs: continue
        for v in (o.out, *o.args):
          if not isinstance(v, UOp) or v.op not in VIEWS or base(v) is not b.u: continue
          a = self.l1_addr(v)
          rest = a.without(r).uop
          if r in rest.ranges or not isinstance(rest.vmin, int) or not isinstance(rest.vmax, int): return False
          steps.add(a.get(r, 0))
          lo.append(b.at + rest.vmin)
          hi.append(b.at + rest.vmax + extent(v))
    return len(steps) == 1 and max(hi) - min(lo) <= next(iter(steps))
  def row(self, u:UOp) -> int:
    """The first row of a view in its half of Dst"""
    b, o = self.bufs[base(u)], const(offset(u))
    if o is None or o % (b.shape[-2]*16): raise Unsupported("TT: a view of Dst is whole tiles at a fixed place")
    return b.at + 16 * (o // (b.shape[-2]*16))
  def bank(self, u:UOp) -> UOp:
    """Point the thread's FPU and SFPU at the half the buffer's slot is in"""
    b = self.bufs[base(u)]
    return config_dyn(cfg.THREAD.dst_offset, mul(self.slot(b), D.half_rows(b.u.dtype)))

  # ***** hand-overs *****

  def wait(self, e:Edge) -> list[UOp]:
    if e in self.sem:
      stall = S.MATH|S.SFPU|S.PACK|S.UNPACK|S.SYNC|S.CFG
      return tx(tt.SEMWAIT(stall=stall, sems=1 << self.sem[e], cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1 << self.sem[e]))
    target = plus(self.epoch(e.path), 1 - e.lag)
    # The library publishes a finished transfer's post only while it runs: a bare poll here could wait on what this RISC itself holds back
    if e.c in (BRISC, NCRISC): return [fw_call(cfg.FW_WAIT, self.ctr[e], target)]
    r = UOp.range(UOp(Ops.NOOP), next(self.ids), dtype=dtypes.void)
    return [r, FENCE, UOp(Ops.NOOP).backedge(r, mem_ld(self.ctr[e], dt=dtypes.int32) < target), FENCE]
  def post(self, es:list[Edge], risc:int) -> list[UOp]:
    # the stalls before these are stage B's: it knows what may still be running
    out = tx(*(tt.SEMPOST(sems=1 << self.sem[e]) for e in es if e in self.sem))
    if ctrs:=list({self.ctr[e]:e for e in es if e in self.ctr}.values()):
      out += [SETTLE] if risc < BRISC else [fw_call(cfg.FW_WAIT, 0, 0), FENCE]
      out += [mem_st(self.ctr[e], plus(self.epoch(e.path), 1)) for e in ctrs] + [FENCE]
    return out

  # ***** TRISCs *****

  def unpack(self, op:Op, l:Loop) -> tuple[list[UOp], list[UOp]]:
    """What runs before the loop it steps over, and in it"""
    a, to_dst = (op.args[0], True) if op.kind == "todst" else (op.out, False)
    unit, fmt, transposed, by_row = (0, *op.args[1:]) if to_dst else op.args
    f, size, b, up = cfg.DTYPE_FMT[fmt], nbytes(a), self.bufs[base(a)], cfg.UNPACK[unit]
    n = size // f.bfp_face_bytes * 256 if f.bfp_face_bytes else size // f.itemsize
    # A tile starts at a multiple of 16 rows, so whole ones go together, up to 4 at once, and shorter ones each on their own
    rows = int(a.shape[0] if by_row else op.out.shape[-2] if to_dst else 16 if f.bfp_face_bytes else a.shape[-2])
    tiles, short = divmod(n, rows*16)
    check(rows in (1, 2, 4, 8, 16) and a.shape[-1] == 16 and not short and 0 < tiles <= (D.tiles_per_half(op.out.dtype) if to_dst else 4),
          f"can't unpack {a.shape} at once: {D.tiles_per_half(op.out.dtype) if to_dst else 4} tiles at most, of 1, 2, 4, 8 or 16 rows")
    at_once = max(k for k in (4, 3, 2, 1) if tiles % k == 0) if rows == 16 else 1
    pieces, n = tiles // at_once, at_once * rows * 16
    check(pieces == 1 or not f.bfp_face_bytes, f"{tiles} faces of block floats unpack 4 at a time")
    pitch = runs(a)[1][1] if len(runs(a)) == 2 else n*pieces//rows  # by_row: from a row to the next
    if by_row:
      check(len(a.shape) == 4 and a.shape[2] == 1 and (runs(a) == [(tiles*16, 1), (rows, pitch)] or pitch == tiles*16) and pitch % 16 == 0 and
            pitch <= 255*16 and rows <= 16, f"tileize takes up to 16 rows [r, c, 1, 16] of a row-major buffer up to 4080 wide, not {a.shape}")
      n, size = 16, rows*pitch*f.itemsize  # an UNPACR is 16 datums, and W steps over what they span
    src_fmt, out_sz = f.src_fmt, 2 if f.src_fmt in (cfg.DataFormat.FLOAT16, cfg.DataFormat.FLOAT16_B) else f.itemsize
    if to_dst:
      check(tiles*rows*16 == prod(op.out.shape) and op.out.shape[-2] == rows and (op.out.dtype is a.dtype or f.bfp_face_bytes),
            f"an unpack to Dst can't convert {a.dtype} {a.shape} to {op.out.dtype} {op.out.shape}")
      src_fmt, out_sz = f.l1_fmt, f.itemsize
    # The Z counter steps along the innermost loop if that reads consecutive tiles, W selects a window of them, both from base_addr. They count
    # datums, which puts the exponents of all the tiles first: not so in L1, where each tile of block floats needs its own base_addr
    addr = self.l1_addr(a)
    alone = sum(o.risc == UNPACK and (o.kind == "todst" or o.args[0] == 0) == (unit == 0) for o in ops(l)) == 1
    fixed = alone and l.r is not None and not any(l.r in t.ranges for t in addr if t not in (None, l.r))
    step = int(fixed and not to_dst and not f.bfp_face_bytes and isinstance(l.n, int) and l.n <= 255 and addr.get(l.r) == size and
               pieces == 1 and not by_row)
    if step: addr = addr.without(l.r)
    span = size * (cast(int, l.n) if step else 1)
    cfgs = [up.in_fmt(f.l1_fmt), up.out_fmt(src_fmt), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](src_fmt), up.lf8_e4m3(f.lf8_e4m3),
            up.x_dim(n),
            up.y_dim(pitch//16 if by_row else 1), up.z_dim(cast(int, l.n) if step else rows if by_row else pieces), up.w_dim(0),
            up.transpose(int(transposed)), up.row_stride(16*out_sz),
            up.face_stride((256 if by_row else n if pieces == 1 else at_once*256)*out_sz), up.unpack_to_dst[0](int(to_dst))]
    adc, base_word = (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit], up.base_addr[0]
    pre:list[UOp] = []
    if unit == 0:
      cfgs += [up.tile_x_dim[0](n), up.tileize_mode(0), up.tileize_row_pitch(0), up.dst_addr[0](64 + (16*self.row(op.out) if to_dst else 0)),
               cfg.THREAD.srca_override_addr(int(not to_dst))]
      if to_dst: cfgs.append(up.w_stride(16*D.half_rows(op.out.dtype)*out_sz))
    zw = tx(tt.SETADCZW(counters=adc, mask=15))
    if (w:=addr.over(span)) is not None and not addr.without(None): cfgs.append(base_word((b.at + addr.get(None, 0)) // 16 - 1))
    elif w is not None and not f.bfp_face_bytes and w.uop.vmax < 256 and (int(w.uop.vmax) + 1)*span <= 1 << 18:
      cfgs.append(base_word(b.at // 16 - 1))
      zw.append(dyn(tt.SETADC(counters=adc, channel=0, dim=3), w.uop))
    else:
      if (v:=(addr + {None: b.at - 16}).over(16)) is None: raise Unsupported("TT: an unpacked tile starts on 16 bytes")
      pre.append(config_dyn(base_word, v.uop))
    if to_dst: zw.append(dyn(tt.SETADC(counters=adc, channel=1, dim=3), self.slot(self.bufs[base(op.out)])))
    pre += [config(*cfgs), *zw, *tx(tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=n-1))]
    word = tx(tt.UNPACR(unpacker=unit, steps=step, per_ctx=1, set_dvalid=int(not to_dst), last=1))
    # Z steps over the pieces on both sides, and the FPU gets the bank with the last
    word = [*self.loop(pieces-1, lambda _: tx(tt.UNPACR(unpacker=unit, steps=0x11, per_ctx=1, last=1))), *word]
    if by_row:
      # in L1 Y is a tile's place in the row and Z the row, in Src or Dst Y is the row and Z the tile
      def row(last:bool) -> tt.Tensix: return tt.UNPACR(unpacker=unit, steps=0x41, per_ctx=1, set_dvalid=int(last and not to_dst), last=1)
      word = [w for t in range(tiles) for w in (*(tx(tt.SETADCXY(counters=adc, mask=8), tt.SETADCZW(counters=adc, mask=1),
                tt.SETADC(counters=adc, channel=0, dim=1, value=t), tt.SETADC(counters=adc, channel=1, dim=2, value=t)) if t else []),
                *self.loop(rows-1, lambda _: tx(row(False))), *tx(row(t == tiles-1)))]
    return (pre, word) if step else ([], pre + word)

  def math_config(self, op:Op) -> list[UOp]:
    """The operands that are in Dst are moved to the bank `fill` gave, then the FPU is set up for its result"""
    out:list[UOp] = []
    for i,x in enumerate(op.args[:2]):
      if base(x).addrspace is not AddrSpace.REG: continue
      row, r, mov = self.row(x), int(x.shape[-2]), (tt.MOVD2A, tt.MOVD2B)[i]
      out += [self.bank(x), config(cfg.MATH.fp32_dst_acc(int(D.wide(x.dtype))), *cfg.addr_mod_sets(0)), self.bank_valid(i),
              *tx(*(mov(src=16*t + j, rows=2, dst=row + 16*t + j) for t in range(int(prod(x.shape[:-2]))) for j in range(0, r, 4)))]
    return [*out, self.bank(op.out), config(cfg.MATH.fp32_dst_acc(int(D.wide(op.out.dtype))))]
  def bank_valid(self, unit:int) -> UOp:
    """MOVD2A and MOVD2B don't wait for a bank as the other FPU instructions do, and would write one that the unpacker has"""
    return tx(tt.STALLWAIT(stall=S.MATH, wait=(tt.Wait.SRCA_VLD, tt.Wait.SRCB_VLD)[unit]))[0]
  def fidelity(self, op:Op, exact:bool=False) -> tuple[int, int]:
    a, b = (operand(x)[1] for x in op.args[:2])
    check(cfg.DTYPE_FMT[a].exp_bits == cfg.DTYPE_FMT[b].exp_bits, f"SrcA {a} and SrcB {b}: their exponents differ in width")
    auto, incr = cfg.fidelity_plan(a, b, exact)
    return (op.code.phases, 1) if op.code.phases else (auto, incr)
  # both leave the counters at 0, so an op's rows are the ones in its words
  def mvmul(self, op:Op) -> list[UOp]:
    acc, row = op.args[2], self.row(op.args[2])
    (m, n, r) = (1, *acc.shape[:2]) if len(acc.shape) == 3 else acc.shape[:3]
    check(m <= 4 and n <= 4 and (r == 16 or r <= 8), f"MVMUL takes up to 4 faces of SrcA and of SrcB, of 16 or up to 8 rows, not {acc.shape}")
    for x,want in ((op.args[0], n), (op.args[1], m)): check(prod(x.shape) in (want*256, want*16*r), f"MVMUL of {x.shape} into {acc.shape}")
    (phases, incr), halves = self.fidelity(op), 2 if r > 8 else 1
    body = [tt.MVMUL(dst=row, addr_mod=6 if (i, j, h) == (m-1, n-1, halves-1) else 3 if (j, h) == (n-1, halves-1) else 5 if h == halves-1 else 4)
            for i in range(m) for j in range(n) for h in range(halves)]
    sets = cfg.mvmul_addr_sets(max(phases, 2), halves, incr) + (cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    return [*self.math_config(op), config(*sets), *self.phases(body, phases, tt.MVMUL(dst=row, addr_mod=2, release=3))]
  def phases(self, body:list, phases:int, last:tt.Tensix) -> list[UOp]:
    """The fidelity phases are the outer loop: the same rows again right away would stall (Dst.md)"""
    if len(body)*phases <= tt.REPLAY_LEN + 1: return tx(*(body*phases)[:-1], last)
    return [*self.loop(phases-1, lambda _: tx(*body)), *tx(*body[:-1], last)]
  def elw(self, op:Op) -> list[UOp]:
    c, (n, r, _), row = op.code, op.out.shape[-3:] if len(op.out.shape) > 2 else (1, *op.out.shape), self.row(op.out)
    check(r == 16 and len(op.out.shape) <= 3 and n <= 4, f"an elementwise op takes 1 to 4 whole tiles, not {op.out.shape}")
    (phases, incr), B = self.fidelity(op, exact=True), tt.Broadcast
    if c.op is not Ops.MUL: phases, incr = 1, 1
    check(prod(op.args[0].shape) == n*256, f"SrcA {op.args[0].shape} for {op.out.shape}")
    word = {Ops.ADD: tt.ELWADD, Ops.SUB: tt.ELWSUB, Ops.MUL: tt.ELWMUL}[c.op]
    def make(am:int, rel:int=0) -> tt.Tensix: return word(dst=row, addr_mod=am, release=rel, broadcast=c.bcast,
                                                          accumulate=int(c.acc and c.op is not Ops.MUL))
    sets = (*cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8 if c.bcast in (B.NONE, B.COLUMN) else 0, dst_incr=8),
            *cfg.mvmul_addr_sets(max(phases, 2), 2, incr),
            cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    return [*self.math_config(op), config(*sets), *self.phases([make(1)]*(2*n-1) + [make(6)], phases, make(2, 3))]
  def zero_dst(self, op:Op) -> list[UOp]:
    b = self.bufs[base(op.out)]
    row, tiles, wide = self.row(op.out), int(prod(op.out.shape[:-2])), D.wide(b.u.dtype)
    if row == 0 and tiles == D.tiles_per_half(b.u.dtype): return [dyn(tt.ZEROACC(mode=2, fp32=int(wide)), self.slot(b))]
    return [self.bank(op.out), *tx(*(tt.ZEROACC(mode=1, fp32=int(wide), where=row//16 + t) for t in range(tiles)))]

  def sfpu_runs(self, op:Op) -> tuple[list[int], list[int]]:
    """How many rows on from the start of its operands each run of its body is, and how many from there each of its stores"""
    n, r = int(prod(op.out.shape[:-2])), int(op.out.shape[-2])
    check(r <= 4 or r in (8, 16), f"an SFPU op takes tiles of 16, 8 or up to 4 rows, not {r}")
    # a lane vector is 4 rows of every other column: the address's bit 1 is the column half. The tiles are 16 rows apart
    at, span = [16*t + v for t in range(n) for v in range(0, max(4, r), 2)], getattr(op.code, "span", 1)
    span = span or len(at)
    check(span in (1, 2, len(at)//n, len(at)), f"an SFPU op's span is 1, 2, {len(at)//n} (a tile) or 0 (all), not {span}")
    return at[::span], at[:span]
  def repeated(self, op:Op) -> set[int]:
    """The operands of an SFPU op that are one tile, read for each of the result's"""
    if op.expr is None or prod(op.out.shape[:-2]) == 1 or len(self.sfpu_runs(op)[0]) == 1: return set()
    return {i for i,a in enumerate(op.args) if a.shape != () and prod(a.shape[:-2]) == 1}
  def sfpu_words(self, op:Op, tile:int=0) -> tuple[list[tt.Tensix], Compiled, list[tt.Tensix]]:
    """The words that load its scalars (their values are operands of the UOps in sfpu), its expression, a tail. tile: of the result, which only
    makes a difference to where its repeated() operands are from there"""
    xs, out, (runs, stores) = [a for a in op.args if a.shape != ()], self.row(op.out), self.sfpu_runs(op)
    to = self.bufs[base(op.out)]
    check(all(D.wide(a.dtype) == D.wide(op.out.dtype) and (b:=self.bufs[base(a)]).depth == to.depth and self.slot(b) is self.slot(to)
              for a in xs), "an SFPU op's operands are in the half of its result, of one width")
    if op.expr is None:
      check([self.row(a) for a in xs] == [out], "a macro works in place")
      check(all(a.shape == op.out.shape for a in xs), "an SFPU op's operands have the shape of its result")
      setup, body, tail = macro(op.code, out)
      return [], Compiled(setup, body), tail
    regs = self.scalar_lregs(op)
    expr = op.expr.substitute({UOp.param(i, a.dtype, (), addrspace=AddrSpace.ALU):lreg(n, a.dtype) for i,(a,n) in regs.items()})
    again = self.repeated(op)
    try: sf = compile_sfpu(expr, [-1 if i in regs else (self.row(a) - 16*tile*(i in again)) & 1023 for i,a in enumerate(op.args)],
                           [SFPU_FMT[a.dtype] for a in op.args], [out + d for d in stores], SFPU_FMT[op.out.dtype])
    except SFPUError as e: raise Unsupported(f"TT: {e}") from e
    check(sf.lane is None or len(stores) == 1, "lane() is one place, and this op's results go to more: read lreg(15)")
    for i,by in sf.loads:
      check(op.args[i].shape == op.out.shape and not by or
            all((e:=d % 16 if i in again else d)//16 + by//16 < prod(op.args[i].shape[:-2]) and (e+by) % 16 // 4 * 4 < op.args[i].shape[-2] and
                (e % 16 + by % 16 < 16) for d in runs),
            f"an SFPU op reads operand {i}, {op.args[i].shape}, past its end: it has the result's shape, {op.out.shape}, or is read at() places")
    return [w for a,n in regs.values() for u in load_lreg(n, a) if isinstance(w:=code(u), tt.Tensix)], sf, []
  def scalar_lregs(self, op:Op) -> dict[int, tuple[UOp, int]]:
    """The operands the RISC computes, by position, and the LReg each is held in"""
    vals = {i:a for i,a in enumerate(op.args) if a.shape == ()} if op.expr is not None else {}
    for a in vals.values():
      check(a.dtype in (dtypes.int32, dtypes.float32), f"a scalar of an SFPU op is an int32 or a float32, not {a.dtype}")
      check(all(not dtypes.is_float(u.dtype) or u.op not in GroupOp.ALU and (u.op is not Ops.CAST or u.src[0].op is Ops.CONST) for u in a.toposort()),
            "the RISCs have no float instructions: give the ints to sfpu() and cast them in its function")
    free = [r for r in range(7, -1, -1) if op.expr is not None and r not in lregs_of(op.expr)]
    check(len(vals) <= len(free), f"{len(vals)} scalars in {len(free)} LRegs")
    return {i:(a, r) for (i,a),r in zip(vals.items(), free)}

  def sfpu(self, op:Op) -> list[UOp]:
    n, r, (_, sf, tail) = int(prod(op.out.shape[:-2])), int(op.out.shape[-2]), self.sfpu_words(op)
    setup, body, lane, runs = sf.setup, sf.body, sf.lane, self.sfpu_runs(op)[0]
    load = [u for a,reg in self.scalar_lregs(op).values() for u in load_lreg(reg, a)]
    if VIZ:
      if op.expr is not None: graph_rewrite(op.expr, PatternMatcher([]), name=f"{NAMES[op.risc]} SFPU expression")
      stage = "allocate SFPU LRegs" if op.expr is not None else "expand SFPMACRO"
      graph_rewrite(UOp(Ops.LINEAR, src=tuple(tx(*setup, *body, *tail))), PatternMatcher([]), name=f"{NAMES[op.risc]} {stage}")
    if self.repeated(op):
      # each tile has words of its own, as the operand that stays is elsewhere from there
      check(lane is None, "lane() in an sfpu() that repeats an operand of one tile: give it as many as the result")
      per = len(runs)//n
      bodies = [self.sfpu_words(op, t)[1].body for t in range(n)]
      if per == 1: stream = tx(*(w.replace(addr=(w.addr + 16*t) & 1023) if isinstance(w, tt.SfpuMem) else w for t,b in enumerate(bodies) for w in b))
      else:
        stream = [config(*cfg.addr_mod_sets(7, dst_incr=runs[1]))]
        for b in bodies:
          b[-1] = cast(tt.SfpuMem, b[-1]).replace(addr_mod=7)
          stream += self.loop(per, lambda _, b=b: tx(*b)) + (tx(tt.INCRWC(dst=16 - per*runs[1])) if per*runs[1] < 16 else [])
        stream += tx(tt.SETRWC(mask=4))
    elif r > 4 and len(runs) > 1:
      # each run's addresses are the last one's + by, except from one tile of 8 rows to the next
      by, whole = runs[1], r == 16 or n == 1 or runs[1] == 16
      body[-1] = cast(tt.SfpuMem, body[-1]).replace(addr_mod=7)
      if lane is None and whole: stream = self.loop(len(runs), lambda _: tx(*body))
      else:
        # the column halves of 4 rows are 1 apart in lane(), the next 4 rows 64 on
        vecs = self.loop(len(runs)//n, lambda _: tx(*body)) if lane is None else [
          *tx(tt.SFPMOV(src=tt.LReg.LANE_X2, dest=lane)), *self.loop(r//4, lambda _: tx(*body, step(lane, 1), *body, step(lane, 63)))]
        vecs += [] if whole else tx(tt.INCRWC(dst=8))
        stream = self.loop(n, lambda _: vecs) if n > 1 else vecs
      stream = [config(*cfg.addr_mod_sets(7, dst_incr=by)), *stream, *tx(tt.SETRWC(mask=4))]
    else:
      def at(d:int) -> list[tt.Tensix]:
        first = [] if lane is None else [step(lane, 1) if d & 2 else tt.SFPMOV(src=tt.LReg.LANE_X2, dest=lane)]
        return [*first, *(w.replace(addr=w.addr + d) if isinstance(w, tt.SfpuMem) else w for w in body)]
      stream = tx(*(w for d in runs for w in at(d)))
    return [self.bank(op.out), *load, *tx(*setup), *stream, *tx(*tail)]

  def fill(self, op:Op) -> list[UOp]:
    """Give math a bank of zeros, in the format of the Dst rows it moves there: MOVD2A, MOVD2B and the FPU go by the format of the bank"""
    unit, dt = op.args
    up, f = cfg.UNPACK[unit], cfg.DTYPE_FMT[FMT_NAME[dt]]
    return [config(up.in_fmt(f.l1_fmt), up.out_fmt(f.src_fmt)), *tx(tt.UNPACR_NOP(unpacker=unit, set_dvalid=1, stall_own_bank=1, mode=1))]
  def from_srca(self, op:Op) -> list[UOp]:
    """What unpack gave SrcA, bf16 or block floats, to the rows of a 32 bit Dst"""
    n, r, row = int(prod(op.out.shape[:-2])), int(op.out.shape[-2]), self.row(op.out)
    moves = [tt.MOVA2D(src=16*t + i, rows=2, dst=row + 16*t + i) for t in range(n) for i in range(0, r, 8)]
    return [self.bank(op.out), config(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0)), *tx(*moves, tt.SETRWC(release=1))]
  def bcast(self, op:Op) -> list[UOp]:
    x, out, kind, wide, B, M, T = op.args[0], op.out, op.code.kind, D.wide(op.out.dtype), tt.Broadcast, cfg.MATH, cfg.THREAD
    (nx, rx), (n, r) = ((int(prod(a.shape[:-2])), int(a.shape[-2])) for a in (x, out))
    check(nx in (1, n) and nx <= 4, f"a broadcast in Dst takes 1 tile, or up to 4 to as many, not {x.shape} to {out.shape}")
    check(x.dtype is out.dtype and kind is not B.NONE and op.code.row < rx, f"can't broadcast {kind.name} {op.code.row} of {x.shape} {x.dtype}")
    check(kind is not B.COLUMN or rx == r and not op.code.row, f"a column of {rx} rows to {r} rows")
    # row i of tile t of x in SrcB row 16*t + i
    rows = [(16*t + i, 2) for t in range(nx) for i in range(0, rx, 4)] if kind is B.COLUMN else [(16*t + op.code.row, 0) for t in range(nx)]
    to = [(16*t + i, 16*(t % nx) + (i if kind is B.COLUMN else op.code.row)) for t in range(n) for i in range(0, r, 4 if kind is B.COLUMN else 8)]
    def move(lo:int) -> list[UOp]:
      return [self.bank(x), *tx(*(tt.MOVD2B(lo16=lo, src=s, rows=m, dst=self.row(x) + s) for s,m in rows)), self.bank(out),
              *tx(*(tt.MOVB2D(lo16=lo, src=s, mode=int(kind) | 4*(kind is B.COLUMN), dst=self.row(out) + d) for d,s in to))]
    pre, post = [config(*cfg.addr_mod_sets(0)), self.bank_valid(1)], tx(tt.SETRWC(release=2))
    if not wide: return [config(M.fp32_dst_acc(0)), *pre, *move(0), *post]
    # SrcB has 19 bits: the high half goes as TF32, then the low one as if it were a bf16 (MOVB2D writes only that with INT8 math on)
    def mode(on:int) -> UOp: return config(M.fp32_dst_acc(1 - on), M.int8_math_enabled(on), T.disable_implied_srca(on), M.zero_flag_disabled_src(on))
    return [*pre, mode(1), config(M.srca_fmt(cfg.DataFormat.TF32)), *move(0), config(M.srca_fmt(cfg.DataFormat.FLOAT16_B)), *move(1), *post, mode(0)]

  def pack(self, op:Op) -> list[UOp]:
    val, out, m = op.args[0], op.out, op.code
    b, d, pk, pc, A = self.bufs[base(out)], self.bufs[base(val)], cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
    n, r, wide, src, to = int(prod(val.shape[:-2])), val.shape[-2], D.wide(val.dtype), val.dtype, out.dtype
    check(prod(out.shape) == n*r*16 and r in (1, 2, 4, 8, 16), f"can't pack {val.shape} into {out.shape}: tiles have 1, 2, 4, 8 or 16 rows")
    check(to is src or (src is dtypes.float32 and to in (dtypes.bfloat16, dtypes.float16)), f"the packer can't convert {src} to {to}")
    # it narrows as it reads Dst, except to add to L1, where the sum is rounded once
    f, narrow = cfg.DTYPE_FMT[FMT_NAME[to]], wide and to is dtypes.bfloat16 and len(op.args) == 1
    ds, in_fmt = (2 if narrow or not wide else 4), cfg.DataFormat.FLOAT16_B if narrow else cfg.DTYPE_FMT[FMT_NAME[src]].l1_fmt
    row, addr, size, flat = self.row(val), self.l1_addr(out), nbytes(out), runs(out)
    # to rows: what goes to consecutive bytes ends with a row if the next is further on, as the packer takes a new address only after its last PACR
    pitch = flat[1][1] * to.itemsize if m.untileize and len(flat) == 2 else 0
    if m.untileize:
      check(out.shape == (r, n, 1, 16) and (not pitch or flat == [(n*16, 1), (r, flat[1][1])]) and pitch < 1 << 16 and pitch*r < 1 << 18,
            f"{n} tiles of {r} rows go to rows [{r}, {n}, 1, 16], less than 64 KiB apart and 256 KiB in all, not {out.shape}")
    once = 1 if pitch else r
    check(cfg.pack_write_bytes(n*once*16, FMT_NAME[src], FMT_NAME[to], accumulates=len(op.args) > 1)*(r//once) <= size,
          "the packer would write past the slot")
    # the W counter selects a slot of up to 256 KiB, past that the address itself is set
    w = addr.over(size)
    if (near:=w is not None and w.uop.vmax < 256 and b.size < 1 << 18 and size < 1 << 16): slot = w.uop
    else:
      slot = UOp.const(0, dtypes.int)
      if (at:=(addr + {None: b.at - 16}).over(16)) is None: raise Unsupported("TT: a pack goes to a multiple of 16 bytes")
    sel = int(m.cols < 16)
    check(m.fill in (0.0, float("-inf")) and 1 <= m.cols <= 16, "the packer fills with 0 or -inf")
    check(not (m.relu and sel and m.fill), "relu with a -inf fill: which one the packer does first is unmeasured")
    # A strided read takes a row from each of up to 4 tiles, in slots 4k to 4k+3. The one in slot 4k+i counts as written if row i of its group of
    # 4 is, whichever it reads: the FPU and the SFPU always write that many, an unpack only the rows it's given
    last = [o for o in ops(self.root)[:ops(self.root).index(op)] if base(val) in o.writes][-1:]
    filled = r >= 4 or not any(o.kind in ("todst", "raw") for o in last)
    strided = filled and (row % 64 == 0 or m.untileize and row//16 % 4 + n <= 4) and (m.untileize or r == 1 and n <= 4)
    # every row takes edge mask 1 through row set 1 if columns are cut, else mask 0, which keeps them all
    cfgs = [pk.edge_mode(int(m.fill != 0)), pk.edge_mask[1]((1 << m.cols) - 1), pk.row_set_mapping[1](0x55555555), pk.row_set_select(sel),
            pc.in_fmt(in_fmt), pc.out_fmt(f.l1_fmt), pk.lf8_e4m3(0), pk.round_10b(0), pk.read_unsigned(0), pc.exp_section_size(0),
            pc.disable_pack_zero_flags(len(op.args) - 1), pk.read_32b(int(wide)), pk.y_stride(16*ds),
            pk.z_stride(256*ds*(n if strided and not m.untileize else 4 if strided and n > 4 else 1)), pk.w_stride(1024*ds),
            cfg.MATH.relu_mode(int(m.relu)), pk.l1_z_stride(pitch), *([pk.l1_w_stride(size), pc.l1_dest_addr(b.at//16 - 1)] if near else []),
            cfg.PACK_ADDR_MOD[0].ysrc_incr(1 if strided else 4), cfg.PACK_ADDR_MOD[0].ydst_incr(4)]
    half = plus(mul(self.slot(d), D.half_rows(src)//64), row // 64)
    def step(i:int, **kw:int) -> list[cfg.Set]:
      return [getattr(cfg.PACK_ADDR_MOD[i], f)(kw.get(f, 0)) for f in ("ysrc_incr", "ysrc_clear", "zsrc_incr", "zsrc_clear", "zdst_incr")]
    # tiles shorter than 16 rows: the first row of the next one is 16 further on
    if (gaps:=r < 16 and not strided and not m.untileize and n > 1): cfgs += step(2, ysrc_clear=1, zsrc_incr=1)
    out_ = [config(*cfgs), *([] if near else [config_dyn(pc.l1_dest_addr, cast(Affine, at).uop)]),
            config_dyn(pc.l1_acc, op.args[1] if len(op.args) > 1 else 0),
            *tx(tt.SETADCXX(counters=A, x_end=15), tt.SETADCXY(counters=A, mask=11), tt.SETADCZW(counters=A, mask=5, ch0_z=row//16 % 4)),
            dyn(tt.SETADC(counters=A, channel=0, dim=3), half), dyn(tt.SETADC(counters=A, channel=1, dim=3), slot)]
    if m.untileize:
      # along the row 4 tiles or 1 at a time, then to the next one
      out_.append(config(*step(3, zsrc_incr=1), *step(2, ysrc_incr=int(strided), zsrc_clear=int(strided and n > 4), zdst_incr=int(pitch > 0))))
      if not strided:
        return [*out_, *(w for y in range(r) for w in (*(tx(tt.SETADC(counters=A, channel=0, dim=1, value=y),
                  tt.SETADC(counters=A, channel=0, dim=2, value=row//16 % 4)) if y else []),
                *self.loop(n-1, lambda _: tx(tt.PACR(rows=1, addr_mod=3))), *tx(tt.PACR(rows=1, addr_mod=2, last=int(pitch > 0 or y == r-1)))))]
      line, few = [tt.PACR(strided=1, addr_mod=3, rows=15)]*((n-1)//4), (1 << (n-1) % 4 + 1) - 1
      return [*out_, *self.loop(r-1, lambda _: tx(*line, tt.PACR(strided=1, addr_mod=2, rows=few, last=int(pitch > 0)))),
              *tx(*line, tt.PACR(strided=1, addr_mod=1, rows=few, last=1))]
    if strided: return [*out_, *tx(tt.PACR(strided=1, addr_mod=1, last=1, rows=(1 << n) - 1))]
    if r == 16: return [*out_, *self.loop(4*n-1, lambda _: tx(tt.PACR(rows=15))), *tx(tt.PACR(rows=15, addr_mod=1, last=1))]
    tile, few = [tt.PACR(rows=15)]*(r//4 - 1), (1 << min(r, 4)) - 1
    return [*out_, *(self.loop(n-1, lambda _: tx(*tile, tt.PACR(rows=few, addr_mod=2))) if gaps else []),
            *tx(*tile, tt.PACR(rows=few, addr_mod=1, last=1))]

  def raw(self, op:Op) -> list[UOp]:
    seen:dict[UOp, UOp] = {}
    def folded(u:UOp) -> UOp: return u.replace(src=tuple(s.simplify() if s.op in GroupOp.ALU else s for s in stripped(u, seen).src))
    check(all(not w.writes_shared_cfg for w in raw_words(op)), "raw words are Tensix instructions, and config goes in config=")
    return [*([] if base(op.out).addrspace is not AddrSpace.REG or op.risc != MATH else [self.bank(op.out)]),
            *([config(*op.code.config)] if op.code.config else []), *(map(folded, statements(op.args)) if op.args else tx(*raw_words(op))),
            # its own NoC reads L1 past these stores: the last word read back is there, and so are the ones before it (MemoryOrdering.md)
            *(consumed(mem_ld(self.addr(op.out) + (nbytes(op.out) - 4))) if op.risc == NCRISC and base(op.out).addrspace is AddrSpace.LOCAL else [])]

  def trisc_op(self, op:Op, l:Loop) -> tuple[list[UOp], list[UOp]]:
    if op.kind in ("unpack", "todst"): return self.unpack(op, l)
    return [], {"zero": self.zero_dst, "mvmul": self.mvmul, "elw": self.elw, "sfpu": self.sfpu, "pack": self.pack, "raw": self.raw,
                "fill": self.fill, "bcast": self.bcast, "srca": self.from_srca}[op.kind](op)

  # ***** BRISC and NCRISC *****

  def dma(self, op:Op, wait:Edge|None, post:Edge|None) -> list[UOp]:
    """One slot, waits included"""
    src, out = op.args[0], op.out
    dram, local = (src, out) if op.kind == "read" else (out, src)
    p, off, n = ptr(self.kernargs[base(dram).arg.slot]), mul(offset(dram), dram.dtype.itemsize), nbytes(local)
    at = self.addr(local)
    pre = self.wait(wait) if wait is not None else []
    done = (0, 0) if post is None else (self.ctr[post], plus(self.epoch(post.path), 1))
    if not isinstance(op.code, SHARE):
      # contiguous on both sides, or rows of one size, each side's its own pitch apart
      size, sides, lead = local.dtype.itemsize, (runs(dram), runs(local)), local.shape[0]
      row = min(s[0][0] for s in sides)
      rows, some = n // size // row, op.args[1] if len(op.args) > 1 else None
      check(all(s[0][1] == 1 and (len(s) == 1 or len(s) == 2 and s[0][0] == row) for s in sides),
            f"a DRAM transfer is rows of one size, a pitch apart on each side: not {dram.shape} of {base(dram).shape} and {local.shape} of a buffer")
      if rows == 1 or all(len(s) == 1 for s in sides):
        return [*pre, fw_call(cfg.FW_DMA, p, off, at, n if some is None else mul(some, n // lead), *done)]
      check(some is None or rows % lead == 0, f"first counts rows, or groups of them, not {lead} parts of {rows}")
      pitch, stride = ((s[1][1] if len(s) == 2 else row) * size for s in sides)
      desc = rodata(struct.pack("<5I", row*size, rows if some is None else 0, pitch, stride, cfg.NO_LIMIT))
      return [*pre, fw_call(cfg.FW_DMA2D, p, off, at, desc, *done, *(() if some is None else (mul(some, rows // lead),)))]
    # each time every peer credits the leader once the slot is free there. The leader waits for all of them, and its own
    cores, me, lead, coord, rect = op.args[1:]
    line, target = self.credits[op] + 16, plus(self.epoch(self.path[op]), 1)
    # a part of a slot: landed() waits for all of them before the slot is handed over
    if post is None: done = (self.credits[op], target)
    wait_all = fw_call(cfg.FW_WAIT, UOp.const(line - (1 << 31), dtypes.int), target, num(cores + lead*65536))
    return [*pre, *self.gate(num(me.ne(lead)), [fw_call(cfg.FW_BCAST, plus(mul(me, 16), line), 0, coord, 0, 0)]),
            *self.gate(num(me.eq(lead)), [wait_all, fw_call(FW_SHARE, p, off, at, n, *done, rect)])]

  def exchange(self, op:Op) -> list[UOp]:
    src, dst, desc = op.args[0], op.out, self.exchange_ctrl
    check(all(v % 64 == 0 for u in (src, dst) for v in self.l1_addr(u).values()), "exchange requires 64-byte aligned L1 views")
    a,b = self.bufs[base(src)], self.bufs[base(dst)]
    check(a.at + a.size <= b.at or b.at + b.size <= a.at or self.addr(src) is self.addr(dst),
          "exchange needs separate source and destination buffers or the same in-place view")
    # One atomic 16-byte request. ERISC writes the completion behind the
    # last incoming payload. Wait before releasing either local CB slot.
    vals = (self.addr(src), self.addr(dst) + (mem_ld(cfg.CORE_NOC, dt=dtypes.int) << 21), nbytes(src), self.cores << 16 | (desc + 16))
    return [fw_call(cfg.FW_WAIT, 0, 0), mem_st(desc + 16, 0), *(mem_st(desc + 4*i, v) for i,v in enumerate(vals)), FENCE,
            fw_call(cfg.FW_WRITE, cfg.LINK_WORK + mem_ld(cfg.CORE_ID)*16, mem_ld(cfg.LINK_NOC), desc, 16),
            fw_call(cfg.FW_WAIT, desc + 16, 1), FENCE]

  def send(self, op:Op, posts:list[Edge]) -> list[UOp]:
    """Each core tells the one that sends to it that its slot is free, then waits for the same from the one it sends to. The data brings with it
    the post of the slot's counter there: only a core that gets nothing posts that itself"""
    (src, to, frm), line, noc1 = op.args, self.sent[op], 1 << 24
    there, here = [e for e in posts if e.ring is self.bufs[op.writes[0]]], [e for e in posts if e.ring is not self.bufs[op.writes[0]]]
    flag, done = ((0, 0) if e is None else (self.ctr[e], plus(self.epoch(e.path), 1)) for e in (next(iter(there), None), next(iter(here), None)))
    return [*self.gate(num(frm.ne(0)), [fw_call(cfg.FW_BCAST, line, 0, plus(frm, noc1), 0, 0)]),
            *self.gate(num(to.ne(0)), [fw_call(cfg.FW_WAIT, line, plus(self.epoch(self.path[op]), 1)),
                                  fw_call(cfg.FW_SEND, to, self.addr(op.out), self.addr(src), nbytes(src), *flag, *done)]),
            *self.gate(num(to.eq(0)), self.post(here[:1], NCRISC)), *self.post(here[1:], NCRISC), *self.gate(num(frm.eq(0)), self.post(there, NCRISC))]

  def landed(self, x:Loop|Op, path:tuple[Loop, ...]) -> list[UOp]:
    """A peer sees a multicast only by its flag: before what x read is handed over, wait for those that don't post it themselves"""
    def total(o:Op) -> UOp:
      n = plus(self.epoch(path), 1)
      for l in self.path[o][len(path):]: n = self.count(l) if l in self.counts else mul(n, l.n)
      return n
    return [fw_call(cfg.FW_WAIT, self.credits[o], total(o)) for o in ops(x) if o in self.credits and o not in self.posts_itself]

  def stream(self, op:Op, nest:tuple[Loop, ...], wait:Edge|None, post:Edge|None) -> list[UOp]|None:
    """A loop nest that only moves one ring's slots is one FW_STREAM call, if its DRAM address advances evenly. None: it isn't"""
    src, out = op.args[0], op.out
    local, dram = (out, src) if op.kind == "read" else (src, out)
    b, off = self.bufs[base(local)], Affine.of(offset(dram), dram.dtype.itemsize)
    inner, outer = nest, [l for l in b.path[1:len(b.path)-len(nest)] if l.cond is None or l in self.counts]
    if b.path[-len(nest):] != nest or nbytes(local)*b.depth != b.size or len(op.args) > 1 and op.code is None: return None
    if len(runs(dram)) > 1 or len(runs(local)) > 1: return None
    counters = {l.r for l in inner}
    if any(r in t.ranges for t in off if t is not None and t not in counters for r in counters): return None
    if any(l in self.counts for l in inner): return None
    total, loops, step = prod_n(l.n for l in inner), [l for l in inner if not isinstance(l.n, int) or l.n != 1], off.get(inner[-1].r, 0)
    if any(not isinstance(l.n, int) for l in loops[1:]): return None
    if step < 0 or any(off.get(l.r, 0) != step * prod(cast(int, x.n) for x in loops[i+1:]) for i,l in enumerate(loops)): return None
    first = mul(self.epoch(b.path[:len(b.path)-len(nest)]), total)
    if outer and (not isinstance(total, int) or total % b.depth): return None
    # with nobody to free the slots it would wait for room for ever
    if wait is None and (op.kind == "write" or max_trips(total) > b.depth): return None
    shared = isinstance(op.code, SHARE)
    if shared and (outer or post is None): return None
    args = self.stream_args + 64*(op.kind == "write")
    def call(rect:UOp|int=0, cred:int=0, peers:UOp|int=0, me:UOp|int=0) -> list[UOp]:
      vals = (ptr(self.kernargs[base(dram).arg.slot]), off.without(*(l.r for l in inner)).uop, step, 0, b.at, nbytes(local), b.depth, total,
              self.zero if wait is None else self.ctr[wait], self.zero + 4 if post is None else self.ctr[post], first, rect, cred, peers, me)
      return [*(mem_st(args + 4*i, v) for i,v in enumerate(vals)), FENCE, fw_call(FW_STREAM, args)]
    if not shared: return call()
    cores, me, lead, coord, rect = op.args[1:]
    peer = self.loop(num(total - b.depth) if isinstance(total, UOp) else total - b.depth,
                lambda i: [fw_call(cfg.FW_WAIT, self.ctr[cast(Edge, wait)], i+1),
                           fw_call(cfg.FW_BCAST, plus(mul(me, 16), self.credits[op] + 16), 0, coord, 0, 0)])
    return [*self.gate(num(me.eq(lead)), call(rect, self.credits[op] + 16, cores, lead)), *self.gate(num(me.ne(lead)), peer)]

  # ***** streams *****

  def risc(self, t:int) -> list[UOp]:
    self.t, self.lds = t, {}
    def body(l:Loop, path:tuple[Loop, ...]) -> tuple[list[UOp], list[UOp]]:
      """What runs before the loop, and in it"""
      pre, out = list[UOp](), list[UOp]()
      for i,x in enumerate(l.body):
        mine = [o for o in ops(x) if o.risc == t]
        waits = [e for e in self.es if e.path[-1] is l and e.c == t and e.at_c == i]
        posts = [e for e in self.es if e.path[-1] is l and e.p == t and e.at_p == i]
        if not mine: continue
        if isinstance(x, Loop):
          for e in waits: out += self.wait(e)
          nest, y = list[Loop](), cast("Loop|Op", x)
          while isinstance(y, Loop) and y.cond is None and len(b:=[z for z in y.body if any(o.risc == t for o in ops(z))]) == 1:
            nest, y = [*nest, y], b[0]
          if nest and t >= BRISC and isinstance(y, Op) and y.kind in ("read", "write"):
            on = [e for e in self.es if any(e.path[-1] is n for n in nest)]
            ins, outs = [e for e in on if e.c == t and e.path[-1].body[e.at_c] is y], [e for e in on if e.p == t and e.path[-1].body[e.at_p] is y]
            alone = len(ins) + len(outs) == sum((e.c == t) + (e.p == t) for e in on) and len(ins) < 2 and len({self.ctr[e] for e in outs}) < 2
            if alone and (s:=self.stream(y, tuple(nest), next(iter(ins), None), next(iter(outs), None))) is not None:
              out += [*s, *self.post(posts, t)]
              continue
            if DEBUG >= 3:
              moved = self.bufs[(y.writes or y.reads)[0]].name
              print(f"TT: {NAMES[t]} runs a {y.kind} of {moved} a slot at a time, not as a FW_STREAM")
          p, b_ = body(x, (*path, x))
          out += p
          r = cast(UOp, x.r)
          none = {q:r.const_like(0) for q in (r, *self.resolve([r]))}
          if isinstance(x.n, int) and x.n == 0: pass
          elif x.cond is not None and not isinstance(x.n, int): out += self.gate(x.cond, [u.substitute(none) for u in b_])
          elif isinstance(x.n, int) and x.n == 1: out += [u.substitute(none) for u in b_]
          else: out += [r, *b_, UOp(Ops.NOOP).end(r)]
          if x in self.counts: out += [mem_st(self.counts[x] + 4*t, plus(self.count(x), x.n)), FENCE]
        elif x.kind == "exchange":
          for e in waits: out += self.wait(e)
          out += self.exchange(x)
        elif x.kind == "send":
          for e in waits: out += self.wait(e)
          out += self.send(x, posts)
          posts = []
        elif t >= BRISC and x.kind != "raw":
          # a transfer posts its own buffer's counter when it lands
          own = self.bufs[(x.writes or x.reads)[0]]
          w = next((e for e in waits if e.ring is own and e.lag), None) if x.kind == "read" else None
          p_ = next((e for e in posts if e.ring is own), None) if x not in self.credits or x in self.posts_itself else None
          for e in waits:
            if e is not w: out += self.wait(e)
          with written(self.lines[x]): out += self.dma(x, w, p_)
          posts = [e for e in posts if p_ is None or self.ctr[e] != self.ctr[p_]]
        else:
          for e in waits: out += self.wait(e)
          # statements don't wait for the NoC or the thread, which may still be moving what an op of this same RISC was given
          if x.kind == "raw" and x.args and any(o is not x and o.risc == t and any(self.bufs[u].l1 for u in o.uses & x.uses) for o in ops(self.root)):
            out += [SETTLE] if t < BRISC else [fw_call(cfg.FW_WAIT, 0, 0), FENCE]
          if t >= BRISC: out += self.raw(x)
          else:
            with written(self.lines[x]): p, b_ = self.trisc_op(x, l)
            pre += p
            out += b_
        if t == BRISC and posts: out += self.landed(x, path)
        out += self.post(posts, t)
      return self.resolve(pre), self.resolve(out)
    pre, out = body(self.root, (self.root,))
    # a free slot is a credit: the semaphore of a ring's return edge starts at its depth
    back = dict[int, list[Edge]]()
    for e,s in self.sem.items():
      if e.c == t and e.lag: back.setdefault(s, []).append(e)
    start = tx(*(tt.SEMINIT(max=15, init=g[0].lag * min(sum(o.path[-1] is e.path[-1] for o in g) for e in g), sems=1 << s)
                 for s,g in back.items()))
    work = [*start, *pre, *out, *([fw_call(cfg.FW_WAIT, 0, 0)] if t >= BRISC else [])]
    if const(self.cores_uop) is None: work = self.gate(num(UOp.special(self.cores, "core_id").cast(dtypes.int) < self.cores_uop), work)
    return work

  def estimates(self) -> Estimates:
    # Logical arithmetic (one 16-wide dot per output, independent of fidelity). As in Estimates.from_uops,
    # cap DRAM traffic at the parameter size per direction. L1 counts every transfer, including multicast recipients.
    def trips(n:sint) -> sint:
      if isinstance(n, int): return n
      if refs(n): return 1  # what L1 holds isn't known here
      if n.ranges or any(u.op is Ops.SPECIAL for u in n.toposort()): return int(n.vmax)
      return int(n.vmin) if n.vmin == n.vmax else n.cast(dtypes.weakint)
    flops:sint = 0
    l1:sint = 0
    traffic:dict[tuple[int, str], sint] = {}
    cores = trips(self.cores_uop)
    for o,path in self.path.items():
      count = cores * prod(trips(l.n) for l in path)
      elems = count * int(prod(o.out.shape))
      if o.kind == "mvmul": flops += elems * 2 * 16
      elif o.kind == "elw": flops += elems * (1 + int(o.code.acc or o.code.op is Ops.MUL))
      elif o.expr is not None:
        flops += elems * sum(2 if u.op is Ops.MULACC else 1 for u in o.expr.toposort() if u.op in GroupOp.ALU) // len(self.sfpu_runs(o)[1])
      elif isinstance(o.code, SFPMACRO):
        # Count arithmetic issued by a load, not the instructions captured during template setup.
        for w in map(tt.decode, o.code.words):
          if w is None: continue
          work = [w]
          if w.op is tt.TensixOp.SFPLOADMACRO and (idx:=int(w.fields()["lreg"])>>2) < len(o.code.seqs):
            seq = o.code.seqs[idx]
            work = [v for field in (seq.simple, seq.mad, seq.round) if field and field[0] < len(o.code.templates)
                    and (v:=tt.decode(o.code.templates[field[0]])) is not None]
          units = (tt.SfpuSubunit.MAD, tt.SfpuSubunit.SIMPLE, tt.SfpuSubunit.ROUND)
          flops += elems * sum(2 if v.op is tt.TensixOp.SFPMAD else 1 for v in work if v.sfpu_subunit in units)
      if o.kind in ("read", "write"):
        buf = base(o.args[0] if o.kind == "read" else o.out)
        key = (buf.arg.slot, o.kind)
        size = count * nbytes(o.out)
        l1 += size
        if isinstance(o.code, SHARE): size //= max(1, int(o.args[1].vmin))
        traffic[key] = smin(traffic.get(key, 0) + size, buf.max_numel() * buf.dtype.itemsize)
      elif o.kind in ("unpack", "pack", "send", "exchange"): l1 += count * nbytes(o.out)
      elif o.kind == "todst": l1 += count * nbytes(o.args[0])
    return Estimates(flops, l1, sum(traffic.values())).simplify()

  def reads_more(self) -> bool:
    moved = {"read": 0, "write": 0}
    def go(l:Loop, n:int):
      for x in l.body:
        if isinstance(x, Loop): go(x, n*max_trips(x.n))
        elif x.kind in moved: moved[x.kind] += n*nbytes(x.out)
    go(self.root, 1)
    return moved["read"] > 2*moved["write"]

def step(lreg:int, by:int) -> tt.Tensix: return tt.SFPIADD(imm=by, src=lreg, dest=lreg, mode=5)
def macro(c:SFPMACRO, row:int) -> tuple[list[tt.Tensix], list[tt.Tensix], list[tt.Tensix]]:
  """SFPLOADMACRO's state, the body, and the NOPs that let the last scheduled instructions finish"""
  ws, tmpl, U = [tt.decode(w) for w in c.words], [tt.decode(w) for w in c.templates], tt.SfpuSubunit
  check(all(w is not None and w.is_sfpu for w in (*ws, *tmpl)), "sfpmacro takes SFPU words")
  check(len(tmpl) <= 4 and len(c.seqs) <= 4, "SFPLOADMACRO has 4 templates and 4 sequences")
  check(ws and isinstance(ws[-1], tt.SfpuMem), "the last word is a load, store or macro: it steps to the next rows")
  # an instruction whose VD is 12 + i is captured as template i
  setup, late = [cast(tt.Tensix, cast(Any, w).replace(dest=12+i)) for i,w in enumerate(tmpl)], 0
  def field(unit, x:tuple[int, ...]|None) -> int:
    if x is None: return 0
    t, delay, flags = (*x, 0)[:3]
    check(0 <= t < len(tmpl) and 0 <= delay < 8 and flags & 0x3f == 0, f"macro sequence {x}")
    check(cast(tt.Tensix, tmpl[t]).sfpu_subunit is unit or cast(tt.Tensix, tmpl[t]).op is tt.TensixOp.SFPNOP,
          f"{cast(tt.Tensix, tmpl[t]).name} doesn't run on {unit.name}")
    return flags | delay << 3 | (4+t)
  for i,s in enumerate(c.seqs):
    check(isinstance(s, Seq), "seqs are Seq")
    if s.simple and s.round and s.simple[1] == s.round[1]:
      check(bool((*s.simple, 0)[2] & 0x40) != bool((*s.round, 0)[2] & 0x40), "Simple and Round in one cycle: one of them, not both, writes LReg[16]")
    if s.simple and s.mad and cast(tt.Tensix, tmpl[s.simple[0]]).op is tt.TensixOp.SFPSWAP:
      check(s.mad[1] != s.simple[1], "MAD can't run in SFPSWAP's cycle")
    v = field(U.SIMPLE, s.simple) | field(U.MAD, s.mad) << 8 | field(U.ROUND, s.round) << 16
    if s.store is not None:
      delay, flags = (*s.store, 0)[:2]
      # past that the store lands after Dst has been let go to the FPU, the unpacker or the packer
      check(0 <= delay <= 4 and flags & 0x3f == 0, "a store's delay is at most 4")
      v |= (flags | delay << 3 | 3) << 24
    late = max([late, *(x[1] for x in (s.simple, s.mad, s.round) if x), *(s.store[:1] if s.store else ())])
    setup += [tt.SFPLOADI(lreg=0, mode=tt.LoadImm.UPPER, imm=v >> 16), tt.SFPLOADI(lreg=0, mode=tt.LoadImm.LOWER, imm=v & 0xffff),
              tt.SFPCONFIG(target=4+i)]
  if c.seqs: setup += [tt.SFPCONFIG(imm=int(c.store_format), target=8, mode=1), tt.SFPNOP()]
  setup += [cast(tt.Tensix, tt.decode(w)) for w in c.setup]  # after the sequences, which go through LReg 0
  body = [w.replace(addr=w.addr + row) if isinstance(w, tt.SfpuMem) else cast(tt.Tensix, w) for w in ws]
  return setup, body, [tt.SFPNOP()]*(late+2 if c.seqs else 0)

def _assemble_streams(streams:dict[int, list[UOp]], reserved:dict[int, int], img:Image, kernargs:dict[int, int]) -> bytes:
  entry = {}
  special = {"core_id": cfg.CORE_ID, "core_x": cfg.CORE_X, "core_y": cfg.CORE_Y}
  for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
    def show(what:str, s:list[UOp], t=t):
      if VIZ: graph_rewrite(UOp(Ops.LINEAR, src=tuple(s)), PatternMatcher([]), name=f"{NAMES[t]} {what}")
      if DEBUG >= 5: print(f"--- {NAMES[t]} {what}\n" + listing(s))
    stream = streams[t]
    show("instructions", stream)
    if t < BRISC and stream: stream = lower_trisc(stream, t, reserved.get(t, 0), show, trace=bool(VIZ or DEBUG >= 5))
    asm = RV32Renderer().assemble(stream, base=lambda size: img.location(size), gp_base=img.gp_base(), tp_base=cfg.INSTRN_BUF,
                                  put_rodata=img.put_rodata, special=special, kernargs=kernargs, name=NAMES[t], show=show)
    entry[t] = img.put(asm)
  return img.binary((entry[BRISC], entry[NCRISC], entry[UNPACK], entry[MATH], entry[PACK]))

@dataclass(frozen=True)
class TTStreamsInfo:
  """What the disassembler names addresses, arguments and semaphores by"""
  name:str
  estimates:Estimates
  params:tuple[tuple[int, str], ...]
  buffers:tuple[tuple[int, int, int, str], ...]
  counters:tuple[tuple[int, str], ...]
  sems:tuple[tuple[int, str], ...]
  def __str__(self): return f"{self.name}  {len(self.buffers)} buffers  {len(self.counters)} counters  {len(self.sems)} semaphores"
  def ctrl_name(self, addr:int) -> str|None: return dict(self.counters).get(addr)
def unordered(l:Loop, stores:dict[Op, UOp]) -> list[tuple[Op, Op]]:
  """The neighbours whose order was the linearizer's to choose"""
  sides = [(ops(x), x) for x in l.body if ops(x)]
  return [*((a[-1], b[0]) for (a,_),(b,_) in zip(sides, sides[1:]) if stores[a[-1]] is not stores[b[0]] and
            not {stores[o] for o in a} & set(UOp.sink(*(stores[o] for o in b)).toposort())),
          *(p for x in l.body if isinstance(x, Loop) for p in unordered(x, stores))]
def handoff(e:Edge) -> str: return f"{NAMES[e.p]} -> {NAMES[e.c]}  {e.name}" + (f"  lag {e.lag}" if e.lag else "")
def streams_info(k:Lower, sink:UOp, estimates:Estimates) -> TTStreamsInfo:
  params = {p.arg.slot:p for p in sink.toposort() if p.op is Ops.PARAM and p.arg.slot in k.kernargs}
  return TTStreamsInfo(sink.arg.name, estimates,
    tuple((off, f"p{i} {params[i].dtype.name}{params[i].shape}") for i,off in k.kernargs.items()),
    tuple((b.at, b.size if b.l1 else 0, b.u.arg.slot, b.name) for b in k.bufs.values()),
    tuple((a, handoff(e)) for e,a in k.ctr.items()), tuple((s, handoff(e)) for e,s in k.sem.items()))

MAX_UOPS = 2000
def compile_kernel(sink:UOp) -> bytes: return assemble(sink)[0]

def assemble(sink:UOp) -> tuple[bytes, Estimates|None]:
  with written(None, sink.arg.name): return _assemble(sink)
def _assemble(sink:UOp) -> tuple[bytes, Estimates|None]:
  if VIZ: graph_rewrite(sink, PatternMatcher([]), name="kernel UOps")
  params = tuple(sorted((u for u in sink.toposort() if u.op is Ops.PARAM and u.addrspace in (AddrSpace.GLOBAL, AddrSpace.ALU)),
                        key=lambda p: p.arg.slot))
  if (l2:=next((u.arg.code for u in sink.src if u.op is Ops.NATIVE and isinstance(u.arg.code, L2)), None)) is not None:
    cores_uop = next(u.src[0] for u in sink.src if u.op is Ops.SPECIAL and u.arg == "cores")
    cores = int(cores_uop.vmax)
    img = Image()
    img.active, img.flags = cores, l2.flags
    if l2.ctrl: img.bss = (KERNEL_CTRL, KERNEL_CTRL + l2.ctrl)
    roles = {u.arg.risc: (list(u.src), u.arg.replay) for u in sink.src if u.op is Ops.LINEAR and isinstance(u.arg, Role)}
    streams = {t: (Loops().gate(num(UOp.special(cores, "core_id").cast(dtypes.int) < cores_uop), s) if const(cores_uop) is None and s else s)
               for t in range(5) for s in (roles.get(t, ([], 0))[0],)}
    if DEBUG >= 4: print(render_uir(sink))
    image = _assemble_streams(streams, {t: roles.get(t, ([], 0))[1] for t in range(5)}, img, kernarg_offsets(params))
    if DEBUG >= 4: print_program(image, sink.arg.name)
    return image, None
  # tiles are the elements, so a kernel is small. Every pass walks the graph: one that isn't was unrolled by mistake
  if (n:=len(sink.toposort())) > MAX_UOPS: raise Unsupported(f"TT: {n} UOps in {sink.arg.name}, {MAX_UOPS} at most: loop with RANGEs over tiles")
  k, img = Lower(sink, params), Image()
  estimates = sink.arg.estimates or k.estimates()
  if VIZ:
    from tinybh.hw.viz import trace_schedule
    trace_schedule(k, info:=streams_info(k, sink, estimates))
    if tracing: tracing[-1].info = info
  img.active, img.flags = k.cores, PROG_READ_PORTS if k.reads_more() else 0
  if k.exchange_bytes:
    img.flags |= PROG_EXCHANGE
    img.exchange = (k.exchange_bytes, k.rounds)
  img.bss = (KERNEL_CTRL, KERNEL_CTRL + k.ctrl)
  if DEBUG >= 3:
    print("\n".join([f"TT: {sink.arg.name} on {k.cores} cores", *(f"  {hex(b.at) if b.l1 else f'row {b.at}':>8}  {b.name}" for b in k.bufs.values()),
      *(f"  {NAMES[e.p]} -> {NAMES[e.c]}  {'semaphore' if e.sem else 'counter'}{f', lag {e.lag}' if e.lag else ''}: {e.name}" for e in k.es)]))
  if DEBUG >= 3:
    for a,b in unordered(k.root, k.stores): print(f"TT: nothing says that the {a.kind} into {a.out.shape} is before the {b.kind} into {b.out.shape}: "
                                                  "tie them with .after() if it matters, or write the kernel in tinybh.dsl, which runs as written")
  if DEBUG >= 4: print(render_uir(sink))
  reserved = {t:max([0, *(o.code.replay for o in ops(k.root) if o.risc == t and isinstance(o.code, RAW))]) for t in range(5)}
  image = _assemble_streams({t: k.risc(t) for t in range(5)}, reserved, img, k.kernargs)
  if DEBUG >= 4: print_program(image, sink.arg.name, lambda: streams_info(k, sink, estimates))
  return image, estimates

def print_program(image:bytes, name:str, info:Callable[[], Any]=lambda: None):
  """DEBUG=4: the size of each RISC's code. DEBUG=6: all of it, disassembled"""
  from tinybh.hw.disasm import code_sizes, disassemble
  if DEBUG >= 6: print("\n\n".join(t["src"] for t in disassemble(image, info())))
  else: print(f"TT: {name} is {len(image)} B: " + ", ".join(f"{role} {rv}+{tensix}" if tensix else f"{role} {rv}" for role,rv,tensix in code_sizes(image))
              + " (RV32+Tensix instructions)")

def listing(stream:list[UOp]) -> str:
  out, depth = [], 0
  for u in stream:
    if u.op in (Ops.END, Ops.BACKEDGE): depth -= 1
    c = u.body.arg.code if u.op is Ops.CALL else None
    srcs = u.src_without_body if c is not None else ()
    args = ", ".join(s.render(simplify=False) if s.op is not Ops.CALL else str(s.body.arg.code) for s in srcs)
    out.append("  "*depth + (f"{c} {args}" if c is not None else f"{u.op.name} {u.arg if u.op is Ops.RANGE else ''}"))
    if u.op is Ops.RANGE: depth += 1
  return "\n".join(out)
