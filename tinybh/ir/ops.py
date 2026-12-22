from __future__ import annotations
from typing import Any, Callable, cast, TYPE_CHECKING, Type, Sequence, Iterable, Final, Iterator
import functools, hashlib, itertools, math, operator, struct, weakref, collections
from dataclasses import dataclass, replace
from enum import Enum, auto
from tinybh.ir import Ops, GroupOp
from tinybh.ir.match import (BottomUpGate, KernelTrace, PatternMatcher, REWRITE_STACK_LIMIT, RewriteContext, RewriteTrace,
                             TRACK_MATCH_STATS, TrackedGraphRewrite, TrackedPatternMatcher, UPat, graph_rewrite,
                             trace_kernel, traced_kernels, tracing, ucount, uop_fields)
from tinybh.dtype import ConstType, dtypes, DType, DTypeLike, truncate, least_upper_dtype, least_upper_float, Invalid, AddrSpace, strong_dtype
from tinybh.dtype import PyConst, InvalidType, bitcast
from tinybh.helpers import all_int, prod, all_same, Context, partition, unwrap, T, argfix, flatten
from tinybh.helpers import dedup, cdiv, cmod, floordiv, floormod, to_function_name
from tinybh.helpers import SPEC, get_shape, fully_flatten
from tinybh.helpers import colored, ansilen, strides_for_shape, canonicalize_device
if TYPE_CHECKING:
  from tinybh.runtime.device import Buffer, MultiBuffer
  from tinybh.compiler.base import Estimates


class AxisType(Enum):
  def __repr__(self): return str(self)
  def __lt__(self, other:AxisType): return self.value < other.value
  DEVICE = auto(); LOOP = auto(); PLACEHOLDER = auto() # noqa: E702
  # not a loop: what it holds runs once if its bound (a condition cast to int) isn't 0
  IF = auto()

@dataclass(frozen=True, order=True)
class Ring:
  """A LOCAL or REG ALLOC of `depth` slots of this shape, one after another. The ALLOC is any one of them, whichever the loops around a use are at.
  at: where the first is, an L1 address or a slot of Dst, None if the compiler finds a place"""
  shape: tuple[int, ...]
  depth: int = 1
  at: int|None = None

@dataclass(frozen=True, order=True)
class ParamArg:
  slot: int
  dtype: DType
  vmin_vmax: tuple[PyConst, PyConst]|None = None
  name: str|None = None
  addrspace: AddrSpace = AddrSpace.GLOBAL
  device: str|tuple[str, ...]|None = None
  # the device Buffer for a realized BUFFER. the UOp is the owner of the Buffer: they live and die together (1:1)
  buffer: Buffer|MultiBuffer|None = None
  bind_on_realize: bool = False
  # the bound value of a Variable (an ALU PARAM with a value range); None means unbound
  val: PyConst|None = None
  ring: Ring|None = None
  def __repr__(self):
    fields = (("vmin_vmax", None), ("name", None), ("addrspace", AddrSpace.GLOBAL), ("device", None),
              ("bind_on_realize", False), ("val", None), ("ring", None))
    args = [repr(self.slot), repr(self.dtype)] + [f"{k}={v!r}" for k,default in fields if (v:=getattr(self, k)) != default]
    if self.buffer is not None:
      args.append(f"buffer=UOp.new_buffer({self.device!r}, {self.buffer.nbytes // self.dtype.itemsize}, {self.dtype!r}, {self.slot}).buffer")
    return f"ParamArg({', '.join(args)})"

@dataclass(frozen=True)
class StageOpts:
  device: str|tuple[str, ...]|None
  addrspace: AddrSpace = AddrSpace.GLOBAL

axis_colors = {AxisType.DEVICE: "green", AxisType.LOOP: "red", AxisType.PLACEHOLDER: "yellow", AxisType.IF: "cyan"}

range_start = {Ops.STAGE: 1, Ops.REDUCE: 1, Ops.END: 1, Ops.LINEAR: 0}

# https://en.wikipedia.org/wiki/Identity_element
@functools.cache
def identity_element(op:Ops, dt:DType) -> PyConst: return dt.const({Ops.ADD:0, Ops.MUL:1, Ops.MAX:dt.min}[op])
# unsigned arithmetic wraps mod 2^n, so its interval holds only if it fits the dtype
def wrapped(dt:DType, lo:PyConst, hi:PyConst) -> tuple[PyConst, PyConst]:
  return (lo, hi) if not dtypes.is_unsigned(dt) or 0 <= lo and hi <= dt.max else (dt.min, dt.max)
# a value read at a float dtype rounds monotonically, and an endpoint that is or becomes nan (no inf in the format) bounds nothing
def rounded(dt:DType, lo:PyConst, hi:PyConst) -> tuple[PyConst, PyConst]:
  if not dtypes.is_float(dt): return lo, hi
  lo, hi = map(truncate.get(dt, float), (lo, hi))
  return (dt.min, dt.max) if math.isnan(lo) or math.isnan(hi) else (lo, hi)

# With True as the default, this matches the old symbolic behavior
def resolve(x:UOp|bool, default:bool=True):
  if isinstance(x, bool): return x
  assert x.dtype == dtypes.bool, "UOp in resolve must be bool"
  # NOTE: generating the text for the exception is expensive, so we do this
  return bool(sx.vmin) if (sx:=x.simplify()).vmin == sx.vmax else default

# smax/smin are replacements for max/min that preserve symbolic
def _suop(lst, uop_fxn, python_fxn):
  uops, nums = partition(lst, lambda x: isinstance(x, UOp))
  return ssimplify(functools.reduce(uop_fxn, uops + ([python_fxn(nums)] if nums else [])))
def smax(*lst) -> sint: return _suop(argfix(*lst), UOp.maximum, max)
def smin(*lst) -> sint: return _suop(argfix(*lst), UOp.minimum, min)
def srender(x:sint) -> str: return x.render() if isinstance(x, UOp) else str(x)
def _align_left(*shapes:tuple[sint, ...]) -> tuple[tuple[sint, ...], ...]:
  max_dim = max(len(s) for s in shapes)
  return tuple((1,)*(max_dim-len(s))+s for s in shapes)
def to_max_shape(shape:tuple[sint, ...]) -> tuple[int, ...]: return tuple(int(x.vmax) if isinstance(x, UOp) else x for x in shape)
def _sshape(shape:tuple[sint, ...]) -> tuple[sint, ...]:
  return tuple(int(x.vmax) if isinstance(x, UOp) and x.variables() else x for x in shape)
def _broadcast_shape(*shapes:tuple[sint, ...]) -> tuple[sint, ...]:
  if all_same(shapes): return shapes[0]
  # per right-aligned dim: sizes of 1 broadcast to the others, which must all agree
  ret = []
  for sizes in zip(*_align_left(*shapes)):
    if len(rest:=dedup([s for s in sizes if isinstance(s, UOp) or s != 1])) > 1:
      raise IndexError(f"shape mismatch: objects cannot be broadcast to a single shape {shapes}")
    ret.append(rest[0] if rest else 1)
  return tuple(ret)
def broadcast_axes(src_shape:tuple[sint, ...], out_shape:tuple[sint, ...]) -> tuple[int, ...]:
  # out axes that are added or expanded
  if (nleft:=len(out_shape)-len(src_shape)) < 0: raise RuntimeError(f"cannot broadcast {src_shape} into {out_shape}")
  return tuple(range(nleft)) + tuple(nleft+i for i,s in enumerate(src_shape) if resolve(s == 1, default=False) and resolve(out_shape[nleft+i] != 1))

def ssimplify(uop:sint): return uop.ssimplify() if isinstance(uop, UOp) else uop
def sym_infer(uop: UOp|int, var_vals: dict[str, int]) -> int: return uop.sym_infer(var_vals) if isinstance(uop, UOp) else uop

def range_str(u:UOp, color=False) -> str:
  ret = '_'.join(["m"+str(-x) if isinstance(x, int) and x < 0 else str(x) for x in u.axis_id])
  return colored(ret, axis_colors[u.axis_type]) if color else ret

def multirange_str(rngs:Iterable[UOp], color=False, pad=None) -> str:
  ret = ','.join([range_str(x, color=color) for x in sorted(rngs, key=lambda x: x.arg)])
  if pad is not None: ret += " " * (pad-ansilen(ret))
  return ret

def shape_to_shape_arg(arg:tuple[sint, ...]) -> UOp:
  src = tuple(UOp.const(x) for x in arg)
  for x in src:
    if not dtypes.is_int(x.dtype): raise RuntimeError(f"shape must be int, got {x.dtype} in {arg}")
  return src[0] if len(src) == 1 else UOp(Ops.STACK, src=src)

def promo_dtype(src:tuple[UOp,...]) -> DType:
  dts = [x.dtype for x in src]
  return dts[0] if all_same(dts) else least_upper_dtype(*dts)

def dtype_from_uop(op:Ops, src:tuple[UOp,...], arg:Any) -> DType:
  # here are the dtype production rules, total over all Ops
  if op in GroupOp.PassthroughDType: return src[0].dtype
  if op in GroupOp.PromoteDType: return promo_dtype(src)
  match op:
    case Ops.STORE | Ops.LINEAR | Ops.SINK | Ops.PROGRAM | Ops.SOURCE | \
         Ops.BACKEDGE | Ops.BARRIER | Ops.NOOP | Ops.REWRITE_ERROR:
      # always void
      return dtypes.void
    case Ops.CALL:
      # a call has the dtype of its body
      return src[0].dtype
    case Ops.NATIVE:
      return src[0].dtype if src else dtypes.void
    case Ops.INDEX:
      return src[0].dtype
    case Ops.CMPLT | Ops.CMPNE | Ops.CMPEQ:
      return dtypes.bool
    case Ops.SIN | Ops.LOG2 | Ops.EXP2 | Ops.SQRT | Ops.RECIP:
      return dtypes.bool if src[0].base.is_invalid else least_upper_float(src[0].dtype)
    case Ops.WHERE:
      if src[0].dtype != dtypes.bool: raise RuntimeError(f"where cond must be bool, got {src[0].dtype}")
      return promo_dtype(src[1:])
    case Ops.STACK:
      if len(src) == 0: return dtypes.void
      return promo_dtype(src)
    case Ops.FDIV:
      return least_upper_float(promo_dtype(src))
    case Ops.SHL | Ops.SHR:
      if not all(dtypes.is_int(x.dtype) or x.base.is_invalid for x in src):
        raise RuntimeError(f"shift operands must be int, got {[x.dtype for x in src]}")
      return src[0].dtype
    case Ops.BUFFER | Ops.ALLOC | Ops.EXTERN | Ops.PARAM:
      assert isinstance(arg, ParamArg), f"{op} must have ParamArg"
      return arg.dtype
    case Ops.BINARY:
      return dtypes.uint8
    case Ops.CAST | Ops.BITCAST:
      assert isinstance(arg, DType), f"CAST/BITCAST arg must be DType, got {arg}"
      return arg
    case Ops.CONST:
      # derived from the value. order matters: bool is an int subclass, ConstFloat is a float subclass
      if isinstance(arg, InvalidType): return dtypes.bool  # Invalid is always bool, the promo lattice bottom
      if isinstance(arg, bool): return dtypes.bool
      if isinstance(arg, int): return dtypes.weakint
      if isinstance(arg, float): return dtypes.weakfloat
      raise TypeError(f"no dtype for CONST with arg {arg}")
  raise RuntimeError(f"no dtype for {op} with arg {arg}")

class UOpMetaClass(type):
  ucache:dict[tuple, weakref.ReferenceType[UOp]] = {}
  def __call__(cls, op:Ops, src:tuple[UOp,...]=tuple(), arg:Any=None):
    # NOTE: the key must separate nodes of different dtype: a CONST's dtype is the type of its arg, and True == 1 as dict keys
    if (wret:=UOpMetaClass.ucache.get(key:=(op, src, arg, type(arg)), None)) is not None and (ret:=wret()) is not None: return ret
    UOpMetaClass.ucache[key] = weakref.ref(created:=super().__call__(op, src, arg))
    if SPEC > 1:
      from tinybh.ir.spec import spec_full
      if SPEC > 2:
        # SPEC=3 checks the shape
        _ = created._shape
      fret = spec_full.rewrite(created)
      if fret is not True: raise RuntimeError(f"SPEC ISSUE {fret}: {created}")
    return created

# recursive_property replaces functools.cached_property in recursive UOp functions to prevent RecursionError
class recursive_property:
  def __init__(self, fxn):
    self.fxn = fxn
    self.nm = fxn.__name__
    self.__doc__ = fxn.__doc__
  def __get__(self, x:UOp|None, owner=None):
    if x is None: return self
    # NOTE: this is a non-data descriptor, so it's only called if the value isn't in x.__dict__
    # compute it in post order (srcs left to right) for x and all the srcs that don't have it yet
    nm, stack = self.nm, [x]
    while stack:
      if nm in (d:=(node:=stack[-1]).__dict__): stack.pop()
      elif missing:=[s for s in node.src if nm not in s.__dict__]: stack.extend(reversed(missing))
      else:
        d[nm] = self.fxn(node)
        stack.pop()
    return x.__dict__[nm]

class _UOpTuple(tuple):
  # UOps are hash-consed, so structurally identical UOps are the same object and equality can be identity.
  # This keeps tuple < from rescanning deep equal prefixes with O(n) value equality at every level of the walk.
  __hash__ = tuple.__hash__
  def __eq__(self, other): return self is other
  def __ne__(self, other): return self is not other

# we import this late so we can use resolve/smax in mixins
from tinybh.mixin import Mixin

# NOTE: this should be frozen, but frozen is slower
@dataclass(eq=False, slots=True)
class UOp(Mixin, metaclass=UOpMetaClass):
  op:Ops
  src:tuple[UOp, ...] = tuple()
  arg:Any = None
  @recursive_property
  def dtype(self) -> DType: return dtype_from_uop(self.op, self.src, self.arg)
  def __del__(self):
    # NOTE: getattr because this object may be partially constructed
    try: del UOpMetaClass.ucache[(self.op, self.src, self.arg, type(self.arg))]
    except (AttributeError, KeyError): pass
  def __reduce__(self): return UOp, (self.op, self.src, self.arg)
  def replace(self, **kwargs) -> UOp:
    new_args = (kwargs.pop("op", self.op), kwargs.pop("src", self.src), kwargs.pop("arg", self.arg))
    assert len(kwargs) == 0, f"unused kwargs in replace {list(kwargs)}"
    if (self.op, self.src, self.arg) == new_args: return self
    return UOp(*new_args)
  @property
  def val(self):
    if self.op is Ops.CONST: return self.arg

    # a casted const CAST(dt, CONST(v)) is one const: .val reads the value through the CAST
    assert self.op is Ops.CAST and self.src[0].op is Ops.CONST, f"val is only for consts, got {self.op}"
    return self.src[0].val
  @property
  def is_invalid(self) -> bool: return self.op is Ops.CONST and self.val is Invalid
  @recursive_property
  def key(self) -> bytes:
    return hashlib.sha256(str((self.op, self.dtype, self.arg)).encode() + b"".join([s.key for s in self.src])).digest()
  def __repr__(self):
    from tinybh.ir.render import pretty_print
    return pretty_print(self)
  def argstr(self):
    if self.op is Ops.REDUCE: return f'({", ".join(map(str, self.arg))})'
    return repr(self.arg)

  @functools.cached_property
  def backward_slice(self:UOp) -> dict[UOp, None]:
    res: dict[UOp, None] = self.toposort()
    res.pop(self)
    return res

  @property
  def backward_slice_with_self(self:UOp) -> dict[UOp, None]: return {self:None, **self.backward_slice}
  def op_in_backward_slice_with_self(self, *ops:Ops) -> bool:
    # early-exit dfs, doesn't build (and cache) the backward_slice
    seen, stack = set(), [self]
    while stack:
      if (x:=stack.pop()) in seen: continue
      if x.op in ops: return True
      seen.add(x)
      stack.extend(x.src_without_body)
    return False

  def toposort(self, gate:Callable|None=None, enter_calls=False) -> dict[UOp, None]:
    cache: dict[UOp, None] = {}
    stack: list[tuple[UOp, bool]] = [(self, False)] # each stack entry is (node, visited_flag)
    while stack:
      node, visited = stack.pop()
      if node in cache: continue
      if not visited:
        if gate is None or gate(node):
          stack.append((node, True))  # push node back on stack to process after its srcs
          for s in reversed(node.src if enter_calls else node.src_without_body):
            stack.append((s, False)) # push srcs on the stack
      else: cache[node] = None # second time i'm seeing this node, add it to returned toposort
    return cache

  def topovisit(self, visitor:Callable[[UOp], T], cache:dict[UOp, T]) -> T:
    # NOTE: this shares a lot of code with toposort
    stack: list[tuple[UOp, bool]] = [(self, False)]
    while stack:
      node, visited = stack.pop()
      if node in cache: continue
      if not visited:
        stack.append((node, True))
        for s in reversed(node.src): stack.append((s, False))
      else: cache[node] = visitor(node)
    return cache[self]

  @functools.cached_property
  def tuplize(self) -> _UOpTuple:
    # arg goes through repr: args of different types (None, str, tuple) must stay mutually comparable for the sort
    return _UOpTuple((self.op.value, repr(self.arg), self.dtype,)+tuple([x.tuplize for x in self.src]))

  # *** uop shape stuff ***

  @recursive_property
  def _shape(self) -> tuple[sint, ...]|None:
    # elementwise ops are the most common, they are first
    if self.op in GroupOp.UnaryElementwise:
      assert len(self.src) == 1, "unary ops must have 1 src"
      return self.src[0]._shape

    if self.op in GroupOp.Broadcastable:
      input_shapes = [x._shape for x in self.src]
      assert len(self.src) > 0 and all(x is not None for x in input_shapes), f"None input shape not supported for {self.op}"
      # broadcasting lives in _shape property now
      return _broadcast_shape(*input_shapes)

    match self.op:
      # late ops don't have shape
      case Ops.BARRIER | Ops.SINK | Ops.REWRITE_ERROR | Ops.BACKEDGE | \
           Ops.LINEAR | Ops.PROGRAM | Ops.SOURCE | Ops.NOOP:
        return None

      case Ops.INDEX:
        return tuple(d for s in self.src[1:] for d in s.shape) + self.src[0].shape[len(self.src)-1:]

      case Ops.STACK:
        if len(self.src) == 0: return ()
        return (len(self.src),) + self.src[0].shape
      case Ops.CONST:
        return ()

      # some ops init the shape

      case Ops.RANGE | Ops.SPECIAL: return ()
      case Ops.BINARY: return (len(self.arg),)
      case Ops.BUFFER | Ops.ALLOC | Ops.EXTERN | Ops.PARAM:
        assert len(self.src[0].as_shape) <= 1
        return self.src[0].as_shape
      case Ops.STAGE:
        # STAGE adds its range extents to the front, opposite of INDEX
        return tuple([int(r.vmax+1) for r in self.src[1:]])+self.src[0].shape

      # passthrough ops
      case Ops.MSTACK | Ops.MSELECT | Ops.DETACH | Ops.AFTER | Ops.LOAD | \
           Ops.COPY | Ops.STORE | Ops.END | Ops.CALL:
        return self.src[0]._shape

      case Ops.NATIVE:
        return self.src[0]._shape if self.src else ()

      case Ops.BITCAST:
        ps = self.src[0]._shape
        if ps is None: return None
        if (output_sz:=self.dtype.itemsize) != (input_sz:=self.src[0].dtype.itemsize):
          if len(ps) == 0 or (isinstance(ps[-1], int) and (ps[-1]*input_sz) % output_sz): raise RuntimeError("unsupported size in bitcast")
          return ps[:-1]+(ssimplify((ps[-1]*input_sz) // output_sz),)
        return ps

    # movement ops change the shape
    if self.op in GroupOp.ShapeChanging:
      ps = self.src[0]._shape
      if ps is None: raise RuntimeError(f"movement op {self.op} requires shape, {self.src[0].op} doesn't have one")
      match self.op:
        case Ops.RESHAPE:
          if not all(resolve(x >= 0) for x in self.marg): raise ValueError(f"shape can't contain negative numbers {self.marg}")
          # with symbolic views prod equality can be true at runtime but unprovable, only reject provably unequal products
          if resolve(prod(ps) != prod(self.marg), False): raise ValueError(f"bad reshape: {ps} -> {self.marg}")
          return self.marg
        case Ops.EXPAND:
          return tuple(self.marg) + ps
        case Ops.PERMUTE:
          if sorted(self.marg) != list(range(len(ps))): raise ValueError(f"invalid permutation {self.marg} of len {len(ps)}")
          return tuple(ps[i] for i in self.marg)
        case Ops.PAD:
          # TODO: why do i need resolve here?
          if len(ps) != len(self.marg) or not all(resolve(sz>=0) and resolve(0<=o) and resolve(o+s<=sz) for s,(o,sz) in zip(ps, self.marg)):
            raise ValueError(f"invalid pad {self.marg} for {ps}")
          return tuple(sz for _,sz in self.marg)
        case Ops.SHRINK:
          # TODO: why do i need resolve here?
          if len(ps) != len(self.marg) or not all(resolve(0<=o) and resolve(sz>=0) and resolve(o+sz<=s) for s,(o,sz) in zip(ps, self.marg)):
            raise ValueError(f"invalid shrink {self.marg} for {ps}")
          return tuple(sz for _,sz in self.marg)
        case Ops.UNSHARD: return tuple(s*self.src[1:][self.arg.index(a)].shard_count if a in self.arg else s for a,s in enumerate(ps))
        case Ops.REDUCE:
          num_axes = self.arg[1]
          if not isinstance(num_axes, int) or num_axes < 0 or num_axes > len(ps):
            raise ValueError(f"invalid type for axis: {num_axes}")
          return ps[num_axes:]

    # all Ops must be explicitly handled
    raise NotImplementedError(f"no shape handling for {self.op} with {self.dtype}")

  @property
  def shape(self) -> tuple[sint, ...]:
    if (ret:=self._shape) is None: raise RuntimeError(f"shape requested, but {self.op} doesn't have a shape")
    return ret

  @property
  def shard_shape(self) -> tuple[sint, ...]:
    if not isinstance(self.device, tuple) or self.axis is None: return self.shape
    dcount = self.src[1].shard_count if self.op is Ops.UNSHARD else len(self.device)
    return tuple(x//dcount if i == self.axis else x for i,x in enumerate(self.shape))

  @property
  def max_shard_shape(self) -> tuple[int, ...]: return to_max_shape(self.shard_shape)

  @functools.cached_property
  def ended_ranges(self) -> tuple[UOp, ...]:
    if self.op is Ops.END: return tuple(r for r in self.src[1:] if r.op is Ops.RANGE)
    if self.op is Ops.BACKEDGE: return self.src[1:2]  # the condition's other ranges remain live
    # a list of statements: the loops among them end in it, though what they hold isn't a src of their END
    if self.op is Ops.LINEAR: return tuple(r for s in self.src if s.op in (Ops.END, Ops.BACKEDGE) for r in s.ended_ranges)
    if self.op in range_start: return self.src[range_start[self.op]:]
    if self.op is Ops.AFTER: return tuple(flatten([x.ended_ranges for x in self.src[1:]]))
    if self.op is Ops.BARRIER: return tuple(flatten([x.ended_ranges for x in self.src]))
    # UNSHARD ends its sharding ranges
    if self.op is Ops.UNSHARD: return self.src[1:]
    # MSELECT picks a single lane, so consumers are no longer indexed by the source's device range.
    if self.op is Ops.MSELECT: return tuple(r for r in self.src[0].ranges if r.axis_type is AxisType.DEVICE)
    return ()

  # determine what ranges this is in
  @recursive_property
  def _ranges(self) -> dict[UOp, None]:
    ret: dict[UOp, None] = {}
    for s in self.src: ret.update(s.ranges)
    # an ended RANGE ends itself, anything else ends the ranges it carries (same as not flowing through it, pre add_control_flow)
    for er in self.ended_ranges:
      for r in ((er,) if er.op is Ops.RANGE else er.ranges): ret.pop(r, None)
    return ret

  @property
  def ranges(self) -> dict[UOp, None]:
    if self.op is Ops.RANGE: return {self:None} | self._ranges
    return self._ranges

  @property
  def axis_id(self) -> tuple[int, ...]:
    assert self.op is Ops.RANGE, f"axis_id is only for RANGE, not {self.op}"
    return self.arg[1:]

  @property
  def axis_type(self) -> AxisType:
    assert self.op is Ops.RANGE, f"axis_type is only for RANGE, not {self.op}"
    return self.arg[0]

  # *** uop evaluation ***

  def simplify(self):
    if self.op is Ops.CONST: return self
    if self.op is Ops.SINK and all(s.op is Ops.CONST or (s.op is Ops.STACK and all(x.op is Ops.CONST for x in s.src)) for s in self.src): return self
    # late import!
    from tinybh.ir.symbolic import symbolic
    with Context(TRACK_MATCH_STATS=0):
      return graph_rewrite(self, symbolic, name="simplify")
  def ssimplify(self) -> UOp|ConstType:
    if (ret := self.simplify()).op is Ops.CAST and ret.src[0].op is Ops.CONST: return ret.dtype.const(ret.src[0].val)
    return ret.val if ret.op is Ops.CONST else ret
  def _eval(self, dtype, expected_type:Type[T]) -> T:
    assert self.dtype in dtype, f"eval with wrong dtype {self}"
    vmin, vmax = (simple_self:=self.simplify())._min_max
    if vmin != vmax: raise ValueError(f"eval failed to be a single number, range is {vmin} to {vmax} in {simple_self.render()}")
    assert isinstance(vmin, expected_type), f"vmin is wrong dtype {type(vmin)} != {expected_type}"
    return vmin
  def __bool__(self): return self._eval((dtypes.bool,), bool)
  def __int__(self): return self._eval(dtypes.wints, int)
  def __float__(self): return float(self._eval(dtypes.floats+(dtypes.weakfloat,), float))
  def substitute(self, dvars:dict[UOp, UOp], name:str|None=None, extra_pm:PatternMatcher|None=None, walk:bool=False, enter_calls:bool=False):
    dvars = {k:v for k,v in dvars.items() if k is not v}
    if len(dvars) == 0: return self
    with Context(TRACK_MATCH_STATS=(0 if name is None else TRACK_MATCH_STATS.value)):
      return graph_rewrite(self, (extra_pm+_substitute) if extra_pm is not None else _substitute, dvars,
                           bottom_up=True, walk=walk, enter_calls=enter_calls, name=name)
  # NOTE: this is not called by Tensor slice (Tensor handles UOps directly), but satisfies SupportsIndex for type checking
  def __index__(self): return self.__int__()

  # *** uop tracing stuff ***

  @recursive_property
  def trace_num(self):
    num = next(ucount)
    # the trace must not retain the device Buffer: store a placeholder instead (the real one would pin memory and fail pickling)
    arg = replace(self.arg, buffer=cast("Buffer", object())) if isinstance(self.arg, ParamArg) and self.arg.buffer is not None else self.arg
    uop_fields[num] = (self.op, tuple(s.trace_num for s in self.src), arg)
    return num

  # *** uop syntactic sugar ***

  def sink(*srcs:UOp|None, **kwargs):  # pylint: disable=no-self-argument
    return UOp(Ops.SINK, src=tuple([x for x in srcs if x is not None]), **kwargs)
  def group(*srcs:UOp|None):  # pylint: disable=no-self-argument
    if len(srcs) == 1 and isinstance(srcs[0], UOp): return srcs[0]
    return UOp(Ops.STACK).after(*[x for x in srcs if x is not None])
  @property
  def body(self) -> UOp:
    """the body of a CALL: the program, copy or function reference being called (its first src)"""
    if self.op is not Ops.CALL: raise RuntimeError(f"body requested, but {self.op} is not a CALL")
    return self.src[0]
  @property
  def is_inline_call(self) -> bool:
    return self.op is Ops.CALL and self.body.op is Ops.SINK and self.body.arg is None and not self.arg.precompile
  @property
  def has_unbound_outputs(self) -> bool:
    """does this call still have unresolved outputs: ALLOCs among its inputs (minted by call_with_outputs,
    resolved when the call is inlined or the outputs are materialized)."""
    return self.op is Ops.CALL and any((b:=x.unsharded_base).op is Ops.ALLOC and not b.arg.bind_on_realize for x in self.src[1:])
  def index(self, *srcs:UOp|int|None, **kwargs):
    new_srcs: list[UOp] = [UOp.const(x) if isinstance(x, int) else x for x in srcs if x is not None]
    if len(new_srcs) == 1 and new_srcs[0].op is Ops.CONST and self.op is Ops.STACK: return self.src[new_srcs[0].val]
    ret = UOp(Ops.INDEX, src=(self,)+tuple(new_srcs), **kwargs)
    return UOp.invalid().expand(ret.shape) if self.base.is_invalid else ret
  def __getitem__(self, idx):
    # buffers index into INDEX UOps (scalar lookup); everything else uses the shared mixin view path
    if self.addrspace in (None, AddrSpace.ALU, AddrSpace.TEMPLATE) or self.device is not None: return super(UOp, self).__getitem__(idx)
    idx = self._normalize_indices(list(argfix(idx)))
    if len(slice_idx:=[i for i,x in enumerate(idx) if isinstance(x, slice)]):
      # apply SHRINK for slices that aren't the full range
      bounds = tuple((0 if s.start is None else s.start, self.shape[i] if s.stop is None else s.stop) if isinstance(s, slice) else (0, self.shape[i])
                     for i, s in enumerate(idx))
      src = self.shrink(bounds)
      non_slice_args = [x for x in idx if not isinstance(x, slice)]
      if not non_slice_args: return src  # all dims are slices, no indexing needed
      perm = src.permute(tuple([i for i in range(src.ndim) if i not in slice_idx] + slice_idx))
      return perm.index(*non_slice_args)
    return self.index(*idx)
  @property
  def _uop(self) -> UOp: return self
  @classmethod
  def _wrap_uop(cls, u:UOp) -> UOp: return u
  def const_like(self, b:ConstLike, dtype:DType|None=None):
    ret = UOp.const(b, dtype or self.dtype)
    return ret._mop(Ops.EXPAND, arg=self._shape) if self._shape and ret._shape != self._shape else ret
  def broadcast(self, count:int):
    if count == 1: return self
    return UOp(Ops.STACK, src=(self,)*count)
  def load(self, *src:UOp, **kwargs): return UOp(Ops.LOAD, src=(self,)+src, **kwargs)
  def store(self, src:UOp|ConstType, gate:UOp|None=None):
    # a value broadcasts to its target, a shapeless payload (LINEAR, PROGRAM) is stored as is
    if isinstance(src, UOp) and src._shape is not None: src = src._broadcast_to(self.shape)
    srcs = (self, self.const_like(src) if not isinstance(src, UOp) else src) + ((gate,) if gate is not None else ())
    return UOp(Ops.STORE, src=srcs)
  def end(self, *src:UOp): return UOp(Ops.END, src=(self,)+src) if len(src) else self
  def backedge(self, loop:UOp, cond:UOp): return UOp(Ops.BACKEDGE, src=(self, loop, cond))
  def after(self, *src:UOp): return UOp(Ops.AFTER, src=(self,)+src) if len(src) else self
  @property
  def without_after(self) -> UOp: return self.src[0].without_after if self.op is Ops.AFTER else self
  @staticmethod
  def ins(op, src:tuple[UOp, ...], dtype:DType, *regs:UOp) -> UOp:
    native = UOp.native(op, regs[0].cast(dtype).after(*regs[1:])) if regs else UOp.native(op, dtype=dtype)
    return native.call(*src)
  def alu(self, op, *src:UOp, **kwargs): return UOp(op, src=(self, *src), **kwargs)
  @staticmethod
  def const(b:ConstLike, dtype:DType|None=None):
    if isinstance(b, UOp): return b if dtype is None else b.cast(dtype)
    if dtype is None or b is Invalid: dtype = dtypes.from_py(b)
    # NOTE: it always has to be STACK now, even if they are all the same
    if isinstance(b, tuple): return UOp.stack(*[UOp.const(c, dtype) for c in b])
    # .cast folds away at exactly the dtypes a CONST derives (bool/weakint/weakfloat): bare there, the pair everywhere else
    return UOp(Ops.CONST, arg=dtype.const(b), src=()).cast(dtype)
  # cast, except for CONST, in which case rebuild a new CONST at the dtype
  def ccast(self, dtype:DType): return UOp.const(self.val, dtype) if self.op is Ops.CONST else self.cast(dtype)
  # a forced CAST for bool: .cast(bool) folds, so UOp.const cannot state the width
  @staticmethod
  def cconst(b:ConstLike, dtype:DType): return UOp(Ops.CAST, src=(UOp.const(b),), arg=dtype)
  @staticmethod
  def range(end:sint, axis_id, axis_type=AxisType.LOOP, *, dtype=dtypes.weakint):
    return UOp(Ops.RANGE, src=(sint_to_uop(end, dtype),), arg=(axis_type, axis_id))
  @staticmethod
  def loop(axis_id:int): return UOp.range(UOp(Ops.NOOP), axis_id, dtype=dtypes.void)
  @staticmethod
  def special(end:sint, name:str): return UOp(Ops.SPECIAL, src=(sint_to_uop(end),), arg=name)
  def _rop(self, op:Ops, axis:tuple[int, ...]):
    # NOTE: we don't allow reduce on 1s axis
    axis = tuple(sorted(axis))
    reduce_axis = tuple(x for x in axis if resolve(self.shape[x] != 1))
    if not len(reduce_axis):
      return self.reshape(tuple(s for i,s in enumerate(self.shape) if i not in axis))
    # permute so reduced axes are at the front
    perm = reduce_axis + tuple(i for i in range(len(self.shape)) if i not in reduce_axis)
    ret = UOp(Ops.REDUCE, src=(self.permute(perm),), arg=(op, len(reduce_axis)))
    return ret.reshape(tuple(s for i,s in enumerate(self.shape) if i not in axis)) if axis != reduce_axis else ret
  @staticmethod
  def invalid() -> UOp: return UOp.const(Invalid)
  def valid(self, cond) -> UOp: return cond.where(self, UOp.invalid())
  def get_idx(self) -> UOp:
    if self.op is Ops.STACK: return UOp.stack(*(x.get_idx() for x in self.src))
    return self.src[1] if self.op is Ops.WHERE and self.src[2].is_invalid else self
  def get_valid(self) -> UOp:
    if self.op is Ops.STACK: return UOp.stack(*(x.get_valid() for x in self.src))
    return self.src[0] if self.op is Ops.WHERE and self.src[2].is_invalid else UOp.const(not self.is_invalid)
  def reduce(self, *src:UOp, arg=None, **kwargs):
    return UOp(Ops.REDUCE, src=(self,)+src, arg=(arg, 0) if isinstance(arg, Ops) else arg, **kwargs)

  def stage(self, *args, **kwargs): return UOp(Ops.STAGE, src=(self,)+args, **kwargs)
  def overflows(self, dtype:DType) -> bool: return self.vmin < dtype.min or dtype.max < self.vmax

  def split_uop(self:UOp, sep:Ops) -> Iterator[UOp]:
    stack = [self]
    while stack:
      if (u:=stack.pop()).op is sep: stack.extend(reversed(u.src))
      else: yield u

  # *** multi-device helpers ***

  def unshard(self, axis:int|tuple[int, ...]|None, device_range:UOp|tuple[UOp, ...]|None=None):
    assert axis is not None, "multi None is no longer supported"
    # an UNSHARD carries the value and one sharding range per sharded axis (arg is the tuple of sharded axes,
    # sorted). the single-axis axis form defaults the range to a DEVICE range over the devices; a range need not
    # be DEVICE, e.g. a LOCAL range shards a kernel tile into per-thread fragments
    if isinstance(axis, int): axis = (axis,)
    if device_range is None:
      assert isinstance(self.device, tuple), f"multi device must be tuple, {self.device} isn't"
      device_range = UOp.device_range_src(self.device)
    if isinstance(device_range, UOp): device_range = (device_range,)
    assert isinstance(device_range, tuple) and len(axis) == len(device_range) and len(set(axis)) == len(axis)
    axis, device_range = map(tuple, zip(*sorted(zip(axis, device_range))))
    return UOp(Ops.UNSHARD, src=(self, *device_range), arg=axis)

  @property
  def shard_count(self) -> int: return int(self.vmax)+1

  @property
  def sharding(self) -> tuple[tuple[int, UOp], ...]:
    """(axis, RANGE) pairs this value is sharded over (the source of truth for shard bounds/counts)."""
    return tuple(zip(self.arg, self.src[1:])) if self.op is Ops.UNSHARD else ()

  @functools.cached_property
  def axis(self) -> int|None:
    # COPY removes axis. TODO: add more tests for this, and consider MSELECT/MSTACK
    if self.op is Ops.COPY: return None
    if self.op is Ops.UNSHARD:
      if len(self.arg) != 1: raise RuntimeError(f"UOp is sharded on multiple axes {self.arg}, use .sharding")
      return self.arg[0]
    # NOTE: we always choose [-1]. src axes are right-aligned into the output shape
    if self.op in GroupOp.ALU.union({Ops.STACK}):
      return axes[-1] if (axes := dedup([x.axis+len(self.shape)-len(x.shape) for x in self.src if x.axis is not None])) else None
    if len(self.src) == 0 or (src_axis := self.src[0].axis) is None: return None
    dcount = 1
    if self.op is Ops.RESHAPE:
      dcount = len(self.device) if isinstance(self.device, tuple) else \
        next(u.src[1] for u in self.src[0].toposort() if u.op is Ops.UNSHARD).shard_count
    return self._axis_after(src_axis, dcount)

  def _axis_after(self, src_axis:int, dcount:int):
    if self.op is Ops.SHRINK and self.marg[src_axis] != (0, self.src[0].shape[src_axis]):
      return None # SHRINK will remove the sharding if it's on axis
    if self.op is Ops.REDUCE:
      if src_axis < self.arg[1]: return None
      return src_axis - self.arg[1]
    if self.op is Ops.RESHAPE:
      arg_acc:list[sint] = [ssimplify(x) for x in itertools.accumulate(self.marg, operator.mul, initial=1)]
      # new_axis is the last one that preserves prod(prior to new_axis) and must not move items between shards
      target = ssimplify(prod(self.src[0].shape[:src_axis]))
      if target not in arg_acc: raise RuntimeError(f"reshape {self.src[0].shape} -> {self.shape} moved items between shards")
      new_axis = len(arg_acc) - arg_acc[::-1].index(target) - 1
      if self.shape[new_axis] % dcount != 0: raise RuntimeError(f"reshape {self.src[0].shape} -> {self.shape} moved items between shards")
      return new_axis
    if self.op is Ops.PERMUTE: return self.marg.index(src_axis)
    if self.op is Ops.EXPAND: return src_axis + len(self.marg)
    return src_axis

  def _shard(self, axis:int, rng:UOp) -> UOp:
    if len(self.shape) == 0: return self  # scalars broadcast, no sharding needed
    dcount = rng.shard_count
    if self.shape[axis] % dcount != 0: raise RuntimeError(f"multi axis uneven: {self.shape[axis]=} {axis=} {dcount=}")
    sz = self.shape[axis] // dcount
    return self.shrink(tuple((0,s) if i != axis else (rng*sz,rng*sz+sz) for i,s in enumerate(self.shape)))
  def shard(self, devices:tuple[str, ...], axis:int|None=None) -> UOp:
    copied = self.copy_to_device(devices)
    return copied if axis is None else copied._shard(axis, UOp.range(len(devices), 0, AxisType.DEVICE)).unshard(axis)

  def copy_to_device(self, device:str|tuple[str, ...]):
    if self.dtype in dtypes.weaks: raise RuntimeError(f"cannot create storage for weak dtype {self.dtype}")
    # multi-device COPYs carry the DEVICE range as src[1] (like UNSHARD's sharding ranges)
    return UOp(Ops.COPY, src=(self, *UOp.device_range_src(device)), arg=device)
  def store_call(self, src:UOp) -> UOp:
    """Executable bulk transfer into this buffer."""
    return self.param_like(0).store(src.param_like(1)).call(self, src)
  def mselect(self, arg:int) -> UOp: return UOp(Ops.MSELECT, src=(self,), arg=arg)
  def mstack(self, *srcs: UOp) -> UOp: return UOp(Ops.MSTACK, src=(self,)+srcs) if len(srcs) else self

  # little helpers
  def on_creation_device(self:UOp): return self.device == "HOST"
  def needs_storage(self:UOp) -> bool: return not self.is_virtual and (self.storage_base.op is Ops.ALLOC or not self.has_buffer_identity())

  # *** uop movement ops ***

  @property
  def base(self) -> UOp:
    if self.op in GroupOp.Movement: return self.src[0].base
    if self.op is Ops.DETACH: return self.src[0].base  # DETACH can't change base
    return self

  # base with UNSHARD
  @property
  def unsharded_base(self) -> UOp: return self.src[0].base if self.op is Ops.UNSHARD else self.base

  # the storage this uop ultimately targets: base with UNSHARD, BITCAST and AFTER stripped
  @recursive_property
  def _storage_base(self) -> UOp|None:
    if self.op in GroupOp.Movement|{Ops.DETACH, Ops.BITCAST, Ops.AFTER, Ops.UNSHARD}: return self.src[0].storage_base
    return None
  @property
  def storage_base(self) -> UOp: return self if (base:=self._storage_base) is None else base

  # cached property here makes external_uop_gc fail, why?
  @property
  def as_shape(self) -> tuple[sint, ...]:
    if self.op is Ops.CONST: return (self.val,)
    if self.op is not Ops.STACK: return (ssimplify(self),)
    return tuple(s.val if s.op is Ops.CONST else ssimplify(s) for s in self.src)

  @functools.cached_property
  def marg(self):
    match self.op:
      case Ops.RESHAPE | Ops.EXPAND | Ops.PERMUTE: return self.src[1].as_shape
      case Ops.PAD | Ops.SHRINK: return tuple(zip(self.src[1].as_shape, self.src[2].as_shape))
      case _: raise RuntimeError(f"{self.op} is not a MovementOp")

  def _mop(self, op:Ops, arg) -> UOp:
    if op in {Ops.SHRINK, Ops.PAD} and len(arg) == 0:
      assert len(self.shape) == 0, "0 len arg only valid on zero length shape"
      return self
    if op is Ops.PERMUTE and arg == tuple(range(self.ndim)): return self
    match op:
      case Ops.RESHAPE | Ops.EXPAND | Ops.PERMUTE: src_args = [arg]
      case Ops.PAD | Ops.SHRINK: src_args = list(zip(*arg))
      case Ops.STACK:
        srcs = (self,)+tuple(arg)
        dtype = dtype_from_uop(Ops.STACK, srcs, None)
        return UOp(Ops.STACK, src=tuple(u if u.base.is_invalid else u.ccast(dtype) for u in srcs))
      case _: raise RuntimeError(f"{op} is not a MovementOp")
    usrcs = [shape_to_shape_arg(arg) for arg in src_args]
    ret = UOp(op, src=(self,)+UOp.sink(*usrcs).simplify().src)
    return self if op is not Ops.PERMUTE and ret.shape == self.shape and (op in {Ops.RESHAPE, Ops.EXPAND} or all(o == 0 for o,_ in ret.marg)) else ret

  # *** uop Buffer stuff ***

  unique_num = itertools.count(0)

  @staticmethod
  def device_range_src(device:str|tuple[str, ...]|None) -> tuple[UOp, ...]:
    # BUFFER/ALLOC/COPY carry a DEVICE range when targeting multiple devices
    return (UOp.range(len(device), 0, AxisType.DEVICE),) if isinstance(device, tuple) else ()
  @staticmethod
  def _buffer(size:int, dtype:DType, slot:int, addrspace=AddrSpace.GLOBAL, device=None, buffer:Buffer|MultiBuffer|None=None,
              name:str|None=None) -> UOp:
    return UOp(Ops.BUFFER, src=(shape_to_shape_arg((size,)),)+UOp.device_range_src(device),
               arg=ParamArg(slot, dtype, addrspace=addrspace, device=device, buffer=buffer, name=name))
  @staticmethod
  def new_buffer(device:str|tuple[str, ...], size:int, dtype:DType, num=None, addrspace:AddrSpace=AddrSpace.GLOBAL):
    if dtype in dtypes.weaks: raise RuntimeError(f"cannot create storage for weak dtype {dtype}")
    assert dtype.itemsize > 0, f"not a storage dtype: {dtype}"
    assert isinstance(size, int), f"new_buffer size must be a concrete int, got {size}"
    slot = next(UOp.unique_num) if num is None else num
    from tinybh.runtime.device import Buffer, BufferSpec, MultiBuffer
    opts = BufferSpec(l1=True, nolru=True) if addrspace is AddrSpace.LOCAL else None
    buf = MultiBuffer(device, size * dtype.itemsize, options=opts) if isinstance(device, tuple) else Buffer(device, size * dtype.itemsize, options=opts)
    return UOp._buffer(size, dtype, slot, addrspace=addrspace, device=device, buffer=buf)
  @staticmethod
  def from_buffer(opaque:Buffer|MultiBuffer, dtype:DType, device:str|tuple[str, ...]|None=None):
    if dtype in dtypes.weaks: raise RuntimeError(f"cannot create storage for weak dtype {dtype}")
    assert dtype.itemsize > 0, f"not a storage dtype: {dtype}"
    assert opaque.nbytes % dtype.itemsize == 0, f"{opaque.nbytes} bytes is not divisible by {dtype.itemsize} for {dtype}"
    # Both storage identity and interpretation are part of the UOp key.
    return UOp._buffer(opaque.nbytes // dtype.itemsize, dtype, -id(opaque), device=device or opaque.device, buffer=opaque)
  def empty_like(self, dtype:DTypeLike|None=None, device:str|tuple[str, ...]|None=None) -> UOp:
    device = canonicalize_device(self.device if device is None else device)
    axis = self.axis if isinstance(device, tuple) else None
    return UOp.empty(self.shape, dtype=self.commit_dtype() if dtype is None else dtype, device=device, axis=axis)
  @staticmethod
  def _frompy(x:list|tuple|bytes, dtype:DType) -> UOp:
    if isinstance(x, bytes): ret, data = UOp.new_buffer("HOST", len(x)//dtype.itemsize, dtype), x
    else:
      # bfloat16 and fp8 have no struct format, so pack a float32 buffer and cast
      bdtype = dtypes.float32 if dtype in [dtypes.bfloat16, *dtypes.fp8s] else dtype
      assert bdtype.fmt is not None, f"{bdtype=} has None fmt"
      ret = UOp.new_buffer("HOST", prod(shape:=get_shape(x)), bdtype).reshape(shape)
      data = struct.pack(f"{prod(shape)}{bdtype.fmt}", *[truncate[bdtype](bdtype.const(xi)) for xi in fully_flatten(x)])
    ret.buffer.allocate(memoryview(bytearray(data)))
    if ret.dtype != dtype: ret = ret.cast(dtype)
    return ret
  def clone(self, device=None) -> UOp:
    device = canonicalize_device(device or self.device)
    ret = self.empty_like(device=device)
    src = self if self.device is None or self.device == device else self.copy_to_device(device)
    return ret.after(ret.store(src.cast(ret.dtype)))
  @recursive_property
  def device(self) -> str|tuple[str, ...]|None:
    if self.op is Ops.PARAM: return self.arg.device
    if self.op is Ops.STAGE: return self.src[0].device if self.arg is None else self.arg.device
    if self.op is Ops.AFTER: return self.src[0].device
    if self.op is Ops.MSELECT:
      assert isinstance(self.src[0].device, tuple), f"mselect must be on tuple device, getting {self.src[0].device}"
      return self.src[0].device[self.arg]
    if self.op is Ops.MSTACK: return tuple(x.device for x in self.src)
    if self.op in {Ops.BUFFER, Ops.ALLOC, Ops.EXTERN}: return self.arg.device
    if self.op is Ops.COPY: return self.arg

    if self.op is Ops.CALL and self.body.op is Ops.STORE: return self.src[2].device # a copy pushes from its src
    for x in self.src:
      if x.device is not None: return x.device
    return None
  @property
  def is_virtual(self) -> bool:
    # NOTE: no device means no place to store, weak means no width to store. neither can back a buffer as-is
    return self.device is None or self.dtype in dtypes.weaks
  @recursive_property
  def addrspace(self) -> AddrSpace|None:
    # anything that has dtype void has no memory backing, it lives in the ALU
    if self.dtype is dtypes.void: return AddrSpace.ALU
    if self.op in {Ops.PARAM, Ops.BUFFER, Ops.ALLOC, Ops.EXTERN}: return self.arg.addrspace
    if self.op in {Ops.SPECIAL, Ops.RANGE, Ops.CONST}: return AddrSpace.ALU
    if self.op is Ops.BINARY: return AddrSpace.GLOBAL
    if self.op is Ops.LOAD: return AddrSpace.ALU # LOAD brings things into the ALU
    if self.op in {Ops.INDEX, Ops.CAST, Ops.AFTER, Ops.REDUCE, Ops.MSTACK, Ops.MSELECT, Ops.END, Ops.UNSHARD}:
      return self.src[0].addrspace
    if self.op in GroupOp.Movement: return self.src[0].addrspace
    if self.op is Ops.STACK or self.op in GroupOp.Elementwise:
      ad = [x.addrspace for x in self.src if x.addrspace is not None]
      if not len(ad) or not all_same(ad): return None
      return ad[0]
    return None
  @property
  def buf_uop(self) -> UOp:
    if self.op is Ops.MSELECT: return self.src[0].buf_uop.mselect(self.arg)
    if self.op is Ops.MSTACK: return UOp(Ops.MSTACK, src=tuple(x.buf_uop for x in self.src))
    if self.base.op is Ops.AFTER: return self.base.src[0].buf_uop
    s = self
    while len(s.src) and s.op not in GroupOp.Defines|{Ops.STAGE, Ops.MSTACK}: s = s.src[0]
    return s

  def contiguous_view(self) -> tuple[UOp, int]|None:
    from tinybh.runtime.indexing import pm_mops
    from tinybh.ir.symbolic import symbolic

    rng = UOp.range(self.numel(), 0)
    out = graph_rewrite(self.flatten().index(rng), pm_mops+symbolic, name="contiguous_view_offset")
    if out.op is not Ops.INDEX or len(out.src)-1 != len((b:=out.src[0]).shape): return None
    offset = (sum(i*s for i,s in zip(out.src[1:], strides_for_shape(b.shape))) - rng).ssimplify()
    if not isinstance(offset, int): return None
    if b.op is not Ops.BITCAST: return b, offset
    osz, isz = b.element_size(), b.src[0].element_size()
    if (offset*osz) % isz or (self.numel()*osz) % isz: return b, offset
    return b.src[0].flatten()[offset*osz//isz:(offset+self.numel())*osz//isz].contiguous_view()

  def contiguous_view_offset(self) -> int|None: return None if (view := self.contiguous_view()) is None else view[1]

  def has_buffer_identity(self, after_ok=False):
    """Check if this UOp has a storage identity in the graph, whether or not its buffer is bound."""
    if self.op in {Ops.RESHAPE, Ops.UNSHARD, Ops.MSELECT}: return self.src[0].has_buffer_identity(after_ok)
    if after_ok and self.op == Ops.AFTER: return self.src[0].has_buffer_identity(after_ok)
    return self.op in GroupOp.Defines and self.addrspace is not AddrSpace.ALU

  @property
  def buffer_view(self) -> tuple[UOp, int]:
    if self.op in {Ops.BITCAST, Ops.AFTER}: return self.src[0].buffer_view
    if self is self.base: return self, 0
    if self.op is Ops.SHRINK and self.src[1].op is Ops.CONST: return (v:=self.src[0].buffer_view)[0], v[1] + self.src[1].arg*self.dtype.itemsize
    if (cv := self.contiguous_view()) is None: raise RuntimeError(f"non-contiguous view is not supported for {self.device} buffer")
    return cv[0], cv[1]*cv[0].dtype.itemsize

  @property
  def buffer(self) -> Buffer|MultiBuffer:
    from tinybh.runtime.device import Buffer, MultiBuffer
    # a bare STAGE (same-device materialization) keeps the source's buffer
    if self.op is Ops.STAGE and self.arg is None: return self.src[0].buffer
    if self.op in {Ops.RESHAPE, Ops.UNSHARD, Ops.DETACH, Ops.AFTER, Ops.BITCAST}: return self.src[0].buffer
    # NOTE: the view Buffer returned here is transient (short-lived), it only wraps an offset into the base BUFFER's storage
    if self is not self.base:
      src, offset = self.buffer_view
      if isinstance(buf:=src.buffer, MultiBuffer):
        mbuf = MultiBuffer.__new__(MultiBuffer)
        mbuf.bufs = [x.view(prod(self.max_shape) * self.dtype.itemsize, offset) for x in buf.bufs]
        return mbuf
      return buf.view(prod(self.max_shape) * self.dtype.itemsize, offset)
    if self.op is Ops.MSELECT:
      ret = self.src[0].buffer
      assert isinstance(ret, MultiBuffer)
      return ret.bufs[self.arg]
    if self.op is Ops.MSTACK:
      ret = MultiBuffer.__new__(MultiBuffer)
      ret.bufs = [cast(Buffer, x.buffer) for x in self.src]
      assert all_same([x.nbytes for x in ret.bufs]) and all_same([x.dtype for x in self.src]), "multibuffers mismatch buffers"
      return ret
    assert self.op is Ops.BUFFER and self.arg.buffer is not None, f"must be a realized BUFFER {self}"
    return self.arg.buffer
  @property
  def realized(self) -> Buffer|MultiBuffer|None:
    if self.op is Ops.UNSHARD: return self.src[0].realized
    # only these can be realized
    if self.op not in (Ops.BUFFER, Ops.MSTACK): return None
    # REG scratch buffers (and unbound LOCAL buffers) are never realized
    if self.op is Ops.BUFFER and (self.addrspace is AddrSpace.REG or self.arg.buffer is None): return None
    # an ALLOC (directly or as an MSTACK source) is not realized
    if self.op_in_backward_slice_with_self(Ops.ALLOC): return None
    return self.buffer if self.buffer.is_allocated() else None
  @property
  def is_realized(self) -> bool: return self.base.realized is not None

  # *** uop Variable stuff ***

  @staticmethod
  def variable(name:str, min_val:PyConst, max_val:PyConst, dtype:DType=dtypes.weakint) -> UOp:
    # a Variable is a scalar ALU PARAM with a name and a value range; binding it sets the val payload on the arg
    return UOp(Ops.PARAM, src=(UOp(Ops.STACK),), arg=ParamArg(-1, dtype, name=name, vmin_vmax=(min_val, max_val), addrspace=AddrSpace.ALU))
  @property
  def is_variable(self) -> bool:
    # a Variable is a scalar ALU PARAM (or EXTERN) that carries a value range
    return self.op in {Ops.PARAM, Ops.EXTERN} and self.arg.vmin_vmax is not None and self.arg.addrspace is AddrSpace.ALU and self._shape == ()
  @property
  def is_bound_var(self) -> bool:
    # a bound Variable is a Variable with the val payload set
    return self.is_variable and self.arg.val is not None
  @property
  def expr(self) -> str:
    assert self.op in {Ops.PARAM, Ops.BUFFER, Ops.EXTERN}
    return f"e{self.arg.slot}" if self.op is Ops.EXTERN else (self.arg.name or f"p{self.arg.slot}")
  def bind(self, val:int|UOp):
    # EXTERNs have no runtime state, their values are bound at the call site
    assert self.op is Ops.PARAM and self.is_variable and not self.is_bound_var, f"op is {self.op}, need an unbound Variable"
    uval = UOp.const(val) if isinstance(val, int) else val
    assert uval.op is Ops.CONST, f"bind value must be a CONST, not {uval.op}"
    assert self.vmin <= uval.vmin and uval.vmax <= self.vmax, f"bind {val} not in range [{self.vmin}, {self.vmax}]"
    return self.replace(arg=replace(self.arg, val=uval.val))
  def unbound(self) -> Variable:
    assert self.is_variable, f"op is {self.op}, need Variable"
    return self.replace(arg=replace(self.arg, val=None))
  def unbind(self) -> tuple[Variable, int]:
    assert self.is_bound_var, f"can't unbind {self}"
    return self.unbound(), self.arg.val
  def unbind_all(self) -> tuple[UOp, dict[Variable, int]]:
    bound = {x: x.unbound() for x in self.backward_slice_with_self if x.is_bound_var}
    return self.substitute(bound, walk=True), {v: x.arg.val for x, v in bound.items()}
  def variables(self) -> list[Variable]:
    ret = set()
    for x in self.backward_slice_with_self:
      if x.op in {Ops.PARAM, Ops.EXTERN} and x.addrspace is AddrSpace.ALU:
        ret.add(x.unbound() if x.is_variable else x)
      elif x.op is Ops.RANGE and x.axis_type is AxisType.DEVICE:
        ret.add(UOp.variable("_device_num", 0, x.vmax, dtype=x.dtype))
    return sorted(ret, key=lambda v: (v.arg.name or "", v.arg.slot))

  @staticmethod
  def template(name:str, vmin_vmax:tuple[PyConst, PyConst]|None=None, dtype:DType=dtypes.weakint) -> UOp:
    return UOp(Ops.PARAM, src=(UOp(Ops.STACK),), arg=ParamArg(-1, dtype, vmin_vmax=vmin_vmax, name=name, addrspace=AddrSpace.TEMPLATE))
  @property
  def is_template(self) -> bool: return self.op is Ops.PARAM and self.arg.addrspace is AddrSpace.TEMPLATE
  def specialize(self, **values:PyConst) -> UOp:
    tmpls = [u for u in self.toposort(enter_calls=True) if u.is_template]
    assert {u.arg.name for u in tmpls} == set(values), f"template mismatch: {sorted(values)} vs {sorted({u.arg.name for u in tmpls})}"
    subs: dict[UOp, UOp] = {}
    for u in tmpls:
      v = values[u.arg.name]
      assert not isinstance(v, bool) and (u.arg.vmin_vmax is None or u.arg.vmin_vmax[0] <= v <= u.arg.vmin_vmax[1])
      subs[u] = UOp.const(v if dtypes.is_int(u.dtype) else float(v), u.dtype)
    from tinybh.ir.symbolic import sym_simple, symbolic_simple
    with Context(TRACK_MATCH_STATS=0, SPEC=min(SPEC.value, 1)):
      if not subs: return self
      u = graph_rewrite(self.substitute(subs, enter_calls=True), sym_simple, enter_calls=True)
      return graph_rewrite(u, symbolic_simple, enter_calls=True, name="specialize")

  # *** uop symbolic stuff ***

  def const_factor(self) -> int:
    """largest known int that divides self"""
    # TODO: for negatives it's not the largest
    if self.op is Ops.CONST: return self.val
    if self.op is Ops.ADD: return math.gcd(self.src[0].const_factor(), self.src[1].const_factor())
    if self.op is Ops.MUL: return self.src[0].val if self.src[0].op is Ops.CONST else self.src[1].val if self.src[1].op is Ops.CONST else 1
    return 1
  def divides(self, v:int) -> UOp|None:
    if v==1: return self
    if self.op is Ops.CONST: return self.const_like(self.val//v) if self.val%v == 0 else None
    if self.op is Ops.ADD: return d0+d1 if (d0:=self.src[0].divides(v)) is not None and (d1:=self.src[1].divides(v)) is not None else None
    if self.op is Ops.MUL:
      if (d0:=self.src[0].divides(v)) is not None: return d0 * self.src[1]
      if (d1:=self.src[1].divides(v)) is not None: return self.src[0] * d1
    return None # generic None if we aren't sure
  def pop_const(self, op=Ops.ADD) -> tuple[UOp, PyConst]:  # NOTE: assume Invalid ALU is resolved
    return (self.src[0], self.src[1].val) if self.op is op and self.src[1].op is Ops.CONST else (self, identity_element(op, self.dtype))
  @staticmethod
  def gcd(*uops: UOp) -> UOp:
    # Strip explicit coefficients so symbolic factors stay recognizable by divide_exact.
    terms, factors = zip(*[u.pop_const(Ops.MUL) for u in uops])
    count = functools.reduce(operator.and_, [collections.Counter(term.split_uop(Ops.MUL)) for term in terms])
    if not count: factors = tuple(u.const_factor() for u in uops)
    return math.prod(count.elements(), start=uops[0].const_like(math.gcd(*factors)))
  def divide_exact(self, v:UOp) -> UOp|None:
    if self is v: return self.const_like(1)
    if v.op is Ops.CONST: return self.divides(v.val)
    if self.op is Ops.ADD: return None if (s0:=self.src[0].divide_exact(v)) is None or (s1:=self.src[1].divide_exact(v)) is None else s0+s1
    if self.op is Ops.MUL:
      (fac, const), (div_fac, div_const) = self.pop_const(Ops.MUL), v.pop_const(Ops.MUL)
      new_count = collections.Counter(fac.split_uop(Ops.MUL))
      new_count.subtract(div_fac.split_uop(Ops.MUL))
      if const%div_const==0 and all(v>=0 for v in new_count.values()): return math.prod(new_count.elements(), start=self.const_like(const//div_const))
    return None # generic None if we aren't sure
  @property
  def vmin(self) -> PyConst: return self._min_max[0]
  @property
  def vmax(self) -> PyConst: return self._min_max[1]
  @functools.cached_property
  def _min_max(self) -> tuple[PyConst, PyConst]:
    if self.op in GroupOp.Binary and not dtypes.is_float(self.dtype):
      # operands are read at the dtype the op computes at (a comparison: their promotion), a weak const included
      dt = promo_dtype(self.src) if self.op in GroupOp.Comparison else self.dtype
      (s0_vmin, s0_vmax), (s1_vmin, s1_vmax) = rounded(dt, *self.src[0]._min_max), rounded(dt, *self.src[1]._min_max)
      if self.op in (Ops.ADD, Ops.OR) and self.dtype == dtypes.bool: return s0_vmin or s1_vmin, s0_vmax or s1_vmax
      if self.op is Ops.ADD: return wrapped(self.dtype, s0_vmin+s1_vmin, s0_vmax+s1_vmax)
      if self.op is Ops.SUB: return wrapped(self.dtype, s0_vmin-s1_vmax, s0_vmax-s1_vmin)
      if self.op is Ops.AND and dtypes.is_int(self.dtype) and s1_vmin == s1_vmax and (s0_vmin >= 0 or s1_vmax >= 0):
        return 0, s1_vmax if s0_vmin < 0 else min(s0_vmax, int(s1_vmax) & ((1 << int(s0_vmax).bit_length()) - 1))
      if self.op is Ops.MUL: return wrapped(self.dtype, min(vals:=(s0_vmin*s1_vmin, s0_vmin*s1_vmax, s0_vmax*s1_vmin, s0_vmax*s1_vmax)), max(vals))
      # SHL/SHR on consts only
      if self.op is Ops.SHL and s1_vmin == s1_vmax and all_int(t:=(s0_vmin, s0_vmax, s1_vmin)): return wrapped(self.dtype, t[0] << t[2], t[1] << t[2])
      if self.op is Ops.SHR and s1_vmin == s1_vmax and all_int(t:=(s0_vmin, s0_vmax, s1_vmin)): return t[0] >> t[2], t[1] >> t[2]
      if self.op is Ops.TRUNCMOD:
        if (c:=s1_vmin) == s1_vmax > 0:
          return (0 if s0_vmin > 0 else s0_vmin if 0 >= s0_vmin > -c else -(s1_vmax-1), 0 if s0_vmax < 0 else s0_vmax if 0 <= s0_vmax < c else c-1)
        if s1_vmin > 0: return (0, s1_vmax-1) if s0_vmin >= 0 else (-(s1_vmax-1), 0) if s0_vmax <= 0 else (-(s1_vmax-1), s1_vmax-1)
        if s1_vmax < 0: return (0, -s1_vmin-1) if s0_vmin >= 0 else (-(-s1_vmin-1), 0) if s0_vmax <= 0 else (-(-s1_vmin-1), -s1_vmin-1)
      if self.op is Ops.TRUNCDIV:
        assert isinstance(s0_vmin, int) and isinstance(s0_vmax, int) and isinstance(s1_vmin, int) and isinstance(s1_vmax, int)
        if s1_vmin*s1_vmax>0:
          return min(vals:=(cdiv(s0_vmin, s1_vmin), cdiv(s0_vmin, s1_vmax), cdiv(s0_vmax, s1_vmin), cdiv(s0_vmax, s1_vmax))), max(vals)
      if self.op is Ops.DIV:
        assert isinstance(s0_vmin, int) and isinstance(s0_vmax, int) and isinstance(s1_vmin, int) and isinstance(s1_vmax, int)
        if s0_vmin > s0_vmax: return 0, 0  # numerator range is empty (e.g. RANGE with end=0)
        if s1_vmin*s1_vmax>0: return min(vals:=(s0_vmin//s1_vmin, s0_vmin//s1_vmax, s0_vmax//s1_vmin, s0_vmax//s1_vmax)), max(vals)
      if self.op is Ops.MOD:
        assert isinstance(s0_vmin, int) and isinstance(s0_vmax, int) and isinstance(s1_vmin, int) and isinstance(s1_vmax, int)
        if s0_vmin > s0_vmax: return 0, 0  # numerator range is empty (e.g. RANGE with end=0)
        if (c:=s1_vmin) == s1_vmax > 0: return (s0_vmin%c, s0_vmax%c) if s0_vmin//c == s0_vmax//c else (0, c-1)
        if (c:=s1_vmin) == s1_vmax < 0: return (s0_vmin%c, s0_vmax%c) if s0_vmin//c == s0_vmax//c else (c+1, 0)
        if s1_vmin > 0: return (0, s1_vmax-1)
        if s1_vmax < 0: return (s1_vmin+1, 0)
      if self.op is Ops.XOR and s1_vmin == s1_vmax == -1 and isinstance(s0_vmin, int) and isinstance(s0_vmax, int):
        return wrapped(self.dtype, ~int(s0_vmax), ~int(s0_vmin))
      if self.op in (Ops.OR, Ops.XOR) and dtypes.is_int(self.dtype) and s0_vmin >= 0 and s1_vmin >= 0:
        return 0, (1 << int(max(s0_vmax, s1_vmax)).bit_length()) - 1
      if self.op is Ops.MAX: return max(s0_vmin, s1_vmin), max(s0_vmax, s1_vmax)
      # bounds never prove a float compare true since nan compares false
      if self.op is Ops.CMPLT: return (s0_vmax<s1_vmin and not dtypes.is_float(dt), s0_vmin<s1_vmax)
      if self.op is Ops.CMPEQ:
        return (s0_vmin == s0_vmax == s1_vmin == s1_vmax and not dtypes.is_float(dt), not ((s0_vmax < s1_vmin) or (s1_vmax < s0_vmin)))
      if self.op is Ops.AND and self.dtype == dtypes.bool: return s0_vmin and s1_vmin, s0_vmax and s1_vmax
    if self.op is Ops.WHERE:
      # int (a<b).where(a,b) is min(a,b)
      if dtypes.is_int(self.dtype) and self.src[0].op is Ops.CMPLT and self.src[0].src == self.src[1:]:
        return min(self.src[1].vmin, self.src[2].vmin), min(self.src[1].vmax, self.src[2].vmax)
      return rounded(self.dtype, min(self.src[1].vmin, self.src[2].vmin), max(self.src[1].vmax, self.src[2].vmax))
    if self.op in GroupOp.Defines and self.arg.vmin_vmax is not None: return self.arg.vmin_vmax
    if self.op in (Ops.RANGE, Ops.SPECIAL) and self.dtype is not dtypes.void: return 0, (self.src[0]-1).vmax
    if self.op is Ops.STACK: return min(x.vmin for x in self.src), max(x.vmax for x in self.src)
    # an ungated load from a constant table with every coordinate valid is one of its values
    if self.op is Ops.LOAD and len(self.src) == 1 and (i:=self.src[0]).op is Ops.INDEX and (b:=i.buf_uop).op is Ops.BINARY and \
       all(c.get_valid() is UOp.const(True) for c in i.src[1:]):
      return min(e:=memoryview(b.arg).cast(unwrap(self.dtype.fmt)).tolist()), max(e)
    # a NAN is outside every interval
    if self.op is Ops.CONST and self.val is not Invalid and not (isinstance(self.val, float) and math.isnan(self.val)): return self.val, self.val
    # PAD adds zeros, as does a read with a masked coordinate
    if self.op is Ops.PAD or (self.op is Ops.INDEX and not all(c.get_valid() is UOp.const(True) for c in self.src[1:])):
      return min(self.src[0].vmin, 0), max(self.src[0].vmax, 0)
    if self.op in GroupOp.Movement|{Ops.INDEX, Ops.STAGE, Ops.AFTER, Ops.DETACH, Ops.COPY}: return self.src[0]._min_max
    if self.op is Ops.CAST and dtypes.is_float(self.dtype): return rounded(self.dtype, *self.src[0]._min_max)
    if self.op is Ops.CAST and dtypes.is_int(self.dtype):
      smin, smax = (math.trunc(v) if math.isfinite(v) else v for v in self.src[0]._min_max)
      if self.dtype.min <= smin and smax <= self.dtype.max: return smin, smax
      # a float past a signed dtype is undefined
      if dtypes.is_float(self.src[0].dtype) and not dtypes.is_unsigned(self.dtype) and smin <= self.dtype.max and self.dtype.min <= smax:
        return max(self.dtype.min, smin), min(smax, self.dtype.max)
    return self.dtype.min, self.dtype.max

  @functools.cached_property
  def _sym_fxn(self):
    from tinybh.ir.render import _render_with_splits, renderer_infer
    sself = self.simplify()
    varnames = tuple(dedup(x.expr for x in sself.toposort() if x.op in {Ops.PARAM, Ops.EXTERN} and x.arg.addrspace == AddrSpace.ALU))
    # TODO: sanitize varnames, or don't use naked eval while staying fast
    ret = _render_with_splits(list(sself.toposort()), renderer_infer, {sself})
    lines = [f"  {k}={v}" for k,v in ret.items() if k != "ast"] + [f"  return {ret['ast']}"]
    ns: dict[str, Any] = {"max": max, "truncdiv": cdiv, "truncmod": cmod, "div": floordiv, "mod": floormod, "bitcast": bitcast, "dtypes": dtypes}
    exec(f"def _f({','.join(varnames)}):\n"+'\n'.join(lines), ns)  # pylint: disable=exec-used
    return ns["_f"], varnames

  def sym_infer(self, var_vals:dict[str, int]):
    fxn, varnames = self._sym_fxn
    return fxn(**{k:v for k,v in var_vals.items() if k in varnames})

  def render(self, simplify=True, pm:PatternMatcher|None=None) -> str:
    ctx: dict[UOp, str] = {}
    from tinybh.ir.render import renderer
    pm = renderer if pm is None else pm
    for u in (s:=self.simplify() if simplify else self).toposort():
      ctx[u] = pm.rewrite(u, ctx=ctx)
    return ctx[s]

  def render_uir(self) -> str:
    from tinybh.ir.uir import render_uir
    return render_uir(self)

  # *** uop high level syntactic sugar ***

  @staticmethod
  def alloc(shape:tuple[sint, ...], dtype:DType, slot:int|None=None, addrspace=AddrSpace.GLOBAL, device=None, axis:int|None=None,
            bind_on_realize:bool=False, name:str|None=None):
    ret = UOp(Ops.ALLOC, src=(shape_to_shape_arg((ssimplify(prod(_sshape(shape))),)),)+UOp.device_range_src(device),
              arg=ParamArg(next(UOp.unique_num) if slot is None else slot, strong_dtype(dtype),
                           addrspace=addrspace, device=device, bind_on_realize=bind_on_realize, name=name))
    return ret.reshape(()) if not shape else ret.view_as(shape, axis)
  def as_extern(self, slot:int) -> UOp: return self.replace(op=Ops.EXTERN, arg=replace(self.arg, slot=slot, buffer=None, name=None, val=None))

  @staticmethod
  def placeholder(shape:tuple[int, ...], dtype:DType, slot:int|None=None, addrspace=AddrSpace.GLOBAL, name:str|None=None):
    dtype = strong_dtype(dtype)  # storage is never weak: a placeholder commits the width of what's put in it
    if slot is None: slot = next(UOp.unique_num)
    if addrspace is AddrSpace.GLOBAL:
      ret = UOp.param(slot, dtype, prod(shape), name=name)
    else:
      assert addrspace in (AddrSpace.LOCAL, AddrSpace.REG)
      ret = UOp._buffer(prod(shape), dtype, slot, addrspace=addrspace, name=name)
    if len(shape) > 1: ret = ret.reshape(shape)
    return ret
  def placeholder_like(self, slot:int):
    assert all_int(self.shape), "no placeholder-like on symbolic shape"
    return UOp.placeholder(self.max_shard_shape, self.dtype, slot)

  # set is store+end+after
  def set(self:UOp, val:UOp|ConstType, end:UOp|tuple[UOp, ...]|list[UOp]=()) -> UOp:
    return self.src[0].after(self.store(val).end(*argfix(end)))

  @staticmethod
  def param(slot:int, dtype:DType, shape:tuple[sint, ...]|sint|None=None, device=None, vmin_vmax:tuple[PyConst, PyConst]|None=None,
            name=None, addrspace=AddrSpace.GLOBAL):
    """create a PARAM: a single sint or 1-d shape gives a flat param of that size, a None shape gives a scalar param.
    src[0] stores the concrete max size for runtime-variable shapes, or the exact symbolic size expression for template shapes:
    a multi-dim shape is a RESHAPE on top of the flat param, a runtime-variable shape is a max-size param shrunk to the real shape"""
    if dtype in dtypes.weaks: raise RuntimeError(f"cannot create param for weak dtype {dtype}")
    shape = (shape,) if isinstance(shape, (int, UOp)) else shape or ()
    ret = UOp(Ops.PARAM, src=(shape_to_shape_arg((ssimplify(prod(_sshape(shape))),) if shape else ()),),
              arg=ParamArg(slot, dtype, vmin_vmax, name, addrspace, device))
    return ret.view_as(shape)
  def param_like(self, slot:int, name:str|None=None):
    # Scalar arguments bind by slot; names and values stay at the call site, not in schedule cache keys.
    if self.op in {Ops.PARAM, Ops.EXTERN} and self.addrspace is AddrSpace.ALU:
      return self.replace(op=Ops.PARAM, arg=replace(self.arg, slot=slot, name=name, val=None))
    space = self.addrspace if self.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) else AddrSpace.GLOBAL
    # multi-device values become a per-shard sized param wrapped in UNSHARD: the sharding lives in the graph, not the arg
    if isinstance(self.device, tuple) and self.axis is not None:
      return UOp.param(slot, self.dtype, prod(to_max_shape(self.shard_shape)), self.device, name=name, addrspace=space).view_as(self.shard_shape, self.axis)
    return UOp.param(slot, self.dtype, self._shape, self.device, name=name, addrspace=space)
  def view_as(self:UOp, shape:tuple[sint, ...], axis:int|None=None) -> UOp:
    """view flat storage as the given (possibly symbolic) shape, optionally sharded on axis, the UNSHARD gives back the multiplied shape"""
    storage_shape = _sshape(shape := tuple(ssimplify(s) for s in shape))
    ret = self.reshape(storage_shape) if shape else self
    if tuple(storage_shape) != tuple(shape): ret = ret.shrink_to(shape)
    return ret if axis is None else ret.unshard(axis)

  @staticmethod
  def native(code:Any, src:UOp|None=None, shape:tuple[sint, ...]|None=None, dtype:DType|None=None, fmt:bool=False) -> UOp:
    if shape is not None or dtype is not None:
      assert src is None, f"native either receives src or {dtype=} and {shape=}"
      src = UOp.param(-1, dtype or dtypes.void, shape or ())
    return UOp(Ops.NATIVE, src=(src,) if src is not None else (), arg=NativeInfo(code, fmt))

  def call(self, *srcs:UOp, grad_fxn:Callable|None=None, precompile:bool=False, inline:bool=False) -> UOp:
    """call a body with the given args: a plain CallInfo CALL. all inputs must be ready (buffers/params), this never
    creates ALLOCs: use call_with_outputs for calls that produce values"""
    assert self.op in OPAQUE_CALL_BODIES, f"cannot call a {self.op} body, use call_with_outputs for value-producing bodies"
    # calls are launched per device, so an open DEVICE range is allowed to cross the call boundary
    assert all(r.axis_type is AxisType.DEVICE for r in self.ranges), \
      f"ranges {self.ranges} are leaking out of the call in {self.render_uir()}"
    return UOp(Ops.CALL, src=(self,)+srcs, arg=CallInfo(grad_fxn, precompile, inline))
  def lift_args(self, free:list[UOp]) -> UOp:
    """the CALL's body reads these from the enclosing scope: each becomes a PARAM at a new slot and its value an arg after the others.
    the value of a DEVICE range is the device number, bound per device at launch"""
    free = dedup(free)
    args = [UOp.variable("_device_num", 0, u.vmax, u.dtype) if u.op is Ops.RANGE else u for u in free]
    params = {u:a.param_like(len(self.src)-1+i) for i,(u,a) in enumerate(zip(free, args))}
    return self.replace(src=(self.body.substitute(params, walk=True), *self.src[1:], *args))

  @staticmethod
  def call_with_outputs(values:tuple[UOp, ...], *srcs:UOp, grad_fxn:Callable|None=None,
                        precompile:bool=False, output_pos:tuple[int, ...]|None=None) -> tuple[UOp, ...]:
    default_dev = next((x.device for x in itertools.chain(values, srcs) if x.device is not None), None)
    pos = tuple(range(len(srcs), len(srcs)+len(values))) if output_pos is None else output_pos
    assert len(pos) == len(values) and len(set(pos)) == len(pos), "output_pos must be one distinct position per output"
    assert all(a < b for a, b in zip(pos, pos[1:])), f"output_pos {output_pos} must be strictly ascending"
    assert all(0 <= p < len(srcs)+len(values) for p in pos), f"output_pos {output_pos} must be within the arg list"
    it = iter(srcs)
    param_map: list[UOp|None] = [None if i in pos else next(it) for i in range(len(srcs) + len(values))]
    if default_dev is None: precompile = False
    def mint(o:UOp, p:int) -> tuple[UOp, UOp]:
      dev = o.device if o.device is not None else default_dev
      axis = o.axis if isinstance(o.device, tuple) else None
      buf = UOp.alloc(o.shard_shape, o.dtype, device=dev, axis=axis)
      shp = tuple(graph_rewrite(s, pm_resolve_params, param_map, walk=True) if isinstance(s, UOp) else s for s in o.shard_shape)
      return UOp.alloc(shp, o.dtype, slot=buf.buf_uop.arg.slot, device=dev, axis=axis), buf.param_like(p)
    outputs = tuple(mint(o, p) for o, p in zip(values, pos))
    rets = tuple(r for r, _ in outputs)
    body = UOp.sink(*[p.store(v) for v, (_, p) in zip(values, outputs)])
    out = iter(rets)
    args = [next(out) if x is None else x.contiguous() if precompile else x for x in param_map]
    call = body.call(*args, grad_fxn=grad_fxn, precompile=precompile)
    return tuple(r.after(call) for r in rets)

  def call_with_output(self, *srcs:UOp, **kwargs) -> UOp: return UOp.call_with_outputs((self,), *srcs, **kwargs)[0]
  def custom_kernel(*srcs:UOp, fxn:Callable, grad_fxn:Callable|None=None) -> list[UOp]:
    placeholders = [s.replace(arg=replace(s.arg, slot=i, val=None)) if s.is_variable else UOp.placeholder_like(s, slot=i)
                    for i,s in enumerate(srcs)]
    kernel = fxn(*placeholders).call(*srcs, grad_fxn=grad_fxn)
    return [s.after(kernel) for s in srcs]

  @functools.cached_property
  def kernel_params(self) -> tuple[UOp, ...]: return self.arg.params

  def scalar_arg(self, p:UOp) -> UOp:
    if p.arg.slot+1 >= len(self.src): raise RuntimeError(f"scalar param {p.expr} at slot {p.arg.slot} has no arg, the call passes {len(self.src)-1}")
    return UOp.const(a.arg.val, p.dtype) if (a:=self.src[1+p.arg.slot]).is_bound_var else a

  def bind_symbols(self, x):
    if not isinstance(x, UOp): return x
    return x.substitute({p:self.scalar_arg(p).ccast(p.dtype) for p in x.variables() if p.op is Ops.PARAM and p.arg.slot >= 0}, walk=True).ssimplify()

  @property
  def src_without_body(self) -> tuple[UOp, ...]: return self.src[1:] if self.op is Ops.CALL else self.src

@dataclass(frozen=True)
class KernelInfo:
  name: str = "test"
  estimates: Estimates|None = None
  lines: tuple[str, ...] = ()   # where each STORE was written, in their order, for error messages
  @property
  def function_name(self): return to_function_name(self.name)

@dataclass(frozen=True)
class ProgramInfo:
  params: tuple[UOp, ...] = ()
  globals: tuple[int, ...] = ()
  outs: tuple[int, ...] = ()
  ins: tuple[int, ...] = ()
  @staticmethod
  def from_sink(sink:UOp) -> ProgramInfo:
    _params: list[UOp] = []
    _globals: list[int] = []
    outs: list[int] = []
    ins: list[int] = []
    for u in sink.toposort():
      if u.op is Ops.PARAM: _params.append(u)
      if u.op is Ops.PARAM and u.addrspace != AddrSpace.ALU: _globals.append(u.arg.slot)
      if u.op in (Ops.STORE, Ops.LOAD) and (buf:=u.src[0].buf_uop).op is Ops.PARAM: (outs if u.op is Ops.STORE else ins).append(buf.arg.slot)
      # a callee is opaque, its buffer args count as written
      if u.op is Ops.CALL: outs += [s.buf_uop.arg.slot for s in u.src[1:] if s.addrspace not in (None, AddrSpace.ALU) and s.buf_uop.op is Ops.PARAM]
    if not outs and not ins: outs = ins = _globals # if neither is inferred, default to all buffers
    return ProgramInfo(tuple(sorted(_params, key=lambda p: p.arg.slot)), tuple(sorted(dedup(_globals))), tuple(sorted(dedup(outs))),
                       tuple(sorted(dedup(ins))))

# the body of a CALL is always one of these: programs (SINK/PROGRAM/LINEAR), bulk stores, and function references
OPAQUE_CALL_BODIES = {Ops.SINK, Ops.PROGRAM, Ops.LINEAR, Ops.STORE, Ops.NATIVE}

# the arg of NATIVE: native code or a function symbol
@dataclass(frozen=True)
class NativeInfo:
  # renderer specific
  code: Any
  fmt: bool = False

@dataclass(frozen=True)
class CallInfo:
  grad_fxn: Callable|None = None
  precompile: bool = False
  inline: bool = False
  def __reduce__(self): return (CallInfo, (None, self.precompile, self.inline))
  def __repr__(self): return f"CallInfo({_fxn_key(self.grad_fxn)}, {self.precompile}, {self.inline})"

def _fxn_key(f:Callable|None) -> str|None:
  if f is None: return None
  if isinstance(f, functools.partial): return f"{_fxn_key(f.func)}{f.args!r}{sorted(f.keywords.items())!r}"
  if "<" not in (qn:=getattr(f, "__qualname__", "<")): return f"{f.__module__}.{qn}"
  return str(id(f))

# ******** ops in python ********

def safe_exp2(x):
  try: return 2 ** x
  except OverflowError: return math.inf

python_alu: dict[Ops, Callable] = {
  Ops.LOG2: lambda x: math.log2(x) if x > 0 else -math.inf if x == 0 else math.nan, Ops.EXP2: safe_exp2,
  Ops.SQRT: lambda x: math.sqrt(x) if x >= 0 else math.nan, Ops.RECIP: lambda x: 1/x if x != 0 else math.copysign(math.inf, x),
  Ops.SIN: lambda x: math.sin(x) if not math.isinf(x) else math.nan,
  Ops.TRUNC: lambda x: math.modf(x)[1] if isinstance(x, float) else x,
  Ops.NEG: operator.neg, Ops.ADD: operator.add, Ops.SUB: operator.sub, Ops.MUL: operator.mul, Ops.CMPNE: operator.ne, Ops.CMPLT: operator.lt,
  Ops.XOR: operator.xor, Ops.OR: operator.or_, Ops.AND: operator.and_, Ops.SHR: operator.rshift, Ops.SHL: operator.lshift, Ops.MAX: max,
  Ops.TRUNCMOD: cmod, Ops.TRUNCDIV: cdiv, Ops.DIV: floordiv, Ops.MOD: floormod,
  Ops.MULACC: lambda x,y,z: (x*y)+z, Ops.WHERE: lambda x,y,z: y if x else z, Ops.CMPEQ: operator.eq}

def exec_alu(op:Ops, dtype:DType, operands):
  if any(isinstance(x, tuple) for x in operands):
    count = max(len(x) for x in operands if isinstance(x, tuple))
    return tuple([exec_alu(op, dtype, [x[i] if isinstance(x, tuple) else x for x in operands]) for i in range(count)])
  if op in GroupOp.Binary and Invalid in operands: return Invalid
  alu = python_alu[op](*operands)
  return alu if alu is Invalid or (truncate_fxn:=truncate.get(dtype)) is None else truncate_fxn(alu)

def sint_to_uop(x:sint, dtype=dtypes.weakint) -> UOp: return UOp.const(x, dtype)

_substitute = PatternMatcher([(UPat(tuple(Ops), name="x"), lambda ctx,x: ctx.get(x,None))])
pm_resolve_params = PatternMatcher([(UPat(Ops.PARAM, name="p"), lambda ctx,p: ctx[p.arg.slot] if p.arg.slot >= 0 else None)])
pm_flatten_linear = PatternMatcher([
  (UPat(Ops.LINEAR, custom_early_reject={Ops.LINEAR}, name="lin"),
   lambda lin: lin.replace(src=tuple(flatten(c.src if c.op is Ops.LINEAR else (c,) for c in lin.src)))),
])
pm_drop_after = PatternMatcher([(UPat(Ops.AFTER, name="a"), lambda a: a.src[0])])

def gate_kernel_sink(x:UOp) -> bool:
  if x.op is Ops.LINEAR: return False
  if x.op is Ops.SINK and isinstance(x.arg, KernelInfo): return False
  return True

sint = int|UOp
Variable = UOp
ConstLike = ConstType|Variable|tuple[ConstType, ...]
