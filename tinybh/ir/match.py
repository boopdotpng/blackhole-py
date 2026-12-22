"""Pattern matching, direct Python UPat compilation, graph_rewrite, and VIZ rewrite tracing."""
from __future__ import annotations
import atexit, collections, contextlib, functools, inspect, itertools, os, pathlib, pickle, sys, time
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Iterator, Sequence, cast
from tinybh.dtype import ConstType, DType, dtypes
from tinybh.helpers import Context, ContextVar, VIZ, all_same, flatten, get_stacktrace, getenv, printable, temp, unwrap
from tinybh.ir import GroupOp, Ops
from tinybh.mixin import Mixin

# NOTE: UOp and NativeInfo are imported lazily or injected from ops.py to avoid circular imports at module load time.

def get_location() -> tuple[str, int]:
  frm = sys._getframe(1)
  while frm.f_back is not None and not frm.f_back.f_code.co_filename.startswith("<frozen"):
    fn = frm.f_code.co_filename.replace("\\", "/")
    if not (fn.endswith("/ops.py") or fn.endswith("/match.py") or fn.endswith("/mixin.py")): break
    frm = frm.f_back
  return frm.f_code.co_filename, frm.f_lineno

class UPat(Mixin):
  __slots__ = ("op", "match_dtype", "arg", "name", "src", "is_any", "_in_src", "custom_early_reject", "strict_length", "required_len",
               "location", "early_reject")
  def __init__(self, op:Ops|tuple[Ops, ...]|set[Ops]|None=None, dtype:DType|tuple[DType, ...]|set[DType]|None=None,
               src:tuple[UPat, ...]|list[UPat]|UPat|None=None, arg:Any=None,
               name:str|None=None, allow_any_len:bool=False, custom_early_reject:set[Ops]|None=None, location=None, is_any:bool=False):
    assert op is None or isinstance(op, (Ops, tuple, set)), f"op must be Ops or tuple of Ops, not {op!r}"
    self.op: tuple[Ops, ...]|None = (op,) if isinstance(op, Ops) else (tuple(op) if isinstance(op, set) else op)
    self.match_dtype: tuple[DType, ...]|None = (dtype,) if isinstance(dtype, DType) else (tuple(dtype) if isinstance(dtype, set) else dtype)
    self.arg = dtypes.weakfloat.const(arg) if type(arg) is float else arg
    self.name, self._in_src, self.custom_early_reject = name, src, custom_early_reject
    self.src: Any = None
    self.is_any = is_any
    assert self.name != "ctx", "UPat can't be named ctx"
    assert dtype is None or isinstance(dtype, DType) or all(isinstance(x, DType) for x in dtype), f"invalid dtype {dtype}"

    if isinstance(src, list): self.src = list(itertools.permutations(src)) if not all_same(src) else [tuple(src)]
    elif isinstance(src, tuple): self.src = [src]
    elif isinstance(src, UPat): self.src = [itertools.repeat(src)]

    self.strict_length = not (is_any or allow_any_len or isinstance(src, UPat) or src is None)
    self.required_len: int = 0 if is_any or isinstance(src, UPat) or src is None else len(src)
    self.location = location or get_location()

    if custom_early_reject is not None: self.early_reject = custom_early_reject
    else:
      upat_match = [src] if isinstance(src, UPat) else ([] if src is None else self.src[0])
      self.early_reject = {pp.op[0] for pp in upat_match if pp.op is not None and len(pp.op) == 1}

  @property
  def dtype(self) -> DType: return self.match_dtype[0] if self.match_dtype else dtypes.void
  def named(self, name:str):
    return UPat(self.op, self.match_dtype, self._in_src, self.arg, name, not self.strict_length, self.custom_early_reject, is_any=self.is_any)

  @staticmethod
  def any(*src): return UPat(src=src, is_any=True)
  def or_casted(self, name:str|None=None): return UPat.any(self if name is None else self.named(name), UPat(Ops.CAST, name=name, src=(self,)))
  def or_bitcasted(self, name:str|None=None): return UPat.any(self if name is None else self.named(name), UPat(Ops.BITCAST, name=name, src=(self,)))
  def or_after(self, name:str|None=None):
    return UPat.any(self if name is None else self.named(name), UPat(Ops.AFTER, name=name, src=(self,), allow_any_len=True))
  @staticmethod
  @functools.cache
  def var(name:str|None=None, dtype:DType|tuple[DType, ...]|None=None): return UPat(dtype=dtype, name=name)
  @staticmethod
  @functools.cache
  def cvar(name:str|None=None, dtype:DType|tuple[DType, ...]|None=None, arg=None): return UPat(Ops.CONST, dtype, name=name, arg=arg)
  @staticmethod
  def const(b:ConstType, dtype:DType|tuple[DType, ...]|None=None): return UPat(Ops.CONST, dtype=dtype, arg=b)
  @staticmethod
  def native(code:Any, **kwargs):
    from tinybh.ir.ops import NativeInfo
    return UPat(Ops.NATIVE, arg=NativeInfo(code), **kwargs)

  def f(self, op, **kwargs): return UPat(op, src=(self,), **kwargs)
  def sink(*srcs:UPat|None, **kwargs):  # pylint: disable=no-self-argument
    return UPat(Ops.SINK, src=tuple([x for x in srcs if x is not None]) or None, **kwargs)
  def index(self, *srcs:UPat|None, **kwargs):
    return UPat(Ops.INDEX, src=(self,)+tuple(x for x in srcs if x is not None), **kwargs)
  def cast(self, dtype=None, **kwargs):
    if dtype is not None and self.match_dtype == (dtype,): return self
    return UPat(Ops.CAST, dtype, (self,), **kwargs)
  def bitcast(self, dtype=None): return UPat(Ops.BITCAST, dtype, (self,))
  def stage(self, *src:UPat, **kwargs): return UPat(Ops.STAGE, src=(self,)+src, **kwargs)
  def load(self, *src:UPat, **kwargs): return UPat(Ops.LOAD, src=(self,)+src, **kwargs)
  def store(self, *src:UPat, **kwargs): return UPat(Ops.STORE, src=(self,)+src, **kwargs)
  def reduce(self, *src:UPat, arg=None, **kwargs):
    return UPat(Ops.REDUCE, self.match_dtype, src=(self,)+src, arg=(arg, 0) if isinstance(arg, Ops) else arg, **kwargs)
  def broadcast(self, **kwargs): return UPat(Ops.STACK, self.match_dtype, src=self, **kwargs)
  def after(self, *src:UPat, **kwargs): return UPat(Ops.AFTER, self.match_dtype, (self,)+src, **kwargs)
  def call(self, *src:UPat, **kwargs): return UPat(Ops.CALL, src=(self,)+src, **kwargs)
  def end(self, *src:UPat, **kwargs): return UPat(Ops.END, src=(self,)+src, **kwargs)
  def backedge(self, loop:UPat, cond:UPat, **kwargs): return UPat(Ops.BACKEDGE, src=(self, loop, cond), **kwargs)

  def _broadcasted(self, y, reverse=False) -> tuple[UPat, UPat]:
    y = self.ufix(y)
    return (y, self) if reverse else (self, y)
  def ufix(self, x): return UPat.cvar(arg=x) if not isinstance(x, UPat) else x
  def __floordiv__(self, x): return self._binop(Ops.DIV, x, False)
  def __rfloordiv__(self, x): return self._binop(Ops.DIV, x, True)
  def mod(self, x, reverse=False): return self._binop(Ops.MOD, x, reverse)
  def alu(self, op:Ops, *src:UPat):
    asrc = (self,)+src
    return UPat(op, dtypes.bool if op in GroupOp.Comparison else asrc[-1].match_dtype, list(asrc) if op in GroupOp.Commutative else asrc)

  def match(self:UPat, uop, store:dict[str, Any]) -> list[dict[str, Any]]:
    if (self.op is not None and uop.op not in self.op) or \
       (self.name is not None and store.setdefault(self.name, uop) is not uop) or \
       (self.match_dtype is not None and uop.dtype not in self.match_dtype) or \
       (self.arg is not None and self.arg != uop.arg) or \
       (len(uop.src) < self.required_len) or \
       (self.strict_length and len(uop.src) != self.required_len): return []
    if self.is_any: return flatten([x.match(uop, store.copy()) for x in self.src[0]])
    if self.src is None: return [store]
    res: list[dict[str, Any]] = []
    for vp in self.src:
      stores, new_stores = [store.copy()], []
      for uu, vv in zip(uop.src, vp):
        for s in stores: new_stores.extend(vv.match(uu, s))
        stores, new_stores = new_stores, []
      res.extend(stores)
    return res

# **** Direct Python UPat compiler (zero UOp/graph_rewrite overhead) ****

def _upat_interpret(p:UPat, fxn:Callable) -> Callable:
  if 'ctx' in inspect.signature(fxn).parameters:
    def universal_match(uop, ctx):
      for match in p.match(uop, {}):
        if (ret:=fxn(ctx=ctx, **match)) is not None: return ret
      return None
  else:
    def universal_match(uop, _):
      for match in p.match(uop, {}):
        if (ret:=fxn(**match)) is not None: return ret
      return None
  return universal_match

class _Fallback(Exception): pass

def _compile_upat(pat:UPat, fxn:Callable) -> Callable:
  """Compile a UPat directly into a specialized Python matcher without building intermediate UOps."""
  has_ctx = 'ctx' in inspect.signature(fxn).parameters
  env: dict[str, Any] = {"_fxn": fxn}
  def lit(val:Any) -> str:
    k = f"a{len(env)}"
    env[k] = val
    return k

  def node_checks(p:UPat, expr:str, binds:dict[str, str], check_op:bool=True) -> list[str]:
    conds: list[str] = []
    if check_op and p.op is not None:
      conds.append(f"{expr}.op is {lit(p.op[0])}" if len(p.op) == 1 else f"{expr}.op in {lit(frozenset(p.op))}")
    if p.arg is not None:
      conds.append(f"{expr}.arg == {int(p.arg)}" if isinstance(p.arg, int) else f"{expr}.arg == {lit(p.arg)}")
    if p.strict_length or p.required_len > 0:
      conds.append(f"len({expr}.src) {'==' if p.strict_length else '>='} {p.required_len}")
    if p.match_dtype is not None:
      conds.append(f"{expr}.dtype is {lit(p.match_dtype[0])}" if len(p.match_dtype) == 1 else f"{expr}.dtype in {lit(frozenset(p.match_dtype))}")
    if p.name is not None:
      if p.name in binds: conds.append(f"{expr} is {binds[p.name]}")
      else: binds[p.name] = expr
    return conds

  def pred_expr(p:UPat, expr:str, depth:int) -> str:
    """Compile a bind-free UPat subtree (e.g. inside a repeat) to a single boolean expression."""
    if p.name is not None: raise _Fallback
    conds = node_checks(p, expr, {})
    if p.is_any:
      if not p.src[0]: return "False"
      conds.append("(" + " or ".join(f"({pred_expr(s, expr, depth)})" for s in p.src[0]) + ")")
    elif p.src is not None:
      if len(p.src) == 1 and isinstance(p.src[0], tuple):
        conds.extend(pred_expr(s, f"{expr}.src[{i}]", depth) for i, s in enumerate(p.src[0]))
      elif len(p.src) == 1 and isinstance(p.src[0], itertools.repeat):
        it = f"_u{depth}"
        conds.append(f"all({pred_expr(next(p.src[0]), it, depth+1)} for {it} in {expr}.src)")
      else:
        conds.append("(" + " or ".join("(" + " and ".join(pred_expr(s, f"{expr}.src[{i}]", depth) for i, s in enumerate(ss)) + ")" for ss in p.src) + ")")
    return " and ".join(conds) or "True"

  def collect_linear(p:UPat, expr:str, binds:dict[str, str], depth:int) -> list[str]:
    """Collect conjunctions for a fork-free UPat subtree (used for hoisting repeat binds)."""
    if p.is_any: raise _Fallback
    conds = node_checks(p, expr, binds)
    if p.src is not None:
      if len(p.src) == 1 and isinstance(p.src[0], tuple):
        for i, s in enumerate(p.src[0]): conds.extend(collect_linear(s, f"{expr}.src[{i}]", binds, depth))
      else: raise _Fallback
    return conds

  def emit(queue:list[tuple[UPat, str]], binds:dict[str, str], indent:int, depth:int, root:bool=False) -> list[str]:
    conds: list[str] = []
    i = 0
    while i < len(queue):
      p, expr = queue[i]
      i += 1
      conds.extend(node_checks(p, expr, binds, check_op=not (root and i == 1)))
      if p.is_any:
        if not p.src[0]: return []
        rest = queue[i:]
        body: list[str] = []
        for alt in p.src[0]: body.extend(emit([(alt, expr), *rest], binds.copy(), indent + (1 if conds else 0), depth))
        return ([f"{'  '*indent}if {' and '.join(conds)}:"] + body) if conds else body
      if p.src is None: continue
      if len(p.src) == 1 and isinstance(p.src[0], tuple):
        for j, s in enumerate(p.src[0]): queue.insert(i + j, (s, f"{expr}.src[{j}]"))
      elif len(p.src) == 1 and isinstance(p.src[0], itertools.repeat):
        rep = next(p.src[0])
        it = f"_u{depth}"
        try:
          rb: dict[str, str] = {}
          rc = collect_linear(rep, it, rb, depth + 1)
          if rb:
            conds.append(f"len({expr}.src) != 0")
            for k, v in rb.items():
              first = v.replace(it, f"{expr}.src[0]")
              if k in binds: conds.append(f"{first} is {binds[k]}")
              else: binds[k] = first
              rc.append(f"{v} is {binds[k]}")
          conds.append(f"all({' and '.join(rc) or 'True'} for {it} in {expr}.src)")
        except _Fallback:
          conds.append(f"all({pred_expr(rep, it, depth + 1)} for {it} in {expr}.src)")
        depth += 1
      else:
        rest = queue[i:]
        body = []
        for ss in p.src:
          fork_q = [(s, f"{expr}.src[{j}]") for j, s in enumerate(ss)] + rest
          body.extend(emit(fork_q, binds.copy(), indent + (1 if conds else 0), depth))
        return ([f"{'  '*indent}if {' and '.join(conds)}:"] + body) if conds else body
    call_args = ", ".join((["ctx=ctx"] if has_ctx else []) + [f"{k}={v}" for k, v in binds.items()])
    conds.append(f"(_ret:=_fxn({call_args})) is not None")
    return [f"{'  '*indent}if {' and '.join(conds)}: return _ret"]

  try:
    lines = ["def compiled_match(uop, ctx):"] + emit([(pat, "uop")], {}, 1, 0, root=True) + ["  return None"]
  except _Fallback:
    return _upat_interpret(pat, fxn)
  ns: dict[str, Any] = {}
  exec("\n".join(lines), env, ns)  # pylint: disable=exec-used
  return ns["compiled_match"]

def _deferred_compile(p:UPat, fxn:Callable, entry:list) -> Callable:
  def lazy(uop, ctx):
    entry[1] = _compile_upat(p, fxn)
    return entry[1](uop, ctx)
  return lazy

class PatternMatcher:
  def __init__(self, patterns:Sequence[tuple[UPat, Callable]], compiled:bool=bool(getenv("UPAT_COMPILE", 1))):
    self.patterns: list[tuple[UPat, Callable]] = list(patterns)
    self.pdict: dict[Ops, list[list]] = {}
    for p, fxn in self.patterns:
      assert p.op is not None
      early_mask = 0
      for o in p.early_reject: early_mask |= 1 << o
      entry: list = [p, None, early_mask]
      entry[1] = _deferred_compile(p, fxn, entry) if compiled else _upat_interpret(p, fxn)
      for uop in p.op: self.pdict.setdefault(uop, []).append(entry)

  @functools.cache  # pylint: disable=method-cache-max-size-none
  def __add__(self, more:PatternMatcher) -> PatternMatcher: return PatternMatcher(self.patterns + more.patterns)

  def rewrite(self, uop, ctx=None):
    if (pats:=self.pdict.get(uop.op)):
      if (mask:=uop.__dict__.get('_src_mask')) is None:
        mask = 0
        for u in uop.src: mask |= 1 << u.op
        uop.__dict__['_src_mask'] = mask
      for _, match, early_mask in pats:
        if (mask & early_mask) != early_mask: continue
        if (ret:=match(uop, ctx)) is not None and ret is not uop: return ret
    return None

# **** Rewrite tracing (VIZ / TRACK_MATCH_STATS) ****

TRACK_MATCH_STATS = ContextVar("TRACK_MATCH_STATS", 2 if VIZ else 0)
REWRITE_STACK_LIMIT = ContextVar("REWRITE_STACK_LIMIT", 250000)
match_stats: dict[UPat, list[int|float]] = {}
ucount = itertools.count()
uop_fields: dict[int, tuple] = {}

@dataclass(frozen=True)
class TrackedGraphRewrite:
  loc: tuple[str, int]
  sink: int
  matches: list[tuple[int, int, tuple, float]]
  name: str
  depth: int
  bottom_up: bool
  walk: bool
  enter_calls: bool

@dataclass
class KernelTrace:
  name: str
  tb: tuple[tuple, ...]
  rewrites: list[TrackedGraphRewrite] = field(default_factory=list)
  key: bytes|None = None
  binary: bytes|None = None
  info: Any = None

traced_kernels: list[KernelTrace] = []
tracing: list[KernelTrace] = []
active_rewrites: list[TrackedGraphRewrite] = []

@contextlib.contextmanager
def trace_kernel(name:str) -> Iterator[KernelTrace]:
  k = KernelTrace(name, get_stacktrace(sys._getframe(2)) if TRACK_MATCH_STATS >= 2 else ())
  if TRACK_MATCH_STATS >= 2: traced_kernels.append(k)
  tracing.append(k)
  try: yield k
  finally: tracing.pop()

def _traced_rewrite(func):
  @functools.wraps(func)
  def wrapper(sink, *args, **kwargs):
    if TRACK_MATCH_STATS < 2 or not tracing: return func(sink, *args, **kwargs)
    loc = ((frm:=sys._getframe(1)).f_code.co_filename, frm.f_lineno)
    active_rewrites.append(ctx:=TrackedGraphRewrite(loc, sink.trace_num, [], str(kwargs.get("name") or func.__name__), len(active_rewrites),
                                                    *(kwargs.get(k, False) for k in ("bottom_up", "walk", "enter_calls"))))
    tracing[-1].rewrites.append(ctx)
    try: return func(sink, *args, **kwargs)
    finally: active_rewrites.pop()
  return wrapper

class TrackedPatternMatcher(PatternMatcher):
  def rewrite(self, uop, ctx=None):
    from tinybh.ir.ops import UOp
    if (pats:=self.pdict.get(uop.op)):
      ret = None
      mask = 0
      for u in uop.src: mask |= 1 << u.op
      for p, match, early_mask in pats:
        if p not in match_stats: match_stats[p] = [0, 0, 0.0, 0.0]
        st = time.perf_counter()
        if (mask & early_mask) != early_mask:
          match_stats[p][2] += time.perf_counter() - st
          continue
        match_stats[p][1] += 1
        try: ret = match(uop, ctx)
        except Exception as e:
          if TRACK_MATCH_STATS >= 2 and active_rewrites:
            err_str = f"{type(e).__name__}\n{sys.exc_info()[1]}"
            active_rewrites[-1].matches.append((uop.trace_num, UOp(Ops.REWRITE_ERROR, src=uop.src, arg=err_str).trace_num, p.location, 0))
          raise
        if ret is not None and ret is not uop:
          match_stats[p][0] += 1
          match_stats[p][3] += (et:=time.perf_counter() - st)
          if TRACK_MATCH_STATS >= 3: print(f"{et*1e6:7.2f} us -- ", printable(p.location))
          if TRACK_MATCH_STATS >= 2 and isinstance(ret, UOp) and active_rewrites:
            active_rewrites[-1].matches.append((uop.trace_num, ret.trace_num, p.location, et))
          return ret
        match_stats[p][2] += time.perf_counter() - st
    return None

@dataclass(frozen=True)
class RewriteTrace:
  kernels: list[KernelTrace]
  uop_fields: dict[int, tuple]

if TRACK_MATCH_STATS or VIZ:
  PatternMatcher = TrackedPatternMatcher  # type: ignore
  @atexit.register
  def print_match_stats():
    if TRACK_MATCH_STATS >= 2:
      with open(temp("tinybh_rewrites.pkl", append_user=True), "wb") as f: pickle.dump(RewriteTrace(traced_kernels, uop_fields), f)
    if getenv("PRINT_MATCH_STATS", int(TRACK_MATCH_STATS.value and not VIZ)):
      ret = [0, 0, 0.0, 0.0]
      for k, v in sorted(list(match_stats.items()), key=lambda x: x[1][2] + x[1][3]):
        loc_str = f"{k.location[0].split('/')[-1]}:{k.location[1]}"
        if v[1] != 0: print(f"{v[0]:6d} / {v[1]:7d} -- {v[3]*1000.:9.2f} / {(v[2]+v[3])*1000.:9.2f} ms -- {loc_str:20s}", printable(k.location))
        ret = [x + y for x, y in zip(ret, v)]
      print(f"{ret[0]:6d} / {ret[1]:7d} -- {ret[3]*1000.:9.2f} / {(ret[2]+ret[3])*1000.:9.2f} ms -- TOTAL")
      print(f"{len(match_stats)} rules, {sum(v[0] > 0 for v in match_stats.values())} matched once")
    if VIZ > 0 and sys.stdout.isatty():
      os.environ.update({k: "0" for k in ("VIZ", "PMC", "TRACK_MATCH_STATS")})
      os.execv(sys.executable, [sys.executable, (pathlib.Path(__file__).resolve().parent.parent / "viz" / "serve.py").as_posix()])
    if VIZ: print("saved viz files, view using: python3 -m tinybh.viz.cli")

# **** Graph rewrite driver ****

SENTINEL: Final[Any] = object()
class BottomUpGate(Exception): pass

class RewriteContext:
  def __init__(self, pm, bpm, ctx=None, enter_calls=False):
    self.pm: PatternMatcher|None = pm
    self.bpm: PatternMatcher|None = bpm
    self.bpm_cache: dict[Any, Any] = {}
    self.ctx = ctx
    self.replace: dict[Any, Any] = {}
    self.enter_calls = enter_calls

  def cached_bpm_rewrite(self, x):
    if (ret:=self.bpm_cache.get(x, SENTINEL)) is not SENTINEL: return ret
    ret = self.bpm_cache[x] = unwrap(self.bpm).rewrite(x, self.ctx)
    return ret

  def walk_rewrite(self, root):
    """Single-pass walk rewrite driver without re-traversal into rewritten subtrees."""
    from tinybh.ir.ops import UOp
    stack: list[tuple[Any, bool]] = [(root, False)]
    while stack:
      n, processed = stack.pop()
      if n in self.replace: continue
      if not processed:
        if self.bpm is not None and (rewritten:=self.cached_bpm_rewrite(n)) is not None:
          self.replace[n] = rewritten
          continue
        stack.append((n, True))
        for x in reversed(n.src[1:] if n.op is Ops.CALL and not self.enter_calls else n.src):
          if x not in self.replace: stack.append((x, False))
      else:
        skip = int(n.op is Ops.CALL and not self.enter_calls)
        new_src = n.src[:skip] + tuple(self.replace.get(x, x) for x in n.src[skip:])
        new_n = UOp(n.op, new_src, n.arg) if new_src != n.src else n
        if self.pm is not None and (rewritten:=self.pm.rewrite(new_n, self.ctx)) is not None: new_n = rewritten
        self.replace[n] = new_n
    return self.replace.get(root, root)

  def unified_rewrite(self, root):
    from tinybh.ir.ops import UOp
    stack: collections.deque[tuple[Any, int, Any]] = collections.deque([(root, 0, root)])
    on_stack = {root}
    waitlist: dict[Any, list[tuple[Any, int, Any]]] = {}
    limit = REWRITE_STACK_LIMIT.value
    while stack:
      if len(stack) > limit: raise RuntimeError("infinite loop in graph_rewrite (stack too big)")
      n, stage, new_n = stack.pop()
      if n in self.replace: continue
      if stage == 0:
        if self.bpm is not None:
          test_n, seen = n, set()
          try:
            while test_n is not None:
              if test_n in seen: raise RuntimeError("infinite loop in fixed_point_rewrite")
              seen.add(test_n)
              new_n, test_n = test_n, self.cached_bpm_rewrite(test_n)
          except BottomUpGate:
            self.replace[n] = unwrap(test_n)
            if n in waitlist: stack.extend(waitlist.pop(n))
            continue
        stack.append((n, 1, new_n))
        for x in reversed(new_n.src[1:] if new_n.op is Ops.CALL and not self.enter_calls else new_n.src):
          if x in on_stack: continue
          stack.append((x, 0, x))
          on_stack.add(x)
      elif stage == 1:
        skip = int(new_n.op is Ops.CALL and not self.enter_calls)
        tmp = list(new_n.src[:skip])
        for x in new_n.src[skip:]:
          if (rx:=self.replace.get(x, SENTINEL)) is SENTINEL:
            waitlist.setdefault(x, []).append((n, 1, new_n))
            break
          tmp.append(rx)
        else:
          if (new_src:=tuple(tmp)) == new_n.src:
            if self.pm is None or (new_src_n:=self.pm.rewrite(new_n, self.ctx)) is None:
              self.replace[n] = new_n
              if n in waitlist: stack.extend(waitlist.pop(n))
              continue
          else:
            new_src_n = UOp(new_n.op, new_src, new_n.arg)
          stack.append((n, 2, new_src_n))
          stack.append((new_src_n, 0, new_src_n))
      else:
        if (replaced_new_n:=self.replace.get(new_n, SENTINEL)) is SENTINEL:
          waitlist.setdefault(new_n, []).append((n, 2, new_n))
        else:
          self.replace[n] = replaced_new_n
          if n in waitlist: stack.extend(waitlist.pop(n))
    if root not in self.replace:
      def label(u) -> str: return f"{u.op.name}@{id(u):x}"
      details = [f"  {label(n)} -> {label(new_n)} waits for {label(dep)}"
                 for dep, waiters in itertools.islice(waitlist.items(), 5) for n, _, new_n in waiters[:1]]
      raise RuntimeError("graph_rewrite stalled: unresolved rewrite dependencies (possible cycle).\n" + "\n".join(details))
    return self.replace[root]

@_traced_rewrite
def graph_rewrite(sink, pm:PatternMatcher, ctx=None, bottom_up=False, name=None, bpm=None, walk=False, enter_calls=False,
                  init_ctx:type|None=None):
  if init_ctx is not None:
    assert ctx is None
    ctx = init_ctx()
  rewrite_ctx = RewriteContext(pm if not bottom_up else None, pm if bottom_up else bpm, ctx, enter_calls)
  return rewrite_ctx.walk_rewrite(sink) if walk else rewrite_ctx.unified_rewrite(sink)

def line_rewrite(lst:list, pm:PatternMatcher, ctx=None) -> list:
  """Single-pass rewrite over a toposorted UOp list where each match returns (replacement, emitted_list)."""
  from tinybh.ir.ops import UOp
  newlst, replaced = [], {}
  for u in lst:
    nu = UOp(u.op, src, u.arg) if replaced and (src:=tuple(replaced.get(x, x) for x in u.src)) != u.src else u
    if (ret:=pm.rewrite(nu, ctx)) is not None:
      nu, emitted = ret
      newlst.extend(emitted)
    else: newlst.append(nu)
    if nu is not u: replaced[u] = nu
    elif u in replaced: del replaced[u]
  return newlst
