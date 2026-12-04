"""Plain Python control flow in kernels: `@bh.kernel` / `@bh.func` rewrite the function's AST once so that `if`, `for ...
in range(...)`, comparisons, `and` / `or` / `not` and `if c: continue` work on device scalars (SVal) as well as on
Python values. `if` on a Python value specializes the trace, on an SVal it becomes a device branch. `for i in range(...)`
is always a device loop (body traced once, i a device value); `bh.unroll(...)` unrolls in Python instead."""
import ast, inspect, textwrap
from contextlib import contextmanager
from .ir import SVal

_CMP = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}
_PY = {"lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
       "eq": lambda a, b: a == b, "ne": lambda a, b: a != b}
_BOOL_OPS = {"eq", "ne", "lt", "le", "gt", "ge"}

# ---- runtime helpers the rewritten code calls (as `_bh.<name>`) ----

def _is_bool(x: SVal) -> bool: return (d := x._k._sdef.get(x.id)) is not None and d[0] in _BOOL_OPS
def _bool(x: SVal) -> SVal: return x if _is_bool(x) else x.ne(0)

def cmp(op: str, a, b):
  if isinstance(a, SVal): return getattr(a, op)(b)
  if isinstance(b, SVal): return getattr(b, {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}.get(op, op))(a)
  return _PY[op](a, b)

def not_(x): return x.eq(0) if isinstance(x, SVal) else not x

def and_(*fs):
  v = fs[0]()
  for f in fs[1:]:
    if not isinstance(v, SVal):
      if not v: return v
      v = f()
    elif isinstance(w := f(), SVal): v = _bool(v) & _bool(w)
    elif not w: return w
  return v

def or_(*fs):
  v = fs[0]()
  for f in fs[1:]:
    if not isinstance(v, SVal):
      if v: return v
      v = f()
    elif isinstance(w := f(), SVal): v = _bool(v) | _bool(w)
    elif w: return w
  return v

_tracing: list = []   # kernels being traced by @bh.kernel (innermost last)

@contextmanager
def tracing(k):
  _tracing.append(k)
  try: yield
  finally: _tracing.pop()

def range_(*args):
  """`for i in range(...)` in kernel code: one device loop whose body is traced once (use `bh.unroll` to unroll)."""
  start, end, step = (0, args[0], 1) if len(args) == 1 else (args[0], args[1], args[2] if len(args) > 2 else 1)
  if not isinstance(step, int) or step <= 0: raise TypeError(f"a device loop's step must be a positive Python int, got {step}")
  sv = next((a for a in args if isinstance(a, SVal)), None)
  if sv is None:
    n = len(range(start, end, step))
    if n <= 1 or not _tracing: yield from range(start, end, step); return   # 0 or 1 trips (or no kernel): no loop needed
  k = sv._k if sv is not None else _tracing[-1]
  with k.loop(start, end, step) as iv: yield iv

def unroll(*args):
  """`for i in bh.unroll(...)`: a Python loop in kernel code; the body is traced once per iteration with i a Python int."""
  return range(*args)

class If:
  """`for _ in c.then(): ...` / `for _ in c.orelse(): ...`: the body runs once (device if, or a true Python value) or
  never (a false Python value)."""
  __slots__ = ("c", "node")
  def __init__(self, c): self.c, self.node = c, None
  def then(self):
    if not isinstance(self.c, SVal):
      if self.c: yield
      return
    with self.c._k.if_(self.c) as self.node: yield
  def orelse(self):
    if not isinstance(self.c, SVal):
      if not self.c: yield
      return
    with self.c._k.else_(self.node): yield

def pybool(x):
  if isinstance(x, SVal): raise TypeError("break / continue / return inside an `if` on a device value; restructure it")
  return x

# ---- the rewrite ----

def _escapes(stmts) -> bool:
  """Does this block contain a break/continue/return that would bind to an enclosing loop or function?"""
  def walk(n, in_loop):
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)): return False
    if isinstance(n, ast.Return): return True
    if isinstance(n, (ast.Break, ast.Continue)) and not in_loop: return True
    loop = isinstance(n, (ast.For, ast.While))
    return any(walk(c, in_loop or loop) for c in ast.iter_child_nodes(n))
  return any(walk(s, False) for s in stmts)

class _Rewrite(ast.NodeTransformer):
  def __init__(self): self.n = 0
  def _h(self, name): return ast.Attribute(ast.Name("_bh", ast.Load()), name, ast.Load())
  def _call(self, name, *args): return ast.Call(self._h(name), list(args), [])
  def _thunk(self, e): return ast.Lambda(ast.arguments([], [], None, [], [], None, []), e)

  def _guards(self, body):
    """`if c: continue` (no else) followed by the rest of a loop body -> `if not c: rest`."""
    for i, s in enumerate(body):
      if isinstance(s, ast.If) and not s.orelse and len(s.body) == 1 and isinstance(s.body[0], ast.Continue):
        rest = self._guards(body[i + 1:])
        t = s.test.operand if isinstance(s.test, ast.UnaryOp) and isinstance(s.test.op, ast.Not) else ast.UnaryOp(ast.Not(), s.test)
        return body[:i] + ([ast.If(t, rest, [])] if rest else [])
    return body

  def visit_For(self, node):
    node.body = self._guards(node.body)
    self.generic_visit(node)
    it = node.iter
    if (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and not it.keywords
        and not node.orelse and not _escapes_loop(node.body)):
      node.iter = self._call("range_", *it.args)
    return node

  def visit_While(self, node):
    node.body = self._guards(node.body)
    self.generic_visit(node)
    return node

  def visit_If(self, node):
    if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And) and not node.orelse:
      vals = node.test.values   # `if a and b:` -> `if a: if b:` (short-circuits on the device too, no 0/1 materializing)
      node = ast.If(vals[0], [ast.If(ast.BoolOp(ast.And(), vals[1:]) if len(vals) > 2 else vals[1], node.body, [])], [])
    self.generic_visit(node)
    if _escapes(node.body) or _escapes(node.orelse):
      node.test = self._call("pybool", node.test)
      return node
    self.n += 1
    c = f"_bh_if{self.n}"
    once = lambda body, m: ast.For(ast.Name(c + "_", ast.Store()),  # noqa: E731
                                   ast.Call(ast.Attribute(ast.Name(c, ast.Load()), m, ast.Load()), [], []), body, [])
    out = [ast.Assign([ast.Name(c, ast.Store())], self._call("If", node.test)), once(node.body, "then")]
    if node.orelse: out.append(once(node.orelse, "orelse"))
    return out

  def visit_Compare(self, node):
    self.generic_visit(node)
    if len(node.ops) != 1 or type(node.ops[0]) not in _CMP: return node
    return self._call("cmp", ast.Constant(_CMP[type(node.ops[0])]), node.left, node.comparators[0])

  def visit_BoolOp(self, node):
    self.generic_visit(node)
    return self._call("and_" if isinstance(node.op, ast.And) else "or_", *map(self._thunk, node.values))

  def visit_UnaryOp(self, node):
    self.generic_visit(node)
    return self._call("not_", node.operand) if isinstance(node.op, ast.Not) else node

def _escapes_loop(body) -> bool:
  """break/continue that belongs to this loop (a device loop's body is traced once, so these can't work there)."""
  def walk(n):
    if isinstance(n, (ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)): return False
    return isinstance(n, (ast.Break, ast.Continue)) or any(walk(c) for c in ast.iter_child_nodes(n))
  return any(walk(s) for s in body)

def rewrite(fn):
  """Return `fn` with its control flow rewritten (see module docstring). Closures keep their current cell values."""
  import sys
  src = textwrap.dedent(inspect.getsource(fn))
  tree = ast.parse(src)
  fdef = tree.body[0]
  assert isinstance(fdef, (ast.FunctionDef, ast.AsyncFunctionDef))
  fdef.decorator_list = []
  fdef = _Rewrite().visit(fdef)
  free = fn.__code__.co_freevars
  outer = ast.FunctionDef("_bh_make", ast.arguments([], [ast.arg("_bh"), *(ast.arg(n) for n in free)], None, [], [], None, []),
                          [fdef, ast.Return(ast.Name(fdef.name, ast.Load()))], [], None, None, [])
  mod = ast.Module([outer], [])
  ast.fix_missing_locations(mod)
  ast.increment_lineno(mod, fn.__code__.co_firstlineno - 1)
  ns: dict = {}
  exec(compile(mod, inspect.getsourcefile(fn) or "<kernel>", "exec"), fn.__globals__, ns)
  cells = [c.cell_contents for c in fn.__closure__ or ()]
  new = ns["_bh_make"](sys.modules[__name__], *cells)
  new.__defaults__, new.__kwdefaults__ = fn.__defaults__, fn.__kwdefaults__
  new.__doc__, new.__wrapped__ = fn.__doc__, fn
  return new

def func(fn):
  """`@bh.func`: a helper called from kernels gets the same control-flow rewrite as `@bh.kernel` bodies."""
  return rewrite(fn)
