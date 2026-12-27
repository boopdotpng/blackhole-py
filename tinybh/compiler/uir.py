"""Structured text for a trace-stage KernelProgram. See ramp/5-uir.md."""
from __future__ import annotations
import json, math, re, struct
from collections import Counter
from fractions import Fraction
from dataclasses import fields, replace

from tinybh.dtype import DType, dtypes
from tinybh.runtime.abi import L1_END
from tinybh.runtime.grid import Grid, SKUS
from .ir import (
  ALU, ROLES, BRISC, MATH, NCRISC, PACK, UNPACK, Barrier, Bcast, Gather, KernelProgram, Lanes, Matrix, MemRef, Multicast, Op, Pop, Port, Push,
  RemoteRead, Route,
  Reduce, Region, Scalar, Send, Shuffle, Stack, Store, Val, alu, load_refs, node, op_load_refs, param, state, val,
)
from .sfpu import LBinary, LCast, LConst, LParam, LSf, LUnary, LWhere, LaneExpr, iter_lane

# Both expression languages use the same precedence and left associativity.
_PREC = {s: i for i, group in enumerate(("== != <", "|", "^", "&", "<< >>", "+ -", "* // %"), 1) for s in group.split()}
_SCALAR = dict(zip(_PREC, "eq ne slt or xor and sll sra add sub mul div rem".split()))
_LANE = {**_SCALAR, "<": "lt", "<<": "shl", ">>": "shr"}
del _LANE["//"], _LANE["%"]
_SOP, _LOP = ({v: k for k, v in ops.items()} for ops in (_SCALAR, _LANE))
_ROUTES = {"mcast": Multicast, "send": Send, "gather": Gather, "remote_read": RemoteRead, "barrier": Barrier, "route": Route,
           "push": Push, "pop": Pop}
_SHUFFLES = ("shift_rows", "shift_cols", "swap_adjacent", "rotate_pairs", "sort_step")
_KINDS = {"read": "COPY", "write": "COPY", "exchange": "COPY", "l1_copy": "COPY", **dict.fromkeys(_ROUTES, "COPY"),
          "unpack": "UNPACK", "transpose": "UNPACK", "mma": "FPU", "mul": "FPU", "add": "FPU", "sub": "FPU", "widen": "FPU",
          "lanes": "SFPU", "splat": "SFPU", "reduce": "SFPU", "bcast": "SFPU", "stack": "SFPU", "pack": "PACK", **dict.fromkeys(_SHUFFLES, "SFPU")}
_ROLES = {"COPY": NCRISC, "UNPACK": UNPACK, "FPU": MATH, "SFPU": MATH, "PACK": PACK}
_DTYPES = {x.name: x for x in vars(type(dtypes)).values() if isinstance(x, DType)}

def _tuple(xs, left="(", right=")"): return left + ", ".join(map(str, xs)) + right

def _infix(symbol, a, b, outer, fmt):
  level = _PREC[symbol]
  s = f"{fmt(a, level)} {symbol} {fmt(b, level + 1)}"
  return f"({s})" if level < outer else s

def _lane_type(op, a): return dtypes.bool if op in ("eq", "lt", "ne") else a.dtype

def _f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

def _literal(x):
  """A constant as the shortest text that reads back to the same FP32: 0.1 for 0.10000000149011612, 1/127 for 0.007874016."""
  if type(x) is not float: return repr(x)
  if not math.isfinite(x): return f"bits(0x{struct.pack('>d', x).hex()})"
  try: short = next(s for n in range(1, 10) if _f32(float(s := f"{x:.{n}g}")) == _f32(x))
  except (StopIteration, OverflowError): return repr(x)
  if "e" not in short and "." not in short: short += ".0"
  ratio = Fraction(x).limit_denominator(4096)
  # A long decimal that is a small fraction reads better as the fraction. Only small numerators: 100/81 says less than 1.2345679.
  if (len(short.lstrip("-0.").replace(".", "")) > 6 and ratio.denominator > 1 and abs(ratio.numerator) <= 16
      and _f32(ratio.numerator / ratio.denominator) == _f32(x)):
    return f"{ratio.numerator}/{ratio.denominator}"
  return short

_RESERVED = re.compile(r"[xt]\d+|unary|binary|sf|where|cast|bitcast|let|bits|True|False")

def const_name(name: str) -> str:
  """Check a constant's name: an identifier that UIR does not already read as something else."""
  if not isinstance(name, str) or not name.isidentifier() or _RESERVED.fullmatch(name) or name in _DTYPES:
    raise ValueError(f"{name!r} cannot name a constant")
  return name

def _lanes(root, uses, names):
  # Duplicating a shared product changes instruction selection. Bind repeated nodes in dependency order.
  bindings = []
  def fmt(u, outer=0):
    if u in names: return names[u]
    dt = u.dtype.name
    match u:
      case LConst(x): return f"{dt}({_literal(x)})"
      case LParam(i, _, name): return f"x{i}:{dt}" + (f"({json.dumps(name)})" if name else "")
      case LBinary(op, a, b) if op in _LOP and u.dtype == _lane_type(op, a): return _infix(_LOP[op], a, b, outer, fmt)
      case LBinary(op): fn = "binary." + op
      case LUnary(op): fn = "unary." + op
      case LSf(op): fn = "sf." + op
      case LCast(): fn = "bitcast" if u.bitcast else "cast"
      case LWhere(): fn = "where"
      case _: raise ValueError(f"unknown lane expression {u!r}")
    return f"{fn}.{dt}" + _tuple(map(fmt, u.children()))
  for u in iter_lane(root):
    if uses[u] > 1 and u not in names:
      name = f"t{len(names)}"
      bindings.append(f"let {name} = {fmt(u)}; ")
      names[u] = name
  return "".join(bindings) + fmt(root)

def _specials(grid, cores):
  return {"core." + k: node("special", (), k, 0, n) for k, n in
          (("id", cores - 1), ("x", (cores - 1) // grid.rows), ("y", min(grid.rows, cores) - 1))}

def _role(kind, arg):
  if isinstance(arg, Multicast): return arg.noc
  return BRISC if arg in ("read", "l1_copy") or isinstance(arg, (Store, RemoteRead, Pop)) else _ROLES.get(kind)

def _attrs(x, base=None):
  if base is None: base = MemRef(-1, "", (), x.dtype, block=x.face)
  opts = []
  for key in ("rows", "valid", "block", "depth", "pitch", "row_pitch", "row_major"):
    v = getattr(x, key)
    if v != getattr(base, key): opts.append(key if key == "row_major" else f"{key}={v}")
  return " " + " ".join(opts) if opts else ""

class _Printer:
  def __init__(self, p):
    self.values = _specials(p.grid, p.cores)
    self.values.update(("$" + k, param(i, k, lo, hi)) for i, (k, lo, hi) in enumerate(p.params))
    self.refs, self.aliases, self.files = {}, {}, {}
    self.uses = Counter(id(x) for o in p.ops for x in (*o.src, *o.dst, *op_load_refs(o)))
    roots = [o.arg.fn for o in p.ops if isinstance(o.arg, Lanes) and isinstance(o.arg.fn, LaneExpr)]
    self.lane_names, self.lane_uses, self.consts = {}, Counter(roots), {}
    for u in {u for root in roots for u in iter_lane(root)}: self.lane_uses.update(u.children())
    # A named constant prints as its name, and once in the header with its value.
    for root in roots:
      for u in iter_lane(root):
        if isinstance(u, LConst) and u.name:
          text = f"{u.dtype.name}({_literal(u.val)})"
          if self.consts.setdefault(const_name(u.name), text) != text: raise ValueError(f"two constants are named {u.name}")
          self.lane_names[u] = u.name
    for o in p.ops:
      if o.kind == "PACK": self.uses.update(id(x) for x in load_refs(o.arg[1]))
      if o.kind == "RANGE": self.values[f"i{o.id}"] = node("index", (), o.id, 0, max(0, o.arg.bound.vmax - 1))

  def scalar(self, x: Val, outer=0):
    op, args = x.op, x.src
    tag = f"[{x.vmin}, {x.vmax}]"
    if op == "const": return str(x.arg) if x.vmin == x.vmax == x.arg else f"const{tag}({x.arg})"
    if not args:
      if op == "param": name = "$" + x.arg[1]
      elif op == "special": name = "core." + x.arg
      elif op in ("state", "result"): return str(x) + ("" if state(op, x.arg) is x else tag)
      else: name = f"i{x.arg}"
      return name + ("" if self.values[name] is x else tag)
    if op == "load_l1":
      bounds = "" if (x.vmin, x.vmax) == (-2**31, 2**31 - 1) else tag
      return f"load_l1{bounds}({self.ref(x.arg)}, {self.scalar(args[0])})"
    try: inferred = args[0].clamp(args[1].arg, args[2].arg) if op == "clamp" else alu(op, *args)
    except (OverflowError, ValueError): inferred = None
    if inferred is x and op in _SOP: return _infix(_SOP[op], *args, outer, self.scalar)
    return op + ("" if inferred is x else tag) + _tuple(map(self.scalar, args))

  def define(self, x, scope=(), prefix="v"):
    if x.id in self.refs: return self.ref(x)
    name = f"%{prefix}{x.id}"
    self.refs[x.id] = (name, x)
    s = f"{name}: {x.space}.{x.dtype.name}" + _tuple(x.tiles, "[", "]") + _attrs(x)
    if x.scope != scope: s += " scope=" + _tuple(x.scope)
    if x.offset is not val(0): s += " offset=" + self.scalar(x.offset)
    return s

  def ref(self, x):
    name, base = self.refs[x.id]
    if x is base: return name
    if id(x) in self.aliases: return self.aliases[id(x)]
    s = f"{name}[{self.scalar(x.offset)}; {_tuple(x.tiles, '[', ']')}{_attrs(x, base)}]"
    if self.uses[id(x)] > 1:
      self.aliases[id(x)] = alias = f"%s{len(self.aliases)}"
      s += " as " + alias
    return s

  def route(self, v):
    if isinstance(v, tuple): return _tuple(map(self.route, v))
    return self.scalar(v) if isinstance(v, Val) else str(v)

  def op(self, o):
    a = o.arg
    scalars = " scalars " + self.route(a.scalars) if isinstance(a, Region) and a.scalars else ""
    if o.kind == "RANGE":
      carry = (f"{self.define(y, o.scope + (o.id,))} = {self.ref(x)}" for x, y in zip(o.src, o.dst, strict=True))
      test = "" if a.test is None else " while " + self.scalar(a.test)
      return f"loop {self.scalar(a.index)} in {self.scalar(a.bound)} carry " + _tuple(carry) + scalars + test
    src = _tuple(map(self.ref, o.src))
    match o.kind:
      case "IF": return "if " + self.scalar(a.bound)
      case "ELSE": return "yield " + src
      case "END": return "next " + src + scalars + " -> " + _tuple(self.define(x, o.scope) for x in o.dst)
    if type(a) is Barrier: return "barrier" + src + self.attrs(a)
    dst = o.dst[0]
    if isinstance(a, Store): return f"store_l1({self.scalar(a.index)}, {self.scalar(a.value)}) to={self.ref(dst)}"
    target = (o.kind == "PACK" or a == "l1_copy") and dst.id in self.refs or a == "write"
    lhs = "" if target else self.define(dst, o.scope) + " = "
    match a:
      case Multicast() | Send() | Gather() | RemoteRead() | Route() | Port():
        fn = next(name for name, cls in _ROUTES.items() if type(a) is cls)
        rhs = fn + src + self.attrs(a)
        if isinstance(a, Route): rhs += " counter=" + self.ref(o.dst[1])
      case Matrix(kind, fidelity): rhs = kind + src + (f" fidelity={fidelity}" if fidelity is not None else "")
      case Lanes(fn, pinned, group):
        expr = fn if isinstance(fn, str) else "=> " + _lanes(fn, self.lane_uses, self.lane_names)
        rhs = f"lanes{src} {expr}" + (" eval" if pinned else "") + ("" if group is None else f" pass={group}")
      case Reduce(kind): rhs = "reduce" + src + " " + kind
      case Bcast(row, col): rhs = f"bcast{src} row={row} col={col}"
      case Scalar(v): rhs = f"splat({self.scalar(v)})"
      case Stack(): rhs = "stack" + src
      case Shuffle(kind, by, size, descending):
        rhs = kind + src
        if kind.startswith("shift"): rhs += f" {by}"
        if kind == "sort_step": rhs += f" {by} {size}" + (" descending" if descending else "")
      case (relu, add):
        rhs = "pack" + src + (" to=" + self.ref(dst) if target else "") + (" relu" if relu else "")
        if add is not None: rhs += " add=" + self.scalar(add)
      case "write" | "l1_copy" if target: rhs = a + src + " to=" + self.ref(dst)
      case str(): rhs = a + src
      case _: raise ValueError(f"unsupported trace op {o.kind}")
    return lhs + rhs

  def attrs(self, a): return "".join(f" {f.name}={self.route(getattr(a, f.name))}" for f in fields(a))

  def body(self, ops, origins):
    for o in ops:
      indent = "  " * len(o.scope)
      s = self.op(o)
      if o.role != _role(o.kind, o.arg): s += " role=" + (ROLES[o.role] if o.role is not None else "None")
      if origins and o.origin:
        path, _, line = o.origin.rpartition(":")
        if line.isdecimal() and path: s += f" @{self.files.setdefault(path, len(self.files))}:{line}"
        else: s += " @" + json.dumps(o.origin)
      yield indent + ("  " if o.kind in ("ELSE", "END") else "") + s
      if o.kind == "ELSE": yield indent + "else"

def print_uir(p: KernelProgram, *, origins: bool = True) -> str:
  """Print a trace. Set origins=False to omit source paths and locations for hashing."""
  if p.stage != "trace": raise ValueError(f"UIR requires stage='trace', got {p.stage!r}")
  fmt, g = _Printer(p), p.grid
  grid = g.sku if SKUS.get(g.sku) == g else "grid" + _tuple((g.cols, g.rows, g.banks, g.reserved, hex(g.eth_mask), json.dumps(g.sku)))
  header = f"kernel {json.dumps(p.name)} grid={grid} cores={p.cores} return_count={p.return_count}"
  if p.l1_limit != L1_END: header += f" l1_limit={p.l1_limit}"
  lines = [header, "params " + _tuple(f"${k}[{lo}, {hi}]" for k, lo, hi in p.params)]
  for key, xs, prefix in (("inputs", p.inputs, "in"), ("scratch", p.scratch, "buf"), ("outputs", p.outputs, "out")):
    lines.append(key + " " + _tuple(fmt.define(x, prefix=prefix) for x in xs))
  lines.append("updates " + _tuple(_tuple(pair) for pair in p.updates))
  if fmt.consts: lines.append("consts " + _tuple(f"{k} = {v}" for k, v in fmt.consts.items()))
  body = list(fmt.body(p.ops, origins))
  return "\n".join([*lines, *("source " + json.dumps(f) for f in fmt.files), "", *body, ""])

# One statement per line. Keep the match positions so diagnostics point into the original text.
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|0x[\da-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[%$]?[^\W\d]\w*|==|!=|<<|>>|//|->|=>|\S')

class _Parser:
  def __init__(self, text):
    self.lines = iter(enumerate(text.splitlines(), 1))
    self.ops, self.files, self.refs, self.ids = [], [], {}, set()
    self.temps, self.owner = {}, object()
    self.lineno = 0
    self.advance()

  def advance(self):
    for self.lineno, self.line in self.lines:
      if self.line.strip(): break
    else:
      self.lineno += 1
      self.line = ""
    self.tokens = iter(_TOKEN.finditer(self.line))
    self.read()
    self.indent = self.col - 1

  def read(self):
    m = next(self.tokens, None)
    self.tok, self.col = (m[0], m.start() + 1) if m else ("", len(self.line) + 1)

  def pop(self):
    s = self.tok
    if not s: raise ValueError("unexpected end of line")
    self.read()
    return s

  def take(self, s):
    if self.tok != s: return False
    self.read()
    return True

  def need(self, s):
    if not self.take(s): raise ValueError(f"expected {s!r}, got {self.tok!r}")

  def key(self, k):
    self.need(k)
    self.need("=")

  def finish(self, depth=0):
    if self.tok: raise ValueError(f"unexpected token {self.tok!r}")
    if self.indent != depth * 2: raise ValueError(f"expected indentation of {depth * 2} spaces")
    self.advance()

  def items(self, fn, left="(", right=")"):
    self.need(left)
    xs = []
    if not self.take(right):
      xs.append(fn())
      while self.take(","): xs.append(fn())
      self.need(right)
    return tuple(xs)

  def string(self):
    if not self.tok.startswith('"'): raise ValueError("expected string")
    return json.loads(self.pop())

  def integer(self):
    sign = -1 if self.take("-") else 1
    if not self.tok[:1].isdigit(): raise ValueError(f"expected integer, got {self.tok!r}")
    return sign * int(self.pop(), 0)

  def optional(self): return None if self.take("None") else self.integer()
  def boolean(self):
    if self.take("True"): return True
    self.need("False")
    return False

  def dtype(self):
    if self.tok not in _DTYPES: raise ValueError(f"unknown dtype {self.tok!r}")
    return _DTYPES[self.pop()]

  def bounds(self):
    lo, hi = self.items(self.integer, "[", "]")
    if lo > hi: raise ValueError("empty bounds")
    return lo, hi

  def expr(self, prec=0, lane=False):
    if self.take("("):
      x = self.expr(lane=lane)
      self.need(")")
    else: x = self.lane_atom() if lane else self.scalar_atom()
    ops = _LANE if lane else _SCALAR
    while self.tok in ops and _PREC[self.tok] >= prec:
      symbol = self.pop()
      op, y = ops[symbol], self.expr(_PREC[symbol] + 1, lane)
      x = LBinary(op, x, y, _lane_type(op, x)) if lane else alu(op, x, y)
    return x

  def scalar_atom(self):
    if self.tok == "-" or self.tok[:1].isdigit(): return val(self.integer())
    op = self.pop()
    if op == "core":
      self.need(".")
      op += "." + self.pop()
    bounds = self.bounds() if self.tok == "[" else None
    if op == "const" and bounds:
      k, = self.items(self.integer)
      return node("const", (), k, *bounds)
    if op in self.values:
      x = self.values[op]
      return node(x.op, x.src, x.arg, *bounds) if bounds else x
    if op == "load_l1":
      self.need("(")
      ref = self.ref()
      self.need(",")
      idx = self.expr()
      self.need(")")
      return node(op, (idx,), ref, *(bounds or (-2**31, 2**31 - 1)))
    if op not in ALU: raise ValueError(f"unknown scalar {op!r}")
    args = self.items(self.expr)
    if len(args) != (3 if op in ("clamp", "select") else 2): raise ValueError(f"wrong arity for {op}")
    if bounds: return node(op, args, None, *bounds)
    if op == "clamp":
      if any(v.op != "const" for v in args[1:]): raise ValueError("expected constant clamp bounds")
      return args[0].clamp(args[1].arg, args[2].arg)
    return alu(op, *args)

  def literal(self):
    if self.tok in ("True", "False"): return self.boolean()
    if self.take("bits"):
      n, = self.items(self.integer)
      return struct.unpack(">d", n.to_bytes(8, "big"))[0]
    s = ("-" if self.take("-") else "") + self.pop()
    if self.take("/"): return int(s) / self.integer()
    return float(s) if any(c in s for c in ".eE") else int(s)

  def lane_atom(self):
    if self.tok in self.temps: return self.temps[self.pop()]
    if self.tok in _DTYPES:
      dt = self.dtype()
      x, = self.items(self.literal)
      return LConst(x, dt)
    tag = self.pop()
    if re.fullmatch("x[0-9]+", tag):
      self.need(":")
      dt = self.dtype()
      name, = self.items(self.string) if self.tok == "(" else ("",)
      return LParam(int(tag[1:]), dt, name)
    self.need(".")
    if tag in ("unary", "binary", "sf"):
      op = self.pop()
      self.need(".")
    dt = self.dtype()
    args = self.items(lambda: self.expr(lane=True))
    match tag:
      case "unary": return LUnary(op, *args, dt)
      case "binary": return LBinary(op, *args, dt)
      case "sf": return LSf(op, args, dt)
      case "where": return LWhere(*args, dt)
      case "cast" | "bitcast":
        x, = args
        return LCast(x, dt, tag == "bitcast")
      case _: raise ValueError(f"unknown lane operation {tag!r}")

  def lanes(self):
    while self.take("let"):
      name = self.pop()
      if name in self.temps: raise ValueError(f"duplicate lane binding {name}")
      self.need("=")
      self.temps[name] = self.expr(lane=True)
      self.need(";")
    return self.expr(lane=True)

  def attrs(self):
    kw = {"tiles": self.items(self.integer, "[", "]")}
    while self.tok in ("rows", "valid", "block", "depth", "pitch", "row_pitch", "row_major", "scope", "offset"):
      k = self.pop()
      if k == "row_major": kw[k] = True
      else:
        self.need("=")
        if k in ("valid", "block", "scope"): kw[k] = None if self.take("None") else self.items(self.integer)
        elif k == "offset": kw[k] = self.expr()
        else: kw[k] = self.optional()
    return kw

  def ref(self, scope=None):
    name = self.pop()
    if scope is not None and self.take(":"):
      if not (m := re.fullmatch(r"%[a-zA-Z_]*(\d+)", name)): raise ValueError(f"expected SSA name, got {name!r}")
      i = int(m[1])
      if name in self.refs or i in self.ids: raise ValueError(f"duplicate definition of {name}")
      self.ids.add(i)
      space = self.pop()
      if space not in ("A", "B", "L1", "DRAM", "Dst"): raise ValueError(f"unknown space {space!r}")
      self.need(".")
      dt, kw = self.dtype(), self.attrs()
      kw.setdefault("scope", scope)
      kw.setdefault("block", (kw.get("rows", 16), 16))
      self.refs[name] = MemRef(i, space, dtype=dt, owner=self.owner, **kw)
    if name not in self.refs: raise ValueError(f"undefined reference {name!r}")
    x = self.refs[name]
    if self.take("["):
      offset = self.expr()
      self.need(";")
      x = replace(x, offset=offset, **self.attrs())
      self.need("]")
      if self.take("as"):
        alias = self.pop()
        if not alias.startswith("%") or alias in self.refs: raise ValueError(f"invalid view alias {alias!r}")
        self.refs[alias] = x
    return x

  def route(self, cls):
    args = []
    for f in fields(cls):
      self.key(f.name)
      if f.name.endswith("_xy"): v = self.items(self.expr)
      elif f.name in ("sources", "targets"): v = self.items(self.integer)
      elif f.name in ("count", "noc", "capacity", "depth"): v = self.integer()
      elif f.name == "single_root": v = self.boolean()
      else: v = self.expr()
      args.append(v)
    return cls(*args)

  def emit(self, scope, kind, src, dst, arg):
    role, origin = _role(kind, arg), ""
    if self.take("role"):
      self.need("=")
      role = None if self.take("None") else ROLES.index(self.pop())
    if self.take("@"):
      if self.tok.startswith('"'): origin = self.string()
      else:
        path = self.files[self.integer()]
        self.need(":")
        origin = path + ":" + self.pop()
    self.ops.append(Op(len(self.ops), kind, src, dst, arg, role, origin, scope))
    self.finish(len(scope) + int(kind in ("ELSE", "END")))

  def operation(self, scope):
    dst = ()
    if self.tok.startswith("%"):
      dst = (self.ref(scope),)
      self.need("=")
    fn = self.pop()
    if fn == "store_l1" and not dst:
      index, value = self.items(self.expr)
      self.key("to")
      return self.emit(scope, "COPY", (), (self.ref(),), Store(index, value))
    if fn not in _KINDS: raise ValueError(f"unknown operation {fn!r}")
    if fn == "splat":
      if not dst: raise ValueError("missing destination for splat")
      v, = self.items(self.expr)
      return self.emit(scope, "SFPU", (), dst, Scalar(v))
    kind, src = _KINDS[fn], self.items(self.ref)
    if fn == "barrier" and not dst: return self.emit(scope, kind, src, (), self.route(Barrier))
    if fn != "lanes" and (not src or (fn != "stack" and len(src) != {"mma": 3, "mul": 3, "add": 2, "sub": 2}.get(fn, 1))):
      raise ValueError(f"wrong arity for {fn}")
    if not dst:
      if fn not in ("pack", "write", "l1_copy"): raise ValueError(f"missing destination for {fn}")
      self.key("to")
      dst = (self.ref(),)
    if fn in _ROUTES:
      arg = self.route(_ROUTES[fn])
      if fn == "route":
        self.key("counter")
        dst += (self.ref(),)
    elif kind == "FPU":
      fidelity = None
      if self.tok == "fidelity":
        self.key("fidelity")
        fidelity = self.integer()
      arg = Matrix(fn, fidelity)
    elif fn == "pack":
      relu, add = self.take("relu"), None
      if self.tok == "add":
        self.key("add")
        add = self.expr()
      arg = (relu, add)
    elif fn == "lanes":
      arg = Lanes(self.lanes() if self.take("=>") else self.pop(), self.take("eval"))
      if self.tok == "pass":
        self.key("pass")
        arg = replace(arg, group=int(self.pop()))
    elif fn == "reduce": arg = Reduce(self.pop())
    elif fn == "stack": arg = Stack()
    elif fn == "sort_step": arg = Shuffle(fn, self.integer(), self.integer(), self.take("descending"))
    elif fn in _SHUFFLES: arg = Shuffle(fn, self.integer() if fn.startswith("shift") else 1)
    elif fn == "bcast":
      self.key("row")
      row = self.optional()
      self.key("col")
      arg = Bcast(row, self.optional())
    else: arg = fn
    self.emit(scope, kind, src, dst, arg)

  def block(self, scope):
    while self.tok and self.tok not in ("yield", "next"):
      if self.tok in ("loop", "if"): self.region(scope)
      else: self.operation(scope)

  def region(self, scope):
    i, fn = len(self.ops), self.pop()
    body = scope + (i,)
    if fn == "loop":
      name = self.pop()
      if name in self.values or not name.isidentifier(): raise ValueError(f"invalid loop index {name!r}")
      bounds = self.bounds() if self.tok == "[" else None
      self.need("in")
      bound = self.expr()
      idx = self.values[name] = node("index", (), i, *(bounds or (0, max(0, bound.vmax - 1))))
      self.need("carry")
      def pair():
        y = self.ref(body)
        self.need("=")
        return self.ref(), y
      pairs = self.items(pair)
      arity = len(pairs)
      initial = self.items(self.expr) if self.take("scalars") else ()
      for j in range(len(initial)): self.values[f"state{i}_{j}"] = state("state", (i, j))
      r = Region(i, bound, idx, initial, self.expr() if self.take("while") else None)
      self.emit(scope, "RANGE", tuple(x for x, _ in pairs), tuple(y for _, y in pairs), r)
    else:
      arity = 0
      r = Region(i, self.expr())
      self.emit(scope, "IF", (), (), r)
    self.block(body)
    if fn == "if" and self.take("yield"):
      yielded = self.items(self.ref)
      arity = len(yielded)
      self.emit(scope, "ELSE", yielded, (), r)
      self.need("else")
      self.finish(len(scope))
      self.block(scope + (~i,))
    self.need("next")
    src = self.items(self.ref)
    updates = self.items(self.expr) if self.take("scalars") else ()
    if len(updates) != len(r.scalars): raise ValueError("scalar carry arity mismatch")
    if updates: r = replace(r, scalars=updates)
    self.need("->")
    dst = self.items(lambda: self.ref(scope))
    if not len(src) == len(dst) == arity: raise ValueError("region arity mismatch")
    self.emit(scope, "END", src, dst, r)
    if fn == "loop":
      del self.values[name]
      for j in range(len(updates)):
        del self.values[f"state{i}_{j}"]
        self.values[f"result{i}_{j}"] = state("result", (i, j))

  def program(self):
    self.need("kernel")
    name = self.string()
    self.key("grid")
    if self.take("grid"):
      self.need("(")
      nums = []
      for _ in range(5):
        nums.append(self.integer())
        self.need(",")
      grid = Grid(*nums, self.string())
      self.need(")")
    else: grid = Grid.from_sku(self.pop())
    self.key("cores")
    cores = self.integer()
    self.key("return_count")
    count, limit = self.optional(), L1_END
    if self.tok == "l1_limit":
      self.key("l1_limit")
      limit = self.integer()
    self.finish()
    self.values = _specials(grid, cores)
    self.need("params")
    def scalar_param():
      if not self.tok.startswith("$"): raise ValueError("expected parameter name")
      return self.pop()[1:], *self.bounds()
    params = self.items(scalar_param)
    self.values.update(("$" + k, param(i, k, lo, hi)) for i, (k, lo, hi) in enumerate(params))
    self.finish()
    def header(key, fn):
      self.need(key)
      xs = self.items(fn)
      self.finish()
      return xs
    inputs, scratch, outputs = (header(k, lambda: self.ref(())) for k in ("inputs", "scratch", "outputs"))
    def update():
      out, inp = self.items(self.integer)
      return out, inp
    updates = header("updates", update)
    if self.tok == "consts":
      def const():
        name = const_name(self.pop())
        if name in self.temps: raise ValueError(f"duplicate constant {name}")
        self.need("=")
        dt = self.dtype()
        x, = self.items(self.literal)
        self.temps[name] = LConst(x, dt, name)
      header("consts", const)
    while self.take("source"):
      self.files.append(self.string())
      self.finish()
    self.block(())
    if self.tok: raise ValueError(f"unexpected {self.tok!r} outside region")
    return KernelProgram(name, grid, cores, inputs, outputs, tuple(self.ops), params=params, updates=updates,
                         scratch=scratch, return_count=count, l1_limit=limit)

def parse_uir(text: str) -> KernelProgram:
  """Read a UIR trace without running Python source or invoking the compiler."""
  parser = _Parser(text)
  try: return parser.program()
  except (ValueError, TypeError, ArithmeticError, LookupError) as e:
    raise ValueError(f"line {parser.lineno}, column {parser.col}: {e}") from None
