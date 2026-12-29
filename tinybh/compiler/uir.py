"""Structured text printer for a trace-stage KernelProgram."""
from __future__ import annotations
import json, math, struct
from collections import Counter
from dataclasses import fields
from fractions import Fraction

from tinygrad.dtype import dtypes
from tinybh.runtime.abi import L1_END
from tinybh.runtime.grid import SKUS
from .ir import (
  BRISC, MATH, NCRISC, PACK, ROLES, UNPACK, Barrier, Bcast, Gather, KernelProgram, Lanes, Matrix, MemRef, Multicast, Pack, Pop, Port, Push,
  Reduce, Region, RemoteRead, Route, Scalar, Send, Shuffle, Stack, Store, Val, alu, node, op_load_refs, param, state, val,
)
from .sfpu import LBinary, LCast, LConst, LParam, LSf, LUnary, LWhere, LaneExpr, iter_lane

_PREC = {s: i for i, group in enumerate(("== != <", "|", "^", "&", "<< >>", "+ -", "* // %"), 1) for s in group.split()}
_SOP = dict(zip("eq ne slt or xor and sll sra add sub mul div rem".split(), _PREC))
_LOP = {**_SOP, "lt": "<", "shl": "<<", "shr": ">>"}
del _LOP["slt"], _LOP["sll"], _LOP["sra"], _LOP["div"], _LOP["rem"]
_ROUTES = {Multicast: "mcast", Send: "send", Gather: "gather", RemoteRead: "remote_read", Barrier: "barrier", Route: "route",
           Push: "push", Pop: "pop"}
_ROLES = {"DMA": NCRISC, "COMM": NCRISC, "SCALAR": BRISC, "UNPACK": UNPACK, "FPU": MATH, "SFPU": MATH, "PACK": PACK}

def _tuple(xs, left="(", right=")"): return left + ", ".join(map(str, xs)) + right

def _infix(symbol, a, b, outer, fmt):
  level = _PREC[symbol]
  s = f"{fmt(a, level)} {symbol} {fmt(b, level + 1)}"
  return f"({s})" if level < outer else s

def _lane_type(op, a): return dtypes.bool if op in ("eq", "lt", "ne") else a.dtype

def _f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

def _literal(x):
  if type(x) is not float: return repr(x)
  if not math.isfinite(x): return f"bits(0x{struct.pack('>d', x).hex()})"
  try: short = next(s for n in range(1, 10) if _f32(float(s := f"{x:.{n}g}")) == _f32(x))
  except (StopIteration, OverflowError): return repr(x)
  if "e" not in short and "." not in short: short += ".0"
  ratio = Fraction(x).limit_denominator(4096)
  if (len(short.lstrip("-0.").replace(".", "")) > 6 and ratio.denominator > 1 and abs(ratio.numerator) <= 16
      and _f32(ratio.numerator / ratio.denominator) == _f32(x)):
    return f"{ratio.numerator}/{ratio.denominator}"
  return short

def _lanes(root, uses, names):
  bindings = []
  def fmt(u, outer=0):
    if u in names: return names[u]
    dt = u.dtype.name
    match u:
      case LConst(x): return f"{dt}({_literal(x)})"
      case LParam(i): return f"x{i}:{dt}"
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
  return BRISC if arg == "read" or isinstance(arg, (RemoteRead, Pop)) else _ROLES.get(kind)

def _attrs(x, base=None):
  if base is None: base = MemRef(-1, "", (), x.dtype, block=x.face)
  opts = [k if k == "row_major" else f"{k}={v}" for k in ("rows", "valid", "block", "depth", "pitch", "row_pitch", "row_major")
          if (v := getattr(x, k)) != getattr(base, k)]
  return " " + " ".join(opts) if opts else ""

class _Printer:
  def __init__(self, p):
    self.values = _specials(p.grid, p.cores)
    self.values.update(("$" + k, param(i, k, lo, hi)) for i, (k, lo, hi) in enumerate(p.params))
    self.refs, self.aliases, self.files = {}, {}, {}
    self.uses = Counter(id(x) for o in p.ops for x in (*o.src, *o.dst, *op_load_refs(o)))
    roots = [o.arg.fn for o in p.ops if isinstance(o.arg, Lanes) and isinstance(o.arg.fn, LaneExpr)]
    self.lane_names, self.lane_uses = {}, Counter(roots)
    for u in {u for root in roots for u in iter_lane(root)}: self.lane_uses.update(u.children())
    for o in p.ops:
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
    if inferred is x and op in _SOP: return _infix(_SOP[op], args[0], args[1], outer, self.scalar)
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
      assert isinstance(a, Region) and a.index is not None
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
        rhs = _ROUTES[type(a)] + src + self.attrs(a)
        if isinstance(a, Route): rhs += " counter=" + self.ref(o.dst[1])
      case Matrix(kind, fidelity, bcast, row):
        rhs = kind + src + (f" fidelity={fidelity}" if fidelity is not None else "") + (f" bcast={bcast}" if bcast else "") + (f" row={row}" if row else "")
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
      case Pack(relu, add, mask, fill):
        rhs = "pack" + src + (" to=" + self.ref(dst) if target else "")
        if relu is True: rhs += " relu"
        elif relu: rhs += f" relu={_literal(relu)}"
        if add is not None: rhs += " add=" + self.scalar(add)
        if mask is not None: rhs += f" mask={mask}" + (" fill=-inf" if fill != 0.0 else "")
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
  grid = g.sku if SKUS.get(g.sku) == g else "grid" + _tuple((g.cols, g.rows, g.banks, hex(g.eth_mask), json.dumps(g.sku)))
  header = f"kernel {json.dumps(p.name)} grid={grid} cores={p.cores} return_count={p.return_count}"
  if p.l1_limit != L1_END: header += f" l1_limit={p.l1_limit}"
  lines = [header, "params " + _tuple(f"${k}[{lo}, {hi}]" for k, lo, hi in p.params)]
  for key, xs, prefix in (("inputs", p.inputs, "in"), ("scratch", p.scratch, "buf"), ("outputs", p.outputs, "out")):
    lines.append(key + " " + _tuple(fmt.define(x, prefix=prefix) for x in xs))
  lines.append("updates " + _tuple(_tuple(pair) for pair in p.updates))
  body = list(fmt.body(p.ops, origins))
  return "\n".join([*lines, *("source " + json.dumps(f) for f in fmt.files), "", *body, ""])
