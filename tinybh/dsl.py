"""Python-AST frontend (`@kernel`) compiling structured Python to `tinygrad.renderer.tt` Layer 1/2 UOps.

Write natural Python (`for i in range(n):`, `if cond:`, `d[:] = 0`, `d += mvmul(w, x)`, `y[i] = out`, `a if c else b`,
`==`/`!=` on UOps) with zero manual `UOp.range` IDs, `.after()`, `.end()`, or `outer=` plumbing.
"""
from __future__ import annotations
import ast, functools, inspect, itertools, textwrap
from typing import Any, Callable
from tinybh import dtypes
from tinybh.dtype import AddrSpace, DType
from tinybh.renderer import tt as _tt
from tinybh.renderer.tt import (BRISC, MATH, NCRISC, PACK, UNPACK, Broadcast, Seq, SfpuFormat, addr, bfp, config, config_dyn, coord,
                                  core_id, core_x, core_y, dst as _tt_dst, dst_bcast, dst_bitcast, dst_reduce, dyn, elwadd, elwmul, elwsub,
                                  first, kernel as _tt_kernel, kernel_5risc, l1 as _tt_l1, load_lreg, load_uir, mcast, mcast_col, mcast_row,
                                  mvmul, native, pack, put, raw_rv32, raw_tensix, relu, run_kernel, scalar, send, sfpmacro, sfpu, share,
                                  tileize, tiles, transpose, tx, when)
from tinybh.uop.ops import Ops, UOp

class _Unroll:
  """Marker for explicit compile-time Python unrolling: `for i in unroll(n):`."""
  def __init__(self, it): self.it = range(it) if isinstance(it, int) else it
def unroll(it) -> _Unroll: return _Unroll(it)

class _PendingAcc:
  """Marker returned by `mvmul(a, b)` / `elwadd(a, b)` when used with `d += ...`."""
  def __init__(self, op:Callable, args:tuple, kwargs:dict): self.op, self.args, self.kwargs = op, args, kwargs

def _mvmul_dsl(srca:UOp, srcb:UOp, acc:UOp|None=None, phases:int=0):
  if acc is None: return _PendingAcc(mvmul, (srca, srcb), {"phases": phases})
  return mvmul(srca, srcb, acc, phases)

def _elw_dsl(op:Callable):
  def fn(a:UOp, b:UOp, acc:UOp|None=None, **kw):
    if acc is None: return _PendingAcc(op, (a, b), kw)
    return op(a, b, acc, **kw)
  return fn

def _alloc_or_put(alloc_fn:Callable, *args, **kw) -> tuple[UOp, UOp|None]:
  """Allow both `l1(4, dtype=bf16, depth=2)` (alloc) and `l1(val, depth=2)` (alloc matching val + store)."""
  if args and isinstance(args[0], UOp):
    val = args[0]
    shape = val.shape
    kw.setdefault("dtype", val.dtype)
    kw.setdefault("rows", int(shape[-2]))
    buf = alloc_fn(*(int(s) for s in shape[:-2]), *args[1:], **kw)
    return buf, val
  return alloc_fn(*args, **kw), None

def _base_buf(u:UOp) -> UOp:
  while u.op in (Ops.AFTER, Ops.RESHAPE, Ops.SHRINK, Ops.INDEX, Ops.BITCAST): u = u.src[0]
  return u

def _is_buf(v:Any) -> bool:
  return isinstance(v, UOp) and v.addrspace in (AddrSpace.LOCAL, AddrSpace.REG) and _base_buf(v).op is Ops.ALLOC

def _attach_after(u:UOp, deps:tuple[UOp, ...]) -> UOp:
  if not deps: return u
  return u.after(*deps)

def _mutated_names(stmts:list[ast.stmt]) -> set[str]:
  """Names of local variables written (via `x = ...`, `x[...] = ...`, or `x += ...`) inside `stmts`."""
  out:set[str] = set()
  def walk(s:ast.stmt):
    if isinstance(s, ast.Assign):
      for t in s.targets:
        if isinstance(t, ast.Name): out.add(t.id)
        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name): out.add(t.value.id)
    elif isinstance(s, ast.AugAssign):
      if isinstance(s.target, ast.Name): out.add(s.target.id)
      elif isinstance(s.target, ast.Subscript) and isinstance(s.target.value, ast.Name): out.add(s.target.value.id)
    elif isinstance(s, (ast.For, ast.If)):
      for b in s.body + s.orelse: walk(b)
  for s in stmts: walk(s)
  return out

# Default builtins available inside `@kernel` bodies (can be shadowed by globals/closures).
_DSL_BUILTINS: dict[str, Any] = {
  "UNPACK": UNPACK, "MATH": MATH, "PACK": PACK, "BRISC": BRISC, "NCRISC": NCRISC,
  "Broadcast": Broadcast, "SfpuFormat": SfpuFormat, "Seq": Seq,
  "dtypes": dtypes, "f32": dtypes.float32, "bf16": dtypes.bfloat16, "f16": dtypes.float16, "i32": dtypes.int32, "u16": dtypes.uint16,
  "core_id": core_id, "core_x": core_x, "core_y": core_y, "coord": coord,
  "mcast": mcast, "mcast_row": mcast_row, "mcast_col": mcast_col,
  "tiles": tiles, "mvmul": _mvmul_dsl, "elwadd": _elw_dsl(elwadd), "elwsub": _elw_dsl(elwsub), "elwmul": _elw_dsl(elwmul),
  "transpose": transpose, "bfp": bfp, "tileize": tileize, "pack": pack, "first": first,
  "share": share, "send": send, "load_lreg": load_lreg, "sfpu": sfpu, "sfpmacro": sfpmacro, "relu": relu,
  "dst_reduce": dst_reduce, "dst_bcast": dst_bcast, "dst_bitcast": dst_bitcast,
  "raw_tensix": raw_tensix, "raw_rv32": raw_rv32, "scalar": scalar, "addr": addr, "native": native,
  "config": config, "config_dyn": config_dyn, "tx": tx, "dyn": dyn,
  "unroll": unroll, "range": range, "min": min, "max": max, "abs": abs, "len": len, "int": int, "float": float, "bool": bool,
  "tuple": tuple, "list": list, "zip": zip, "enumerate": enumerate, "True": True, "False": False, "None": None,
}

class _Compiler:
  def __init__(self, fn_ast:ast.FunctionDef, base_env:dict[str, Any]):
    self.fn_ast = fn_ast
    self.base_env = base_env
    self.range_ids = itertools.count(0)
    self.gates: list[UOp] = []
    self.loops: list[UOp] = []
    self.effects: list[UOp] = []

  def compile(self, param_uops:tuple[UOp, ...]) -> UOp:
    env = dict(self.base_env)
    args = [a.arg for a in self.fn_ast.args.args]
    if len(args) != len(param_uops):
      raise TypeError(f"{self.fn_ast.name}() expects {len(args)} params ({', '.join(args)}), got {len(param_uops)}")
    for name, u in zip(args, param_uops): env[name] = u
    env["l1"] = self._make_alloc(_tt_l1)
    env["dst"] = self._make_alloc(_tt_dst)
    ret = self._exec_block(self.fn_ast.body, env)
    if ret is not None: return ret
    if not self.effects: raise ValueError(f"@kernel {self.fn_ast.name}: kernel produced no stores")
    return self.effects[0] if len(self.effects) == 1 else UOp.group(*self.effects)

  def _make_alloc(self, alloc_fn:Callable):
    def fn(*args, **kw):
      buf, val = _alloc_or_put(alloc_fn, *args, **kw)
      if val is None: return buf
      # `l1(val, depth=...)` / `dst(val, ...)`: attach enclosing gates/prev only when needed
      target = _attach_after(buf, tuple(self.gates))
      st = target.store(val)
      return buf.after(st)
    return fn

  def _exec_block(self, stmts:list[ast.stmt], env:dict[str, Any]) -> UOp|None:
    prev_effects_start = len(self.effects)
    for s in stmts:
      if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str): continue
      if isinstance(s, ast.Pass): continue
      if isinstance(s, ast.Return):
        return self._eval(s.value, env) if s.value is not None else None
      if isinstance(s, ast.Assign):
        self._exec_assign(s, env)
      elif isinstance(s, ast.AugAssign):
        self._exec_augassign(s, env)
      elif isinstance(s, ast.For):
        self._exec_for(s, env)
      elif isinstance(s, ast.If):
        ret = self._exec_if(s, env)
        if ret is not None: return ret
      elif isinstance(s, ast.Expr):
        val = self._eval(s.value, env)
        if isinstance(val, UOp) and val.op in (Ops.STORE, Ops.END, Ops.GROUP): self.effects.append(val)
      elif isinstance(s, ast.Assert):
        cond = self._eval(s.test, env)
        msg = self._eval(s.msg, env) if s.msg is not None else ""
        assert cond, msg
      else:
        raise SyntaxError(f"@kernel unsupported statement {type(s).__name__} at line {s.lineno}")
    _ = prev_effects_start
    return None

  def _store_target(self, target_node:ast.expr, env:dict[str, Any]) -> tuple[UOp, str|None, UOp|None]:
    """Returns `(store_dest_uop, buf_var_name_if_local_or_dst, raw_buf_uop)`."""
    if isinstance(target_node, ast.Name):
      cur = env[target_node.id]
      return cur, target_node.id if _is_buf(cur) else None, cur if _is_buf(cur) else None
    if isinstance(target_node, ast.Subscript):
      if isinstance(target_node.slice, ast.Slice) and target_node.slice.lower is None and target_node.slice.upper is None:
        return self._store_target(target_node.value, env)
      base_val = self._eval(target_node.value, env)
      idx = self._eval_slice(target_node.slice, env)
      indexed = base_val[idx]
      bname = target_node.value.id if isinstance(target_node.value, ast.Name) and _is_buf(base_val) else None
      return indexed, bname, base_val if bname is not None else None
    raise SyntaxError(f"@kernel unsupported store target {ast.dump(target_node)}")

  def _emit_store(self, dest:UOp, val:Any, bname:str|None, raw_buf:UOp|None, env:dict[str, Any], force_outer:bool=False):
    if isinstance(val, (int, float)):
      val = UOp.const(float(val) if dtypes.is_float(dest.dtype) else int(val), dest.dtype).expand(dest.shape)
    deps: list[UOp] = list(self.gates)
    if force_outer: deps = [*self.loops, *deps]
    # preserve sequential order on independent side-effect stores inside a block when no data-flow edge connects them
    target = _attach_after(dest, tuple(dict.fromkeys(deps)))
    st = target.store(val)
    if bname is not None and raw_buf is not None:
      env[bname] = raw_buf.after(st)
      # only record as a block effect if inside a loop/gate or not strictly consumed via env (DRAM stores are always effects)
    if dest.addrspace is AddrSpace.GLOBAL or bname is None:
      self.effects.append(st)
    else:
      self.effects.append(st)

  def _exec_assign(self, s:ast.Assign, env:dict[str, Any]):
    if len(s.targets) != 1: raise SyntaxError(f"@kernel chained assign not supported at line {s.lineno}")
    tgt = s.targets[0]
    if isinstance(tgt, (ast.Tuple, ast.List)):
      val = self._eval(s.value, env)
      for sub, v in zip(tgt.elts, val):
        if not isinstance(sub, ast.Name): raise SyntaxError(f"@kernel unpack target must be name at line {s.lineno}")
        env[sub.id] = v
      return
    if isinstance(tgt, ast.Subscript):
      dest, bname, raw_buf = self._store_target(tgt, env)
      val = self._eval(s.value, env)
      is_zero_fill = isinstance(val, (int, float)) and val == 0
      self._emit_store(dest, val, bname, raw_buf, env, force_outer=is_zero_fill)
      return
    if isinstance(tgt, ast.Name):
      val = self._eval(s.value, env)
      # In-place update of an existing Dst/L1 buffer: `d = relu(d)` / `d = sfpu(..., d)` / `d = mvmul(w, x, d)`
      if tgt.id in env and _is_buf(env[tgt.id]) and isinstance(val, UOp) and val.op is Ops.CALL and val.body.op is Ops.NATIVE:
        cur = env[tgt.id]
        self._emit_store(cur, val, tgt.id, cur, env)
        return
      env[tgt.id] = val
      return
    raise SyntaxError(f"@kernel unsupported assign target at line {s.lineno}")

  def _exec_augassign(self, s:ast.AugAssign, env:dict[str, Any]):
    if not isinstance(s.op, ast.Add): raise SyntaxError(f"@kernel only `+=` is supported for augmented assign at line {s.lineno}")
    dest, bname, raw_buf = self._store_target(s.target, env)
    rhs = self._eval(s.value, env)
    if isinstance(rhs, _PendingAcc):
      kw = dict(rhs.kwargs)
      if rhs.op in (elwadd, elwsub): kw.setdefault("add", True)
      val = rhs.op(*rhs.args, dest, **kw)
    elif isinstance(rhs, UOp):
      val = elwadd(rhs, rhs, dest, add=True) if rhs.addrspace is AddrSpace.LOCAL else rhs
    else:
      raise TypeError(f"@kernel unsupported `+=` rhs {type(rhs).__name__} at line {s.lineno}")
    self._emit_store(dest, val, bname, raw_buf, env)

  def _exec_for(self, s:ast.For, env:dict[str, Any]):
    if s.orelse: raise SyntaxError(f"@kernel `for ... else` not supported at line {s.lineno}")
    if not isinstance(s.target, ast.Name): raise SyntaxError(f"@kernel loop target must be a variable name at line {s.lineno}")
    it = self._eval(s.iter, env)
    if isinstance(it, _Unroll):
      for v in it.it:
        env[s.target.id] = v
        self._exec_block(s.body, env)
      return
    if isinstance(it, range):
      if it.start != 0 or it.step != 1: raise ValueError(f"@kernel hardware `range` must start at 0 with step 1, got {it}")
      n: int|UOp = it.stop
    elif isinstance(it, tuple) and len(it) == 2 and it[0] == "__range__":
      n = it[1]
    else:
      raise TypeError(f"@kernel `for` expects `range(n)` or `unroll(...)`, got {type(it).__name__} at line {s.lineno}")

    r = UOp.range(n, next(self.range_ids))
    mut = _mutated_names(s.body)
    # Capture pre-loop buffer bases for mutated buffers and attach `r` so linearizer keeps in-place updates inside `r`
    pre_bufs: dict[str, UOp] = {}
    for name in mut:
      if name in env and _is_buf(env[name]):
        pre_bufs[name] = env[name]
        env[name] = env[name].after(r)
    # Also attach any pre-loop pending effects in outer scope? No, dataflow on `env` handles buffer ordering cleanly.
    prev_var = env.get(s.target.id, _MISSING)
    env[s.target.id] = r
    eff_start = len(self.effects)
    self.loops.append(r)
    try:
      self._exec_block(s.body, env)
    finally:
      self.loops.pop()
    body_effs = self.effects[eff_start:]
    del self.effects[eff_start:]
    if prev_var is _MISSING: env.pop(s.target.id, None)
    else: env[s.target.id] = prev_var
    if not body_effs: return
    # Keep only leaf effects not already dominated by later effects in the same loop (e.g. a zero-store already in `d.after(zero)`)
    used_in_body = {u for e in body_effs for u in e.toposort() if u is not e}
    leaves = [e for e in body_effs if e not in used_in_body]
    ended = [e.end(r) for e in leaves]
    grp = ended[0] if len(ended) == 1 else UOp.group(*ended)
    for name, pre in pre_bufs.items():
      # Update buffer variable to point after the loop's ended stores so post-loop readers see the finished value
      env[name] = pre.after(grp)
    self.effects.append(grp)

  def _exec_if(self, s:ast.If, env:dict[str, Any]) -> UOp|None:
    cond = self._eval(s.test, env)
    if not isinstance(cond, UOp):
      branch = s.body if cond else s.orelse
      return self._exec_block(branch, env) if branch else None
    def run_gated(c:UOp, body:list[ast.stmt]):
      g = when(c, slot=next(self.range_ids))
      mut = _mutated_names(body)
      pre_bufs = {name: env[name] for name in mut if name in env and _is_buf(env[name])}
      for name, pre in pre_bufs.items(): env[name] = pre.after(g)
      eff_start = len(self.effects)
      self.gates.append(g)
      try:
        self._exec_block(body, env)
      finally:
        self.gates.pop()
      body_effs = self.effects[eff_start:]
      del self.effects[eff_start:]
      if not body_effs: return
      used_in_body = {u for e in body_effs for u in e.toposort() if u is not e}
      leaves = [e for e in body_effs if e not in used_in_body]
      ended = [e.end(g) for e in leaves]
      grp = ended[0] if len(ended) == 1 else UOp.group(*ended)
      for name, pre in pre_bufs.items(): env[name] = pre.after(grp)
      self.effects.append(grp)
    run_gated(cond, s.body)
    if s.orelse: run_gated(cond.logical_not(), s.orelse)
    return None

  def _eval_slice(self, node:ast.expr, env:dict[str, Any]) -> Any:
    if isinstance(node, ast.Tuple): return tuple(self._eval_slice(e, env) for e in node.elts)
    if isinstance(node, ast.Slice):
      return slice(self._eval(node.lower, env) if node.lower else None,
                   self._eval(node.upper, env) if node.upper else None,
                   self._eval(node.step, env) if node.step else None)
    return self._eval(node, env)

  def _eval(self, node:ast.expr, env:dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node, ast.Name):
      if node.id not in env: raise NameError(f"@kernel undefined name '{node.id}' at line {node.lineno}")
      return env[node.id]
    if isinstance(node, ast.Attribute): return getattr(self._eval(node.value, env), node.attr)
    if isinstance(node, ast.Tuple): return tuple(self._eval(e, env) for e in node.elts)
    if isinstance(node, ast.List): return [self._eval(e, env) for e in node.elts]
    if isinstance(node, ast.Subscript):
      return self._eval(node.value, env)[self._eval_slice(node.slice, env)]
    if isinstance(node, ast.UnaryOp):
      v = self._eval(node.operand, env)
      if isinstance(node.op, ast.USub): return -v
      if isinstance(node.op, ast.UAdd): return +v
      if isinstance(node.op, ast.Invert): return ~v
      if isinstance(node.op, ast.Not): return v.logical_not() if isinstance(v, UOp) else (not v)
    if isinstance(node, ast.BinOp):
      a, b = self._eval(node.left, env), self._eval(node.right, env)
      return _BINOPS[type(node.op)](a, b)
    if isinstance(node, ast.BoolOp):
      vals = [self._eval(v, env) for v in node.values]
      if any(isinstance(v, UOp) for v in vals):
        return functools.reduce((lambda a, b: a & b) if isinstance(node.op, ast.And) else (lambda a, b: a | b), vals)
      return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.Compare):
      left = self._eval(node.left, env)
      res: Any = None
      for op, comp in zip(node.ops, node.comparators):
        right = self._eval(comp, env)
        if isinstance(left, UOp) or isinstance(right, UOp):
          if isinstance(op, ast.Eq): c = left.eq(right) if isinstance(left, UOp) else right.eq(left)
          elif isinstance(op, ast.NotEq): c = left.ne(right) if isinstance(left, UOp) else right.ne(left)
          else: c = _CMPOPS[type(op)](left, right)
        else: c = _CMPOPS[type(op)](left, right)
        res = c if res is None else (res & c if isinstance(res, UOp) or isinstance(c, UOp) else res and c)
        left = right
      return res
    if isinstance(node, ast.IfExp):
      cond = self._eval(node.test, env)
      if isinstance(cond, UOp): return cond.where(self._eval(node.body, env), self._eval(node.orelse, env))
      return self._eval(node.body, env) if cond else self._eval(node.orelse, env)
    if isinstance(node, ast.Lambda):
      # Evaluate lambda cleanly in current env (e.g. `sfpu(lambda v: v.maximum(0.0), d)`)
      arg_names = [a.arg for a in node.args.args]
      return lambda *largs: self._eval(node.body, {**env, **dict(zip(arg_names, largs))})
    if isinstance(node, ast.Call):
      fn = self._eval(node.func, env)
      args = []
      for a in node.args:
        if isinstance(a, ast.Starred): args.extend(self._eval(a.value, env))
        else: args.append(self._eval(a, env))
      kw: dict[str, Any] = {}
      for k in node.keywords:
        if k.arg is None: kw.update(self._eval(k.value, env))
        else: kw[k.arg] = self._eval(k.value, env)
      # Support `range(symbolic_uop)` inside `for i in range(kv_len):`
      if fn is range and len(args) == 1 and isinstance(args[0], UOp): return ("__range__", args[0])
      return fn(*args, **kw)
    raise SyntaxError(f"@kernel unsupported expression {type(node).__name__} at line {node.lineno}")

_MISSING = object()
_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
  ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
  ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
  ast.LShift: lambda a, b: a << b, ast.RShift: lambda a, b: a >> b,
  ast.BitAnd: lambda a, b: a & b, ast.BitOr: lambda a, b: a | b, ast.BitXor: lambda a, b: a ^ b,
}
_CMPOPS: dict[type, Callable[[Any, Any], Any]] = {
  ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
  ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
  ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
  ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b,
  ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}

def _capture_env(fn:Callable) -> dict[str, Any]:
  env = dict(_DSL_BUILTINS)
  env.update(fn.__globals__)
  if fn.__closure__:
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
      try: env[name] = cell.cell_contents
      except ValueError: pass
  return env

def dsl_kernel(cores:int|str|Callable[..., int|UOp]=138, name:str|None=None) -> Callable[[Callable], Callable[..., UOp]]:
  """Decorator compiling a Python function AST into a `tinygrad.renderer.tt` Layer 1 kernel builder."""
  def deco(fn:Callable) -> Callable[..., UOp]:
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    fn_ast = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    kname = name or fn.__name__
    arg_names = [a.arg for a in fn_ast.args.args]
    cores_arg: int|Callable[..., int|UOp]
    if isinstance(cores, str):
      idx = arg_names.index(cores)
      cores_arg = lambda *ps, _i=idx: ps[_i]
    else:
      cores_arg = cores
    base_env = _capture_env(fn)
    def build(*params:UOp) -> UOp:
      return _Compiler(fn_ast, base_env).compile(params)
    return _tt_kernel(kname, build, cores_arg)
  return deco

kernel = dsl_kernel
