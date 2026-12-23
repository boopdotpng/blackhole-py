"""Lift real `tinybh.kernel.ir.Kernel`s into `tinybh.spec.UOp` and run static edge-precision audits."""
from __future__ import annotations
from math import prod
from tinybh.kernel.ir import (Copy, Elw, Fill, Kernel, LBinary, LCast, LConst, LRef, LSf, LUnary, LWhere, LaneExpr,
                              Loop, Mov, Mvmul, Pack, SRCA, SRCB, Sfpu, Unpack, When, ZeroDst, resolve_lowering)
from tinybh.kernel.sym import Const
from tinybh.spec.precision import EdgeStep, PrecisionReport, audit_steps
from tinybh.spec.uop import UOp, const, param, where

def _sfpu_ops(expr: LaneExpr) -> list[str]:
  ops: list[str] = []
  def walk(u: LaneExpr):
    if isinstance(u, LUnary):
      ops.append(u.op)
      walk(u.x)
    elif isinstance(u, LBinary):
      ops.append("exact")
      walk(u.a); walk(u.b)
    elif isinstance(u, LWhere):
      ops.append("exact")
      walk(u.cond); walk(u.t); walk(u.f)
    elif isinstance(u, LCast):
      walk(u.x)
    elif isinstance(u, LSf):
      ops.append("lut6" if u.op == "lut6" else "exact")
      for a in u.args: walk(a)
  walk(expr)
  return ops or ["exact"]

def kernel_steps(kernel: Kernel, nodes=None, resolved=None) -> tuple[EdgeStep, ...]:
  """Project a compiled or traced `Kernel` onto `Blackhole.Precision.GraphStep` hops."""
  if nodes is None: nodes = kernel.schedule()
  if resolved is None: resolved = resolve_lowering(kernel.name, nodes)

  def walk(block) -> tuple[EdgeStep, ...]:
    out: list[EdgeStep] = []
    for s in block:
      if isinstance(s, Loop):
        trips = int(s.n.vmax) if not isinstance(s.n, int) else s.n
        out.append(EdgeStep("loop", trips=max(1, trips), body=walk(s.body), label=s.var.name))
      elif isinstance(s, When):
        out.extend(walk(s.body))
      elif isinstance(s, Unpack):
        if s.dst is None:
          out.append(EdgeStep("unpack", src_dtype=s.src.dtype.name, dst_dtype=s.src.dtype.name, label=s.src.render()))
      elif isinstance(s, Mov):
        if isinstance(s.dst, int) and not isinstance(s.src, int):
          out.append(EdgeStep("movd2s", src_dtype=s.src.dtype.name, dst_dtype=s.src.dtype.name, label=s.src.render()))
      elif isinstance(s, (Mvmul, Elw)):
        r = resolved.get(s)
        sa = r.src_a_fmt.lower() if r and r.src_a_fmt else "bf16"
        # Map cfg DataFormat names back to canonical short names
        sa = {"float32": "f32", "tf32": "tf32", "float16_b": "bf16", "float16": "f16",
              "bfp8_b": "bfp8", "bfp4_b": "bfp4"}.get(sa, sa)
        out.append(EdgeStep("mvmul" if isinstance(s, Mvmul) else "elw",
                            src_dtype=sa, dst_dtype=s.dst.dtype.name, phases=s.phases, label=s.dst.render()))
      elif isinstance(s, Sfpu):
        for op in _sfpu_ops(s.expr):
          out.append(EdgeStep("sfpu", src_dtype="f32", dst_dtype=s.dst.dtype.name, sfpu_op=op, label=s.dst.render()))
      elif isinstance(s, Pack):
        out.append(EdgeStep("pack", src_dtype=s.src.dtype.name, dst_dtype=s.dst.dtype.name,
                            l1_acc=s.l1_acc is not False, label=s.dst.render()))
    return tuple(out)

  return walk(nodes)

def audit_kernel(kernel: Kernel, nodes=None, resolved=None) -> PrecisionReport:
  """Run static Blackhole edge-precision analysis on a real `Kernel`."""
  return audit_steps(kernel_steps(kernel, nodes=nodes, resolved=resolved))

# ---- Bottom-up lifter: real `Kernel` -> `tinybh.spec.UOp` ----

def _view_uop(v, env: dict, loop_env: dict[str, int]) -> UOp:
  """Resolve a strided `View` against `env[v.buf]` at concrete loop values."""
  base = env[v.buf]
  if v.shape == v.buf.shape and v.offset == Const(0): return base
  # Evaluate concrete element offset for constant/loop-bound slice views
  off = _eval_sym(v.offset, loop_env)
  # Map contiguous leading-axis slice (e.g. x[i], w[0, i]) directly to SHRINK + RESHAPE
  b_shape = v.buf.shape
  strides = []
  acc = 1
  for d in reversed(b_shape):
    strides.append(acc); acc *= d
  strides.reverse()
  if v.is_contiguous():
    rem = off
    bounds = []
    # Match trailing dimensions that equal v.shape
    tail = len(v.shape)
    prefix = len(b_shape) - tail
    if prefix >= 0 and b_shape[prefix:] == v.shape:
      for d, st in zip(b_shape[:prefix], strides[:prefix]):
        idx, rem = divmod(rem, st)
        bounds.append((idx, idx + 1))
      if rem == 0:
        for d in b_shape[prefix:]: bounds.append((0, d))
        return base.shrink(tuple(bounds)).reshape(v.shape)
  raise NotImplementedError(f"cannot lift non-prefix view {v.render()} (off={off})")

def _eval_sym(s, loop_env: dict[str, int]) -> int:
  return s if isinstance(s, int) else int(s.eval(loop_env))

def _lift_lane(expr: LaneExpr, env: dict, loop_env: dict[str, int], target_shape: tuple[int, ...]) -> UOp:
  if isinstance(expr, LConst): return const(expr.val, target_shape, expr.dtype.name)
  if isinstance(expr, LRef):
    if hasattr(expr.ref, "buf"): return _view_uop(expr.ref, env, loop_env)
    return const(_eval_sym(expr.ref, loop_env), target_shape, "i32")
  if isinstance(expr, LUnary):
    x = _lift_lane(expr.x, env, loop_env, target_shape)
    return {
      "neg": -x, "recip": x.recip(), "recip_fast": x.recip(), "trunc": x.trunc(),
      "exp": x.exp(), "exp_fast": x.exp(), "exp2": x.exp2(), "exp2_fast": x.exp2(),
      "log2": x.log2(), "sqrt": x.sqrt(), "rsqrt": x.rsqrt(), "rsqrt_fast": x.rsqrt(),
      "sigmoid": x.sigmoid(), "sigmoid_fast": x.sigmoid(), "tanh": x.tanh(), "tanh_fast": x.tanh(),
      "silu": x.silu(), "silu_fast": x.silu(),
    }[expr.op]
  if isinstance(expr, LBinary):
    a = _lift_lane(expr.a, env, loop_env, target_shape)
    b = _lift_lane(expr.b, env, loop_env, target_shape)
    return {
      "add": a + b, "sub": a - b, "mul": a * b, "max": a.maximum(b), "min": a.minimum(b),
      "lt": a < b, "eq": a.eq(b), "ne": a.ne(b),
    }[expr.op]
  if isinstance(expr, LWhere):
    c = _lift_lane(expr.cond, env, loop_env, target_shape)
    t = _lift_lane(expr.t, env, loop_env, target_shape)
    f = _lift_lane(expr.f, env, loop_env, target_shape)
    return where(c, t, f)
  if isinstance(expr, LCast):
    return _lift_lane(expr.x, env, loop_env, target_shape).cast(expr.dtype.name)
  raise NotImplementedError(f"unsupported LaneExpr in lifter: {type(expr).__name__}")

def lift_kernel(kernel: Kernel, param_uops: dict[str, UOp] | None = None) -> tuple[UOp, ...]:
  """Lift a traced single-core tiled `Kernel` directly into `tinybh.spec.UOp`s."""
  nodes = kernel.schedule()
  env: dict = {}
  param_uops = param_uops or {}
  for p in kernel.params:
    if hasattr(p, "shape") and not p.output:
      env[p] = param_uops[p.name] if p.name in param_uops else param(p.name or f"p{p.slot}", p.shape, p.dtype.name)

  def run(block, loop_env: dict[str, int]):
    for s in block:
      if isinstance(s, Loop):
        trips = _eval_sym(s.n, loop_env)
        for i in range(trips):
          run(s.body, {**loop_env, s.var.name: i})
      elif isinstance(s, Copy):
        env[s.dst.buf] = _view_uop(s.src, env, loop_env)
      elif isinstance(s, Unpack):
        v = _view_uop(s.src, env, loop_env)
        if s.transpose: v = v.T
        if s.dst is not None: env[s.dst.buf] = v
        else: env[SRCB if s.unit else SRCA] = v
      elif isinstance(s, Mov):
        v = env[s.src] if isinstance(s.src, int) else _view_uop(s.src, env, loop_env)
        if isinstance(s.dst, int): env[s.dst] = v
        else: env[s.dst.buf] = v
      elif isinstance(s, ZeroDst):
        env[s.dst.buf] = const(0.0, s.dst.shape, s.dst.dtype.name)
      elif isinstance(s, Fill):
        env[s.dst.buf] = const(s.value, s.dst.shape, s.dst.dtype.name)
      elif isinstance(s, Mvmul):
        if s.pool: raise NotImplementedError("lift_kernel does not yet lift GMPOOL")
        # Hardware MVMUL computes SrcB @ SrcA (lhs=SrcB, rhs=SrcA)
        a, b = env[SRCA], env[SRCB]  # a: (na, 16, 16), b: (nb, r, 16)
        na, nb, r = int(prod(a.shape[:-2])), int(prod(b.shape[:-2])), int(b.shape[-2])
        b2 = b.reshape(nb, r, 16)
        a2 = a.reshape(na, 16, 16)
        # Broadcast batched matmul: (nb, 1, r, 16) @ (1, na, 16, 16) -> (nb, na, r, 16) -> s.dst.shape
        prod_u = (b2.reshape(nb, 1, r, 16) @ a2.reshape(1, na, 16, 16)).reshape(s.dst.shape)
        env[s.dst.buf] = env[s.dst.buf] + prod_u
      elif isinstance(s, Sfpu):
        if s.reduce:
          x = _lift_lane(s.expr, env, loop_env, s.dst.shape)
          res = x.sum(s.axis, keepdim=True) if s.reduce == "add" else x.max(s.axis, keepdim=True)
          env[s.dst.buf] = res.expand(*s.dst.shape)
        else:
          env[s.dst.buf] = _lift_lane(s.expr, env, loop_env, s.dst.shape)
      elif isinstance(s, Pack):
        v = _view_uop(s.src, env, loop_env)
        if s.relu is True: v = v.relu()
        v = v.cast(s.dst.dtype.name)
        env[s.dst.buf] = (env[s.dst.buf] + v) if s.l1_acc is True else v

  run(nodes, {})
  return tuple(env[b] for b in kernel.outputs)
