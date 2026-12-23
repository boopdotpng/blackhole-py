"""Lift real `tinybh.kernel.ir.Kernel`s into `tinybh.spec.UOp` and run static edge-precision audits."""
from __future__ import annotations
from math import prod
from tinybh.kernel.ir import (Copy, Elw, Fill, Kernel, LBinary, LCast, LConst, LRef, LSf, LUnary, LWhere, LaneExpr,
                              Mov, Mvmul, Pack, SRCA, SRCB, Scope, Sfpu, Transpose, Unpack, ZeroDst, infer_releases,
                              resolve_lowering)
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
  """Project a Choreography or lowered `Kernel` onto `Blackhole.Precision.GraphStep` hops."""
  if nodes is None: nodes = kernel.verify()
  if resolved is None: resolved = resolve_lowering(kernel.name, infer_releases(nodes))

  def walk(block) -> tuple[EdgeStep, ...]:
    out: list[EdgeStep] = []
    for s in block:
      if isinstance(s, Scope) and s.is_loop:
        out.append(EdgeStep("loop", trips=max(1, s.trips), body=walk(s.body), label=s.var.name))
      elif isinstance(s, Scope):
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
    if expr.bitcast: raise NotImplementedError("lift_kernel does not lift bitcast")
    return _lift_lane(expr.x, env, loop_env, target_shape).cast(expr.dtype.name)
  raise NotImplementedError(f"unsupported LaneExpr in lifter: {type(expr).__name__}")

def lift_kernel(kernel: Kernel, param_uops: dict[str, UOp] | None = None) -> tuple[UOp, ...]:
  """Lift a single-core Choreography `Kernel` directly into `tinybh.spec.UOp`s (fail-closed)."""
  nodes = kernel.verify()
  env: dict = {}
  param_uops = param_uops or {}
  for p in kernel.params:
    if hasattr(p, "shape") and not p.output:
      env[p] = param_uops[p.name] if p.name in param_uops else param(p.name or f"p{p.slot}", p.shape, p.dtype.name)

  def write_full(dst, val: UOp):
    if dst.shape != dst.buf.shape or dst.offset != Const(0):
      raise NotImplementedError(f"lift_kernel does not yet lift partial write {dst.render()}")
    env[dst.buf] = val

  def run(block, loop_env: dict[str, int]):
    for s in block:
      if isinstance(s, Scope):
        if s.is_guard: raise NotImplementedError(f"lift_kernel does not yet lift guard {s.cond.render()}")
        trips = _eval_sym(s.n, loop_env)
        for i in range(trips):
          run(s.body, {**loop_env, s.var.name: i})
      elif isinstance(s, Copy):
        if s.route is not None: raise NotImplementedError(f"lift_kernel does not yet lift routed Copy ({s.route})")
        write_full(s.dst, _view_uop(s.src, env, loop_env))
      elif isinstance(s, Unpack):
        if s.tileize: raise NotImplementedError("lift_kernel does not yet lift tileize Unpack")
        v = _view_uop(s.src, env, loop_env)
        if s.transpose: v = v.T
        if s.dst is not None: write_full(s.dst, v)
        else: env[SRCB if s.unit else SRCA] = v
      elif isinstance(s, Transpose):
        env[SRCB] = env[SRCB].T
      elif isinstance(s, Mov):
        if s.bcast: raise NotImplementedError("lift_kernel does not yet lift broadcast Mov")
        v = env[s.src] if isinstance(s.src, int) else _view_uop(s.src, env, loop_env)
        if isinstance(s.dst, int): env[s.dst] = v
        else: write_full(s.dst, v)
      elif isinstance(s, ZeroDst):
        write_full(s.dst, const(0.0, s.dst.shape, s.dst.dtype.name))
      elif isinstance(s, Fill):
        write_full(s.dst, const(s.value, s.dst.shape, s.dst.dtype.name))
      elif isinstance(s, Mvmul):
        if s.pool or s.bcast: raise NotImplementedError("lift_kernel does not yet lift GMPOOL or Mvmul bcast")
        # Hardware MVMUL computes SrcB @ SrcA (lhs=SrcB, rhs=SrcA)
        a, b = env[SRCA], env[SRCB]  # a: (na, 16, 16), b: (nb, r, 16)
        na, nb, r = int(prod(a.shape[:-2])), int(prod(b.shape[:-2])), int(b.shape[-2])
        b2 = b.reshape(nb, r, 16)
        a2 = a.reshape(na, 16, 16)
        # Broadcast batched matmul: (nb, 1, r, 16) @ (1, na, 16, 16) -> (nb, na, r, 16) -> s.dst.shape
        prod_u = (b2.reshape(nb, 1, r, 16) @ a2.reshape(1, na, 16, 16)).reshape(s.dst.shape)
        write_full(s.dst, _view_uop(s.dst, env, loop_env) + prod_u)
      elif isinstance(s, Elw):
        if s.bcast: raise NotImplementedError("lift_kernel does not yet lift broadcast Elw")
        a, b = env[SRCA], env[SRCB]
        res = {"add": a + b, "sub": a - b, "mul": a * b}[s.op].reshape(s.dst.shape)
        write_full(s.dst, (_view_uop(s.dst, env, loop_env) + res) if s.acc else res)
      elif isinstance(s, Sfpu):
        if s.reduce:
          x = _lift_lane(s.expr, env, loop_env, s.dst.shape)
          res = x.sum(s.axis, keepdim=True) if s.reduce == "add" else x.max(s.axis, keepdim=True)
          write_full(s.dst, res.expand(*s.dst.shape))
        else:
          write_full(s.dst, _lift_lane(s.expr, env, loop_env, s.dst.shape))
      elif isinstance(s, Pack):
        if s.untileize or s.cols != 16 or s.rows != 16 or (s.relu not in (False, True)) or not isinstance(s.l1_acc, bool):
          raise NotImplementedError(f"lift_kernel does not yet lift Pack options on {s.dst.render()}")
        v = _view_uop(s.src, env, loop_env)
        if s.relu is True: v = v.relu()
        v = v.cast(s.dst.dtype.name)
        write_full(s.dst, (_view_uop(s.dst, env, loop_env) + v) if s.l1_acc else v)
      else:
        raise NotImplementedError(f"lift_kernel: unsupported statement {type(s).__name__}")

  run(nodes, {})
  return tuple(env[b] for b in kernel.outputs)
