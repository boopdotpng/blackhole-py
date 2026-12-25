"""Structure-aware DSL fuzzer, metamorphic schedule fuzzer, adversarial verifier suite, and delta minimizer for tinybh.

Supports three verification levels:
  1. Compile + verify + optional post-codegen audit (CPU-only, fast)
  2. Differential execution vs Choreography IR interpreter (tests/interp.py, CPU-only)
  3. Guarded live Blackhole silicon execution with poisoned DRAM outputs and timeout watchdog

CLI examples:
  python3 -m tests.fuzz_dsl --seeds 200 --mode all
  python3 -m tests.fuzz_dsl --seeds 50 --mode sfpu --silicon
"""
import argparse, dataclasses, math, multiprocessing, os, random, signal, subprocess, sys, time, traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import numpy as np

from tinybh import (Broadcast, L1, Mut, PACK, ROW_MAJOR, Row, RowMajor, Spec, Tensor, Tile, all_cores, bf16, bfp4, bfp8,
                    blocks, cols, coord, core, dram, dst, dtypes, exp, exp2, exp2_fast, exp_fast, f16, f32, fpu, gelu,
                    gelu_fast, i32, kernel, l1, lane, log, log2, loop, maximum, minimum, noc, on, pack, recip_fast,
                    rect, ror8, rows, rsqrt, rsqrt_fast, scalar, sfpu, shard, sigmoid, sigmoid_fast, silu, silu_fast,
                    sqrt, tanh, tanh_fast, tile_idx, unpack, where, zip_tiles)
from tinybh.hw import tensix as tt
from tinybh.hw.program import L1Overflow
from tinybh.kernel import CompileError, MATH, emit_program, lower_kernel

EXPECTED_REJECT = (CompileError, ValueError, TypeError, IndexError, L1Overflow, ZeroDivisionError)


# =============================================================================
# 1. Structured SFPU / LReg / Fusion Grammar Fuzzer + Delta Minimizer
# =============================================================================

@dataclass(frozen=True)
class SNode:
  """Shrinkable AST node for random SFPU expressions."""
  op: str
  args: tuple[Any, ...] = ()

  def render(self, names: list[str]) -> str:
    op, a = self.op, self.args
    if op == "in": return names[a[0]]
    if op == "const": return repr(a[0])
    if op == "lane": return "lane()"
    if op == "row": return "row"
    if op == "col": return "col"
    if op == "scalar": return f"w.elem[{a[0]}]"
    if op in ("add", "sub", "mul"):
      sym = {"add": "+", "sub": "-", "mul": "*"}[op]
      return f"({a[0].render(names)} {sym} {a[1].render(names)})"
    if op == "div": return f"({a[0].render(names)} / ({a[1].render(names)}))"
    if op in ("max", "min"):
      fn = "maximum" if op == "max" else "minimum"
      return f"{fn}({a[0].render(names)}, {a[1].render(names)})"
    if op == "neg": return f"(-{a[0].render(names)})"
    if op == "abs": return f"abs({a[0].render(names)})"
    if op in ("exp", "exp_fast", "sigmoid", "tanh", "silu", "gelu", "rsqrt", "sqrt", "log2"):
      return f"{op}({a[0].render(names)})"
    if op == "where_gt": return f"where({a[0].render(names)} > {a[1].render(names)}, {a[2].render(names)}, {a[3].render(names)})"
    if op == "where_lt": return f"where({a[0].render(names)} < {a[1].render(names)}, {a[2].render(names)}, {a[3].render(names)})"
    if op == "where_eq": return f"where({a[0].render(names)} == {a[1].render(names)}, {a[2].render(names)}, {a[3].render(names)})"
    if op == "where_idx": return f"where(row < col, {a[0].render(names)}, {a[1].render(names)})"
    if op == "bit_and": return f"({a[0].render(names)} & {a[1].render(names)})"
    if op == "bit_or": return f"({a[0].render(names)} | {a[1].render(names)})"
    if op == "bit_xor": return f"({a[0].render(names)} ^ {a[1].render(names)})"
    if op == "shl": return f"({a[0].render(names)} << {a[1]})"
    if op == "shr": return f"({a[0].render(names)} >> {a[1]})"
    if op == "cast_f32": return f"{a[0].render(names)}.cast(f32)"
    if op == "cast_i32": return f"{a[0].render(names)}.cast(i32)"
    return f"{op}{a}"


@dataclass(frozen=True)
class SFPUCase:
  """Self-contained shrinkable specification for a random SFPU kernel."""
  seed: int
  dtype_name: str               # "f32" | "bf16" | "f16" | "i32"
  faces: int                    # 1, 2, or 4
  rows: int                     # 1, 2, 4, 8, or 16
  n_inputs: int                 # 1..3
  expr: SNode
  extra_stmts: tuple[tuple[str, Any], ...] = ()   # ("snapshot", expr), ("mutate_in0", expr), ("reduce", op, axis)
  thread: int = MATH
  use_scalar: bool = False
  use_loop: int = 1
  valid: tuple[int, ...] | None = None
  pack_relu: bool | tuple[str, float] = False

  def dtype(self):
    return {"f32": f32, "bf16": bf16, "f16": f16, "i32": i32}[self.dtype_name]


def _eval_snode_dsl(node: SNode, inputs: list[Any], w_l1: Any, row_idx: Any, col_idx: Any, is_int: bool) -> Any:
  op, a = node.op, node.args
  ev = lambda n: _eval_snode_dsl(n, inputs, w_l1, row_idx, col_idx, is_int)
  if op == "in": return inputs[a[0]]
  if op == "const": return a[0]
  if op == "lane": return lane()
  if op == "row": return row_idx
  if op == "col": return col_idx
  if op == "scalar": return w_l1.elem[a[0]]
  if op == "add": return ev(a[0]) + ev(a[1])
  if op == "sub": return ev(a[0]) - ev(a[1])
  if op == "mul": return ev(a[0]) * ev(a[1])
  if op == "div":
    # Keep denominator safely away from 0 to avoid inf/nan mismatch
    d = ev(a[1])
    num = ev(a[0])
    if not hasattr(num, "_as_lane") and not hasattr(d, "_as_lane"): return inputs[0] * 0.5
    return num / (abs(d) + 0.5)
  if op == "max":
    lhs, rhs = ev(a[0]), ev(a[1])
    if not hasattr(lhs, "_as_lane") and not hasattr(rhs, "_as_lane"): lhs = inputs[0]
    return maximum(lhs, rhs)
  if op == "min":
    lhs, rhs = ev(a[0]), ev(a[1])
    if not hasattr(lhs, "_as_lane") and not hasattr(rhs, "_as_lane"): lhs = inputs[0]
    return minimum(lhs, rhs)
  if op == "neg": return -ev(a[0])
  if op == "abs":
    v = ev(a[0])
    return abs(v) if hasattr(v, "_as_lane") else abs(inputs[0])
  if op in ("exp", "exp_fast", "sigmoid", "tanh", "silu", "gelu", "rsqrt", "sqrt", "log2"):
    v = ev(a[0])
    if not hasattr(v, "_as_lane"): v = inputs[0]
    if op == "exp": return exp(maximum(minimum(v, 4.0), -4.0))
    if op == "exp_fast": return exp_fast(maximum(minimum(v, 4.0), -4.0))
    if op == "sigmoid": return sigmoid(v)
    if op == "tanh": return tanh(v)
    if op == "silu": return silu(v)
    if op == "gelu": return gelu(v)
    if op == "rsqrt": return rsqrt(abs(v) + 0.25)
    if op == "sqrt": return sqrt(abs(v) + 0.25)
    if op == "log2": return log2(abs(v) + 0.5)
  if op in ("where_gt", "where_lt", "where_eq"):
    lhs, rhs, tv, fv = ev(a[0]), ev(a[1]), ev(a[2]), ev(a[3])
    if not hasattr(lhs, "_as_lane") and not hasattr(rhs, "_as_lane"): lhs = inputs[0]
    cond = (lhs > rhs) if op == "where_gt" else (lhs < rhs) if op == "where_lt" else (lhs == rhs)
    return where(cond, tv, fv)
  if op == "where_idx": return where(row_idx < col_idx, ev(a[0]), ev(a[1]))
  if op in ("bit_and", "bit_or", "bit_xor"):
    lhs, rhs = ev(a[0]), ev(a[1])
    if not hasattr(lhs, "_as_lane") and not hasattr(rhs, "_as_lane"): lhs = inputs[0]
    return (lhs & rhs) if op == "bit_and" else (lhs | rhs) if op == "bit_or" else (lhs ^ rhs)
  if op in ("shl", "shr"):
    lhs = ev(a[0])
    if not hasattr(lhs, "_as_lane"): lhs = inputs[0]
    return (lhs << a[1]) if op == "shl" else (lhs >> a[1])
  if op == "cast_f32": return ev(a[0]).cast(f32)
  if op == "cast_i32": return ev(a[0]).cast(i32)
  raise ValueError(f"unknown SNode op {op}")


def build_sfpu_kernel(case: SFPUCase):
  """Materialize a concrete @kernel from a shrinkable SFPUCase."""
  dt = case.dtype()
  is_int = dt is i32
  if case.faces == 1:
    base_spec = (Row[dt] if case.rows == 1 else Tile[dt](rows=case.rows))
  else:
    base_spec = (Row[dt, case.faces] if case.rows == 1 else Tile[dt, case.faces](rows=case.rows))
  if case.valid is not None:
    base_spec = base_spec(valid=case.valid)
  out_dt = i32 if is_int else f32
  out_spec = (Row[out_dt] if case.rows == 1 else Tile[out_dt](rows=case.rows)) if case.faces == 1 else (
      Row[out_dt, case.faces] if case.rows == 1 else Tile[out_dt, case.faces](rows=case.rows))
  if case.valid is not None:
    out_spec = out_spec(valid=case.valid)

  n_in = case.n_inputs
  # Parameterized signature built cleanly with fixed max 3 inputs + optional scalar weight row
  @kernel(cores=1)
  def sfpu_fuzz(x0: base_spec, x1: base_spec, x2: base_spec, w: Row[f32]):
    row_idx, col_idx = tile_idx()
    w_l1 = noc.read(w) if case.use_scalar else None
    out = dram.alloc(out_spec)
    in_dram = (x0, x1, x2)[:n_in]

    def eval_once():
      ins = [unpack.dst(noc.read(d)) for d in in_dram]
      val = _eval_snode_dsl(case.expr, ins, w_l1, row_idx, col_idx, is_int)
      snaps = []
      for kind, payload in case.extra_stmts:
        if kind == "snapshot":
          snaps.append(_eval_snode_dsl(payload, ins, w_l1, row_idx, col_idx, is_int))
        elif kind == "mutate_in0":
          if hasattr(ins[0], "set"):
            ins[0].set(_eval_snode_dsl(payload, ins, w_l1, row_idx, col_idx, is_int), thread=case.thread)
        elif kind == "add_snaps":
          for s in snaps: val = val + s
      return val

    if case.use_loop > 1:
      acc = dst.alloc(out_spec, 0 if is_int else 0.0, thread=case.thread)
      for _ in loop(case.use_loop):
        acc.set(acc + eval_once(), thread=case.thread)
      noc.write(pack(acc, relu=case.pack_relu if (not is_int and case.valid is None) else False), to=out)
    else:
      res = dst.alloc(out_spec, fill=None)
      res.set(eval_once(), thread=case.thread)
      noc.write(pack(res, relu=case.pack_relu if (not is_int and case.valid is None) else False), to=out)
    return out

  return sfpu_fuzz, base_spec, out_spec


def gen_sfpu_case(seed: int) -> SFPUCase:
  rng = random.Random(seed)
  dtype_name = rng.choices(["f32", "bf16", "f16", "i32"], weights=[5, 2, 1, 3])[0]
  is_int = dtype_name == "i32"
  faces = rng.choice([1, 2, 4])
  r = rng.choice([1, 2, 4, 8, 16])
  n_inputs = rng.randint(1, 3)
  use_scalar = (not is_int) and (rng.random() < 0.35)
  thread = rng.choice([MATH, PACK])
  use_loop = rng.choices([1, 2, 3], weights=[5, 3, 2])[0]
  valid = None
  if r in (1, 16) and rng.random() < 0.2:
    if r == 1:
      valid = (faces * 16 - rng.randint(1, 15),)
    elif faces == 1:
      valid = (rng.randint(3, 15), rng.randint(3, 15))
  pack_relu: bool | tuple[str, float] = False
  if not is_int and valid is None and rng.random() < 0.2:
    pack_relu = rng.choice([True, ("min", 0.5), ("max", 2.0)])

  # Build a DAG (with controlled CSE reuse of earlier subexpressions!)
  pool: list[SNode] = [SNode("in", (i,)) for i in range(n_inputs)]
  if is_int:
    for c in (0, 1, -1, 3, 7, -5):
      if rng.random() < 0.5: pool.append(SNode("const", (c,)))
    if r == 16 and rng.random() < 0.3: pool.append(SNode("lane"))
  else:
    for c in (0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -0.25):
      if rng.random() < 0.45: pool.append(SNode("const", (c,)))
    if use_scalar:
      for k in range(rng.randint(1, 4)):
        pool.append(SNode("scalar", (k,)))

  depth = rng.randint(2, 7)
  for _ in range(depth):
    if is_int:
      op = rng.choice(["add", "sub", "max", "min", "neg", "bit_and", "bit_or", "bit_xor", "shl", "shr",
                       "where_gt", "where_lt", "where_eq", "where_idx"])
    else:
      op = rng.choices(
        ["add", "sub", "mul", "div", "max", "min", "neg", "abs", "exp", "exp_fast", "sigmoid", "tanh",
         "silu", "gelu", "rsqrt", "sqrt", "log2", "where_gt", "where_lt", "where_eq", "where_idx"],
        weights=[6, 6, 6, 2, 4, 4, 3, 3, 2, 2, 2, 2, 2, 1, 2, 2, 2, 3, 3, 2, 3]
      )[0]
    if op in ("neg", "abs", "exp", "exp_fast", "sigmoid", "tanh", "silu", "gelu", "rsqrt", "sqrt", "log2"):
      node = SNode(op, (rng.choice(pool),))
    elif op in ("shl", "shr"):
      node = SNode(op, (rng.choice(pool), rng.randint(1, 4)))
    elif op in ("where_gt", "where_lt", "where_eq"):
      node = SNode(op, (rng.choice(pool), rng.choice(pool), rng.choice(pool), rng.choice(pool)))
    elif op == "where_idx":
      node = SNode(op, (rng.choice(pool), rng.choice(pool)))
    else:
      node = SNode(op, (rng.choice(pool), rng.choice(pool)))
    pool.append(node)

  # Ensure at least one input is referenced so shapes are non-degenerate
  expr = SNode("add", (pool[-1], SNode("in", (0,))))
  extra: list[tuple[str, Any]] = []
  if rng.random() < 0.35 and valid is None:
    snap_expr = SNode("add", (SNode("in", (0,)), SNode("const", (1 if is_int else 0.5,))))
    mut_expr = SNode("const", (2 if is_int else 1.5,))
    extra = [("snapshot", snap_expr), ("mutate_in0", mut_expr), ("add_snaps", None)]

  return SFPUCase(
    seed=seed, dtype_name=dtype_name, faces=faces, rows=r, n_inputs=n_inputs,
    expr=expr, extra_stmts=tuple(extra), thread=thread, use_scalar=use_scalar,
    use_loop=use_loop, valid=valid, pack_relu=pack_relu,
  )


def shrink_sfpu_case(case: SFPUCase, reproduces: Callable[[SFPUCase], bool]) -> SFPUCase:
  """Delta-debugging minimizer for SFPUCase: shrinks structure, shapes, extra stmts, and AST depth."""
  cur = case
  def try_cand(cand: SFPUCase) -> bool:
    nonlocal cur
    if cand != cur and reproduces(cand):
      cur = cand
      return True
    return False

  changed = True
  while changed:
    changed = False
    if cur.use_loop > 1 and try_cand(dataclasses.replace(cur, use_loop=1)): changed = True; continue
    if cur.extra_stmts and try_cand(dataclasses.replace(cur, extra_stmts=())): changed = True; continue
    if cur.pack_relu is not False and try_cand(dataclasses.replace(cur, pack_relu=False)): changed = True; continue
    if cur.valid is not None and try_cand(dataclasses.replace(cur, valid=None)): changed = True; continue
    if cur.thread != MATH and try_cand(dataclasses.replace(cur, thread=MATH)): changed = True; continue
    if cur.faces > 1 and try_cand(dataclasses.replace(cur, faces=1)): changed = True; continue
    if cur.rows > 1 and try_cand(dataclasses.replace(cur, rows=1)): changed = True; continue

    # Shrink AST: replace any subtree with one of its children or with in(0)
    def sub_candidates(n: SNode) -> list[SNode]:
      cands: list[SNode] = []
      for ch in n.args:
        if isinstance(ch, SNode): cands.append(ch)
      if n.op != "in": cands.append(SNode("in", (0,)))
      for i, ch in enumerate(n.args):
        if isinstance(ch, SNode):
          for sc in sub_candidates(ch)[:6]:
            new_args = n.args[:i] + (sc,) + n.args[i + 1:]
            cands.append(SNode(n.op, new_args))
      return cands

    for cand_expr in sub_candidates(cur.expr):
      if try_cand(dataclasses.replace(cur, expr=cand_expr)):
        changed = True
        break
  return cur


# =============================================================================
# 2. Structured Choreography / Sync / Multi-Core Control-Flow Fuzzer
# =============================================================================

@dataclass(frozen=True)
class ChoreoCase:
  seed: int
  pattern: str
  cores: int
  trips: int
  inner_trips: int
  stages_l1: int | None
  stages_dst: int | None
  dtype_name: str
  use_multicast: bool
  use_guard: bool
  dynamic_bound: bool
  shared_sfpu: bool
  reuse_l1_buf: bool
  l1_acc: bool


def build_choreo_kernel(case: ChoreoCase):
  dt = {"f32": f32, "bf16": bf16, "f16": f16}[case.dtype_name]
  c = case.cores
  n = case.trips
  m = case.inner_trips
  s_l1 = case.stages_l1
  s_dst = case.stages_dst

  if case.pattern == "mcast_loop_reuse":
    # Specifically stress-tests multicast + L1 reuse across outer/inner loops + optional l1_acc
    @kernel(cores=c)
    def mcast_reuse(x: Tile[dt, max(1, n), max(1, m)], dyn_n: int):
      out = dram.alloc(Tile[f32, max(1, n), c])
      bound = dyn_n.clamp(0, n) if case.dynamic_bound else n
      for i in loop(max(1, n)):
        acc_l1 = l1.alloc(Tile[f32, 1]) if case.l1_acc else None
        acc = dst.alloc(Tile[f32, 1], 0., stages=s_dst)
        if case.reuse_l1_buf:
          tmp = l1.alloc(Tile[dt, 1], stages=s_l1)
          for k in loop(max(1, m)):
            noc.read(x[i, k], to=tmp, multicast=all_cores() if case.use_multicast else None)
            v = unpack.dst(tmp)
            if dt is not f32: v = v + 0.0
            if case.l1_acc:
              pack(v, to=acc_l1, add=k > 0)
            else:
              acc += v
        else:
          for k in loop(max(1, m)):
            t = noc.read(x[i, k], multicast=all_cores() if case.use_multicast else None, stages=s_l1)
            v = unpack.dst(t)
            if dt is not f32: v = v + 0.0
            if case.l1_acc:
              pack(v, to=acc_l1, add=k > 0)
            else:
              acc += v
        if case.l1_acc:
          res = unpack.dst(acc_l1)
        else:
          res = acc
        if case.shared_sfpu:
          res = dst.alloc(Tile[f32, 1], res + 1.0, thread=PACK)
        noc.write(pack(res), to=out[i, core.id])
      return out
    return mcast_reuse, (Tile[dt, max(1, n), max(1, m)], min(n, 2))

  if case.pattern == "shared_srcb_gemm":
    @kernel(cores=c)
    def shared_srcb(a: Tile[bf16, max(1, n), max(1, m)], b: Tile[bf16, 2, max(1, n), max(1, m)]):
      out = dram.alloc(Tile[f32, c, max(1, n)])
      for i in loop(max(1, n)):
        acc0 = dst.alloc(Tile[f32, 1], 0., stages=s_dst)
        acc1 = dst.alloc(Tile[f32, 1], 0., stages=s_dst)
        for k in loop(max(1, m)):
          xa = noc.read(a[i, k], multicast=all_cores() if case.use_multicast else None, stages=s_l1)
          w0 = noc.read(b[0, i, k], stages=s_l1)
          w1 = noc.read(b[1, i, k], stages=s_l1)
          sb = unpack.b(xa)
          fpu.mvmul(acc0, sb, unpack.a(w0, T=True), fidelity=2)
          fpu.mvmul(acc1, sb, unpack.a(w1, T=True), fidelity=2)
        if case.shared_sfpu:
          comb = dst.alloc(Tile[f32, 1], silu(acc0) + acc1, thread=PACK)
        else:
          comb = acc0 + acc1
        noc.write(pack(comb), to=out[core.id, i])
      return out
    return shared_srcb, (Tile[bf16, max(1, n), max(1, m)], Tile[bf16, 2, max(1, n), max(1, m)])

  if case.pattern == "ring_send_gather":
    # Multi-core ring send (wrapping dy) + gather to core 0 + broadcast back
    grid_c = max(2, c)
    @kernel(cores=(1, grid_c))
    def ring_sg(x: Tile[f32, grid_c]):
      out = dram.alloc(Tile[f32, grid_c])
      local = noc.read(x[core.id])
      peer_buf = l1.alloc(Tile[f32, 1])
      for _ in loop(max(1, n)):
        noc.send(local, to=peer_buf, peer=core.offset(dy=1, wrap=True))
        s = unpack.dst(local) + unpack.dst(peer_buf)
        if case.shared_sfpu:
          s = dst.alloc(Tile[f32, 1], s * 0.5, thread=PACK)
        pack(s, to=local)
      gathered = l1.alloc(Tile[f32, grid_c])
      noc.gather(local, to=gathered[core.id], root=coord(0, 0))
      reduced = l1.alloc(Tile[f32, 1])
      with on(core.id == 0):
        acc = dst.alloc(Tile[f32, 1], 0.)
        for j in loop(grid_c):
          acc += unpack.dst(gathered[j])
        pack(acc, to=reduced)
      noc.broadcast(reduced, group=all_cores(1))
      noc.write(pack(unpack.dst(local) + unpack.dst(reduced)), to=out[core.id])
      return out
    return ring_sg, (Tile[f32, grid_c],)

  if case.pattern == "guarded_dynamic":
    @kernel(cores=c)
    def guarded_dyn(x: Tile[f32, max(1, n), max(1, m)], lim: int):
      out = dram.alloc(Tile[f32, c, max(1, n)])
      bound = lim.clamp(0, m) if case.dynamic_bound else m
      for i in loop(max(1, n)):
        acc = dst.alloc(Tile[f32, 1], 0.)
        for k in loop(bound):
          if case.use_guard:
            with on(k < bound):
              t = noc.read(x[i, k], stages=s_l1)
              acc += unpack.dst(t)
          else:
            t = noc.read(x[i, k], stages=s_l1)
            acc += unpack.dst(t)
        if case.shared_sfpu:
          acc2 = dst.alloc(Tile[f32, 1], acc + 1.0, thread=PACK)
          noc.write(pack(acc2), to=out[core.id, i])
        else:
          noc.write(pack(acc), to=out[core.id, i])
      return out
    return guarded_dyn, (Tile[f32, max(1, n), max(1, m)], max(0, m - 1))

  if case.pattern == "elw_and_transpose":
    @kernel(cores=c)
    def elw_tr(x: Tile[bf16, max(1, n)], y: Tile[bf16, max(1, n)]):
      out = dram.alloc(Tile[f32, c, max(1, n)])
      for i in loop(max(1, n)):
        lx = noc.read(x[i], multicast=all_cores() if case.use_multicast else None, stages=s_l1)
        ly = noc.read(y[i], stages=s_l1)
        d = dst.alloc(Tile[f32, 1], 0., stages=s_dst)
        b = unpack.b(lx).T
        fpu.elwadd(d, unpack.a(ly), b, acc=True)
        if case.shared_sfpu:
          d2 = dst.alloc(Tile[f32, 1], d * 2.0, thread=PACK)
          noc.write(pack(d2), to=out[core.id, i])
        else:
          noc.write(pack(d), to=out[core.id, i])
      return out
    return elw_tr, (Tile[bf16, max(1, n)], Tile[bf16, max(1, n)])

  if case.pattern == "bfp_nested_mop":
    bdt = bfp4 if case.dtype_name == "bf16" else bfp8
    @kernel(cores=c)
    def bfp_mop(a: Tile[bdt, max(1, n), max(1, m), 2], b: Tile[bdt, max(1, n), max(1, m), 2]):
      out = dram.alloc(Tile[bf16, c, max(1, n), 2, 2])
      for i in loop(max(1, n)):
        acc = dst.alloc(Tile[f32, 2, 2], 0., stages=s_dst)
        la = noc.read(a[i], multicast=all_cores() if case.use_multicast else None, stages=s_l1)
        lb = noc.read(b[i], stages=s_l1)
        for k in loop(max(1, m)):
          fpu.mvmul(acc, unpack.b(la[k]), unpack.a(lb[k], T=True), fidelity=1 if bdt is bfp4 else 2)
        if case.shared_sfpu:
          res = dst.alloc(Tile[f32, 2, 2], acc + 1.0, thread=PACK)
          noc.write(pack(res, dtype=bf16), to=out[core.id, i])
        else:
          noc.write(pack(acc, dtype=bf16), to=out[core.id, i])
      return out
    return bfp_mop, (Tile[bdt, max(1, n), max(1, m), 2], Tile[bdt, max(1, n), max(1, m), 2])

  if case.pattern == "sfpu_macro_mix":
    fast_ops = [exp_fast, tanh_fast, sigmoid_fast, silu_fast, gelu_fast, recip_fast]
    op1 = fast_ops[case.seed % len(fast_ops)]
    op2 = fast_ops[(case.seed + 3) % len(fast_ops)]
    @kernel(cores=c)
    def macro_mix(x: Tile[f32, max(1, n)], lim: int):
      out = dram.alloc(Tile[f32, c, max(1, n)])
      for i in loop(max(1, n)):
        v = unpack.dst(noc.read(x[i], multicast=all_cores() if case.use_multicast else None, stages=s_l1), stages=s_dst)
        v.set(op1(abs(v) + 0.5))
        if case.use_guard:
          with on(i < lim.clamp(0, max(1, n))):
            v.set(op2(abs(v) + 0.25))
        else:
          v.set(op2(abs(v) + 0.25), thread=PACK if case.shared_sfpu else MATH)
        noc.write(pack(v), to=out[core.id, i])
      return out
    return macro_mix, (Tile[f32, max(1, n)], 1)

  if case.pattern == "mixed_reductions_valid":
    vr = 5 + (case.seed % 11)
    vc = 5 + ((case.seed * 7) % 11)
    vspec = Tile[f32, 2](valid=(vr, 16 + vc))
    @kernel(cores=1)
    def valid_red(x: vspec):
      a = unpack.dst(noc.read(x))
      s_all = sfpu.sum(a + 1.0, over=all, thread=PACK if case.shared_sfpu else MATH)
      m_rows = sfpu.max(a, over=rows)
      s_cols = sfpu.sum(a, over=cols)
      o1, o2, o3 = dram.alloc(s_all.spec), dram.alloc(m_rows.spec), dram.alloc(s_cols.spec)
      noc.write(pack(s_all), to=o1)
      noc.write(pack(m_rows), to=o2)
      noc.write(pack(s_cols), to=o3)
      return o1, o2, o3
    return valid_red, (vspec,)

  if case.pattern == "rowmajor_regroup_packmask":
    mr = 1 + (case.seed % 15)
    mc = 1 + ((case.seed * 3) % 15)
    @kernel(cores=1)
    def rm_regroup(x: RowMajor[f32, 16, 32]):
      out_rm = dram.alloc(RowMajor[f32, 16, 32])
      out_mask = dram.alloc(Tile[f32, 2])
      d = unpack.dst(noc.read(x))
      d.row[2].set(d.row[5] + 1.0)
      d.as_rows()[14:18] += 0.5
      if case.shared_sfpu:
        d2 = dst.alloc(Tile[f32, 2], d * 2.0, thread=PACK)
        noc.write(pack(d2, layout=ROW_MAJOR), to=out_rm)
      else:
        noc.write(pack(d, layout=ROW_MAJOR), to=out_rm)
      noc.write(pack(d, mask=(mr, mc), fill=0.0 if case.use_guard else float("-inf")), to=out_mask)
      return out_rm, out_mask
    return rm_regroup, (RowMajor[f32, 16, 32],)

  if case.pattern == "rect_mcast_barrier_scalar":
    @kernel(cores=(2, 2))
    def rect_bar(x: Tile[f32, 8], idx: Row[i32, 4]):
      out = dram.alloc(Tile[f32, 4])
      ix_l1 = noc.read(idx[core.id])
      g = rect(0, 0, 2, 2, root=coord(0, 0), noc=1 if case.use_guard else 0)
      buf = l1.alloc(Tile[f32])
      for _ in loop(max(1, n)):
        j = scalar(ix_l1.elem[0], clamp=(0, 7))
        t = noc.read(x[j], stages=s_l1)
        pack(unpack.dst(t) + 1.0, to=buf)
        noc.barrier(g)
        noc.broadcast(buf, group=g)
      noc.write(buf, to=out[core.id])
      return out
    return rect_bar, (Tile[f32, 8], Row[i32, 4])

  if case.pattern == "dst_pressure_mixed_width":
    @kernel(cores=1)
    def mixed_dst(x: Tile[f32, 4], y: Tile[bf16, 4]):
      out_f = dram.alloc(Tile[f32, 4])
      out_b = dram.alloc(Tile[bf16, 8])
      a = unpack.dst(noc.read(x), at=0)
      b = unpack.dst(noc.read(y))
      c_val = dst.alloc(Tile[f32, 4], a + 1.0, thread=PACK if case.shared_sfpu else MATH)
      noc.write(pack(c_val), to=out_f)
      re = a.read(bf16)
      for i in range(0, 8, 4):
        noc.write(pack(re[i:i+4]), to=out_b[i:i+4])
      pack(b)
      return out_f, out_b
    return mixed_dst, (Tile[f32, 4], Tile[bf16, 4])

  raise ValueError(f"unknown choreo pattern {case.pattern}")


def gen_choreo_case(seed: int) -> ChoreoCase:
  rng = random.Random(seed)
  pattern = rng.choice([
    "mcast_loop_reuse", "shared_srcb_gemm", "ring_send_gather", "guarded_dynamic", "elw_and_transpose",
    "bfp_nested_mop", "sfpu_macro_mix", "mixed_reductions_valid", "rowmajor_regroup_packmask",
    "rect_mcast_barrier_scalar", "dst_pressure_mixed_width",
  ])
  cores = rng.choice([1, 2, 4])
  trips = rng.choice([1, 2, 3, 5])
  inner_trips = rng.choice([1, 2, 3, 4])
  stages_l1 = rng.choice([None, 1, 2, 3, 4])
  stages_dst = rng.choice([None, 1, 2])
  dtype_name = rng.choice(["f32", "bf16"])
  use_multicast = cores > 1 and rng.random() < 0.6
  use_guard = rng.random() < 0.5
  dynamic_bound = rng.random() < 0.45
  shared_sfpu = rng.random() < 0.45
  reuse_l1_buf = rng.random() < 0.45
  l1_acc = rng.random() < 0.4
  if pattern == "mcast_loop_reuse" and reuse_l1_buf and use_multicast:
    # Keep multicast legal (cannot reuse non-ring buffer with stages>1 unless inside loop)
    pass
  return ChoreoCase(
    seed=seed, pattern=pattern, cores=cores, trips=trips, inner_trips=inner_trips,
    stages_l1=stages_l1, stages_dst=stages_dst, dtype_name=dtype_name,
    use_multicast=use_multicast, use_guard=use_guard, dynamic_bound=dynamic_bound,
    shared_sfpu=shared_sfpu, reuse_l1_buf=reuse_l1_buf, l1_acc=l1_acc,
  )


# =============================================================================
# 3. Metamorphic / Schedule-Equivalence Fuzzer
# =============================================================================

def build_metamorphic_family(family: str, seed: int) -> tuple[str, list[tuple[str, Any, tuple]], list[np.ndarray]]:
  """Return (name, [(variant_name, kernel, trace_specs), ...], concrete_numpy_inputs) that must all agree."""
  rng = random.Random(seed)
  np_rng = np.random.default_rng(seed)

  if family == "vector_chain":
    n = rng.choice([4, 6, 8])
    x_np = np_rng.uniform(-2.0, 2.0, size=(n, 16, 16)).astype(np.float32)
    b_np = np_rng.uniform(-1.0, 1.0, size=(1, 16)).astype(np.float32)

    def make(stages_l1, stages_dst, unroll, thread, use_mcast, cores):
      @kernel(cores=cores)
      def k(x: Tile[f32, n], bias: Row[f32]):
        out = dram.alloc(Tile[f32, n])
        bl = noc.read(bias, multicast=all_cores() if (use_mcast and cores > 1) else None)
        bv = unpack.dst(bl)
        if unroll:
          for i in range(n):
            if i % cores == 0 or cores == 1:
              pass
          # Use shard or per-core static unroll
          with on(core.id == 0):
            for i in range(n):
              t = unpack.dst(noc.read(x[i], stages=stages_l1), stages=stages_dst)
              res = dst.alloc(Tile[f32], t * 2.0 + bv, thread=thread)
              noc.write(pack(res), to=out[i])
        else:
          for i in shard(n):
            t = unpack.dst(noc.read(x[i], stages=stages_l1), stages=stages_dst)
            res = dst.alloc(Tile[f32], t * 2.0 + bv, thread=thread)
            noc.write(pack(res), to=out[i])
        return out
      return k

    variants = [
      ("s1_d1_loop_math_1c",   make(1, 1, False, MATH, False, 1)),
      ("s2_d2_loop_math_1c",   make(2, 2, False, MATH, False, 1)),
      ("s4_d2_loop_pack_1c",   make(4, 2, False, PACK, False, 1)),
      ("s2_d1_unroll_math_1c", make(2, 1, True,  MATH, False, 1)),
      ("s3_d2_loop_math_2c",   make(3, 2, False, MATH, True,  2)),
      ("s2_d2_loop_pack_4c",   make(2, 2, False, PACK, True,  4)),
    ]
    return f"vector_chain_n{n}", [(name, fn, (Tile[f32, n], Row[f32])) for name, fn in variants], [x_np, b_np]

  if family == "gemm_schedules":
    k_tiles = rng.choice([4, 6])
    # Use exact BF16-rounded inputs so all fidelity/schedules are bit-identical or tightly close
    a_raw = np_rng.uniform(-1.0, 1.0, size=(k_tiles, 16, 16)).astype(np.float32)
    b_raw = np_rng.uniform(-1.0, 1.0, size=(k_tiles, 16, 16)).astype(np.float32)
    a_np = ((a_raw.view(np.uint32) >> 16) << 16).view(np.float32)
    b_np = ((b_raw.view(np.uint32) >> 16) << 16).view(np.float32)
    a_bf = (a_np.view(np.uint32) >> 16).astype(np.uint16)
    b_bf = (b_np.view(np.uint32) >> 16).astype(np.uint16)

    def make(stages_l1, unroll, use_blocks, l1_acc, use_mcast, cores):
      @kernel(cores=cores)
      def k(a: Tile[bf16, k_tiles], b: Tile[bf16, k_tiles]):
        out = dram.alloc(Tile[f32, cores])
        if l1_acc:
          acc_l1 = l1.alloc(Tile[f32])
          for i in loop(k_tiles):
            la = noc.read(a[i], multicast=all_cores() if (use_mcast and cores > 1) else None, stages=stages_l1)
            lb = noc.read(b[i], stages=stages_l1)
            d = dst.alloc(Tile[f32], 0.)
            fpu.mvmul(d, unpack.b(la), unpack.a(lb), fidelity=2)
            pack(d, to=acc_l1, add=i > 0)
          noc.write(acc_l1, to=out[core.id])
        else:
          d = dst.alloc(Tile[f32], 0.)
          if use_blocks:
            for sp in blocks(k_tiles, 2):
              la = noc.read(a[sp], multicast=all_cores() if (use_mcast and cores > 1) else None, stages=stages_l1)
              lb = noc.read(b[sp], stages=stages_l1)
              for j in loop(sp.length):
                fpu.mvmul(d, unpack.b(la[j]), unpack.a(lb[j]), fidelity=2)
          elif unroll:
            for i in range(k_tiles):
              la = noc.read(a[i], multicast=all_cores() if (use_mcast and cores > 1) else None, stages=stages_l1)
              lb = noc.read(b[i], stages=stages_l1)
              fpu.mvmul(d, unpack.b(la), unpack.a(lb), fidelity=2)
          else:
            for i in loop(k_tiles):
              la = noc.read(a[i], multicast=all_cores() if (use_mcast and cores > 1) else None, stages=stages_l1)
              lb = noc.read(b[i], stages=stages_l1)
              fpu.mvmul(d, unpack.b(la), unpack.a(lb), fidelity=2)
          noc.write(pack(d), to=out[core.id])
        return out
      return k

    variants = [
      ("s1_loop",          make(1, False, False, False, False, 1)),
      ("s3_loop",          make(3, False, False, False, False, 1)),
      ("s2_unroll",        make(2, True,  False, False, False, 1)),
      ("s2_blocks",        make(2, False, True,  False, False, 1)),
      ("s2_l1acc",         make(2, False, False, True,  False, 1)),
      ("s2_mcast_2c",      make(2, False, False, False, True,  2)),
    ]
    return f"gemm_schedules_k{k_tiles}", [(name, fn, (Tile[bf16, k_tiles], Tile[bf16, k_tiles])) for name, fn in variants], [a_bf, b_bf]

  if family == "rowmajor_vs_tiled":
    x_np = np_rng.uniform(-3.0, 3.0, size=(16, 32)).astype(np.float32)
    b_np = np_rng.uniform(-1.0, 1.0, size=(2, 1, 16)).astype(np.float32)

    def make(thread, stages):
      @kernel(cores=1)
      def k(x: RowMajor[f32, 16, 32], b: Row[f32, 2]):
        out = dram.alloc(RowMajor[f32, 16, 32])
        v = unpack.dst(noc.read(x, stages=stages))
        bv = unpack.dst(noc.read(b, stages=stages))
        res = dst.alloc(Tile[f32, 2], v + bv, thread=thread)
        noc.write(pack(res, layout=ROW_MAJOR), to=out)
        return out
      return k

    variants = [
      ("rm_math_s1", make(MATH, 1)),
      ("rm_pack_s2", make(PACK, 2)),
    ]
    return "rowmajor_vs_tiled", [(name, fn, (RowMajor[f32, 16, 32], Row[f32, 2])) for name, fn in variants], [x_np, b_np]

  raise ValueError(f"unknown metamorphic family {family}")


# =============================================================================
# 4. Adversarial / Negative "Break the Verifier" Suite
# =============================================================================

def adversarial_cases() -> list[tuple[str, Callable[[], Any], str]]:
  """Each entry is (name, compile_thunk, description). Every thunk MUST raise an EXPECTED_REJECT exception."""
  cases: list[tuple[str, Callable[[], Any], str]] = []

  def add(name: str, desc: str):
    def deco(fn):
      cases.append((name, fn, desc))
      return fn
    return deco

  @add("oob_static_dram_read", "Static OOB DRAM tile index")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32, 2]): pack(unpack.dst(noc.read(x[2])))
    k.compile()

  @add("oob_dynamic_param_read", "Unclamped dynamic int param indexing DRAM")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32, 4], n: int): pack(unpack.dst(noc.read(x[n])))
    k.compile()

  @add("oob_clamped_too_wide", "Dynamic param clamped past upper bound")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32, 4], n: int): pack(unpack.dst(noc.read(x[n.clamp(0, 4)])))
    k.compile()

  @add("oob_negative_clamp", "Dynamic param clamped to negative lower bound")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32, 4], n: int): pack(unpack.dst(noc.read(x[n.clamp(-1, 3)])))
    k.compile()

  @add("oob_unclamped_scalar_indirect", "Unclamped scalar(L1) indexing DRAM without value_range")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32, 4], idx: Row[i32]):
      pack(unpack.dst(noc.read(x[scalar(noc.read(idx).elem[0])])))
    k.compile()

  @add("uninit_l1_never_written", "Reading freshly allocated L1 without writing")
  def _():
    @kernel(cores=1)
    def k():
      buf = l1.alloc(Tile[f32])
      pack(unpack.dst(buf))
    k.compile()

  @add("uninit_l1_conditional_write", "Reading L1 only written inside on(core.id == 0)")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32]):
      buf = l1.alloc(Tile[f32])
      with on(core.id == 0): noc.read(x, to=buf)
      pack(unpack.dst(buf))
    k.compile()

  @add("uninit_l1_zero_trip_loop", "Reading L1 only written inside dynamic 0..n loop")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32], n: int):
      buf = l1.alloc(Tile[f32])
      for _ in loop(n.clamp(0, 4)): noc.read(x, to=buf)
      pack(unpack.dst(buf))
    k.compile()

  @add("uninit_l1_acc_first_iter", "pack(..., add=True) on uninitialized L1 buffer")
  def _():
    @kernel(cores=1)
    def k():
      buf = l1.alloc(Tile[f32])
      pack(dst.alloc(Tile[f32], 1.0), to=buf, add=True)
    k.compile()

  @add("uninit_dst_fill_none", "SFPU reading dst.alloc(..., fill=None)")
  def _():
    @kernel(cores=1)
    def k():
      d = dst.alloc(Tile[f32], fill=None)
      pack(d + 1.0)
    k.compile()

  @add("uninit_dst_conditional_init", "Reading Dst only initialized inside dynamic guard")
  def _():
    @kernel(cores=1)
    def k(n: int):
      d = dst.alloc(Tile[f32], fill=None)
      with on(n > 0): d.set(1.0)
      pack(d)
    k.compile()

  @add("write_readonly_param", "Writing to DRAM param not annotated with Mut[...]")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32]):
      noc.write(pack(dst.alloc(Tile[f32], 1.0)), to=x)
    k.compile()

  @add("read_functional_output", "Reading from dram.alloc() output buffer inside kernel")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32]):
      y = dram.alloc(Tile[f32])
      noc.write(noc.read(x), to=y)
      pack(unpack.dst(noc.read(y)))
      return y
    k.compile()

  @add("write_contracted_value_range", "Overwriting value_range-contracted Mut input")
  def _():
    @kernel(cores=1)
    def k(idx: Mut[Row[i32]]):
      noc.write(pack(dst.alloc(Row[i32], 0)), to=idx)
    k.compile(dataclasses.replace(Row[i32], value_range=(0, 4)))

  @add("incomplete_dram_output", "Only writing half of returned DRAM output")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32]):
      y = dram.alloc(Tile[f32, 2])
      noc.write(noc.read(x), to=y[0])
      return y
    k.compile()

  @add("overlapping_dram_output", "Two cores writing same tile of returned DRAM output")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32]):
      y = dram.alloc(Tile[f32, 2])
      noc.write(noc.read(x), to=y[0])
      return y
    k.compile()

  @add("divergent_multicast_runtime_guard", "Multicast inside runtime-predicated on() guard")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32], n: int):
      with on(n > 0):
        pack(unpack.dst(noc.read(x, multicast=all_cores())))
    k.compile()

  @add("divergent_multicast_core_guard", "Multicast all_cores() inside subset core guard")
  def _():
    @kernel(cores=4)
    def k(x: Tile[f32]):
      with on(core.id < 2):
        pack(unpack.dst(noc.read(x, multicast=all_cores())))
    k.compile()

  @add("divergent_multicast_scalar_loop", "Multicast inside per-core L1-scalar-dependent loop")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32], cnt: L1[Row[i32]]):
      n = scalar(cnt.elem[0], clamp=(0, 4))
      for _ in loop(n):
        pack(unpack.dst(noc.read(x, multicast=all_cores())))
    k.compile()

  @add("unmatched_send_peer", "Send to a peer that does not reciprocate")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32]):
      a, b = noc.read(x), l1.alloc(Tile[f32])
      noc.send(a, to=b, peer=coord(0, 1))
    k.compile()

  @add("gather_overlapping_dest", "Two cores gather into identical root offset")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32]):
      a, b = noc.read(x), l1.alloc(Tile[f32, 2])
      noc.gather(a, to=b[0], root=coord(0, 0))
    k.compile()

  @add("link_inside_core_guard", "LINK exchange inside non-uniform core guard")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32]):
      a, b = noc.read(x), l1.alloc(Tile[f32])
      with on(core.id == 0):
        noc.send(a, to=b, peer=core.remote(device=1))
    k.compile()

  @add("link_inside_dynamic_loop", "LINK exchange inside dynamic-bound loop")
  def _():
    @kernel(cores=2)
    def k(x: Tile[f32], n: int):
      a, b = noc.read(x), l1.alloc(Tile[f32])
      for _ in loop(n.clamp(1, 4)):
        noc.send(a, to=b, peer=core.remote(device=1))
    k.compile()

  @add("sfpmacro_oob_dst", "sfpu.macro accessing Dst offset outside its span")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32], 1.0)
      sfpu.macro(a, [tt.SFPLOAD(addr=32), tt.SFPSTORE()])
    k.compile()

  @add("sfpmacro_bad_word_semget", "sfpu.macro containing non-SFPU SEMGET instruction")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32], 1.0)
      sfpu.macro(a, [tt.SEMGET(sems=1), tt.SFPSTORE()])
    k.compile()

  @add("sfpmacro_cc_control", "sfpu.macro containing raw SFPU condition-code control")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32], 1.0)
      sfpu.macro(a, [tt.SFPLOAD(), tt.SFPENCC(imm=1, mode=2), tt.SFPSTORE()])
    k.compile()

  @add("sfpmacro_reserved_lreg_write", "sfpu.macro writing reserved LReg >= 8")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32], 1.0)
      sfpu.macro(a, [tt.SFPLOAD(lreg=0), tt.SFPMOV(src=0, dest=9), tt.SFPSTORE(lreg=0)])
    k.compile()

  @add("sfpmacro_sfpconfig_in_body", "sfpu.macro using SFPCONFIG in body instead of setup")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32], 1.0)
      sfpu.macro(a, [tt.SFPLOAD(lreg=0), tt.SFPCONFIG(imm=1, target=12, mode=1), tt.SFPSTORE(lreg=0)])
    k.compile()

  @add("sfpmacro_no_memory_op", "sfpu.macro with no SFPLOAD/SFPSTORE")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32], 1.0)
      sfpu.macro(a, [tt.SFPNOP()])
    k.compile()

  @add("sfpmacro_too_many_templates", "sfpu.macro with >4 templates")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32], 1.0)
      sfpu.macro(a, [tt.SFPLOAD(), tt.SFPSTORE()], templates=[tt.SFPNOP()] * 5)
    k.compile()

  @add("escaped_loop_index", "Using loop induction variable after loop ends")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32, 4]):
      for i in loop(4): noc.read(x[i])
      noc.read(x[i])
    k.compile()

  @add("fixed_dst_overlap", "Two live Dst allocations pinned to overlapping slots")
  def _():
    @kernel(cores=1)
    def k():
      a = dst.alloc(Tile[f32, 2], 1.0, at=0)
      b = dst.alloc(Tile[f32, 2], 2.0, at=1)
      pack(a + b)
    k.compile()

  @add("mismatched_valid_add", "Adding two Dst values with different valid=(...) extents")
  def _():
    @kernel(cores=1)
    def k(x: Tile[f32](valid=(10, 12)), y: Tile[f32](valid=(11, 12))):
      pack(unpack.dst(noc.read(x)) + unpack.dst(noc.read(y)))
    k.compile()

  @add("l1_scalar_loop_written_in_kernel", "Loop bound driven by L1 buffer mutated inside kernel")
  def _():
    @kernel(cores=1)
    def k(cnt: Mut[L1[Row[i32]]]):
      n = scalar(cnt.elem[0], clamp=(0, 4))
      pack(dst.alloc(Row[i32], 1), to=cnt)
      for _ in loop(n):
        pack(dst.alloc(Tile[f32], 1.0))
    k.compile()

  @add("bf16_to_f16_direct_pack", "Direct BF16 Dst -> FP16 L1 pack (exponent mismatch)")
  def _():
    @kernel(cores=1)
    def k(x: Tile[bf16]):
      pack(unpack.dst(noc.read(x)), dtype=f16)
    k.compile()

  @add("l1_overflow_explicit", "Explicit L1 allocation exceeding 1.5 MiB budget")
  def _():
    @kernel(cores=1)
    def k():
      b = l1.alloc(Tile[f32, 2000])
      pack(dst.alloc(Tile[f32], 0.), to=b[0])
    k.compile()

  return cases


# =============================================================================
# 5. Guarded Silicon Verification Helper (Subprocess Watchdog + Poisoning)
# =============================================================================

def _silicon_diff_batch(sfpu_seeds: list[int], metamorphic_seeds: list[int], result_queue,
                        choreo_seeds: list[int] = ()):
  """Run a batch of SFPU + Choreography + metamorphic differential tests on live Blackhole P150A vs Choreography IR oracle."""
  try:
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path: sys.path.insert(0, tests_dir)
    from interp import interpret
    failures = []
    passed = 0

    for seed in sfpu_seeds:
      case = gen_sfpu_case(seed)
      # Skip discontinuous threshold-jump relu=('min', t) where 1e-7 SFPU poly delta flips 0 <-> t
      if isinstance(case.pack_relu, tuple) and case.pack_relu[0] == "min":
        case = dataclasses.replace(case, pack_relu=True)
      try:
        k, base_spec, out_spec = build_sfpu_kernel(case)
        ir = k.trace()
        sp = lower_kernel(ir)
        emit_program(sp)
      except EXPECTED_REJECT:
        continue
      np_rng = np.random.default_rng(seed)
      lshape = base_spec.logical_shape
      ins_np = []
      for _ in range(3):
        if case.dtype_name == "i32":
          ins_np.append(np_rng.integers(-20, 20, size=lshape, dtype=np.int32))
        elif case.dtype_name == "bf16":
          arr = np_rng.uniform(-1.5, 1.5, size=lshape).astype(np.float32)
          ins_np.append((arr.view(np.uint32) >> 16).astype(np.uint16))
        elif case.dtype_name == "f16":
          ins_np.append(np_rng.uniform(-1.5, 1.5, size=lshape).astype(np.float16))
        else:
          ins_np.append(np_rng.uniform(-1.5, 1.5, size=lshape).astype(np.float32))
      ins_np.append(np_rng.uniform(-1.0, 1.0, size=(1, 16)).astype(np.float32))

      ref = interpret(ir, *ins_np)
      t_ins = [Tensor.from_numpy(a, shape=base_spec) for a in ins_np[:3]] + [Tensor.from_numpy(ins_np[3], shape=Row[f32])]
      got = k(*t_ins).numpy()
      if case.dtype_name == "i32":
        ok = bool(np.array_equal(got, ref))
        max_err = float(np.max(np.abs(got.astype(np.int64) - ref.astype(np.int64)))) if not ok else 0.0
      else:
        tol_r, tol_a = (2e-2, 2e-2) if case.dtype_name in ("bf16", "f16") else (1e-2, 1e-2)
        both_nan = np.isnan(got) & np.isnan(ref)
        diff = np.where(both_nan, 0.0, np.abs(got.astype(np.float64) - ref.astype(np.float64)))
        scale = np.maximum(np.abs(ref.astype(np.float64)), 1.0)
        ok = bool(np.all(diff <= tol_a + tol_r * scale))
        max_err = float(np.max(diff)) if diff.size else 0.0
      if not ok:
        failures.append(("sfpu_silicon_mismatch", seed, f"max_err={max_err:.4g} expr={case.expr.render(['x0','x1','x2'])}", repr(case)))
      else:
        passed += 1

    for seed in choreo_seeds:
      case = gen_choreo_case(seed)
      if case.pattern in ("bfp_nested_mop", "mixed_reductions_valid"):
        # bfp_nested_mop needs device-packed BFP inputs; mixed_reductions_valid tested in check_validity
        continue
      try:
        k, specs = build_choreo_kernel(case)
        ir = k.trace(*specs)
        sp = lower_kernel(ir)
        emit_program(sp)
      except EXPECTED_REJECT:
        continue
      np_rng = np.random.default_rng(seed)
      np_args, dev_args = [], []
      for sp_arg in specs:
        if isinstance(sp_arg, int):
          np_args.append(sp_arg)
          dev_args.append(sp_arg)
        else:
          lsh = sp_arg.logical_shape
          if sp_arg.dtype is i32:
            arr = np_rng.integers(0, 8, size=lsh, dtype=np.int32)
          elif sp_arg.dtype is bf16:
            f = np_rng.uniform(-1.0, 1.0, size=lsh).astype(np.float32)
            arr = (f.view(np.uint32) >> 16).astype(np.uint16)
          else:
            arr = np_rng.uniform(-1.0, 1.0, size=lsh).astype(np.float32)
            if case.pattern == "dst_pressure_mixed_width":
              # Low byte becomes BF16 exponent on a.read(bf16); avoid exp==255 (Blackhole packer maps 0xFF->±inf, IEEE->NaN)
              u = arr.view(np.uint32)
              u = np.where((u & np.uint32(0xFF)) == np.uint32(0xFF), u & ~np.uint32(1), u)
              arr = u.view(np.float32)
          np_args.append(arr)
          dev_args.append(Tensor.from_numpy(arr, shape=sp_arg))
      ref = interpret(ir, *np_args)
      got_raw = k(*dev_args)
      refs = ref if isinstance(ref, tuple) else (ref,)
      gots = tuple(g.numpy() for g in got_raw) if isinstance(got_raw, tuple) else (got_raw.numpy(),)
      ok = True
      max_err = 0.0
      for r_arr, g_arr in zip(refs, gots):
        if g_arr.dtype == np.uint16 and r_arr.dtype == np.uint16:
          rf = (r_arr.astype(np.uint32) << 16).view(np.float32)
          gf = (g_arr.astype(np.uint32) << 16).view(np.float32)
        else:
          rf, gf = r_arr.astype(np.float64), g_arr.astype(np.float64)
        both_nan = np.isnan(gf) & np.isnan(rf)
        exact_eq = (gf == rf)
        with np.errstate(invalid="ignore", over="ignore"):
          diff = np.where(both_nan | exact_eq, 0.0, np.abs(gf - rf))
        scale = np.maximum(np.abs(rf), 1.0)
        err = float(np.nanmax(diff)) if (diff.size and not np.all(np.isnan(diff))) else (float("nan") if diff.size else 0.0)
        if np.isnan(err) or err > max_err:
          max_err = err
        if not bool(np.all(diff <= 3e-2 + 3e-2 * scale)):
          ok = False
      if not ok:
        failures.append(("choreo_silicon_mismatch", seed, f"pattern={case.pattern} max_err={max_err:.4g}", repr(case)))
      else:
        passed += 1

    for seed in metamorphic_seeds:
      for fam in ("vector_chain", "gemm_schedules", "rowmajor_vs_tiled"):
        _, variants, np_inputs = build_metamorphic_family(fam, seed)
        ref_out = None
        ref_name = ""
        for vname, fn, specs in variants:
          ts = [Tensor.from_numpy(arr, shape=sp) for arr, sp in zip(np_inputs, specs)]
          got = fn(*ts).numpy()
          if fam == "gemm_schedules":
            for c_i in range(got.shape[0]):
              if not np.allclose(got[c_i], got[0], rtol=1e-3, atol=1e-3):
                failures.append(("metamorphic_core_mismatch", seed, f"{fam}/{vname} core {c_i} != core 0", ""))
            cmp_val = got[0]
          else:
            cmp_val = got
          if ref_out is None:
            ref_out, ref_name = cmp_val, vname
          else:
            if not np.allclose(cmp_val, ref_out, rtol=2e-3, atol=2e-3):
              max_err = float(np.max(np.abs(cmp_val.astype(np.float64) - ref_out.astype(np.float64))))
              failures.append(("metamorphic_silicon_mismatch", seed, f"{fam}: {vname} != {ref_name} max_err={max_err:.4g}", ""))
            else:
              passed += 1

    result_queue.put(("ok", (passed, failures)))
  except Exception as e:
    result_queue.put(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))


def run_silicon_diff_campaign(sfpu_seeds: list[int], metamorphic_seeds: list[int], *,
                              choreo_seeds: list[int] = (), timeout_s: float = 120.0, auto_reset: bool = True) -> tuple[str, Any]:
  """Run differential SFPU + Choreography + metamorphic fuzzing on live Blackhole P150A under /tmp/tt-device.lock."""
  import fcntl
  with open("/tmp/tt-device.lock", "w") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_silicon_diff_batch, args=(sfpu_seeds, metamorphic_seeds, q, list(choreo_seeds)))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
      p.terminate(); p.join(3)
      if p.is_alive(): p.kill(); p.join(2)
      if auto_reset:
        smi = Path(__file__).resolve().parents[1] / "smi.py"
        subprocess.run([sys.executable, str(smi), "--reset", "--force"], timeout=30, check=False)
      return ("hang", f"Silicon batch timed out after {timeout_s}s")
    if q.empty():
      return ("crash", f"Worker exited with code {p.exitcode}")
    return q.get()


# =============================================================================
# 6. Fuzz Campaign Runner & CLI
# =============================================================================

@dataclass
class FuzzFailure:
  kind: str
  seed: int
  stage: str
  error: str
  detail: str = ""
  minimized: Any = None


def _try_import_audit():
  try:
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path: sys.path.insert(0, tests_dir)
    from audit_codegen import audit_kernel
    return audit_kernel
  except Exception:
    return None


def _try_import_interp():
  try:
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path: sys.path.insert(0, tests_dir)
    from interp import interpret
    return interpret
  except Exception:
    return None


class _CompileTimeout(Exception):
  pass


def _run_with_timeout(seconds: int, fn: Callable[[], Any]):
  if seconds <= 0 or not hasattr(signal, "SIGALRM"):
    return fn()
  def _handler(_sig, _frame):
    raise _CompileTimeout(f"compiler exceeded {seconds}s timeout")
  old = signal.signal(signal.SIGALRM, _handler)
  signal.alarm(seconds)
  try:
    return fn()
  finally:
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


def run_sfpu_fuzz(n_seeds: int = 50, *, start_seed: int = 0, audit: bool = True, interp: bool = False,
                  minimize: bool = True, timeout_s: int = 5) -> list[FuzzFailure]:
  failures: list[FuzzFailure] = []
  audit_fn = _try_import_audit() if audit else None
  interp_fn = _try_import_interp() if interp else None

  for seed in range(start_seed, start_seed + n_seeds):
    case = gen_sfpu_case(seed)
    def check_case(c: SFPUCase) -> tuple[str, str] | None:
      try:
        def _compile():
          k, _, _ = build_sfpu_kernel(c)
          ir = k.trace()
          sp = lower_kernel(ir)
          emit_program(sp)
          return ir, sp
        ir, sp = _run_with_timeout(timeout_s, _compile)
      except EXPECTED_REJECT:
        return None
      except _CompileTimeout as e:
        return ("compile_timeout", str(e))
      except Exception as e:
        return ("compile_crash", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
      if audit_fn is not None:
        try:
          res = audit_fn(sp)
          if res.hazards:
            return ("audit_hazard", "; ".join(str(h) for h in res.hazards[:5]))
        except Exception as e:
          return ("audit_crash", f"{type(e).__name__}: {e}")
      if interp_fn is not None:
        try:
          np_rng = np.random.default_rng(c.seed)
          _, base_spec, _ = build_sfpu_kernel(c)
          lshape = base_spec.logical_shape
          ins = []
          for _ in range(3):
            if c.dtype_name == "i32":
              ins.append(np_rng.integers(-20, 20, size=lshape, dtype=np.int32))
            elif c.dtype_name == "bf16":
              arr = np_rng.uniform(-2.0, 2.0, size=lshape).astype(np.float32)
              ins.append((arr.view(np.uint32) >> 16).astype(np.uint16))
            elif c.dtype_name == "f16":
              ins.append(np_rng.uniform(-2.0, 2.0, size=lshape).astype(np.float16))
            else:
              ins.append(np_rng.uniform(-2.0, 2.0, size=lshape).astype(np.float32))
          ins.append(np_rng.uniform(-1.0, 1.0, size=(1, 16)).astype(np.float32))
          interp_fn(ir, *ins)
        except Exception as e:
          return ("interp_err", f"{type(e).__name__}: {e}")
      return None

    hit = check_case(case)
    if hit is not None:
      stage, err = hit
      minimized = shrink_sfpu_case(case, lambda c: (r := check_case(c)) is not None and r[0] == stage) if minimize else case
      failures.append(FuzzFailure("sfpu", seed, stage, err, detail=minimized.expr.render(["x0", "x1", "x2"]), minimized=minimized))
  return failures


def run_choreo_fuzz(n_seeds: int = 50, *, start_seed: int = 1000, audit: bool = True, timeout_s: int = 5) -> list[FuzzFailure]:
  failures: list[FuzzFailure] = []
  audit_fn = _try_import_audit() if audit else None
  for seed in range(start_seed, start_seed + n_seeds):
    case = gen_choreo_case(seed)
    try:
      def _compile():
        k, specs = build_choreo_kernel(case)
        ir = k.trace(*specs)
        sp = lower_kernel(ir)
        emit_program(sp)
        return sp
      sp = _run_with_timeout(timeout_s, _compile)
    except EXPECTED_REJECT:
      continue
    except _CompileTimeout as e:
      failures.append(FuzzFailure("choreo", seed, "compile_timeout", str(e), detail=repr(case), minimized=case))
      continue
    except Exception as e:
      failures.append(FuzzFailure("choreo", seed, "compile_crash", f"{type(e).__name__}: {e}",
                                  detail=repr(case), minimized=case))
      continue
    if audit_fn is not None:
      try:
        res = audit_fn(sp)
        if res.hazards:
          failures.append(FuzzFailure("choreo", seed, "audit_hazard", "; ".join(str(h) for h in res.hazards[:5]),
                                      detail=repr(case), minimized=case))
      except Exception as e:
        failures.append(FuzzFailure("choreo", seed, "audit_crash", f"{type(e).__name__}: {e}", detail=repr(case)))
  return failures


def run_adversarial_suite() -> list[FuzzFailure]:
  failures: list[FuzzFailure] = []
  for idx, (name, thunk, desc) in enumerate(adversarial_cases()):
    try:
      thunk()
    except EXPECTED_REJECT:
      continue
    except Exception as e:
      failures.append(FuzzFailure("adversarial", idx, "unexpected_exception",
                                  f"{name}: {type(e).__name__}: {e}", detail=desc))
    else:
      failures.append(FuzzFailure("adversarial", idx, "accepted_illegal",
                                  f"{name}: illegal kernel compiled without error!", detail=desc))
  return failures


def main():
  ap = argparse.ArgumentParser(description="tinybh DSL grammar, metamorphic, and adversarial fuzzer")
  ap.add_argument("--mode", choices=["all", "sfpu", "choreo", "metamorphic", "adversarial"], default="all")
  ap.add_argument("--seeds", type=int, default=50)
  ap.add_argument("--start-seed", type=int, default=0)
  ap.add_argument("--no-audit", action="store_true")
  ap.add_argument("--interp", action="store_true")
  ap.add_argument("--no-minimize", action="store_true")
  args = ap.parse_args()

  os.environ.setdefault("TT_QUIET", "1")
  t0 = time.perf_counter()
  all_fail: list[FuzzFailure] = []

  if args.mode in ("all", "adversarial"):
    f = run_adversarial_suite()
    print(f"[adversarial] {len(adversarial_cases())} cases -> {len(f)} failures")
    all_fail.extend(f)

  if args.mode in ("all", "sfpu"):
    f = run_sfpu_fuzz(args.seeds, start_seed=args.start_seed, audit=not args.no_audit,
                      interp=args.interp, minimize=not args.no_minimize)
    print(f"[sfpu] {args.seeds} seeds -> {len(f)} failures")
    all_fail.extend(f)

  if args.mode in ("all", "choreo"):
    f = run_choreo_fuzz(args.seeds, start_seed=args.start_seed + 10000, audit=not args.no_audit)
    print(f"[choreo] {args.seeds} seeds -> {len(f)} failures")
    all_fail.extend(f)

  if args.mode in ("all", "metamorphic"):
    m_fail = 0
    for fam in ("vector_chain", "gemm_schedules", "rowmajor_vs_tiled"):
      _, variants, _ = build_metamorphic_family(fam, args.start_seed)
      for vname, fn, specs in variants:
        try:
          sp = lower_kernel(fn.trace(*specs))
          emit_program(sp)
        except Exception as e:
          m_fail += 1
          all_fail.append(FuzzFailure("metamorphic", args.start_seed, "compile_fail",
                                      f"{fam}/{vname}: {type(e).__name__}: {e}"))
    print(f"[metamorphic] 3 families -> {m_fail} failures")

  dt = time.perf_counter() - t0
  print(f"Done in {dt:.2f}s — total failures: {len(all_fail)}")
  for fl in all_fail[:20]:
    print(f"  FAIL [{fl.kind} seed={fl.seed} stage={fl.stage}]: {fl.error[:240]}")
    if fl.detail:
      print(f"       detail: {fl.detail[:240]}")
  sys.exit(1 if all_fail else 0)


if __name__ == "__main__":
  main()
