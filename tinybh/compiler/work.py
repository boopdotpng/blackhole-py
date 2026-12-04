"""What a launch asks of each core: arithmetic and DRAM bytes, counted from the traced IR by evaluating its scalar
program on the host with the launch's real arguments (loop bounds, core ids). profile=True puts these next to the
measured time and DRAM-port counters to get achieved FLOPS, bandwidth and how close each is to the chip's peak."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import ir
from .split import _SBIN_EVAL

FACE = 128   # values in one 8 x 16 Dst face

# Peaks per core per cycle (p150a, measured where noted)
MVMUL_FLOPS = 4096     # one MVMUL = 8x16x16 multiply-adds, one per cycle (boop-docs matmul/results/compute-only-peak.md)
SFPU_LANES = 32        # one SFPU instruction operates on 32 values
DRAM_PIN_GBS = 514.6   # 8 GDDR6 controllers at 2.01 GHz (boop-docs hardware/gddr6.md)

@dataclass
class Work:
  """Per-core totals, one entry per worker of the launch."""
  mm_flops: np.ndarray     # matrix unit: 2 x multiply-adds
  elw_ops: np.ndarray      # FPU elementwise values
  sfpu_ops: np.ndarray     # SFPU values (each arithmetic / compare / select / reduce step on one value)
  dram_rd: np.ndarray      # bytes the kernel reads from DRAM / host buffers
  dram_wr: np.ndarray
  exact: bool              # False when a loop bound or branch depended on data and was estimated

def _cost(op, k: ir.Kernel) -> tuple[float, float, float]:
  """(matrix flops, FPU elementwise values, SFPU values) for one execution of op."""
  if isinstance(op, ir.MatmulTile): return 2.0 * op.dst.faces * FACE * 32, 0, 0   # [M x 32] += [M x 32] @ [32 x 32]
  if isinstance(op, ir.Mvmul): return 2.0 * 8 * 16 * 16 * op.n, 0, 0   # n MVMULs of 8x16 @ 16x16
  if isinstance(op, ir.FpuElw): return 0, op.n * FACE, 0
  if isinstance(op, (ir.VBin, ir.VUnary, ir.VSel, ir.VReduce, ir.VRowReduce)): return 0, 0, op.n * FACE
  if isinstance(op, ir.VTileReduce): return 0, 0, 8 * FACE
  return 0, 0, 0

def _nodes(ops: list):
  """Every op, including loops and ifs, through nested bodies."""
  for op in ops:
    yield op
    if isinstance(op, ir.Loop): yield from _nodes(op.body)
    elif isinstance(op, ir.If): yield from _nodes(op.then_body); yield from _nodes(op.else_body)
    elif isinstance(op, ir.Raw): yield from _nodes(op.body)

def count(k: ir.Kernel, bound: dict, grid: tuple[int, int, int], iter_limit: int = 1 << 16) -> Work:
  gx, gy, n = grid
  cores = [(x, y) for x in range(gx) for y in range(gy)][:n]
  args = {p.offset: bound[p.name] & 0xFFFFFFFF for p in k.params if p.space is ir.Space.ARG}
  out = np.zeros((5, n))
  exact = [True]

  for c, (x, y) in enumerate(cores):
    env: dict[int, int | None] = {}
    def ev(v):
      return v if isinstance(v, int) else env.get(v.id) if isinstance(v, ir.SVal) else None
    def run(seq: list, scale: float):
      for op in seq:
        if isinstance(op, ir.SImm): env[op.dst.id] = op.val
        elif isinstance(op, ir.SMov): env[op.dst.id] = ev(op.val)
        elif isinstance(op, ir.SArg): env[op.dst.id] = args.get(op.offset)
        elif isinstance(op, ir.SCore): env[op.dst.id] = {"x": x, "y": y, "id": x * 10 + y, "device": 0}[op.field]
        elif isinstance(op, ir.SLd): env[op.dst.id] = None
        elif isinstance(op, ir.SBin):
          a, b = ev(op.a), ev(op.b)
          try: env[op.dst.id] = None if a is None or b is None else _SBIN_EVAL[op.op](a, b)
          except ZeroDivisionError: env[op.dst.id] = None
        elif isinstance(op, ir.Loop): loop(op, scale)
        elif isinstance(op, ir.If):
          cond = ev(op.cond)
          if cond is None: exact[0] = False; run(op.then_body, scale)   # data-dependent: count the then-arm
          else: run(op.then_body if cond else op.else_body, scale)
        elif isinstance(op, ir.Raw): run(op.body, scale)
        elif isinstance(op, ir.StreamFill):   # DRAM bytes on the group's leader only
          if (ev(op.leader[0]), ev(op.leader[1])) == (x, y): out[3, c] += scale * op.nbytes * op.rows
        elif isinstance(op, (ir.DmaRd, ir.DmaWr)):
          nb = ev(op.nbytes)
          if nb is None: exact[0] = False; continue
          if op.ext.space is not ir.Space.ARG: out[3 if isinstance(op, ir.DmaRd) else 4, c] += scale * nb
        else:
          mm, elw, sf = _cost(op, k)
          out[0, c] += scale * mm; out[1, c] += scale * elw; out[2, c] += scale * sf
    def loop(op: ir.Loop, scale: float):
      s, e = ev(op.start), ev(op.end)
      if s is None or e is None: exact[0] = False; return
      trips = range(s, e, op.step)
      if not trips: return
      # The body's work is the same every iteration unless its control flow depends on the induction variable or on
      # a value the body changes: then step through (up to iter_limit iterations, scaled after that).
      varying = {op.iv.id} | {o.dst.id for o in _nodes(op.body) if isinstance(o, (ir.SMov, ir.SLd))}
      for o in _nodes(op.body):
        if isinstance(o, ir.SBin) and any(isinstance(v, ir.SVal) and v.id in varying for v in (o.a, o.b)): varying.add(o.dst.id)
      def uses(v): return isinstance(v, ir.SVal) and v.id in varying
      dependent = any(isinstance(o, ir.Loop) and (uses(o.start) or uses(o.end)) or isinstance(o, ir.If) and uses(o.cond)
                      for o in _nodes(op.body))
      if not dependent:
        env[op.iv.id] = trips[0]
        run(op.body, scale * len(trips))
        return
      steps = trips[:iter_limit]
      if len(steps) < len(trips): exact[0] = False
      for v in steps:
        env[op.iv.id] = v
        run(op.body, scale * len(trips) / len(steps))
    run(k.body, 1.0)
  return Work(*out, exact=exact[0])
