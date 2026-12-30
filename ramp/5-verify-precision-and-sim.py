"""
Ramp 5: Offline verification, precision auditing, and cycle simulation.

Everything in this file runs completely offline (`PYTHONPATH=. NULL=1 python3 ramp/5-verify-precision-and-sim.py`)
in under 250 ms — no Blackhole card required.
"""
import tinybh as bh
from tinybh import Buffer, Queue, dtypes
from tinybh.verify.safety import check_safe


@bh.kernel
def rms_scale(g: bh.Graph, x: bh.DRAM, w: bh.DRAM):
  out = g.dram(x)
  wt = w.read()
  for i in g.shard(x.shape[0]):
    xi = x[i].read()
    inv = ((xi * xi).sum(over=bh.cols) * (1.0 / 16.0) + 1e-5).rsqrt()
    out[i] = xi * inv * wt
  return out


@bh.kernel
def mm_bf16(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  out = g.dram((a.shape[0], b.shape[0], 16, 16), dtypes.bf16)
  for r, c in g.shard(a.shape[0], b.shape[0]):
    for k, s in g.loop(a.shape[1], carry=dict(acc=bh.zeros(16, 16))):
      s.next(acc=s.acc + a[r, k].read().matmul(b[c, k].read(), fidelity=3))
    out[r, c] = s.acc
  return out


x_spec = Buffer(140, 16, 16, dtypes.bf16)
w_spec = Buffer(16, 16, dtypes.bf16)
a_spec = Buffer(10, 8, 16, 16, dtypes.bf16)
b_spec = Buffer(14, 8, 16, 16, dtypes.bf16)

# 1. Stage-4 Lean 4 safety verification (runs automatically during `split()`, or directly via `check_safe`).
p = rms_scale.lower(x_spec, w_spec, to="streams")
assert check_safe(p)
print("=== 1. LEAN 4 SAFETY VERIFICATION ===")
print(f"  check_safe({p.name}) -> OK (deadlock-free, race-free, in-bounds)")

# 2. Offline precision & hardware-quirk audit (per-kernel or across an entire captured Queue).
print("\n=== 2. PRECISION AUDIT ===")
rep_rms = rms_scale.precision(x_spec, w_spec)
rep_mm = mm_bf16.precision(a_spec, b_spec)
print(rep_rms)
print(rep_mm)

# Multi-kernel Queue capture + precision audit completely offline:
q = Queue.capture(lambda x, w: rms_scale(rms_scale(x, w), w), x_spec, w_spec)
print(q.precision())

# 3. GNN cycle simulator graph encoding & prediction (`BHGRAPH8`).
print("\n=== 3. CYCLE SIMULATOR (`BHGRAPH8`) ===")
from tinybh.sim.graph import encode

p_mm = mm_bf16.lower(a_spec, b_spec, to="place")
nodes, roles, weights, edges, efeats, glob = encode(p_mm)
print(f"  encoded {p_mm.name}: {len(nodes)} nodes (dim={nodes.shape[1]}), {len(edges)} edges, {len(glob)} globals")
try:
  print(f"  predicted cycles (rms_scale): {rms_scale.cycles(x_spec, w_spec):.1f}")
  print(f"  predicted cycles (mm_bf16):   {mm_bf16.cycles(a_spec, b_spec):.1f}")
except FileNotFoundError as e:
  print(f"  weights not trained yet ({e}) — encode() works; run extra/sim/train.py after data collection.")
