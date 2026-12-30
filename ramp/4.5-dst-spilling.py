"""
Ramp 4.5: Dst allocation, half-rotation, explicit L1 spilling, and `Dst is full`.

Every Tensix core has ONE FP32 accumulator register file (`Dst`):
  512 rows x 16 cols = 32 FP32 faces (16x16 each), split into TWO 16-face halves:
    - Half 0: rows 0..255   (16 FP32 faces)
    - Half 1: rows 256..511 (16 FP32 faces)

This file runs completely offline (`PYTHONPATH=. python3 ramp/4.5-dst-spilling.py`)
and shows the Dst allocator regimes in `tinybh/compiler/lower.py`.
"""
from tinybh import Buffer, dtypes
import tinybh as bh


"""
1. NORMAL ALLOCATION & IN-PLACE ROW REUSE (`place` -> `_assign`).
Values are placed greedily in the lowest free Dst rows (`0..255`). Dead rows are freed
immediately, and SFPU ops that read each row before writing overwrite their input in-place.
Notice every value below shares `rows 0..15` (1 face total!).
"""

@bh.kernel(cores=1)
def chain_reuse(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  x = a.read().elwadd(b.read())
  y = (x * 2.0).silu()
  return y.dram(dtypes.bf16)

p1 = chain_reuse.lower(Buffer(16, 16, dtypes.bf16), Buffer(16, 16, dtypes.bf16), to="place")
print("\n=== 1. DST ROW REUSE ===")
print(p1.summary())
assert p1.placement is not None
for o in p1.ops:
  if o.dst and o.dst[0].space == "Dst":
    sl = p1.placement[o.dst[0].id]
    print(f"  {o.dst[0]} ({o.kind}): Dst rows {sl.at}..{sl.end - 1}  ({sl.size // 16} face)")


"""
2. DOUBLE-BUFFERED DST HALF-ROTATION (`[Dst depth=2]` + `credits=1`).
There is no `DValid` handoff between TRISC1 (math) and TRISC2 (pack).
When a loop's accumulator has the half to itself (`zero -> matmul -> pack`, with at most
a setup-free in-place epilogue like `round_bf16`), `_can_rotate_dst` gives it BOTH halves
(32 faces) and alternates halves every trip:
  trip 0: TRISC1 writes rows 0..255    | TRISC2 idle
  trip 1: TRISC1 writes rows 256..511  | TRISC2 packs trip 0 (rows 0..255)
  trip 2: TRISC1 waits for free(sem1), writes rows 0..255 | TRISC2 packs trip 1

`sem1` starts at `credits=1` because half 1 starts empty, so TRISC1 runs 1 trip ahead of TRISC2!
Try adding `.silu()` before `.write(...)` and re-run — watch `[Dst depth=2]` & `credits=1` drop!
"""

@bh.kernel(cores=1)
def matmul_rotate(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  out = g.dram(a)
  for i in g.loop(a.shape[0]):
    out[i].write(bh.zeros(16, 16) + a[i].read() @ b[i].read())
  return out

p2 = matmul_rotate.lower(Buffer(8, 16, 16, dtypes.bf16), Buffer(8, 16, 16, dtypes.bf16), to="emit")
print("\n=== 2. DST HALF-ROTATION ([Dst depth=2], credits=1) ===")
print(p2.summary())


"""
3. EXPLICIT L1 SPILLING & STREAMING (`place()` in `lower.py`).
The compiler never silently spills Dst to L1. Hold > 16 FP32 faces live in Dst at once
and `place()` raises `ValueError: Dst is full`. Fix it explicitly either by:
  a) Spilling long-lived values to L1 with `.pack(dtypes.f32)`, OR
  b) Streaming through a `g.loop` carry (0 spills, 1 face in Dst!).
"""
N_LIVE = 18

@bh.kernel(cores=1)
def overflow_sum(g: bh.Graph, xs: bh.DRAM):
  vals = [(xs[i].read() + 1.0)._pin() for i in range(N_LIVE)]
  total = vals[0]
  for v in vals[1:]:
    total = (total + v)._pin()
  return total.dram(dtypes.f32)

@bh.kernel(cores=1)
def explicit_spill_sum(g: bh.Graph, xs: bh.DRAM):
  acc = g.l1(16, 16, dtypes.f32)
  for i in range(N_LIVE):
    (xs[i].read() + 1.0).pack(to=acc, add=(i > 0))
  return acc.dram(dtypes.f32)

@bh.kernel(cores=1)
def streaming_sum(g: bh.Graph, xs: bh.DRAM):
  for i, s in g.loop(xs.shape[0], carry=dict(acc=bh.zeros(16, 16))):
    s.next(acc=s.acc + xs[i].read() + 1.0)
  return s.acc.dram(dtypes.f32)

xs_desc = Buffer(N_LIVE, 16, 16, dtypes.f32)
try:
  overflow_sum.lower(xs_desc, to="place")
except ValueError as e:
  print("\n=== 3a. OVERFLOW (18 live faces -> rejected loudly) ===")
  print(f"  caught ValueError: {e}")
p3_spill = explicit_spill_sum.lower(xs_desc, to="place")
p3_clean = streaming_sum.lower(xs_desc, to="place")
print("\n=== 3b. EXPLICIT .pack(dtypes.f32) SPILL ===")
print(p3_spill.summary())
print("\n=== 3c. STREAMING FIX (0 spills, 1 face in Dst) ===")
print(p3_clean.summary())


"""
4. HARD LIMIT (SINGLE OP > 16 FACES) & THE TWO ESCAPE HATCHES.
A single value/carry larger than 16 FP32 faces cannot fit in one Dst half — the compiler
rejects it with `ValueError: Dst is full`. Two fixes:
  - Tile/loop over smaller blocks (<= 16 faces per carry in Dst), OR
  - Keep the large accumulator in L1 (~1.4 MB/core!) using `Pack_L1_Acc` (`pack(to=acc, add=...)`).
"""

@bh.kernel(cores=1)
def too_wide_for_dst(g: bh.Graph, x: bh.DRAM):
  # One 17-face tensor (17 > 16 FP32 faces per Dst half) cannot live in Dst all at once:
  return (x.read() + 1.0).dram(dtypes.f32)

try:
  too_wide_for_dst.lower(Buffer(17, 16, 16, dtypes.f32), to="place")
except ValueError as e:
  print("\n=== 4. HARD LIMIT (17 faces > 16) ===")
  print(f"  caught ValueError: {e}")

@bh.kernel(cores=1)
def tiled_in_l1(g: bh.Graph, x: bh.DRAM):
  # Fix: loop 1 face at a time (or accumulate large outputs in L1 with `g.l1(...)`):
  out = g.dram(x)
  for i in g.loop(x.shape[0]):
    out[i].write(x[i].read() + 1.0)
  return out

p4 = tiled_in_l1.lower(Buffer(17, 16, 16, dtypes.f32), to="place")
print("  fixed with g.loop -> 0 spills, fits cleanly in 1 Dst face!")


"""
Next: ramp/5-verify-precision-and-sim.py covers Lean 4 formal verification,
precision auditing across multi-kernel queues, and the GNN cycle simulator.
"""
