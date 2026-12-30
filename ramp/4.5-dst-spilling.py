"""
Ramp 4.5: Dst allocation, half-rotation, auto-spilling, and `Dst is full`.

Every Tensix core has ONE FP32 accumulator register file (`Dst`):
  512 rows x 16 cols = 32 FP32 faces (16x16 each), split into TWO 16-face halves:
    - Half 0: rows 0..255   (16 FP32 faces)
    - Half 1: rows 256..511 (16 FP32 faces)

This file runs completely offline (`PYTHONPATH=. python3 ramp/4.5-dst-spilling.py`)
and shows all 4 regimes of the Dst allocator in `tinybh/compiler/lower.py`.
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
3. AUTOMATIC PASS CAPPING & L1 SPILLING (`select()` & `place()` in `lower.py`).
Hold > 16 FP32 faces live in Dst at once (or > 8 distinct Dst operands in one SFPU pass)
and lowering automatically rescues the kernel:
  a) Caps fused SFPU passes in `select()` to <= 8 distinct external Dst operands.
  b) Picks long-lived victim faces in `place()`, emits `PACK` to L1 scratch + `UNPACK` before use
     (`note: auto-spilled %... to L1 %...`).

It works correctly — but spills cost extra PACK/UNPACK/SYNC cycles.
Compare `spilling_sum` (holds all 18 faces live at once) vs `streaming_sum` (accumulates
as it goes -> 0 spills, 1 face in Dst!). Try changing `N_LIVE = 18` to `8`.
"""
N_LIVE = 18

@bh.kernel(cores=1)
def spilling_sum(g: bh.Graph, xs: bh.DRAM):
  vals = [xs[i].read() + 1.0 for i in range(N_LIVE)]
  total = vals[0]
  for v in vals[1:]:
    total = total + v
  return total.dram(dtypes.f32)

@bh.kernel(cores=1)
def streaming_sum(g: bh.Graph, xs: bh.DRAM):
  for i, s in g.loop(xs.shape[0], carry=dict(acc=bh.zeros(16, 16))):
    s.next(acc=s.acc + xs[i].read() + 1.0)
  return s.acc.dram(dtypes.f32)

xs_desc = Buffer(N_LIVE, 16, 16, dtypes.f32)
p3_spill = spilling_sum.lower(xs_desc, to="place")
p3_clean = streaming_sum.lower(xs_desc, to="place")
print("\n=== 3a. AUTO-SPILL (18 live faces -> spilled to L1) ===")
print("\n".join(f"  {n}" for n in p3_spill.lowering_notes))
print("\n=== 3b. STREAMING FIX (0 spills, 1 face in Dst) ===")
print(p3_clean.summary())
assert not p3_clean.lowering_notes


"""
4. HARD LIMIT (SINGLE OP > 16 FACES) & THE TWO ESCAPE HATCHES.
`place()` can spill *between* ops, but a SINGLE atomic value/carry larger than 16 FP32 faces
cannot fit in one Dst half — the compiler rejects it with `ValueError` (`Dst cannot fit...`
or `Dst is full`). Two fixes:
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
assert not p4.lowering_notes
print("  fixed with g.loop -> 0 spills, fits cleanly in 1 Dst face!")


"""
Next: ramp/5-verify-precision-and-sim.py covers Lean 4 formal verification,
precision auditing across multi-kernel queues, and the GNN cycle simulator.
"""
