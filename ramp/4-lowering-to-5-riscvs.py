"""
Ramp 4: Stepping through the 5 compiler passes by hand (offline, no card needed).

Just like running tinygrad PatternMatchers manually:
  trace -> select -> place -> split -> emit

Run this file and tweak the kernels to watch each pass react:
  PYTHONPATH=. python3 ramp/4-lowering-to-5-riscvs.py
"""
from tinybh import Buffer, dtypes
from tinybh.compiler.emit import emit
from tinybh.compiler.lower import place, select, split
import tinybh as bh


@bh.kernel(cores=4)
def epilogue(g: bh.Graph, x: bh.DRAM, bias: bh.DRAM):
  out = g.dram(x)
  b = bias.read()
  for i in g.shard(x.shape[0]):
    # Try changing this line to `((x[i].read() + b) * 0.5).silu()` — watch `select`
    # split 1 fused SFPU pass into 2 passes when register pressure exceeds 8 LRegs!
    # Try adding `depth=1` on `x[i].read(depth=1)` — watch `ring_credit` vanish in `place`!
    out[i].write((x[i].read() + b).silu())
  return out

x_desc = Buffer(64, 16, 16, dtypes.bf16)  # 16 faces/core (> ring depth 8 -> triggers ring_credit)
b_desc = Buffer(1, 16, 16, dtypes.f32)


"""
1. TRACE: Python builds a lazy hash-consed SFPU DAG (`LaneExpr`), materialized into 12-op IR
   only on effects (`out[i].write`). Notice the 3 separate SFPU ops (`add`, `silu`, `round_bf16`).
"""
p0 = epilogue.lower(x_desc, b_desc, to="trace")
print("\n=== 1. TRACE ===")
print(p0.summary())


"""
2. SELECT: picks concrete HW plans (`widen bf16->f32`, `f32->bf16`) and fuses adjacent SFPU ops
   into a single 8-LReg pass over Dst (2-way L0/L1 interleaving + `SFPLOADMACRO`).
   Watch ops 6, 7, 8 collapse into ONE `SFPU` op!
"""
p1 = select(p0)
print("\n=== 2. SELECT ===")
print(p1.summary())


"""
3. PLACE: sizes L1 rings (`[L1 depth=8]`), assigns Dst slots, and runs vector-clock sync
   minimization (`ring_credit (credits=7)` lets BRISC/TRISC2 run 7 tiles ahead of consumers).
"""
p2 = place(p1)
print("\n=== 3. PLACE ===")
print(p2.summary())


"""
4. SPLIT: projects the single IR into 5 independent RISC streams and picks sync primitives:
   TRISC<->TRISC uses hardware semaphores `sem0..7` (4-bit counter, bound <= 15);
   BRISC/NCRISC (and overflowed TRISC syncs) use L1 counters in `KERNEL_CTRL`.
"""
p3 = split(p2)
print("\n=== 4. SPLIT (5 RISC STREAMS) ===")
print(p3.summary())


"""
5. EMIT: lowers each stream to RV32IM + Tensix words, runs the Scoreboard (auto-inserts
   `STALLWAIT` before `SEMPOST` and `SFPNOP` hazards), hoists invariant cfg writes, and
   records repeated bodies into `REPLAY` / `MOP` loops.
"""
p4 = emit(p3)
print("\n=== 5. EMIT (LOOP NOTES) ===")
print(p4.summary())
print("\n=== 5b. EMIT (FOLDED 5-RISC DISASM) ===")
from tinybh.tools.disasm import format_disasm
print(format_disasm(p4.binary.image))


if bh.VIZ:
  epilogue.lower(x_desc, b_desc)

"""
Try viewing all 5 stages side-by-side with diffs in VIZ:
  NULL=1 VIZ=1 python3 ramp/4-lowering-to-5-riscvs.py
Next: ramp/4.5-dst-spilling.py
"""
