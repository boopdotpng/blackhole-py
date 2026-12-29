# writing really fast tenstorrent kernels on blackhole, a guide to llms

## high level

There are a few rules / guides in this repo that will make your kernel writing experience much faster and more productive, pay attention:

First, the goal of this repo is to give you (the LLM) the role of "graph compiler". The instruction compiler (reading and turning your UIR into instructions) handles dst allocation, sfpu instruction fusion, config emission, synchronization between cores, noc operations, etc. Your only job is to handle kernel fusion, sharding workloads across many cores (and many devices), and coming up with the most optimal *high level schedule* to run a model and implementing it in the DSL.

The DSL actually just traces Python ops into a 12-op IR (`DMA`, `COMM`, `SCALAR`, `UNPACK`, `FPU`, `SFPU`, `PACK`, `RANGE`, `IF`, `ELSE`, `END`, `SYNC`). You can inspect the lowered stages offline via `kernel.lower(*specs, to="trace"|"select"|"place"|"streams"|"emit").summary()` or `DEBUG=1..3`. You generally never need to go below this level, unless you find a bug in the compiler, wildly inefficient lowering for a kernel, etc.

There are four important tools that help with hillclimbing massively:

### formalization vs tensor spec
When you write or bring up a new model or training loop, write the spec of the model in normal Tensor language (backed by Tinygrad via `bh.verify.Tensor` / `bh.verify.nn` / `bh.verify.function`). `bh.verify` lifts either 1 kernel or your entire model graph into symbolic expressions and proves pure-symbolic math equivalence (using an e-graph — no numerical probing) against the Tensor spec to catch indexing bugs, wrong masks, or wrong reductions before you ever touch a card.

```python
import tinybh as bh
from tinybh import dtypes

x = bh.Buffer((256, 16, 16), dtypes.bf16)
bh.verify.check(activate, lambda x: x.silu(), x)                # returns True, or raises on mismatch
bh.verify.check(bwd, lambda x: (x * x).sum().gradient(x)[0], x) # backward kernels via normal tinygrad .gradient()
```

For primitives not yet lifted by `tinybh.verify` (e.g. `while_loop` scalar recurrences, unordered `route`), verify on silicon against NumPy/PyTorch under `flock /tmp/tt-device.lock`.

### no-device fast sim
In `tinybh.sim`, there is a GNN that takes a kernel's placed IR and outputs predicted cycles on P150. It predicts a wide variety of kernels with 1-2% average error (and full 64-layer model tok/s within 2%, even across two cards), though it may struggle with very odd schedules or newly-added primitives (`while_loop`, `route`, `channel`, shuffles) until retrained. If you find a kernel that the simulator cannot predict cycle count for accurately, add a self-contained repro to `incorrect-sims/` so the model gets trained on it during the next training run.

```python
cyc = my_kernel.cycles(x, b)                         # single kernel (optional params={"pos": 256})
cyc = q.cycles()                                     # whole model Queue (or model.decode.cycles() after running)
```

### precision checking (no-device)
In `bh.verify.precision` (exposed via `.precision()` on kernels and queues), there is a tool that audits every UNPACK, FPU, SFPU, PACK, and `Pack_L1_Acc` op in a kernel or whole model graph against the highest precision Blackhole can physically execute for the declared dtypes. It catches accumulation errors, wrong dtypes, truncation vs rounding, accidental TF32 conversion, and FP16/FP8/BFP hardware hazards. Some precision loss is acceptable if you intentionally trade speed for precision (as long as total model error is within spec).

```python
print(my_kernel.precision(x, b))              # single kernel
q = model.step.capture(x, b)                  # capture multi-kernel model offline into a Queue
print(q.precision())                          # whole-model precision audit (or model.step.precision() after running)
```

### a quick aside
The above three utilities run completely offline, without a card. 90%+ of model development and kernel hillclimbing should happen offline before ever loading weights onto a card. Reserve real hardware runs for final accuracy checks, sim discrepancies, and benchmarks — and always wrap hardware commands in `flock /tmp/tt-device.lock` so concurrent runs don't collide on the cards.

### DEBUG=1..3 & VIZ=1
`DEBUG=1..3` prints colorized compiler & runtime output straight to the terminal (offline or on-device): `1` = 1-line per launch (`*** TT0  name_cores  time  precision`), `2` = clean lowered IR (RISC owners, inline ring depths & syncs), `3` = compact 5-RISC disassembly (folded config writes, no encoding col; `DEBUG=4` unfolds every raw `RMWCIB`). You can also set flags in Python code without `os.environ` via `bh.set_context(debug=2, viz=1)`, `bh.DEBUG.value = 2`, or `with bh.Context(DEBUG=2):`.
`VIZ=1` records all 5 IR stages, precision, and 5-RISC disassembly into `/tmp/tinybh_viz.pkl` offline; on silicon it also runs the zero-perturbation X280 OOB hardware profiler (FPU/SFPU/UNPACK/PACK/L1%, NoC GB/s, cycles, per-RISC PC hotspots & stall breakdown). In interactive terminals, `VIZ=1` automatically holds open the local web UI at `http://0.0.0.0:8000` when the script finishes (override with `HOST=`/`PORT=` or `VIZ_HOST=`/`VIZ_PORT=`, or use `VIZ=-1` to save without serving).

```bash
VIZ=1 python3 my_script.py                 # run, save /tmp/tinybh_viz.pkl, and serve http://0.0.0.0:8000
VIZ=-1 python3 my_script.py                # save trace without blocking (override path with VIZ_OUT=...)
flock /tmp/tt-device.lock env VIZ=-1 python3 my_script.py
python3 -m tinybh.tools.viz                # CLI overview table of saved trace
python3 -m tinybh.tools.viz my_kernel --stage all --precision --asm --workers --grid
python3 -m tinybh.tools.viz --serve        # re-open saved trace in web UI
```

## blackhole kernel-writing tips

- **Abuse L1.** Every core has ~1.4 MB of SRAM per core. Keep weights, KV slices, and intermediates resident in L1 across kernels instead of round-tripping to DRAM. For small models/demos, load weights straight into L1 with `bh.Buffer.from_numpy(..., tilize=True, l1=True)` or `bh.Buffer.shard_l1(...)`.
- **No real FP32 matrix path.** True FP32 arithmetic only runs on the SFPU (`+`, `-`, `*`). Moving FP32 values into the FPU's SrcA/SrcB registers (`@`, `elwadd`, `elwsub`, `elwmul`, `.to_src()`) silently truncates them to TF32 (10-bit mantissa). Fine if intentional, otherwise a sneaky source of precision loss.
- **Tilized (`TILED`) vs `ROW_MAJOR`.** Blackhole Tensix math works on native **16×16 faces** (or short `{1, 2, 4, 8}×16` faces), *not* tt-metal's 32×32 tiles. The last two dimensions of a `Buffer` shape are `(H, W)` in elements; earlier dimensions are block axes (so `(4, 1, 16)` is four 1×16 vectors, `(1, 64)` or 1D `64` is one 1×64 vector of four `1×16` faces, and `(32, 48)` packs into physical `(2, 3, 16, 16)` faces). `tilize=True` pads `(H, W)` to face multiples (and promotes 1D `(W,)` to `(1, W)` `1×16` faces), tracks `valid=(H, W)`, and `.numpy()` strips padding back automatically. `ROW_MAJOR` is contiguous host rows — use it for host I/O or row-major output strips (`pack(..., layout=bh.ROW_MAJOR)`), never for face-indexed math. BFP8/BFP4 require full 16×16 faces (`Buffer.from_numpy(w, dtypes.bfp8, tilize=True)` packs natively; `extra/bfp.py` also provides standalone NumPy helpers).
- **On-chip X280 sampling (1-card & 2-card TP=2).** Always write LM-head / vector logits to DRAM as **1D (`g.dram(V, dt)`), `(..., 1, 16)`, or `layout=bh.ROW_MAJOR`** (never padded `16×16` faces) so `tinybh.x280.sample(logits, ...)` hits the 16-hart + RVV fast path (`face_stride == 0`) instead of a 16× slower strided scalar path. Compose DSL kernels and X280 sampling in **one** `@bh.jit` / `Queue` (no host round-trip between `body → head → sample`); pass `[logits_rank0, logits_rank1]` for automatic 2-card TT-link gather + exact global sampling, and `out="dram"` (or a DRAM `Buffer`) to feed `tok_buf.read().scalar(0)` straight into the next DSL kernel.
- **Watch Dst pressure.** Dst holds 16 FP32 faces per half (32 total with half-rotation). Holding too many live tiles in Dst forces the compiler to auto-spill to L1 — check `DEBUG=2` or `VIZ=1` for `auto-spilled` notes.
- **FPU vs SFPU elementwise.** `a.elwadd(b)`, `a.elwsub(b)`, `a.elwmul(b)` run on the FPU over matching L1 (or `.to_src()`) faces (`{1, 2, 4, 8, 16}×16`; `elwadd`/`elwsub` run at dual-bank ~236 B/cyc; one operand can be `.T` on `16×16` faces, only the left for `elwsub`; SrcB supports `bcast='row'|'col'|'scalar'` or `.bcast(...)`). Regular `+`, `-`, `*` run on the SFPU at full FP32.
- **Fidelity & L1 accumulation.** `a.matmul(b, fidelity=1..4)` (and `elwmul`) scales linearly in cost with phases (`bf16` exact=3, `f16/tf32`=4, `bfp8`=2, `bfp4`=1). Never use `Pack_L1_Acc` with FP16 (hardware NaN/underflow-saturation bug). BF16 `Pack_L1_Acc` accumulates in 7-bit BF16 per slab — accumulate in FP32 L1 scratch (`g.l1(shape, dtypes.f32)`) if you need full precision.
- **Keep the 5 RISCs overlapped.** Use `g.loop` / `g.blocks` with default `depth=None` on `x.read()` so BRISC/NCRISC/TRISC0–2 pipeline with up to 8 ring slots (set `depth=1` only when tight on L1). Always inspect `DEBUG=2` or `VIZ=1` to verify ring depths, handshakes, and MOP fast paths.

## dsl reference (fast walkthrough)

### 1. kernels, buffers, and launching
```python
import numpy as np
import tinybh as bh
from tinybh import dtypes

@bh.kernel                          # all active workers (P150=140 offline); or cores=4 / cores=dev.all
def activate(g, x, bias, *, fast=False):
  out = g.dram(x)                   # DRAM output matching x's shape & dtype
  b = bias.read()                   # loaded once; compiler auto-hoists loop-invariant L1 unpacks into Dst
  for i in g.shard(x.shape[0]):     # split leading dim contiguously across workers
    out[i] = (x[i].read() + b).silu(fast=fast)
  return out

# Offline descriptors (no card needed):
x_spec = bh.Buffer((256, 16, 16), dtypes.bf16)   # DRAM descriptor
b_spec = bh.Buffer((16, 16), dtypes.f32)         # dtype defaults to dtypes.f32
l_spec = bh.Buffer((4, 16, 16), dtypes.bf16, l1=True)  # per-worker L1 input descriptor

# Inspect offline:
activate.cycles(x_spec, b_spec)                  # GNN cycle estimate
print(activate.precision(x_spec, b_spec))        # precision / quirk audit
k_fast = activate.specialize(fast=True)          # bind static options (after `*`)
# Run with DEBUG=1..3 (summary+timing / lowered IR / 5-RISC disasm) or VIZ=1 for full inspection.
```

**Uploading, generating & sharding data:**
```python
w = np.random.randn(4, 32, 48).astype(np.float32)
buf = bh.Buffer.from_numpy(w, dtypes.bf16, tilize=True)              # DRAM, tilized + padded
raw_rows = bh.Buffer.from_numpy(w, layout=bh.ROW_MAJOR)              # DRAM, contiguous rows
r = bh.Buffer.randn((32, 32), dtypes.bf16)                           # also .zeros, .ones, .full, .arange, .empty
buf.numpy()                                                          # un-tilized logical shape (raw=True for faces)

# Direct to worker L1 (great for small L1-resident models / demos):
rep = bh.Buffer.from_numpy(w[0], dtypes.bf16, tilize=True, l1=True)          # replicate to all workers
rep4 = bh.Buffer.from_numpy(w[0], dtypes.bf16, tilize=True, cores=4)         # replicate to workers 0..3
sh = bh.Buffer.shard_l1(w, 0, tilize=True)                                   # shard axis 0 -> worker cid (0..3)
sh_custom = bh.Buffer.shard_l1(w, [c0, c1], lambda rank, x, y: (rank, x) if x < 4 else None, tilize=True)
# Also works on an existing DRAM Buffer: bh.Buffer.shard_l1(dram_buf)
# Read back one worker's L1: sh.numpy(worker=0)
# Free persistent L1 buffers explicitly when done: sh.free()

# BFP8 / BFP4 packing (native in Buffer.from_numpy, or standalone via extra/bfp.py):
w_bfp8 = bh.Buffer.from_numpy(w, dtypes.bfp8, tilize=True)

# Run live OR with NULL=1 (no hardware — real DRAM/L1 heaps, Queue, DEBUG, VIZ, precision, sim, verify):
class Model:
  @bh.jit
  def decode(self, x, pos): return step_k(x, self.w, pos=pos)

pos = bh.Variable("pos", 0, max_ctx - 1)
for i in range(n_tokens):
  out = model.decode(x, pos.bind(i))          # captures Queue on call 1, patches `pos` on replay

# Inspect after running (live or under NULL=1):
print(model.decode.precision())
model.decode.cycles()
bh.verify.check(model.decode, ref_model)
```

### 2. worker coordinates, parameters, and control flow
- **Workers:** `g.core.id` (`x * g.grid.rows + y`), `g.core.x`, `g.core.y`, `g.core.row`, `g.core.col`, `g.core.all`, `g.core[1:3]`, `g.rect(x, y, w, h, root=..., noc=0|1)`.
- **Launch scalars:** `pos = g.param("pos", 0, max_ctx)` — RV32 int in `[lo, hi)`, passed as keyword `k(*bufs, pos=7)`. Bounds are auto-narrowed from indexed axes and host-checked before launch.
- **Loops:**
  - Python `range(n)` unrolls at trace time.
  - `for i in g.loop(n):` emits a counted device loop (handles `n == 0`).
  - `for i, s in g.loop(n, carry=dict(acc=bh.zeros((16, 16)), idx=0)): ...; s.next(acc=..., idx=...)` carries Dst tiles and/or RV32 scalars simultaneously (including fused `s.acc + a @ b` FPU `MVMUL` reductions); read final values on `s.acc`, `s.idx` after the loop.
  - `for i, s in g.while_loop(lambda i, s: pred, max_trips=16, carry=...):` tests pure scalar `pred` before each trip up to static `max_trips`.
  - `for i in g.shard(m)` or `for r, c in g.shard(m, n):` contiguous per-worker sharding.
  - `for blk in g.blocks(n, size, first=..., last=...):` yields `Span` (`blk.start`, `blk.stop`, `blk.first`, `blk.last`); index leading axes with `x[blk]`.
- **Branches & roles:**
  - `with g.when(pred): ...` + optional `with g.otherwise(): ...` for conditional effects.
  - `pred.where(a, b)` selects per-worker for a scalar `pred` (branches), or per-element for a lane `pred`.
  - `with g.role(workers) as rank:` restricts execution to a static worker subset (e.g. producer/consumer channels).

### 3. memory, packing, and communication
- **Allocations:** `g.dram(shape, dtype)` (shared output), `g.l1(shape, dtype, shared=False)` (per-worker scratch; returning it makes it persistent; `shared=True` lets peers read after `g.barrier`). `x.view(*shape)` reinterprets contiguous leading/face grouping with zero bytes moved.
- **DMA & packing:**
  - `x.read(depth=None)` reads DRAM → L1 (BRISC); `out[i] = expr` (or `out.write(expr, depth=None)` / `expr.dram(dtype)` for a whole 2D output) packs & writes DRAM (NCRISC) or L1 (TRISC2), auto-sizing DRAM output L1 rings up to depth 8 (override with `depth=1`).
  - `buf[i] += expr` uses hardware `Pack_L1_Acc` (overwrites on first visit, accumulates after).
  - `v.pack(dtype, to=l1_buf[i], add=pred, round=None, relu=False, mask=None, fill=0, layout=bh.TILED, depth=None)` gives explicit control over packing, conditional accumulation, BF16 rounding, ReLU (`True` or positive clamp threshold), hardware edge masking (`mask=(h, w), fill=0|-inf`), output ring depth, and `bh.ROW_MAJOR` output strips.
  - `tile.scalar(i)` loads an RV32 `i32` word from contiguous i32/u32 L1 in face order; `tile.store_l1(i, val)` stores an RV32 word.
- **Collectives & peer transfers:**
  - `x.mcast(to=g.core.row)` (or `g.core.col`, `g.core.all`, `g.rect(...)`) — all participants must agree on group/root/shape.
  - `x.send(to=(tx, ty), source=(sx, sy))` — peer-to-peer L1 exchange.
  - `x.gather(root=(rx, ry), at=slot, count=n)` — gather `n` L1 blocks to `root`.
  - `x.exchange()` — Ethernet swap with paired card's matching worker.
  - `x.l1_copy(to=dst)` — bitwise local NoC copy (preserves BFP exponents & int bits).
  - `g.barrier(group)` publishes `shared=True` L1 as read-only; peers pull with `w.remote_read((x, y))` (or worker id).
  - `ch = g.channel(shape, dtype, depth=2, src=0, dst=workers)` — bounded typed FIFO per `(src, dst)` pair (`ch.push(x, to=...)`, `ch.pop(from_=...)`); statically checked for deadlocks/mismatches.
  - `inbox, n = token.route(to_core=expert, capacity=cap, group=g.core.all)` — data-dependent MoE dispatch into bounded per-worker inbox (`inbox[0:n]`).

### 4. math, reductions, and shuffles (lazy DAG)
Math is pure and lazy (hash-consed, dead math emits nothing, consecutive lane ops auto-fuse into 8-LReg SFPU passes).
- **FPU (L1 operands, result in Dst):**
  - `a @ b` / `a.matmul(b, T=False, fidelity=None)` (`.T` allowed on right operand; `acc + a @ b` accumulates in place).
  - `a.elwadd(b)`, `a.elwsub(b)`, `a.elwmul(b, fidelity=None)` (matching full 16×16 L1 faces; `.T` on one operand, left only for `elwsub`).
- **SFPU lane ops:** `+`, `-`, `*`, `/`, `-x`, `abs(x)`, comparisons `< <= > >= == !=`, bitwise `& | ^ ~ << >>`, `.maximum(y)`, `.minimum(y)`, `.cast(dt)`, `.bitcast(dt)`, `.trunc()`, `.stoch_round(dt)`.
  - Transcendentals (`fast=True` opts into cheaper LUT/poly/macro forms): `.recip()`, `.exp()`, `.exp2()`, `.rsqrt()`, `.sigmoid()`, `.silu()`, `.tanh()`, `.gelu()`, plus exact `.log()`, `.log2()`, `.sqrt()`.
  - Pure sources & coords: `bh.zeros(shape, dt)`, `bh.full(shape, val, dt)`, `bh.splat(rv32_val, shape)`, `bh.stack(*vals)`, `bh.lane_row()`, `bh.lane_col()`, `bh.sfpu.*` raw intrinsics.
- **Reductions & broadcasts:**
  - `x.sum(over=bh.cols)` / `x.max(over=bh.cols)` — row reduce (repeated across 16 cols).
  - `x.sum(over=bh.rows)` / `x.max(over=bh.rows)` — col reduce (1 row per face).
  - `x.sum()` / `x.max()` — full reduce to `(1, 16)`.
  - `x.bcast(row=0)` / `x.bcast(col=0)` / `x.bcast(row=r, col=c)`.
- **Face shuffles & sorting (unpadded faces):**
  - `x.shift_rows(by)`, `x.shift_cols(by)` (zero-filled; negative reverses).
  - `x.swap_adjacent()` (swaps column pairs `2k <-> 2k+1`).
  - `x.rope(cos, sin)` (interleaved rotary embedding; cos/sin repeated across each pair).
  - `x.sort(descending=False)` (10-stage row-wise bitonic sort) and `x.sort_step(distance, size, descending=False)`.
