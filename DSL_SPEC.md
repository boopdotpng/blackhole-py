# TinyBH v4 Functional DSL Specification & Migration Roadmap

Sections 1–3 describe the target API. Section 4 tracks implementation. See [Writing a Blackhole kernel](ramp/3-dsl.md) for the current API and [on-card tests](ramp/7-roofline.md) for the measured performance contract.

---

## 1. Core Principles

1. **Pure functional SSA everywhere in `@kernel`.**
   Every `@kernel` is a pure function `(*inputs) -> output | tuple[output, ...]`, matching `tinybh.Tensor` specs in `examples/models/` 1-to-1.
   - Inputs (`Tile[...]`, `Row[...]`, `RowMajor[...]`, `L1[...]`, bounded scalar `Param`s) are strictly **immutable**.
   - Outputs are returned: either **DRAM** (`out = dram.alloc(...)`, write-once with static exact-once `_coverage`), or **persistent per-worker L1** (direct `return pack(...)`, zero NoC). Multiple outputs return a tuple.
   - Physical buffer reuse (`out=buf` / in-place donation for recurrent state or weights) lives at the **call-site runtime boundary**, never as mutable pointers inside `@kernel`.
2. **Closed, formally liftable IR.**
   Every `@kernel` op has exact mathematical semantics and lowers through the 5-stage pipeline (`dsl` → `select` → `place` → `split` → `emit`).
   - Standalone `@raw_kernel` (direct Tensix + NoC syntax in `tinybh/compiler/emit.py`) is the explicit escape hatch for teaching and bare-metal ISA experiments.
3. **On-card throughput and correctness.**
   Each new local lowering needs a numerical reference and a timing target within 2% in `tests/test_roofline.py`. Peak throughput, issue budgets and measured pipeline baselines are separate checks.

---

## 2. Simplifications Over the Legacy DSL

Keep storage placement and destructive updates inside the compiler.

| Legacy pattern (dropped) | v4 Functional replacement | Why it's better |
|---|---|---|
| `Mut[Tile[...]]` output args | `out = dram.alloc(...)` + `return out` (or `return pack(...)` for L1); optional call-site `out=` / donation later | Race-free `_coverage`, clean `CommandGraph` deps, trivial lifting to `tinybh.Tensor` |
| `dst.alloc()` + `acc += ...` + `st[i].set(...)` | `fold(n, init, fn)`, `dst.zeros(...)`, `st[i]` slicing, `dst.stack(...)` | Pure SSA; `place.py` coalesces dead accumulators in-place automatically |
| `l1.alloc()` + `pack(..., to=buf, add=s > 0)` | `fold` carrying `L1` values + `pack(acc, add=prev_l1)` | Pure SSA `Pack_L1_Acc`; `place.py` reuses `prev_l1`'s L1 slot with `pc.l1_acc(1)` |
| `l1.alloc(spec, at=...)` / `pin=` | Automatic bump-first L1 allocation in `place.py` | Disjoint lifetimes never alias unless L1 actually fills; eliminates manual L1 math |
| `l1.alloc()` + `noc.send(x, to=peer, ...)` | `peer_l1 = noc.send(x, peer=...)` (same for `noc.gather`, `noc.broadcast`) | Collectives return received `L1` `MemRef`s; cuts multi-core reduction boilerplate by ~5× |
| `.as_rows()`, `.as_faces()`, `.axes()`, `.flatten()` | One `.view(*shape, rows=None, layout=None)` + layout-aware `pack`/`unpack` | `pack(..., layout=ROW_MAJOR)` produces row-major L1. Automatic tilization is planned |
| `impl=`, `with tx.*`, `streams.replace(..., exact=True)` | Typed ops in `@kernel` (via internal `InstPlan`) + standalone `@raw_kernel` | Keeps `@kernel` closed, non-hanging, and liftable without opaque hooks |

---

## 3. Target v4 DSL Surface

### 3.1 Types & Parameters
- `Tile[dtype, *shape]` — tiled 16×16 faces in DRAM.
- `Row[dtype, *shape]` — 1×16 faces in DRAM.
- `RowMajor[dtype, *shape]` — contiguous row-major layout in DRAM (needed for token-indexed MoE routing, ragged prefill, and KV-cache rows).
- `L1[spec]` — persistent per-worker L1 buffer (input or directly returned `pack(...)` output).
- Bounded runtime scalars: `pos: i32[0:"n"]` / `u32[lo:hi]` (half-open, host-checked at launch and `Param` patch).

### 3.2 Control Flow & Views
- `fold(n, init, fn)` — carries single or tuple of `Dst` **or `L1`** values across loop iterations.
- `for i in loop(n):` — device RV32 loop without carried state (`range(n)` unrolls at trace time).
- `for i in shard(n):` / `shard(*dims)` — uneven per-core partitioning with statically proved bounds (no runtime clamp).
- `cond(pred, then_fn, else_fn)` — returns `Dst` or `L1` values.
- `with on(pred):` — predicated work without a returned value.
- `where(pred, a, b)` — polymorphic: branchless RV32 `select` on scalar `Val`s, or SFPU `SFPSETCC` select on `Dst` `MemRef`s.
- `blocks(n, step)` — pure Python helper yielding `slice(start, stop)` slabs.
- `x[...]` — face/slice indexing on `DRAM`, `L1`, and `Dst`.
- `x.view(*shape, rows=None, layout=None)` — zero-cost view reinterpretation (plus `x.chunk(n, axis=0)` helper).
- `x.elem[i]` — read element `i` from an L1 row into a scalar/broadcast `Dst` value; `scalar(x.elem[i], clamp=(lo, hi))` loads an L1 scalar into a bounded RV32 `Val`.

### 3.3 Data Movement & Collectives
- `noc.read(src, *, stages=None, multicast=None)` → `L1` `MemRef`.
  - Multicast groups: `rect(x, y, w, h, root=coord(rx, ry), noc=0|1)` and `all_cores(root=..., noc=...)`.
- `noc.write(l1_val, to=out_slice)` / `out[i] = l1_val` (supports `with on(pred):` / `where=pred`).
- `noc.send(l1_val, peer=...)` → received `L1` `MemRef` (`core.offset(dx=0, dy=0, wrap=False)`, `core.remote(...)`).
- `noc.gather(l1_val, root=coord(...))` → gathered `L1` `MemRef` on `root`.
- `noc.broadcast(l1_val, group=...)` → broadcast `L1` `MemRef` on `group`.
- `noc.exchange(...)` — multi-chip Ethernet collective (`FW_EXCHANGE`).

### 3.4 Compute & Packing
- `unpack.a(x, T=False)`, `unpack.b(x)`, `unpack.dst(x, T=False, bcast=None)` — auto-sets `tileize_mode=1` when `x.row_major` is True; `bcast` in `Broadcast.ROW | COL | SCALAR`.
- `fpu.mvmul(acc, b, a, *, fidelity=None)`, `fpu.add(b, a)` (4-row `MVMUL` lowers via `GAPOOL`).
- `dst.zeros(shape, dtype=f32, *, face=16)` creates a zero accumulator. Placement automatically alternates Dst halves for a private 16-face matrix accumulator packed inside a loop.
- `dst.stack(vals)` — assemble a tuple of `Dst` faces into one multi-face `Dst` value.
- `Dst` elementwise ops (all backed by existing `lregs.py` DAGs): `+`, `-`, `*`, `/`, unary `-`, `abs`, `<`, `<=`, `>`, `>=`, `==`, `!=`, `where(cond, a, b)`, `sfpu.minimum`, `sfpu.maximum`, `x.cast(dtype)`, `x.bcast(Broadcast.ROW | COL | SCALAR, row=0)`.
- SFPU math library: `exp`, `exp2`, `log2`, `log`, `recip`, `sqrt`, `rsqrt`, `sigmoid`, `silu`, `tanh`, `gelu` (+ `_fast` variants) and custom `sfpu.map(fn, *xs)` with `lane()`, `row()`, `col()`.
- Reductions: `sfpu.sum(x, over=cols|rows|all)`, `sfpu.max(x, over=cols|rows|all)` (`sfpu.row_sum` / `sfpu.row_max` remain aliases for `over=cols`).
- `pack(x, *, dtype=None, stages=1, relu=False, layout=TILED, add=None)` — supports `f32`, `bf16`, `f16`, `bfp8`, `bfp4`, `fp8e4m3`; `add=prev_l1` (or `add=(prev_l1, pred)`) lowers to `Pack_L1_Acc` and returns the updated `L1` `MemRef`.

---

## 4. What Is Missing — Ordered Implementation Plan

### Verified on two cards

The 131 L1 cases per card cover 11 peak targets, 55 issue budgets and 65 measured baselines. The GDN check separately verifies three recurrent steps and input immutability.
- Examples: `examples/matmul_peak.py`, `examples/gdn.py`, `examples/activate.py`, `examples/fold_matmul.py`, `examples/online_softmax.py`, `examples/two_products.py`.
- Compiler: `fpu.mvmul(fidelity=1..4)`, `fpu.add`, `unpack.a(T=True)`/`b`/`dst` (incl. FP16/FP8 bias), `pack(dtype=f32|bf16|f16, layout=TILED|ROW_MAJOR, relu=...)`, direct L1 returns, full SFPU math library (+ `_fast`), `sfpu.maximum`, `sfpu.row_sum`, `sfpu.row_max`, `sfpu.sum(over=all)`, `sfpu.map`, `fold` (Dst), `loop`, `cond`, `on`, `shard`, bounded `Param`, multiple outputs, `@raw_kernel`.

### Tier 1 complete — Gated DeltaNet

[GDN](examples/gdn.py) returns fresh `(next_state, out)`. The compiler supports Dst arithmetic, comparisons, `where`, extrema, FP32 and int32 casts, reductions over rows, columns or all elements, broadcasts, static `.elem[i]` on a single row, face iteration and `dst.stack`. Single-worker kernels can use `return noc.write(pack(x))` for a fresh DRAM output.

### Tier 2 complete — peak matmul

[Peak matmul](examples/matmul_peak.py) shares A across each row on NoC0 and B down each column on NoC1. The compiler validates group membership, source offsets and control flow, then assigns the ring buffers. The example uses no pinned addresses.

- `fold` accepts a whole private L1 pack or a zero-initialized `L1[Tile[...]]` descriptor. A generator body yields `pack(acc, add=prev[r, j])` in dense loop order. The compiler proves coverage and disables accumulation on the first pass over a virtual zero.
- Placement overlaps TRISC1 matrix math with TRISC2 packing. Sequential K walks use address counters or BFP base increments. Small cyclic operands can use up to eight contexts on Unpacker 0 and two on Unpacker 1.
- BFP packing handles one group of up to four full faces. The example checks FP16, BF16, BFP8, FP8 E4M3 and BFP4 with full DRAM transfers. The separate [roofline suite](ramp/7-roofline.md) times only L1 kernels.

### Tier 3 — Unlocks `examples/d4drc.py`
1. **Functional inter-core NoC collectives**: `noc.send`, `noc.gather`, `noc.broadcast` returning `L1` `MemRef`s, plus `core.offset(dx, dy, wrap)` and `core.remote(...)`.
2. **Done** — `unpack.dst(..., T=True)` uses the SrcA transpose path.
3. **Unified `.view(...)` / `.chunk(...)` + `blocks(n, step)` helper**.
4. **Predicated writes (`with on(pred):` / `where=pred`) + safe call-site `out=` / buffer donation** (once runtime proves safe non-aliasing / read-before-write).

### Tier 4 — Unlocks `examples/qwen38.py`, `examples/train_llama3.py`, `examples/inkling*.py`
1. **`RowMajor[...]` inputs + automatic `tileize_mode=1` unpack** from `row_major` L1 (eliminating `.as_rows()` / `.as_faces()` ceremonies in Inkling prefill/serving).
2. **Dynamic L1 → RV32 index & partial KV-cache writes**: `scalar(x.elem[0], clamp=(lo, hi))` and dynamic `Param`-indexed output slice update.
3. **DSL helpers**: expose `lane()`, `row()`, `col()` from `lregs.py`; add `zip_tiles`, `core.map`, `grid_2d`, `partition`.
4. **4-row FPU matmul (`GAPOOL`)** in `select.py`.
5. **Multi-chip Ethernet collectives** (`noc.exchange` / `get_cluster`).
