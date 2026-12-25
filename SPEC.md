# TinyBH v4 Compiler & Formal Spec Architecture

> This document describes the v4 target. The [DSL](ramp/3-dsl.md) and [five compiler passes](ramp/4-compiler.md) support the first single-worker and sharded kernels, including structured recurrences. The `tinygrad/` spec frontend, `SpecGraph.check()` and offline model references exist separately. Kernel lifting, precision comparison and inter-worker collectives remain planned.

---

## 1. Thesis & Design Goals

TinyBH is a kernel-authoring, compilation, and verification library for Tenstorrent Blackhole built for fast human + LLM hillclimbing:

1. **Open up one operation at a time.**
   Take any high-level `@kernel`, expand a single op (`impl=`), inspect or edit `SYNC` placement, override a post-split semaphore/stall (`exact=True`), or write raw 5-RISC RV32 + Tensix assembly — all inside **one** compiler and **one** IR.
2. **Guaranteed non-hanging compilation by construction.**
   Cross-RISC synchronization is represented as a first-class **`SYNC` op in the single ordered stream before the 5-RISC split**, so every signal and wait are emitted as a matched pair and races/deadlocks are checked directly on the ordered IR — never by trying to prove synchronization properties back out of compiled RV32 binaries.
3. **Functional everywhere; verify standalone kernels through full models without running on CPU.**
   Every `@kernel`, multi-kernel `@jit` function, and `tinybh.Tensor` reference shares the same functional signature `(*inputs) -> outputs` (including stateful steps like GDN, KV caches, and optimizer updates). Lift Blackhole kernel graphs from Stage 2 IR and check mathematical equivalence + best-case Blackhole precision at any granularity in milliseconds before touching silicon.
4. **Fast incremental iteration & hardware decoupling.**
   The compiler and verifier depend only on `Buffer` (`mem=None`), `Grid`, `autogen/`, and `runtime/abi.py` (zero `/dev/tenstorrent` or NumPy execution required). Hardware runs are only needed for real silicon timing, `VIZ` roofline/PMC profiling, and optional numerical budget checks.

---

## 2. Target Machine & Firmware Contract

Each Blackhole worker tile runs 5 BabyRISCV cores sharing 1,536 KiB of L1 SRAM and the Tensix coprocessor, managed by resident firmware in [`fw/`](fw/README.md). The [firmware ABI](fw/include/abi) is checked against the [Python bindings](tinybh/runtime/abi.py) by `make -C fw test`.

| Core | Role | Primary Hardware / Firmware Surface |
|---|---|---|
| `BRISC` | DMA & control (default NoC0; **can drive both NoC0 & NoC1** for dual-NoC mcast) | `FW_STREAM`, `FW_BCAST` (`niu=0\|1`), `FW_SEND`, `FW_WAIT`, `FW_ATOMIC`, `FW_EXCHANGE` |
| `NCRISC` | DMA & collectives (default NoC1; **dual read+mcast port** with `PROG_READ_PORTS`) | `FW_STREAM`, `FW_BCAST` (`niu=0\|1`), `FW_SEND`, `FW_WAIT`, `FW_ATOMIC`, `FW_EXCHANGE` |
| `TRISC0` | Unpack | `UNPACR`, `SETADC*`, `SETC16`, `WRCFG`, `RMWCIB*`, `STALLWAIT`, `SEM*`, `REPLAY`/`MOP` |
| `TRISC1` | Math (FPU + SFPU) | `MVMUL`, `ELWADD/SUB/MUL`, `ZEROACC`, `MOV*`, `TRNSPSRC*`, `CLEARDVALID`, `SFP*`, `SFPLOADMACRO` |
| `TRISC2` | Pack (+ optional SFPU) | `PACR`, `SETADC*`, `SETC16`, `WRCFG`, `STALLWAIT`, `SEM*`, `SFP*`, `REPLAY`/`MOP` |

**Fixed worker L1 map & ABI limits (100% PIC via `Program.pack()`, no `rodata`, no `LINK_BASE`):**
- `0x00000 .. 0x05000`: Firmware, worker coordinates (`CORE_ID`, `CORE_X`, `CORE_Y`), jump table (`FW_*`), dispatch ring, stacks.
- `0x05000 .. 0x05C00` (`KERNEL_CTRL`, `CTRL_MAX = 3 KiB`): Circular-buffer & sync counters (zeroed by firmware between steps).
- `0x06000 .. 0x16000` (`2 × 32 KiB`, `PROG_MAX_BYTES = 32 KiB`): Ping-pong `Program` slots (64B header + deduplicated 16B-aligned PIC segments).
- `0x16000 .. 0x180000` (`DATA_BASE .. L1_END`, 1,448 KiB): Kernel scratch grows bottom-up from `DATA_BASE`; persistent worker L1 (`Buffer.l1`) grows top-down from `L1_END`.
- **Kernargs**: max `ARG_BYTES = 0x1C0` (448 bytes per dispatch slot), validated at Stage 5.
- **NoC port & RISC orthogonality**: DMA RISC (`BRISC` vs `NCRISC`) and NoC port (`niu=0` vs `niu=1`) are independent — matmuls can drive both NoC0 and NoC1 from `BRISC` (e.g., overlapping reads on NoC0 with opposite-direction multicast on NoC1) or use `BRISC` + `NCRISC` as dual read/mcast ports (`PROG_READ_PORTS`). Stage 3/5 verifies no unsynchronized contention on the same `(niu, cmd_buf)`.
- **Harvested grids**: `Grid` (`P150` 140/138 8-bank, `P100A` 120/118 7-bank, `P100`/`P300`, or arbitrary ARC-harvested columns/banks) is an explicit compile target.

---

## 3. Unified UOp IR (`tinybh/compiler/uop.py`)

One shared representation runs from high-level `@kernel` tracing all the way down to machine emission and formal lifting:

1. **Standalone Pure Value DAG (`Val`)** — completely independent of `tinygrad.UOp` (zero coupling to `tinybh/verify/`), hash-consed, immutable, typed (`DType` + integer interval bounds `[vmin, vmax]`). Unifies scalar RV32 index/address math (replacing old `sym.py`) and 32-lane SFPU vector expressions, while keeping scalar vs. lane overflow/rounding rules distinct:
   - `CONST(val, dtype)`
   - `PARAM(slot, name, dtype, bounds)` — runtime kernarg scalar (`s32`/`u32`/`f32`)
   - `SPECIAL(kind, bounds)` — `core_id`, `core_x`, `core_y`
   - `ALU(op, srcs)` — integer/bitwise/compare (`+`, `-`, `*`, `//`, `%`, `&`, `|`, `^`, `<<`, `>>`, `<`, `==`, `!=`, `min`, `max`) and float/vector (`fadd`, `fmul`, `fma`, `exp2`, `rcp`, `rsqrt`, `lut`, …)
   - `SELECT(cond, t, f)` — branchless conditional (RV32 mask or SFPU `SFPSETCC`)
   - `CAST(src, dtype)` / `BITCAST(src, dtype)` / `SPLAT(scalar)`
2. **Ordered Effectful Program (`list[Op]`)** — flat, uniquely-ID'd ops with source spans and matched control regions (`RANGE`/`IF`/`ELSE`/`YIELD`/`END`). Before the 5-RISC split, its sequential semantics are simply *execute top to bottom*. Buffer slices (`MemRef(buf, offset, shape, valid)`) live directly on op operands — there is **no `VIEW` or `LOAD` op** in the IR.

| Family | Ops | Semantics |
|---|---|---|
| **Control** | `r, args = RANGE(n, init)`, `IF(cond)`, `ELSE`, `YIELD(values)`, `results = END(opener)` | `r` is the loop index. Carried arguments start at `init` and take the preceding iteration’s `YIELD` values. Zero trips return `init`. An IF result comes from the selected arm. `n` and `cond` must be **worker-uniform** (identical across a worker's 5 RISCs) and **may vary across workers** (uneven per-core shards, including `n == 0`, and per-core branches). |
| **Communication** | `COPY(dst, src, route, noc, core)`, `ATOMIC(kind, dst, val, peer)`, `BARRIER(group)` | Typed routes (`dram_read`, `dram_write`, `send`, `mcast`, `gather`, `exchange`) with optional `noc=0\|1` and `core=BRISC\|NCRISC`. `mcast` carries explicit `(root, group)` so sender/receiver roles lower symmetrically. |
| **Register Path** | `MOVE(dst, src, transform)` | Unpack to `SrcA`/`SrcB`, direct `L1→Dst`, `Dst↔SrcA/B`, `SrcB→SrcA`, transpose, or broadcast (`ROW`/`COL`/`SCALAR`). Explicit format/truncation hops (`f32 → tf32_src` is visible!). |
| **Matrix Unit** | `FPU(kind, dst, b, a, mode, release_a, release_b)` | `MMA`, `ELW`, `MAXPOOL`. **Keeps explicit `SrcA`/`SrcB` operand handles** and explicit `release_a`/`release_b` flags (derived from SSA last-use for bank borrowing, overridable via `impl=`), `fidelity` (1..4), and accumulator `dtype`. |
| **Vector Unit** | `MAP(dst, expr, approx, issuer)`, `REDUCE(dst, op, src, axes, issuer)` | `expr` is a pure lane `Val` DAG; constants are `MAP`s (lowered to `ZEROACC` only when legal). Tracks approximation accuracy (`exp2_lut` vs `exp2_exact`), reduction identity, and valid-lane mask. |
| **Writeback** | `PACK(dst, src, mode)` | Format conversion, rounding, valid lanes, ReLU, and conditional L1 accumulation (`add=pred`). |
| **Sync (pre-split)** | `SYNC(src, dst, kind, credits, reason)` | First-class ordering op kept in the single ordered stream until the 5-RISC split (Section 4). |
| **Protocol (post-split)** | `WAIT(chan)`, `SIGNAL(chan)`, `DRAIN(unit)` | Emitted by splitting `SYNC` across streams (or authored directly in `exact=True` overrides). |
| **Machine** | `CFG(field, val)`, `TX(inst, relocs)`, `FW(call, args)`, `RV(inst)` | Hardware instructions from `autogen/tensix.py`, `autogen/cfg.py`, and `tinybh/asm.py`. Symbolic `relocs` (`row`, `release`, `addr_mod`, `slot`) stay unbound until emission. |

---

## 4. `SYNC` Ops: Simple, Sound Cross-RISC Ordering

Rather than splitting into 5 streams early and trying to prove after-the-fact that emitted RV32 binaries don't race or deadlock, synchronization lives as a **`SYNC` op inside the single ordered op stream right up until the late 5-RISC split**:

```text
r = RANGE(n)
  COPY   l1[r % 2] <- dram[r]                    # BRISC
  SYNC   BRISC -> TRISC0, kind=counter           # dataflow: input tile ready
  MOVE   srcb <- l1[r % 2]                       # TRISC0
  SYNC   TRISC0 -> BRISC, kind=counter, credits=1 # ring_credit: BRISC may run 1 iter ahead
  FPU    dst <- dst + srcb * srca                # TRISC1  (DValid implicit on srcb/srca)
END(r)
SYNC     TRISC1 -> TRISC2, kind=sem              # dataflow: Dst half ready
PACK     l1_out <- dst                           # TRISC2
```

### Why keeping `SYNC` until late works so well
- **Paired by construction**: The split pass turns each `SYNC(src → dst, kind, slot, credits)` into a `SIGNAL` on `src`'s stream and a `WAIT` on `dst`'s stream inside the exact same `RANGE`/`IF` nest. Because `RANGE` bounds and `IF` predicates are **worker-uniform** (functions of `CONST`, `PARAM`, `SPECIAL`, outer `RANGE`s, or a `SYNC`-broadcast L1 scalar), every participating RISC of that worker executes the exact same trip count and branch — eliminating unmatched waits/signals by construction.
- **Per-core conditionals & uneven per-core shards work natively**:
  - Because `core_id`, `core_x`, and `core_y` are identical across all 5 RISCs of one worker, **`IF(core_x == 0)`** and **per-core variable `RANGE(count)`** (e.g., uneven sharding `start, count = shard(N, core_id, W)` where trailing cores run `k` or even `0` iterations while leading cores run `k+1`) are 100% legal without unrolling!
  - Outer `RANGE(count)` compiles to a guarded RV32 loop (`blez count, done`); `REPLAY`/`MOP` compression only requires constant inner tile/face counts, never a constant outer loop bound; ring slot indexing (`r % depth`) works dynamically; and `SYNC`s stay inside the loop so a core with `count == 0` skips cleanly without hanging.
  - **Asymmetric collectives** (e.g., `core_x == 0` reads DRAM and multicasts to its row) use structured collective primitives (`mcast(tile, root=(core_x == 0), group=row)`) so sender/receiver roles stay matched by construction. Only loops containing a **cross-worker collective** require their trip count to be **group-uniform** across that collective's participants.
- **Independent race & coverage check directly on the ordered IR**: After `SYNC` insertion (and after any user edit to `SYNC`s), a small independent pass walks the ordered list using storage footprints (DRAM, L1 byte ranges, Dst halves/rows, SrcA/SrcB banks) — *not* trusting the scheduler's edge reasons:
  - **No intra-worker races**: Whenever two ops on different streams access overlapping storage and at least one writes (within the same iteration or across a loop backedge), there must be a transitive chain of `SYNC` ops ordering them (and for ring buffers of depth `d`, `credits < d`).
  - **No intra-worker deadlock**: All streams follow the ordered list, every `SYNC` runs symmetrically on its producer and consumer under matching worker-uniform `IF`/`RANGE` scopes, and semaphore credits cannot exceed hardware semaphore capacity (`max=15`).
  - **No inter-worker output races or gaps**: Across the active `Grid` worker domain, writes to each returned output `Buffer` are checked to be pairwise disjoint (no two workers racing on the same DRAM tile) and complete (no unwritten output tiles).
  - **Cross-worker collectives**: Every `send`/`gather`/`mcast`/`exchange` verifies matching participant sets and group-uniform round counts across workers (and across cards for `FW_EXCHANGE`).
- **Four reasons a `SYNC` gets inserted**:
  1. Logical producer → consumer dataflow (`DMA → UNPACK`, `MATH → PACK`).
  2. Ring reverse credits (`UNPACK done → DMA overwrite` `depth` iterations later, counting participating visits under `IF` guards).
  3. Post-placement memory aliasing (`UNPACK bias done → PACK first output` if both reuse `0x16000`).
  4. Shared hardware units (Dst ping-pong half release, shared SFPU/Dst ports).
- **Still inspectable & overridable**: Users can inspect `SYNC` ops in one timeline ("why is this sync here?"), pin buffers to eliminate alias `SYNC`s, or lower past the split (`to="streams"`) to hand-edit a single `SIGNAL`/`WAIT` with `exact=True`.

---

## 5. The 5-Stage Lowering Pipeline

```
  Python @kernel / Stream Builder
               │
               ▼
  [1] Trace & Semantic Check   (dsl.py)      Ordered SSA ops (loop arguments, yields, views,
               │                             explicit SrcA/B handles, bounds & output coverage)
               ▼
  [2] Select & Expand          (select.py)   Composite moves, explicit truncation hops, SFPU fusion
               │                             + LReg/macro plan, fidelity, bank lifetimes, `impl=`
               │    ▲
               │    └──── Formal Spec Lifter & Best-Case Precision Checker hook in here!
               ▼
  [3] Place & Insert SYNC      (place.py)    L1 offsets/rings + Dst halves/rows (honoring pins)
               │                             → insert `SYNC` ops (dataflow + credits + aliases)
               │                             → independent pre-split race & credit check
               ▼
  [4] Split to 5 Streams       (split.py)    Project participating RANGE/IF onto BRISC/NCRISC/TRISC0..2,
               │                             rewrite `SYNC` -> (SIGNAL, WAIT) / DValid / FW_STREAM
               ▼
  [5] Emit, Compress & Check   (emit.py +    Bind relocs, CFG hoist/diff, STALLWAIT/SFPNOP via O(ops)
                                hazard.py +  loop summaries, REPLAY/MOP, Tensix hazard check,
                                asm.py)      RV32 regalloc & encode, ABI/L1 checks, Program.pack()
```

### Key per-stage invariants
- **Stage 1 (`dsl.py`) — Functional / SSA-first DSL**:
  - **Inputs are strictly immutable everywhere** (across `@jit` and inside `@kernel`): every `@kernel` returns its output `Buffer`(s) (`c = matmul(a, b)`, `state, out = gdn(state, q, k, v, gates)`), matching `tinybh.Tensor` references 1-to-1. Physical in-place overwrite on silicon (GDN state, KV caches, AdamW weights/moments, persistent L1) is purely a runtime/allocator storage reuse (`alias=state` / liveness donation), never an observable mutation in the math IR.
  - **Values inside `@kernel` are SSA handles** (`tile = noc.read(...)`, `b = unpack.b(tile)`, `y = sfpu.silu(x)`, `p = pack(y)`), eliminating manual ring-slot mutation and letting Stage 3 (`place.py`) choose ring depths and L1/Dst reuse automatically (with explicit `pin=` when overriding placement).
  - **Loop-carried state is explicit**. `fold(n, init, fn)` calls `fn(i, *args)` once with fresh SSA arguments and emits a structured `YIELD`. `cond(pred, then_fn, else_fn)` uses the same yield contract. A fresh output accepts disjoint writes (`out[m, n] = ...`) and must be completely initialized on return.
  - Preserves explicit SrcA/SrcB handles (`b = unpack.b(x)` → `fpu.mvmul(acc, b, a)`) and requires explicit `.clamp(0, N - 1)` on data-dependent indirect indices so bounds are always provable via `Val` intervals.
- **Stage 2 (`select.py`)**: Every op's **exact mathematical and numerical meaning** is now explicit in the IR (fidelity, accumulator dtype, `f32 → tf32_src` hops, SFPU approximation formula, valid-lane masking, user `impl=` expansions). This is the exact boundary where the **Formal Spec Checker** (Section 6) lifts and checks kernels!
- **Stage 3 (`place.py`)**: Assigns L1 byte offsets, ring depths, and Dst ping-pong halves/rows (preferring reuse that already satisfies existing ordering to avoid extra alias `SYNC`s). Inserts `SYNC` ops into the single ordered list, then runs the independent race/credit check.
- **Stage 4 (`split.py`)**: Projects each `RANGE`/`IF` onto the streams that participate in it and lowers each `SYNC` into `DValid`, hardware semaphore `0..7`, `KERNEL_CTRL` L1 counter, or eligible `FW_STREAM` descriptors.
- **Stage 5 (`emit.py`, `hazard.py`, `asm.py`)**: Binds symbolic relocations (`row`, `release`, `addr_mod`, L1 addresses, semaphore/counter slots), diffs & hoists `CFG` writes (never across `exact=True`), inserts `STALLWAIT`/`SFPNOP` via single-pass cached loop transfer summaries, compresses eligible runs to `REPLAY`/`MOP`, verifies Tensix hardware hazards using `autogen/tensix.py` metadata (`bank_effects`, `lreg_reads`/`lreg_writes`, `sem_mask`, `writes_cfg`, `check_hw()`), lowers RV32 via [asm.py](tinybh/asm.py), validates ABI limits (`ARG_BYTES`, `CTRL_MAX`, `PROG_MAX_BYTES`, L1 scratch budget), and packs the PIC binary with `Program.pack()`.

---

## 6. Verification, Tracing & Comparison (`tinybh/verify/`)

Instead of formalizing the compiler itself (which changes often) or scanning packed RV32 binaries, verification sits **between a `tinybh.Tensor` mathematical reference and the compiler's Stage 2 IR** — checking **what a standalone kernel or full model computes** and **how close it is to best-case Blackhole precision**, at any granularity, in milliseconds.

### 6.1 `tinybh.Tensor` References (Forward, AD & `@function` Deduplication)

References are plain functional Python using **`from tinybh import Tensor, function, param`** (backed by the slimmed, flattened `tinygrad/` submodule with first-class `bfp8`, `bfp4`, and `tf32` dtypes — zero execution backend, zero `Device`):

```python
from tinybh import Tensor, function

@function
def mlp_block(x: Tensor, w1: Tensor, w2: Tensor) -> Tensor:
  return (x @ w1).silu() @ w2

def train_step(x: Tensor, y: Tensor, w1: Tensor, w2: Tensor):
  loss = mlp_block(x, w1, w2).sparse_categorical_crossentropy(y)
  dw1, dw2 = loss.gradient(w1, w2)         # symbolic reverse-mode AD on UOp DAG
  return loss, dw1, dw2
```

- **Pre-split `f(idx) -> val` lowering ([tg.py](tinybh/verify/tg.py))**: pushes output coordinates (`AxisType.LOOP`) and internal reduction axes (`AxisType.WEAK`) through all movement ops without splitting into kernels, producing a `SpecGraph(outputs, stages, calls, shapes)`.
- **`@function` deduplication**: repeated blocks lower their body **once** into `SpecGraph.calls` while the outer graph verifies every call site, argument wiring, and skip connection (e.g., 48-visit Inkling 2 Mini prefill in `examples/models/inkling.py` lowers to 242 `CALL`s backed by 17 unique bodies and compares structurally in ~27 ms).
- **Functional state**: stateful references like `examples/models/gdn.py` return `(state_new, out)` so corrupting state while producing valid output fails verification automatically.
- **High-level ops**: operations that decompose into huge networks (e.g. bitonic `topk` in MoE) are candidates to retain as semantic ops during verification.
- **Isolated dependency**: `tinybh.verify` is lazily imported from `tinybh/__init__.py` and never imported by `tinybh.runtime` or `smi.py` (enforced by stdlib-only `python3 -S` tests).

### 6.2 Unified Functional API: `trace`, `check`, `compare`

Because every `@kernel`, `@jit` graph, and `Tensor` reference has the exact same functional signature `(*inputs) -> outputs`, one small API works identically from a single kernel up to a full multi-card training step:

```python
from tinybh import Buffer, Grid, bf16, trace, check, compare

# 1. Offline trace at any lowering stage ("select" | "place" | "streams" | "emit")
tr = trace(my_mlp, X, W1, W2, grid=Grid.P150, to="select")
tr.math        # lifted SpecGraph (f(idx) -> val)
tr.precision   # deviations from best-case Blackhole precision
tr.summary()   # kernels, SYNCs, L1/Dst footprint, per-RISC code sizes

# 2. Check standalone @kernel or multi-kernel function against a Tensor reference
#    (raises on math mismatch or best-case precision deviation; returns CheckResult on pass)
check(my_mlp, mlp_block, X, W1, W2)                             # exact math + best-case Blackhole precision
check(my_mlp, mlp_block, X, W1, W2, fidelity=2)                 # allow HiFi2 matmuls (e.g. inference)
check(my_step, train_step, X, Y, W1, W2, tol=1e-3, data=batch)  # budgeted drift vs best-case Blackhole

#    Or construct the Tensor SpecGraph explicitly:
ref = lower_spec(mlp_block(X.to_tensor(0), W1.to_tensor(1), W2.to_tensor(2)))
ref.check(trace(my_mlp, X, W1, W2).math)

# 3. Compare two implementations directly (hillclimbing / refactoring / impl= / exact=True)
cmp = compare(matmul_v1, matmul_v2, A, B)                       # offline: math EQUAL + precision diff + static delta
cmp = compare(matmul_v1, matmul_v2, A, B, card=card, tol=1e-3)  # + silicon error vs v1 & cycle speedup
```

Convenience hooks integrate the same engine into authoring and runtime capture:
- `@kernel(reference=fn)` / `@jit(reference=fn)` + `VERIFY=1`: captures the semantic Stage 2 launch graph *before* packing `Program`s into the command queue, verifies once per specialization, and caches across replays.
- `SpecGraph.check(actual)`: low-level structural check directly on lowered `SpecGraph` / `Tensor` outputs (already implemented in [tg.py](tinybh/verify/tg.py)).

### 6.3 Lifting Blackhole Kernels & 3-Valued Equivalence

Both a standalone `@kernel` and a multi-kernel `@jit` launch graph converge on the same `SpecGraph` comparison:

1. **Lift from Stage 2 IR (no CPU run, no hardware needed)**:
   - `SYNC` does not exist yet at Stage 2; `COPY`, `MOVE`, `PACK`, and `shard_l1` reduce to pure index-remapping maps (undoing 16×16 tiling, padded faces, `core_x`/`core_y` sharding, and multi-card splits).
   - Composing multiple kernels substitutes each read of an intermediate `Buffer` with its producer's lifted `STAGE` expression in launch order.
   - Lift associative `fold` accumulations into canonical `REDUCE(ADD/MAX, ...)` over `AxisType.WEAK` index domains, preserving `AxisType.LOOP` output coordinates. Keep coupled or order-sensitive recurrences structured.
   - Padded-lane masking after nonlinear ops and before reductions is part of exact math lifting (an unmasked padded face produces a mismatch, not a precision warning).
   - Any user `impl=` or raw `TX`/`RV` block must be lifted from `autogen/tensix.py` semantics or is marked **opaque** (`UNKNOWN`) so lower-level overrides can never bypass checking.
2. **Canonicalize & compare (strict 3-valued verdict)**:
   - Strip float casts on both sides, canonicalize internal `WEAK` ranges and `@function`-local slots, shrink padded gated reductions, and compare structurally.
   - `EQUAL` — mathematically equivalent for all inputs of the declared shape.
   - `DIFFERENT` — pinpoints the diverging output/stage, coordinate slice, source kernel, and expected vs. actual UOp.
   - `UNKNOWN` — **never counts as a pass**. Optional localized micro-probing (`probe=True`) evaluates *only* an unresolved sub-expression in f64/rational arithmetic (`PROBED_OK` vs. `COUNTEREXAMPLE`, never falsely claiming `EQUAL`).

### 6.4 Best-Case Blackhole Precision (No Policy Boilerplate)

Rather than writing verbose precision policy objects per kernel, TinyBH enforces **one hardware rule**:

> **Default: run at the highest precision Blackhole can physically execute for the declared `Buffer.dtype`s.**

- **What is part of the baseline (not an error)**: input/weight quantization declared on `Buffer.dtype` (`bfp8`, `bfp4`, `bf16`, `fp8`) and unavoidable Blackhole hardware behavior (such as FP8 `2^-7 -> 0` flush).
- **What Best-Case Blackhole requires by default**:
  - FP32 Dst accumulation on matmuls, reductions, and backward gradient sums.
  - No silent `f32 -> SrcA/SrcB` 19-bit TF32 truncation when `f32` can remain in Dst/SFPU.
  - Full-accuracy SFPU implementations (no unrequested low-ULP LUT shortcuts).
  - Max matmul fidelity for the input dtypes (e.g., `HiFi3` for `bf16` training, `HiFi4` for `f16`/`tf32`).
- **Opting into lower precision**:
  - **Matmul fidelity (`fidelity=2`)**: the one common static knob (e.g., `HiFi2` for inference) — still statically rejects accidental `bf16` accumulators, `LoFi`, or silent `f32 -> SrcB` truncation.
  - **Loss / error budget (`tol=`)**: define how much extra loss or error **beyond best-case Blackhole** you are willing to incur for a single kernel or one model step (measured against the best-case Blackhole reference using `data=` or on silicon `card=`). Any static downgrade from best-case Blackhole is reported cleanly as a precision diff with source locations.

---

## 7. Progressive Takeover API (5 Abstraction Levels)

Every lowering stage produces an inspectable, editable `KernelProgram` that feeds straight into the next stage:

| Level | Author writes | Compiler still owns |
|---|---|---|
| **0. Choreography DSL** | `@kernel` (`noc.*`, `unpack.*`, `fpu.*`, `sfpu.*`, `pack`) | Everything (select, place, `SYNC`, split, stalls, MOP, RV32, checks) |
| **1. Single-op `impl=`** | `fpu.mvmul(acc, b, a, fidelity=3, impl=four_faces)` | Placement, `SYNC`, `p.row`/`p.release`/`p.addr_mod` relocs, full checks |
| **2. Pre-split `SYNC` edit** | Inspect/pin buffers or edit `SYNC`s on the single ordered stream | Independent race/credit check, 5-stream split, emission, hazard check |
| **3. Post-split stream edit** | `edited = prog.replace(wait, *words, exact=True)` | All other streams, regalloc, link, Tensix machine-hazard check |
| **4. Raw 5-RISC asm** | `RV32Builder` + `assemble_rv32` + `Program.pack` directly | Assembly & PIC packing only (explicit unchecked escape hatch) |

---

## 8. Module Architecture

```
tinybh/
  autogen/      Hardware ISA tables: tensix.py, cfg.py, rv32.py
  asm.py        Standalone RV32IM builder, FW_* calls, regalloc, branch relax, encode
  runtime/      Silicon runtime: card.py, graph.py (@jit + 64B CP/DMA), buffer.py (Buffer/ShardPlan),
                cluster.py (ETH + PCIe rings), grid.py (SKU/harvesting), abi.py, sys.py
  compiler/     v4 compiler (1 file per lowering pass):
                  uop.py       Pure Val DAG (interval bounds) + ordered Op list + MemRef + printer
                  dsl.py       Pass 1: @kernel frontend, KernelProgram staged API, Stage 1 checks
                  select.py    Pass 2: move expansion, SFPU fusion/LReg/macro, fidelity, release_a/b, impl=
                  lregs.py     SFPU lane expressions, LReg allocation and elementary math
                  place.py     Pass 3: L1/Dst placement, SYNC insertion, pre-split race/credit/coverage check
                  split.py     Pass 4: 5-stream projection, SYNC -> SIGNAL/WAIT/DValid/FW_STREAM
                  emit.py      Pass 5: relocs, ConfigState diff/hoist, STALLWAIT/SFPNOP, REPLAY/MOP, RV32 emit
                  hazard.py    Stage 5: Tensix machine-hazard checker (O(ops) loop summaries)
  verify/       Verification, tracing & comparison against tinybh.Tensor references:
                  tg.py        Isolated bridge to slim tinygrad/ (Tensor, UOp, AD, pre-split lowering, SpecGraph)
                  lift.py      trace() + Stage 2 IR & launch-graph lifter -> SpecGraph + best-case precision diff
                  compare.py   check() & compare() (3-valued equivalence, fidelity/tol precision budget, static/silicon delta)
  tools/        disasm.py, pmc.py, viz.py (to be rebuilt on top of pre-split SYNC + 5-stream IR)
```

---

## 9. Bring-Up Milestones

| Milestone | Scope | Acceptance Criteria |
|---|---|---|
| **M0 — Spine** | `uop.py`, `split.py`, `emit.py`, `hazard.py` (Tensix hazard checker), raw 5-stream builder | Hand-written 5-RISC `add` and `two_products` assemble, pass hazard checker, disassemble cleanly, and match silicon. |
| **M1 — Bank Borrowing & `impl=`** | `dsl.py`, `select.py` (FPU + SrcA/B borrow/release + `impl=`), `place.py` (`SYNC` + independent race check) | `two_products` compiles from `@kernel`; `impl=four_faces` round-trips byte-for-byte; releasing `B` early fails pointing to the second `mvmul`; deleting a `SYNC` fails the independent race check. |
| **M2 — Full Protocols & SFPU** | Ring credits, alias `SYNC`s, SFPU fusion + LReg + `REPLAY`/`MOP`, post-split `exact=True` override | `activate(n=11)` emits all 4 `SYNC`s (DMA→UNPACK, ring credit, bias/out alias, MATH→PACK); pinning output away from bias removes the alias `SYNC`; `sum_exp` masks partial faces after `exp`. |
| **M3 — Spec, AD & Precision** | `tinybh/verify/` (`lift.py`, `compare.py`) + `@jit` semantic capture (`VERIFY=1`) | `relu(W @ x)` passes as both 1 fused kernel and 2 split kernels; wrong tile index pinpoints the failing kernel & coordinate; backward pass `dW, dx` verified symbolically against `tinybh.Tensor` forward spec; GDN state corruption fails; `HiFi1`, `bf16` accum, and `f32→SrcB` truncation flagged as deviations from best-case Blackhole (unless budgeted via `fidelity=`/`tol=`). |
| **M4 — Collectives, Perf & Workloads** | Multicast, `send`/`gather`, `FW_EXCHANGE`, `FW_STREAM`, `SFPLOADMACRO`, `d4drc`/`inkling`/`qwen38`, VIZ v2 | `waves` passes; `matmul_peak` & `gdn_step` hit < 25 ms compile and match silicon roofline; end-to-end workloads verified against `spec/` before running on silicon. |
