# TinyBH v4 Compiler & Formal Spec Architecture

> Status: **Draft v4 design** — built on the cleaned runtime baseline (`6f5504d`).

---

## 1. Thesis & Design Goals

TinyBH is a kernel-authoring, compilation, and verification library for Tenstorrent Blackhole built for fast human + LLM hillclimbing:

1. **Open up one operation at a time.**
   Take any high-level `@kernel`, expand a single op (`impl=`), inspect or edit `SYNC` placement, override a post-split semaphore/stall (`exact=True`), or write raw 5-RISC RV32 + Tensix assembly — all inside **one** compiler and **one** IR.
2. **Guaranteed non-hanging compilation by construction.**
   Cross-RISC synchronization is represented as a first-class **`SYNC` op in the single ordered stream before the 5-RISC split**, so every signal and wait are emitted as a matched pair and races/deadlocks are checked directly on the ordered IR — never by trying to prove synchronization properties back out of compiled RV32 binaries.
3. **Verify full models, backward passes, and Blackhole precision without running on CPU.**
   Write a clean reference Tensor Spec (forward model + loss; backward passes derived symbolically via reverse-mode AD) plus a Blackhole `PrecisionPolicy`. Lift the Blackhole kernel graph from the compiler's own IR and check mathematical equivalence + precision contracts in seconds, pinpointing exact mismatches via structural DAG diffing before ever touching silicon.
4. **Fast incremental iteration & hardware decoupling.**
   The compiler and spec checker depend only on `Buffer` (`mem=None`), `Grid`, `autogen/`, and `runtime/abi.py` (zero `/dev/tenstorrent` or NumPy execution required). Hardware runs are only needed for real silicon timing and `VIZ` roofline/PMC profiling.

---

## 2. Target Machine & Firmware Contract

Each Blackhole worker tile runs 5 BabyRISCV cores sharing 1,536 KiB of L1 SRAM and the Tensix coprocessor, managed by resident firmware in [`fw/`](fw/README.md). The [firmware ABI](fw/include/abi) is checked against the [Python bindings](tinybh/runtime/abi.py) by `make -C fw test`.

| Core | Role | Primary Hardware / Firmware Surface |
|---|---|---|
| `BRISC` | Read DMA & control | NoC0 (`FW_STREAM`, `FW_SEND`, `FW_WAIT`, `FW_INC`, `FW_BCAST`, `FW_EXCHANGE`), L1 control |
| `NCRISC` | Write DMA & collectives | NoC1 (`FW_STREAM`, `FW_SEND`, `FW_WAIT`, `FW_INC`, `FW_BCAST`, `FW_ATOMIC`), L1 control |
| `TRISC0` | Unpack | `UNPACR`, `SETADC*`, `SETC16`, `WRCFG`, `RMWCIB*`, `STALLWAIT`, `SEM*`, `REPLAY`/`MOP` |
| `TRISC1` | Math (FPU + SFPU) | `MVMUL`, `ELWADD/SUB/MUL`, `ZEROACC`, `MOV*`, `TRNSPSRC*`, `CLEARDVALID`, `SFP*`, `SFPLOADMACRO` |
| `TRISC2` | Pack (+ optional SFPU) | `PACR`, `SETADC*`, `SETC16`, `WRCFG`, `STALLWAIT`, `SEM*`, `SFP*`, `REPLAY`/`MOP` |

**Fixed worker L1 map (100% PIC via `Program.pack()`, no `rodata`, no `LINK_BASE`):**
- `0x00000 .. 0x05000`: Firmware, worker coordinates (`CORE_ID`, `CORE_X`, `CORE_Y`), jump table (`FW_*`), dispatch ring, stacks.
- `0x05000 .. 0x05C00` (`KERNEL_CTRL`, 3 KiB): Circular-buffer & sync counters (zeroed by firmware between steps).
- `0x06000 .. 0x16000` (`2 × 32 KiB`): Ping-pong `Program` slots (64B header + deduplicated 16B-aligned PIC segments).
- `0x16000 .. 0x180000` (`DATA_BASE .. L1_END`, 1,448 KiB): Kernel scratch grows bottom-up from `DATA_BASE`; persistent worker L1 (`Buffer.l1`) grows top-down from `L1_END`.
- **Harvested grids**: `Grid` (`P150` 140/138 8-bank, `P100A` 120/118 7-bank, `P100`/`P300`, or arbitrary ARC-harvested columns/banks) is an explicit compile target.

---

## 3. Unified UOp IR (`tinybh/kernel/uop.py`)

One shared representation runs from high-level `@kernel` tracing all the way down to machine emission and formal lifting:

1. **Pure Value DAG (`Val`)** — hash-consed, immutable, typed (`DType` + integer interval bounds `[vmin, vmax]`). Unifies scalar RV32 index/address math (replacing old `sym.py`) and 32-lane SFPU vector expressions, while keeping scalar vs. lane overflow/rounding rules distinct:
   - `CONST(val, dtype)`
   - `PARAM(slot, name, dtype, bounds)` — runtime kernarg scalar (`s32`/`u32`/`f32`)
   - `SPECIAL(kind, bounds)` — `core_id`, `core_x`, `core_y`
   - `ALU(op, srcs)` — integer/bitwise/compare (`+`, `-`, `*`, `//`, `%`, `&`, `|`, `^`, `<<`, `>>`, `<`, `==`, `!=`, `min`, `max`) and float/vector (`fadd`, `fmul`, `fma`, `exp2`, `rcp`, `rsqrt`, `lut`, …)
   - `SELECT(cond, t, f)` — branchless conditional (RV32 mask or SFPU `SFPSETCC`)
   - `CAST(src, dtype)` / `BITCAST(src, dtype)` / `SPLAT(scalar)`
2. **Ordered Effectful Program (`list[Op]`)** — flat, uniquely-ID'd ops with source spans and matched control regions (`RANGE`/`IF`/`END`). Before the 5-RISC split, its sequential semantics are simply *execute top to bottom*.

| Family | Ops | Semantics |
|---|---|---|
| **Control** | `r = RANGE(n)`, `IF(cond)`, `END(opener)` | `r` is the loop index `Val` (`[0, n-1]`). Local allocations bind to their owning region. |
| **Storage** | `BUFFER(space, dtype, shape, layout, pin, ring)`, `VIEW(buf, offset, shape, strides, valid)`, `LOAD(ref)` | `VIEW` is zero-cost. `LOAD` snapshots a value at program order so later aliasing writes cannot alter it. |
| **Communication** | `COPY(dst, src, route)`, `ATOMIC(kind, dst, val, peer)`, `BARRIER(group)` | Typed routes (`dram_read`, `dram_write`, `send`, `mcast`, `gather`, `exchange`) with explicit completion rules; bytes preserved verbatim. |
| **Register Path** | `MOVE(dst, src, transform)` | Unpack to `SrcA`/`SrcB`, direct `L1→Dst`, `Dst↔SrcA/B`, `SrcB→SrcA`, transpose, or broadcast (`ROW`/`COL`/`SCALAR`). Explicit format/truncation hops (`f32 → tf32_src` is visible!). |
| **Matrix Unit** | `FPU(kind, dst, b, a, mode)` | `MMA`, `ELW`, `MAXPOOL`. **Keeps explicit `SrcA`/`SrcB` operand handles** (borrow vs. final release), `fidelity` (1..4), and accumulator `dtype`. |
| **Vector Unit** | `MAP(dst, expr, approx, issuer)`, `REDUCE(dst, op, src, axes, issuer)` | `expr` is a pure lane `Val` DAG; constants are `MAP`s (lowered to `ZEROACC` only when legal). Tracks approximation accuracy (`exp2_lut` vs `exp2_exact`), reduction identity, and valid-lane mask. |
| **Writeback** | `PACK(dst, src, mode)` | Format conversion, rounding, valid lanes, ReLU, and conditional L1 accumulation (`add=pred`). |
| **Sync (pre-split)** | `SYNC(src, dst, kind, credits, reason)` | First-class ordering op kept in the single ordered stream until the 5-RISC split (Section 4). |
| **Protocol (post-split)** | `WAIT(chan)`, `SIGNAL(chan)`, `DRAIN(unit)` | Emitted by splitting `SYNC` across streams (or authored directly in `exact=True` overrides). |
| **Machine** | `CFG(field, val)`, `TX(inst, relocs)`, `FW(call, args)`, `RV(inst)` | Hardware instructions from `autogen/tensix.py`, `autogen/cfg.py`, and `kernel/asm.py`. Symbolic `relocs` (`row`, `release`, `addr_mod`, `slot`) stay unbound until emission. |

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
- **Paired by construction**: The split pass turns each `SYNC(src → dst, kind, slot, credits)` into a `SIGNAL` on `src`'s stream and a `WAIT` on `dst`'s stream inside the exact same `RANGE`/`IF` nest. Both sides automatically execute the same number of times under the same predicate — eliminating unmatched waits/signals by construction.
- **Independent race check directly on the ordered IR**: After `SYNC` insertion (and after any user edit to `SYNC`s), a small independent pass walks the ordered list using storage footprints (DRAM, L1 byte ranges, Dst halves/rows, SrcA/SrcB banks) — *not* trusting the scheduler's edge reasons:
  - **No races**: Whenever two ops on different streams access overlapping storage and at least one writes (within the same iteration or across a loop backedge), there must be a transitive chain of `SYNC` ops ordering them (and for ring buffers of depth `d`, `credits < d`).
  - **No intra-worker deadlock**: All streams follow the ordered list, every `SYNC` runs symmetrically on its producer and consumer under matching `IF`/`RANGE` scopes, and semaphore credits cannot exceed hardware semaphore capacity (`max=15`).
  - **Cross-worker collectives**: Every `send`/`gather`/`mcast`/`exchange` verifies matching participant sets and round counts across workers (and across cards for `FW_EXCHANGE`).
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
  [1] Trace & Semantic Check   (dsl.py)      Ordered UOp list (symbolic loops, LOAD snapshots,
               │                             explicit SrcA/B handles, bounds & collective checks)
               ▼
  [2] Select & Expand          (select.py)   Composite moves, explicit truncation hops, SFPU fusion
               │                             + LReg/macro plan, fidelity, bank lifetimes, `impl=`
               │    ▲
               │    └──── Formal Spec Lifter & PrecisionPolicy Checker hook in here!
               ▼
  [3] Place & Insert SYNC      (place.py)    L1 offsets/rings + Dst halves/rows (honoring pins)
               │                             → insert `SYNC` ops (dataflow + credits + aliases)
               │                             → independent pre-split race & credit check
               ▼
  [4] Split to 5 Streams       (split.py)    Project participating RANGE/IF onto BRISC/NCRISC/TRISC0..2,
               │                             rewrite `SYNC` -> (SIGNAL, WAIT) / DValid / FW_STREAM
               ▼
  [5] Emit, Compress & Check   (emit.py +    Bind relocs, CFG hoist/diff, STALLWAIT/SFPNOP via O(ops)
                                verify.py +  loop summaries, REPLAY/MOP, Tensix hazard check,
                                asm.py)      RV32 regalloc & encode, Program.pack()
```

### Key per-stage invariants
- **Stage 1 (`dsl.py`)**: Keeps the Ramp-3 / `d4drc.py` authoring ergonomics (`@kernel`, `loop`, `on`, `l1.alloc`, `dst.alloc`, `noc.*`, `unpack.*`, `fpu.*`, `sfpu.*`, `pack`). Preserves explicit SrcA/SrcB handles (`b = unpack.b(x)` → `fpu.mvmul(acc, b, a)`). Requires explicit `.clamp(0, N - 1)` on data-dependent indirect indices so bounds are always provable via `Val` intervals.
- **Stage 2 (`select.py`)**: Every op's **exact mathematical and numerical meaning** is now explicit in the IR (fidelity, accumulator dtype, `f32 → tf32_src` hops, SFPU approximation formula, valid-lane masking, user `impl=` expansions). This is the exact boundary where the **Formal Spec Checker** (Section 6) lifts and checks kernels!
- **Stage 3 (`place.py`)**: Assigns L1 byte offsets, ring depths, and Dst ping-pong halves/rows (preferring reuse that already satisfies existing ordering to avoid extra alias `SYNC`s). Inserts `SYNC` ops into the single ordered list, then runs the independent race/credit check.
- **Stage 4 (`split.py`)**: Projects each `RANGE`/`IF` onto the streams that participate in it and lowers each `SYNC` into `DValid`, hardware semaphore `0..7`, `KERNEL_CTRL` L1 counter, or eligible `FW_STREAM` descriptors.
- **Stage 5 (`emit.py`, `verify.py`, `asm.py`)**: Binds symbolic relocations (`row`, `release`, `addr_mod`, L1 addresses, semaphore/counter slots), diffs & hoists `CFG` writes (never across `exact=True`), inserts `STALLWAIT`/`SFPNOP` via single-pass cached loop transfer summaries, compresses eligible runs to `REPLAY`/`MOP`, verifies Tensix hardware hazards using `autogen/tensix.py` metadata (`bank_effects`, `lreg_reads`/`lreg_writes`, `sem_mask`, `writes_cfg`, `check_hw()`), lowers RV32 via [asm.py](tinybh/kernel/asm.py), and packs the PIC binary with `Program.pack()`.

---

## 6. Formalizing Models, Backward Passes & Precision (`tinybh/verify/`)

Instead of formalizing the compiler itself (which changes often) or scanning RV32 binaries, formalization sits **between a `tinygrad.Tensor` mathematical reference spec and the compiler's Stage 2 IR** — checking **what a kernel graph computes** and **at what precision**, in seconds, without running the model on CPU.

### 6.1 `tinygrad.Tensor` as the Mathematical Spec (Forward + Automatic Backward AD)

Users write the reference model and loss once using ordinary **`tinygrad.Tensor`** (`UOp.param` inputs, zero kernels executed — `tinybh.Buffer` owns physical Blackhole DRAM/L1 storage, while `tinygrad.Tensor` owns pure math):

```python
from tinygrad import Tensor, UOp, dtypes

def mlp_block(x: Tensor, w1: Tensor, w2: Tensor) -> Tensor:
  return (x @ w1).silu() @ w2

def train_step(x, y, w1, w2, m, v, lr):
  loss = mlp_block(x, w1, w2).sparse_categorical_crossentropy(y)
  dw1, dw2 = loss.gradient(w1, w2)         # symbolic reverse-mode AD on tinygrad's UOp DAG
  ...
```

Why `tinygrad.Tensor` + `rangeify` solves **models, backward passes, and movement ops** cleanly:
- **Zero custom Tensor frontend or autograd**: `tinygrad.Tensor` gives us broadcasting, matmul, grouped conv2d, softmax, attention, losses, tied embeddings, and symbolic `.gradient(...)` for free.
- **Matmul & conv meet at `REDUCE`**: Rather than matching WMMA/conv primitives, `tinygrad`'s `rangeify` pushes indices through movement ops so `x @ w` becomes `REDUCE(ADD, k, MUL(INDEX(A), INDEX(B)))`. Lifting Blackhole's `fpu.mvmul` loop produces the exact same `REDUCE` form.
- **Compositional checking**: Check layer-by-layer / block-by-block at DRAM `Buffer` boundaries (once layer `l` matches, treat its output as a fresh `UOp.param` for layer `l+1`) so 30+ layer models verify in milliseconds without UOp blowup.
- **Isolated dependency**: All `tinygrad` imports live behind one thin adapter (`tinybh/verify/tg.py`, never imported by `tinybh/runtime/` or `smi.py`), pinned to our fork so we can modify or later extract only the needed frontend/lowering slice.

### 6.2 Lifting Blackhole Kernel Graphs & Equivalence Checking

Given a Blackhole implementation (a single `@kernel` or an entire multi-kernel / multi-card training graph with `COPY`s and `shard_l1`s):

1. **Lift from Stage 2 IR (no CPU run, no hardware needed)**:
   - `SYNC` doesn't exist yet at Stage 2; `COPY`, `MOVE`, `PACK`, and `shard_l1` reduce to pure index-remapping maps (undoing 16×16 tiling, padded faces, `core_x`/`core_y` sharding, and multi-card splits).
   - Substitute each `LOAD(buf[idx])` with the last expression stored at `(buf, idx)`, across kernels in graph order.
   - Fold `RANGE` accumulations (`acc += ...`) into canonical `SUM`/`MAX` reductions over symbolic index domains.
   - Any user `impl=` or raw `TX`/`RV` block must be lifted from `autogen/tensix.py` instruction semantics (or else is marked **opaque** — preventing an LLM from cheating the checker!).
2. **Canonicalize & structurally diff**:
   - Normalize index maps, undo tiling/sharding bijections, merge split reductions (`SUM(tile, SUM(lane, ...))` → `SUM(k, ...)`), and apply exact algebraic rules (associativity/commutativity of sum/product, linearity, transpose).
   - Compare every output/gradient/weight update bottom-up against the spec DAG.
   - **Strict 3-valued verdict**:
     - `EQUAL` — mathematically equivalent for all inputs of the declared shape.
     - `DIFFERENT` — pinpoint the first diverging sub-expression, coordinate slice, and source kernel (e.g., `MISMATCH in dw1_kernel (mlp.py:42) [rows 16..31]: reads h1[k+1], spec expects h1[k]`).
     - `UNKNOWN` — **never counts as a pass**. Only for localized `UNKNOWN` sub-expressions (e.g., an unrecognized algebraic identity), fall back to fast randomized f64/rational micro-evaluation on *just that tiny sub-expression* (milliseconds, not a full CPU model run).

### 6.3 First-Class Blackhole Precision Contracts (`PrecisionPolicy`)

Exact symbolic equivalence proves the math is right in exact real arithmetic (stripping intermediate dtype casts on both sides before comparing), **not** that Blackhole's finite-precision quirks won't destroy model accuracy. Precision is checked **separately and statically directly on the unstripped Stage 2 IR**, against a declarative `PrecisionPolicy` (global or scoped via `with precision(...):`; weight quantization like `bfp8`/`bfp4` lives directly on the weight's `Buffer.dtype`):

```python
policy = PrecisionPolicy(
  matmul_fidelity={bf16: 3, f16: 4},        # minimum FPU HiFi phases
  accum_dtype=f32,                          # matmul & reduction Dst accumulators must be FP32
  forbid_f32_to_src_trunc=True,             # catch silent 19-bit TF32 truncation via SrcA/SrcB
  sfpu_max_ulp={"exp": 4, "rsqrt": 2, "sigmoid": 2, "tanh": 2},
  mask_padded_lanes=True,                   # nonlinear ops before reductions must mask padded faces
  grad_accum_dtype=f32,                     # backward reductions & master weights stay FP32
)
```

What the **Precision Checker** catches statically in milliseconds:
- **FPU HiFi truncation**: rejects `fidelity=1` (LoFi ~7-bit mantissa) when the policy requires HiFi3/HiFi4.
- **Silent SrcA/SrcB 19-bit truncation**: flags any Stage 2 `MOVE` that routes an `f32` tensor through `SrcA`/`SrcB` instead of direct `L1 → Dst` unless explicitly allowed.
- **Accumulator precision loss**: catches `bf16` Dst accumulation on matmuls, LayerNorm/RMSNorm sums, softmax denominators, or backward gradient sums.
- **SFPU approximation error**: checks each `MAP`'s explicit `approx` tag (`exp2_fast` LUT vs polynomial, `rcp` NR0/NR1/NR2, `rsqrt` NR steps) against hardware-measured ULP tables and `sfpu_max_ulp` (e.g., preventing `exp2_fast` LUT drift across 32 recurrent steps).
- **Padded-lane contamination**: verifies that `valid` masks are applied *after* nonlinear maps (`exp`, `rcp`) and *before* reductions (`sum_exp`, `max`).
- **Numerical stability lints**: flags unstabilized `exp(x)` without `max` subtraction or naive `E[x^2] - E[x]^2` variance in low precision.
- **Training / backward precision**: enforces FP32 master weights, FP32 gradient accumulation across microbatches/cards, and explicit loss scaling when training in `bf16`.

---

## 7. Progressive Takeover API (5 Abstraction Levels)

Every lowering stage produces an inspectable, editable `KernelProgram` that feeds straight into the next stage:

| Level | Author writes | Compiler still owns |
|---|---|---|
| **0. Choreography DSL** | `@kernel` (`noc.*`, `unpack.*`, `fpu.*`, `sfpu.*`, `pack`) | Everything (select, place, `SYNC`, split, stalls, MOP, RV32, checks) |
| **1. Single-op `impl=`** | `fpu.mvmul(acc, b, a, fidelity=3, impl=four_faces)` | Placement, `SYNC`, `p.row`/`p.release`/`p.addr_mod` relocs, full checks |
| **2. Pre-split `SYNC` edit** | Inspect/pin buffers or edit `SYNC`s on the single ordered stream | Independent race/credit check, 5-stream split, emission, hazard check |
| **3. Post-split stream edit** | `prog = k.lower(to="streams"); with prog.replace(chan.wait, exact=True): ...` | All other streams, regalloc, link, Tensix machine-hazard check |
| **4. Raw 5-RISC asm** | `RV32Builder` + `assemble_rv32` + `Program.pack` directly | Assembly & PIC packing only (explicit unchecked escape hatch) |

---

## 8. Module Architecture

```
tinybh/
  autogen/      Hardware ISA tables: tensix.py, cfg.py, rv32.py
  runtime/      Silicon runtime: card.py, graph.py (@jit + 64B CP/DMA), buffer.py (Buffer/ShardPlan),
                cluster.py (ETH + PCIe rings), grid.py (SKU/harvesting), abi.py, sys.py
  kernel/       v4 compiler:
                  uop.py       Pure Val DAG (interval bounds) + ordered Op list + printer
                  dsl.py       @kernel frontend, KernelProgram staged API, Stage 1 checks
                  select.py    Stage 2: move expansion, SFPU fusion/LReg/macro, fidelity, impl=
                  place.py     Stage 3: L1/Dst placement, SYNC insertion, independent race/credit check
                  split.py     Stage 4: 5-stream projection, SYNC -> SIGNAL/WAIT/DValid/FW_STREAM
                  emit.py      Stage 5: relocs, ConfigState diff/hoist, STALLWAIT/SFPNOP, REPLAY/MOP
                  verify.py    Stage 5: Tensix machine-hazard checker (O(ops) loop summaries)
                  asm.py       RV32IM builder, linear-scan regalloc, branch relax, encode (existing)
  verify/       Formal verification against tinygrad.Tensor reference models:
                  tg.py        Isolated adapter to pinned tinygrad fork (Tensor, UOp, gradient, rangeify)
                  lift.py      Stage 2 IR & kernel-graph lifter (undoes tiling/sharding/copies -> REDUCE)
                  compare.py   3-valued equivalence checker (strip casts + structural DAG diff)
                  precision.py Static PrecisionPolicy checker on unstripped Stage 2 IR
  tools/        disasm.py, pmc.py, viz.py (to be rebuilt on top of pre-split SYNC + 5-stream IR)
```

---

## 9. Bring-Up Milestones

| Milestone | Scope | Acceptance Criteria |
|---|---|---|
| **M0 — Spine** | `uop.py`, `split.py`, `emit.py`, `verify.py` (Tensix hazard checker), raw 5-stream builder | Hand-written 5-RISC `add` and `two_products` assemble, pass hazard checker, disassemble cleanly, and match silicon. |
| **M1 — Bank Borrowing & `impl=`** | `dsl.py`, `select.py` (FPU + SrcA/B borrow/release + `impl=`), `place.py` (`SYNC` + independent race check) | `two_products` compiles from `@kernel`; `impl=four_faces` round-trips byte-for-byte; releasing `B` early fails pointing to the second `mvmul`; deleting a `SYNC` fails the independent race check. |
| **M2 — Full Protocols & SFPU** | Ring credits, alias `SYNC`s, SFPU fusion + LReg + `REPLAY`/`MOP`, post-split `exact=True` override | `activate(n=11)` emits all 4 `SYNC`s (DMA→UNPACK, ring credit, bias/out alias, MATH→PACK); pinning output away from bias removes the alias `SYNC`; `sum_exp` masks partial faces after `exp`. |
| **M3 — Spec, AD & Precision** | `tinybh/verify/` (`tg.py`, `lift.py`, `compare.py`, `precision.py`) | `relu(W @ x)` passes as both 1 fused kernel and 2 split kernels; wrong tile index pinpoints the failing kernel & coordinate; backward pass `dW, dx` verified symbolically against `tinygrad.Tensor` forward spec; `fidelity=1`, `bf16` accum, and `f32→SrcB` truncation caught statically by `PrecisionPolicy`. |
| **M4 — Collectives, Perf & Workloads** | Multicast, `send`/`gather`, `FW_EXCHANGE`, `FW_STREAM`, `SFPLOADMACRO`, `d4drc`/`inkling`/`qwen38`, VIZ v2 | `waves` passes; `matmul_peak` & `gdn_step` hit < 25 ms compile and match silicon roofline; end-to-end workloads verified against `spec/` before running on silicon. |
