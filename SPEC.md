# Blackhole Kernel DSL Specification & Plan

A minimal, typed SSA compute-schedule language for Tenstorrent Blackhole that reads like a modern GPU DSL while compiling 1:1 to Blackhole's 5-RISC + Tensix architecture. Zero `tinygrad`/`UOp` dependency, **zero Python AST parsing**, and **strictly one canonical way to write every operation**.

---

## 1. Design Rules & Hardware Separation

- **Strictly one canonical way:** Every operation has exactly one spelling, enforced statically by the frontend:
  - One Dst initializer (`full(spec, value)`) — no `empty` vs `zeros` vs `D(0., ...)` split.
  - One matmul (`mm(lhs, rhs, ...)` / `acc += mm(...)`) in standard math order (`lhs @ rhs`) — no `@` alias, no `A(...)`/`B(...)` wrappers.
  - One plain store (`dst[i] = val`) — `copy(...)` is strictly for routed or `where=`-predicated NoC transfers, and `pack(...)` is strictly for Dst→fresh-SRAM conversion or hardware packer options (`add=`, `relu=`, `mask=`, `fill=`, `where=`).
  - One way to write grid loops (`for ... in shard(...):` / `for ... in grid_2d(...):` in the kernel body — never duplicated in `@kernel(...)`), one hardware loop (`loop`), and one raw core splitter (`partition`).
  - One way for lane math (`where(c, a, b)`, `maximum(a, b)`, `minimum(a, b)`, `==`, `!=`, `a / b`) — no `.where()`, `.eq()`, `.maximum()`, or `recip()` duplicates.
  - One way to declare outputs (`output(spec)` at kernel scope + `return`).
- **Human-readable names (no 1-letter hardware acronyms):** `A`/`B`/`D`/`d=`/`p=`/`l1` are replaced by automatic lowering + readable names (`load`, `sram`, `SRAM`, `full`, `reg`, `src_a`, `src_b`, `stages=`, `phases=`, `fpu`). Only universal math shorthands remain (`.T` for transpose, `mm` for matrix multiply).
- **Shapes, dtypes, layouts, and address spaces live in the function parameters:** `@kernel(cores=...)` inspects parameter annotations via standard Python `inspect.signature` (zero AST parsing), unifies symbolic dimensions across arguments, validates contracts at the boundary, and exposes pre-grouped tile views inside the kernel body.
- **Control-only RISC-V (no data compute on Baby RISC-V):** The five RV32IM cores (`BRISC`, `NCRISC`, `TRISC0..2`) have no hardware FPU and exist strictly to run control flow (`loop`), integer address/coordinate arithmetic (`Sym`), NoC transfers (`FW_STREAM`), and Tensix instruction dispatch. All numeric computation — including final argmax and top-k routing — runs on the Tensix coprocessor (`FPU`/`SFPU`). The only data crossing from L1 into RV32 is read-only integer indirection via `scalar(sram_slot)` (e.g., `tokens[pos]`, `W[ids[0, e]]`). Because RV32 never computes or writes tensor data, Lean formalization never needs RV32 data semantics or opaque `RawRV32` blocks.
- **Explicit DRAM schedule, seamless on-chip math:** DRAM staging (`load(...)`), routing (`route=`), pipeline depth (`stages=`), fidelity (`phases=`), FPU/SFPU overlap (`on(PACK)`), Dst placement (`at=`), and `sfpmacro` stay 100% explicit where they matter. Once data is in worker SRAM (`L1`), L1↔SrcA/B↔Dst transitions, `tileize`/`untileize`, `Row` broadcasts, and `ZEROACC` vs SFPU constant lowering are inferred automatically from types and liveness.
- **100% automatic mechanicals:** The compiler owns SRAM staging-ring inference and auto-cranking (default up to `stages=8` inside loops, auto-clamped to `min(8, trips)`), layout-driven `tileize`/`untileize`, `SrcA`/`SrcB` double-bank ping-pong, consecutive `SrcB` reuse, and `release` masks (inferred from SSA liveness), `Dst` auto-placement and auto double-buffering (`stages=2` when live footprint fits one 512-row half), `ZEROACC` vs SFPU constant selection via `check_dst`, 5-RISC synchronization and 8-semaphore coalescing, config diffs, per-physical-row `STALLWAIT`, `MOP`/`REPLAY`, concurrent `UNPACK0`+`UNPACK1`, `Unpackers[0].WroteDst` erratum, `DstRowValid` narrow-bit seeding and write-port race avoidance, and unified `FW_STREAM` DMA lowering.
- **Single authoritative effect table:** Every IR op has one definition of its tier types, resource reads/writes, valid states, engine, and precision — driving all compiler analyses (`resolve`, `place`, `sync`, `emit`), `VIZ`, and Lean export.

---

## 1a. Worker SRAM (L1) Allocation, Persistence, Expiration & Per-Core Floor

- **Within a kernel (`place_l1`):** Scratch SRAM grows upward from `DATA_BASE` (`0x6000`, fixed for every kernel). Allocation is core-mask-aware (disjoint cores reuse the same L1 addresses), lifetime-aware (non-overlapping happens-before spans reuse L1), and auto-cranks `stages=None` staging rings up to `min(8, trips)`, shrinking to fit budget.
- **Across kernels (`@jit` / `CommandGraph` + persistent SRAM):** Every `@jit` step captures the full graph of kernel launches and tensor versions. Persistent SRAM tensors grow downward from `L1_END` (`0x180000`) with two lifetimes and **no manual `free()` inside graphs**:
  1. **Graph-scoped SRAM intermediates:** Returned by kernel A and consumed by kernels B..K in a `@jit` `CommandGraph`. Whole-graph SSA def-use liveness automatically expires the buffer after its last consumer launch and reuses its top-down L1 interval for subsequent launches.
  2. **Long-lived resident state/weights:** `Tensor.l1(shape, dtype, cores=mask)` stays pinned across steps until explicitly dropped (`del` / `t.free()` or `with l1_scope():`).
- **Per-core L1 floor (`l1_limit[core_id]`):** Every persistent SRAM tensor carries its 138-bit `core_mask` (inferred from its producer kernel's active cores, or explicit `cores=`). Instead of one global `l1_floor`, `place_l1` enforces `p.at + p.size <= min(l1_limit[c] for c in p.core_mask)`. Cores that do not hold a persistent tensor automatically get that L1 region back as free scratch. Top-down allocation with `core_mask` interference keeps remote `mcast`/`Send`/`Gather` targets at identical L1 addresses across all participating cores.
- **Worker code placement.** The compiler and host enforce `max(scratch[:active]) + round_up(len(image), 64) <= min(l1_limit[:active])`. Each limit accounts for persistent storage and live graph temporaries. If the measured image needs more room, the compiler retries scratch placement with the common ceiling minus the aligned image size. The CP caches code downward in the free interval. It preloads around a running image when both fit and waits before overwriting it otherwise. Graph replay rejects a lower persistent allocation that would invalidate the compiled placement.
- **Code size diagnostics.** Twelve consecutive repetitions of an operation sequence of length 1–8 in one block trigger a warning. Images over 32 KiB report per-RISC byte counts. Both warnings are advisory. Use `loop` to keep repeated operations in the emitted loop body.

## 1b. NoC Multicast, Barriers & Group Uniformity

BRISC handles ordinary reads and NoC0 multicast. NCRISC handles ordinary writes and NoC1 multicast. Each RISC owns the read, credit and multicast initiators on its network. The firmware tracks NoC1 read and write completion separately.

`FW_STREAM` uses mixed-radix counters for affine loop nests and flattened jobs with compatible division and remainder periods. A worker may start partway through a period. The initial byte offset includes the shard origin and the initial counter phase controls the first carry. Incompatible periods or indirect addresses fall back to a shorter stream or a single transfer.

- **All-worker multicast (`all_cores()`):** Single-operation broadcast to all active workers of a launch (`1..138` / `1..120`), usable for both DRAM → SRAM and SRAM → SRAM.
- **One-time vs streaming multicast:**
  - *One-time DRAM → all cores / rect:* `w = load(gamma, route=all_cores())` (`FW_SHARE` for one contiguous transfer to a fresh slot, `FW_STREAM` for pitched reads).
  - *One-time SRAM → all cores / rect:* `copy(buf, buf, route=all_cores())` (`FW_BCAST`).
  - *Streaming 2D-multicast GEMM:* `la = load(A[...], route=row, stages=4)` on NoC0 and `lb = load(B[...], route=col, stages=2)` on NoC1 (`FW_STREAM` with staggered leaders). Each peer returns an atomic credit to the leader for slot `(first + i) % stages` after consuming it. The leader checks all peers for that slot before reuse and retires the final partial wave before exit.
- **Barriers:** Inter-kernel barriers are automatic in `CP`. Within a kernel, every routed transfer carries its own completion flag; `barrier(group)` (0-byte `Gather` to leader + 0-byte `fw_bcast` flag back) handles in-place persistent SRAM phase reuse.
- **Uneven work & weird matmul shapes (static group-uniformity law):** Inside a single streaming multicast `load(..., route=g)`, every member core must execute the same number of steps (otherwise the leader blocks waiting for an exited peer's credits). Uneven shapes use two deadlock-free patterns:
  1. *Tail-wave rectangle shrinking:* narrow `rect(...)` to active rows/cols inside `with on(active):` on the tail wave (automated by `grid_2d(...)`) so idle cores skip work cleanly.
  2. *Broadcast outside uneven loops:* `load(..., route=all_cores())` once before an uneven per-core `for step in loop(cnt):` loop of independent `FW_STREAM` reads, followed by `Gather` + `all_cores()`.
- **Static group check in `verify.py`.** For every `Group` multicast: (1) `leader(g) ∈ members(g)`, (2) enclosing `loop` bounds and `on(mask)` predicates are uniform across `members(g)`, and (3) concurrent groups never target overlapping L1 ranges on a shared core.

## 1c. Hang and corruption prevention

These are required invariants for DSL programs. Static checks, firmware and the local proofs in §8 cover different parts of them. Proving that every emitted binary preserves every invariant remains open.

| Hang / Corruption Class | Hardware Failure Mode | Static DSL / Compiler / Firmware Guarantee |
|---|---|---|
| **5-RISC sync & semaphores** | Circular wait across RISCs; 4-bit hardware semaphore overflow (`> 15` wraps to `0`); unbalanced 0-trip `loop` | Correct-by-construction SPSC edges (forward or credit `stages ≥ 1`, Lean `Sync.lean`); static check proves every semaphore stays `≤ 15` and returns to `init` at exit for all trip counts |
| **SrcA / SrcB Wait Gate** | FPU reads empty bank; Unpack writes occupied bank; bank left live across `loop`; `Unpackers[0].WroteDst` erratum | `SrcA`/`SrcB` are affine SSA values (`≤ 1` live/bank); `release` inferred from liveness; loops preserve entry bank occupancy (Lean `Banks.lean`); compiler auto-emits `UNPACR_NOP` clear-and-give and post-loop `CLEARDVALID` |
| **Multicast (`Group` / `all_cores`)** | Peer exits streaming multicast early (leader hangs waiting for credits); leader outside group; 1-tile self-only broadcast hang | Static check enforces `leader(g) ∈ members(g)` and group-uniform enclosing `loop`/`on(mask)` across all `c ∈ members(g)`; firmware lowers 1-tile groups to unicast automatically |
| **Peer `Send` / `Gather` / `LINK`** | Unmatched `Send` or wrong coord; `Gather` arrival count mismatch or inactive receiver; unequal `LINK` rounds | Static grid check verifies symmetric `Send` pairs (matching sizes & visit counts); `Gather` derives exact arrival counts from active senders, rejects inactive receivers, and reserves L1 from kernel entry; `LINK` checks uniform round counts & sizes |
| **NoC silicon errata & coords** | Addressing clock-gated/invalid tile stalls NIU permanently; `NOC_CMD_WR_INLINE` to L1 locks NIU; `NOC_CMD_PATH_RESERVE` flit loss; `CMD_BUF_OVFL` drops requests | `coord(x, y)` bounds-checks live worker tiles; firmware never uses `NOC_CMD_WR_INLINE` to L1, `NOC_CMD_PATH_RESERVE`, or `NOC_CMD_L1_ACC_AT_EN`, and gates every push on `CMD_BUF_AVAIL` |
| **Memory, layout & L1 bounds** | Out-of-bounds DMA or L1 overlap clobbers `KERNEL_CTRL`, cached code, CP, or DMA; scrambled `ROW_MAJOR` vs `TILED` reads; out-of-range indirect index `W[ids[0, e]]` | `reshape` preserves element count; transfers are strictly byte-preserving (matching `dtype`, `layout`, and byte size) with proven static bounds under active predicates; indirect indexing requires a `value_range=(lo, hi)` contract (verified at host/graph boundary or from producer) or explicit `.clamp()`/`%`; `place_l1` stays strictly within `[DATA_BASE, l1_limit[cid])` |
| **Dst hazards & `ZEROACC`** | SFPU reads `ZEROACC` (`DstRowValid = 0`) rows; same-cycle `ZEROACC`/write-port race corrupts `DstRowValid`; missing `STALLWAIT` | 1,024-bit physical row tracking (`uninitialized \| zeroacc \| live(dtype)`); `check_dst` automatically selects 1-cycle `ZEROACC` only when no SFPU read can observe an unmaterialized row and materializes via SFPU otherwise; compiler auto-inserts cross-client write-port/`ZEROACC` sync, per-row `STALLWAIT`, and narrow valid-bit seeding |
| **Control flow & `sfpmacro`** | Negative `loop` wraps unsigned; Python `bool` in `on()`/`where=`; unsynchronized L1-dependent loop bounds; raw sync op in `sfpmacro` | `loop(lo, hi, step)` clamps `hi < lo` to 0 trips; `on(mask)` requires pure core-coord `Sym`; symbolic `__bool__` raises `TypeError`; unsynchronized L1-dependent control is rejected; `sfpmacro` allows only pure `tt.SFP*` compute ops (never `SEMWAIT`/`STALLWAIT`/`SETRWC`/`CLEARDVALID`) |
| **Uninitialized reads & outputs** | Reading unwritten SRAM scratch (ver 0, core-only, 0-trip); overlapping or incomplete output stores | Static SSA liveness rejects version-0 non-persistent SRAM reads and verifies unique, complete output coverage across cores |

---

## 2. Architecture: 4 Physical Tiers, Typed Signatures & Layout, and SSA-Backed `Reg`s

```text
DRAM Tensor (typed Spec: Tile | Row | RowMajor, shape, dtype, pad, alloc id)
  │  load / y[i] = val / copy (BRISC / NCRISC / ERISC — DMA, mcast, Send, Gather, LINK, Atomic; auto SRAM ring)
  ▼
SRAM / L1 value (Blackhole 1.5 MiB worker L1; inferred staging ring stages=1..8 or explicit sram(Spec))
  │  auto-unpack (TRISC0 auto-tileize if RowMajor; or explicit src_a/src_b for manual sharing / MOVB2A)
  ▼
SrcA, SrcB (2 banks × 64×16 each, always tiled; affine SSA values — ≤1 live per bank, auto release & SrcB reuse)
  │  mm / gmpool / fpu / reg (TRISC1 FPU)
  ▼
Dst Reg (1024×16 swizzled rows = 2×512 halves = 32 f32 / 64 bf16 tiles; stages=1|2, at=)
  │  LaneExpr ops / .sum() / .max() / sfpmacro (TRISC1 MATH or on(PACK) TRISC2)
  ▼
y[i] = expr  /  pack(...) -> SRAM -> DRAM output Tensor
```

### Typed Shapes, Layout & Address Space in Function Parameters

Every kernel parameter carries a typed `Spec` annotation inspected at trace time via Python's `inspect.signature` (**zero AST parsing**). There are only **3 physical layout constructors** plus the `SRAM[...]` address-space wrapper — matching Blackhole's real hardware (every tiled face is always 16 elements wide):

| Spec Constructor | Physical Shape | Storage Layout | Broadcast / Hardware Behavior |
|---|---|---|---|
| `Tile[dtype, *dims]`<br>`Tile[dtype, *dims, rows=r]` | `(*dims, 16, 16)` (or BFP `9×16` / `17×16`; `rows ∈ {2, 4, 8}` for partial-height faces) | `TILED` | Standard 16×16 face tensor. `x.tiles` gives `(*dims,)`; `x.shape` gives the full physical shape `(*dims, rows, 16)` so intra-face indexing (`block[:, r]`) and signed reduction axes (`acc.sum((0, -1))`) work identically to NumPy. Optional `pad=(r, c)` for odd faces. |
| `Row[dtype, *dims]` | `(*dims, 1, 16)` | `TILED` | 1-row vector per face (e.g. norm weights, decode vectors, or 16 packed scalars like `Row[i32]` of shape `(1, 16)` indexed at `ids[0, e]`). Because its physical shape ends in `(1, 16)`, `Tile * Row` automatically row-broadcasts (`Broadcast.ROW`) via standard NumPy broadcasting rules. |
| `RowMajor[dtype, *dims]` | `(*dims,)` | `ROW_MAJOR` | Contiguous row-major tensor. Triggers automatic hardware `tileize` on unpack and `untileize` on pack. |
| `SRAM[Spec]` | Same as inner `Spec` | Same as inner | Marks a persistent worker-L1 parameter (default address space is DRAM). |

*(Note on column reductions: Blackhole has no `(16, 1)` physical storage format — `.sum(-1)` / `.max(-1)` replicates each row's reduced value across all 16 columns of a `(16, 16)` face, so `scales` and `lse` are standard `Tile[f32, ...]` tensors that broadcast across tiles directly without a hardware broadcast instruction.)*

**Symbolic dimension unification & grouping:**
- Concrete ints (`Tile[bf16, 12, 1]`) pin exact tile dimensions — a kernel whose parameters are all concrete compiles offline with zero arguments (`gate_up.compile()`).
- Symbolic strings (`Tile[bf16, "bs", "st", "h", 2, "half"]`, `Tile[f32, "st", "half"]`) are unified across all incoming `Tensor` arguments at trace time (solving contiguous groupings automatically and raising if under-constrained or mismatched), then exposed as pre-grouped views (`x.tiles == (bs, st, h, 2, half)`).
- Offline compilation binds symbolic dims by keyword: `rope_apply.compile(bs=16, st=32, h=32, half=2)`.

**Where each kind of "layout" belongs:**
1. **Physical format (`Tile`/`Row`/`RowMajor`/`bfp4`/`bfp8`/`pad=`):** On the `Tensor` and parameter `Spec` — never repeated as flags on unpack/pack/copy.
2. **Address space (`DRAM` vs `SRAM[...]`):** On the `Tensor` and parameter `Spec` — replaces `_l1` naming conventions.
3. **Contiguous tile grouping (`("mt", "g", 4)`):** In the parameter `Spec` when fixed for the kernel, or via `x.reshape(...)` when config-dependent (e.g. `gemm_4x4`'s `T_b` / `tilized_out`). DRAM storage order stays explicit and 1:1 with NoC bursts.
4. **Core sharding & routing (`partition`, `shard`, `grid_2d`, `rect`, `all_cores`):** Strictly inside the kernel body (never baked into DRAM tensor types; only persistent `SRAM` tensors carry `core_mask`).

### Unified SPSC Queue Model
`SrcA`/`SrcB` banks (`stages=2`), `Dst` halves (`stages=1|2`), and `SRAM` staging rings (`stages=1..8`) are all single-producer single-consumer (SPSC) queues. `stages` affects only throughput and memory footprint, never numerical results.

### Control Flow, Block-Local Scope & SSA-Backed `Reg` Handles (Zero AST, No `to=`, No `when()`, No `phi()`)
There is **1 dynamic control form** (`loop`) and **1 static scoping form** (`on`):
- **`for i in loop(start, stop, step):`** (same signature as Python's `range`, clamping `stop < start` to 0 trips):
  - **SSA-backed `Reg` handles (no `to=` boilerplate):** `full(...)` and `reg(...)` return a `Reg` handle wrapping `(buf, stamp)`. Updating an outer `Reg` inside a loop uses standard Python in-place syntax:
    - `acc += mm(lhs, rhs, phases=3)` / `acc[lo:hi] += mm(...)` / `acc += gmpool(...)` / `acc += fpu(...)` — in-place FPU accumulate (including sub-slices via Python's `__getitem__ → __iadd__ → __setitem__` protocol).
    - `o *= alpha`, `acc += v * v`, `l += p.sum(-1)` — in-place SFPU arithmetic update.
    - `m[...] = m_new` or `diff[i] = ...` — overwrite whole `Reg` or slice in place.
  - **Stale-reference safety:** Every `LaneExpr` (`LRef`) captures an immutable `(buf, stamp)` snapshot at expression construction time — never a mutable pointer to `Reg`. Overwriting `m[...] = m_new` before materializing a lazy expression that references the old `m` fails statically (`stale Dst`), preserving full SSA soundness.
  - **Two-pass loop tracing:** Pass 1 discovers which outer `Reg` buffers are mutated inside the loop; Pass 2 re-traces with loop-carried SSA versions and binds exit aliases. Values allocated *inside* a loop are block-local (reading them outside the loop is a static error).
- **`with on(core_mask | PACK):`**
  - `with on(PACK):` routes SFPU issue to `TRISC2` (`PACK`) overlapped with `TRISC1` (`MATH`).
  - `with on(core_mask):` restricts a stage to a static core-coordinate subset (`core.id`, `core.x`, `core.y`). `Dst`/`SrcA`/`SrcB` cannot enter or escape (roles communicate strictly through SRAM/DRAM), eliminating conditional `Dst` rebinding and `phi()`.
- **Spatial iteration helpers (body-only, one way each):**
  - `partition(extent, skew=None)` — returns `(base, count)` partitioning `extent` across active cores (with optional per-row bandwidth skew).
  - `shard(*dims, skew=None)` — yields core-partitioned indices over `dims` (built on `partition` + `loop`).
  - `grid_2d(mb, nb, step=(rm, rn))` — yields `(m, n, row, col)` with automatic tail-wave rectangle shrinking and static output coverage.
- **Single-op predication & branchless math:** Guarded routed transfers/packs use `where=cond`; conditional lane math uses `where(cond, a, b)`.
- **Outputs:** Pure kernels allocate `y = output(Spec)` at kernel scope and `return y` (write-once by construction); only genuine in-place state (KV caches, persistent SRAM state, optimizer slots) is mutated via input parameters.

### Unified `full(Spec, value)` & 3-State `Dst` Physical Model (No `empty`, No `zeros`)
Every physical `Dst` row (indexed by `adj16` / `adj32` / `adj32_noswizzle` over 1,024 physical 16-bit rows) has state:
- `uninitialized` — never written (cannot be read).
- `zeroacc` — marked by `ZEROACC` (`DstRowValid = false`); hardware supplies `0` to FPU (`mm`/`fpu`/`gapool`) and packer (`pack`), and `-∞` to `gmpool`. SFPU reads are illegal on silicon.
- `live(dtype)` — materialized `16b` (`bf16`/`f16`/`i8`/`i16`) or `32b` (`f32`/`i32`).

The author **never chooses manually** between `ZEROACC` and SFPU constant fill. There is **one** Dst initializer: **`full(Spec, value, *, at=None, stages=None)`** (and `r[...] = 0` to re-zero an existing slot). During planning, `check_dst` selects the exact hardware instruction automatically:
1. If every row is overwritten before any read → dead-eliminated (0 cycles).
2. If `value == 0` and `check_dst` proves no SFPU read can observe an unmaterialized row (even on 0-trip loops) and no `gmpool` consumes it → **1-cycle `ZEROACC`**.
3. If `value == -inf` and only `gmpool` consumes unmaterialized rows → **1-cycle `ZEROACC`**.
4. Otherwise → **materialized via SFPU constant write** (`Sfpu(dst, LConst(value))`).

Data rows, valid bits and the 32 shared write ports have separate hazard masks. Width reinterpretation uses `r.read(dtype)` on an aligned backing allocation (4 aligned `f32` faces cover 8 `bf16` faces). The compiler automatically seeds narrow valid bits before wide writes when narrow reads follow, and derives all `STALLWAIT` and hazard checks from the exact 1,024-bit physical row mask.

### Odd Shapes & Padding Safety
`Tile[dtype, *dims, pad=(rows, cols)]` carries both logical extents and padded 16-wide physical storage. Odd tails are masked on output by `pack(..., mask=(rows, cols), fill=0.0 | -inf)` — inferred from `pad` and the downstream fold identity (`0` for sum/GEMM, `-∞` for max/softmax) — or mid-kernel via `where(col < valid, ...)`. The compiler evaluates SFPU expressions on the active pad value to reject silent padding bugs (e.g., `0.0`-padded tile → `exp` → `sum` adding `1.0` per padded lane).

---

## 3. Authoring Surface (One Canonical Way Per Operation)

**Decorator, grid & control:** `@kernel(cores=...)`, `core.id` / `core.x` / `core.y`, `coord(x, y)`, `rect(...)`, `all_cores(noc=1)`, `barrier(group)`, `partition(extent, skew=)`, `shard(*dims, skew=)`, `grid_2d(mb, nb, step=)`, `loop(stop)` / `loop(lo, hi[, step])`, `with on(core_mask | PACK):`.

**Specs & storage:** `Tile[...]`, `Row[...]`, `RowMajor[...]`, `SRAM[...]`, `output(spec)`, `sram(spec, *, stages=, at=)`, `full(spec, value, *, stages=, at=)`, `scalar(sram_val)`, `r.read(dtype)`.

**10 Hardware Effects (1 canonical spelling each):**

| # | Primitive | Hardware Unit / ISA | Reads | Semantics & "One Way" Rule |
|---|---|---|---|---|
| 1 | `load(src, *, route=, stages=)`<br>`dst[i] = val`<br>`copy(src, to, *, route=, where=)` | BRISC / NCRISC / ERISC (`FW_STREAM`) | DRAM or SRAM | Strictly byte-preserving DRAM/SRAM transfers (matching `dtype`, `layout`, size). `load(src)` allocates an inferred SRAM ring (DRAM→SRAM, no `where=`); `dst[i] = val` performs any plain unrouted store into an existing SRAM/DRAM view (auto-packing Dst/Expr if needed); `copy(src, to, route=, where=)` is **only** for routed (`rect`/`all_cores`/`Send`/`Gather`/`LINK`/`Atomic`) or `where=`-predicated transfers into an existing dest (plain unrouted unpredicated `copy` is rejected). |
| 2 | Implicit in FPU ops (`x`, `x.T`)<br>Escape hatch: `src_a(x)` / `src_b(x)` | TRISC0 `UNPACK0`/`UNPACK1` (auto-`tileize` if `RowMajor`) or TRISC1 `MOVD2A`/`MOVD2B`/`MOVB2A`/`TRNSPSRCB` | SRAM, Dst, or SrcB (for `src_a`) | `mm`/`gmpool`/`fpu` auto-unpack operands into affine `SrcA`/`SrcB` banks, auto-reuse identical consecutive `SrcB` operands, and infer bank `release` from liveness. `x.T` produces a lazy transposed operand (Unpacker 0 transpose on `SrcA`, `TRNSPSRCB` on `SrcB`, or `Unpack(T)→Dst` when assigned/materialized). `src_a(x)`/`src_b(x)` are only for explicit non-adjacent sharing or `MOVB2A`. |
| 3 | Implicit in `LaneExpr` / `r[...] = expr`<br>Explicit: `reg(x, *, dtype=, bcast=, row=, at=, stages=)` | TRISC0 `UNPACK_TO_DEST`, TRISC1 `MOVA2D`/`MOVB2D`, or TRISC1/2 `SFPU` | SRAM, SrcA, SrcB, or `LaneExpr` | Using an SRAM view in math auto-unpacks to `Dst` (auto-promoting `bf16→f32` and applying `Row` broadcasts). `reg(...)` materializes a lazy `LaneExpr` (e.g. to split >8 live LRegs or unpack once for reuse), pins `at=`/`stages=`, or performs explicit `MOVB2D` (`row=`/`bcast=`). Rejects bare constants (use `full`). |
| 4 | `full(spec, value, *, at=, stages=)`<br>`r[...] = 0` | TRISC1 `ZEROACC` or `SFPU` constant | — | Single Dst constant initializer. Compiler automatically selects 1-cycle `ZEROACC` for `0` (when no SFPU read observes an unmaterialized row) and `-inf` (when only `gmpool` reads it), dead-eliminates overwritten rows, and materializes via SFPU otherwise. |
| 5 | `mm(lhs, rhs, *, phases=, bcast=)`<br>`acc += mm(lhs, rhs, *, phases=, bcast=)` | TRISC1 `MVMUL` (or `GAPOOL` for 4-row Dst alignment) | `lhs` (`SrcB`), `rhs` (`SrcA`), optional `acc` | Standard math order **`lhs @ rhs`** (`lhs → SrcB`, `rhs → SrcA`, so `x @ W.T` and `Q @ K.T` naturally put `.T` on `SrcA` and shared activations on `SrcB`). Single matmul primitive (no `@` alias). `phases=` sets fidelity `1..4`; `bcast=True` broadcasts a single logical `lhs` (`SrcB`) row. `acc += mm(...)` accumulates in place; standalone `mm(...)` allocates a fresh `ZEROACC` Dst. |
| 6 | `gmpool(src, mask)`<br>`acc += gmpool(src, mask)` | TRISC1 `GMPOOL` | `src` (`SrcA`), `mask` (`SrcB`), optional `acc` | Column max-pool (`acc` initialized via `full(..., -inf)` lowers to `ZEROACC`). Hardware writes 4 physical rows (all reserved by scheduler); logical row 0 holds the maxima. |
| 7 | `fpu(op, lhs, rhs, *, bcast=, phases=)`<br>`acc += fpu(op, lhs, rhs, *, bcast=, phases=)` | TRISC1 `ELWADD` / `ELWSUB` / `ELWMUL` | `lhs` (`SrcA`), `rhs` (`SrcB`), optional `acc` | Elementwise **FPU** op (`op ∈ {"add", "sub", "mul"}`, standard `lhs - rhs` order; use when targeting the FPU array / BFP inputs / FPU broadcasts rather than SFPU `+`/`-`/`*`). |
| 8 | `x.sum(axis)` / `x.max(axis)` | TRISC1 `MATH` or `on(PACK)` TRISC2 (`SFPTRANSP` / `SFPSWAP` / `ror8`) | `Dst` or `LaneExpr` | SFPU reduction using standard signed physical axes (`-1` cols, `-2` rows, `0` tile dim, or tuple; `None` reduces all). Column reduction replicates across all 16 columns of the face. |
| 9 | `sfpmacro(r, words, *, templates=, seqs=, setup=, store_format=, span=, spec=)` | TRISC1 `MATH` or `on(PACK)` TRISC2 (`SFPLOADMACRO`) | `r: Reg(live)` | Explicit 4-subunit SFPU pipeline escape hatch (pure `tt.SFP*` compute ops only). `spec=` records an unverified numerical claim. |
| 10 | `y[i] = expr` (plain store)<br>`pack(x, to=, *, dtype=, layout=, stages=, relu=, add=, mask=, fill=, where=)` | TRISC2 `PACR` (auto-`untileize` if `RowMajor`) | `x: Dst\|LaneExpr`, optional `add: bool\|Sym` (reads `to`) | Plain stores to existing SRAM/DRAM use `y[i] = expr`. `pack(...)` is **only** for Dst→fresh-SRAM conversion (e.g. `pack(p, dtype=bf16)`) or passing packer options (`add=`, `relu=`, `mask=`, `fill=`, `where=`); optionless `pack(x, existing_to)` is rejected. |

---

## 4. Three-Layer SFPU Model

SFPU code stays pure Python for ~95% of kernels, with typed intrinsics and raw `SFPLOADMACRO` available when needed:

### Layer 1 — Lazy `LaneExpr` Expressions
Python operators (`+`, `-`, `*`, `/`, `&`, `|`, `^`, `<<`, `>>`, `<`, `>`, `<=`, `>=`, `==`, `!=`, `.cast()`, `.bitcast()`, `.trunc()`, `.stoch_round(dtype)`) and library functions (`where(cond, a, b)`, `maximum(a, b)`, `minimum(a, b)`, `abs`, `exp`, `exp2`, `log`, `log2`, `sqrt`, `rsqrt`, `sigmoid`, `tanh`, `silu`, `gelu`, and `*_fast`) build a **lazy, fused `LaneExpr` DAG** (zero `Dst` slots allocated):
- `a / b` folds constant divisors to `a * (1 / b)` and lowers dynamic divisors to `a * recip(b)` (no separate `recip()` needed in user code; `recip_fast` remains for fast approximations). `log(x)` lowers to `log2(x) * ln(2)`.
- `a * b + c` fuses to 1-cycle `SFPMAD`; `where(cond, t, f)` lowers to `SFPSETCC` / `SFPPUSHC` / `SFPCOMPC` / `SFPPOPC`.
- Constants `0, 1, -1` map to hardware `LReg9..11`; up to 3 more constants live in `LReg12..14`.
- Standalone `*_fast` ops (`silu_fast`, `tanh_fast`, `sigmoid_fast`, `gelu_fast`, `exp_fast`, `exp2_fast`, `recip_fast`) use `SFPLOADMACRO` pipelines for supported shapes.
- **No silent spilling:** if >8 `LReg`s are simultaneously live, compilation fails statically and names the live values so the author can split an intermediate with `reg(...)`.
- 1-element 32-bit SRAM views (e.g., `wts[0, e]`, `lr[0, near]`) lift directly into `LaneExpr` as scalar broadcast loads.
- `Row` views (`(..., 1, 16)`) automatically row-broadcast against `Tile` operands (`(..., 16, 16)`).

### Layer 2 — Typed SFPU Intrinsics (Inside `LaneExpr`, 100% Formalizable)
Low-level SFPU hardware operations remain typed `LaneExpr` nodes so LReg allocation, liveness, and Lean semantics stay exact:
- `row, col = tile_idx()` (intra-face row `0..15` and column `0..15`) and `lane()` (raw 32-lane index `0..31`)
- `arecip(x)` (`SFPARECIP`), `exexp(x)` / `exman(x)` / `setexp(x, e)`
- `lut6(x, slopes, offsets, cut=, odd=)` (`SFPLUTFP32` 6-piece piecewise-linear LUT)
- `ror8(x)`, `transpose4(a, b, c, d)` (`SFPTRANSP`), `at(r, tile, row, odd)`

### Layer 3 — Explicit `sfpmacro(...)` Escape Hatch
For hand-scheduled 4-subunit `SFPLOADMACRO` pipelines (`Load`, `MAD`, `Simple`, `Round/Store`) using explicit `tt.SFP*` compute instructions (no sync/control ops permitted). The compiler checks the instruction class and Dst span. Numerical equivalence to `spec=` remains a proof obligation.

---

## 5. Control-Only RISC-V & Why SFPU Owns Argmax / Top-K

On Blackhole, the 5 Baby RISC-V cores are scalar **RV32IM** (no hardware `F` extension). Comparing `float32` on RV32IM requires sign-magnitude-to-ordered-int conversion + L1 load + branch (~8–10 cycles/element), *plus* `PACR` to L1 and an L1 drain fence (~50–60 cycles) whenever the data starts in `Dst`:

- **64-element argmax tail (`next_token`, already in `Dst`):**
  - **SFPU:** 2 32-lane vectors → `fold_rows(4)` + `fold_cols` (~30 cycles) + index tie-break (~65 cycles) + cast + `PACR` ≈ **~120–150 cycles (~0.10 µs)**.
  - **RV32IM:** `PACR` `top`+`at` + drain (~60 cycles) + `64 × 9` cycles ≈ **~600–650 cycles (~0.45 µs)** — **4–5× slower than SFPU**.
- **128-element top-8 routing (`route_topk8`):**
  - **SFPU:** 8 picks × ~220 cycles ≈ **~1.3–1.5 µs**.
  - **RV32IM (single-pass 8-element heap):** ~128 × 12 cycles + pack ≈ **~1.1–1.2 µs** (~0.3 µs delta on a ~1,000 µs decode step).
- **Tiny ≤8-element tail already in L1:** RV32 saves at most ~30–50 ns.

Keeping all data computation on Tensix (`FPU`/`SFPU`) and restricting RV32 strictly to `Sym` control/indexing + `scalar(sram_slot)` reads costs effectively zero performance while keeping 100% of data semantics inside the small, finite Tensix ISA for Lean formalization.

---

## 6. Concrete Examples

### RMSNorm Forward (`rmsnorm_fwd`: typed `Row` broadcast, auto `ZEROACC`/SFPU, zero `D`/`A`/`B`/`to=`)
```python
@kernel(cores=WORKERS)
def rmsnorm_fwd(
    x:     Tile[bf16, "mt", "g", 4],
    gamma: Row[f32, "g", 4],
    *, eps: float, save_transpose=False,
):
  mt, g, _ = x.tiles
  y, scales = output(x.spec), output(Tile[f32, mt])
  if save_transpose: saved = output(x.spec)
  gw = load(gamma)
  for m in shard(mt):
    act = load(x[m])
    acc = full(Tile[f32, 4], 0.)
    for j in loop(g):
      acc += act[j] * act[j]
    rstd = rsqrt(acc.sum((0, -1)) / (g * 64) + eps)
    scales[m] = rstd
    for j in loop(g):
      tile = pack(act[j] * rstd * gw[j], dtype=bf16)
      y[m, j] = tile
      if save_transpose: saved[m, j] = tile.T
  return (y, scales, saved) if save_transpose else (y, scales)
```

### RoPE (`rope_apply`: symbolic dim unification, zero `.tiled(...)` or dim kwargs)
```python
@kernel(cores=WORKERS)
def rope_apply(
    x:   Tile[bf16, "bs", "st", "h", 2, "half"],
    cos: Tile[f32,  "st", "half"],
    sin: Tile[f32,  "st", "half"],
    *, inverse=False,
):
  y = output(x.spec)
  for b, s, h in shard(*x.tiles[:3]):
    a, z = load(x[b, s, h, 0]), load(x[b, s, h, 1])
    c, sn = load(cos[s]), load(sin[s])
    if inverse: sn = -sn
    y[b, s, h, 0] = a * c - z * sn
    y[b, s, h, 1] = z * c + a * sn
  return y
```

### Fused MoE Gate/Up (`moe_up`: `SRAM[...]` params, `lhs @ rhs`, auto SrcB reuse, `bfp4`, `Gather` + `all_cores`)
```python
@kernel(cores=CORES)
def moe_up(
    hn:  SRAM[Row[bf16, 144]],
    W:   Tile[bfp4, "E", 2, 18, 12, 12, 4],
    ids: SRAM[Row[i32]],
    wts: SRAM[Row[f32]],
    act: SRAM[Row[bf16, 144, 4]],
    *, gate_cap=4., up_cap=25.,
):
  base, cnt = partition(144, skew=ROW_144)
  out = sram(Row[bf16, 2, 4])
  for step in loop(cnt):
    e, nb = (base + step) // 18, (base + step) % 18
    expert = scalar(ids[0, e]).clamp(0, W.tiles[0] - 1)
    g, u = full(Row[f32, 4], 0.), full(Row[f32, 4], 0.)
    for o in loop(12):
      wg, wu = load(W[expert, 0, nb, o], stages=4), load(W[expert, 1, nb, o], stages=4)
      for i in loop(12):
        xi = hn[o * 12 + i]
        g += mm(xi, wg[i].T, phases=3)
        u += mm(xi, wu[i].T, phases=3)   # compiler reuses xi in SrcB automatically
    up = reg(tanh(u / up_cap) * wts[0, e])
    out[step] = tanh(g / gate_cap) * up * sigmoid(g) * (gate_cap * up_cap)
  copy(out[0], act[base], route=Gather(coord(0, 0)))
  copy(out[1], act[base + 1], route=Gather(coord(0, 0)), where=cnt == 2)
  copy(act, act, route=all_cores())
```

### 2D Multicast GEMM (`gemm_2d`: explicit NoC0/NoC1 multicast, `A @ B` order, `l1_acc`)
```python
@kernel(cores=(13, 10))
def gemm_2d(
    A: Tile[bf16, "mb", 4, "kt"],
    B: Tile[bf16, "nb", "kt", 4],
    *, rm=4, rn=4, slab=8, phases=3,
):
  mb, _, kt = A.tiles
  nb = B.tiles[0]
  C = output(Tile[bf16, mb, nb, 4, 4])
  for m, n, row, col in grid_2d(mb, nb, step=(rm, rn)):
    buf = sram(Tile[bf16, rm, rn, 4, 4])
    for k0 in loop(0, kt, slab):
      lb = load(B[n:n+rn, k0:k0+slab], route=col, stages=2)
      for r in loop(rm):
        la = load(A[m+r, :, k0:k0+slab], route=row, stages=4)
        for j in loop(rn):
          acc = full(Tile[f32, 4, 4], 0., at=0, stages=2)   # lowers to 1-cycle ZEROACC
          for k in loop(slab):
            acc += mm(la[:, k], lb[j, k], phases=phases)
          pack(acc, buf[r, j], add=k0 > 0)
    C[m:m+rm, n:n+rn] = buf
  return C
```

### Online Softmax Attention (`attn_fwd`: `Q @ K.T`, `P @ V`, `tile_idx`, `where`, `Reg` in-place carries)
```python
@kernel(cores=WORKERS)
def attn_fwd(
    q: Tile[bf16, "bs", "st", "hq", "hdt"],
    k: Tile[bf16, "bs", "st", "hkv", "hdt"],
    v: Tile[bf16, "bs", "st", "hkv", "hdt"],
):
  bs, st, hq, hdt = q.tiles
  grp = hq // k.tiles[2]
  out, lse = output(q.spec), output(Tile[f32, bs, hq, st])
  row, col = tile_idx()
  for b, h, qt in shard(bs, hq, st):
    hk, query = h // grp, load(q[b, qt, h])
    o, m, total = full(Tile[f32, hdt], 0.), full(Tile[f32], -1e30), full(Tile[f32], 0.)
    for kt in loop(qt + 1):
      key, val = load(k[b, kt, hk]), load(v[b, kt, hk])
      mask = (col > row) & (qt == kt)
      dot = full(Tile[f32], 0.)
      for i in range(hdt): dot += mm(query[i], key[i].T)
      s = reg(where(mask, -1e30, dot / math.sqrt(hdt * 16)))
      m_new = reg(maximum(m, s.max(-1)))
      alpha = reg(exp(m - m_new))
      p = reg(where(mask, 0., exp(s - m_new)))
      total[...] = total * alpha + p.sum(-1)
      o *= alpha
      m[...] = m_new
      o += mm(pack(p, dtype=bf16), val)
    out[b, qt, h] = o / total
    lse[b, h, qt] = m + log(total)
  return out, lse
```

### Final Vocab Argmax (`next_token`: partial-height `rows=4` face, pure SFPU, zero RV32 data compute)
```python
@kernel(cores=1)
def next_token(
    best_v: Tile[f32, CORES, 1, rows=4],
    best_i: Tile[i32, CORES, 1, rows=4],
    tokens: Row[i32, "ctx"],
    out:    Row[i32, 1],
    pos:    int,
):
  tops, ats = load(best_v), load(best_i)
  top, at = full(Tile[f32, 1, rows=4], -1e30), full(Tile[i32, 1, rows=4], 0)
  for i in loop(CORES):
    v, av = reg(tops[i]), reg(ats[i])
    at[...] = where(top < v, av, at)
    top[...] = maximum(top, v)
  best = where(top < top.max(), -1e30, -((at << 6) + lane()).cast(f32)).max()
  tok = pack((-best).cast(i32)).reshape(Row[i32, 4])[0]
  tokens[pos.clamp(0, tokens.tiles[0] - 2) + 1] = tok
  out[0] = tok
```

---

## 7. Blackhole silicon constraints

| Subsystem | Lowering and limits |
|---|---|
| NoC | `FW_STREAM` handles 1D, pitched and multidimensional transfers. `Send`, `Gather`, `LINK` and `barrier(group)` use explicit routes. `Atomic("add")` adds one signed or unsigned 32-bit L1 integer to a local L1 word via acknowledged NoC increment. |
| Unpack and banks | `RowMajor` selects tileization. Load `SrcB` before `b.T` in the same block; the compiler places the single 16×16 face in rows 16–31. `src_a(b)` uses `MOVB2A`. BFP input to `Dst` routes through `SrcA` or `SrcB`. |
| FPU | `reg(b, row=, bcast=)` uses `MOVB2D`. Source moves preserve exponent width. `mm(lhs, rhs)` maps `lhs → SrcB`, `rhs → SrcA` and uses `GAPOOL` for four output rows and `MVMUL` otherwise. `gmpool` exposes only the row containing maxima. |
| SFPU | `stoch_round` converts `f32` to `bf16` or `f16`. SFPU issue may run on `MATH` or `on(PACK)` with ordered handoffs. |
| Pack | A `bfp8` face occupies 17×16 bytes and `bfp4` occupies 9×16 bytes, including exponents. Both require a full 16×16 input face. `mask=(rows, cols)` uses extents in `1..16`. |
| Scheduling | Bank releases follow last use; consecutive identical `SrcB` operands reuse the live bank. Dst hazards include physical rows, valid bits and write ports. Semaphore assignment checks the 4-bit limit. |

**Deliberately excluded (`UnsupportedFunctionality` or ignored on Blackhole silicon):** `ATINCGET` (use the NoC route for atomic add), `DOTPV` (strict subset of `MVMUL`), `XMOV` (unused), `SHIFTXA` / `SHIFTXB` (`UnsupportedFunctionality`), Packer `Downsampling`, `SETDVALID` (replaced by `UNPACR_NOP`), Wormhole `GMPOOL` `ArgMax` (ignored on Blackhole), `FP16A_FORCE_Enable`, `RISCV_DEBUG_REG_DBG_FEATURE_DISABLE[11]`, and opaque `RawRV32` data compute.

---

## 8. Static Safety & Lean 4 Formalization

Every kernel must pass static safety checks before touching silicon. Formalization separates four orthogonal obligations over the same SSA graph (with RV32 restricted to pure integer `Sym` control/indexing):

1. **Resource & Concurrency Safety (No FP Semantics Required):**
   - **SrcA/B bank ownership:** Compositional transition check across arbitrary finite loops (`lean/Blackhole/Verify/Banks.lean`, already proven).
   - **Sync correct by construction:** The written program order is itself a valid non-blocking schedule of the 5 RISCs, and every inter-RISC edge is SPSC. Local Lean theorem: *if every edge points forward in program order or carries initial credit (`stages ≥ 1`), every schedule terminates deadlock-free for all trip counts* (replaces bounded scenario simulation as the soundness basis). Checked separately: 4-bit semaphore overflow (`≤ 15`), exit balance, group-uniform multicast, and symmetric `Send`/`Gather`/`LINK`.
   - **Dst physical semantics:** 1,024-bit `adj16`/`adj32`/`adj32_noswizzle` row mapping, 3-state `uninitialized | zeroacc | live(dtype)`, automatic `ZEROACC` soundness (`check_dst`), valid-bit seeding, cross-client write-port/ZEROACC exclusion.
   - **Memory, layout & output safety:** Reject reads of uninitialized SRAM (version 0 of non-persistent scratch, core-only writes, 0-trip writes); enforce element-count preservation on `reshape`, equal copy sizes & matching `layout`, proven bounds under active predicates, and unique/complete output coverage across cores.
   - **Padding safety:** Check SFPU expressions against active `fill` (`0.0` / `-∞`) on odd `pad` faces.
2. **Mathematical Equivalence:** Target-independent tensor spec (`y[j] = Σ_i W[j,i] x[i]`) vs `CommandGraph[Kernel]` (reusing `GemvCheck.lean`/`Graph.lean`).
3. **Numerical Contracts:** Fidelity phases, weight codec identity, accumulator precision, SFPU approximation bounds (`Reciprocal.lean`, `Normalization.lean`), router/argmax decision margins.
4. **Translation Validation (Lowering):** Independent decoding and validation of lowered binaries — `MOP`/`REPLAY`, config state, semaphore streams, and `sfpmacro` raw `tt.SFP*` words against `spec=`.

---

## 9. Implementation Plan

Build incrementally on the existing `tinybh/kernel/` and `lean/` foundation — no rewrite from scratch:

- **Phase 0 — Safety Holes, Effect Table, Per-Core L1 Floor, Overlap & Firmware Cleanup (Done)**
  1. Unify all IR op metadata (reads, writes, bank transitions, Dst states, engine, precision) into one authoritative table in `tinybh/kernel/ir.py`.
  2. Close safety holes: reject uninitialized L1 reads (version 0 of non-persistent scratch, 0-trip/core-only writes), enforce `reshape` element-count & bounds checks, enforce group-uniform multicast & symmetric `Send` checks, restrict `sfpmacro` to pure `tt.SFP*` compute ops, and reject overlapping or incomplete output stores.
  3. Upgrade `place_l1` to per-core `l1_limit[core_id]` and `@jit` `CommandGraph` whole-graph L1 liveness/expiration; auto-clamp `stages=None` to `min(8, trips)`.
  4. Replace the 1-bit per-unit busy mask in `tinybh/kernel/tensix.py` with physical Dst row-mask `STALLWAIT` tracking, lift the mixed-depth SFPU operand restriction in `emit.py`, and finish absorbing `FW_DMA`/`FW_DMA2D` into `FW_STREAM`.

- **Phase 1 — Correct-by-Construction Sync & Dst Proofs in Lean**
  1. Add `lean/Blackhole/Verify/Sync.lean` proving the local SPSC edge progress theorem and export edges from `sync.py` (keeping separate overflow and cross-core checks).
  2. Add `lean/Blackhole/Verify/Dst.lean` formalizing physical row swizzling, `DstRowValid`, width reinterpretation, and cross-client write hazards.

- **Phase 2 — Typed `layout`, Axes, and 100% Usable Hardware Coverage (Done)**
  1. Add `layout: TILED | ROW_MAJOR` to `Tensor`/`Buf`/`SRAM` (auto-driving hardware `tileize` on unpack and `untileize` on pack, rejecting mismatched transfer layouts).
  2. Add `gmpool` (`GMPOOL`), `mm(..., bcast=)` (`BroadcastSrcBRow`), `GAPOOL` (4-row Dst), direct `MOVB2D`, in-bank `SrcA`/`SrcB` ops (`TRNSPSRCB` on 16×16 face at `SrcB[16:32]`, `MOVB2A`), `.stoch_round(dtype)` (`SFPSTOCHRND`), full 2D packer edge masking (`mask=(rows, cols), fill=0.0|-inf`) + `relu` threshold/mode + `bfp8`/`bfp4` pack, `barrier(group)`, and `Atomic` NoC route.
  3. Introduce `partition(extent, skew=)` and `grid_2d(...)` to drive core splitting, automatic output-coverage proofs, inferred tail masks, and SFPU padding validation.

- **Phase 3 — GPU-Ergonomic Single-Way Frontend (`dsl.py` + `plan.py` auto-`ZEROACC`)**
  1. **Typed parameter `Spec`s & signature unification:** Add `Tile`, `Row`, `RowMajor`, `SRAM` specs (`x.tiles` vs physical `x.shape`) and `inspect.signature` unification/auto-reshaping in `KernelDef.trace` (zero AST), plus `kernel.compile(dim=...)` offline binding.
  2. **Unified `full(spec, value)` lowering in `plan.py`:** Replace `empty()` + `D(0., ...)` with `full(spec, value)` (and `r[...] = 0`); update `check_dst` to emit `ZeroDst` (`ZEROACC`) whenever no SFPU read can observe an unmaterialized row (for `0`, or `-inf` under `gmpool`), dead-eliminate overwritten rows, and materialize via `Sfpu(LConst(value))` otherwise.
  3. **SSA-backed `Reg` handles & one-way frontend:** Implement `Reg` (`+=`, `-=`, `*=`, `/=`, `[...] =`, sub-slice `+=`, immutable `LRef` stamp snapshots), lazy `_Matmul` (`lhs @ rhs` → `SrcB × SrcA`) / `_Gmpool` / `_Fpu` (`lhs - rhs` → `SrcA - SrcB`), `TileView.__setitem__` plain stores, `load(...)` vs routed/predicated-only `copy(...)`, fresh/option-only `pack(...)`, automatic L1→Dst / `Row` broadcast promotion, consecutive `SrcB` reuse peephole, `where`/`maximum`/`minimum`/`log`/`a / b`/`tile_idx()`, `==`/`!=` on `LaneExpr` and user-facing `Index` wrapper (keeping compiler-internal `Sym` hashable/structural-equality safe), and static rejection of duplicate spellings.
  4. Migrate `examples/inkling.py`, `examples/inkling_prefill.py`, `examples/d4drc.py`, and `examples/train_llama3.py`; verify offline compiles, `tests/test_schedule.py`, `lean/check.py`, and live Blackhole silicon goldens.

- **Phase 4 — End-to-End Kernel Proofs & Translation Validation**
  1. Complete the end-to-end Lean proof for Inkling QKV (coverage, indexing, exact K-reduction, 3-phase numerical contract), then extend to `moe_up` (indirect indexing, BFP4/8, gather/mcast, fast SFPU).
  2. Add an independent Tensix instruction decoder for verifying `sfpmacro` `spec=` claims and translation-validating lowered `MOP`/`REPLAY`/sync binaries.
