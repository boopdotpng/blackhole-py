# Blackhole Kernel DSL Specification & Plan

A minimal, typed SSA compute-schedule language for Tenstorrent Blackhole. Kernels take tensors and return (or update) tensors. Every kernel traces directly to an immutable, typed SSA graph whose structure *is* the hardware schedule — zero `tinygrad`/`UOp` dependency, zero Python AST rewriting, and one canonical spelling per hardware effect.

---

## 1. Design Rules & Hardware Separation

- **One canonical way:** Pure function-call syntax for tier transitions, one spelling per hardware effect, no duplicate method aliases, no `r[:]` mutation hacks, no `tiles(...)`/`fp()`/`LRef()` wrappers, no `depth=0` magic, no manual CB declarations for staging pipes, no `when()` context manager.
- **Control-only RISC-V (no data compute on Baby RISC-V):** The five RV32IM cores (`BRISC`, `NCRISC`, `TRISC0..2`) have no hardware FPU and exist strictly to run control flow (`loop`), integer address/coordinate arithmetic (`Sym`), NoC transfers (`FW_STREAM`), and Tensix instruction dispatch. All numeric computation — including final argmax and top-k routing — runs on the Tensix coprocessor (`FPU`/`SFPU`). The only data crossing from L1 into RV32 is read-only integer indirection via `scalar(l1_slot)` (e.g., `tokens[pos]`, `W[ids[e]]`). Because RV32 never computes or writes tensor data, Lean formalization never needs RV32 data semantics or opaque `RawRV32` blocks.
- **Explicit hardware schedule:** Launch grid sits on `@kernel(cores=...)` with implicit `core.id`/`core.x`/`core.y`. The author chooses axes (`core`/`time`/`tile`), DRAM fetch/store granularity and ring `d=` overrides, `64×16` `SrcA`/`SrcB` contents and reuse, `Dst` placement (`at=`, `d=1|2`), width/read format, FPU/SFPU overlap (`MATH` or `on(PACK)`), fidelity phases (`p=`), SFPU expressions/`sfpmacro`, and pack format/layout/mask/relu/accumulate.
- **100% automatic mechanicals:** The compiler owns L1 staging-ring inference and auto-cranking (default up to `d=8` inside loops, auto-clamped to `min(8, trips)` so `d=1` outside loops never needs to be written), layout-driven `tileize`/`untileize`, `SrcA`/`SrcB` double-bank ping-pong and `release` masks (inferred from SSA liveness), `Dst` auto-placement and auto double-buffering (`d=2` when live footprint fits one 512-row half), 5-RISC synchronization and 8-semaphore coalescing, config diffs, per-physical-row `STALLWAIT`, `MOP`/`REPLAY`, concurrent `UNPACK0`+`UNPACK1`, `Unpackers[0].WroteDst` erratum, `DstRowValid` narrow-bit seeding and write-port race avoidance, and unified `FW_STREAM` DMA lowering.
- **Single authoritative effect table:** Every IR op has one definition of its tier types, resource reads/writes, valid states, engine, and precision — driving all compiler analyses (`resolve`, `place`, `sync`, `emit`), `VIZ`, and Lean export.

---

## 1a. L1 Allocation, Persistence, Expiration & Per-Core Floor

- **Within a kernel (`place_l1`):** Scratch L1 grows upward from `DATA_BASE` (`0x6000`, fixed for every kernel). Allocation is core-mask-aware (disjoint cores reuse the same L1 addresses), lifetime-aware (non-overlapping happens-before spans reuse L1), and auto-cranks `d=None` staging rings up to `min(8, trips)`, shrinking to fit budget.
- **Across kernels (`@jit` / `CommandGraph` + persistent L1):** Every `@jit` step captures the full graph of kernel launches and tensor versions. Persistent L1 tensors grow downward from `L1_END` (`0x180000`) with two lifetimes and **no manual `free()` inside graphs**:
  1. **Graph-scoped L1 intermediates:** Returned by kernel A and consumed by kernels B..K in a `@jit` `CommandGraph`. Whole-graph SSA def-use liveness automatically expires the buffer after its last consumer launch and reuses its top-down L1 interval for subsequent launches.
  2. **Long-lived resident state/weights:** `Tensor.l1(shape, dtype, cores=mask)` stays pinned across steps until explicitly dropped (`del` / `t.free()` or `with l1_scope():`).
- **Per-core L1 floor (`l1_limit[core_id]`):** Every persistent L1 tensor carries its 138-bit `core_mask` (inferred from its producer kernel's active cores, or explicit `cores=`). Instead of one global `l1_floor`, `place_l1` enforces `p.at + p.size <= min(l1_limit[c] for c in p.core_mask)`. Cores that do not hold a persistent tensor automatically get that L1 region back as free scratch. Top-down allocation with `core_mask` interference keeps remote `mcast`/`Send`/`Gather` targets at identical L1 addresses across all participating cores.

- **Worker code placement.** The compiler and host enforce `max(scratch[:active]) + round_up(len(image), 64) <= min(l1_limit[:active])`. Each limit accounts for persistent storage and live graph temporaries. If the measured image needs more room, the compiler retries scratch placement with the common ceiling minus the aligned image size. The CP caches code downward in the free interval. It preloads around a running image when both fit and waits before overwriting it otherwise. Graph replay rejects a lower persistent allocation that would invalidate the compiled placement.
- **Code size diagnostics.** Twelve consecutive repetitions of an operation sequence of length 1–8 in one block trigger a warning. Images over 32 KiB report per-RISC byte counts. Both warnings are advisory. Use `loop` to keep repeated operations in the emitted loop body.

## 1b. NoC Multicast, Barriers & Group Uniformity

BRISC handles ordinary reads and NoC0 multicast. NCRISC handles ordinary writes and NoC1 multicast. Each RISC owns the read, credit and multicast initiators on its network. The firmware tracks NoC1 read and write completion separately.

`FW_STREAM` uses mixed-radix counters for affine loop nests and flattened jobs with compatible division and remainder periods. A worker may start partway through a period. The initial byte offset includes the shard origin and the initial counter phase controls the first carry. Incompatible periods or indirect addresses fall back to a shorter stream or a single transfer.

- **All-worker multicast (`all_cores()`):** Single-operation broadcast to all active workers of a launch (`1..138` / `1..120`), usable for both DRAM → L1 and L1 → L1.
- **One-time vs streaming multicast:**
  - *One-time DRAM → all cores / rect:* `w = copy(gamma, route=all_cores())` (`FW_SHARE` for one contiguous transfer to a fresh slot, `FW_STREAM` for pitched reads).
  - *One-time L1 → all cores / rect:* `copy(buf, buf, route=all_cores())` (`FW_BCAST`).
  - *Streaming 2D-multicast GEMM:* `la = copy(A[...], route=row_g, d=4)` on NoC0 and `lb = copy(B[...], route=col_g, d=2)` on NoC1 (`FW_STREAM` with staggered leaders). Each peer returns an atomic credit to the leader for slot `(first + i) % d` after consuming it. The leader checks all peers for that slot before reuse and retires the final partial wave before exit.
- **Barriers:** Inter-kernel barriers are automatic in `CP`. Within a kernel, every `copy(..., route=...)` carries its own completion flag; an optional `barrier(group)` (0-byte `Gather` to leader + 0-byte `fw_bcast` flag back) handles in-place persistent L1 phase reuse.
- **Uneven work & weird matmul shapes (static group-uniformity law):** Inside a single streaming multicast `copy(..., route=g)`, every member core must execute the same number of steps (otherwise the leader blocks waiting for an exited peer's credits). Uneven shapes use two deadlock-free patterns:
  1. *Tail-wave rectangle shrinking:* narrow `rect(...)` to active rows/cols inside `with on(active):` on the tail wave (automated by `grid_2d(...)`) so idle cores skip work cleanly.
  2. *Broadcast outside uneven loops:* `copy(..., route=all_cores())` once before an uneven per-core `for step in loop(cnt):` loop of independent `FW_STREAM` reads, followed by `Gather` + `all_cores()`.
- **Static group check in `verify.py`.** For every `Group` multicast: (1) `leader(g) ∈ members(g)`, (2) enclosing `loop` bounds and `on(mask)` predicates are uniform across `members(g)`, and (3) concurrent groups never target overlapping L1 ranges on a shared core.

## 1c. Hang and corruption prevention

These are required invariants for DSL programs. Static checks, firmware and the local proofs in §8 cover different parts of them. Proving that every emitted binary preserves every invariant remains open.

| Hang / Corruption Class | Hardware Failure Mode | Static DSL / Compiler / Firmware Guarantee |
|---|---|---|
| **5-RISC sync & semaphores** | Circular wait across RISCs; 4-bit hardware semaphore overflow (`> 15` wraps to `0`); unbalanced 0-trip `loop` | Correct-by-construction SPSC edges (forward or credit `d ≥ 1`, Lean `Sync.lean`); static check proves every semaphore stays `≤ 15` and returns to `init` at exit for all trip counts |
| **SrcA / SrcB Wait Gate** | FPU reads empty bank; Unpack writes occupied bank; bank left live across `loop`; `Unpackers[0].WroteDst` erratum | `A`/`B` are affine SSA values (`≤ 1` live/bank); `release` inferred from liveness; loops preserve entry bank occupancy (Lean `Banks.lean`); compiler auto-emits `UNPACR_NOP` clear-and-give and post-loop `CLEARDVALID` |
| **Multicast (`Group` / `all_cores`)** | Peer exits streaming multicast early (leader hangs waiting for credits); leader outside group; 1-tile self-only broadcast hang | Static check enforces `leader(g) ∈ members(g)` and group-uniform enclosing `loop`/`on(mask)` across all `c ∈ members(g)`; firmware lowers 1-tile groups to unicast automatically |
| **Peer `Send` / `Gather` / `LINK`** | Unmatched `Send` or wrong coord; `Gather` arrival count mismatch or inactive receiver; unequal `LINK` rounds | Static grid check verifies symmetric `Send` pairs (matching sizes & visit counts); `Gather` derives exact arrival counts from active senders, rejects inactive receivers, and reserves L1 from kernel entry; `LINK` checks uniform round counts & sizes |
| **NoC silicon errata & coords** | Addressing clock-gated/invalid tile stalls NIU permanently; `NOC_CMD_WR_INLINE` to L1 locks NIU; `NOC_CMD_PATH_RESERVE` flit loss; `CMD_BUF_OVFL` drops requests | `coord(x, y)` bounds-checks live worker tiles; firmware never uses `NOC_CMD_WR_INLINE` to L1, `NOC_CMD_PATH_RESERVE`, or `NOC_CMD_L1_ACC_AT_EN`, and gates every push on `CMD_BUF_AVAIL` |
| **Memory, layout & L1 bounds** | Out-of-bounds DMA or L1 overlap clobbers `KERNEL_CTRL`, cached code, CP, or DMA; scrambled `ROW_MAJOR` vs `TILED` reads; out-of-range indirect index `W[ids[e]]` | `reshape` preserves element count; `copy` is strictly byte-preserving (matching `dtype`, `layout`, and byte size) with proven static bounds under active predicates; indirect indexing requires a `value_range=(lo, hi)` contract (verified at host/graph boundary or from producer) or explicit `.clamp()`/`%`; `place_l1` stays strictly within `[DATA_BASE, l1_limit[cid])` |
| **Dst hazards & `ZEROACC`** | SFPU reads `empty` (`ZEROACC`) rows; same-cycle `ZEROACC`/write-port race corrupts `DstRowValid`; missing `STALLWAIT` | 1,024-bit physical row tracking (`uninitialized \| empty \| live(dtype)`); SFPU rejects `empty`/`uninitialized`; compiler auto-inserts cross-client write-port/`ZEROACC` sync, per-row `STALLWAIT`, and narrow valid-bit seeding |
| **Control flow & `sfpmacro`** | Negative `loop` wraps unsigned; Python `bool` in `on()`/`where=`; unsynchronized L1-dependent loop bounds; raw sync op in `sfpmacro` | `loop(lo, hi, step)` clamps `hi < lo` to 0 trips; `on(mask)` requires pure core-coord `Sym`; `where=` rejects Python `bool`; unsynchronized L1-dependent control is rejected; `sfpmacro` allows only pure `tt.SFP*` compute ops (never `SEMWAIT`/`STALLWAIT`/`SETRWC`/`CLEARDVALID`) |
| **Uninitialized reads & outputs** | Reading unwritten L1 scratch (ver 0, core-only, 0-trip); overlapping or incomplete output stores | Static SSA liveness rejects version-0 non-persistent L1 reads and verifies unique, complete output coverage across cores |

---

## 2. Architecture: 4 Physical Tiers, Typed Layout, Axes, and Value SSA

```text
Tensor (DRAM or persistent L1; logical_shape + padded storage + layout: TILED|ROW_MAJOR + alloc id)
  │  copy (BRISC / NCRISC / ERISC — DMA, mcast, Send, Gather, LINK, Atomic; auto L1 ring, preserves layout)
  ▼
L1 value (inferred staging ring d=1..8, layout: TILED|ROW_MAJOR, or explicit l1() scratch/halo/receive)
  │  A / B / D / pack (TRISC0 auto-tileize if ROW_MAJOR, TRISC1 MOV, TRISC2 auto-untileize if ROW_MAJOR)
  ▼
SrcA, SrcB (2 banks × 64×16 each, always tiled; affine SSA values — ≤1 live per bank, auto release)
  │  mm / gmpool / elw / D (TRISC1 FPU)
  ▼
Dst value (1024×16 swizzled rows = 2×512 halves = 32 f32 / 64 bf16 tiles; d=1|2, at=)
  │  D(LaneExpr) / .sum() / .max() / sfpmacro (TRISC1 MATH or on(PACK) TRISC2)
  ▼
pack (TILED | ROW_MAJOR) -> copy -> output Tensor
```

### Typed Layout (`TILED` vs `ROW_MAJOR`)
Every `Tensor` and `L1` value carries `layout ∈ {TILED, ROW_MAJOR}` (default `TILED`):
- **Row-major inputs (embeddings, MoE token tables):** Declare the `Tensor` with `layout=ROW_MAJOR`. `copy(embed[tok])` automatically tags the inferred L1 ring `ROW_MAJOR`. When unpacked via `A(x)`, `B(x)`, or `D(x)`, the compiler sees `x.layout is ROW_MAJOR` and automatically configures hardware `tileize_mode` + `tileize_row_pitch` (no manual `tileize=True` flag; degenerate 1-row vectors skip tileize automatically).
- **Row-major outputs:** `pack(d, to?, layout=ROW_MAJOR)` (or packing into an existing `ROW_MAJOR` L1 target) automatically emits hardware `untileize` and types the L1 result `ROW_MAJOR` (no manual `untileize=True` flag).
- **Static safety:** `copy` requires matching `layout` between source and destination, so a `ROW_MAJOR` buffer can never be silently misread as `TILED` (or vice versa), and the IR retains the physical strides for validation.

### Unified SPSC Queue Model
`SrcA`/`SrcB` banks (`d=2`), `Dst` halves (`d=1|2`), and `L1` staging rings (`d=1..8`) are all single-producer single-consumer (SPSC) queues. `d` affects only throughput and memory footprint, never numerical results.

### Axes (`axis`) & 2D Wave Helper (`grid_2d`)
Every iteration dimension has a typed role:
- `core` — spatial partition across the worker grid (optionally with row-bandwidth skew like `ROW_144`, `ROW_269`, `ROW_271`, `ROW_288`).
- `time` — sequential loop (`for i in loop(start, stop, step):`).
- `tile` — within-tile logical extent `≤ 16` for odd-shaped tensors.

`grid_2d(mb, nb, step=(rm, rn))` is a small plain-Python generator built on `axis` + `loop` + `on` + `rect` that yields `(m, n, row_g, col_g)` with automatic tail-wave rectangle shrinking and static output coverage.

### Control Flow, Block-Local Scope & Real Value SSA (No `when()`, No `phi()`)
There is **1 dynamic control form** (`loop`) and **1 static scoping form** (`on`):
- **`loop(stop)` / `loop(start, stop[, step])`** (same signature as Python's `range`, supporting clamped dynamic bounds like `loop((1 - oh).max(0), (H + 1 - oh).min(3))`, and 0-or-1 trip dynamic guards if passed a 0/1 `Sym`):
  - **Two-pass tracing + explicit `to=` for carried places:**
    - Values created *without* `to=` inside a `loop` are **block-local** (attempting to read them outside the loop is an immediate static error).
    - Loop-carried updates target an existing outer place via `to=` (`o = D(o * a + v * b, to=o)`, `elw(..., to=d)`) or an op whose target is already explicit (`g = mm(g, a, b)`, `gmpool`, `sfpmacro`, `pack(d, out[step])`, `copy(v, y[job])`).
    - Pass 1 discovers carried places; Pass 2 re-traces with loop-param versions, binds `exit_alias` on loop exit, and rejects any stale handle (`g_old = g; g = mm(g, a, b); pack(g_old)` or forgetting `g = ...` on the LHS).
- **`with on(mask | PACK):`**
  - `with on(PACK):` routes SFPU issue to `TRISC2` (`PACK`) overlapped with `TRISC1` (`MATH`).
  - `with on(core_mask):` (e.g. `with on(core.id < 128):`, `with on(core.id.eq(0)):`) restricts a stage to a static subset of launched cores. `core_mask` depends strictly on `core.id`/`core.x`/`core.y`, and **`Dst`/`SrcA`/`SrcB` cannot enter or escape** (roles communicate strictly through L1/DRAM). This eliminates conditional `Dst` rebinding and `phi()` completely.
- **Single-op predication & branchless math:**
  - Single guarded transfers/packs use `where=cond` (`copy(hn_l1, hn, where=core.id.eq(0))`, `Gather(coord(0, 0), where=has2)`).
  - Conditional `Dst` arithmetic uses branchless `.where(t, f)` in `LaneExpr`.
- **Outputs:** Pure kernels allocate `out = output(shape, dtype, layout=TILED)` and `return out` (write-once by construction); only genuine in-place state (KV caches, persistent L1 state, optimizer slots) is mutated via input parameters.

### `Dst` 3-State Physical Model
Every physical row (indexed by `adj16` / `adj32` / `adj32_noswizzle` over 1,024 physical 16-bit rows) has state:
- `uninitialized` — never written (cannot be read).
- `empty` — marked by `ZEROACC` (`DstRowValid = false`); FPU folds read the op's identity element (`0` for `mm`/`elw`/`gapool`, `-∞` for `gmpool`); SFPU reads are statically rejected (`UndefinedBehavior` on silicon).
- `live(dtype)` — materialized `16b` (`BF16`/`FP16`/`INT8`/`INT16`) or `32b` (`FP32`/`INT32`).

Data rows, valid bits and the 32 shared write ports have separate hazard masks. Width reinterpretation uses `d.read(dtype)` on an aligned backing allocation (4 aligned FP32 faces cover 8 BF16 faces). The compiler automatically seeds narrow valid bits before wide writes when narrow reads follow, and derives all `STALLWAIT` and hazard checks from the exact 1,024-bit physical row mask.

### Odd Shapes & Padding Safety
`Tensor` carries both `logical_shape` and padded tiled storage (`16`-wide physical rows). Odd tails are masked on output by `pack(..., mask=(rows, cols), fill=0.0 | -inf)` — inferred from `tile` axes and the downstream fold identity (`0` for sum/GEMM, `-∞` for max/softmax) — or mid-kernel via SFPU `where(lane() < valid, ...)`. The compiler evaluates SFPU expressions on the active pad value to reject silent padding bugs (e.g., `0.0`-padded tile → `exp` → `sum` adding `1.0` per padded lane).

---

## 3. Authoring Surface (Surface B)

**Decorator, grid & control:** `@kernel(cores=...)`, `core.id` / `core.x` / `core.y`, `axis(extent, role, skew=)`, `shard(*dims, skew=)`, `grid_2d(mb, nb, step=)`, `loop(stop)` / `loop(lo, hi[, step])`, `with on(core_mask | PACK):`, `barrier(group)`.

**Storage & views:** `output(shape, dtype, layout=TILED)`, `l1(shape, dtype, d=, at=, layout=TILED)` (scratch/halo/receive only), `scalar(l1_val)`, `d.read(dtype)`, `d.sum(axis=, to=)` / `d.max(axis=, to=)`.

**10 Hardware Effects:**

| # | Primitive | Hardware Unit / ISA | Reads | Defines / Notes |
|---|---|---|---|---|
| 1 | `copy(src, to?, route?, d=, where=)` | BRISC / NCRISC / ERISC (`FW_STREAM`) | DRAM or L1 | Strictly byte-preserving L1/DRAM transfer (matching `dtype`, `layout`, and size — never converts formats). Omitting `to` infers staging ring (auto `d ≤ min(8, trips)`, inherits `layout`). Routes: `None`, `rect`/`all_cores` mcast, `Send(to, frm)`, `Gather(to, where=)` (arrival count inferred), `LINK`, `Atomic(op)` |
| 2 | `A(x, T=)`<br>`B(x, T=)` | TRISC0 `UNPACK0`/`UNPACK1` (concurrent, auto-`tileize` if `ROW_MAJOR`) or TRISC1 `MOVD2A`/`MOVD2B`/`MOVB2A` | L1, Dst, or SrcB (for `A`) | Affine `SrcA` / `SrcB` value (`1..4` faces, `rows ∈ {1, 2, 4, 8, 16}`, `cols == 16`). Pure in-bank transform: `b.T()` (`TRNSPSRCB` on a 16×16 face; compiler places the load in `SrcB[16:32]` in the same block). Bank `release` is 100% inferred from liveness |
| 3 | `D(x, to=, bcast=, row=, at=, d=)` | TRISC0 `UNPACK_TO_DEST` (auto-`tileize` if `ROW_MAJOR`), TRISC1 `MOVA2D`/`MOVB2D`, or TRISC1/2 `SFPU` | L1, SrcA, SrcB, constant, or `LaneExpr` | Materialized `Dst` value. `D(l1)` → `UNPACK_TO_DEST`; `D(a)` → `MOVA2D`; `D(b, bcast=, row=)` → `MOVB2D` (1-row, 4-row, or 1→8 row + col-0 bcast); `D(expr)` / `D(0.0, shape, F32)` → `SFPU`. Pass `to=d` to update an outer/loop-carried `Dst` |
| 4 | `empty(shape, dtype, at=, d=)` | TRISC1 `ZEROACC` | — | `Dst` in `empty` state (fold identity: `0` for sum/GEMM, `-∞` for max). Replaces `zero()`. `empty(d)` re-marks an existing slot |
| 5 | `mm(acc, a, b, p=, bcast=)` | TRISC1 `MVMUL` (or `GAPOOL` for 4-row Dst alignment) | `acc: Dst(empty\|live)`, `a: SrcA`, `b: SrcB` | `Dst[na*nb, r, 16]` (`SrcA[na,16,16]`, `SrcB[nb,r,16]`, matching exp widths). `p=` sets fidelity phases `1..4`; `bcast=True` requires a single logical SrcB row |
| 6 | `gmpool(acc, a, b)` | TRISC1 `GMPOOL` | `acc: Dst(empty\|live)`, `a: SrcA`, `b: SrcB` | One SrcA face and one SrcB tile. The column maxima occupy logical row 0. Hardware writes four physical rows, all reserved by the scheduler |
| 7 | `elw(op, a, b, acc=, to=, bcast=, p=)` | TRISC1 `ELWADD` / `ELWSUB` / `ELWMUL` | `a: SrcA`, `b: SrcB`, optional `acc: Dst` | Elementwise FPU result in `Dst` (`op ∈ {"add", "sub", "mul"}`) |
| 8 | `d.sum(axis=, to=)` / `d.max(axis=, to=)` | TRISC1 `MATH` or `on(PACK)` TRISC2 (`SFPTRANSP` / `SFPSWAP` / `ror8`) | `Dst(live)` or `LaneExpr` | SFPU tile/row/col reduction returning a `Dst` value |
| 9 | `sfpmacro(d, words, templates=, seqs=, setup=, store_format=, span=, spec=)` | TRISC1 `MATH` or `on(PACK)` TRISC2 (`SFPLOADMACRO`) | `d: Dst(live)` | Explicit 4-subunit SFPU pipeline escape hatch (pure `tt.SFP*` compute ops only). `spec=` records an unverified numerical claim |
| 10 | `pack(d, to?, dtype=, layout=, d=, relu=, add=, mask=, fill=, where=)` | TRISC2 `PACR` (auto-`untileize` if `ROW_MAJOR`) | `d: Dst(empty\|live)`, optional `add: bool\|Sym` (reads `to`) | L1 ring (`FP32`/`BF16`/`FP16`/`FP8`/`BFP8`/`BFP4`/`INT32`/`INT16`/`INT8`). `add=bool\|Sym` enables hardware `l1_acc` as an explicit SSA read of `to`; `mask=(rows, cols)` + `fill=0.0\|-inf` uses full 2D edge masking; `relu` accepts a bool or `("min", t)` or `("max", t)` with a nonnegative threshold |

---

## 4. Three-Layer SFPU Model

SFPU code stays pure Python for ~95% of kernels, with typed intrinsics and raw `SFPLOADMACRO` available when needed:

### Layer 1 — Lazy `LaneExpr` Expressions → `D(expr)`
Any Python operator on `Dst` values (`+`, `-`, `*`, `/const`, `&`, `|`, `^`, `<<`, `>>`, `<`, `>`, `.eq()`, `.ne()`, `.where()`, `.maximum()`, `.minimum()`, `.cast()`, `.bitcast()`, `.trunc()`, `.stoch_round(dtype)`) or library math call (`exp`, `exp2`, `log2`, `sqrt`, `rsqrt`, `recip`, `sigmoid`, `tanh`, `silu`, `gelu`, and `*_fast`) builds a **lazy, fused `LaneExpr` DAG** (zero `Dst` slots allocated).

Calling `D(expr, to=, at=, d=)` runs the instruction selector and 8-`LReg` allocator (`tinybh/kernel/lregs.py`) to write `Dst`:
- `a * b + c` fuses to 1-cycle `SFPMAD`; `.where(t, f)` lowers to `SFPSETCC` / `SFPPUSHC` / `SFPCOMPC` / `SFPPOPC`.
- Constants `0, 1, -1` map to hardware `LReg9..11`; up to 3 more constants live in `LReg12..14`.
- Standalone `D(silu_fast(x))`, `D(tanh_fast(x))`, `D(sigmoid_fast(x))`, `D(gelu_fast(x))`, `D(exp_fast(x))`, `D(exp2_fast(x))`, `D(recip_fast(x))` can use `SFPLOADMACRO` pipelines for supported shapes.
- **No silent spilling:** if >8 `LReg`s are simultaneously live, compilation fails statically and names the live values so the author can split an intermediate with `D(...)`.
- 1-element 32-bit L1 views (e.g., `wts[e]`, `lr_flat[near]`) lift directly into `LaneExpr` as scalar broadcast loads.

### Layer 2 — Typed SFPU Intrinsics (Inside `LaneExpr`, 100% Formalizable)
Low-level SFPU hardware operations remain typed `LaneExpr` nodes so LReg allocation, liveness, and Lean semantics stay exact:
- `lane()` — lane index (`0..31` / tile-local coordinate)
- `arecip(x)` (`SFPARECIP`), `exexp(x)` / `exman(x)` / `setexp(x, e)`, `fabs(x)`
- `lut6(x, slopes, offsets, cut=, odd=)` (`SFPLUTFP32` 6-piece piecewise-linear LUT)
- `ror8(x)`, `transpose4(a, b, c, d)` (`SFPTRANSP`), `at(d, tile, row, odd)`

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

Keeping all data computation on Tensix (`FPU`/`SFPU`) and restricting RV32 strictly to `Sym` control/indexing + `scalar(l1_slot)` reads costs effectively zero performance while keeping 100% of data semantics inside the small, finite Tensix ISA for Lean formalization.

---

## 6. Concrete Examples (Surface B)

### Migration findings

- [Inkling](examples/inkling.py) uses `scalar(ids[e]).clamp(0, W.shape[0]-1)` for device-produced expert indices. A host-verified `value_range=(lo, hi)` can avoid a clamp. For a loop carry, rebind every updated Dst handle. Split a fused expression with `D(...)` when eight live LRegs are insufficient.
- [D4DRC](examples/d4drc.py) keeps uneven tick counts outside collective loops. The extra masked ticks run in separate launches. Row-major input views retain their row pitch and pack masks control both row and column tails.
- [Llama 3](examples/train_llama3.py) uses `grid_2d` for the full rectangle and both tail dimensions. Independent F32 accumulation slabs can reuse the same L1 address once the outgoing DMA has consumed the preceding slab. For 1B training this lets the four 256 KiB slabs in `gemm_4x4` share one allocation.

### Fused MoE Gate/Up (`moe_up`: SrcB reuse, indirect `ids[e]`, disjoint `Dst`, Gather + all-core mcast)
```python
@kernel(cores=CORES)
def moe_up(hn_l1, W, ids_l1, wts_l1, act_l1, *, gate_cap=4., up_cap=25.):
  """Reuse SrcB for the gate and up projections, then gather the weighted activations."""
  base, cnt = axis(144, "core", skew=ROW_144)
  out = l1((2, 4, 1, 16), BF16)
  ids, wts = ids_l1.reshape(-1), wts_l1.reshape(-1)
  for step in loop(cnt):
    e, nb = (base + step) // 18, (base + step) % 18
    expert = scalar(ids[e]).clamp(0, W.shape[0]-1)
    g, u = empty((4, 1, 16)), empty((4, 1, 16))
    for o in loop(12):
      wg, wu = copy(W[expert, 0, nb, o], d=4), copy(W[expert, 1, nb, o], d=4)
      for i in loop(12):
        b = B(hn_l1[o * 12 + i])
        g = mm(g, A(wg[i], T=True), b, p=3)
        u = mm(u, A(wu[i], T=True), b, p=3)
    up = D(tanh(u / up_cap) * wts[e])
    pack(D(tanh(g / gate_cap) * up * sigmoid(g) * (gate_cap * up_cap)), out[step])
  act = act_l1.reshape(144, 4, 1, 16)
  copy(out[0], act[base], Gather(coord(0, 0)))
  copy(out[1], act[base+1], Gather(coord(0, 0), where=cnt.eq(2)))
  copy(act_l1, act_l1, all_cores())
```

### 2D multicast GEMM with native activation layout

The activation input groups faces as `[mb, 4, kt, 16, 16]` and the weight input as `[nb, kt, 4, 16, 16]`. Each activation transfer reads four rows with a DRAM pitch of `kt` faces. `B(la[:, k])` unpacks a column of four faces with a pitch of `slab` faces. A regular tiled `A` or `B` view can span up to four complete uncompressed faces at a pitch of 1 to 255 faces. Only Unpacker 0 supports transposition on unpack.

```python
@kernel(cores=(13, 10))
def gemm_2d(A_dram, B_dram, *, rm=4, rn=4, slab=8, p=3):
  mb, nb, kt = A_dram.shape[0], B_dram.shape[0], A_dram.shape[2]
  C = output((mb, nb, 4, 4, 16, 16), BF16)
  for m, n, row_g, col_g in grid_2d(mb, nb, step=(rm, rn)):
    c_l1 = l1((rm, rn, 4, 4, 16, 16), C.dtype)            # matches C.dtype (BF16); for F32 slab acc, unpack+pack(BF16) before copy
    for k0 in loop(0, kt, slab):
      lb = copy(B_dram[n:n+rn, k0:k0+slab], route=col_g, d=2)
      for r in loop(rm):
        la = copy(A_dram[m+r, :, k0:k0+slab], route=row_g, d=4)
        for j in loop(rn):
          acc = empty((4, 4, 16, 16), F32, at=0, d=2)
          for k in loop(slab):
            acc = mm(acc, A(lb[j, k]), B(la[:, k]), p=p)
          pack(acc, c_l1[r, j], add=k0 > 0)
    copy(c_l1, C[m:m+rm, n:n+rn])
  return C
```

### Online Softmax Loop (`kv_attend`: block-local temps + explicit `to=` loop carries)
```python
for i in loop(last):
  back = last - i
  at = i if full else (pos + ctx - back) % ctx
  kv_l1 = copy(cache[kv, at], d=4)
  s = D((q * D(kv_l1[0])).sum() * (128**-0.5) + (back < extent).where(lr_flat[back.clamp(0, extent-1)], 0.0))
  e = D(exp(-fabs(s - m)))
  a, b = (s > m).where(e, 1.0), (s > m).where(1.0, e)   # pure LaneExprs — fused in LRegs
  o = D(o * a + D(kv_l1[1]) * b, to=o)
  l = D(l * a + b, to=l)
  m = D(m.maximum(s), to=m)
```

### Final Vocab Argmax (`next_token`: pure SFPU, zero RV32 data compute)
```python
@kernel(cores=1)
def next_token(best_v, best_i, tokens, out, pos):
  tops, ats = copy(best_v), copy(best_i)
  top, at = D(-1e30, (1, 4, 16)), D(0, (1, 4, 16), I32)
  for i in loop(CORES):
    v, av = D(tops[i]), D(ats[i])
    at = D((top < v).where(av, at), to=at)
    top = D(top.maximum(v), to=top)
  best = (top < top.max()).where(-1e30, -((at << 6) + lane()).cast(F32)).max()
  tok = pack(D((-best).cast(I32))).reshape(4, 1, 16)[:1]
  copy(tok, tokens[pos.clamp(0, tokens.shape[0]-2) + 1])
  copy(tok, out[0])
```

---

## 7. Blackhole silicon constraints

| Subsystem | Lowering and limits |
|---|---|
| NoC | `FW_STREAM` handles 1D, pitched and multidimensional transfers. `Send`, `Gather`, `LINK` and `barrier(group)` use explicit routes. `Atomic("add")` adds one signed or unsigned 32-bit L1 integer to a local L1 word via acknowledged NoC increment. |
| Unpack and banks | Layout selects tileization. Load B before `b.T()` in the same block. The compiler selects rows 16–31 for the single 16×16 face. `A(b)` uses `MOVB2A`. BFP input to Dst goes through A or B. |
| FPU | `D(b)` uses `MOVB2D`. Source moves preserve exponent width. `mm` uses `GAPOOL` for four output rows and `MVMUL` otherwise. `GMPOOL` exposes only the row containing maxima. |
| SFPU | `stoch_round` converts F32 to BF16 or F16. SFPU issue may run on MATH or PACK with ordered handoffs. |
| Pack | A BFP8 face occupies 17×16 bytes and BFP4 occupies 9×16 bytes, including exponents. Both require a full 16×16 input face. `mask=(rows, cols)` uses extents in 1..16. |
| Scheduling | Bank releases follow last use. Dst hazards include physical rows, valid bits and write ports. Semaphore assignment checks the 4-bit limit. |

**Deliberately excluded (`UnsupportedFunctionality` or ignored on Blackhole silicon):** `ATINCGET` (use the NoC route for atomic add), `DOTPV` (strict subset of `MVMUL`), `XMOV` (unused), `SHIFTXA` / `SHIFTXB` (`UnsupportedFunctionality`), Packer `Downsampling`, `SETDVALID` (replaced by `UNPACR_NOP`), Wormhole `GMPOOL` `ArgMax` (ignored on Blackhole), `FP16A_FORCE_Enable`, `RISCV_DEBUG_REG_DBG_FEATURE_DISABLE[11]`, and opaque `RawRV32` data compute.

---

## 8. Static Safety & Lean 4 Formalization

Every kernel must pass static safety checks before touching silicon. Formalization separates four orthogonal obligations over the same SSA graph (with RV32 restricted to pure integer `Sym` control/indexing):

1. **Resource & Concurrency Safety (No FP Semantics Required):**
   - **SrcA/B bank ownership:** Compositional transition check across arbitrary finite loops (`lean/Blackhole/Verify/Banks.lean`, already proven).
   - **Sync correct by construction:** The written program order is itself a valid non-blocking schedule of the 5 RISCs, and every inter-RISC edge is SPSC. Local Lean theorem: *if every edge points forward in program order or carries initial credit (`d ≥ 1`), every schedule terminates deadlock-free for all trip counts* (replaces bounded scenario simulation as the soundness basis). Checked separately: 4-bit semaphore overflow (`≤ 15`), exit balance, group-uniform multicast, and symmetric `Send`/`Gather`/`LINK`.
   - **Dst physical semantics:** 1,024-bit `adj16`/`adj32`/`adj32_noswizzle` row mapping, 3-state `uninitialized | empty | live(dtype)`, valid-bit seeding, cross-client write-port/ZEROACC exclusion.
   - **Memory, layout & output safety:** Reject reads of uninitialized L1 (version 0 of non-persistent scratch, core-only writes, 0-trip writes); enforce element-count preservation on `reshape`, equal copy sizes & matching `layout`, proven bounds under active predicates, and unique/complete output coverage across cores.
   - **Padding safety:** Check SFPU expressions against active `fill` (`0.0` / `-∞`) on odd `tile` axes.
2. **Mathematical Equivalence:** Target-independent tensor spec (`y[j] = Σ_i W[j,i] x[i]`) vs `CommandGraph[Kernel]` (reusing `GemvCheck.lean`/`Graph.lean`).
3. **Numerical Contracts:** Fidelity phases, weight codec identity, accumulator precision, SFPU approximation bounds (`Reciprocal.lean`, `Normalization.lean`), router/argmax decision margins.
4. **Translation Validation (Lowering):** Independent decoding and validation of lowered binaries — `MOP`/`REPLAY`, config state, semaphore streams, and `sfpmacro` raw `tt.SFP*` words against `spec=`.

---

## 9. Original implementation plan

Build incrementally on the existing `tinybh/kernel/` and `lean/` foundation — no rewrite from scratch:

- **Phase 0 — Safety Holes, Effect Table, Per-Core L1 Floor, Overlap & Firmware Cleanup (P0)**
  1. Unify all IR op metadata (reads, writes, bank transitions, Dst states, engine, precision) into one authoritative table in `tinybh/kernel/ir.py`.
  2. Close safety holes: reject uninitialized L1 reads (version 0 of non-persistent scratch, 0-trip/core-only writes), enforce `reshape` element-count & bounds checks, enforce group-uniform multicast & symmetric `Send` checks, restrict `sfpmacro` to pure `tt.SFP*` compute ops, and reject overlapping or incomplete output stores.
  3. Upgrade `place_l1` to per-core `l1_limit[core_id]` and `@jit` `CommandGraph` whole-graph L1 liveness/expiration; auto-clamp `d=None` to `min(8, trips)`.
  4. Replace the 1-bit per-unit busy mask in `tinybh/kernel/tensix.py` with physical Dst row-mask `STALLWAIT` tracking, lift the mixed-depth SFPU operand restriction in `emit.py`, and finish absorbing `FW_DMA`/`FW_DMA2D` into `FW_STREAM`.

- **Phase 1 — Correct-by-Construction Sync & Dst Proofs in Lean**
  1. Add `lean/Blackhole/Verify/Sync.lean` proving the local SPSC edge progress theorem and export edges from `sync.py` (keeping separate overflow and cross-core checks).
  2. Add `lean/Blackhole/Verify/Dst.lean` formalizing physical row swizzling, `DstRowValid`, width reinterpretation, and cross-client write hazards.

- **Phase 2 — Typed `layout`, `empty`, Axes, and 100% Usable Hardware Coverage**
  1. Add `layout: TILED | ROW_MAJOR` to `Tensor`/`Buf`/`L1` (auto-driving hardware `tileize` on `A`/`B`/`D` and `untileize` on `pack`, rejecting mismatched `copy` layouts).
  2. Rename `zero` → `empty` with fold-identity semantics; add `gmpool` (`GMPOOL`), `mm(..., bcast=)` (`BroadcastSrcBRow`), `GAPOOL` (4-row Dst), direct `MOVB2D` via `D(b, bcast=, row=)`, in-bank `SrcA`/`SrcB` ops (`TRNSPSRCB` on 16×16 face at `SrcB[16:32]`, `MOVB2A`), `.stoch_round(dtype)` (`SFPSTOCHRND`), full 2D packer edge masking (`mask=(rows, cols), fill=0.0|-inf`) + `relu` threshold/mode + `BFP8`/`BFP4` pack, `barrier(group)`, and `Atomic` NoC route.
  3. Introduce `axis(extent, role, skew=)` (`core | time | tile`) and `grid_2d(...)` to drive core splitting, automatic output-coverage proofs, inferred tail masks, and SFPU padding validation.

- **Phase 3 — Two-Pass Value-Level SSA Frontend (Surface B, Zero `when()`)**
  1. Switch `@kernel(cores=...)` to Surface B (`copy`, `A`, `B`, `D`, `empty`, `mm`, `gmpool`, `elw`, `sfpmacro`, `pack`, `.sum()`/`.max()`, `output` return, `core.id`/`core.x`/`core.y`, `loop(lo, hi, step)`, `with on(core_mask | PACK):`, `where=`, explicit `to=`) with two-pass `loop` tracing, block-local scope checks, lazy `LaneExpr` operators, and automatic `release` inference from liveness.
  2. Migrate `examples/inkling.py`, `examples/d4drc.py`, and `examples/train_llama3.py`; verify offline compiles, `tests/test_schedule.py`, `lean/check.py`, and live Blackhole silicon goldens.

- **Phase 4 — End-to-End Kernel Proofs & Translation Validation**
  1. Complete the end-to-end Lean proof for Inkling QKV (coverage, indexing, exact K-reduction, 3-phase numerical contract), then extend to `moe_up` (indirect indexing, BFP4/8, gather/mcast, fast SFPU).
  2. Add an independent Tensix instruction decoder for verifying `sfpmacro` `spec=` claims and translation-validating lowered `MOP`/`REPLAY`/sync binaries.
