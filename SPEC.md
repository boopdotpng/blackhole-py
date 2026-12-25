# `tinybh` DSL Authoring Specification

> **Guiding principle:** The author describes what the Blackhole chip actually does (NoC moves, L1 rings, unpacks, FPU ops & fidelity, SFPU math, packs, core ownership). The compiler handles all bookkeeping required to make that description executable, fast, and safe (5-RISC projection, semaphores, credits, L1/Dst placement, SFPU LReg allocation/interleaving, bounds & padding verification).

`tinybh` is **not** a tensor graph compiler and does **not** use a custom text language or AST rewriter. It is a small, hardware-explicit embedded Python DSL that traces directly into Choreography IR (`tinybh/kernel/ir.py`) and lowers to Blackhole's 5-RISC worker firmware (`BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, `TRISC2`).

---

## 1. Silicon Geometry (Named Constants)

Every Blackhole Tensix tile has fixed physical capacities. Exported in `tinybh.arch` and enforced at trace/compile time:

| Constant | Value | Meaning |
|---|---:|---|
| `FACE_COLS` | `16` | Hardware row width in elements (Unpack, SrcA/B, Dst, Pack) |
| `FACE_ROWS` | `(1, 2, 4, 8, 16)` | Legal face heights in rows |
| `SRCA_MAX_FACES`, `SRCB_MAX_FACES` | `4` | Max faces per bank (`<= 64 × 16` elements) |
| `DST_F32_FACES` | `16` | FP32 / INT32 faces per Dst half (2 halves for `stages=2`) |
| `DST_BF16_FACES` | `32` | BF16 / FP16 faces per Dst half |
| `SFPU_LREGS` | `8` | General-purpose 32-lane vector registers (`L0..L7`) |
| `SFPU_LANE_WIDTH` | `32` | Lanes per SFPU vector (`4 rows × 8 cols`; 8 vectors per `16×16` face) |
| `GRID_COLS`, `GRID_ROWS` | `14`, `10` | P150 worker grid (`138` active workers) |

---

## 2. The Authoring Surface

The entire public DSL fits in one table:

| Primitive | Engine / RISC | Semantics |
|---|---|---|
| `noc.read(src, *, to=None, multicast=None, stages=None, where=None)` | BRISC / NCRISC | `DRAM → L1` (allocates L1 scratch/ring if `to is None`, or DMAs directly into existing L1 slice `to`) |
| `noc.write(src, *, to, where=None)` | NCRISC / BRISC | `L1 → DRAM` |
| `noc.send(src, *, to, peer, where=None)` | NCRISC / BRISC / ERISC | `L1 → peer L1` (static on-chip `peer` auto-inverts receive side; `peer=core.remote()` routes cross-chip over Ethernet) |
| `noc.gather(src, *, to, root, where=None)` | NCRISC | Many-to-one `L1 → root L1` |
| `noc.broadcast(buf, *, group)` | NCRISC / BRISC | In-place leader `L1 → group L1` |
| `noc.barrier(group)` | All 5 RISCs | Full barrier over `group` |
| `dram.alloc(spec)` | — | Allocate a DRAM output buffer (must be `return`ed from `@kernel`) |
| `l1.alloc(spec, *, stages=None, at=None)` | — | Allocate local L1 scratch / ring (becomes persistent L1 output if `return`ed from `@kernel`) |
| `unpack.a(x, *, T=False)` | TRISC0 / TRISC1 | `L1`, `Dst`, or `SrcB` `→ SrcA` (`<= 4` faces; Unpacker 0 hardware transpose `T=True` on `1..4` full `16×16` faces; `SrcB → SrcA` emits `MOVB2A`) |
| `unpack.b(x)` | TRISC0 / TRISC1 | `L1` or `Dst` `→ SrcB` (`<= 4` faces; no unpack transpose — use `b.T` for 1-face TRISC1 `TRNSPSRCB`) |
| `unpack.dst(x, *, T=False, bcast=None, row=0, stages=None, at=None)` | TRISC0 / TRISC1 | `L1`, `SrcA`, or `SrcB` `→ Dst` (`UNPACK_TO_DEST`, `MOVA2D`, or `MOVB2D` when broadcasting). `T=True` transposes L1 faces through SrcA |
| `dst.alloc(spec, fill=0, *, stages=None, at=None, thread=MATH)` | TRISC1 / TRISC2 | Allocate a Dst register handle (default `fill=0`, lowers to `ZEROACC` for FPU or `SFPLOADI` for SFPU; pass `fill=None` if overwritten before read) |
| `fpu.mvmul(acc, b, a, *, fidelity=None, bcast=False)` | TRISC1 FPU | `acc += SrcB @ SrcA` (`fidelity` in `1..4`, default `fidelity_plan`) |
| `fpu.elwadd / elwsub / elwmul(out, a, b, *, acc=False, bcast=NONE, fidelity=None)` | TRISC1 FPU | Elementwise FPU op on `1..4` full `16×16` faces |
| `fpu.gmpool(acc, a, b)` | TRISC1 FPU | Explicit FPU max pooling (`SrcA` data, `SrcB` mask; no `gapool`) |
| `+`, `-`, `*`, `/`, `exp`, `log`, `rsqrt`, `sigmoid`, `tanh`, `silu`, `gelu`, `where`, `maximum`, `minimum`, `*_fast` | TRISC1/2 SFPU | Pure Python math over Dst values (auto-compiled to LRegs) |
| `sfpu.sum(x, *, over)` / `sfpu.max(x, *, over)` | TRISC1/2 SFPU | Native SFPU FP32/INT32 reduction (`over=cols\|rows\|all\|(0, cols)`) |
| `sfpu.macro(...)`, `thread=PACK` | TRISC1 / TRISC2 | Opt-in hand-scheduled `SFPLOADMACRO`, or `thread=PACK` kwarg on `dst.*`/`.set`/`sfpu.*` to run SFPU on TRISC2 (no `with` block) |
| `pack(val, *, to=None, dtype=None, layout=None, add=False, relu=False, stages=None, where=None)` | TRISC2 | `Dst → L1` (allocates L1 if `to is None`; `layout=ROW_MAJOR` untileizes) |
| `loop(...)`, `blocks(n, size)`, `zip_tiles(*xs)`, `shard(*dims, per_row=None, uniform=False)` | All | Hardware loop, blocked slices, paired tile iteration, work sharding |
| `on(cond)` | All | Predicated control scope (core masks and runtime predicates) |
| `core.id`, `core.x`, `core.y`, `core.map(...)`, `core.offset(...)`, `core.remote(...)` | RV32 | Physical coordinates, logical worker maps, relative/remote peer coordinates |
| `scalar(buf_elem, *, clamp=None)` | RV32 | Read 32-bit integer from L1 into an RV32 `Index` |

**No hidden multi-hop moves:** There is no `dram[...] = expr` (silently allocating L1 + packing + DMA writing) and no `sram_a[...] = sram_b` (silently round-tripping through `Unpack → Dst → Pack`). Every engine boundary is visible in the source.

---

## 3. Types, Shapes & Indexing

### Kernel parameter annotations

DRAM is the default address space. Persistent L1 and in-place mutation are marked explicitly:

```python
Tile[bf16, "K", "N"]                 # DRAM, K × N grid of 16×16 faces
Row[f32, 144]                        # DRAM, 144 rows of 1×16
Tile[f32, 24](rows=8)                # DRAM, 24 faces of 8×16
Row[f32, 7](valid=100)               # 100 logical elements in seven physical rows
Tile[f32, 2, 3](valid=(29, 43))      # Dense host matrix, with right and bottom edge faces
RowMajor[bf16, "M", "K"]             # DRAM, logical M × K elements (no trailing `, 1, 16`)
L1[Row[bf16, 144]]                   # Persistent L1, 144 rows of 1×16
Tile[bfp4 | bfp8, "E", 2, 18, 144, 4]  # Dtype-polymorphic DRAM (no `W: Spec` + reshape)
Mut[Tile[bf16, 8, "blocks", 2, 8]]   # In-place mutated parameter (verified against writes)
```

Functional kernels allocate returned outputs with `dram.alloc(spec)` (or `l1.alloc(spec)` for persistent L1 outputs) and `return` them — returning a reshaped view of a `dram.alloc` / `l1.alloc` buffer is valid as long as it covers the whole buffer, and every `dram.alloc` must be returned. Stateful / partial-write kernels (KV caches, ConvLSTM persistent state, residual rings) annotate mutated parameters with `Mut[...]`. Read-only parameters cannot be written (`verify.py` rejects it).

### Indexing operates strictly on declared tile axes

A `Tile[bf16, 144, 4]` has `.tiles == (144, 4)` and `.face == (16, 16)`. Trailing `(16, 16)` / `(1, 16)` dimensions never leak into `[]`:

```python
W.tiles              # (144, 4)
W.face               # (16, 16)
W[i]                 # 4 faces of 16×16
W[i, j]              # 1 face of 16×16
W[i, j].row[r]       # row r (1×16) inside face (i, j)
W[i, j].elem[r, c]   # single element inside face (i, j)
ids.elem[e]          # element e of a Row[i32] (kills `ids[0, 0, e]` and `ids.reshape(-1)[e]`)
```

### Explicit view combinators (replacing `.reshape(...)`)

- `x.axes(*dims)` regroups declared axes in storage order, with one optional inferred `-1`. The hidden face stays fixed. For example, `x.axes(bs, st, hq, hdt)` names all four attention axes.
- `x.split(axis, size)` / `x.chunk(size, axis=0)` — split a single declared tile axis (`N → (N // size, size)`) without repeating `Tile[x.dtype, ...]`.
- `x.flatten(start=0, end=-1)` — flatten consecutive declared tile axes (preserving `.face`).
- `x.as_rows()` / `x.as_faces(rows=8)` — reinterpret contiguous tiled storage at a different face height. Dst faces are physically spaced 16 rows apart. Reading or updating a regrouped Dst view can require a lossless move via SrcB, visible in `explain()`.
- **BFP storage boundary:** Host BFP tensors keep the logical face-count axis intact (`(128, 2, 18, 144, 4)` logical tiles; the `17`/`9` packed exponent+mantissa rows are an internal physical encoding in `Buf`/`emit.py`, invisible to kernel signatures and indexing).

---

## 4. SFPU Value Semantics, Mutability & Register Overflow

### Value semantics (no more `reg(...)` soup or stale-reference bugs)

1. **Expressions capture operand values at construction time.**
   ```python
   a = x * 2
   x.set(0)
   y.set(a)          # guaranteed to use the old value of `x`
   ```
2. **Clear separation between immutable values and mutable Dst handles:**
   - `v = exp(x)` produces an **immutable value** (virtual SSA Dst value).
   - `acc = dst.alloc(...)` / `x = unpack.dst(...)` produces a **mutable Dst handle** supporting:
     - `acc.set(expr)` — update the whole Dst handle in place (valid across `loop(...)`; kills `scores[...] = ...`).
     - `acc.set_lane(i, val)` — update lane `i` of a row handle (kills `buf[...] = where(lane() == i, val, buf)`).
     - `acc += expr`, `acc -= expr`, `acc *= expr` — in-place arithmetic update.
     - `acc.bcast(Broadcast.ROW, row=0)` — lossless FP32/BF16 broadcast (`MOVD2B + MOVB2D`).
   - **Dst handles are statically indexed** (`acc[0]`, `acc[0:4]` — `SFPLOAD`/`SFPSTORE` require static 10-bit Dst offsets in silicon); **L1 buffers can be dynamically indexed** (`buf[i]` inside `loop(...)`). Indexing a Dst handle with a `loop` var raises a clear error pointing to L1 indexing or `range()` unrolling.
3. **Compiler implementation (Eager SSA + LReg-aware SFPU Fusion):**
   - Tracing emits virtual SSA `Sfpu` defs eagerly, so mutations never invalidate earlier expressions.
   - Before `place_dst`, a fusion pass folds single-use virtual `Sfpu` defs into their consumer whenever:
     - no intervening side-effect prevents it (trivially safe on SSA values), and
     - `compile_sfpu` fits the fused `LaneExpr` in `<= 8` open LRegs.
   - Multi-use expressions (`alpha`, `p` in softmax) naturally stay materialized once (automatic CSE) instead of recomputing.

### What happens when an SFPU expression exceeds 8 LRegs?

Blackhole's SFPU has **8 general-purpose 32-lane LRegs (`L0..L7`)**, 3 hardwired constants (`L9=0`, `L10=1`, `L11=-1`), and 3 programmable constant registers (`L12..L14`, loaded once via `SFPCONFIG`).

- **In `lregs.py` (`compile_sfpu`):** Kept strict and untouched — single-kernel register allocation never silently spills inside a 32-lane body; it places hot constants in `L12..L14` and free LRegs, reloads remaining constants with `SFPLOADI`, and automatically applies **2-way LReg interleaving** (`interleave2`) whenever `<= 4` LRegs are used to hide the 2-cycle `SFPMAD` pipeline bubble.
- **Above `lregs.py` (SFPU fusion pass):** When fusing a single-use producer→consumer pair would exceed 8 LRegs (or drop 2-way interleaving unfavorably), the fusion pass **stops fusing at that boundary and keeps that intermediate in a Dst temp tile** (`SFPSTORE` at end of pass 1, `SFPLOAD` at start of pass 2 — Dst *is* the SFPU's spill register file).
- **Cost & visibility:** Every Dst split costs 1 Dst tile slot (out of 16 FP32 tiles/half) + `SFPSTORE`/`SFPLOAD` (~2 cycles / 32 lanes) and is **explicitly reported by `explain()` / `VIZ`** (`split across Dst temp (peak 11 > 8 LRegs)`). If a single atomic expression still exceeds 8 LRegs, or Dst is full, the compiler fails with the exact offending source line (`Buf.origin`) and live value names.

### SFPU Accumulators

Because one LReg holds **32 lanes** (1/8th of a `16×16` face), there are two accumulator regimes:

1. **Across a runtime `loop(...)` (Dst-backed accumulator):**
   ```python
   acc = dst.alloc(Tile[f32])
   for i in loop(8):
     acc += unpack.dst(a[i]) * unpack.dst(b[i])
   ```
   Lowers to 2-way interleaved `SFPLOAD a, b, acc → SFPMAD → SFPSTORE acc` inside a 9-slot `REPLAY` + `MOP` loop (40 Tensix instructions per full `16×16` face, zero `SFPMAD` bubbles).
2. **Inside one fused expression or reduction (LReg-resident accumulator):**
   ```python
   # Running sum stays 100% in L0 across all 8 terms (only 2 LRegs used, 2-way interleaved!):
   total = x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6] + x[7]
   # Reduction over tile axis + cols keeps accumulator in LReg across tiles, 1 SFPSTORE at end:
   ss = sfpu.sum(acc, over=(0, cols))
   ```

### Explicit Reductions (SFPU vs FPU)

Integer axes name declared tile axes; `rows` and `cols` name intra-face dimensions:

| Operation | Engine & Precision | Output shape |
|---|---|---|
| `sfpu.sum(x, over=cols)` / `sfpu.max(x, over=cols)` | SFPU, native FP32/INT32 (`ror8`) | Same shape, reduced across 16 cols (broadcast in cols) |
| `sfpu.sum(x, over=rows)` / `sfpu.max(x, over=rows)` | SFPU, native FP32/INT32 (`SFPTRANSP`) | `face=(1, 16)`, reduced across face rows |
| `sfpu.sum(x, over=all)` / `sfpu.max(x, over=all)` | SFPU, native FP32/INT32 | Single `(1, 16)` broadcast scalar |
| `sfpu.sum(x, over=(0, cols))` | SFPU, native FP32/INT32 | Tile axis 0 collapsed + cols reduced |
| `fpu.gmpool(acc, a, b)` | FPU, SrcA/B mantissa precision | Fast hardware max-pool on FPU (`SrcA` face, `SrcB` mask → `Row[f32]` column maxes in `Dst`) |

**Two-step FPU + SFPU vs Pure-SFPU reduction (2048 elements = 8 faces of `16×16`):**
FPU reductions (`fpu.mvmul` with a `1×16` `ones` row in `SrcB`, or `fpu.gmpool`) fold rows down to column results in **Dst**, and then SFPU folds the remaining 16 columns — both steps are written explicitly:

```python
# Way A — Pure SFPU (native SFPU FP32, no `ones` buffer needed):
acc = dst.alloc(Tile[f32, 4])
for span in blocks(8, 4):
  acc += unpack.dst(noc.read(x[span], stages=2))     # Dst-backed FMA/add accumulate
total = sfpu.sum(acc, over=all)                      # 1 SFPU pass: 4 faces -> rows -> cols -> scalar

# Way B — FPU mvmul (2048 -> 64 col sums in 2 MVMULs) + SFPU final fold (64 -> 1):
ones_b = unpack.b(ones_l1)                           # 1x16 row of 1.0s pinned in SrcB
col_sums = dst.alloc(Row[f32, 4])                    # ZEROACC; accumulates 4 x 16 column sums in Dst
for span in blocks(8, 4):
  fpu.mvmul(col_sums, ones_b, unpack.a(x_l1[span]), fidelity=1)
total = sfpu.sum(col_sums, over=all)                 # SFPU folds remaining 64 -> 1 scalar

# Way C — FPU gmpool (8 x 16 rows -> 16 column maxes in Dst row 0) + SFPU col fold (16 -> 1):
mask_b = unpack.b(ones_l1)
col_max = dst.alloc(Row[f32], -math.inf)             # ZEROACC (-inf identity for GMPOOL)
for i in loop(8):
  fpu.gmpool(col_max, unpack.a(x_l1[i]), mask_b)
peak = sfpu.max(col_max, over=cols)
```

---

## 5. Static Padding vs Runtime Validity

Three distinct cases, handled cleanly without conflation:

| Case | Example | Mechanism |
|---|---|---|
| **Incomplete tile block** | `K = 144`, `slab = 10` | `blocks(144, 10)` yields a hardware loop of `14 × 10` plus a static tail slice of `4` |
| **Incomplete static face / logical extent** | `100` elements in `7` rows (`6×16 + 4`) | Per-axis logical extent on `Spec`/`Buf` (replacing uniform `Pad(r, c)`). Compiler tracks validity independently of physical pad value: auto-masks inactive lanes with `0.0` before `sum`/`mvmul`/`pack` (including *after* `exp`/`+1`) and `-inf` before `max` |
| **Runtime-dynamic length** | Causal attention (`pos`), `live` tokens | Explicit `where(valid, x, -inf)` or `where(valid, x, 0.)` written by the author |

---

## 6. Core Ownership & NoC Communication (Decoupled)

Work ownership and physical NoC topology are independent concepts:

1. **Independent sharded work:** `for e, nb in shard(8, 36, per_row=ROW_288):`
   For a collective inside a loop, `for job in shard(count, uniform=True):` runs the same number of rounds on every worker. Surplus workers repeat the final valid input index. Guard output stores with `where=job.active` so each real job writes once. Uniform rounds and `per_row` are mutually exclusive.
2. **Logical worker grid over active cores (`core.map`):**
   `core.map(split=5, head=24)` is a lightweight pure-Python factorization of linear `core.id` (last axis varies fastest, like row-major `divmod`):
   - `workers.head` → `core.id % 24`, `workers.split` → `core.id // 24`
   - `workers.active` → `core.id < 5 * 24` (boolean core predicate)
   - `workers.at(split=0)` → physical NoC `coord(x, y)` of worker `(split=0, head=workers.head)` (uses `GRID_ROWS` internally, replacing hardcoded `coord(h // 10, h % 10)`).
   ```python
   workers = core.map(split=5, head=24)      # head varies fastest (core.id % 24)
   with on(workers.active):
     ...
   noc.gather(partial, to=gathered[workers.split], root=workers.at(split=0), where=workers.active)
   ```
3. **Physical neighbor, ring & cross-chip communication (`core.offset`, `core.remote`, unified `noc.send`):**
   - `core.offset(dx=0, dy=0, wrap=False)` — physical NoC coordinate of `(core.x + dx, core.y + dy)` within the launched worker rectangle (wrapping modulo the launched rectangle's width/height when `wrap=True`; mappings targeting inactive workers are rejected).
   - `core.remote(device=1)` — matching worker `(core.x, core.y)` on the peer Blackhole card across the 400G Ethernet link.
   ```python
   odd = core.x % 2 == 1
   noc.send(si, to=so, peer=core.offset(dx=-1), where=odd)
   noc.send(cur, to=nxt, peer=core.offset(dx=-2, wrap=True))
   noc.send(send, to=peer, peer=core.remote())             # cross-chip peer (lowers to ERISC exchange)
   ```
   When on-chip `peer` + `where` define a static core-only matching, the compiler derives the reciprocal receive peer automatically (eliminating `Send(where(..., 0), where(..., 0))`). Cross-device peers (`core.remote()`) use the exact same `noc.send` verb and lower to Ethernet exchange.
4. **Multicast groups:** Use `rect(x, y, width, height, root=coord(lead_x, lead_y), noc=0)` or `all_cores()`. Groups are named by what they share (`share_x`, `share_w` from `gemm_grid`), because folded P150 placements can physically run a logical row multicast down a column.

---

## 7. Inspectability: `explain()`

Every `Buf` and IR statement records its Python `file.py:line` origin (`Buf.origin`). `kernel.explain(*specs, **cfg)` prints a concise offline hardware breakdown for humans and agents:

```text
gemv.py:4  weights = noc.read(W[span], stages=4)
  BRISC   DRAM -> L1   8 bf16 faces x 512 B = 4 KiB   ring x4 = 16 KiB

gemv.py:7  b = unpack.b(xi)
  TRISC0  L1 -> SrcB   1 x 1x16 bf16 (32 B)

gemv.py:8  a = unpack.a(wi, T=True)
  TRISC0  L1 -> SrcA   2 x 16x16 bf16 (1 KiB, transpose)

gemv.py:9  fpu.mvmul(acc, b, a, fidelity=3)
  TRISC1  SrcB x SrcA -> Dst   (1x16) x (16x32) -> 1x32 f32   3 phases, releases A,B
```

Also reports peak L1 scratch per core, peak Dst tiles, SFPU LReg usage / any automatic Dst splits, `SFPLOADMACRO` / `interleave2` hits, and precision edges (e.g. TF32 truncation on SrcA/B).

---

## 8. Stress-Test Kernels in the New DSL

### 8.1 `gemv` (0 reshapes, tunable `slab`)

```python
def gemv(W, x, *, slab=4, stages=4, fidelity=3):
  K, N = W.tiles
  acc = dst.alloc(Row[f32, N])
  for span in blocks(K, slab):
    weights = noc.read(W[span], stages=stages)
    for xi, wi in zip_tiles(x[span], weights):
      b = unpack.b(xi)
      a = unpack.a(wi, T=W.dtype in dtypes.bfps)
      fpu.mvmul(acc, b, a, fidelity=fidelity)
  return acc
```

### 8.2 `mix` (0 `[...] =`, 0 `reg(...)` soup)

```python
def mix(rows, query):
  n = rows.tiles[0]
  q = unpack.dst(query)
  scores = dst.alloc(Row[f32], -1e30)
  inv    = dst.alloc(Row[f32])

  for i in loop(n):
    x = unpack.dst(rows[i])
    r = rsqrt(sfpu.sum(x * x, over=all) / WIDTH + 1e-6)
    score = sfpu.sum(x * q, over=all) * r / math.sqrt(WIDTH)
    scores.set_lane(i, score)
    inv.set_lane(i, r)

  scores.set(where(lane() < n, exp(scores - sfpu.max(scores, over=cols)), 0.))
  weights = pack(scores / sfpu.sum(scores, over=cols) * inv)

  out = dst.alloc(Tile[f32, NT])
  for i in loop(n):
    out += unpack.dst(rows[i]) * weights.elem[i]
  return out
```

### 8.3 `kv_attend` (value semantics + `core.map` + explicit FPU/SFPU)

```python
@kernel(cores=CORES)
def kv_attend(qkv: Tile[f32, 68](rows=8), q_scale: Tile[f32, 24](rows=8), r_scale: Row[f32, 24],
              rel: Tile[bf16, 16, 68], tau: Row[f32, "ctx"], cache: Tile[bf16, 8, "blocks", 2, 8],
              y: Mut[Tile[bf16, 24](rows=8)], attn: Mut[L1[Row[bf16, 24, 8]]], pos: int,
              *, global_attn, extent=1024):
  workers = core.map(split=5, head=24)
  pos = pos.clamp(0, tau.tiles[0] * 16 - 1)
  head_out = l1.alloc(Row[bf16, 8])
  partial  = l1.alloc(Row[f32, 10])
  gathered = l1.alloc(Row[f32, 5, 10])

  with on(workers.active):
    h, part = workers.head, workers.split
    qkv_rows = qkv.as_rows()
    scale = [noc.read(tau[pos // 16]).elem[pos % 16]] if global_attn else []
    sink = noc.read(qkv_rows[QKV_SINK_ROW + h // 16])
    r  = unpack.dst(noc.read(qkv_rows[QKV_R_ROW + h])) * unpack.dst(noc.read(r_scale[h]))
    rb = pack(clip(r, 8., *scale), dtype=bf16)
    q  = clip(unpack.dst(noc.read(qkv[h])) * unpack.dst(noc.read(q_scale[h])), math.sqrt(512), *scale)
    qb = pack(q, dtype=bf16).as_rows()

    m = dst.alloc(Row[f32], sink.elem[h % 16])
    l = dst.alloc(Row[f32], 1. / 5)
    o = dst.alloc(Row[f32, 8])
    last  = pos // 16
    first = 0 if global_attn else maximum(pos + 1 - extent, 0) // 16

    for t in loop(part, last - first + 1, 5):
      pair    = noc.read(cache[h // 3, (last - t) % cache.tiles[1]], stages=4)
      weights = noc.read(rel[pos % 16, minimum(t, 65)], stages=4)

      bias = dst.alloc(Row[f32])
      fpu.mvmul(bias, unpack.b(rb), unpack.a(weights), fidelity=2)

      dot = dst.alloc(Row[f32])
      for q_i, k_i in zip_tiles(qb, pair[0]):
        fpu.mvmul(dot, unpack.b(q_i), unpack.a(k_i, T=True), fidelity=2)

      back  = -lane() + (pos % 16 + 16 * t)
      valid = back >= 0 if global_attn else (back >= 0) & (back < extent)
      s     = where(valid, dot * (128**-0.5) + bias, -1e30)
      peak  = maximum(m, sfpu.max(s, over=cols))
      alpha = exp(m - peak)
      p     = exp(s - peak)
      l.set(l * alpha + sfpu.sum(p, over=cols))
      m.set(peak)
      o *= alpha

      prob = pack(p, dtype=bf16)
      pb = unpack.b(prob)
      for j in range(0, 8, 4):                         # 2-trip unroll: Dst slice offsets must be static
        fpu.mvmul(o[j:j+4], pb, unpack.a(pair[1, j:j+4]), fidelity=2)

    pack(m, to=partial[0])
    pack(l, to=partial[1])
    pack(o, to=partial[2:10])

  noc.gather(partial, to=gathered[workers.split], root=workers.at(split=0), where=workers.active)

  with on(workers.split == 0):
    h = workers.head
    ms = dst.alloc(Row[f32], -1e30)
    for i in range(5): ms.set(maximum(ms, unpack.dst(gathered[i, 0])))
    l, o = dst.alloc(Row[f32]), dst.alloc(Row[f32, 8])
    for i in loop(5):
      factor = exp(unpack.dst(gathered[i, 0]) - ms)
      l += unpack.dst(gathered[i, 1]) * factor
      o += unpack.dst(gathered[i, 2:10]) * factor
    gate = unpack.dst(noc.read(qkv[24 + h]).as_rows())
    pack(o / l * sigmoid(gate), to=head_out)
    noc.write(head_out, to=y[h])

  noc.gather(head_out, to=attn[workers.head], root=workers.at(head=0, split=0), where=workers.split == 0)
  noc.broadcast(attn, group=all_cores())
```

### 8.4 `moe_up` (shared `SrcB` + dtype union + 0 reshapes)

```python
@kernel(cores=CORES)
def moe_up(hn: L1[Row[bf16, 144]], W: Tile[bfp4 | bfp8, "E", 2, 18, 144, 4],
           ids: L1[Row[i32]], wts: L1[Row[f32]], activations: Mut[L1[Row[bf16, 8, 72]]],
           *, slab=12, gate_cap=4., up_cap=25.):
  base, cnt = partition(144, per_row=ROW_144)
  out = l1.alloc(Row[bf16, 2, 4])

  for step in loop(cnt):
    e, nb = (base + step) // 18, (base + step) % 18
    expert = scalar(ids.elem[e], clamp=(0, W.tiles[0] - 1))
    g, u = dst.alloc(Row[f32, 4]), dst.alloc(Row[f32, 4])

    for span in blocks(144, slab):
      wg = noc.read(W[expert, 0, nb, span], stages=4)
      wu = noc.read(W[expert, 1, nb, span], stages=4)
      for xi, g_i, u_i in zip_tiles(hn[span], wg, wu):
        b = unpack.b(xi)                               # pinned in SrcB across both mvmuls
        fpu.mvmul(g, b, unpack.a(g_i, T=True), fidelity=3)
        fpu.mvmul(u, b, unpack.a(u_i, T=True), fidelity=3)

    up = tanh(u / up_cap) * wts.elem[e]
    pack(tanh(g / gate_cap) * up * sigmoid(g) * (gate_cap * up_cap), to=out[step])

  act = activations.flatten().chunk(4)                 # (8, 72) -> (576,) -> (144, 4) rows
  noc.gather(out[0], to=act[base], root=coord(0, 0))
  noc.gather(out[1], to=act[base + 1], root=coord(0, 0), where=cnt == 2)
  noc.broadcast(activations, group=all_cores())
```

### 8.5 `prefill_project` (shared `SrcA` + logical `RowMajor`)

```python
@kernel(cores=CORES)
def prefill_project(x: RowMajor[bf16, "sources", "M", "K"], w: Tile[bf16, "N", "kt", "width"],
                    out: Mut[RowMajor[f32, "padded", "cols"]], *, x_map=((0, 0),), pad=0, slab=16):
  M, (N, kt, width) = x.shape[1], w.tiles
  batch = math.gcd(M // 16, 4)  # Every batch covers whole faces, including a three-tile prompt.
  for m, job in shard(M // (16 * batch), N):
    first, source = 16 * batch * m, select(job, x_map)
    acc = dst.alloc(Tile[f32, batch, width])
    for span in blocks(kt, slab):
      a_l1 = noc.read(w[job, span], stages=3)
      b_l1 = noc.read(x[source, first:first + 16*batch, span.start*16 : span.stop*16], stages=3)
      for k in loop(span.length):
        a = unpack.a(a_l1[k])                          # pinned in SrcA across batch
        for i in range(batch):
          fpu.mvmul(acc[i], unpack.b(b_l1[16*i : 16*(i+1), 16*k : 16*(k+1)]), a, fidelity=2)
    buf = pack(acc, layout=ROW_MAJOR)
    noc.write(buf, to=out[first+pad : first+pad+16*batch, job*width*16 : (job+1)*width*16])
```

### 8.6 `gemm_4x4` (composable helper + explicit multicast schedule)

```python
def product4(rows, weights, fidelity):
  acc = dst.alloc(Tile[f32, 4, 4], stages=2)
  for k in loop(weights.tiles[0]):
    b = unpack.b(rows[:, k])
    a = unpack.a(weights[k])
    fpu.mvmul(acc, b, a, fidelity=fidelity)
  return acc

@kernel(cores=WORKERS)
def gemm_4x4(X: Tile[bf16, "mb", 4, "K"], W: Tile[bf16, "nb", "K", 4],
             *, rm, rn, slab, fidelity, folded=False):
  (mb, _, K), nb = X.tiles, W.tiles[0]
  Y = dram.alloc(Tile[bf16, mb, 4, nb, 4])
  for m, n, share_x, share_w in gemm_grid(mb, nb, rm, rn, folded):
    partial = l1.alloc(Tile[bf16, rm, rn, 4, 4])
    for span in blocks(K, slab):
      weights = noc.read(W[n:n+rn, span], multicast=share_w, stages=2)
      for r in loop(rm):
        rows = noc.read(X[m+r, :, span], multicast=share_x, stages=4)
        for j in loop(rn):
          acc = product4(rows, weights[j], fidelity)
          pack(acc, to=partial[r, j], add=(span.start > 0))
    for r in loop(rm):
      for j in loop(rn):
        noc.write(partial[r, j], to=Y[m+r, :, n+j])
  return Y
```

### 8.7 `convlstm_lstm_l1` (auto-inverted physical neighbor `noc.send`)

```python
@kernel(cores=NC)
def convlstm_lstm_l1(biases: L1[Row[f32, 4, 2]], acc: L1[Tile[bf16, "H", "W", 2]],
                     state: Mut[L1[Tile[bf16, 4, "H", "W"]]], mask_d: Tile[bf16, NR, 1],
                     j: int, *, masked, fast_sfpu):
  j, hw = j % 4, math.prod(state.tiles[1:])
  acc_flat, st = acc.flatten(0, 1), state[j].flatten(0, 1)
  if masked: updates = noc.read(mask_d[core.y], multicast=row_group())
  even = (core.x & 1) == 0
  si, sf, so, tg, h_send, h_recv = (l1.alloc(Tile[bf16, hw]) for _ in range(6))
  b0 = unpack.dst(biases[j, 0], bcast=Broadcast.ROW)
  b1 = unpack.dst(biases[j, 1], bcast=Broadcast.ROW)

  for p in loop(hw):
    u = gate(unpack.dst(acc_flat[p, 0]) + b0)
    v = gate((unpack.dst(acc_flat[p, 1]) + b1) * where(even, 1., 2.))
    pack(u, to=si[p])
    pack(where(even, v, v * 2. - 1.), to=sf[p])

  noc.send(si, to=so, peer=core.offset(dx=-1), where=~even)
  noc.send(sf, to=tg, peer=core.offset(dx=-1), where=~even)

  with on(even):
    for span in blocks(hw, 4):
      i, f, o, g, old = (unpack.dst(buf[span]) for buf in (si, sf, so, tg, st))
      c = f * old + i * g
      h = o * (2. * gate(2. * c) - 1. if fast_sfpu else tanh(c))
      pack(update(c, old), to=st[span])
      pack(h, to=h_send[span])

  noc.send(h_send, to=h_recv, peer=core.offset(dx=1), where=even)

  with on(~even):
    for span in blocks(hw, 4):
      h = unpack.dst(h_recv[span])
      pack(update(h, unpack.dst(st[span])), to=st[span])
```

### 8.8 Gated DeltaNet (`gdn_step_sfpu`) — Pure SFPU FP32 Recurrent Step

State `S` is laid out as `Tile[f32, H, Dv_t, Dk_t]` (rows = `v`, cols = `k` inside each `16×16` face). That makes `k`/`q` row-broadcasts lossless in FP32 (`MOVD2B + MOVB2D`), keeps `v_pred`/`delta`/`o` naturally aligned as column vectors with **zero transposes**, and streams each `S[h, vi]` strip as one contiguous 4-tile DMA burst:

```python
def softplus(x): return where(x > 20., x, log(1. + exp(x)))

@kernel(cores=16)
def gdn_step_sfpu(S: Mut[Tile[f32, 16, 4, 4]], q_in: Row[f32, 16, 4], k_in: Row[f32, 16, 4],
                  v_in: Tile[f32, 16, 4], gates: Row[f32, 16], o_out: Mut[Tile[f32, 16, 4]]):
  """1 head/core, Dk=64 (4 tiles), Dv=64 (4 tiles). Native SFPU FP32 throughout."""
  h = core.id
  q = unpack.dst(noc.read(q_in[h]))
  k = unpack.dst(noc.read(k_in[h]))
  gl = noc.read(gates[h])

  # L2-normalize q and k, broadcast across 16 v-rows once into L1 (4 KiB each)
  qn = q * rsqrt(sfpu.sum(q * q, over=all) + 1e-6)
  kn = k * rsqrt(sfpu.sum(k * k, over=all) + 1e-6)
  kb, qb = l1.alloc(Tile[f32, 4]), l1.alloc(Tile[f32, 4])
  for ki in range(4):
    pack(kn[ki].bcast(Broadcast.ROW), to=kb[ki])
    pack(qn[ki].bcast(Broadcast.ROW), to=qb[ki])

  # Compute each head’s gates once and reuse them across value blocks.
  decay = exp(-exp(gl.elem[1]) * softplus(gl.elem[0])).bcast(Broadcast.ROW)
  beta  = sigmoid(gl.elem[2]).bcast(Broadcast.ROW)

  for vi in loop(4):
    st = unpack.dst(noc.read(S[h, vi], stages=2))      # 4 FP32 faces in Dst (16_v x 64_k)
    v  = unpack.dst(noc.read(v_in[h, vi], stages=2))
    st *= decay                                        # S <- g * S

    # v_pred = S @ k  (Dst-backed accumulator + native SFPU column reduction)
    vp_acc = dst.alloc(Tile[f32])
    for ki in range(4): vp_acc += st[ki] * unpack.dst(kb[ki])
    v_pred = sfpu.sum(vp_acc, over=cols)

    # delta = beta * (v - v_pred)
    delta = beta * (v - v_pred)

    # Fused rank-1 state update S += delta * k^T + output dot o = S_new @ q
    o_acc = dst.alloc(Tile[f32])
    for ki in range(4):
      st[ki].set(st[ki] + delta * unpack.dst(kb[ki]))
      o_acc += st[ki] * unpack.dst(qb[ki])

    noc.write(pack(st), to=S[h, vi])
    noc.write(pack(sfpu.sum(o_acc, over=cols)), to=o_out[h, vi])
```

---

## 9. Implementation Plan (Priority Order)

**Clean break:** Remove the old DSL spellings (`reg`, `mm`, `load`, `sram`, `full`, `copy`, `output`, implicit `[...] =` multi-hop stores) completely and migrate every in-tree consumer (`tinybh/tensor.py`, `tests/`, `examples/`) so there is strictly one canonical spelling.

1. **Value semantics & SFPU fusion (`dsl.py` + `ir.py` + `place.py`)**: Eager virtual SSA `Sfpu` defs + LReg-aware fusion pass (keeping `lregs.py` strict/untouched) + Dst-temp auto-split reporting + `.set` / `.set_lane`.
2. **Shape & storage cleanup (`view.py` + `tensor.py` + `dsl.py`)**: Declared-axis indexing + `.row[]`/`.elem[]`, `.flatten()`/`.chunk()`/`.split()`/`.as_rows()`, `Tile[bfp4 | bfp8, ...]`, `Mut[...]`, BFP storage boundary fix, logical `RowMajor`.
3. **Explicit 5-engine surface (`dsl.py`)**: `noc.*` (including `noc.read(..., to=...)` and cross-chip `noc.send(..., peer=core.remote())`), `dram.alloc`, `l1.alloc`, `dst.alloc`, `unpack.a(..., T=)`, `unpack.b(...)` (plus `b.T` for `TRNSPSRCB`), `unpack.dst`, `fpu.{mvmul,elwadd,elwsub,elwmul,gmpool}` (`fidelity=`), `sfpu.{sum,max}` (`over=`, optional `thread=PACK`), `pack(..., to=...)`, `blocks`, `zip_tiles`, `on` for guards.
4. **Decoupled topology (`dsl.py` + `verify.py`)**: `core.map`, `core.offset` + auto-inverted `noc.send`, `core.remote()`, `per_row=` on `shard`/`partition`.
5. **Inspectability (`dsl.py` + `emit.py` + `viz.py`)**: Populate `Buf.origin` + statement origins, add `kernel.explain(...)`, migrate `tests/` + `examples/`, and sync `ramp/3-dsl.md`.
6. **Follow-up — Multi-tile static padding (`view.py` + `verify.py`)**: Replace uniform `Pad(rows, cols)` with per-axis logical validity metadata and compiler-inserted post-op identity masking (`sum`/`max`/`exp`).

---

## 10. Compiler Architecture & Simplifications

Preserve the core **construct-fast, verify-independently** architecture (`verify_order` 5-RISC bitset race prover, `verify_sync`, `check_dst`, `verify_memory`, strict `lregs.py`). Treat the ~800–900 LOC reduction below as a **target** with correctness and existing safety guarantees always taking priority:

1. **`sync.py` — Single unified `handoffs()` pass (~150 LOC target):**
   Replace the 4 separate `handoffs()` calls across `compute_edges` (per buffer, per overlapping pair, per updated DRAM) and `write_port_edges` (per Dst port bit, shared SFPU) with **one** `handoffs()` pass where `touches(s)` yields all resources of `s` at once. Transitive waits across different resources are resolved in one pass, eliminating `settled=`, `_resource_edges()`, and most of `reduce_edges()`. Keep `verify_sync` and `verify_order` intact.
2. **`verify.py` — Collapse dual DRAM/L1 verification engines (~120–150 LOC target):**
   Split cleanly into (a) bounds + L1 initialization + collectives using `_alike()` core equivalence (falling back cleanly to per-core checks whenever cores aren't equivalent) and (b) a compact affine interval-coverage pass run *only* on `b.output` buffers. Eliminates the `_dram()` / `bulk` / `ordered(v)` fallback duality.
3. **`dsl.py` — Explicit 5-engine surface (~350 LOC cut):**
   Deleting `_Fpu` lazy bank delay and the `_move`/`_compute`/`_write`/`_store`/`_value` 10-way implicit dispatch maze shrinks `dsl.py` from ~740 LOC to ~350–400 LOC of straight-line constructors.
4. **`streams.py` — Drop tautological checks in `verify_streams` (~60–80 LOC cut):**
   Remove checks that merely re-call `project_streams`'s own helpers (`analyze_stream`, `_retirement`, `_exits`) and assert equality. Keep the genuinely independent checks (`_verify_endpoints` 1-to-1 channel matching, step-order check against Choreography, and `verify_order`).
5. **`ir.py` — Run `infer_releases` + `_walk_banks` once (~70 LOC cut):**
   With explicit `unpack.a`/`unpack.b` and direct `Mov` for `dst.bcast(...)`, stop running `infer_releases` + `_walk_banks` in `trace()` only to strip releases and re-run them in `StreamProgram`.
6. **`place.py` — Straight-line pre-placement pipeline + cleaner L1 reuse:**
   ```text
   verify_memory → normalize_core_scopes → fuse_sfpu (<=8 LRegs) → reuse_dst → lower_fills → seed_dst_validity → place_dst / check_dst
   ```
   Placing `fuse_sfpu` directly before `reuse_dst` lets any >8-LReg split temp reuse its dying operand's Dst slot automatically. Replace the ad-hoc `waves` and `slabs` pattern matchers in `place_l1` with general structured-scope liveness + happens-before checks.
