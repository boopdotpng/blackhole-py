# Blackhole Kernel Formalization & Offline Verification (`FORMAL.md`)

Offline, schedule-independent formal verification for [SPEC.md](SPEC.md) kernels. The goal is a **100%-offline iteration loop**: before touching silicon, every kernel and `@jit` model graph is statically proved **incapable of hanging the device**, **algebraically equivalent to a frozen `class Model` specification for all inputs**, and **within certified Blackhole non-IEEE error bounds**. Hardware runs are needed only for performance, `VIZ`, and PMC profiling.

---

## 1. Architecture & Trust Boundary

```text
  Frozen Spec:  class Model in SpecTensor  ──►  Spec.Expr (Idx → Val, exact math)
                                                      │
  Untrusted Prover (LLM):                             │
    1. Fast Blackhole @kernels + @jit CommandGraph    │
    2. Bridge Witness (cutpoints, pack maps,          │
       axis bijections, rewrite citations)            │
                       │                              │
                       ▼                              ▼
              1:1 Denotational Lift:  lift(BlackholeIR) → (Idx → Val)
                       │
                       ▼
  Frozen Trusted Checker (Lean 4 — never searches, never trusts LLM):
    Layer A  Zero-Hang Resource Safety   (Banks, SPSC Sync, Dst, L1, Bounds, Multicast)
    Layer B  Algebraic Equivalence       (∀ idx, lift(impl)(idx) == spec(idx))
    Layer C  Non-IEEE Error Calculus     (Blackhole silicon error model → max ε & margins)
    Layer D  Binary Translation Validation (Decode sfpmacro + emitted Tensix/RV32 == IR)
```

**Core principle:** The LLM produces both the fast schedules and the correspondence witness; Lean only checks them. Inventing a new fusion, tiling, core skew, `SrcB` reuse, or `on(PACK)` overlap never requires modifying the verifier.

---

## 2. Verification-Only `SpecTensor` (`tinybh/spec.py`, ~150 LOC)

`SpecTensor` never schedules, fuses, or targets hardware. It mirrors the closed mathematical dialect already formalized in `lean/Blackhole/Spec/Tensor.lean`, representing every tensor as a pure function `Idx → Val` over exact reals/rationals/integers:

- **Sources:** `Input(id, shape, dtype, value_range=, codec=)`, `Const(val, shape)`, `Iota(shape, axis)`
- **5 Movement ops (pure index maps `out_idx → in_idx`):** `reshape`, `permute`, `expand`, `pad`, `shrink`
- **Indirect gather:** `gather(src, idx, axis)` (embeddings, KV cache, MoE expert selection)
- **Reductions:** `sum(axis)`, `max(axis)`, `topk(k, axis)` (with explicit deterministic tie-breaking)
- **Elementwise math:** `+`, `-`, `*`, `/`, `exp`, `exp2`, `log2`, `sqrt`, `rsqrt`, `recip`, `sigmoid`, `tanh`, `silu`, `gelu`, `where`, comparisons, `cast`
- **State & contracts:** `ModelStep(inputs, state_in) -> (outputs, state_out)` and transparent `contract(max_err=, full_product=, margin=)` annotations that survive arbitrary fusion or kernel splitting.
- **Weight packing maps:** Each pre-packed/quantized weight input declares its physical bijection `pack_map : logical_idx ↔ physical_idx` and codec (`BF16`, `BFP8`, `BFP4`, `FP8`, `ROW_MAJOR` vs `TILED`).

Each target model (`specs/inkling.py`, `specs/llama3.py`) is written once in `SpecTensor` (~100 LOC) and frozen outside the optimizer's editable files.

---

## 3. 1:1 Denotational Lift: `lift(BlackholeIR) → (Idx → Val)`

Because Surface B is pure value SSA with control-only RISC-V (no data computation on RV32), every Blackhole SSA value `v` — whether in DRAM, L1, `SrcA`, `SrcB`, or `Dst` — lifts mechanically to a pure function `⟦v⟧ : Idx → Val`. **Every scheduling, tier, NoC, and sync detail erases to identity:**

| Blackhole IR Op | Lifted `Idx → Val` Denotation | Erased Schedule Mechanics |
|---|---|---|
| `copy(src, to?, route?, d=, where=)` | `⟦src⟧` (slice write: `λ i. if i ∈ sl ∧ where then ⟦src⟧(map(i)) else ⟦old⟧(i)`) | DRAM/L1/NoC, `d=`, `rect`, `all_cores`, `Send`, `Gather`, `LINK`, `barrier` |
| `A(x, T=)` / `B(x, T=)` / `b.T()` | `⟦x⟧` (or swapped `(r, c) → (c, r)` if `T=1`) | `UNPACK0`/`UNPACK1`, `MOVD2A/B`, `MOVB2A`, `tileize`, bank flip-flops, `release=` |
| `D(x)` (from `L1`/`A`/`B`) | `⟦x⟧` (with broadcast index projection if `bcast=`) | `UNPACK_TO_DEST`, `MOVA2D`, `MOVB2D`, `at=`, `d=` |
| `empty(shape)` | `λ i. ⊥` (fold identity: `0` for `mm`/`elw`, `-∞` for `gmpool`) | `ZEROACC`, `DstRowValid` |
| `mm(acc, a, b, p=)` | `λ (ta, tb, r, c). ⟦acc⟧(ta, tb, r, c) + Σ_{k=0}^{15} ⟦b⟧(tb, r, k) · ⟦a⟧(ta, k, c)` | Fidelity phases `p=` (tracked in Layer C) |
| `gmpool(acc, a, b)` | `λ (t, 0, c). max(⟦acc⟧(t, 0, c), max_{k=0}^{15} scale(⟦a⟧(t, k, c), ⟦b⟧(t, 0, k)))` | `GMPOOL` row mechanics |
| `elw(op, a, b, acc=)` | `λ i. op(⟦a⟧(i), ⟦b⟧(i))` (+ `⟦acc⟧(i)` if `acc`) | `ELWADD`/`ELWSUB`/`ELWMUL` |
| `D(expr)` / `.sum()` / `.max()` | Pointwise `⟦expr⟧(i)` / `Σ_{j ∈ ax} ⟦d⟧(i, j)` / `max_{j ∈ ax} ⟦d⟧(i, j)` | 8-`LReg` regalloc, `SFPMAD`, `on(PACK)`, `SFPTRANSP`/`SFPSWAP` |
| `sfpmacro(d, words, spec=)` | `⟦decode(words)⟧` (decoded directly from `tt.SFP*`; checked against `spec`) | 4-subunit `SFPLOADMACRO` pipeline timing |
| `pack(d, to?, relu=, add=, mask=, fill=)` | `λ i. (⟦to⟧(i) if add else 0) + (relu(⟦d⟧(i)) if i ∈ mask else fill)` | `PACR`, `untileize`, `l1_acc`, format cast (tracked in Layer C) |
| `for i in loop(lo, hi, step)` | Disjoint slice writes → `λ idx. body(i(idx))`; accumulations → `Σ_i` / `max_i` / `Nat.fold` | Unrolling, double-buffering, `MOP`/`REPLAY`, `FW_STREAM` |
| `@kernel(cores=N)` + `with on(mask):` | Disjoint union over cores `λ idx. ⟦out_{owner(idx)}⟧(idx)` | Core count, `ROW_269` skew, 1D vs 2D grid, tail-shrunk rects |
| `@jit` `CommandGraph` | Pure function composition `⟦k_n⟧ ∘ ... ∘ ⟦k_1⟧` | Kernel boundaries, fusion/splitting, L1 intermediate lifetimes |

---

## 4. Schedule-Independent Equivalence Checking (Layer B)

Once both sides live in `Idx → Val`, proving `∀ idx ∈ out_shape, lift(impl)(idx) = spec(idx)` (for all symbolic inputs and dynamic bounds such as `pos < max_ctx`) uses **4 schedule-independent rules** checked in Lean:

1. **Index & layout normalization:** Reduce composed views (`reshape`, `permute`, tiled `(t, r, c) ↔ (row, col)`, `ROW_MAJOR` vs `TILED`, and `pack_map`) to canonical logical coordinates.
2. **Bijection reindexing (outputs & reductions):**
   - Output writes across `(cores × outer_loops × tiles)` form a **bijection** onto `out_shape` (derived arithmetically from `axis` / `grid_2d`).
   - Nested reduction loops (`Σ_o Σ_i Σ_{k=0..15}`) reindex **bijectively** onto the spec's reduction domain `Σ_K` (associativity + commutativity of `+` and `max`).
3. **Pointwise algebraic identity:** After `copy`/`A`/`B`/`D`/`pack` erase, fused lane formulas match term-for-term.
4. **Fixed library of pre-proved structural identities (`TensorLaws.lean`):**
   - **Online softmax recurrence:** `(m, l, o)` single-pass fold = standard 2-pass `exp(s - max) / sum(exp(s - max))` (by induction over symbolic `pos`, covering KV ring wraparound `(pos + ctx - back) % ctx`).
   - **Slab accumulation:** `l1_acc` across K-slabs = single `Σ_K`.
   - **Packer transforms:** `pack(relu=True)` = `max(0, x)`; `pack(mask, fill)` = padded tensor.
   - **Ring convolution (`sconv`):** Circular 4-tap buffer indexing at `(pos + 4 - k) & 3` = causal 4-tap history.

### Untrusted Bridge Witness (`tinybh/bridge.py`)
For a `@jit` model graph, the LLM supplies a small `Bridge` witness:
- **Cutpoints:** Maps each kernel (or fused group of kernels) to its corresponding `SpecTensor` node(s).
- **Storage bindings:** Links physical inputs/weights/state (with `pack_map` and `codec`) to `SpecTensor` inputs.
- **Bijection & rewrite hints:** Names the `axis` partition and any structural lemma from the fixed library above.

Lean checks every cutpoint locally and composes them by transitivity into a single whole-model theorem.

---

## 5. Static Blackhole Non-IEEE Error Calculus (Layer C)

Blackhole silicon does not follow IEEE 754 (fidelity-phase mantissa truncation, denormal flush-to-zero, lane exponent alignment, `SFPARECIP` seed table, `SFPLUTFP32`, `BFP4`/`BFP8` shared exponents). Rather than comparing against an IEEE CPU run, Layer C walks the **same lifted DAG** with Blackhole's exact hardware error rules (building on `Reciprocal.lean` and `Normalization.lean`):

### Per-Op Silicon Error Primitives
Every hardware op maps input `(range [lo, hi], abs_err δ, rel_err ρ)` to output bounds:
- **Weight codecs (`BFP4`/`BFP8`/`BF16`/`FP8`):** Exact decoded-weight error against the reference (zero when the spec is defined over the quantized checkpoint values).
- **FPU `mm` / `elw` (`p=1..4`):** Captures both fidelity-phase truncation (`p < 4`) and Dst accumulation / lane-alignment cancellation:
  $$\varepsilon_{\text{dot}} \le \sum_k \bigl(|a_k|\varepsilon_{b,k} + |b_k|\varepsilon_{a,k} + \varepsilon_{a,k}\varepsilon_{b,k}\bigr) + \gamma_{\text{BH}}(p, K, \text{dst\_fmt}) \sum_k |a_k||b_k|$$
- **SFPU (`LaneExpr` + `*_fast` + `sfpmacro`):** FP32 ULP for `SFPMAD`/ALU; proved worst-case `(δ, ρ)` over `[lo, hi]` for `arecip`/`recip` (`Reciprocal.lean`: seed `≤ 183/32768`, 2-step cubic `(183/32768)^3`), `lut6`, `tanh_fast`, `sigmoid_fast`, `silu_fast`, `exp_fast`, `rsqrt_fast`.
- **Packer (`F32 → BF16`/`BFP8`/`BFP4`, `l1_acc`):** Exact per-pack rounding bound (`≤ 2^{-8}|x|` for BF16).

### Whole-Model Propagation Without Exponential Blowup
- **Contractions & explicit caps:** Normalization layers (`RMSNorm`, `softmax ∈ [0, 1]`) and explicit caps (`clip(sqrt(512))`, `tanh(g / 4)`, `tanh(u / 25)`) reset activation ranges and bound local Jacobians at every layer.
- **First-order affine error forms:** Track `ŷ = y + Σ_i c_i e_i + r` (first-order linear sensitivity + rigorous higher-order remainder `r`) so correlated errors across residual paths `x + f(x)` do not suffer naive interval blowup.
- **Discrete decision margin theorem (`route_topk8`, `next_token`):**
  > If $|s_{\text{BH}} - s_{\text{spec}}| \le \varepsilon$ for every score, and the gap between rank-$k$ and rank-$(k+1)$ exceeds $2\varepsilon$, the selected experts / output token are **guaranteed identical**.

### Offline Error Ledger (Per-Cutpoint Report)
For every cutpoint in a `@jit` model, the offline checker reports:
- `proved_bound` — certified `max_abs_err` given upstream bounds and hardware precision settings.
- `attribution` — breakdown by error source (`codec`, `p=3`, `*_fast` LUT, `BF16` pack/`l1_acc`, `upstream`).
- `margin` — `gap / (2ε)` for every router top-k and vocab argmax.

---

## 6. Resource Safety (Layer A) & Binary Validation (Layer D)

- **Layer A (Zero-Hang Safety — already defined in [SPEC.md §1c](SPEC.md#1c-zero-hang-safety-rules-impossible-to-hang-the-card)):**
  - `Banks.lean` (done): Compositional `SrcA`/`SrcB` ownership across arbitrary finite loops.
  - `Sync.lean`: Local SPSC edge progress theorem (forward edge or credit `d ≥ 1`) + 4-bit semaphore overflow (`≤ 15`) + group-uniform multicast + symmetric `Send`/`Gather`/`LINK`.
  - `Dst.lean`: 1,024-bit `adj16`/`adj32`/`adj32_noswizzle` physical rows, 3-state `uninitialized | empty | live(dtype)`, valid-bit seeding, cross-client `ZEROACC`/write-port exclusion.
  - `Memory.lean`: L1 initialization (no version-0 scratch reads), `value_range=(lo, hi)` indirect-index bounds, matching `layout` (`TILED`/`ROW_MAJOR`), per-core `l1_limit[core_id]`, unique & complete output coverage.
- **Layer D (Translation Validation — `Decode.lean`):**
  - Independently decodes emitted `sfpmacro` `tt.SFP*` words against `spec=`, and validates lowered `MOP`/`REPLAY`, config diffs, semaphore streams, and RV32 `Sym` control against the Surface B IR.

---

## 7. Incremental Formalization Milestones

- **Phase F0 — `SpecTensor` & 1:1 Lift:** Implement `tinybh/spec.py` (~150 LOC, `SpecTensor` → Lean `Spec.Expr`) and `tinybh/lift.py` (mechanical `BlackholeIR → Spec.Expr` lift over Surface B IR).
- **Phase F1 — Resource Safety Proofs:** Finish `Sync.lean`, `Dst.lean`, and `Memory.lean` (replacing per-kernel `Qkv.lean` with general `axis`-based coverage).
- **Phase F2 — First End-to-End Model Cutpoint (Inkling QKV):** Write `specs/inkling.py` QKV in `SpecTensor`, check `lift(qkv_project) == spec` in `Equiv.lean` (generalizing `GemvCheck.lean`), and attach Layer C 3-phase FPU error bounds.
- **Phase F3 — Full Inkling Decode Step & Error Ledger:** Extend `Equiv.lean` + `Error.lean` with the online-softmax, `sconv`, and top-8 margin lemmas; verify `qkv → kv_attend → route_topk8 → moe_up/down → unembed → next_token` offline with full per-layer error attribution.
- **Phase F4 — Lowering Decoder (`Decode.lean`):** Add independent decoding of `sfpmacro` raw `tt.SFP*` words and translation validation of lowered Tensix/RV32 binaries.
