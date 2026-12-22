/-
Formal Layer-1 tile-graph structural semantics for `tinybh`.

Proves exact (zero-error) algebraic & indexing equivalences between flat
mathematical reference specs and Blackhole Layer-1 tiled/sharded/multicasted/
ring-buffered kernels:
  1. Core sharding bijection (`divmod` block distribution across `C` cores,
     e.g. 136/138-core QKV GEMV and 144-job / 138-core MoE up).
  2. Tiled BF16 weight layout (`repack_bf16`) bijection.
  3. Chunked K-loop (`o * chunk + i`) and tile-loop (`t * 256 + lane`) sum
     equivalences.
  4. Multicast (`share`) leader-to-group value invariance.
  5. 4-tap short-conv ring buffer and sliding-window KV cache slot bijections.
-/

import Blackhole.Precision

namespace Blackhole.Semantics

-- ============================================================================
-- 1. Core Sharding Bijection (`core + step * cores` with `divmod` trip counts)
-- ============================================================================

/-- Number of steps assigned to `core` when distributing `blocks` over `cores`
    (exact match to `base, more = divmod(blocks, cores)` in `examples/inkling.py`). -/
def coreSteps (blocks cores core : Nat) : Nat :=
  if core < blocks % cores then blocks / cores + 1 else blocks / cores

/-- Job index executed by `(core, step)`. -/
def coreJob (cores core step : Nat) : Nat := core + step * cores

/-- Every `(core, step)` scheduled by the kernel is strictly within `blocks`. -/
theorem coreJob_lt (blocks cores core step : Nat)
    (hc : core < cores) (hs : step < coreSteps blocks cores core) :
    coreJob cores core step < blocks := by
  unfold coreJob coreSteps at *
  have hdiv : cores * (blocks / cores) + blocks % cores = blocks := Nat.div_add_mod blocks cores
  split at hs
  · have h1 : step ≤ blocks / cores := by omega
    have h2 : step * cores ≤ (blocks / cores) * cores := Nat.mul_le_mul_right cores h1
    have hcomm : (blocks / cores) * cores = cores * (blocks / cores) := Nat.mul_comm _ _
    omega
  · have h1 : step + 1 ≤ blocks / cores := by omega
    have h2 : (step + 1) * cores ≤ (blocks / cores) * cores := Nat.mul_le_mul_right cores h1
    have h3 : (step + 1) * cores = step * cores + cores := Nat.succ_mul step cores
    have hcomm : (blocks / cores) * cores = cores * (blocks / cores) := Nat.mul_comm _ _
    omega

/-- No two distinct `(core, step)` pairs write the same output block (race-free). -/
theorem coreJob_injective (cores c1 s1 c2 s2 : Nat)
    (hc1 : c1 < cores) (hc2 : c2 < cores)
    (heq : coreJob cores c1 s1 = coreJob cores c2 s2) :
    c1 = c2 ∧ s1 = s2 := by
  unfold coreJob at heq
  have hpos : 0 < cores := by omega
  have hmod1 : (c1 + s1 * cores) % cores = c1 := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc1]
  have hmod2 : (c2 + s2 * cores) % cores = c2 := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc2]
  have hc : c1 = c2 := by rw [← hmod1, heq, hmod2]
  subst hc
  have hmul : s1 * cores = s2 * cores := by omega
  have hs : s1 = s2 := Nat.eq_of_mul_eq_mul_right hpos hmul
  exact ⟨rfl, hs⟩

/-- Every block `j < blocks` is covered by `(j % cores, j / cores)`. -/
theorem coreJob_surjective (blocks cores j : Nat)
    (hcores : 0 < cores) (hj : j < blocks) :
    let core := j % cores
    let step := j / cores
    core < cores ∧ step < coreSteps blocks cores core ∧ coreJob cores core step = j := by
  dsimp only
  have hc : j % cores < cores := Nat.mod_lt j hcores
  have hjob : j % cores + (j / cores) * cores = j := by
    rw [Nat.add_comm, Nat.mul_comm]; exact Nat.div_add_mod j cores
  refine ⟨hc, ?_, hjob⟩
  unfold coreSteps
  have hdiv_b : cores * (blocks / cores) + blocks % cores = blocks := Nat.div_add_mod blocks cores
  have hdiv_j : cores * (j / cores) + j % cores = j := Nat.div_add_mod j cores
  split
  · case isTrue hlt =>
    have h1 : ¬ (blocks / cores + 1 ≤ j / cores) := by
      intro hge
      have h2 : cores * (blocks / cores + 1) ≤ cores * (j / cores) := Nat.mul_le_mul_left cores hge
      have h3 : cores * (blocks / cores + 1) = cores * (blocks / cores) + cores := Nat.mul_succ _ _
      have hmod_lt : blocks % cores < cores := Nat.mod_lt blocks hcores
      omega
    omega
  · case isFalse hge_mod =>
    have h1 : ¬ (blocks / cores ≤ j / cores) := by
      intro hge
      have h2 : cores * (blocks / cores) ≤ cores * (j / cores) := Nat.mul_le_mul_left cores hge
      omega
    omega

-- ============================================================================
-- 2. Tiled BF16 Weight Layout (`repack_bf16`) Bijection
-- ============================================================================

/-- Maps a tiled coordinate `(block, face, ni)` back to logical output row `n`. -/
def tileRow (faces block face ni : Nat) : Nat :=
  block * (16 * faces) + face * 16 + ni

/-- Maps a logical output row `n` to `(block, face, ni)`. -/
def untileRow (faces n : Nat) : Nat × Nat × Nat :=
  (n / (16 * faces), (n / 16) % faces, n % 16)

/-- `tileRow` is the exact left inverse of `untileRow`. -/
theorem tileRow_untileRow (faces n : Nat) :
    let (b, f, ni) := untileRow faces n
    tileRow faces b f ni = n := by
  unfold untileRow tileRow
  dsimp only
  have h1 : (n / 16) * 16 + n % 16 = n := by rw [Nat.mul_comm]; exact Nat.div_add_mod n 16
  have h2 : ((n / 16) / faces) * faces + (n / 16) % faces = n / 16 := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod (n / 16) faces
  have h3 : n / (16 * faces) = (n / 16) / faces := Nat.div_div_eq_div_mul n 16 faces |>.symm
  rw [h3]
  have h4 : ((n / 16) / faces) * (16 * faces) + ((n / 16) % faces) * 16
      = (((n / 16) / faces) * faces + (n / 16) % faces) * 16 := by
    rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm faces 16]
  omega

/-- Logical-to-tiled `repack_bf16` index lookup is identical to direct matrix lookup. -/
def repackBf16 {α : Type} (W : Nat → Nat → α) (faces : Nat)
    (block kf face ki ni : Nat) : α :=
  W (tileRow faces block face ni) (kf * 16 + ki)

theorem repackBf16_eq {α : Type} (W : Nat → Nat → α) (faces n k : Nat) :
    let (b, f, ni) := untileRow faces n
    repackBf16 W faces b (k / 16) f (k % 16) ni = W n k := by
  unfold repackBf16
  dsimp only
  have hr := tileRow_untileRow faces n
  dsimp only at hr
  have hk : (k / 16) * 16 + k % 16 = k := by rw [Nat.mul_comm]; exact Nat.div_add_mod k 16
  rw [hr, hk]

-- ============================================================================
-- 3. Chunked & Tiled Reduction Equivalences (exact algebraic sum invariance)
-- ============================================================================

/-- Exact integer sum over `0..n-1`. -/
def sumInt (n : Nat) (f : Nat → Int) : Int :=
  match n with
  | 0 => 0
  | k + 1 => sumInt k f + f k

theorem sumInt_congr {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumInt, sumInt, ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumInt_add (a b : Nat) (f : Nat → Int) :
    sumInt (a + b) f = sumInt a f + sumInt b (fun i => f (a + i)) := by
  induction b with
  | zero => simp [sumInt]
  | succ m ih =>
    change sumInt ((a + m) + 1) f = sumInt a f + sumInt (m + 1) (fun i => f (a + i))
    simp only [sumInt, ih]
    omega

/-- Splitting a reduction of length `outer * inner` into nested loops
    `∑_{o < outer} ∑_{i < inner} f (o * inner + i)` is algebraically exact. -/
theorem nested_sumInt_eq (outer inner : Nat) (f : Nat → Int) :
    sumInt outer (fun o => sumInt inner (fun i => f (o * inner + i))) =
    sumInt (outer * inner) f := by
  induction outer with
  | zero => simp [sumInt]
  | succ o ih =>
    simp only [sumInt, ih, Nat.succ_mul, sumInt_add]

/-- 3-level nested reduction (`o * chunk * 16 + i * 16 + ki`) as used by Blackhole GEMV. -/
theorem gemv_k_loop_eq (nOuter chunk : Nat) (f : Nat → Int) :
    sumInt nOuter (fun o =>
      sumInt chunk (fun i =>
        sumInt 16 (fun ki => f ((o * chunk + i) * 16 + ki))))
    = sumInt (nOuter * chunk * 16) f := by
  have h1 : (fun o => sumInt chunk (fun i => sumInt 16 (fun ki => f ((o * chunk + i) * 16 + ki))))
      = (fun o => sumInt (chunk * 16) (fun j => f (o * (chunk * 16) + j))) := by
    funext o
    have h := nested_sumInt_eq chunk 16 (fun j => f (o * (chunk * 16) + j))
    rw [← h]
    congr 1; funext i; congr 1; funext ki
    have hidx : (o * chunk + i) * 16 + ki = o * (chunk * 16) + (i * 16 + ki) := by
      rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    rw [hidx]
  rw [h1, nested_sumInt_eq nOuter (chunk * 16) f, Nat.mul_assoc]

-- ============================================================================
-- 4. Multicast (`share`) Invariance
-- ============================================================================

/-- A multicast group delivers the leader's tile unchanged to every participating core. -/
def mcastDeliver {α : Type} (dramRead : Nat → α) (leader : Nat) (_me : Nat) : α :=
  dramRead leader

theorem mcast_invariance {α : Type} (dramRead : Nat → α) (leader c1 c2 : Nat) :
    mcastDeliver dramRead leader c1 = mcastDeliver dramRead leader c2 := rfl

-- ============================================================================
-- 5. Ring Buffer (4-tap SConv) & Sliding-Window KV Cache Indexing Bijections
-- ============================================================================

/-- 4-row ring slot written at step `pos` is `pos % 4`.
    Reading `(pos + (4 - k)) % 4` for `k ∈ {1, 2, 3}` retrieves the exact slot
    written at step `pos - k` for all `pos ≥ k`. -/
theorem sconv_ring_slot_eq (pos k : Nat) (hk1 : 1 ≤ k) (hk3 : k ≤ 3) (hpos : k ≤ pos) :
    (pos + (4 - k)) % 4 = (pos - k) % 4 := by
  have h : pos + (4 - k) = (pos - k) + 4 := by omega
  rw [h, Nat.add_mod_right]

/-- Sliding-window KV cache slot written at `pos` is `pos % ctx`.
    Reading `(pos + ctx - back) % ctx` for `back ≤ min pos (ctx - 1)` retrieves
    the exact slot written at `pos - back`. -/
theorem swa_cache_slot_eq (ctx pos back : Nat) (hback_pos : back ≤ pos) (hback_ctx : back < ctx) :
    (pos + ctx - back) % ctx = (pos - back) % ctx := by
  have h : pos + ctx - back = (pos - back) + ctx := by omega
  rw [h, Nat.add_mod_right]

-- ============================================================================
-- 6. Kernel Refinement Specification
-- ============================================================================

/-- A Layer-1 kernel refines a mathematical reference spec when:
    (a) its exact-arithmetic tiled/sharded execution equals `spec` on every coordinate, and
    (b) its data-movement pipeline error budget is within the caller's tolerance `maxErrUnits`. -/
structure KernelRefinement {Idx Val : Type}
    (spec implExact : Idx → Val)
    (steps : List Precision.GraphStep)
    (maxErrUnits : Nat) : Prop where
  exact_eq : ∀ idx, implExact idx = spec idx
  err_ok   : Precision.pipelineErrUnits steps ≤ maxErrUnits

end Blackhole.Semantics
