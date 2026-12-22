import Blackhole.Spec.Tensor

/-
General algebraic & structural laws over `Blackhole.Spec.Expr`.

Demonstrates that the ~15-op `Tensor` IR (model- and hardware-agnostic)
cleanly captures 2D matmul, transpose/reshape/pad/shrink laws, gather/index,
and exact rational reductions (`evalRat`) without model-specific ASTs.
-/
namespace Blackhole.Spec.Laws
open Blackhole.Spec Blackhole.Semantics

/-- Reshape followed by reshaping back to the original shape is the identity for any in-bounds index. -/
theorem eval_reshape_inv {V : Type} (ops : MathOps V) (env : Nat → Nat → V)
    (e : Expr) (s' : Shape) (hprod : shapeProd e.shape = shapeProd s')
    (idx : Idx) (hib : inBounds e.shape idx) :
    Expr.eval ops env (.reshape (.reshape e s') e.shape) idx = Expr.eval ops env e idx := by
  simp only [Expr.eval, Expr.shape]
  have hlt : flattenIdx e.shape idx < shapeProd s' := hprod ▸ flattenIdx_lt hib
  rw [flattenIdx_unflattenIdx s' hlt, unflattenIdx_flattenIdx hib]

/-- 2D transpose `(permute e [1, 0])` is an involution on any 2D tensor expression. -/
theorem eval_transpose2d_inv {V : Type} (ops : MathOps V) (env : Nat → Nat → V)
    (e : Expr) (M N : Nat) (hsh : e.shape = [M, N]) (i j : Nat) :
    Expr.eval ops env (.permute (.permute e [1, 0]) [1, 0]) [i, j] = Expr.eval ops env e [i, j] := by
  have hsh1 : (Expr.permute e [1, 0]).shape = [N, M] := by simp [Expr.shape, hsh]
  simp only [Expr.eval, hsh1, hsh]
  rfl

/-- Leading-axis `index` (`T.take(ids, axis=0)`) evaluates to `T[ids[i], j]` with zero one-hot expansion. -/
theorem evalInt_take_axis0_2d (env : Nat → Nat → Int) (E D K : Nat)
    (i j : Nat) :
    let T := Expr.param 0 [E, D] .bf16
    let ids := Expr.param 1 [K] .int32
    Expr.evalInt env (.index T 0 ids) [i, j] = env 0 ((env 1 i).toNat * D + j) := by
  simp [Expr.eval, Expr.shape, intOps, flattenIdx, shapeProd]

/-- Shrink cancels Pad on any 1D tensor when coordinates stay within `[0, N)`. -/
theorem eval_shrink_pad_1d {V : Type} (ops : MathOps V) (env : Nat → Nat → V)
    (e : Expr) (N lo hi i : Nat) (hsh : e.shape = [N]) (hi_lt : i < N) :
    Expr.eval ops env (.shrink (.pad e [(lo, lo + N + hi)]) [(lo, N)]) [i] =
      Expr.eval ops env e [i] := by
  simp only [Expr.eval, hsh, shrinkIdx, inPadBounds, unpadIdx]
  have h1 : lo ≤ i + lo ∧ i + lo < lo + N := by omega
  simp [h1]

/-- General 2D Matmul `(A[M,K] @ B[K,N])` in tinygrad's primitive decomposition
    `(A.reshape(M,1,K) * B.reshape(1,K,N).permute(0,2,1)).permute(2,0,1).reduce(add, 1)`
    evaluates to the exact dot product `∑ k < K, A[m, k] * B[k, n]` for every `m < M, n < N`. -/
theorem evalInt_matmul2d (env : Nat → Nat → Int) (M K N : Nat)
    (hM : 0 < M) (hK : 0 < K) (hN : 0 < N) (m n : Nat) (hm : m < M) (hn : n < N) :
    let A := Expr.param 0 [M, K] .bf16
    let B := Expr.param 1 [K, N] .bf16
    let A' := Expr.reshape A [M, 1, K]
    let B' := Expr.permute (Expr.reshape B [1, K, N]) [0, 2, 1]
    let prod := Expr.binary .mul A' B'
    let mm := Expr.reduce .add 1 (Expr.permute prod [2, 0, 1])
    mm.evalInt env [m, n] = sumInt K (fun k => env 0 (m * K + k) * env 1 (k * N + n)) := by
  dsimp only
  have hAs : (Expr.reshape (.param 0 [M, K] .bf16) [M, 1, K]).shape = [M, 1, K] := rfl
  have hBs : (Expr.permute (.reshape (.param 1 [K, N] .bf16) [1, K, N]) [0, 2, 1]).shape = [1, N, K] := rfl
  have hbc : broadcastShape [M, 1, K] [1, N, K] = [M, N, K] := by
    simp only [broadcastShape, List.length_cons, List.length_nil, Nat.max_self, Nat.sub_self,
               List.replicate, List.nil_append, List.zipWith_cons_cons, List.zipWith_nil_left]
    have h1 : max M 1 = M := by omega
    have h2 : max 1 N = N := by omega
    simp [h1, h2]
  have hps : (Expr.binary .mul (.reshape (.param 0 [M, K] .bf16) [M, 1, K])
               (.permute (.reshape (.param 1 [K, N] .bf16) [1, K, N]) [0, 2, 1])).shape = [M, N, K] := by
    change broadcastShape _ _ = [M, N, K]
    rw [hAs, hBs]
    exact hbc
  have hperm_s : (Expr.permute (.binary .mul (.reshape (.param 0 [M, K] .bf16) [M, 1, K])
                   (.permute (.reshape (.param 1 [K, N] .bf16) [1, K, N]) [0, 2, 1])) [2, 0, 1]).shape = [K, M, N] := by
    simp only [Expr.shape]
    rw [show broadcastShape [M, 1, K] (List.map (fun a => [1, K, N].getD a 0) [0, 2, 1]) = [M, N, K] from by
      change broadcastShape [M, 1, K] [1, N, K] = [M, N, K]; exact hbc]
    rfl
  dsimp only [Expr.evalInt, Expr.eval]
  rw [hperm_s]
  simp only [List.take_succ_cons, List.take_zero, reduceAxes]
  have hcongr : ∀ a (f g : Nat → Int), (∀ k, k < a → f k = g k) → sumInt a f = sumInt a g := by
    intro a f g hfg
    induction a with
    | zero => rfl
    | succ a ih => simp only [sumInt]; rw [ih (fun k hk => hfg k (by omega)), hfg a (by omega)]
  apply hcongr
  intro k hk
  rw [hps]
  have hinv3 : invPermuteIdx [2, 0, 1] [M, N, K].length [k, m, n] = [m, n, k] := rfl
  rw [hinv3, hAs, hBs, hbc]
  have hbiA : broadcastIdx [M, 1, K] [M, N, K] [m, n, k] = [m, 0, k] := by
    simp only [broadcastIdx, List.length_cons, List.length_nil, Nat.sub_self, List.drop_zero,
               List.zipWith_cons_cons, List.zipWith_nil_left, beq_self_eq_true, ↓reduceIte]
    by_cases hM1 : M = 1
    · subst hM1; have hm0 : m = 0 := by omega
      by_cases hK1 : K = 1
      · subst hK1
        have hk0 : k = 0 := by omega
        rw [hm0, hk0]; rfl
      · rw [hm0]; simp [hK1]
    · by_cases hK1 : K = 1
      · subst hK1
        have hk0 : k = 0 := by omega
        rw [hk0]; simp [hM1]
      · simp [hM1, hK1]
  have hbiB : broadcastIdx [1, N, K] [M, N, K] [m, n, k] = [0, n, k] := by
    simp only [broadcastIdx, List.length_cons, List.length_nil, Nat.sub_self, List.drop_zero,
               List.zipWith_cons_cons, List.zipWith_nil_left, beq_self_eq_true, ↓reduceIte]
    by_cases hN1 : N = 1
    · subst hN1; have hn0 : n = 0 := by omega
      by_cases hK1 : K = 1
      · subst hK1
        have hk0 : k = 0 := by omega
        rw [hn0, hk0]; rfl
      · rw [hn0]; simp [hK1]
    · by_cases hK1 : K = 1
      · subst hK1
        have hk0 : k = 0 := by omega
        rw [hk0]; simp [hN1]
      · simp [hN1, hK1]
  rw [hbiA, hbiB]
  have hdivA : (m * K + k) / K = m := by
    rw [Nat.mul_comm, Nat.mul_add_div hK, Nat.div_eq_of_lt hk, Nat.add_zero]
  have hmodA : (m * K + k) % K = k := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
  have hdivB : (k * N + n) / N = k := by
    rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hn, Nat.add_zero]
  have hmodB : (k * N + n) % N = n := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hn]
  have hinvB : invPermuteIdx [0, 2, 1] [1, K, N].length [0, n, k] = [0, k, n] := rfl
  simp only [Expr.shape, hinvB, flattenIdx, shapeProd, Nat.one_mul, Nat.mul_one, Nat.zero_mul,
             Nat.zero_add, Nat.add_zero, unflattenIdx, hdivA, hmodA, hdivB, hmodB, Nat.div_one]
  rfl

/-- Exact rational 1D normalization `x / sum(x)` evaluates to `env 0 i / foldNat 0 (+) N (env 0)`
    under `evalRat`, connecting `Spec.Expr` directly to `Blackhole.Normalization`. -/
theorem evalRat_normalize_1d (env : Nat → Nat → Rat) (N : Nat) (hN : 0 < N) (i : Nat) (hi : i < N) :
    let x := Expr.param 0 [N] .fp32
    let denom := Expr.reduce .add 1 x
    let out := Expr.binary .mul x (.unary .recip denom)
    let total := foldNat (0 : Rat) (· + ·) N (fun k => env 0 k)
    total ≠ 0 →
    out.evalRat env [i] = env 0 i / total := by
  dsimp only
  intro htot
  dsimp only [Expr.evalRat, Expr.eval, Expr.shape, List.take_succ_cons, List.take_zero, List.drop_succ_cons,
              List.drop_zero, reduceAxes]
  have hbc : broadcastShape [N] [] = [N] := by
    simp only [broadcastShape, List.length_cons, List.length_nil]
    have : max N 1 = N := by omega
    simp [this]
  have hbi : broadcastIdx [N] [N] [i] = [i] := by
    simp only [broadcastIdx, List.length_cons, List.length_nil, Nat.sub_self, List.drop_zero,
               List.zipWith_cons_cons, List.zipWith_nil_left]
    by_cases hN1 : N = 1
    · subst hN1
      have hi0 : i = 0 := by omega
      rw [hi0]; rfl
    · simp [hN1]
  have hsum : foldNat (0 : Rat) (· + ·) N (fun k => env 0 (flattenIdx [N] [k])) =
      foldNat (0 : Rat) (· + ·) N (fun k => env 0 k) := by
    have hfg : ∀ a (f g : Nat → Rat), (∀ k, k < a → f k = g k) →
        foldNat (0 : Rat) (· + ·) a f = foldNat (0 : Rat) (· + ·) a g := by
      intro a f g h
      induction a with
      | zero => rfl
      | succ a ih => simp only [foldNat]; rw [ih (fun k hk => h k (by omega)), h a (by omega)]
    apply hfg
    intro k _
    simp [flattenIdx, shapeProd]
  have hdrop : List.drop 1 [N] = [] := rfl
  rw [hdrop, hbc, hbi]
  simp only [ratOps, flattenIdx, shapeProd, Nat.mul_one, Nat.add_zero, htot, ↓reduceIte]
  grind

end Blackhole.Spec.Laws
