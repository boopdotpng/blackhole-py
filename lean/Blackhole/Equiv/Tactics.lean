/-
  Phase 3b: Automated `bh_equiv` proof tactic combining `simp`, `omega`, `grind`,
  and proved Blackhole tiling / reduction / algebra lemmas.
-/
import Blackhole.Equiv.Scalar
import Blackhole.Equiv.TensorSpec
import Blackhole.Equiv.KernelMath

namespace Blackhole.Equiv
open BHField

/-- Helper: simplify `((a / b) * b + a % b)` and `(a * b + c) / b` / `% b` in tile coordinate proofs. -/
theorem nat_div_mul_add_mod (a b : Nat) : a / b * b + a % b = a := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod a b

theorem nat_mul_add_div_eq {a b c : Nat} (hb : b > 0) (hc : c < b) :
    (a * b + c) / b = a := by
  rw [Nat.mul_comm, Nat.mul_add_div hb, Nat.div_eq_of_lt hc, Nat.add_zero]

theorem nat_mul_add_mod_eq {a b c : Nat} (hc : c < b) :
    (a * b + c) % b = c := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]

-- **** Structural congruence lemmas (strictly AST-decreasing, can never loop!) ****

section Congr
variable {R : Type} [BHField R]

theorem bh_add_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : add a b = add c d := by rw [h1, h2]
theorem bh_mul_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : mul a b = mul c d := by rw [h1, h2]
theorem bh_mul_comm_congr {a b c d : R} (h1 : a = d) (h2 : b = c) : mul a b = mul c d := by
  rw [h1, h2, mul_comm]
theorem bh_max_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : max a b = max c d := by rw [h1, h2]
theorem bh_neg_congr {a b : R} (h : a = b) : neg a = neg b := by rw [h]
theorem bh_recip_congr {a b : R} (h : a = b) : recip a = recip b := by rw [h]
theorem bh_exp2_congr {a b : R} (h : a = b) : exp2 a = exp2 b := by rw [h]
theorem bh_log2_congr {a b : R} (h : a = b) : log2 a = log2 b := by rw [h]
theorem bh_sqrt_congr {a b : R} (h : a = b) : sqrt a = sqrt b := by rw [h]

omit [BHField R] in
theorem bh_env_congr (env : Nat → List Nat → R) (slot : Nat) {a b : Nat} (h : a = b) :
    env slot [a] = env slot [b] := by rw [h]

end Congr

/-- Single AST-shrinking structural congruence step (never loops!). -/
macro "bh_step" : tactic =>
  `(tactic|
    first
    | (apply bh_env_congr; omega)
    | (apply sumN_congr; intro _ _)
    | (apply maxN_congr; intro _ _)
    | apply bh_add_congr
    | apply bh_mul_congr
    | apply bh_max_congr
    | apply bh_neg_congr
    | apply bh_recip_congr
    | apply bh_exp2_congr
    | apply bh_log2_congr
    | apply bh_sqrt_congr)

/-- Strictly terminating structural descent (`repeat' bh_step`) closing leaves with `rfl` / `omega` / `grind`. -/
macro "bh_close" : tactic =>
  `(tactic| (
    repeat' bh_step
    all_goals first
      | rfl
      | omega
      | (apply bh_mul_comm_congr <;> (repeat' bh_step; all_goals first | rfl | omega | grind))
      | grind
  ))

/-- Unfold Blackhole forward semantics + raw TensorSpec semantics into a pure indexed formula. -/
macro "bh_unfold" : tactic =>
  `(tactic|
    simp only [
      evalTensor, evalForwardOut, evalUnary, evalBinary, evalLaneMath, evalMathVal,
      readTiledInput, logicalToFace, faceToLogical, flatIndex, unflatIndex, bcastCoords,
      listSet, listInsert, inPadBounds,
      sliceTile, unpackTranspose, fpuMma, fpuAdd, fpuSub, fpuMulAcc,
      sfpuRowReduce, sfpuColReduce, sfpuBcast, packMask, packRelu,
      TileLayout.totalFaces,
      loopFold_add_zero, loopFold_add, loopFold_max,
      zero_add, add_zero, one_mul, mul_one, zero_mul, mul_zero,
      ofRat_zero, ofRat_one, if_same,
      List.foldl, List.length, List.take, List.drop, List.getD, List.zip, List.zipWith,
      List.map, List.append, Option.getD,
      Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul
    ])

/-- Automated algebraic + index-arithmetic equivalence solver (`bh_equiv`).
    Tries unfolding, `sumN_tile` / `maxN_tile`, `sumN_congr` + `omega`, and Lean 4.37's `grind`. -/
macro "bh_equiv" : tactic =>
  `(tactic| (
    first
    | (bh_unfold; try rfl)
    | (bh_unfold; grind)
    | (bh_unfold;
       repeat (first
         | (apply sumN_congr; intro _ _)
         | (apply maxN_congr; intro _ _)
         | congr 1);
       all_goals (try omega);
       all_goals (try rfl);
       all_goals (try grind))
  ))

end Blackhole.Equiv
