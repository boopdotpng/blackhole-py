/-
  Phase 3b: Automated `bh_close` / `bh_equiv` proof tactics combining `simp`, `omega`,
  backtracking commutative congruence, `split`, `grind`, and proved Blackhole tiling / reduction lemmas.
-/
import Lean
import Blackhole.Equiv.Scalar
import Blackhole.Equiv.TensorSpec
import Blackhole.Equiv.KernelMath

namespace Blackhole.Equiv
open BHField Lean Elab Tactic

/-- Helper: simplify `((a / b) * b + a % b)` and `(a * b + c) / b` / `% b` in tile coordinate proofs. -/
theorem nat_div_mul_add_mod (a b : Nat) : a / b * b + a % b = a := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod a b

theorem nat_mul_add_div_eq {a b c : Nat} (hb : b > 0) (hc : c < b) :
    (a * b + c) / b = a := by
  rw [Nat.mul_comm, Nat.mul_add_div hb, Nat.div_eq_of_lt hc, Nat.add_zero]

theorem nat_mul_add_mod_eq {a b c : Nat} (hc : c < b) :
    (a * b + c) % b = c := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]

theorem nat_mul_add_mod_dvd {a m c b : Nat} (hd : m % b = 0) :
    (a * m + c) % b = c % b := by
  rw [Nat.add_mod, Nat.mul_mod, hd, Nat.mul_zero, Nat.zero_mod, Nat.zero_add, Nat.mod_mod]

-- **** Structural & Commutative Congruence Lemmas ****

section Congr
variable {R : Type} [BHField R]

theorem bh_add_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : add a b = add c d := by rw [h1, h2]
theorem bh_add_comm_congr {a b c d : R} (h1 : a = d) (h2 : b = c) : add a b = add c d := by
  rw [h1, h2, add_comm]
theorem bh_mul_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : mul a b = mul c d := by rw [h1, h2]
theorem bh_mul_comm_congr {a b c d : R} (h1 : a = d) (h2 : b = c) : mul a b = mul c d := by
  rw [h1, h2, mul_comm]
theorem bh_max_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : max a b = max c d := by rw [h1, h2]
theorem bh_max_comm_congr {a b c d : R} (h1 : a = d) (h2 : b = c) : max a b = max c d := by
  rw [h1, h2, max_comm]
theorem bh_neg_congr {a b : R} (h : a = b) : neg a = neg b := by rw [h]
theorem bh_recip_congr {a b : R} (h : a = b) : recip a = recip b := by rw [h]
theorem bh_exp2_congr {a b : R} (h : a = b) : exp2 a = exp2 b := by rw [h]
theorem bh_log2_congr {a b : R} (h : a = b) : log2 a = log2 b := by rw [h]
theorem bh_sqrt_congr {a b : R} (h : a = b) : sqrt a = sqrt b := by rw [h]
theorem bh_lt_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : lt a b = lt c d := by rw [h1, h2]
theorem bh_eq_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : eq a b = eq c d := by rw [h1, h2]
omit [BHField R] in
theorem bh_bool_ite_congr {p q : Bool} {a b c d : R}
    (hp : p = q) (ht : a = c) (hf : b = d) :
    (if p = true then a else b) = (if q = true then c else d) := by rw [hp, ht, hf]

omit [BHField R] in
theorem bh_env_congr (env : Nat → List Nat → R) (slot : Nat) {a b : Nat} (h : a = b) :
    env slot [a] = env slot [b] := by rw [h]

omit [BHField R] in
theorem bh_ite_congr {p q : Prop} [Decidable p] [Decidable q] {a b c d : R}
    (hp : p ↔ q) (ht : p → a = c) (hf : ¬ p → b = d) :
    (if p then a else b) = (if q then c else d) := by
  by_cases h : p
  · have hq : q := hp.mp h
    simp [h, hq, ht h]
  · have hq : ¬ q := fun x => h (hp.mpr x)
    simp [h, hq, hf h]

end Congr

/-- Close a `Nat` index equality (including nested `if` and multi-dimensional tensor div/mod).
    Uses `simp (discharger := omega)` with `nat_mul_add_div_eq` / `nat_mul_add_mod_eq` / `nat_mul_add_mod_dvd` /
    `Nat.div_eq_of_lt` / `Nat.mod_eq_of_lt` to collapse 5D tensor index chains before calling `omega`! -/
macro "bh_nat" : tactic =>
  `(tactic| (first
    | omega
    | ((try simp (discharger := omega) only [
          nat_mul_add_div_eq, nat_mul_add_mod_eq, nat_mul_add_mod_dvd,
          Nat.div_eq_of_lt, Nat.mod_eq_of_lt,
          Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul]);
       first | omega | ((repeat split) <;> omega))))

/-- Bounded-fuel head-directed backtracking structural + commutative equivalence closer.
    Handles arbitrary `BHField` ASTs, `sumN`/`maxN` binders, `env` flat indices with
    div/mod/if-splitting, and commuted `add`/`mul`/`max` operands without ever looping. -/
private def bhCloseAux : Nat → TacticM Unit
  | 0 => throwError "bh_close: recursion fuel exhausted"
  | fuel + 1 => do
    let goalType ← getMainTarget
    if let some (eqTy, lhs, rhs) := goalType.eq? then
      -- Syntactic reflexivity check (zero `whnf` unfolding, never hits `maxRecDepth`)
      if lhs == rhs then
        evalTactic (← `(tactic| rfl))
        return
      -- Direct `Nat`/`Int` equality leaf (NEVER run `bh_nat` on `R`-typed AST nodes!)
      if eqTy.isConstOf ``Nat || eqTy.isConstOf ``Int then
        evalTactic (← `(tactic| bh_nat))
        return
      let lHead := lhs.getAppFn
      let rHead := rhs.getAppFn
      -- Fast `env` leaf closer: `env slot [a] = env slot [b]`
      if lHead.isFVar && lHead == rHead then
        let savedEnv ← saveState
        try
          evalTactic (← `(tactic| (apply bh_env_congr; bh_nat)))
          return
        catch _ => restoreState savedEnv
      -- Binder congruences (`sumN`, `maxN`) including Fubini swaps & tiling reassociation
      if lHead.isConstOf ``sumN || rHead.isConstOf ``sumN then
        let savedSum ← saveState
        try
          evalTactic (← `(tactic| (apply sumN_congr; intro _ _)))
          bhCloseAux fuel
          return
        catch _ => restoreState savedSum
        for tileLem in [``sumN_tile_congr, ``sumN_untile_congr] do
          let savedTile ← saveState
          try
            let id := mkIdent tileLem
            evalTactic (← `(tactic| (apply $id (by omega); intro _ _ _ _)))
            bhCloseAux fuel
            return
          catch _ => restoreState savedTile
        let savedTile3 ← saveState
        try
          evalTactic (← `(tactic| (apply sumN_tile3_congr (by omega); intro _ _ _ _ _ _)))
          bhCloseAux fuel
          return
        catch _ => restoreState savedTile3
        for swapLem in [``sumN_swap, ``sumN_swap3_rev, ``sumN_swap3_rotL, ``sumN_swap3_rotR] do
          let savedSwap ← saveState
          try
            let id := mkIdent swapLem
            evalTactic (← `(tactic| (rw [$id:term]; apply sumN_congr; intro _ _)))
            bhCloseAux fuel
            return
          catch _ => restoreState savedSwap
      if lHead.isConstOf ``maxN || rHead.isConstOf ``maxN then
        let savedMax ← saveState
        try
          evalTactic (← `(tactic| (apply maxN_congr; intro _ _)))
          bhCloseAux fuel
          return
        catch _ => restoreState savedMax
        let savedMaxSwap ← saveState
        try
          evalTactic (← `(tactic| (rw [maxN_swap]; apply maxN_congr; intro _ _)))
          bhCloseAux fuel
          return
        catch _ => restoreState savedMaxSwap
      -- Head-directed unary congruences
      for (fnName, lem) in [(``BHField.neg, ``bh_neg_congr), (``BHField.recip, ``bh_recip_congr),
                            (``BHField.exp2, ``bh_exp2_congr), (``BHField.log2, ``bh_log2_congr), (``BHField.sqrt, ``bh_sqrt_congr)] do
        if lHead.isConstOf fnName && rHead.isConstOf fnName then
          let saved ← saveState
          try
            let id := mkIdent lem
            evalTactic (← `(tactic| apply $id))
            bhCloseAux fuel
            return
          catch _ => restoreState saved
      -- Head-directed binary congruences with clean backtracking to commutative variant
      for (fnName, direct, comm) in [(``BHField.add, ``bh_add_congr, ``bh_add_comm_congr),
                                     (``BHField.mul, ``bh_mul_congr, ``bh_mul_comm_congr),
                                     (``BHField.max, ``bh_max_congr, ``bh_max_comm_congr)] do
        if lHead.isConstOf fnName && rHead.isConstOf fnName then
          let saved ← saveState
          try
            let id := mkIdent direct
            evalTactic (← `(tactic| apply $id))
            let gs ← getGoals
            for g in gs do
              setGoals [g]
              bhCloseAux fuel
            setGoals []
            return
          catch _ => restoreState saved
          let saved2 ← saveState
          try
            let id := mkIdent comm
            evalTactic (← `(tactic| apply $id))
            let gs ← getGoals
            for g in gs do
              setGoals [g]
              bhCloseAux fuel
            setGoals []
            return
          catch _ => restoreState saved2
      -- Value-level `Bool` & `Prop` conditional congruences (only when both sides are `ite`)
      if lHead.isConstOf ``ite && rHead.isConstOf ``ite then
        let savedBIte ← saveState
        try
          evalTactic (← `(tactic| (apply bh_bool_ite_congr)))
          let gs ← getGoals
          match gs with
          | [gp, gt, gf] =>
            setGoals [gp]
            let ok ← (do
              for lem in [``bh_lt_congr, ``bh_eq_congr] do
                let s ← saveState
                try
                  let id := mkIdent lem
                  evalTactic (← `(tactic| apply $id))
                  let cgs ← getGoals
                  for g in cgs do setGoals [g]; bhCloseAux fuel
                  setGoals []
                  return true
                catch _ => restoreState s
              return false)
            if !ok then
              restoreState savedBIte
            else
              setGoals [gt]; bhCloseAux fuel
              setGoals [gf]; bhCloseAux fuel
              setGoals []
              return
          | _ => restoreState savedBIte
        catch _ => restoreState savedBIte
        let savedIte ← saveState
        try
          evalTactic (← `(tactic| (apply bh_ite_congr)))
          let gs ← getGoals
          match gs with
          | [gp, gt, gf] =>
            setGoals [gp]; evalTactic (← `(tactic| (first | (constructor <;> intro _ <;> bh_nat) | (simp only [decide_eq_true_eq, Bool.and_eq_true, Bool.or_eq_true]; constructor <;> intro _ <;> bh_nat))))
            setGoals [gt]; evalTactic (← `(tactic| (intro _; simp only [decide_eq_true_eq, Bool.and_eq_true, Bool.or_eq_true] at *))); bhCloseAux fuel
            setGoals [gf]; evalTactic (← `(tactic| (intro _; simp only [decide_eq_true_eq, Bool.and_eq_true, Bool.or_eq_true, not_and, Nat.not_lt, Nat.not_le] at *))); bhCloseAux fuel
            setGoals []
            return
          | _ => restoreState savedIte
        catch _ => restoreState savedIte
    -- Unreachable branch check (`exfalso; omega`) — only reached after structural congruence fails
    let savedContra ← saveState
    try
      evalTactic (← `(tactic| (exfalso; simp only [decide_eq_true_eq, decide_eq_false_iff_not, Bool.and_eq_true, Bool.and_eq_false_iff, Bool.or_eq_true, Bool.or_eq_false_iff, not_and, Nat.not_lt, Nat.not_le] at *; omega)))
      return
    catch _ => restoreState savedContra
    -- Split an `if` that appears on only one side (e.g. `Shuffle` or `IF` matching an algebraically equivalent expression)
    let savedSplit ← saveState
    try
      evalTactic (← `(tactic| split))
      let gs ← getGoals
      for g in gs do
        setGoals [g]
        bhCloseAux fuel
      setGoals []
      return
    catch _ => restoreState savedSplit
    -- Last-resort fallback: `grind`
    evalTactic (← `(tactic| grind))

elab "bh_close" : tactic => do
  evalTactic (← `(tactic| (try simp (discharger := omega) only [
    nat_mul_add_div_eq, nat_mul_add_mod_eq, nat_mul_add_mod_dvd,
    Nat.div_eq_of_lt, Nat.mod_eq_of_lt,
    Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul])))
  bhCloseAux 64

/-- Unfold Blackhole forward semantics + raw TensorSpec semantics into a pure indexed formula. -/
macro "bh_unfold" : tactic =>
  `(tactic|
    simp only [
      evalTensor, evalForwardOut, evalMultiOut, evalPartialOut, evalUnary, evalBinary, evalLaneMath, evalMathVal,
      readTiledInput, logicalToFace, faceToLogical, flatIndex, unflatIndex, bcastCoords,
      listSet, listInsert, inPadBounds,
      sliceTile, sliceTile2D, unpackTranspose, fpuMma, fpuAdd, fpuSub, fpuMulAcc, fpuBcastSrc,
      sfpuRowReduce, sfpuColReduce, sfpuAllReduce, sfpuBcast,
      sfpuSwapAdjacent, sfpuRotatePairs, sfpuShiftRows, sfpuShiftCols, sfpuSortStep, sfpuStack, listGetIte,
      commGather, packMask, packRelu, packReluThresh, swapCard,
      TileLayout.totalFaces,
      loopFold_prod2, loopFold_prod2_fpuMma, loopFold_prod2_add, loopFold_fpuMma_zero, loopFold_fpuMma_fn, loopFold_fpuMma, loopFold_add_zero, loopFold_add_fn, loopFold_add, loopFold_max, loopFold_l1_acc, loopFold_l1_acc_ne, sumN_one, maxN_one,
      zero_add, add_zero, one_mul, mul_one, zero_mul, mul_zero,
      ofRat_zero, ofRat_one, if_same, mul_neg, neg_mul,
      List.foldl, List.length, List.take, List.drop, List.getD, List.zip, List.zipWith,
      List.map, List.append, Option.getD,
      Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul
    ])

/-- Automated algebraic + index-arithmetic equivalence solver (`bh_equiv`). -/
macro "bh_equiv" : tactic =>
  `(tactic| (bh_unfold; bh_close))

end Blackhole.Equiv
