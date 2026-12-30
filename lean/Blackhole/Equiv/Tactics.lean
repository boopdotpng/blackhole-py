/-
  Automated `bh_close` / `bh_unfold` proof tactics for Blackhole equivalence proofs.
-/
import Lean
import Blackhole.Equiv.Scalar
import Blackhole.Equiv.TensorSpec
import Blackhole.Equiv.Lemmas

namespace Blackhole.Equiv
open BHField Lean Elab Tactic

theorem nat_mul_add_div_eq {a b c : Nat} (hb : b > 0) (hc : c < b) : (a * b + c) / b = a := by
  rw [Nat.mul_comm, Nat.mul_add_div hb, Nat.div_eq_of_lt hc, Nat.add_zero]

theorem nat_mul_add_mod_eq {a b c : Nat} (hc : c < b) : (a * b + c) % b = c := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]

theorem nat_mul_add_mod_dvd {a m c b : Nat} (hd : m % b = 0) : (a * m + c) % b = c % b := by
  rw [Nat.add_mod, Nat.mul_mod, hd, Nat.mul_zero, Nat.zero_mod, Nat.zero_add, Nat.mod_mod]

section Congr
variable {R : Type} [BHField R]

theorem bh_add_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : add a b = add c d := by rw [h1, h2]
theorem bh_add_comm_congr {a b c d : R} (h1 : a = d) (h2 : b = c) : add a b = add c d := by rw [h1, h2, add_comm]
theorem bh_mul_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : mul a b = mul c d := by rw [h1, h2]
theorem bh_mul_comm_congr {a b c d : R} (h1 : a = d) (h2 : b = c) : mul a b = mul c d := by rw [h1, h2, mul_comm]
theorem bh_max_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : max a b = max c d := by rw [h1, h2]
theorem bh_max_comm_congr {a b c d : R} (h1 : a = d) (h2 : b = c) : max a b = max c d := by rw [h1, h2, max_comm]
theorem bh_neg_congr {a b : R} (h : a = b) : neg a = neg b := by rw [h]
theorem bh_recip_congr {a b : R} (h : a = b) : recip a = recip b := by rw [h]
theorem bh_exp2_congr {a b : R} (h : a = b) : exp2 a = exp2 b := by rw [h]
theorem bh_log2_congr {a b : R} (h : a = b) : log2 a = log2 b := by rw [h]
theorem bh_sqrt_congr {a b : R} (h : a = b) : sqrt a = sqrt b := by rw [h]
theorem bh_lt_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : lt a b = lt c d := by rw [h1, h2]
theorem bh_eq_congr {a b c d : R} (h1 : a = c) (h2 : b = d) : eq a b = eq c d := by rw [h1, h2]
omit [BHField R] in theorem bh_bool_ite_congr {p q : Bool} {a b c d : R} (hp : p = q) (ht : a = c) (hf : b = d) : (if p = true then a else b) = (if q = true then c else d) := by rw [hp, ht, hf]
omit [BHField R] in theorem bh_env_congr (env : Nat → List Nat → R) (slot : Nat) {a b : Nat} (h : a = b) : env slot [a] = env slot [b] := by rw [h]
omit [BHField R] in theorem bh_ite_congr {p q : Prop} [Decidable p] [Decidable q] {a b c d : R}
    (hp : p ↔ q) (ht : p → a = c) (hf : ¬ p → b = d) : (if p then a else b) = (if q then c else d) := by
  by_cases h : p
  · simp [h, hp.mp h, ht h]
  · simp [h, show ¬ q from fun x => h (hp.mpr x), hf h]

end Congr

macro "bh_nat" : tactic =>
  `(tactic| (first
    | omega
    | ((try simp (discharger := omega) only [
          nat_mul_add_div_eq, nat_mul_add_mod_eq, nat_mul_add_mod_dvd,
          Nat.div_eq_of_lt, Nat.mod_eq_of_lt,
          Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul]);
       first | omega | ((repeat split) <;> omega))))

private def tryTac (act : TacticM Unit) : TacticM Bool := do
  let saved ← saveState
  try act; return true
  catch _ => restoreState saved; return false

private def bhCloseAux : Nat → TacticM Unit
  | 0 => throwError "bh_close: recursion fuel exhausted"
  | fuel + 1 => do
    let closeAll : TacticM Unit := do
      let gs ← getGoals
      for g in gs do
        setGoals [g]
        bhCloseAux fuel
      setGoals []
    let goalType := (← getMainTarget).consumeMData
    if let some (eqTy, lhs, rhs) := goalType.eq? then
      let (lhs, rhs) := (lhs.consumeMData, rhs.consumeMData)
      if lhs == rhs then evalTactic (← `(tactic| rfl)); return
      if eqTy.consumeMData.isConstOf ``Nat || eqTy.consumeMData.isConstOf ``Int then evalTactic (← `(tactic| bh_nat)); return
      let (lHead, rHead) := (lhs.getAppFn.consumeMData, rhs.getAppFn.consumeMData)
      if lHead.isFVar && lHead == rHead then
        if ← tryTac (evalTactic (← `(tactic| (apply bh_env_congr; bh_nat)))) then return
      if lHead.isConstOf ``sumN || rHead.isConstOf ``sumN then
        if ← tryTac (do evalTactic (← `(tactic| (apply sumN_congr; intro _ _))); bhCloseAux fuel) then return
        for lem in [``sumN_tile_congr, ``sumN_untile_congr] do
          let id := mkIdent lem
          if ← tryTac (do evalTactic (← `(tactic| (apply $id (by omega); intro _ _ _ _))); bhCloseAux fuel) then return
        if ← tryTac (do evalTactic (← `(tactic| (apply sumN_tile3_congr (by omega); intro _ _ _ _ _ _))); bhCloseAux fuel) then return
        for lem in [``sumN_swap, ``sumN_swap3_rev, ``sumN_swap3_rotL, ``sumN_swap3_rotR] do
          let id := mkIdent lem
          if ← tryTac (do evalTactic (← `(tactic| (rw [$id:term]; apply sumN_congr; intro _ _))); bhCloseAux fuel) then return
      if lHead.isConstOf ``maxN || rHead.isConstOf ``maxN then
        if ← tryTac (do evalTactic (← `(tactic| (apply maxN_congr; intro _ _))); bhCloseAux fuel) then return
        if ← tryTac (do evalTactic (← `(tactic| (rw [maxN_swap]; apply maxN_congr; intro _ _))); bhCloseAux fuel) then return
      for (fnName, lem) in [(``BHField.neg, ``bh_neg_congr), (``BHField.recip, ``bh_recip_congr), (``BHField.exp2, ``bh_exp2_congr), (``BHField.log2, ``bh_log2_congr), (``BHField.sqrt, ``bh_sqrt_congr)] do
        if lHead.isConstOf fnName && rHead.isConstOf fnName then
          let id := mkIdent lem
          if ← tryTac (do evalTactic (← `(tactic| apply $id)); bhCloseAux fuel) then return
      for (fnName, direct, comm) in [(``BHField.add, ``bh_add_congr, ``bh_add_comm_congr), (``BHField.mul, ``bh_mul_congr, ``bh_mul_comm_congr), (``BHField.max, ``bh_max_congr, ``bh_max_comm_congr)] do
        if lHead.isConstOf fnName && rHead.isConstOf fnName then
          let (did, cid) := (mkIdent direct, mkIdent comm)
          if ← tryTac (do evalTactic (← `(tactic| apply $did)); closeAll) then return
          if ← tryTac (do evalTactic (← `(tactic| apply $cid)); closeAll) then return
      if lHead.isConstOf ``ite && rHead.isConstOf ``ite then
        if ← tryTac (do
          evalTactic (← `(tactic| apply bh_bool_ite_congr))
          let [gp, gt, gf] ← getGoals | throwError "expected 3 goals"
          setGoals [gp]
          let mut ok := false
          for lem in [``bh_lt_congr, ``bh_eq_congr] do
            let lid := mkIdent lem
            if ← tryTac (do evalTactic (← `(tactic| apply $lid)); closeAll) then ok := true; break
          if !ok then throwError "no bool cmp"
          setGoals [gt]; bhCloseAux fuel; setGoals [gf]; bhCloseAux fuel; setGoals []) then return
        if ← tryTac (do
          evalTactic (← `(tactic| apply bh_ite_congr))
          let [gp, gt, gf] ← getGoals | throwError "expected 3 goals"
          setGoals [gp]; evalTactic (← `(tactic| (first | (constructor <;> intro _ <;> bh_nat) | (simp only [decide_eq_true_eq, Bool.and_eq_true, Bool.or_eq_true]; constructor <;> intro _ <;> bh_nat))))
          setGoals [gt]; evalTactic (← `(tactic| (intro _; simp only [decide_eq_true_eq, Bool.and_eq_true, Bool.or_eq_true] at *))); bhCloseAux fuel
          setGoals [gf]; evalTactic (← `(tactic| (intro _; simp only [decide_eq_true_eq, Bool.and_eq_true, Bool.or_eq_true, not_and, Nat.not_lt, Nat.not_le] at *))); bhCloseAux fuel
          setGoals []) then return
    if ← tryTac (evalTactic (← `(tactic| (exfalso; simp only [decide_eq_true_eq, decide_eq_false_iff_not, Bool.and_eq_true, Bool.and_eq_false_iff, Bool.or_eq_true, Bool.or_eq_false_iff, not_and, Nat.not_lt, Nat.not_le] at *; omega)))) then return
    if ← tryTac (do evalTactic (← `(tactic| split)); closeAll) then return
    evalTactic (← `(tactic| grind))

elab "bh_close" : tactic => do
  evalTactic (← `(tactic| (try simp (discharger := omega) only [
    nat_mul_add_div_eq, nat_mul_add_mod_eq, nat_mul_add_mod_dvd,
    Nat.div_eq_of_lt, Nat.mod_eq_of_lt,
    Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul])))
  bhCloseAux 64

macro "bh_simp_loops" : tactic =>
  `(tactic| (try simp only [
    loopFold_prod2, loopFold_prod2_fpuMma, loopFold_prod2_add,
    loopFold_fpuMma_zero, loopFold_fpuMma_fn, loopFold_fpuMma,
    loopFold_add_zero, loopFold_add_fn, loopFold_add, loopFold_max,
    loopFold_l1_acc, loopFold_patchTile]))

macro "bh_unfold" "[" xs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic|
    simp [$xs,*,
      evalTensor, evalMultiOut, evalPartialOut, evalUnary, evalBinary,
      readTiledInput, logicalToFace, faceToLogical, flatIndex, unflatIndex, bcastCoords,
      listSet, listInsert, inPadBounds, List.getD,
      sliceTile, sliceTile2D, unpackTranspose, fpuMma, fpuAdd, fpuSub, fpuMulAcc, fpuBcastSrc,
      sfpuRowReduce, sfpuColReduce, sfpuAllReduce, sfpuBcast,
      sfpuSwapAdjacent, sfpuRotatePairs, sfpuShiftRows, sfpuShiftCols, sfpuSortStep, sfpuStack, listGetIte,
      commGather, packMask, packRelu, packReluThresh, swapCard,
      TileLayout.totalFaces, shardStart, shardInvCid, shardInvI,
      loopFold_prod2, loopFold_prod2_fpuMma, loopFold_prod2_add, loopFold_fpuMma_zero, loopFold_fpuMma_fn, loopFold_fpuMma,
      loopFold_add_zero, loopFold_add_fn, loopFold_add, loopFold_max, loopFold_l1_acc, loopFold_patchTile, patchTile,
      sumN_one, maxN_one, silu, gelu, sigmoid, exp, log2e, BHField.sub, BHField.div, rsqrt, relu, BHField.abs, BHField.min,
      zero_add, add_zero, one_mul, mul_one, zero_mul, mul_zero, ofRat_zero, ofRat_one, if_same, mul_neg, neg_mul,
      Nat.mod_one, Nat.div_one])

macro "bh_finish" : tactic =>
  `(tactic| (first | done | (
    bh_simp_loops
    try simp (discharger := omega) only [
      nat_mul_add_div_eq, nat_mul_add_mod_eq, nat_mul_add_mod_dvd,
      Nat.div_eq_of_lt, Nat.mod_eq_of_lt, Nat.div_div_eq_div_mul,
      Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul]
    try simp (discharger := omega) only [Int.ofNat_inj, decide_eq_true_eq, sumN_ite_eq, sumN_ite_eq_symm, sumN_const_mul_inv]
    first | done | bh_close)))

open Stage

theorem idx_pos (p : Prop) [Decidable p] : 0 < (if p then (1:Nat) else 0) ↔ p := by split <;> simp_all

macro "bh_stage" "[" xs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp [$xs,*, WriteWitness.blocks, Stage.writes, stmtAt, Stage.run, input, workerInput, instr, scratchInstr, branch, guardWrite, nest, rangeOp,
    recur, carry, pair, put, readRef, Plan.eval, Lane.eval, loopFold_one, idx_pos, Idx.eval, Point.atLoop, List.getD,
    TileLayout.totalFaces])

theorem idx_zero (p : Prop) [Decidable p] : ((if p then (1:Nat) else 0) = 0) ↔ ¬p := by split <;> simp_all
macro "bh_writes" "[" xs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (
    intros
    constructor <;> intros
    all_goals simp +zetaDelta [$xs,*, WriteWitness.blocks, Stage.writes, stmtAt, Stage.run, input, workerInput, instr, scratchInstr, branch, guardWrite, nest,
      rangeOp, recur, carry, pair, put, readRef, Plan.eval, Lane.eval, Nat.mod_one, decide_eq_true_eq,
      idx_zero, Idx.eval, Point.atLoop, shardInvCid, shardInvI, List.getD, TileLayout.totalFaces] at *
    all_goals first | omega | grind))

-- Match the recurrence by definitional equality before applying the block theorem.
theorem recogniseSoftmax {R : Type} [BHField R] (sc v : Nat → TileFn R) (n : Nat) :
    loopFold ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R)))
      (fun k (st : TileFn R × TileFn R × TileFn R) =>
        let m := fun f r c => BHField.max (st.1 f r c) (sfpuRowReduce .max (sc k) f r c)
        let alpha := fun f r c => exp (sub (st.1 f r c) (m f r c))
        let prob := fun f r c => exp (sub (sc k f r c) (m f r c))
        (m, fun f r c => add (mul (st.2.1 f r c) (alpha f r c)) (sfpuRowReduce .add prob f r c),
         fpuMma (fun f r c => mul (st.2.2 f r c) (alpha f r c)) prob (v k) 1)) n =
    loopFold ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R)))
      (onlineSoftmaxStepTile sc v) n := rfl

macro "bh_reduce" "[" spec:Lean.Parser.Tactic.simpLemma "]" "[" xs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (
    intros
    try simp (discharger := decide) only [evalTensor, $spec, bcastCoords, listSet, listInsert, flatIndex_unflatIndex]
    all_goals bh_stage [evalMultiOut, evalPartialOut, $xs,*]
    all_goals try simp only [loopFold_patchFace, loopFold_patchTile]
    all_goals try (simp only [evalUnary, evalBinary, recogniseSoftmax]; rw [loopFold_onlineSoftmaxBlock])
    all_goals bh_unfold [$spec]))

macro "bh_equiv" "[" spec:Lean.Parser.Tactic.simpLemma "]" "[" xs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (bh_reduce [$spec] [$xs,*]; all_goals bh_finish))

end Blackhole.Equiv
