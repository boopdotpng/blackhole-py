import Blackhole.Spec.Tensor
import Blackhole.Graph

/-
Verified bridge from general `Blackhole.Spec.Expr` Tensor-UOp specifications to
Blackhole kernel graphs (`Blackhole.Graph.Program`).

The symbolic analyzer `analyzeSpec` is NOT trusted: its soundness is proved
inside Lean (`analyzeSpec_sound`), so `RefinesTensor` states refinement
directly against `Spec.Expr.evalInt` and `Spec.Expr.contracts`.
-/
namespace Blackhole.Verify.TensorBridge
open Blackhole.Spec Blackhole.Graph Blackhole.GemvCheck Blackhole.Kernels.Gemv

/-- Check whether any attached `PrecisionContract` in `e` requires exact full significand products. -/
def requiresFullProduct (e : Expr) : Bool :=
  e.contracts.any fun (_, req) => req.fullProduct

/-- Strip transparent wrappers (`cast`, `contract`). -/
def stripWrappers : Expr → Expr
  | .cast _ s => stripWrappers s
  | .contract _ _ s => stripWrappers s
  | e => e

theorem evalInt_stripWrappers (env : Nat → Nat → Int) : ∀ e idx,
    (stripWrappers e).evalInt env idx = e.evalInt env idx := by
  intro e
  induction e with
  | cast _ s ih => intro idx; exact ih idx
  | contract _ _ s ih => intro idx; exact ih idx
  | _ => intro _; rfl

theorem shape_stripWrappers : ∀ e, (stripWrappers e).shape = e.shape := by
  intro e
  induction e with
  | cast _ s ih => simpa [stripWrappers, Expr.shape] using ih
  | contract _ _ s ih => simpa [stripWrappers, Expr.shape] using ih
  | _ => rfl

/-- Recognize a constant-zero `Expr` (of any shape). Structurally recursive on `Expr`. -/
def isZeroConst : Expr → Bool
  | .constInt v _ => v == 0
  | .constRat num den _ => num == 0 && den != 0
  | .cast _ s => isZeroConst s
  | .contract _ _ s => isZeroConst s
  | .expand _ s => isZeroConst s
  | .reshape s _ => isZeroConst s
  | _ => false

theorem evalInt_isZeroConst (env : Nat → Nat → Int) : ∀ e idx,
    isZeroConst e = true → e.evalInt env idx = 0 := by
  intro e
  induction e with
  | constInt v s =>
      intro idx h
      have hv : v = 0 := by simpa [isZeroConst] using h
      subst hv; rfl
  | constRat num den s =>
      intro idx h
      simp only [isZeroConst, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at h
      rcases h with ⟨rfl, hd⟩
      simp [Expr.eval, intOps, hd]
  | cast _ s ih => intro idx h; exact ih idx h
  | contract _ _ s ih => intro idx h; exact ih idx h
  | expand ds s ih => intro idx h; exact ih (idx.drop ds.length) h
  | reshape s ns ih => intro idx h; exact ih (unflattenIdx s.shape (flattenIdx ns idx)) h
  | _ => intro _ h; simp [isZeroConst] at h

-- ============================================================================
-- General Broadcast Index Lemmas (arbitrary rank!)
-- ============================================================================

private theorem zipWith_max_comm : ∀ xs ys : List Nat,
    List.zipWith max xs ys = List.zipWith max ys xs
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by simp [Nat.max_comm, zipWith_max_comm xs ys]

theorem broadcastShape_comm (a b : Shape) : broadcastShape a b = broadcastShape b a := by
  dsimp only [broadcastShape]
  rw [Nat.max_comm a.length b.length, zipWith_max_comm]

theorem broadcastIdx_self : ∀ {s idx : List Nat}, inBounds s idx → broadcastIdx s s idx = idx := by
  intro s idx hib
  dsimp only [broadcastIdx]
  rw [Nat.sub_self, List.drop_zero]
  induction s generalizing idx with
  | nil => cases idx with | nil => rfl | cons _ _ => simp [inBounds] at hib
  | cons d ds ih =>
      cases idx with
      | nil => simp [inBounds] at hib
      | cons i is =>
          rcases hib with ⟨hi, hrest⟩
          simp only [List.zipWith_cons_cons, ih hrest]
          by_cases hd : d = 1
          · subst hd
            have hi0 : i = 0 := by omega
            subst hi0
            simp
          · simp [hd]

private def shapeCompat1D (s : Shape) (n : Nat) : Bool :=
  s == [n] || s == [] || s == [1]

private theorem broadcastShape_of_compat {s : Shape} {n : Nat} (hn : 0 < n)
    (hc : shapeCompat1D s n = true) : broadcastShape s [n] = [n] := by
  simp only [shapeCompat1D, Bool.or_eq_true, beq_iff_eq] at hc
  rcases hc with (rfl | rfl) | rfl
  · simp [broadcastShape]
  · simp [broadcastShape]; omega
  · simp [broadcastShape]; omega

-- ============================================================================
-- Verified Symbolic Recognizers (soundness proved inside Lean!)
-- ============================================================================

/-- Strip one or more ReLU wrappers in either tinygrad `(0 < y).where(y, 0)` or `max(y, 0)` form. -/
def peelReluChecked (n : Nat) : Expr → Option (Bool × Expr)
  | .cast _ s => peelReluChecked n s
  | .contract _ _ s => peelReluChecked n s
  | .where_ cond a b =>
      match stripWrappers cond with
      | .binary .cmplt lhs rhs =>
          if isZeroConst lhs && isZeroConst b && (rhs == a) &&
             shapeCompat1D lhs.shape n && shapeCompat1D b.shape n && (a.shape == [n]) then
            match peelReluChecked n a with
            | some (_, inner) => some (true, inner)
            | none => none
          else if (.where_ cond a b : Expr).shape == [n] then some (false, .where_ cond a b)
          else none
      | _ => if (.where_ cond a b : Expr).shape == [n] then some (false, .where_ cond a b) else none
  | .binary .max a b =>
      if isZeroConst b && shapeCompat1D b.shape n && (a.shape == [n]) then
        match peelReluChecked n a with
        | some (_, inner) => some (true, inner)
        | none => none
      else if isZeroConst a && shapeCompat1D a.shape n && (b.shape == [n]) then
        match peelReluChecked n b with
        | some (_, inner) => some (true, inner)
        | none => none
      else if (.binary .max a b : Expr).shape == [n] then some (false, .binary .max a b)
      else none
  | e => if e.shape == [n] then some (false, e) else none

theorem peelReluChecked_sound (env : Nat → Nat → Int) {n : Nat} (hn : 0 < n) :
    ∀ {e : Expr} {r : Bool} {inner : Expr},
    peelReluChecked n e = some (r, inner) →
    e.shape = [n] ∧ inner.shape = [n] ∧
    ∀ i, i < n → e.evalInt env [i] = activate r (inner.evalInt env [i]) := by
  intro e
  induction e with
  | cast _ s ih => intro r inner h; exact ih h
  | contract _ _ s ih => intro r inner h; exact ih h
  | where_ cond a b _ iha _ =>
      intro r inner h
      simp only [peelReluChecked] at h
      cases hcond : stripWrappers cond with
      | binary op lhs rhs =>
          rw [hcond] at h
          cases op with
          | cmplt =>
              by_cases hm : (isZeroConst lhs && isZeroConst b && (rhs == a) &&
                             shapeCompat1D lhs.shape n && shapeCompat1D b.shape n && (a.shape == [n])) = true
              · simp only [hm, ↓reduceIte] at h
                cases hpa : peelReluChecked n a with
                | none => rw [hpa] at h; simp at h
                | some pair =>
                    rcases pair with ⟨ra, ia⟩
                    rw [hpa] at h
                    simp only [Option.some.injEq, Prod.mk.injEq] at h
                    rcases h with ⟨rfl, rfl⟩
                    simp only [Bool.and_eq_true, beq_iff_eq] at hm
                    rcases hm with ⟨⟨⟨⟨⟨hlz, hbz⟩, heqa⟩, hlsh⟩, hbsh⟩, ha_sh⟩
                    have ⟨_, hia_sh, hia_ev⟩ := iha hpa
                    have hbc_lhs : broadcastShape lhs.shape rhs.shape = [n] := by
                      rw [heqa, ha_sh]; exact broadcastShape_of_compat hn hlsh
                    have hcond_sh : cond.shape = [n] := by
                      rw [← shape_stripWrappers cond, hcond]; exact hbc_lhs
                    have hab_sh : broadcastShape a.shape b.shape = [n] := by
                      rw [broadcastShape_comm, ha_sh]; exact broadcastShape_of_compat hn hbsh
                    have hout_sh : broadcastShape cond.shape (broadcastShape a.shape b.shape) = [n] := by
                      rw [hcond_sh, hab_sh]; simp [broadcastShape]
                    refine ⟨by simp [Expr.shape, hout_sh], hia_sh, ?_⟩
                    intro i hi
                    have hbi : broadcastIdx [n] [n] [i] = [i] := broadcastIdx_self ⟨hi, trivial⟩
                    have hcond_ev : cond.evalInt env [i] = if 0 < a.evalInt env [i] then 1 else 0 := by
                      rw [← evalInt_stripWrappers env cond [i], hcond]
                      have hl0 : Expr.eval intOps env lhs (broadcastIdx lhs.shape [n] [i]) = 0 :=
                        evalInt_isZeroConst env lhs _ hlz
                      dsimp only [Expr.evalInt, Expr.eval]
                      rw [hbc_lhs, heqa, ha_sh, hbi, hl0]
                      rfl
                    have hb0 : Expr.eval intOps env b (broadcastIdx b.shape [n] [i]) = 0 :=
                      evalInt_isZeroConst env b _ hbz
                    have hce : Expr.eval intOps env cond [i] = if 0 < a.evalInt env [i] then 1 else 0 := hcond_ev
                    dsimp only [Expr.evalInt, Expr.eval]
                    rw [hout_sh, hcond_sh, ha_sh, hbi, hce, hb0]
                    change (if (if 0 < a.evalInt env [i] then (1 : Int) else 0) != 0 then a.evalInt env [i] else 0) = _
                    rw [where_gt_zero_eq_max, hia_ev i hi]
                    cases ra <;> dsimp only [Expr.evalInt] <;> simp [activate] <;> omega
              · simp only [hm, Bool.false_eq_true, ↓reduceIte] at h
                split at h
                · rename_i hs; simp only [beq_iff_eq] at hs
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  rcases h with ⟨rfl, rfl⟩; exact ⟨hs, hs, fun _ _ => rfl⟩
                · simp at h
          | _ =>
              dsimp only at h
              split at h
              · rename_i hs; simp only [beq_iff_eq] at hs
                simp only [Option.some.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩; exact ⟨hs, hs, fun _ _ => rfl⟩
              · simp at h
      | _ =>
          rw [hcond] at h; dsimp only at h
          split at h
          · rename_i hs; simp only [beq_iff_eq] at hs
            simp only [Option.some.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, rfl⟩; exact ⟨hs, hs, fun _ _ => rfl⟩
          · simp at h
  | binary op a b iha ihb =>
      intro r inner h
      cases op with
      | max =>
          simp only [peelReluChecked] at h
          by_cases h1 : (isZeroConst b && shapeCompat1D b.shape n && (a.shape == [n])) = true
          · simp only [h1, ↓reduceIte] at h
            cases hpa : peelReluChecked n a with
            | none => rw [hpa] at h; simp at h
            | some pair =>
                rcases pair with ⟨ra, ia⟩
                rw [hpa] at h
                simp only [Option.some.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩
                simp only [Bool.and_eq_true, beq_iff_eq] at h1
                rcases h1 with ⟨⟨hbz, hbsh⟩, ha_sh⟩
                have ⟨_, hia_sh, hia_ev⟩ := iha hpa
                have hab_sh : broadcastShape a.shape b.shape = [n] := by
                  rw [broadcastShape_comm, ha_sh]; exact broadcastShape_of_compat hn hbsh
                refine ⟨by simp [Expr.shape, hab_sh], hia_sh, ?_⟩
                intro i hi
                have hbi : broadcastIdx [n] [n] [i] = [i] := broadcastIdx_self ⟨hi, trivial⟩
                have hb0 : Expr.eval intOps env b (broadcastIdx b.shape [n] [i]) = 0 :=
                  evalInt_isZeroConst env b _ hbz
                dsimp only [Expr.evalInt, Expr.eval]
                rw [hab_sh, ha_sh, hbi, hb0]
                change max (a.evalInt env [i]) 0 = _
                rw [hia_ev i hi]
                cases ra <;> dsimp only [Expr.evalInt] <;> simp [activate] <;> omega
          · by_cases h2 : (isZeroConst a && shapeCompat1D a.shape n && (b.shape == [n])) = true
            · simp only [h1, h2, Bool.false_eq_true, ↓reduceIte] at h
              cases hpb : peelReluChecked n b with
              | none => rw [hpb] at h; simp at h
              | some pair =>
                  rcases pair with ⟨rb, ib⟩
                  rw [hpb] at h
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  rcases h with ⟨rfl, rfl⟩
                  simp only [Bool.and_eq_true, beq_iff_eq] at h2
                  rcases h2 with ⟨⟨haz, hash⟩, hb_sh⟩
                  have ⟨_, hib_sh, hib_ev⟩ := ihb hpb
                  have hab_sh : broadcastShape a.shape b.shape = [n] := by
                    rw [hb_sh]; exact broadcastShape_of_compat hn hash
                  refine ⟨by simp [Expr.shape, hab_sh], hib_sh, ?_⟩
                  intro i hi
                  have hbi : broadcastIdx [n] [n] [i] = [i] := broadcastIdx_self ⟨hi, trivial⟩
                  have ha0 : Expr.eval intOps env a (broadcastIdx a.shape [n] [i]) = 0 :=
                    evalInt_isZeroConst env a _ haz
                  dsimp only [Expr.evalInt, Expr.eval]
                  rw [hab_sh, hb_sh, hbi, ha0]
                  change max 0 (b.evalInt env [i]) = _
                  rw [hib_ev i hi]
                  cases rb <;> dsimp only [Expr.evalInt] <;> simp [activate] <;> omega
            · simp only [h1, h2, Bool.false_eq_true, ↓reduceIte] at h
              split at h
              · rename_i hs; simp only [beq_iff_eq] at hs
                simp only [Option.some.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩; exact ⟨hs, hs, fun _ _ => rfl⟩
              · simp at h
      | _ =>
          simp only [peelReluChecked] at h
          split at h
          · rename_i hs; simp only [beq_iff_eq] at hs
            simp only [Option.some.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, rfl⟩; exact ⟨hs, hs, fun _ _ => rfl⟩
          · simp at h
  | param _ _ _ | constInt _ _ | constRat _ _ _ | iota _ _ _ | reshape _ _ | permute _ _
  | expand _ _ | pad _ _ | shrink _ _ | index _ _ _ | reduce _ _ _ | unary _ _ | topk _ _ _ _ _ _ =>
      intro r inner h
      simp only [peelReluChecked] at h
      split at h
      · rename_i hs; simp only [beq_iff_eq] at hs
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩; exact ⟨hs, hs, fun _ _ => rfl⟩
      · simp at h

/-- Recognize the 2D weight matrix `W[rows, width]` (slot 0). -/
def isWeightMatrix (rows width : Nat) : Expr → Bool
  | .cast _ s => isWeightMatrix rows width s
  | .contract _ _ s => isWeightMatrix rows width s
  | .param 0 [r, k] _ => r == rows && k == width
  | .reshape s [r, k] =>
      r == rows && k == width &&
      match stripWrappers s with
      | .param 0 [tot] _ => tot == rows * width
      | .param 0 [r', k'] _ => r' == rows && k' == width
      | _ => false
  | _ => false

/-- Recognize the 1D input vector `x[width]` (slot 1), optionally reshaped/expanded to `[rows, width]`. -/
def isInputVector (rows width : Nat) : Expr → Bool
  | .cast _ s => isInputVector rows width s
  | .contract _ _ s => isInputVector rows width s
  | .param 1 [k] _ => k == width
  | .reshape s [1, k] =>
      k == width &&
      match stripWrappers s with
      | .param 1 [k'] _ => k' == width
      | _ => false
  | .expand [r] s => r == rows && s.shape == [width] && isInputVector rows width s
  | _ => false

private theorem evalInt_isWeightMatrix (env : Nat → Nat → Int) {rows width : Nat} :
    ∀ {e : Expr}, isWeightMatrix rows width e = true →
    ∀ {r k : Nat}, r < rows → k < width →
    e.shape = [rows, width] ∧ e.evalInt env [r, k] = env 0 (r * width + k) := by
  intro e
  induction e with
  | cast _ s ih => intro h r k hr hk; exact ih h hr hk
  | contract _ _ s ih => intro h r k hr hk; exact ih h hr hk
  | param slot sh dt =>
      intro h r k hr hk
      cases slot with
      | succ _ => simp [isWeightMatrix] at h
      | zero =>
          cases sh with
          | nil => simp [isWeightMatrix] at h
          | cons d1 ds =>
              cases ds with
              | nil => simp [isWeightMatrix] at h
              | cons d2 ds2 =>
                  cases ds2 with
                  | cons _ _ => simp [isWeightMatrix] at h
                  | nil =>
                      simp only [isWeightMatrix, Bool.and_eq_true, beq_iff_eq] at h
                      rcases h with ⟨rfl, rfl⟩
                      exact ⟨rfl, by simp [Expr.eval, flattenIdx, shapeProd]⟩
  | reshape s sh _ =>
      intro h r k hr hk
      cases sh with
      | nil => simp [isWeightMatrix] at h
      | cons d1 ds =>
          cases ds with
          | nil => simp [isWeightMatrix] at h
          | cons d2 ds2 =>
              cases ds2 with
              | cons _ _ => simp [isWeightMatrix] at h
              | nil =>
                  simp only [isWeightMatrix, Bool.and_eq_true, beq_iff_eq] at h
                  rcases h with ⟨⟨rfl, rfl⟩, hinner⟩
                  refine ⟨rfl, ?_⟩
                  dsimp only [Expr.evalInt, Expr.eval]
                  change s.evalInt env (unflattenIdx s.shape (flattenIdx [d1, d2] [r, k])) = _
                  rw [← evalInt_stripWrappers env s, ← shape_stripWrappers s]
                  cases hsw : stripWrappers s with
                  | param slot sh2 dt =>
                      rw [hsw] at hinner
                      cases slot with
                      | succ _ => simp at hinner
                      | zero =>
                          cases sh2 with
                          | nil => simp at hinner
                          | cons a as =>
                              cases as with
                              | nil =>
                                  simp only [beq_iff_eq] at hinner
                                  subst hinner
                                  simp [Expr.shape, Expr.eval, flattenIdx, unflattenIdx, shapeProd]
                              | cons b bs =>
                                  cases bs with
                                  | cons _ _ => simp at hinner
                                  | nil =>
                                      simp only [Bool.and_eq_true, beq_iff_eq] at hinner
                                      rcases hinner with ⟨rfl, rfl⟩
                                      have hib : inBounds [a, b] [r, k] := ⟨hr, hk, trivial⟩
                                      simp only [Expr.shape]
                                      rw [unflattenIdx_flattenIdx hib]
                                      simp [Expr.eval, flattenIdx, shapeProd]
                  | _ => rw [hsw] at hinner; simp at hinner
  | _ => intro h; simp [isWeightMatrix] at h

private theorem evalInt_isInputVector (env : Nat → Nat → Int) {rows width : Nat} :
    ∀ {e : Expr}, isInputVector rows width e = true →
    ∀ {r k : Nat}, r < rows → k < width →
    broadcastShape [rows, width] e.shape = [rows, width] ∧
    e.evalInt env (broadcastIdx e.shape [rows, width] [r, k]) = env 1 k := by
  intro e
  induction e with
  | cast _ s ih => intro h r k hr hk; exact ih h hr hk
  | contract _ _ s ih => intro h r k hr hk; exact ih h hr hk
  | param slot sh dt =>
      intro h r k hr hk
      cases slot with
      | zero => simp [isInputVector] at h
      | succ s' =>
          cases s' with
          | succ _ => simp [isInputVector] at h
          | zero =>
              cases sh with
              | nil => simp [isInputVector] at h
              | cons d ds =>
                  cases ds with
                  | cons _ _ => simp [isInputVector] at h
                  | nil =>
                      have hd : d = width := by simpa [isInputVector] using h
                      subst hd
                      have hbi : broadcastIdx [d] [rows, d] [r, k] = [k] := by
                        simp only [broadcastIdx, List.length_cons, List.length_nil,
                                   List.drop_succ_cons, List.drop_zero, List.zipWith_cons_cons, List.zipWith_nil_left]
                        by_cases hw : d = 1
                        · subst hw
                          have hk0 : k = 0 := by omega
                          rw [hk0]; rfl
                        · simp [hw]
                      refine ⟨?_, ?_⟩
                      · simp only [Expr.shape, broadcastShape, List.length_cons, List.length_nil]
                        cases rows with | zero => omega | succ m => simp [Nat.max_eq_left (Nat.succ_le_succ (Nat.zero_le m))]
                      · simp only [Expr.shape, hbi, Expr.eval, flattenIdx, shapeProd, Nat.mul_one, Nat.add_zero]
  | reshape s sh _ =>
      intro h r k hr hk
      cases sh with
      | nil => simp [isInputVector] at h
      | cons d1 ds =>
          cases ds with
          | nil => simp [isInputVector] at h
          | cons d2 ds2 =>
              cases ds2 with
              | cons _ _ => simp [isInputVector] at h
              | nil =>
                  cases d1 with
                  | zero => simp [isInputVector] at h
                  | succ d1' =>
                      cases d1' with
                      | succ _ => simp [isInputVector] at h
                      | zero =>
                          have h' : d2 = width ∧ (match stripWrappers s with | .param 1 [k'] _ => k' == width | _ => false) = true := by
                            simpa [isInputVector] using h
                          rcases h' with ⟨rfl, hinner⟩
                          cases hsw : stripWrappers s with
                          | param slot sh2 dt =>
                              rw [hsw] at hinner
                              cases slot with
                              | zero => simp at hinner
                              | succ s' =>
                                  cases s' with
                                  | succ _ => simp at hinner
                                  | zero =>
                                      cases sh2 with
                                      | nil => simp at hinner
                                      | cons k' ks =>
                                          cases ks with
                                          | cons _ _ => simp at hinner
                                          | nil =>
                                              simp only [beq_iff_eq] at hinner
                                              subst hinner
                                              have hbi : broadcastIdx [1, k'] [rows, k'] [r, k] = [0, k] := by
                                                simp only [broadcastIdx, List.length_cons, List.length_nil, Nat.sub_self,
                                                           List.drop_zero, List.zipWith_cons_cons, List.zipWith_nil_left,
                                                           beq_self_eq_true, ↓reduceIte]
                                                by_cases hw : k' = 1
                                                · subst hw
                                                  have hk0 : k = 0 := by omega
                                                  rw [hk0]; rfl
                                                · simp [hw]
                                              refine ⟨?_, ?_⟩
                                              · simp only [Expr.shape, broadcastShape]
                                                cases rows with | zero => omega | succ m => simp [Nat.max_eq_left (Nat.succ_le_succ (Nat.zero_le m))]
                                              · simp only [Expr.shape, hbi]
                                                dsimp only [Expr.evalInt, Expr.eval]
                                                change s.evalInt env (unflattenIdx s.shape (flattenIdx [1, k'] [0, k])) = _
                                                rw [← evalInt_stripWrappers env s, ← shape_stripWrappers s, hsw]
                                                simp [Expr.shape, Expr.eval, flattenIdx, unflattenIdx, shapeProd]
                          | _ => rw [hsw] at hinner; simp at hinner
  | expand ds s ih =>
      intro h r k hr hk
      cases ds with
      | nil => simp [isInputVector] at h
      | cons d1 ds' =>
          cases ds' with
          | cons _ _ => simp [isInputVector] at h
          | nil =>
              simp only [isInputVector, Bool.and_eq_true, beq_iff_eq] at h
              rcases h with ⟨⟨rfl, hss⟩, hs⟩
              have ⟨_, hev⟩ := ih hs hr hk
              have hbi2 : broadcastIdx [d1, width] [d1, width] [r, k] = [r, k] :=
                broadcastIdx_self ⟨hr, hk, trivial⟩
              have hbi1 : broadcastIdx [width] [d1, width] [r, k] = [k] := by
                simp only [broadcastIdx, List.length_cons, List.length_nil,
                           List.drop_succ_cons, List.drop_zero, List.zipWith_cons_cons, List.zipWith_nil_left]
                by_cases hw : width = 1
                · subst hw
                  have hk0 : k = 0 := by omega
                  rw [hk0]; rfl
                · simp [hw]
              refine ⟨by simp [Expr.shape, hss, broadcastShape], ?_⟩
              simp only [Expr.shape, hss, List.cons_append, List.nil_append]
              rw [hbi2]
              dsimp only [Expr.evalInt, Expr.eval]
              simp only [List.length_cons, List.length_nil, List.drop_succ_cons, List.drop_zero]
              change s.evalInt env [k] = _
              rw [← hev, hss, hbi1]
  | _ => intro h; simp [isInputVector] at h

/-- Recognize a 2D elementwise product `W * x` or `x * W` (commuted) of shape `[rows, width]`. -/
def analyzeProd2D (e : Expr) : Option (Nat × Nat) :=
  match stripWrappers e with
  | .binary .mul a b =>
      match a.shape, b.shape with
      | [rows, width], _ =>
          if isWeightMatrix rows width a && isInputVector rows width b then some (rows, width)
          else match b.shape with
            | [r2, w2] => if isWeightMatrix r2 w2 b && isInputVector r2 w2 a then some (r2, w2) else none
            | _ => none
      | _, [rows, width] =>
          if isWeightMatrix rows width b && isInputVector rows width a then some (rows, width) else none
      | _, _ => none
  | _ => none

theorem analyzeProd2D_sound (env : Nat → Nat → Int) {e : Expr} {rows width : Nat}
    (h : analyzeProd2D e = some (rows, width)) {r k : Nat} (hr : r < rows) (hk : k < width) :
    e.shape = [rows, width] ∧
    e.evalInt env [r, k] = env 0 (r * width + k) * env 1 k := by
  have hev := evalInt_stripWrappers env e [r, k]
  have hsh := shape_stripWrappers e
  rw [← hev, ← hsh]
  unfold analyzeProd2D at h
  cases hsw : stripWrappers e with
  | binary op a b =>
      rw [hsw] at h
      cases op with
      | mul =>
          have hcase_ab : ∀ d1 d2, isWeightMatrix d1 d2 a = true → isInputVector d1 d2 b = true →
              d1 = rows → d2 = width →
              (Expr.binary .mul a b).shape = [rows, width] ∧
              (Expr.binary .mul a b).evalInt env [r, k] = env 0 (r * width + k) * env 1 k := by
            intro d1 d2 hwa hxb hd1 hd2
            subst hd1; subst hd2
            have ⟨ha_s, ha_e⟩ := evalInt_isWeightMatrix env hwa hr hk
            have ⟨hb_s, hb_e⟩ := evalInt_isInputVector env hxb hr hk
            have hbi : broadcastIdx [d1, d2] [d1, d2] [r, k] = [r, k] :=
              broadcastIdx_self ⟨hr, hk, trivial⟩
            refine ⟨by simp [Expr.shape, ha_s, hb_s], ?_⟩
            dsimp only [Expr.evalInt, Expr.eval]
            rw [ha_s, hb_s, hbi]
            change a.evalInt env [r, k] * b.evalInt env (broadcastIdx b.shape [d1, d2] [r, k]) = _
            rw [ha_e, hb_e]
          have hcase_ba : ∀ d1 d2, isWeightMatrix d1 d2 b = true → isInputVector d1 d2 a = true →
              d1 = rows → d2 = width →
              (Expr.binary .mul a b).shape = [rows, width] ∧
              (Expr.binary .mul a b).evalInt env [r, k] = env 0 (r * width + k) * env 1 k := by
            intro d1 d2 hwb hxa hd1 hd2
            subst hd1; subst hd2
            have ⟨hb_s, hb_e⟩ := evalInt_isWeightMatrix env hwb hr hk
            have ⟨ha_s, ha_e⟩ := evalInt_isInputVector env hxa hr hk
            have hbc : broadcastShape a.shape b.shape = [d1, d2] := by
              rw [broadcastShape_comm, hb_s]; exact ha_s
            have hbi : broadcastIdx [d1, d2] [d1, d2] [r, k] = [r, k] :=
              broadcastIdx_self ⟨hr, hk, trivial⟩
            refine ⟨by simp [Expr.shape, hbc], ?_⟩
            dsimp only [Expr.evalInt, Expr.eval]
            rw [hbc, hb_s, hbi]
            change a.evalInt env (broadcastIdx a.shape [d1, d2] [r, k]) * b.evalInt env [r, k] = _
            rw [ha_e, hb_e, Int.mul_comm]
          dsimp only at h
          split at h
          · rename_i d1 d2 _
            split at h
            · rename_i hm
              simp only [Option.some.injEq, Prod.mk.injEq] at h
              simp only [Bool.and_eq_true] at hm
              exact hcase_ab d1 d2 hm.1 hm.2 h.1 h.2
            · split at h
              · rename_i e1 e2 _
                split at h
                · rename_i hm
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  simp only [Bool.and_eq_true] at hm
                  exact hcase_ba e1 e2 hm.1 hm.2 h.1 h.2
                · simp at h
              · simp at h
          · rename_i d1 d2 _ _
            split at h
            · rename_i hm
              simp only [Option.some.injEq, Prod.mk.injEq] at h
              simp only [Bool.and_eq_true] at hm
              exact hcase_ba d1 d2 hm.1 hm.2 h.1 h.2
            · simp at h
          · simp at h
      | _ => simp at h
  | _ => rw [hsw] at h; simp at h

/-- Recognize a 1D linear contraction `(W @ x)` / `(W * x).sum(-1)` / `(x * W).sum(1)` in `Spec.Expr`. -/
def analyzeMatVec (e : Expr) : Option (Nat × Nat) :=
  match stripWrappers e with
  | .reduce .add 1 body =>
      match stripWrappers body with
      | .permute inner [1, 0] => analyzeProd2D inner
      | _ => none
  | _ => none

theorem analyzeMatVec_sound (env : Nat → Nat → Int) {e : Expr} {rows width : Nat}
    (h : analyzeMatVec e = some (rows, width)) (hr : 0 < rows) (hw : 0 < width) :
    e.shape = [rows] ∧
    ∀ n, n < rows →
      e.evalInt env [n] =
        specGemv width (fun r k => env 0 (r * width + k)) (fun k => env 1 k) n := by
  have hsh := shape_stripWrappers e
  unfold analyzeMatVec at h
  cases hsw : stripWrappers e with
  | reduce op numAxes body =>
      rw [hsw] at h
      cases op with
      | add =>
          cases numAxes with
          | zero => simp at h
          | succ m =>
              cases m with
              | succ _ => simp at h
              | zero =>
                  simp only [Nat.zero_add] at h
                  cases hbw : stripWrappers body with
                  | permute inner order =>
                      rw [hbw] at h
                      cases order with
                      | nil => simp at h
                      | cons o1 os =>
                          cases o1 with
                          | zero => simp at h
                          | succ o1' =>
                              cases o1' with
                              | succ _ => simp at h
                              | zero =>
                                  cases os with
                                  | nil => simp at h
                                  | cons o2 os2 =>
                                      cases o2 with
                                      | succ _ => simp at h
                                      | zero =>
                                          cases os2 with
                                          | cons _ _ => simp at h
                                          | nil =>
                                              simp only [Nat.zero_add] at h
                                              have ⟨hi_sh, _⟩ := analyzeProd2D_sound env h hr hw
                                              have hbody_sh : body.shape = [width, rows] := by
                                                rw [← shape_stripWrappers body, hbw]
                                                simp [Expr.shape, hi_sh]
                                              refine ⟨by rw [← hsh, hsw]; simp [Expr.shape, hbody_sh], ?_⟩
                                              intro n hn
                                              rw [← evalInt_stripWrappers env e [n], hsw]
                                              simp only [Expr.eval, intOps, hbody_sh, List.take_succ_cons, List.take_zero,
                                                         reduceAxes, specGemv]
                                              have hcongr : ∀ a (f g : Nat → Int), (∀ k, k < a → f k = g k) →
                                                  Blackhole.Semantics.sumInt a f = Blackhole.Semantics.sumInt a g := by
                                                intro a f g hfg
                                                induction a with
                                                | zero => rfl
                                                | succ a ih =>
                                                    simp only [Blackhole.Semantics.sumInt]
                                                    rw [ih (fun k hk => hfg k (by omega)), hfg a (by omega)]
                                              apply hcongr
                                              intro k hk
                                              change body.evalInt env [k, n] = _
                                              rw [← evalInt_stripWrappers env body [k, n], hbw]
                                              dsimp only [Expr.evalInt, Expr.eval]
                                              rw [hi_sh]
                                              have hinv : invPermuteIdx [0 + 1, 0] [rows, width].length [k, n] = [n, k] := rfl
                                              rw [hinv]
                                              exact (analyzeProd2D_sound env h hn hk).2
                  | _ => rw [hbw] at h; simp at h
      | _ => simp at h
  | _ => rw [hsw] at h; simp at h

/-- Verified analyzer: extract `(rows, width, relu, fullProduct)` directly from ANY supported `Spec.Expr`. -/
def analyzeSpec (e : Expr) : Option GemvCheck.Spec :=
  match e.shape with
  | [rows] =>
      if 0 < rows then
        match peelReluChecked rows e with
        | some (hasRelu, inner) =>
            match analyzeMatVec inner with
            | some (r2, width) =>
                if r2 == rows && 0 < width then
                  some ⟨rows, width, hasRelu, requiresFullProduct e⟩
                else none
            | none => none
        | none => none
      else none
  | _ => none

theorem analyzeSpec_sound {e : Expr} {s : GemvCheck.Spec} (h : analyzeSpec e = some s) :
    e.shape = [s.rows] ∧
    s.fullProduct = requiresFullProduct e ∧
    ∀ env n, n < s.rows →
      e.evalInt env [n] =
        GemvCheck.spec s (fun r k => env 0 (r * s.width + k)) (fun k => env 1 k) n := by
  unfold analyzeSpec at h
  cases hsh : e.shape with
  | nil => rw [hsh] at h; simp at h
  | cons rows rest =>
      cases rest with
      | cons _ _ => rw [hsh] at h; simp at h
      | nil =>
          rw [hsh] at h; dsimp only at h
          by_cases hr : 0 < rows
          · simp only [hr, ↓reduceIte] at h
            cases hpr : peelReluChecked rows e with
            | none => rw [hpr] at h; simp at h
            | some pair =>
                rcases pair with ⟨hasRelu, inner⟩
                rw [hpr] at h; dsimp only at h
                cases hmv : analyzeMatVec inner with
                | none => rw [hmv] at h; simp at h
                | some rwPair =>
                    rcases rwPair with ⟨r2, width⟩
                    rw [hmv] at h; dsimp only at h
                    by_cases hc : (r2 == rows && 0 < width) = true
                    · simp only [hc, ↓reduceIte, Option.some.injEq] at h
                      subst h
                      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
                      rcases hc with ⟨rfl, hw⟩
                      refine ⟨rfl, rfl, ?_⟩
                      intro env n hn
                      have ⟨_, _, hpeel⟩ := peelReluChecked_sound env hr hpr
                      have ⟨_, hmat⟩ := analyzeMatVec_sound env hmv hr hw
                      rw [hpeel n hn, hmat n hn]
                      rfl
                    · simp [hc] at h
          · simp [hr] at h

/-- Evaluate a `Blackhole.Graph.Program` on the exact same `env : Nat → Nat → Int` and `idx : Idx`
    used by `Spec.Expr.evalInt`. -/
def evalProgramEnv (width : Nat) (g : Program) (env : Nat → Nat → Int) (idx : Idx) : Int :=
  Program.eval (fun r k => env 0 (r * width + k)) (fun k => env 1 k) g (idx.headD 0)

/-- Fidelity phases used by the projection inside `Program`. -/
def programPhases : Program → Nat
  | .projection p => p.phases
  | .pack _ src => programPhases src

/-- The extractor requires an FP32 accumulator for the single projection.
    No storage policy or numerical error bound can be discharged by this model. -/
def supportedContracts (e : Expr) : Bool :=
  e.contracts.all fun (_, req) =>
    req.storage.isNone && (req.accumulate.isNone || req.accumulate == some .fp32) &&
    req.maxAbsErr.isNone && req.maxRelErr.isNone

/-- Logical GEMV refinement with only the supported contract fields. -/
structure RefinesTensor (spec : Expr) (width : Nat) (cand : Program) : Prop where
  supported : supportedContracts spec = true
  functional : ∀ env idx, inBounds spec.shape idx →
    evalProgramEnv width cand env idx = spec.evalInt env idx
  fullProductContract : requiresFullProduct spec = true →
    ∀ a b, Blackhole.Precision.fpuMul (programPhases cand) a b = a * b

private theorem ready_full_product {s : GemvCheck.Spec} : ∀ {g : Program},
    Ready s g → s.fullProduct = true →
    ∀ a b, Blackhole.Precision.fpuMul (programPhases g) a b = a * b
  | .projection _, ok, hreq, a, b => GemvCheck.full_product ok hreq a b
  | .pack _ _, ok, hreq, a, b => ready_full_product ok.2 hreq a b

/-- Main general verification entry point: proves `RefinesTensor specExpr s.width cand` directly
    from a tinygrad `Spec.Expr` and a Blackhole `Graph.Program`. -/
theorem verifyTensorProgram (specExpr : Expr) (cand : Program) (s : GemvCheck.Spec)
    (hSpec : analyzeSpec specExpr = some s)
    (hSupported : supportedContracts specExpr = true)
    (hReady : Ready s cand)
    (hAct : cand.relu = s.relu) :
    RefinesTensor specExpr s.width cand where
  supported := hSupported
  functional := by
    intro env idx hib
    have ⟨hsh, _, hev⟩ := analyzeSpec_sound hSpec
    rw [hsh] at hib
    cases idx with
    | nil => simp [inBounds] at hib
    | cons n rest =>
        cases rest with
        | cons _ _ => simp [inBounds] at hib
        | nil =>
            have hn : n < s.rows := hib.1
            simp only [evalProgramEnv, List.headD_cons]
            rw [verifyGraph s cand hReady hAct _ _ n hn, ← hev env n hn]
  fullProductContract := by
    intro hreq a b
    have ⟨_, hfp, _⟩ := analyzeSpec_sound hSpec
    rw [← hfp] at hreq
    exact ready_full_product hReady hreq a b

/-- Spec-parameter-free checker: Lean itself derives the contract `s` from `specExpr`
    and proves `RefinesTensor specExpr s.width cand`. Python never supplies a spec struct. -/
private def checkPlan (specExpr : Expr) (cand : Program) : Prop :=
  match analyzeSpec specExpr with
  | some s => Ready s cand ∧ cand.relu = s.relu
  | none => False

instance (rows : Nat) (p : Pack) : Decidable (Pack.Valid rows p) := by
  unfold Pack.Valid; infer_instance

instance (s : GemvCheck.Spec) : ∀ g : Program, Decidable (Ready s g)
  | .projection p => by unfold Ready; infer_instance
  | .pack p src => by
      haveI := instDecidableReady s src
      unfold Ready; infer_instance

instance (specExpr : Expr) (cand : Program) : Decidable (checkPlan specExpr cand) := by
  unfold checkPlan
  cases analyzeSpec specExpr with
  | none => exact isFalse id
  | some s => infer_instance

-- Reject unsupported contracts before comparing expressions containing rational bounds.
def checkTensorProgram (specExpr : Expr) (cand : Program) : Prop :=
  supportedContracts specExpr = true ∧ checkPlan specExpr cand

instance (specExpr : Expr) (cand : Program) : Decidable (checkTensorProgram specExpr cand) := by
  unfold checkTensorProgram
  infer_instance

theorem verifyTensor (specExpr : Expr) (cand : Program)
    (h : checkTensorProgram specExpr cand) :
    ∃ s, analyzeSpec specExpr = some s ∧ RefinesTensor specExpr s.width cand := by
  obtain ⟨supported, h⟩ := h
  unfold checkPlan at h
  cases hSpec : analyzeSpec specExpr with
  | none => rw [hSpec] at h; exact False.elim h
  | some s =>
      rw [hSpec] at h
      exact ⟨s, rfl, verifyTensorProgram specExpr cand s hSpec supported h.1 h.2⟩

end Blackhole.Verify.TensorBridge
