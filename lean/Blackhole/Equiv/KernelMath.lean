/-
  Side B — Trusted Forward Semantics of Stage-4 Blackhole IR + Unified Proved
  Witness-Checked Write-Bijection & Loop-Closing Theorems.
-/
import Blackhole.Equiv.Scalar
import Blackhole.Equiv.TensorSpec

namespace Blackhole.Equiv
open BHField

-- **** 1. Blackhole Face/Tile Geometry ****

structure TileLayout where
  faceGrid : List Nat
  rows     : Nat := 16
  valid    : Option (Nat × Nat) := none
  deriving Repr

def TileLayout.totalFaces (l : TileLayout) : Nat := l.faceGrid.foldl (· * ·) 1

def faceToLogical (l : TileLayout) (face r c : Nat) : List Nat :=
  let gcoords := unflatIndex l.faceGrid face
  let n := gcoords.length
  if n < 2 then [r, c]
  else gcoords.take (n - 2) ++ [gcoords.getD (n - 2) 0 * l.rows + r, gcoords.getD (n - 1) 0 * 16 + c]

def logicalToFace (l : TileLayout) (coords : List Nat) : Nat × Nat × Nat :=
  let n := coords.length
  if n < 2 then (0, coords.getD 0 0, coords.getD 1 0)
  else
    let (row, col) := (coords.getD (n - 2) 0, coords.getD (n - 1) 0)
    let tr := if l.rows == 0 then 0 else row / l.rows
    let r  := if l.rows == 0 then 0 else row % l.rows
    (flatIndex l.faceGrid (coords.take (n - 2) ++ [tr, col / 16]), r, col % 16)

def readTiledInput {R : Type} [BHField R]
    (env : Nat → List Nat → R) (slot : Nat) (l : TileLayout) (logicalShape : List Nat) (face r c : Nat) : R :=
  let coords := faceToLogical l face r c
  match l.valid with
  | none => env slot [flatIndex logicalShape coords]
  | some (vh, vw) =>
      let n := coords.length
      if decide (coords.getD (n - 2) 0 < vh ∧ coords.getD (n - 1) 0 < vw) then env slot [flatIndex logicalShape coords] else zero

-- **** 2. Forward Tile-Function Primitives ****

abbrev TileFn (R : Type) := Nat → Nat → Nat → R

def sliceTile {R : Type} (fn : TileFn R) (off : Nat) (pitch : Nat := 1) : TileFn R := fun f r c => fn (off + f * pitch) r c
def sliceTile2D {R : Type} (fn : TileFn R) (off rowFaces rowPitch : Nat) : TileFn R := fun f r c => fn (off + (f / rowFaces) * rowPitch + f % rowFaces) r c

-- A contiguous store returns a new version. Only the written faces change;
-- untouched locations keep their previous (possibly unknown) values.
def patchTile {R : Type} (old : TileFn R) (off count : Nat) (value : TileFn R) : TileFn R :=
  fun f r c => if off ≤ f ∧ f < off + count then value (f - off) r c else old f r c

theorem sliceTile_patchTile {R : Type} (old value : TileFn R) (off count f r c : Nat) (hf : f < count) :
    sliceTile (patchTile old off count value) off 1 f r c = value f r c := by
  simp [sliceTile, patchTile, hf]

def unpackTranspose {R : Type} (fn : TileFn R) : TileFn R := fun f r c => fn f c r

def fpuMma {R : Type} [BHField R] (acc b a : TileFn R) (aFaces : Nat) : TileFn R :=
  fun f r c => add (acc f r c) (sumN 16 fun kk => mul (b (if aFaces > 1 then f / aFaces else f) r kk) (a (if aFaces > 1 then f % aFaces else 0) kk c))

def fpuAdd {R : Type} [BHField R] (b a : TileFn R) : TileFn R := fun f r c => add (b f r c) (a f r c)
def fpuSub {R : Type} [BHField R] (a b : TileFn R) : TileFn R := fun f r c => sub (a f r c) (b f r c)
def fpuMulAcc {R : Type} [BHField R] (acc b a : TileFn R) : TileFn R := fun f r c => add (acc f r c) (mul (b f r c) (a f r c))

def fpuBcastSrc {R : Type} (x : TileFn R) (srcFaces bcast : Nat) : TileFn R :=
  fun f r c => x (if bcast != 0 && srcFaces == 1 then 0 else f) (if bcast == 2 || bcast == 3 then 0 else r) (if bcast == 1 || bcast == 3 then 0 else c)

def sfpuRowReduce {R : Type} [BHField R] (op : ReduceOp) (x : TileFn R) : TileFn R :=
  fun f r _ => match op with | .add => sumN 16 (fun kc => x f r kc) | .max => maxN 16 (fun kc => x f r kc)

def sfpuColReduce {R : Type} [BHField R] (op : ReduceOp) (rows : Nat) (x : TileFn R) : TileFn R :=
  fun f _ c => match op with | .add => sumN rows (fun kr => x f kr c) | .max => maxN rows (fun kr => x f kr c)

def sfpuAllReduce {R : Type} [BHField R] (op : ReduceOp) (faces : Nat) (validW : Option Nat) (x : TileFn R) : TileFn R :=
  fun _ _ _ => match op with
    | .add => sumN faces fun kf => sumN 16 fun kc => match validW with | some vw => if decide (kf * 16 + kc < vw) then x kf 0 kc else zero | none => x kf 0 kc
    | .max => maxN faces fun kf => maxN 16 fun kc => match validW with | some vw => if decide (kf * 16 + kc < vw) then x kf 0 kc else negInf | none => x kf 0 kc

def sfpuBcast {R : Type} (x : TileFn R) (row? col? : Option Nat) : TileFn R := fun f r c => x f (row?.getD r) (col?.getD c)

def sfpuSwapAdjacent {R : Type} (x : TileFn R) : TileFn R :=
  fun f r c => let base := (c / 2) * 2; if decide (c % 2 < 1) then x f r (base + 1) else x f r base

def sfpuRotatePairs {R : Type} [BHField R] (x : TileFn R) : TileFn R :=
  fun f r c => let base := (c / 2) * 2; if decide (c % 2 < 1) then neg (x f r (base + 1)) else x f r base

def sfpuShiftRows {R : Type} [BHField R] (by_ : Int) (rows : Nat) (x : TileFn R) : TileFn R :=
  fun f r c => if by_ == 0 then x f r c else if by_ > 0 then let sh := by_.toNat; if decide (r < sh) then zero else x f (r - sh) c
               else let sh := (-by_).toNat; if decide (r + sh < rows) then x f (r + sh) c else zero

def sfpuShiftCols {R : Type} [BHField R] (by_ : Int) (x : TileFn R) : TileFn R :=
  fun f r c => if by_ == 0 then x f r c else if by_ > 0 then let sh := by_.toNat; if decide (c < sh) then zero else x f r (c - sh)
               else let sh := (-by_).toNat; if decide (c + sh < 16) then x f r (c + sh) else zero

def sfpuSortStep {R : Type} [BHField R] (dist size : Nat) (desc : Bool) (x : TileFn R) : TileFn R :=
  fun f r c =>
    let isLo := (c / dist) % 2 == 0
    let base := (c / (2 * dist)) * (2 * dist) + c % dist
    let (le, he) := (x f r base, x f r (base + dist))
    let rev := size < 16 && (c / size) % 2 == 1
    if (if desc then isLo == rev else isLo != rev) then min le he else max le he

def listGetIte {R : Type} [BHField R] : List (TileFn R) → Nat → Nat → Nat → Nat → R
  | [], _, _, _, _       => zero
  | x :: xs, i, lf, r, c => if i = 0 then x lf r c else listGetIte xs (i - 1) lf r c

def sfpuStack {R : Type} [BHField R] (xs : List (TileFn R)) (pieceFaces : Nat) : TileFn R :=
  fun f r c => listGetIte xs (if pieceFaces ≤ 1 then f else f / pieceFaces) (if pieceFaces ≤ 1 then 0 else f % pieceFaces) r c

def commGather {R : Type} (senderVal : Nat → TileFn R) (invSender : Nat → Nat) (srcFaces : Nat) : TileFn R :=
  fun f r c => senderVal (invSender (if srcFaces ≤ 1 then f else f / srcFaces)) (if srcFaces ≤ 1 then 0 else f % srcFaces) r c

def packMask {R : Type} [BHField R] (x : TileFn R) (nr nc rows mh mw : Nat) (fill : R) : TileFn R :=
  fun f r c =>
    let fr := if nr == 1 then 0 else (f / nc) % nr
    let fc := if nc == 1 then 0 else f % nc
    if decide (fr * rows + r < mh ∧ fc * 16 + c < mw) then x f r c else fill

def packRelu {R : Type} [BHField R] (x : TileFn R) : TileFn R := fun f r c => relu (x f r c)
def packReluThresh {R : Type} [BHField R] (x : TileFn R) (thresh : R) : TileFn R := fun f r c => min (relu (x f r c)) thresh

-- **** 3. Proved Imperative Loop-Closing Theorems ****

def loopFold {α : Type} (init : α) (step : Nat → α → α) : Nat → α
  | 0     => init
  | n + 1 => step n (loopFold init step n)

@[simp] theorem loopFold_id {α : Type} (init : α) (n : Nat) :
    loopFold init (fun _ acc => acc) n = init := by
  induction n with | zero => rfl | succ n ih => exact ih

theorem loopFold_congr {α : Type} {init1 init2 : α} {step1 step2 : Nat → α → α} (n : Nat)
    (hinit : init1 = init2) (hstep : ∀ k s, k < n → step1 k s = step2 k s) :
    loopFold init1 step1 n = loopFold init2 step2 n := by
  induction n with | zero => exact hinit | succ n ih => simp only [loopFold]; rw [ih (fun k s hk => hstep k s (Nat.lt_succ_of_lt hk)), hstep n _ (Nat.lt_succ_self n)]

-- Close a loop that fills a scratch tile one contiguous group at a time.
-- This also covers zero iterations and a trailing region left untouched.
theorem loopFold_patchTile {R : Type} (n width : Nat) (init : TileFn R) (value : Nat → TileFn R) :
    loopFold init (fun k acc => patchTile acc (k * width) width (value k)) n =
      fun f r c => if f < n * width then value (f / width) (f % width) r c else init f r c := by
  induction n with
  | zero => simp [loopFold]
  | succ n ih =>
    funext f r c
    rw [loopFold, ih, patchTile]
    rw [Nat.succ_mul]
    by_cases h : n * width ≤ f ∧ f < n * width + width
    · have hd : f / width = n := Nat.div_eq_of_lt_le h.1 (by rw [Nat.succ_mul]; exact h.2)
      have hm : f % width = f - n * width := by rw [Nat.mod_eq_sub_div_mul, hd, Nat.mul_comm]
      rw [ite_eq_left h, ite_eq_left h.2, hd, hm]
    · rw [ite_eq_right h]; simp only [show f < n * width + width ↔ f < n * width by omega]

theorem loopFold_patchFace {R : Type} (n : Nat) (init : TileFn R) (value : Nat → TileFn R) :
    loopFold init (fun k acc => patchTile acc k 1 (value k)) n =
      fun f r c => if f < n then value f 0 r c else init f r c := by
  simpa [Nat.mod_one] using loopFold_patchTile n 1 init value

theorem loopFold_add {R : Type} [BHField R] (n : Nat) (init : TileFn R) (delta : Nat → TileFn R) :
    ∀ f r c, loopFold init (fun k acc f r c => add (acc f r c) (delta k f r c)) n f r c = add (init f r c) (sumN n fun k => delta k f r c) := by
  induction n with | zero => intro f r c; simp [loopFold, sumN, add_zero] | succ n ih => intro f r c; simp only [loopFold, sumN]; rw [ih, add_assoc]

theorem loopFold_add_zero {R : Type} [BHField R] (n : Nat) (delta : Nat → TileFn R) :
    ∀ f r c, loopFold (fun _ _ _ => (zero : R)) (fun k acc f r c => add (acc f r c) (delta k f r c)) n f r c = sumN n (fun k => delta k f r c) := by
  intro f r c; rw [loopFold_add, zero_add]

theorem loopFold_add_fn {R : Type} [BHField R] (n : Nat) (init : TileFn R) (delta : Nat → TileFn R) :
    loopFold init (fun k acc f r c => add (acc f r c) (delta k f r c)) n = fun f r c => add (init f r c) (sumN n fun k => delta k f r c) := by
  funext f r c; exact loopFold_add n init delta f r c

theorem loopFold_fpuMma {R : Type} [BHField R] (n : Nat) (init : TileFn R) (b a : Nat → TileFn R) (af : Nat) :
    ∀ f r c, loopFold init (fun k acc => fpuMma acc (b k) (a k) af) n f r c =
      add (init f r c) (sumN n fun k => sumN 16 fun kk => mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) :=
  loopFold_add n init _

theorem loopFold_fpuMma_fn {R : Type} [BHField R] (n : Nat) (init : TileFn R) (b a : Nat → TileFn R) (af : Nat) :
    loopFold init (fun k acc => fpuMma acc (b k) (a k) af) n =
      fun f r c => add (init f r c) (sumN n fun k => sumN 16 fun kk => mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) := by
  funext f r c; exact loopFold_fpuMma n init b a af f r c

theorem loopFold_fpuMma_zero {R : Type} [BHField R] (n : Nat) (b a : Nat → TileFn R) (af : Nat) :
    ∀ f r c, loopFold (fun _ _ _ => (zero : R)) (fun k acc => fpuMma acc (b k) (a k) af) n f r c =
      sumN n (fun k => sumN 16 fun kk => mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) :=
  loopFold_add_zero n _

-- The first pack overwrites arbitrary scratch. A zero-trip loop preserves it.
theorem loopFold_l1_acc {R : Type} [BHField R] (n : Nat) (init : TileFn R) (delta : Nat → TileFn R) :
    ∀ f r c, loopFold init (fun k acc f r c => if 0 < k then add (acc f r c) (delta k f r c) else delta k f r c) n f r c =
      if n = 0 then init f r c else sumN n (fun k => delta k f r c) := by
  induction n with
  | zero => intros; rfl
  | succ k ih =>
    intro f r c
    rw [loopFold, ih]
    cases k <;> simp [sumN, zero_add]

theorem loopFold_prod2 {α β : Type} (init1 : α) (init2 : β) (step1 : Nat → α → α) (step2 : Nat → β → β) (n : Nat) :
    loopFold (init1, init2) (fun k (st : α × β) => (step1 k st.1, step2 k st.2)) n = (loopFold init1 step1 n, loopFold init2 step2 n) := by
  induction n with | zero => rfl | succ k ih => simp only [loopFold, ih]

theorem loopFold_prod2_fpuMma {R : Type} [BHField R] (init1 init2 : TileFn R) (b1 a1 b2 a2 : Nat → TileFn R) (af1 af2 n : Nat) :
    loopFold (init1, init2) (fun k (st : TileFn R × TileFn R) => (fpuMma st.1 (b1 k) (a1 k) af1, fpuMma st.2 (b2 k) (a2 k) af2)) n =
    (loopFold init1 (fun k acc => fpuMma acc (b1 k) (a1 k) af1) n, loopFold init2 (fun k acc => fpuMma acc (b2 k) (a2 k) af2) n) :=
  loopFold_prod2 init1 init2 (fun k acc => fpuMma acc (b1 k) (a1 k) af1) (fun k acc => fpuMma acc (b2 k) (a2 k) af2) n

theorem loopFold_prod2_add {R : Type} [BHField R] (init1 init2 : TileFn R) (d1 d2 : Nat → TileFn R) (n : Nat) :
    loopFold (init1, init2) (fun k (st : TileFn R × TileFn R) => (fun f r c => add (st.1 f r c) (d1 k f r c), fun f r c => add (st.2 f r c) (d2 k f r c))) n =
    (loopFold init1 (fun k acc f r c => add (acc f r c) (d1 k f r c)) n, loopFold init2 (fun k acc f r c => add (acc f r c) (d2 k f r c)) n) :=
  loopFold_prod2 init1 init2 (fun k acc f r c => add (acc f r c) (d1 k f r c)) (fun k acc f r c => add (acc f r c) (d2 k f r c)) n

theorem loopFold_max {R : Type} [BHField R] (n : Nat) (init : TileFn R) (delta : Nat → TileFn R) :
    ∀ f r c, loopFold init (fun k acc f r c => max (acc f r c) (delta k f r c)) n f r c = max (init f r c) (maxN n fun k => delta k f r c) := by
  induction n with | zero => intro f r c; simp [loopFold, maxN, max_negInf_right] | succ n ih => intro f r c; simp only [loopFold, maxN]; rw [ih, max_assoc]

def onlineSoftmaxStepTile {R : Type} [BHField R] (sc v : Nat → TileFn R)
    (k : Nat) (st : TileFn R × TileFn R × TileFn R) : TileFn R × TileFn R × TileFn R :=
  let (m, l, o) := st
  let m1 : TileFn R := fun f r c => max (m f r c) (sfpuRowReduce .max (sc k) f r c)
  let alpha : TileFn R := fun f r c => exp (sub (m f r c) (m1 f r c))
  let pw : TileFn R := fun f r c => exp (sub (sc k f r c) (m1 f r c))
  (m1, fun f r c => add (mul (l f r c) (alpha f r c)) (sfpuRowReduce .add pw f r c),
       fpuMma (fun f r c => mul (o f r c) (alpha f r c)) pw (v k) 1)

theorem loopFold_onlineSoftmaxBlock_inv {R : Type} [BHField R] (nb : Nat) (sc v : Nat → TileFn R) (f r : Nat) :
    let res := loopFold ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R))) (onlineSoftmaxStepTile sc v) nb
    let scores : Nat → R := fun j => sc (j / 16) f r (j % 16)
    let mStar : R := maxN (nb * 16) scores
    (∀ c, res.1 f r c = mStar) ∧
    (∀ c, res.2.1 f r c = sumN (nb * 16) (fun j => exp (sub (scores j) mStar))) ∧
    (∀ c, res.2.2 f r c = sumN (nb * 16) (fun j => mul (exp (sub (scores j) mStar)) (v (j / 16) 0 (j % 16) c))) := by
  induction nb with
  | zero => exact ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
  | succ t ih =>
    rcases ih with ⟨hm_ih, hl_ih, ho_ih⟩
    have hdiv : ∀ j, j < 16 → (t * 16 + j) / 16 = t := fun _ _ => by omega
    have hmod : ∀ j, j < 16 → (t * 16 + j) % 16 = j := fun _ _ => by omega
    have hm_step : max (maxN (t * 16) (fun j => sc (j / 16) f r (j % 16))) (maxN 16 (fun kc => sc t f r kc)) =
                   maxN ((t + 1) * 16) (fun j => sc (j / 16) f r (j % 16)) := by
      rw [Nat.succ_mul, maxN_split]; congr 1; exact maxN_congr fun j hj => by rw [hdiv j hj, hmod j hj]
    refine ⟨fun c => by dsimp only [loopFold, onlineSoftmaxStepTile, sfpuRowReduce]; rw [hm_ih c]; exact hm_step, ?_, ?_⟩
    · intro c; dsimp only [loopFold, onlineSoftmaxStepTile, sfpuRowReduce]; simp only [hm_ih, hl_ih c, hm_step]
      rw [sumN_mul, Nat.succ_mul, sumN_split]; congr 1
      · exact sumN_congr fun _ _ => exp_sub_mul _ _ _
      · exact sumN_congr fun j hj => by rw [hdiv j hj, hmod j hj]
    · intro c; dsimp only [loopFold, onlineSoftmaxStepTile, sfpuRowReduce, fpuMma]
      simp only [Nat.not_lt_of_le (Nat.le_refl 1), ↓reduceIte, hm_ih, ho_ih c, hm_step]
      rw [sumN_mul, Nat.succ_mul, sumN_split]; congr 1
      · exact sumN_congr fun _ _ => by rw [mul_comm (exp _) (v _ 0 _ c), mul_assoc, exp_sub_mul, mul_comm (v _ 0 _ c)]
      · exact sumN_congr fun j hj => by rw [hdiv j hj, hmod j hj]

theorem loopFold_onlineSoftmaxBlock {R : Type} [BHField R] (nb : Nat) (sc v : Nat → TileFn R) (f r c : Nat) :
    let res := loopFold ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R))) (onlineSoftmaxStepTile sc v) nb
    let scores : Nat → R := fun j => sc (j / 16) f r (j % 16)
    let mStar : R := maxN (nb * 16) scores
    mul (res.2.2 f r c) (recip (res.2.1 f r c)) =
      sumN (nb * 16) (fun j => mul (mul (exp (sub (scores j) mStar)) (recip (sumN (nb * 16) fun k => exp (sub (scores k) mStar)))) (v (j / 16) 0 (j % 16) c)) := by
  rcases loopFold_onlineSoftmaxBlock_inv nb sc v f r with ⟨_, hl, ho⟩
  dsimp only; rw [hl c, ho c, sumN_mul]
  exact sumN_congr fun _ _ => by rw [mul_assoc, mul_comm (v _ 0 _ c), ← mul_assoc]

-- **** 4. Unified Multi-Core Write-Bijection Semantics (Full, Sharded, Multi-Write, Partial In-Place) ****

structure MultiWrites (R : Type) where
  outLayout  : TileLayout
  cores      : Nat
  numStmts   : Nat
  trips      : Nat → Nat → Nat
  active     : Nat → Nat → Nat → Bool
  localFaces : Nat → Nat
  writeOff   : Nat → Nat → Nat → Nat
  writeVal   : Nat → Nat → Nat → TileFn R

structure WriteWitness where
  hit     : Nat → Bool := fun _ => true
  invStmt : Nat → Nat  := fun _ => 0
  invCid  : Nat → Nat
  invI    : Nat → Nat
  invLf   : Nat → Nat

def ValidBijection {R : Type} (w : MultiWrites R) (wit : WriteWitness) : Prop :=
  let N := w.outLayout.totalFaces
  (∀ f, f < N → wit.hit f = true →
    let s := wit.invStmt f
    s < w.numStmts ∧ wit.invCid f < w.cores ∧ wit.invI f < w.trips s (wit.invCid f) ∧
    w.active s (wit.invCid f) (wit.invI f) = true ∧ wit.invLf f < w.localFaces s ∧
    w.writeOff s (wit.invCid f) (wit.invI f) + wit.invLf f = f) ∧
  (∀ s cid i lf, s < w.numStmts → cid < w.cores → i < w.trips s cid → w.active s cid i = true → lf < w.localFaces s →
    let f := w.writeOff s cid i + lf
    f < N ∧ wit.hit f = true ∧ wit.invStmt f = s ∧ wit.invCid f = cid ∧ wit.invI f = i ∧ wit.invLf f = lf)

theorem writes_disjoint_of_bijection {R : Type} (w : MultiWrites R) (wit : WriteWitness) (h : ValidBijection w wit) :
    ∀ s1 c1 i1 l1 s2 c2 i2 l2,
      s1 < w.numStmts → c1 < w.cores → i1 < w.trips s1 c1 → w.active s1 c1 i1 = true → l1 < w.localFaces s1 →
      s2 < w.numStmts → c2 < w.cores → i2 < w.trips s2 c2 → w.active s2 c2 i2 = true → l2 < w.localFaces s2 →
      w.writeOff s1 c1 i1 + l1 = w.writeOff s2 c2 i2 + l2 → s1 = s2 ∧ c1 = c2 ∧ i1 = i2 ∧ l1 = l2 := by
  intro s1 c1 i1 l1 s2 c2 i2 l2 hs1 hc1 hi1 ha1 hl1 hs2 hc2 hi2 ha2 hl2 heq
  have h1 := h.2 s1 c1 i1 l1 hs1 hc1 hi1 ha1 hl1
  have h2 := h.2 s2 c2 i2 l2 hs2 hc2 hi2 ha2 hl2
  rw [heq] at h1
  exact ⟨h1.2.2.1.symm.trans h2.2.2.1, h1.2.2.2.1.symm.trans h2.2.2.2.1,
         h1.2.2.2.2.1.symm.trans h2.2.2.2.2.1, h1.2.2.2.2.2.symm.trans h2.2.2.2.2.2⟩

-- The generated obligation requires ValidBijection for both output kinds and
-- total coverage for fresh outputs. These functions only perform the lookup.
def evalMultiOut {R : Type} (w : MultiWrites R) (wit : WriteWitness) (coords : List Nat) : R :=
  let (f, r, c) := logicalToFace w.outLayout coords
  w.writeVal (wit.invStmt f) (wit.invCid f) (wit.invI f) (wit.invLf f) r c

def evalPartialOut {R : Type} (w : MultiWrites R) (wit : WriteWitness) (fallback : TileFn R) (coords : List Nat) : R :=
  let (f, r, c) := logicalToFace w.outLayout coords
  if wit.hit f then w.writeVal (wit.invStmt f) (wit.invCid f) (wit.invI f) (wit.invLf f) r c else fallback f r c

-- Read-after-write and frame rules for disjoint updates. The caller need only
-- reason about the forward program, not how its inverse witness was chosen.
theorem evalPartialOut_written {R : Type} {w : MultiWrites R} {wit : WriteWitness}
    (valid : ValidBijection w wit) (old : TileFn R) (coords : List Nat)
    (s cid i lf r c : Nat) (hs : s < w.numStmts) (hc : cid < w.cores)
    (hi : i < w.trips s cid) (ha : w.active s cid i = true) (hl : lf < w.localFaces s)
    (atFace : logicalToFace w.outLayout coords = (w.writeOff s cid i + lf, r, c)) :
    evalPartialOut w wit old coords = w.writeVal s cid i lf r c := by
  obtain ⟨_, hit, stmt, worker, trip, localFace⟩ := valid.2 s cid i lf hs hc hi ha hl
  simp only [evalPartialOut, atFace, hit, ↓reduceIte, stmt, worker, trip, localFace]

theorem evalPartialOut_untouched {R : Type} {w : MultiWrites R} {wit : WriteWitness}
    (valid : ValidBijection w wit) (old : TileFn R) (coords : List Nat)
    (f r c : Nat) (atFace : logicalToFace w.outLayout coords = (f, r, c))
    (hf : f < w.outLayout.totalFaces)
    (untouched : ∀ s cid i lf, s < w.numStmts → cid < w.cores → i < w.trips s cid →
      w.active s cid i = true → lf < w.localFaces s → w.writeOff s cid i + lf ≠ f) :
    evalPartialOut w wit old coords = old f r c := by
  have miss : wit.hit f ≠ true := by
    intro h
    obtain ⟨hs, hc, hi, ha, hl, he⟩ := valid.1 f hf h
    exact untouched _ _ _ _ hs hc hi ha hl he
  simp only [evalPartialOut, atFace, ite_eq_right miss]

-- Author-supplied inverse maps are proof hints, not choices of semantics.
-- Even the set of replaced faces is fixed by the program.
theorem evalPartialOut_unique {R : Type} {w : MultiWrites R} {a b : WriteWitness}
    (ha : ValidBijection w a) (hb : ValidBijection w b) (old : TileFn R) (coords : List Nat)
    (hf : (logicalToFace w.outLayout coords).1 < w.outLayout.totalFaces) :
    evalPartialOut w a old coords = evalPartialOut w b old coords := by
  obtain ⟨f, r, c, h⟩ : ∃ f r c, logicalToFace w.outLayout coords = (f, r, c) :=
    ⟨_, _, _, rfl⟩
  rw [h] at hf
  by_cases e : a.hit f = true
  · obtain ⟨hs, hc, hi, active, hl, he⟩ := ha.1 f hf e
    have loc := h.trans (congrArg (fun x => (x, r, c)) he.symm)
    exact (evalPartialOut_written ha old coords _ _ _ _ _ _ hs hc hi active hl loc).trans
      (evalPartialOut_written hb old coords _ _ _ _ _ _ hs hc hi active hl loc).symm
  · have absent := fun s cid i lf hs hc hi active hl (he : w.writeOff s cid i + lf = f) =>
      e (he ▸ (ha.2 s cid i lf hs hc hi active hl).2.1)
    exact (evalPartialOut_untouched ha old coords f r c h hf absent).trans
      (evalPartialOut_untouched hb old coords f r c h hf absent).symm

theorem validBijection_of_decidable {R : Type} (w : MultiWrites R) (wit : WriteWitness)
    (h1 : (List.range w.outLayout.totalFaces).all (fun f =>
      !wit.hit f ||
      (let (s, c, i, lf) := (wit.invStmt f, wit.invCid f, wit.invI f, wit.invLf f)
       decide (s < w.numStmts) && decide (c < w.cores) && decide (i < w.trips s c) && w.active s c i &&
       decide (lf < w.localFaces s) && (w.writeOff s c i + lf == f))) = true)
    (h2 : (List.range w.numStmts).all (fun s =>
      (List.range w.cores).all (fun cid =>
        (List.range (w.trips s cid)).all (fun i =>
          !w.active s cid i ||
          (List.range (w.localFaces s)).all (fun lf =>
            let f := w.writeOff s cid i + lf
            decide (f < w.outLayout.totalFaces) && wit.hit f &&
            (wit.invStmt f == s) && (wit.invCid f == cid) && (wit.invI f == i) && (wit.invLf f == lf))))) = true) :
    ValidBijection w wit := by
  constructor
  · intro f hf hhit
    have hall := List.all_eq_true.mp h1 f (List.mem_range.mpr hf)
    simp only [hhit, Bool.not_true, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc] at hall
    exact hall
  · intro s cid i lf hs hc hi ha hlf
    have hs' := List.all_eq_true.mp h2 s (List.mem_range.mpr hs)
    have hc' := List.all_eq_true.mp hs' cid (List.mem_range.mpr hc)
    have hi' := List.all_eq_true.mp hc' i (List.mem_range.mpr hi)
    simp only [ha, Bool.not_true, Bool.false_or] at hi'
    have hlf' := List.all_eq_true.mp hi' lf (List.mem_range.mpr hlf)
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc] at hlf'
    exact hlf'

-- **** 5. Universal `g.shard(N)` Bijection Theorem ****

def shardStart (N cores cid : Nat) : Nat := cid * (N / cores) + (if cid < N % cores then cid else N % cores)
def shardTrips (N cores cid : Nat) : Nat := N / cores + (if cid < N % cores then 1 else 0)
def shardInvCid (N cores f : Nat) : Nat :=
  let (q, rem) := (N / cores, N % cores); let split := rem * (q + 1)
  if f < split then f / (q + 1) else if q == 0 then f else rem + (f - split) / q
def shardInvI (N cores f : Nat) : Nat :=
  let (q, rem) := (N / cores, N % cores); let split := rem * (q + 1)
  if f < split then f % (q + 1) else if q == 0 then 0 else (f - split) % q

private theorem shard_bijection_nat (N C : Nat) (hC : C > 0) :
    (∀ f, f < N → shardInvCid N C f < C ∧ shardInvI N C f < shardTrips N C (shardInvCid N C f) ∧
                  shardStart N C (shardInvCid N C f) + shardInvI N C f = f) ∧
    (∀ cid i, cid < C → i < shardTrips N C cid →
      let f := shardStart N C cid + i
      f < N ∧ shardInvCid N C f = cid ∧ shardInvI N C f = i) := by
  have hdiv : C * (N / C) + N % C = N := by have := Nat.div_add_mod N C; omega
  have hrem : N % C < C := Nat.mod_lt N hC
  generalize hq : N / C = q at hdiv; generalize hr : N % C = rem at hdiv hrem
  constructor
  · intro f hf
    simp only [shardInvCid, shardInvI, shardStart, shardTrips, hq, hr]
    by_cases hlt : f < rem * (q + 1)
    · have hcid_lt : f / (q + 1) < rem := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)
      have hdm : f / (q + 1) * (q + 1) + f % (q + 1) = f := by rw [Nat.mul_comm]; exact Nat.div_add_mod f (q + 1)
      have hmul : f / (q + 1) * q + f / (q + 1) = f / (q + 1) * (q + 1) := (Nat.mul_succ _ _).symm
      simp only [hlt, ↓reduceIte, hcid_lt]
      exact ⟨Nat.lt_trans hcid_lt hrem, Nat.mod_lt f (Nat.succ_pos q), by omega⟩
    · by_cases hq0 : q = 0
      · subst hq0; omega
      · have hqpos := Nat.pos_of_ne_zero hq0
        have hqbeq : (q == 0) = false := beq_false_of_ne hq0
        have hsum : rem * (q + 1) + (C - rem) * q = N := by
          have h1 : rem * (q + 1) = rem * q + rem := Nat.mul_succ rem q
          have h2 : (C - rem) * q + rem * q = C * q := by rw [← Nat.add_mul, Nat.sub_add_cancel (Nat.le_of_lt hrem)]
          omega
        have hq_lt : (f - rem * (q + 1)) / q < C - rem := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm q (C - rem)]; omega)
        have hnot_lt : ¬(rem + (f - rem * (q + 1)) / q < rem) := Nat.not_lt.mpr (Nat.le_add_right _ _)
        have hdm : (f - rem * (q + 1)) / q * q + (f - rem * (q + 1)) % q = f - rem * (q + 1) := by rw [Nat.mul_comm]; exact Nat.div_add_mod _ q
        have hexp : (rem + (f - rem * (q + 1)) / q) * q + rem = rem * (q + 1) + (f - rem * (q + 1)) / q * q := by rw [Nat.add_mul, Nat.mul_succ]; omega
        simp only [hlt, ↓reduceIte, hqbeq, Bool.false_eq_true, hnot_lt, Nat.add_zero]
        exact ⟨by omega, Nat.mod_lt _ hqpos, by omega⟩
  · intro cid i hc hi
    simp only [shardInvCid, shardInvI, shardStart, shardTrips, hq, hr] at hi ⊢
    by_cases hcr : cid < rem
    · simp only [hcr, ↓reduceIte] at hi ⊢
      have hbase : cid * q + cid = cid * (q + 1) := (Nat.mul_succ _ _).symm
      have hf_lt_split : cid * q + cid + i < rem * (q + 1) := by have h1 := Nat.mul_le_mul_right (q + 1) hcr; rw [Nat.succ_mul] at h1; omega
      have hf_lt_N : cid * q + cid + i < N := by
        have h1 : rem * q ≤ C * q := Nat.mul_le_mul_right q (Nat.le_of_lt hrem)
        have h2 : rem * (q + 1) = rem * q + rem := Nat.mul_succ rem q; omega
      have hdiv_eq : (cid * q + cid + i) / (q + 1) = cid := by rw [hbase, Nat.mul_comm cid (q + 1), Nat.mul_add_div (Nat.succ_pos q), Nat.div_eq_of_lt hi, Nat.add_zero]
      have hmod_eq : (cid * q + cid + i) % (q + 1) = i := by rw [hbase, Nat.mul_comm cid (q + 1), Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
      simp only [hf_lt_split, ↓reduceIte, hdiv_eq, hmod_eq]; exact ⟨hf_lt_N, trivial, trivial⟩
    · simp only [hcr, ↓reduceIte, Nat.add_zero] at hi ⊢
      have hqpos : q > 0 := by omega
      have hqbeq : (q == 0) = false := beq_false_of_ne (Nat.ne_of_gt hqpos)
      have hsplit : rem * (q + 1) = rem * q + rem := Nat.mul_succ rem q
      have hge_split : ¬(cid * q + rem + i < rem * (q + 1)) := by have h1 : rem * q ≤ cid * q := Nat.mul_le_mul_right q (by omega); omega
      have hf_lt_N : cid * q + rem + i < N := by have h1 := Nat.mul_le_mul_right q hc; rw [Nat.succ_mul] at h1; omega
      have hsub : cid * q + rem + i - rem * (q + 1) = (cid - rem) * q + i := by
        have h1 : (cid - rem) * q + rem * q = cid * q := by rw [← Nat.add_mul, Nat.sub_add_cancel (by omega)]
        omega
      have hdiv_eq : ((cid - rem) * q + i) / q = cid - rem := by rw [Nat.mul_comm (cid - rem) q, Nat.mul_add_div hqpos, Nat.div_eq_of_lt hi, Nat.add_zero]
      have hmod_eq : ((cid - rem) * q + i) % q = i := by rw [Nat.mul_comm (cid - rem) q, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
      simp only [hge_split, ↓reduceIte, hqbeq, Bool.false_eq_true, hsub, hdiv_eq, hmod_eq]; exact ⟨hf_lt_N, by omega, trivial⟩

theorem shard_bijection_valid {R : Type} (w : MultiWrites R) (hcores : w.cores > 0) (hstmts : w.numStmts = 1)
    (hact : ∀ cid i, w.active 0 cid i = true) (hlf : w.localFaces 0 = 1)
    (htrips : ∀ cid, w.trips 0 cid = shardTrips w.outLayout.totalFaces w.cores cid)
    (hoff : ∀ cid i, w.writeOff 0 cid i = shardStart w.outLayout.totalFaces w.cores cid + i) :
    ValidBijection w { invCid := shardInvCid w.outLayout.totalFaces w.cores, invI := shardInvI w.outLayout.totalFaces w.cores, invLf := fun _ => 0 } := by
  have h := shard_bijection_nat w.outLayout.totalFaces w.cores hcores
  constructor
  · intro f hf _
    rcases h.1 f hf with ⟨hc, hi, heq⟩
    refine ⟨by dsimp only; omega, hc, ?_, hact _ _, by dsimp only; omega, ?_⟩
    · dsimp only; rw [htrips]; exact hi
    · dsimp only; rw [hoff, Nat.add_zero]; exact heq
  · intro s cid i lf hs hc hi _ hlf'
    have hs0 : s = 0 := by omega
    subst hs0
    have hlf0 : lf = 0 := by omega
    subst hlf0
    rw [htrips] at hi
    rcases h.2 cid i hc hi with ⟨hf, hcid, hi'⟩
    rw [hoff, Nat.add_zero]
    exact ⟨hf, rfl, rfl, hcid, hi', rfl⟩

-- **** 6. 2-Card TP=2 Environment ****

abbrev TwoCardEnv (R : Type) := Bool → Nat → List Nat → R
def swapCard (c : Bool) : Bool := !c

end Blackhole.Equiv
