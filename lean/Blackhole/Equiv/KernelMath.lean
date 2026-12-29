/-
  Phase 3b (Side B — Trusted ~160 LOC Forward Semantics):
  Forward mathematical semantics of Stage-4 Blackhole IR (`MathProgram`) + proved
  witness-checked write-bijection & loop-closing lifting theorems.
  ZERO `lift.py` heuristics are trusted!
-/
import Blackhole.Equiv.Scalar
import Blackhole.Equiv.TensorSpec

namespace Blackhole.Equiv
open BHField

-- **** 1. Blackhole Face/Tile Geometry ****

/-- Exact tensor tile descriptor matching `MemRef` (`faceGrid`, `rows`, optional `valid`). -/
structure TileLayout where
  faceGrid : List Nat          -- e.g. `[batch, tileRows, tileCols]`
  rows     : Nat := 16         -- face height (1, 2, 4, 8, or 16)
  valid    : Option (Nat × Nat) := none
  deriving Repr

def TileLayout.totalFaces (l : TileLayout) : Nat :=
  l.faceGrid.foldl (· * ·) 1

/-- Convert `(face, r, c)` to logical tensor coordinates `(*lead, row, col)`. -/
def faceToLogical (l : TileLayout) (face r c : Nat) : List Nat :=
  let gcoords := unflatIndex l.faceGrid face
  let n := gcoords.length
  if n < 2 then [r, c]
  else
    let lead := gcoords.take (n - 2)
    let tr := gcoords.getD (n - 2) 0
    let tc := gcoords.getD (n - 1) 0
    lead ++ [tr * l.rows + r, tc * 16 + c]

/-- Convert logical tensor coordinates `(*lead, row, col)` to `(face, r, c)`. -/
def logicalToFace (l : TileLayout) (coords : List Nat) : Nat × Nat × Nat :=
  let n := coords.length
  if n < 2 then (0, coords.getD 0 0, coords.getD 1 0)
  else
    let lead := coords.take (n - 2)
    let row := coords.getD (n - 2) 0
    let col := coords.getD (n - 1) 0
    let tr := if l.rows == 0 then 0 else row / l.rows
    let tc := col / 16
    let r  := if l.rows == 0 then 0 else row % l.rows
    let c  := col % 16
    (flatIndex l.faceGrid (lead ++ [tr, tc]), r, c)

/-- Read an input tensor in face coordinates `(face, r, c)` with optional `valid` zero-padding gate.
    Indexes `env slot` by its flat row-major element index matching `RawTensor.param`. -/
def readTiledInput {R : Type} [BHField R]
    (env : Nat → List Nat → R) (slot : Nat) (l : TileLayout) (logicalShape : List Nat) (face r c : Nat) : R :=
  let coords := faceToLogical l face r c
  match l.valid with
  | none => env slot [flatIndex logicalShape coords]
  | some (vh, vw) =>
      let n := coords.length
      let row := coords.getD (n - 2) 0
      let col := coords.getD (n - 1) 0
      if decide (row < vh ∧ col < vw) then env slot [flatIndex logicalShape coords] else zero

-- **** 2. Pure RV32 Scalar Expressions & LaneExpr Math ****

/-- Pure mathematical RV32 scalar expression (`Val` in `tinybh/compiler/ir.py`). -/
inductive MathVal where
  | const   (n : Int)
  | cid
  | cx
  | cy
  | param   (idx : Nat)
  | loopIdx (opener : Int)
  | add     (a b : MathVal)
  | sub     (a b : MathVal)
  | mul     (a b : MathVal)
  | div     (a b : MathVal)
  | rem     (a b : MathVal)
  | slt     (a b : MathVal)
  | eq      (a b : MathVal)
  | ne      (a b : MathVal)
  | select  (p t f : MathVal)
  | clamp   (x lo hi : MathVal)
  deriving Repr

structure ScalarEnv where
  cid      : Nat
  gridRows : Nat
  params   : Nat → Int
  loops    : List (Int × Nat)

def evalMathVal (e : ScalarEnv) : MathVal → Int
  | .const n       => n
  | .cid           => e.cid
  | .cx            => if e.gridRows == 0 then 0 else e.cid / e.gridRows
  | .cy            => if e.gridRows == 0 then 0 else e.cid % e.gridRows
  | .param idx     => e.params idx
  | .loopIdx op    => (e.loops.find? (fun kv => kv.1 == op)).map (fun kv => (kv.2 : Int)) |>.getD 0
  | .add a b       => evalMathVal e a + evalMathVal e b
  | .sub a b       => evalMathVal e a - evalMathVal e b
  | .mul a b       => evalMathVal e a * evalMathVal e b
  | .div a b       =>
      let bv := evalMathVal e b
      if bv == 0 then 0 else (evalMathVal e a).fdiv bv
  | .rem a b       =>
      let bv := evalMathVal e b
      if bv == 0 then 0 else (evalMathVal e a).fmod bv
  | .slt a b       => if evalMathVal e a < evalMathVal e b then 1 else 0
  | .eq a b        => if evalMathVal e a == evalMathVal e b then 1 else 0
  | .ne a b        => if evalMathVal e a != evalMathVal e b then 1 else 0
  | .select p t f  => if evalMathVal e p != 0 then evalMathVal e t else evalMathVal e f
  | .clamp x lo hi => max (evalMathVal e lo) (min (evalMathVal e hi) (evalMathVal e x))

/-- Pure mathematical `LaneExpr` (SFPU elementwise DAG). -/
inductive LaneMath (R : Type) where
  | constR (v : R)
  | param  (slot : Nat)
  | unary  (op : UnaryOp) (x : LaneMath R)
  | binary (op : BinaryOp) (a b : LaneMath R)
  | whereLt (a b : LaneMath R) (t f : LaneMath R)  -- placeholder for future float predicates
  | laneRow
  | laneCol

def evalLaneMath {R : Type} [BHField R] (args : Nat → R) (r c : Nat) : LaneMath R → R
  | .constR v        => v
  | .param slot      => args slot
  | .unary op x      => evalUnary op (evalLaneMath args r c x)
  | .binary op a b   => evalBinary op (evalLaneMath args r c a) (evalLaneMath args r c b)
  | .whereLt _ _ t _ => evalLaneMath args r c t
  | .laneRow         => ofRat r 1
  | .laneCol         => ofRat c 1

-- **** 3. Forward Tile-Function Primitives (FPU / SFPU / PACK / UNPACK / COMM) ****

/-- A Blackhole tile value is a pure function `(face, r, c) → R`. -/
abbrev TileFn (R : Type) := Nat → Nat → Nat → R

/-- Slice/offset view of a tile function (`ref[offset]` with optional `pitch`). -/
def sliceTile {R : Type} (fn : TileFn R) (off : Nat) (pitch : Nat := 1) : TileFn R :=
  fun f r c => fn (off + f * pitch) r c

/-- 2D strided slice (`MemRef.row_pitch > 0`): `rowFaces` contiguous faces per row,
    with stride `rowPitch` faces between consecutive rows. -/
def sliceTile2D {R : Type} (fn : TileFn R) (off rowFaces rowPitch : Nat) : TileFn R :=
  fun f r c => fn (off + (f / rowFaces) * rowPitch + f % rowFaces) r c

/-- `UNPACK transpose`: swaps `(r, c)`. -/
def unpackTranspose {R : Type} (fn : TileFn R) : TileFn R :=
  fun f r c => fn f c r

/-- `FPU mma`: `acc[f, r, c] + ∑_{kk < 16} B[f / aFaces, r, kk] * A[f % aFaces, kk, c]`. -/
def fpuMma {R : Type} [BHField R] (acc b a : TileFn R) (aFaces : Nat) : TileFn R :=
  fun f r c =>
    let bf := if aFaces > 1 then f / aFaces else f
    let af := if aFaces > 1 then f % aFaces else 0
    add (acc f r c) (sumN 16 fun kk => mul (b bf r kk) (a af kk c))

/-- `FPU add` / `sub` / `mul` (elementwise across Dst/SrcA/SrcB). -/
def fpuAdd {R : Type} [BHField R] (b a : TileFn R) : TileFn R :=
  fun f r c => add (b f r c) (a f r c)

def fpuSub {R : Type} [BHField R] (a b : TileFn R) : TileFn R :=
  fun f r c => sub (a f r c) (b f r c)

def fpuMulAcc {R : Type} [BHField R] (acc b a : TileFn R) : TileFn R :=
  fun f r c => add (acc f r c) (mul (b f r c) (a f r c))

/-- `FPU` source-B broadcast helper (`bcast`: 0=none, 1=col, 2=row, 3=scalar). -/
def fpuBcastSrc {R : Type} (x : TileFn R) (srcFaces bcast : Nat) : TileFn R :=
  fun f r c =>
    let fi := if bcast != 0 && srcFaces == 1 then 0 else f
    let ri := if bcast == 2 || bcast == 3 then 0 else r
    let ci := if bcast == 1 || bcast == 3 then 0 else c
    x fi ri ci

/-- `SFPU row_sum` / `row_max` / `col_sum` / `col_max` / `sum_all` / `max_all`. -/
def sfpuRowReduce {R : Type} [BHField R] (op : ReduceOp) (x : TileFn R) : TileFn R :=
  fun f r _ => match op with
    | .add => sumN 16 (fun kc => x f r kc)
    | .max => maxN 16 (fun kc => x f r kc)

def sfpuColReduce {R : Type} [BHField R] (op : ReduceOp) (rows : Nat) (x : TileFn R) : TileFn R :=
  fun f _ c => match op with
    | .add => sumN rows (fun kr => x f kr c)
    | .max => maxN rows (fun kr => x f kr c)

def sfpuAllReduce {R : Type} [BHField R] (op : ReduceOp) (faces : Nat) (validW : Option Nat) (x : TileFn R) : TileFn R :=
  fun _ _ _ => match op with
    | .add =>
      sumN faces fun kf => sumN 16 fun kc =>
        match validW with
        | some vw => if decide (kf * 16 + kc < vw) then x kf 0 kc else zero
        | none => x kf 0 kc
    | .max =>
      maxN faces fun kf => maxN 16 fun kc =>
        match validW with
        | some vw => if decide (kf * 16 + kc < vw) then x kf 0 kc else negInf
        | none => x kf 0 kc

/-- `SFPU bcast`: broadcast fixed `row?` and/or `col?` across the face. -/
def sfpuBcast {R : Type} (x : TileFn R) (row? col? : Option Nat) : TileFn R :=
  fun f r c => x f (row?.getD r) (col?.getD c)

/-- `SFPU shuffle`: adjacent swap, RoPE pair rotation, and zero-fill row/col shifts. -/
def sfpuSwapAdjacent {R : Type} (x : TileFn R) : TileFn R :=
  fun f r c =>
    let base := (c / 2) * 2
    if decide (c % 2 < 1) then x f r (base + 1) else x f r base

def sfpuRotatePairs {R : Type} [BHField R] (x : TileFn R) : TileFn R :=
  fun f r c =>
    let base := (c / 2) * 2
    if decide (c % 2 < 1) then neg (x f r (base + 1)) else x f r base

def sfpuShiftRows {R : Type} [BHField R] (by_ : Int) (rows : Nat) (x : TileFn R) : TileFn R :=
  fun f r c =>
    if by_ == 0 then x f r c
    else if by_ > 0 then
      let sh := by_.toNat
      if decide (r < sh) then zero else x f (r - sh) c
    else
      let sh := (-by_).toNat
      if decide (r + sh < rows) then x f (r + sh) c else zero

def sfpuShiftCols {R : Type} [BHField R] (by_ : Int) (x : TileFn R) : TileFn R :=
  fun f r c =>
    if by_ == 0 then x f r c
    else if by_ > 0 then
      let sh := by_.toNat
      if decide (c < sh) then zero else x f r (c - sh)
    else
      let sh := (-by_).toNat
      if decide (c + sh < 16) then x f r (c + sh) else zero

/-- `SFPU sort_step`: one row-wise bitonic compare-exchange stage at `dist` within groups of `size`. -/
def sfpuSortStep {R : Type} [BHField R] (dist size : Nat) (desc : Bool) (x : TileFn R) : TileFn R :=
  fun f r c =>
    let isLo := (c / dist) % 2 == 0
    let base := (c / (2 * dist)) * (2 * dist) + c % dist
    let le := x f r base
    let he := x f r (base + dist)
    let loV := min le he
    let hiV := max le he
    let rev := size < 16 && (c / size) % 2 == 1
    let wantLo := if desc then isLo == rev else isLo != rev
    if wantLo then loV else hiV

/-- Indexed list lookup lowered to an `R`-valued `if`-chain so `(lf, r, c)` beta-reduces cleanly. -/
def listGetIte {R : Type} [BHField R] : List (TileFn R) → Nat → Nat → Nat → Nat → R
  | [], _, _, _, _       => zero
  | x :: xs, i, lf, r, c => if i = 0 then x lf r c else listGetIte xs (i - 1) lf r c

/-- `SFPU stack`: concatenate `xs` along the face axis (`pieceFaces` faces per input). -/
def sfpuStack {R : Type} [BHField R] (xs : List (TileFn R)) (pieceFaces : Nat) : TileFn R :=
  fun f r c =>
    let idx := if pieceFaces ≤ 1 then f else f / pieceFaces
    let lf  := if pieceFaces ≤ 1 then 0 else f % pieceFaces
    listGetIte xs idx lf r c

/-- `COMM gather`: at a root worker, slot `sl < count` receives `senderVal (invSender sl)`. -/
def commGather {R : Type} (senderVal : Nat → TileFn R) (invSender : Nat → Nat) (srcFaces : Nat) : TileFn R :=
  fun f r c =>
    let sl := if srcFaces ≤ 1 then f else f / srcFaces
    let lf := if srcFaces ≤ 1 then 0 else f % srcFaces
    senderVal (invSender sl) lf r c

/-- `PACK` with optional edge `mask = (mh, mw)` + `fill`, and optional `relu` / `relu(thresh)`. -/
def packMask {R : Type} [BHField R] (x : TileFn R) (nr nc rows mh mw : Nat) (fill : R) : TileFn R :=
  fun f r c =>
    let fr := if nr == 1 then 0 else (f / nc) % nr
    let fc := if nc == 1 then 0 else f % nc
    if decide (fr * rows + r < mh ∧ fc * 16 + c < mw) then x f r c else fill

def packRelu {R : Type} [BHField R] (x : TileFn R) : TileFn R :=
  fun f r c => relu (x f r c)

def packReluThresh {R : Type} [BHField R] (x : TileFn R) (thresh : R) : TileFn R :=
  fun f r c => min (relu (x f r c)) thresh

-- **** 4. Proved Imperative Loop-Closing Theorems (ZERO `sorry`s!) ****

/-- Generic `n`-step imperative loop fold `s_{t+1} = step t s_t`. -/
def loopFold {α : Type} (init : α) (step : Nat → α → α) : Nat → α
  | 0     => init
  | n + 1 => step n (loopFold init step n)

/-- Structural congruence for `loopFold`: if two loops have equal initial states and
    equal step functions on `k < n`, their `n`-step folds are equal. -/
theorem loopFold_congr {α : Type} {init1 init2 : α} {step1 step2 : Nat → α → α} (n : Nat)
    (hinit : init1 = init2) (hstep : ∀ k s, k < n → step1 k s = step2 k s) :
    loopFold init1 step1 n = loopFold init2 step2 n := by
  induction n with
  | zero => exact hinit
  | succ n ih =>
    simp only [loopFold]
    rw [ih (fun k s hk => hstep k s (Nat.lt_succ_of_lt hk)), hstep n _ (Nat.lt_succ_self n)]

/-- Proved Additive Loop-Closing Theorem:
    Any imperative `RANGE(n)` loop accumulating `acc ← acc + delta k` from `init`
    equals `init + sumN n delta`! -/
theorem loopFold_add {R : Type} [BHField R] (n : Nat) (init : TileFn R) (delta : Nat → TileFn R) :
    ∀ f r c,
      loopFold init (fun k acc => fun f r c => add (acc f r c) (delta k f r c)) n f r c =
      add (init f r c) (sumN n fun k => delta k f r c) := by
  induction n with
  | zero =>
    intro f r c
    simp only [loopFold, sumN, add_zero]
  | succ n ih =>
    intro f r c
    simp only [loopFold, sumN]
    rw [ih f r c, add_assoc]

/-- Specialization when `init = zero` (e.g. `SFPU zeroacc` before a matmul loop!). -/
theorem loopFold_add_zero {R : Type} [BHField R] (n : Nat) (delta : Nat → TileFn R) :
    ∀ f r c,
      loopFold (fun _ _ _ => (zero : R))
        (fun k acc => fun f r c => add (acc f r c) (delta k f r c)) n f r c =
      sumN n (fun k => delta k f r c) := by
  intro f r c
  rw [loopFold_add, zero_add]

/-- Proved Pack L1-Accumulate (`add = (k > 0)`) Loop-Closing Theorem:
    An imperative loop that overwrites L1 on iteration 0 and accumulates (`Pack_L1_Acc`) on
    iterations `k > 0` equals `sumN n delta` for ANY `n : Nat`! -/
theorem loopFold_l1_acc {R : Type} [BHField R] (n : Nat) (delta : Nat → TileFn R) :
    ∀ f r c,
      loopFold (fun _ _ _ => (zero : R))
        (fun k acc => fun f r c => if 0 < k then add (acc f r c) (delta k f r c) else delta k f r c) n f r c =
      sumN n (fun k => delta k f r c) := by
  induction n with
  | zero => intro f r c; simp [loopFold, sumN]
  | succ k ih =>
    intro f r c
    cases k with
    | zero => simp [loopFold, sumN, zero_add]
    | succ m =>
      change (if 0 < m + 1 then
                add (loopFold (fun _ _ _ => (zero : R))
                  (fun k acc => fun f r c => if 0 < k then add (acc f r c) (delta k f r c) else delta k f r c) (m + 1) f r c)
                  (delta (m + 1) f r c)
              else delta (m + 1) f r c) =
             add (sumN (m + 1) (fun k => delta k f r c)) (delta (m + 1) f r c)
      have hpos : 0 < m + 1 := Nat.succ_pos m
      simp only [hpos, ↓reduceIte, ih f r c]

theorem loopFold_l1_acc_ne {R : Type} [BHField R] (n : Nat) (delta : Nat → TileFn R) :
    ∀ f r c,
      loopFold (fun _ _ _ => (zero : R))
        (fun k acc => fun f r c => if k ≠ 0 then add (acc f r c) (delta k f r c) else delta k f r c) n f r c =
      sumN n (fun k => delta k f r c) := by
  intro f r c
  have heq :
      loopFold (fun _ _ _ => (zero : R))
        (fun k acc => fun f r c => if k ≠ 0 then add (acc f r c) (delta k f r c) else delta k f r c) n =
      loopFold (fun _ _ _ => (zero : R))
        (fun k acc => fun f r c => if 0 < k then add (acc f r c) (delta k f r c) else delta k f r c) n := by
    apply loopFold_congr n rfl
    intro k acc _
    funext ff rr cc
    by_cases hk : k = 0
    · subst hk; simp
    · have h1 : k ≠ 0 := hk
      have h2 : 0 < k := Nat.pos_of_ne_zero hk
      simp [h1, h2]
  rw [heq]
  exact loopFold_l1_acc n delta f r c

/-- Proved Independent 2-Carry Loop Splitting Theorem (e.g. SwiGLU `(gate, up)` or AttnRes `(ss, qx)`):
    A 2-carry loop with independent updates splits into two independent 1-carry loops! -/
theorem loopFold_prod2 {α β : Type} (init1 : α) (init2 : β)
    (step1 : Nat → α → α) (step2 : Nat → β → β) (n : Nat) :
    loopFold (init1, init2) (fun k (st : α × β) => (step1 k st.1, step2 k st.2)) n =
    (loopFold init1 step1 n, loopFold init2 step2 n) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [loopFold, ih]

/-- First-order `simp`-friendly specializations of `loopFold_prod2` for SwiGLU `(gate, up)` and AttnRes `(ss, qx)`. -/
theorem loopFold_prod2_fpuMma {R : Type} [BHField R]
    (init1 init2 : TileFn R) (b1 a1 b2 a2 : Nat → TileFn R) (af1 af2 n : Nat) :
    loopFold (init1, init2)
      (fun k (st : TileFn R × TileFn R) => (fpuMma st.1 (b1 k) (a1 k) af1, fpuMma st.2 (b2 k) (a2 k) af2)) n =
    (loopFold init1 (fun k acc => fpuMma acc (b1 k) (a1 k) af1) n,
     loopFold init2 (fun k acc => fpuMma acc (b2 k) (a2 k) af2) n) :=
  loopFold_prod2 init1 init2 (fun k acc => fpuMma acc (b1 k) (a1 k) af1) (fun k acc => fpuMma acc (b2 k) (a2 k) af2) n

theorem loopFold_prod2_add {R : Type} [BHField R]
    (init1 init2 : TileFn R) (d1 d2 : Nat → TileFn R) (n : Nat) :
    loopFold (init1, init2)
      (fun k (st : TileFn R × TileFn R) =>
        (fun f r c => add (st.1 f r c) (d1 k f r c), fun f r c => add (st.2 f r c) (d2 k f r c))) n =
    (loopFold init1 (fun k acc => fun f r c => add (acc f r c) (d1 k f r c)) n,
     loopFold init2 (fun k acc => fun f r c => add (acc f r c) (d2 k f r c)) n) :=
  loopFold_prod2 init1 init2
    (fun k acc => fun f r c => add (acc f r c) (d1 k f r c))
    (fun k acc => fun f r c => add (acc f r c) (d2 k f r c)) n

/-- Direct loop-closing theorem for `FPU mma` accumulating onto ANY initial accumulator `init`
    (needed for nested K-slab GEMV loops `for s: for i: acc += x @ w`). -/
theorem loopFold_fpuMma {R : Type} [BHField R]
    (n : Nat) (init : TileFn R) (b a : Nat → TileFn R) (af : Nat) :
    ∀ f r c,
      loopFold init (fun k acc => fpuMma acc (b k) (a k) af) n f r c =
      add (init f r c) (sumN n fun k => sumN 16 fun kk =>
        mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) := by
  intro f r c
  exact loopFold_add n init (fun k f r c =>
    sumN 16 fun kk =>
      mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) f r c

/-- Function-level `TileFn` loop-closing theorems so nested `loopFold`s rewrite inside lambdas! -/
theorem loopFold_add_fn {R : Type} [BHField R] (n : Nat) (init : TileFn R) (delta : Nat → TileFn R) :
    loopFold init (fun k acc => fun f r c => add (acc f r c) (delta k f r c)) n =
    fun f r c => add (init f r c) (sumN n fun k => delta k f r c) := by
  funext f r c; exact loopFold_add n init delta f r c

theorem loopFold_fpuMma_fn {R : Type} [BHField R]
    (n : Nat) (init : TileFn R) (b a : Nat → TileFn R) (af : Nat) :
    loopFold init (fun k acc => fpuMma acc (b k) (a k) af) n =
    fun f r c => add (init f r c) (sumN n fun k => sumN 16 fun kk =>
      mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) := by
  funext f r c; exact loopFold_fpuMma n init b a af f r c

/-- Direct loop-closing theorem for `FPU mma` accumulating from `zeroacc`. -/
theorem loopFold_fpuMma_zero {R : Type} [BHField R]
    (n : Nat) (b a : Nat → TileFn R) (af : Nat) :
    ∀ f r c,
      loopFold (fun _ _ _ => (zero : R)) (fun k acc => fpuMma acc (b k) (a k) af) n f r c =
      sumN n (fun k => sumN 16 fun kk =>
        mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) := by
  intro f r c
  exact loopFold_add_zero n (fun k f r c =>
    sumN 16 fun kk =>
      mul (b k (if af > 1 then f / af else f) r kk) (a k (if af > 1 then f % af else 0) kk c)) f r c

/-- Proved Max Loop-Closing Theorem:
    Any imperative `RANGE(n)` loop accumulating `acc ← max acc (delta k)` from `init`
    equals `max init (maxN n delta)`! -/
theorem loopFold_max {R : Type} [BHField R] (n : Nat) (init : TileFn R) (delta : Nat → TileFn R) :
    ∀ f r c,
      loopFold init (fun k acc => fun f r c => max (acc f r c) (delta k f r c)) n f r c =
      max (init f r c) (maxN n fun k => delta k f r c) := by
  induction n with
  | zero =>
    intro f r c
    simp only [loopFold, maxN, max_negInf_right]
  | succ n ih =>
    intro f r c
    simp only [loopFold, maxN]
    rw [ih f r c, max_assoc]

/-- One block-tiled online-softmax (FlashAttention) step on 3-carry `(m, l, o)` tiles. -/
def onlineSoftmaxStepTile {R : Type} [BHField R] (sc v : Nat → TileFn R)
    (k : Nat) (st : TileFn R × TileFn R × TileFn R) : TileFn R × TileFn R × TileFn R :=
  let m := st.1
  let l := st.2.1
  let o := st.2.2
  let m1 : TileFn R := fun f r c => max (m f r c) (sfpuRowReduce .max (sc k) f r c)
  let alpha : TileFn R := fun f r c => exp (sub (m f r c) (m1 f r c))
  let pw : TileFn R := fun f r c => exp (sub (sc k f r c) (m1 f r c))
  let l1 : TileFn R := fun f r c => add (mul (l f r c) (alpha f r c)) (sfpuRowReduce .add pw f r c)
  let o1 : TileFn R := fpuMma (fun f r c => mul (o f r c) (alpha f r c)) pw (v k) 1
  (m1, l1, o1)

/-- Proved Block-Tiled Online Softmax (FlashAttention) Loop-Closing Invariant on 3-carry `TileFn` loops:
    Proves that ANY 3-carry Blackhole tile loop `(m, l, o)` initialized to `(-∞, 0, 0)` with
    `onlineSoftmaxStepTile sc v` maintains the exact coupled FlashAttention invariant for ANY `nb`! -/
theorem loopFold_onlineSoftmaxBlock_inv {R : Type} [BHField R]
    (nb : Nat) (sc v : Nat → TileFn R) (f r : Nat) :
    let res := loopFold
      ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R)))
      (onlineSoftmaxStepTile sc v) nb
    let scores : Nat → R := fun j => sc (j / 16) f r (j % 16)
    let mStar : R := maxN (nb * 16) scores
    (∀ c, res.1 f r c = mStar) ∧
    (∀ c, res.2.1 f r c = sumN (nb * 16) (fun j => exp (sub (scores j) mStar))) ∧
    (∀ c, res.2.2 f r c = sumN (nb * 16) (fun j =>
      mul (exp (sub (scores j) mStar)) (v (j / 16) 0 (j % 16) c))) := by
  induction nb with
  | zero =>
    exact ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
  | succ t ih =>
    rcases ih with ⟨hm_ih, hl_ih, ho_ih⟩
    have hdiv : ∀ j, j < 16 → (t * 16 + j) / 16 = t := fun j hj => by omega
    have hmod : ∀ j, j < 16 → (t * 16 + j) % 16 = j := fun j hj => by omega
    have hm_step :
        max (maxN (t * 16) (fun j => sc (j / 16) f r (j % 16)))
            (maxN 16 (fun kc => sc t f r kc)) =
        maxN ((t + 1) * 16) (fun j => sc (j / 16) f r (j % 16)) := by
      rw [Nat.succ_mul, maxN_split]
      congr 1
      apply maxN_congr
      intro j hj
      rw [hdiv j hj, hmod j hj]
    refine ⟨?_, ?_, ?_⟩
    · intro c
      change max ((loopFold _ (onlineSoftmaxStepTile sc v) t).1 f r c) (sfpuRowReduce .max (sc t) f r c) = _
      rw [hm_ih c]
      exact hm_step
    · intro c
      dsimp only [loopFold, onlineSoftmaxStepTile, sfpuRowReduce]
      simp only [hm_ih, hl_ih c, hm_step]
      rw [sumN_mul, Nat.succ_mul, sumN_split]
      congr 1
      · apply sumN_congr
        intro k _
        exact exp_sub_mul _ _ _
      · apply sumN_congr
        intro j hj
        rw [hdiv j hj, hmod j hj]
    · intro c
      dsimp only [loopFold, onlineSoftmaxStepTile, sfpuRowReduce, fpuMma]
      simp only [Nat.not_lt_of_le (Nat.le_refl 1), ↓reduceIte, hm_ih, ho_ih c, hm_step]
      rw [sumN_mul, Nat.succ_mul, sumN_split]
      congr 1
      · apply sumN_congr
        intro k _
        rw [mul_comm (exp _) (v _ 0 _ c), mul_assoc, exp_sub_mul, mul_comm (v _ 0 _ c)]
      · apply sumN_congr
        intro j hj
        rw [hdiv j hj, hmod j hj]

/-- Direct corollary for FlashAttention output normalization `O * recip(l)`! -/
theorem loopFold_onlineSoftmaxBlock {R : Type} [BHField R]
    (nb : Nat) (sc v : Nat → TileFn R) (f r c : Nat) :
    let res := loopFold
      ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R)))
      (onlineSoftmaxStepTile sc v) nb
    let scores : Nat → R := fun j => sc (j / 16) f r (j % 16)
    let mStar : R := maxN (nb * 16) scores
    mul (res.2.2 f r c) (recip (res.2.1 f r c)) =
      sumN (nb * 16) (fun j =>
        mul (mul (exp (sub (scores j) mStar))
                 (recip (sumN (nb * 16) (fun k => exp (sub (scores k) mStar)))))
            (v (j / 16) 0 (j % 16) c)) := by
  rcases loopFold_onlineSoftmaxBlock_inv nb sc v f r with ⟨_, hl, ho⟩
  dsimp only
  rw [hl c, ho c, sumN_mul]
  apply sumN_congr
  intro j _
  rw [mul_assoc, mul_comm (v _ 0 _ c), ← mul_assoc]

-- **** 5. Forward Multi-Core Write Semantics & Proved Witness-Checked Bijection Theorem ****

/-- Forward multi-core write semantics:
    A kernel has `cores` workers; each worker `cid < cores` executes `trips cid` writes,
    where write `(cid, i)` writes `localFaces` faces starting at `writeOff cid i`
    with value `writeVal cid i lf r c`.

    **Soundness guarantee:** `WritesValid` requires BOTH:
    1. **Disjointness (no two `(cid, i, lf)` ever collide on the same output face)**, and
    2. **Full coverage (every output face `f < totalFaces` is written by some `(cid, i, lf)`)**. -/
structure ForwardWrites (R : Type) where
  outLayout  : TileLayout
  cores      : Nat
  trips      : Nat → Nat
  localFaces : Nat
  writeOff   : Nat → Nat → Nat
  writeVal   : Nat → Nat → Nat → Nat → Nat → R

/-- A write witness `(invCid, invI, invLf)` claims that output face `f` is uniquely written by
    worker `invCid f`, iteration `invI f`, local face `invLf f`. -/
structure WriteWitness where
  invCid : Nat → Nat
  invI   : Nat → Nat
  invLf  : Nat → Nat

/-- Proved Certificate Predicate: a `WriteWitness` is a TRUE bijection onto `0..totalFaces-1`
    iff:
    - For every output face `f < totalFaces`, the witnessed `(cid, i, lf)` is in bounds
      and its forward offset `writeOff cid i + lf` equals `f` (**coverage**), AND
    - For every valid `(cid, i, lf)` run by the kernel, its forward offset is `< totalFaces`
      and `inv` recovers `(cid, i, lf)` (**injectivity / zero cross-core write collisions!**). -/
def ValidWriteBijection {R : Type} (w : ForwardWrites R) (wit : WriteWitness) : Prop :=
  let N := w.outLayout.totalFaces
  (∀ f, f < N →
    wit.invCid f < w.cores ∧
    wit.invI f < w.trips (wit.invCid f) ∧
    wit.invLf f < w.localFaces ∧
    w.writeOff (wit.invCid f) (wit.invI f) + wit.invLf f = f) ∧
  (∀ cid i lf, cid < w.cores → i < w.trips cid → lf < w.localFaces →
    let f := w.writeOff cid i + lf
    f < N ∧ wit.invCid f = cid ∧ wit.invI f = i ∧ wit.invLf f = lf)

/-- **Fundamental Push-to-Pull Soundness Theorem:**
    1. If `ValidWriteBijection w wit` holds, then NO two distinct `(cid, i, lf)` writes ever collide
       on the same output face (`DisjointWrites`).
    2. Every output face `f < totalFaces` is written by a unique `(cid, i, lf) = wit(f)`, so the
       kernel's forward DRAM output tensor at logical `coords` is UNIQUELY determined as
       `w.writeVal (wit.invCid f) (wit.invI f) (wit.invLf f) r c` where `(f, r, c) = logicalToFace coords`. -/
theorem writes_disjoint_of_bijection {R : Type} (w : ForwardWrites R) (wit : WriteWitness)
    (h : ValidWriteBijection w wit) :
    ∀ c1 i1 l1 c2 i2 l2,
      c1 < w.cores → i1 < w.trips c1 → l1 < w.localFaces →
      c2 < w.cores → i2 < w.trips c2 → l2 < w.localFaces →
      w.writeOff c1 i1 + l1 = w.writeOff c2 i2 + l2 →
      c1 = c2 ∧ i1 = i2 ∧ l1 = l2 := by
  intro c1 i1 l1 c2 i2 l2 hc1 hi1 hl1 hc2 hi2 hl2 heq
  have h1 := h.2 c1 i1 l1 hc1 hi1 hl1
  have h2 := h.2 c2 i2 l2 hc2 hi2 hl2
  rw [heq] at h1
  exact ⟨h1.2.1.symm.trans h2.2.1, h1.2.2.1.symm.trans h2.2.2.1, h1.2.2.2.symm.trans h2.2.2.2⟩

/-- The uniquely determined logical output tensor of a `ForwardWrites` kernel given a verified bijection witness. -/
def evalForwardOut {R : Type} (w : ForwardWrites R) (wit : WriteWitness)
    (_h : ValidWriteBijection w wit) (coords : List Nat) : R :=
  let (f, r, c) := logicalToFace w.outLayout coords
  w.writeVal (wit.invCid f) (wit.invI f) (wit.invLf f) r c

-- **** 6. Reusable `g.shard(N)` Bijection Theorem (proves ANY contiguous `g.shard` in 1 line!) ****

/-- Exact contiguous shard start formula emitted by `dsl.py:Graph.shard`:
    `start(cid) = cid * q + min(cid, rem)` where `q = N / cores, rem = N % cores`. -/
def shardStart (N cores cid : Nat) : Nat :=
  let q := N / cores
  let rem := N % cores
  cid * q + (if cid < rem then cid else rem)

def shardTrips (N cores cid : Nat) : Nat :=
  let q := N / cores
  let rem := N % cores
  q + (if cid < rem then 1 else 0)

def shardInvCid (N cores f : Nat) : Nat :=
  let q := N / cores
  let rem := N % cores
  let split := rem * (q + 1)
  if f < split then f / (q + 1)
  else if q == 0 then f
  else rem + (f - split) / q

def shardInvI (N cores f : Nat) : Nat :=
  let q := N / cores
  let rem := N % cores
  let split := rem * (q + 1)
  if f < split then f % (q + 1)
  else if q == 0 then 0
  else (f - split) % q

private theorem shard_bijection_nat (N C : Nat) (hC : C > 0) :
    (∀ f, f < N →
      shardInvCid N C f < C ∧
      shardInvI N C f < shardTrips N C (shardInvCid N C f) ∧
      shardStart N C (shardInvCid N C f) + shardInvI N C f = f) ∧
    (∀ cid i, cid < C → i < shardTrips N C cid →
      let f := shardStart N C cid + i
      f < N ∧ shardInvCid N C f = cid ∧ shardInvI N C f = i) := by
  have hdiv : C * (N / C) + N % C = N := by
    have := Nat.div_add_mod N C
    omega
  have hrem : N % C < C := Nat.mod_lt N hC
  generalize hq : N / C = q at hdiv
  generalize hr : N % C = rem at hdiv hrem
  constructor
  · intro f hf
    simp only [shardInvCid, shardInvI, shardStart, shardTrips, hq, hr]
    by_cases hlt : f < rem * (q + 1)
    · have hq1 : q + 1 > 0 := Nat.succ_pos q
      have hcid_lt : f / (q + 1) < rem := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)
      have hcid_c : f / (q + 1) < C := Nat.lt_trans hcid_lt hrem
      have hi_lt : f % (q + 1) < q + 1 := Nat.mod_lt f hq1
      have hdm : f / (q + 1) * (q + 1) + f % (q + 1) = f := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod f (q + 1)
      have hmul : f / (q + 1) * q + f / (q + 1) = f / (q + 1) * (q + 1) := (Nat.mul_succ _ _).symm
      simp only [hlt, ↓reduceIte, hcid_lt]
      exact ⟨hcid_c, hi_lt, by omega⟩
    · by_cases hq0 : q = 0
      · subst hq0
        have : rem * 1 = N := by omega
        omega
      · have hqpos : q > 0 := Nat.pos_of_ne_zero hq0
        have hqbeq : (q == 0) = false := beq_false_of_ne hq0
        have hsum : rem * (q + 1) + (C - rem) * q = N := by
          have h1 : rem * (q + 1) = rem * q + rem := Nat.mul_succ rem q
          have h2 : (C - rem) * q + rem * q = C * q := by
            rw [← Nat.add_mul, Nat.sub_add_cancel (Nat.le_of_lt hrem)]
          omega
        have hrem_f : f - rem * (q + 1) < q * (C - rem) := by
          rw [Nat.mul_comm q (C - rem)]; omega
        have hq_lt : (f - rem * (q + 1)) / q < C - rem := Nat.div_lt_of_lt_mul hrem_f
        have hcid_c : rem + (f - rem * (q + 1)) / q < C := by
          have := Nat.le_of_lt hrem; omega
        have hnot_lt : ¬(rem + (f - rem * (q + 1)) / q < rem) := Nat.not_lt.mpr (Nat.le_add_right _ _)
        have hi_lt : (f - rem * (q + 1)) % q < q := Nat.mod_lt _ hqpos
        have hdm : (f - rem * (q + 1)) / q * q + (f - rem * (q + 1)) % q = f - rem * (q + 1) := by
          rw [Nat.mul_comm]; exact Nat.div_add_mod _ q
        have hexp : (rem + (f - rem * (q + 1)) / q) * q + rem =
                    rem * (q + 1) + (f - rem * (q + 1)) / q * q := by
          rw [Nat.add_mul, Nat.mul_succ]; omega
        simp only [hlt, ↓reduceIte, hqbeq, Bool.false_eq_true, hnot_lt, Nat.add_zero]
        exact ⟨hcid_c, hi_lt, by omega⟩
  · intro cid i hc hi
    simp only [shardInvCid, shardInvI, shardStart, shardTrips, hq, hr] at hi ⊢
    by_cases hcr : cid < rem
    · simp only [hcr, ↓reduceIte] at hi ⊢
      have hbase : cid * q + cid = cid * (q + 1) := (Nat.mul_succ _ _).symm
      have hf_lt_split : cid * q + cid + i < rem * (q + 1) := by
        have h1 : (cid + 1) * (q + 1) ≤ rem * (q + 1) := Nat.mul_le_mul_right (q + 1) hcr
        rw [Nat.succ_mul] at h1
        omega
      have hf_lt_N : cid * q + cid + i < N := by
        have h1 : rem * q ≤ C * q := Nat.mul_le_mul_right q (Nat.le_of_lt hrem)
        have h2 : rem * (q + 1) = rem * q + rem := Nat.mul_succ rem q
        omega
      have hdiv_eq : (cid * q + cid + i) / (q + 1) = cid := by
        rw [hbase, Nat.mul_comm cid (q + 1), Nat.mul_add_div (Nat.succ_pos q), Nat.div_eq_of_lt hi, Nat.add_zero]
      have hmod_eq : (cid * q + cid + i) % (q + 1) = i := by
        rw [hbase, Nat.mul_comm cid (q + 1), Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
      simp only [hf_lt_split, ↓reduceIte, hdiv_eq, hmod_eq]
      exact ⟨hf_lt_N, trivial, trivial⟩
    · simp only [hcr, ↓reduceIte, Nat.add_zero] at hi ⊢
      have hqpos : q > 0 := by omega
      have hqbeq : (q == 0) = false := beq_false_of_ne (Nat.ne_of_gt hqpos)
      have hsplit : rem * (q + 1) = rem * q + rem := Nat.mul_succ rem q
      have hge_split : ¬(cid * q + rem + i < rem * (q + 1)) := by
        have : rem * q ≤ cid * q := Nat.mul_le_mul_right q (by omega)
        omega
      have hf_lt_N : cid * q + rem + i < N := by
        have h1 : (cid + 1) * q ≤ C * q := Nat.mul_le_mul_right q hc
        rw [Nat.succ_mul] at h1
        omega
      have hsub : cid * q + rem + i - rem * (q + 1) = (cid - rem) * q + i := by
        have h1 : (cid - rem) * q + rem * q = cid * q := by
          rw [← Nat.add_mul, Nat.sub_add_cancel (by omega)]
        omega
      have hdiv_eq : ((cid - rem) * q + i) / q = cid - rem := by
        rw [Nat.mul_comm (cid - rem) q, Nat.mul_add_div hqpos, Nat.div_eq_of_lt hi, Nat.add_zero]
      have hmod_eq : ((cid - rem) * q + i) % q = i := by
        rw [Nat.mul_comm (cid - rem) q, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
      simp only [hge_split, ↓reduceIte, hqbeq, Bool.false_eq_true, hsub, hdiv_eq, hmod_eq]
      exact ⟨hf_lt_N, by omega, trivial⟩

/-- **Proved Universal `g.shard(N)` Bijection Theorem:**
    For ANY `N > 0`, `cores > 0`, and `localFaces = 1`, `g.shard(N)` is ALWAYS a collision-free,
    100%-covering bijection onto `[0, N)`! Zero per-kernel case splitting needed! -/
theorem shard_bijection_valid {R : Type} (w : ForwardWrites R) (hcores : w.cores > 0)
    (hlf : w.localFaces = 1)
    (htrips : ∀ cid, w.trips cid = shardTrips w.outLayout.totalFaces w.cores cid)
    (hoff : ∀ cid i, w.writeOff cid i = shardStart w.outLayout.totalFaces w.cores cid + i) :
    ValidWriteBijection w
      { invCid := shardInvCid w.outLayout.totalFaces w.cores
      , invI   := shardInvI w.outLayout.totalFaces w.cores
      , invLf  := fun _ => 0 } := by
  have h := shard_bijection_nat w.outLayout.totalFaces w.cores hcores
  constructor
  · intro f hf
    rcases h.1 f hf with ⟨hc, hi, heq⟩
    refine ⟨hc, ?_, by dsimp only; omega, ?_⟩
    · rw [htrips]; exact hi
    · rw [hoff, Nat.add_zero]; exact heq
  · intro cid i lf hc hi hlf'
    have hlf0 : lf = 0 := by omega
    subst hlf0
    rw [htrips] at hi
    rcases h.2 cid i hc hi with ⟨hf, hcid, hi'⟩
    rw [hoff, Nat.add_zero]
    exact ⟨hf, hcid, hi', rfl⟩

-- **** 7. General Multi-Write / Nested-Loop / Guarded-Write Bijection Semantics ****

/-- Multi-write, multi-core, guarded forward write semantics for one output buffer (DRAM or L1).
    Geometry fields (`outLayout`, `cores`, `numStmts`, `trips`, `active`, `localFaces`, `writeOff`)
    are pure `Nat`/`Bool` functions independent of `env`, so `decide` checks `ValidMultiBijection`
    in <1ms with zero free variables. -/
structure MultiWrites (R : Type) where
  outLayout  : TileLayout
  cores      : Nat
  numStmts   : Nat
  trips      : Nat → Nat → Nat
  active     : Nat → Nat → Nat → Bool
  localFaces : Nat → Nat
  writeOff   : Nat → Nat → Nat → Nat
  writeVal   : Nat → Nat → Nat → TileFn R

/-- Inverse witness mapping each output face `f < totalFaces` to `(stmtIdx, cid, flatIter, localFace)`. -/
structure MultiWitness where
  invStmt : Nat → Nat
  invCid  : Nat → Nat
  invI    : Nat → Nat
  invLf   : Nat → Nat

/-- Proved bijection certificate for `MultiWrites`:
    guarantees BOTH 100% coverage AND zero cross-statement / cross-core / cross-iteration write collisions! -/
def ValidMultiBijection {R : Type} (w : MultiWrites R) (wit : MultiWitness) : Prop :=
  let N := w.outLayout.totalFaces
  (∀ f, f < N →
    let s := wit.invStmt f
    s < w.numStmts ∧
    wit.invCid f < w.cores ∧
    wit.invI f < w.trips s (wit.invCid f) ∧
    w.active s (wit.invCid f) (wit.invI f) = true ∧
    wit.invLf f < w.localFaces s ∧
    w.writeOff s (wit.invCid f) (wit.invI f) + wit.invLf f = f) ∧
  (∀ s cid i lf, s < w.numStmts → cid < w.cores →
    i < w.trips s cid → w.active s cid i = true → lf < w.localFaces s →
    let f := w.writeOff s cid i + lf
    f < N ∧ wit.invStmt f = s ∧ wit.invCid f = cid ∧ wit.invI f = i ∧ wit.invLf f = lf)

/-- Soundness theorem: a valid `MultiWitness` proves NO two active writes ever collide on any output face. -/
theorem multiWrites_disjoint_of_bijection {R : Type}
    (w : MultiWrites R) (wit : MultiWitness) (h : ValidMultiBijection w wit) :
    ∀ s1 c1 i1 l1 s2 c2 i2 l2,
      s1 < w.numStmts → c1 < w.cores →
      i1 < w.trips s1 c1 → w.active s1 c1 i1 = true → l1 < w.localFaces s1 →
      s2 < w.numStmts → c2 < w.cores →
      i2 < w.trips s2 c2 → w.active s2 c2 i2 = true → l2 < w.localFaces s2 →
      w.writeOff s1 c1 i1 + l1 = w.writeOff s2 c2 i2 + l2 →
      s1 = s2 ∧ c1 = c2 ∧ i1 = i2 ∧ l1 = l2 := by
  intro s1 c1 i1 l1 s2 c2 i2 l2 hs1 hc1 hi1 ha1 hl1 hs2 hc2 hi2 ha2 hl2 heq
  have h1 := h.2 s1 c1 i1 l1 hs1 hc1 hi1 ha1 hl1
  have h2 := h.2 s2 c2 i2 l2 hs2 hc2 hi2 ha2 hl2
  rw [heq] at h1
  exact ⟨h1.2.1.symm.trans h2.2.1, h1.2.2.1.symm.trans h2.2.2.1,
         h1.2.2.2.1.symm.trans h2.2.2.2.1, h1.2.2.2.2.symm.trans h2.2.2.2.2⟩

/-- Uniquely determined logical output tensor for a verified `MultiWrites` kernel output. -/
def evalMultiOut {R : Type} (w : MultiWrites R) (wit : MultiWitness)
    (_h : ValidMultiBijection w wit) (coords : List Nat) : R :=
  let (f, r, c) := logicalToFace w.outLayout coords
  w.writeVal (wit.invStmt f) (wit.invCid f) (wit.invI f) (wit.invLf f) r c

/-- Decidable finite-range proof bridge for `ValidMultiBijection`:
    proves coverage + collision-freedom for arbitrary nested loops, multiple writes, and `IF` guards
    by kernel reduction (`decide`) with zero `omega` fragility and zero `env` free variables! -/
theorem validMultiBijection_of_decidable {R : Type}
    (w : MultiWrites R) (wit : MultiWitness)
    (h1 : (List.range w.outLayout.totalFaces).all (fun f =>
      let s := wit.invStmt f
      let c := wit.invCid f
      let i := wit.invI f
      let lf := wit.invLf f
      decide (s < w.numStmts) &&
      decide (c < w.cores) && decide (i < w.trips s c) && w.active s c i &&
      decide (lf < w.localFaces s) && (w.writeOff s c i + lf == f)) = true)
    (h2 : (List.range w.numStmts).all (fun s =>
      (List.range w.cores).all (fun cid =>
        (List.range (w.trips s cid)).all (fun i =>
          !w.active s cid i ||
          (List.range (w.localFaces s)).all (fun lf =>
            let f := w.writeOff s cid i + lf
            decide (f < w.outLayout.totalFaces) &&
            (wit.invStmt f == s) && (wit.invCid f == cid) &&
            (wit.invI f == i) && (wit.invLf f == lf))))) = true) :
    ValidMultiBijection w wit := by
  constructor
  · intro f hf
    have hall := List.all_eq_true.mp h1 f (List.mem_range.mpr hf)
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc] at hall
    exact hall
  · intro s cid i lf hs hc hi ha hlf
    have hs' := List.all_eq_true.mp h2 s (List.mem_range.mpr hs)
    have hc' := List.all_eq_true.mp hs' cid (List.mem_range.mpr hc)
    have hi' := List.all_eq_true.mp hc' i (List.mem_range.mpr hi)
    simp only [ha, Bool.not_true, Bool.false_or] at hi'
    have hlf' := List.all_eq_true.mp hi' lf (List.mem_range.mpr hlf)
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc] at hlf'
    exact hlf'

-- **** 7b. Partial In-Place Write Semantics (KV-cache / Recurrent State Updates) ****

/-- Partial inverse witness for in-place mutation kernels: `hit f = true` iff face `f` was written. -/
structure PartialWitness where
  hit     : Nat → Bool
  invStmt : Nat → Nat
  invCid  : Nat → Nat
  invI    : Nat → Nat
  invLf   : Nat → Nat

/-- Proved collision-freedom + exact hit-mask certificate for partial in-place buffer updates. -/
def ValidPartialBijection {R : Type} (w : MultiWrites R) (wit : PartialWitness) : Prop :=
  let N := w.outLayout.totalFaces
  (∀ f, f < N → wit.hit f = true →
    let s := wit.invStmt f
    s < w.numStmts ∧
    wit.invCid f < w.cores ∧
    wit.invI f < w.trips s (wit.invCid f) ∧
    w.active s (wit.invCid f) (wit.invI f) = true ∧
    wit.invLf f < w.localFaces s ∧
    w.writeOff s (wit.invCid f) (wit.invI f) + wit.invLf f = f) ∧
  (∀ s cid i lf, s < w.numStmts → cid < w.cores →
    i < w.trips s cid → w.active s cid i = true → lf < w.localFaces s →
    let f := w.writeOff s cid i + lf
    f < N ∧ wit.hit f = true ∧ wit.invStmt f = s ∧ wit.invCid f = cid ∧ wit.invI f = i ∧ wit.invLf f = lf)

/-- Soundness theorem: a valid `PartialWitness` proves NO two active writes collide. -/
theorem partialWrites_disjoint_of_bijection {R : Type}
    (w : MultiWrites R) (wit : PartialWitness) (h : ValidPartialBijection w wit) :
    ∀ s1 c1 i1 l1 s2 c2 i2 l2,
      s1 < w.numStmts → c1 < w.cores →
      i1 < w.trips s1 c1 → w.active s1 c1 i1 = true → l1 < w.localFaces s1 →
      s2 < w.numStmts → c2 < w.cores →
      i2 < w.trips s2 c2 → w.active s2 c2 i2 = true → l2 < w.localFaces s2 →
      w.writeOff s1 c1 i1 + l1 = w.writeOff s2 c2 i2 + l2 →
      s1 = s2 ∧ c1 = c2 ∧ i1 = i2 ∧ l1 = l2 := by
  intro s1 c1 i1 l1 s2 c2 i2 l2 hs1 hc1 hi1 ha1 hl1 hs2 hc2 hi2 ha2 hl2 heq
  have h1 := h.2 s1 c1 i1 l1 hs1 hc1 hi1 ha1 hl1
  have h2 := h.2 s2 c2 i2 l2 hs2 hc2 hi2 ha2 hl2
  rw [heq] at h1
  exact ⟨h1.2.2.1.symm.trans h2.2.2.1, h1.2.2.2.1.symm.trans h2.2.2.2.1,
         h1.2.2.2.2.1.symm.trans h2.2.2.2.2.1, h1.2.2.2.2.2.symm.trans h2.2.2.2.2.2⟩

/-- Uniquely determined logical output tensor for a verified partial in-place mutation:
    written faces take `w.writeVal`; untouched faces preserve `fallback` (the prior buffer state). -/
def evalPartialOut {R : Type} (w : MultiWrites R) (wit : PartialWitness)
    (_h : ValidPartialBijection w wit) (fallback : TileFn R) (coords : List Nat) : R :=
  let (f, r, c) := logicalToFace w.outLayout coords
  if wit.hit f then w.writeVal (wit.invStmt f) (wit.invCid f) (wit.invI f) (wit.invLf f) r c
  else fallback f r c

/-- Decidable finite-range proof bridge for `ValidPartialBijection` (parameter-free partial writes). -/
theorem validPartialBijection_of_decidable {R : Type}
    (w : MultiWrites R) (wit : PartialWitness)
    (h1 : (List.range w.outLayout.totalFaces).all (fun f =>
      !wit.hit f ||
      (let s := wit.invStmt f
       let c := wit.invCid f
       let i := wit.invI f
       let lf := wit.invLf f
       decide (s < w.numStmts) &&
       decide (c < w.cores) && decide (i < w.trips s c) && w.active s c i &&
       decide (lf < w.localFaces s) && (w.writeOff s c i + lf == f))) = true)
    (h2 : (List.range w.numStmts).all (fun s =>
      (List.range w.cores).all (fun cid =>
        (List.range (w.trips s cid)).all (fun i =>
          !w.active s cid i ||
          (List.range (w.localFaces s)).all (fun lf =>
            let f := w.writeOff s cid i + lf
            decide (f < w.outLayout.totalFaces) && wit.hit f &&
            (wit.invStmt f == s) && (wit.invCid f == cid) &&
            (wit.invI f == i) && (wit.invLf f == lf))))) = true) :
    ValidPartialBijection w wit := by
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

-- **** 8. 2-Card TP=2 Environment (`exchange` = pure card swap) ****

/-- 2-card tensor environment indexed by `card : Bool` (`false` = card 0, `true` = card 1).
    `x.exchange()` on card `c` evaluates `x` on `!c`. -/
abbrev TwoCardEnv (R : Type) := Bool → Nat → List Nat → R

def swapCard (c : Bool) : Bool := !c

end Blackhole.Equiv
