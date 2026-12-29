/-
  Phase 3b (Side A — Trusted ~80 LOC Semantics):
  Raw, un-rewritten tinygrad Tensor DAG (`RawTensor`) and exact coordinate semantics (`evalTensor`).
  ZERO tinygrad `symbolic.py` / `simplify.py` / `tg.py` rewrites are in the TCB!
-/
import Blackhole.Equiv.Scalar

namespace Blackhole.Equiv
open BHField

/-- Row-major flat index of `coords` within `shape`. -/
def flatIndex : List Nat → List Nat → Nat
  | [], _             => 0
  | _, []             => 0
  | _ :: ss, i :: is  => i * ss.foldl (· * ·) 1 + flatIndex ss is

/-- Inverse of `flatIndex`: unflatten `idx` into coordinates of `shape`. -/
def unflatIndex : List Nat → Nat → List Nat
  | [], _      => []
  | _ :: ss, idx =>
    let stride := ss.foldl (· * ·) 1
    (if stride == 0 then 0 else idx / stride) :: unflatIndex ss (if stride == 0 then 0 else idx % stride)

private theorem foldl_mul_pos : ∀ (l : List Nat) (acc : Nat), acc > 0 → l.all (· > 0) = true → l.foldl (· * ·) acc > 0
  | [], acc, hacc, _ => hacc
  | x :: xs, acc, hacc, hall => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
    exact foldl_mul_pos xs (acc * x) (Nat.mul_pos hacc hall.1) hall.2

/-- Exact round-trip identity: `flatIndex shape (unflatIndex shape idx) = idx` for any non-empty
    positive shape — collapses stacked `RawTensor.reshape` chains before `omega` ever sees them! -/
theorem flatIndex_unflatIndex : ∀ (shape : List Nat) (idx : Nat),
    shape ≠ [] → shape.all (· > 0) = true →
    flatIndex shape (unflatIndex shape idx) = idx
  | [], _, hne, _ => absurd rfl hne
  | [_], idx, _, _ => by
    simp [unflatIndex, flatIndex]
  | _ :: b :: ss, idx, _, hall => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
    have hpos : (b :: ss).foldl (· * ·) 1 > 0 :=
      foldl_mul_pos (b :: ss) 1 (by decide) (by simp [hall.2.1, hall.2.2])
    have hne0 : ((b :: ss).foldl (· * ·) 1 == 0) = false := by
      cases h : ((b :: ss).foldl (· * ·) 1 == 0)
      · rfl
      · exfalso; have := beq_iff_eq.mp h; omega
    conv => lhs; unfold unflatIndex; simp only [hne0, Bool.false_eq_true, ↓reduceIte]; unfold flatIndex
    rw [flatIndex_unflatIndex (b :: ss) (idx % (b :: ss).foldl (· * ·) 1) (List.cons_ne_nil _ _) (by simp [hall.2.1, hall.2.2])]
    rw [Nat.mul_comm]
    exact Nat.div_add_mod idx _

/-- Replace element at index `axis` in a coordinate list. -/
def listSet (xs : List Nat) (axis : Nat) (v : Nat) : List Nat :=
  match xs, axis with
  | [], _          => []
  | _ :: tl, 0     => v :: tl
  | hd :: tl, k + 1 => hd :: listSet tl k v

/-- Insert element `v` at position `axis` in a coordinate list. -/
def listInsert (xs : List Nat) (axis : Nat) (v : Nat) : List Nat :=
  match xs, axis with
  | xs, 0          => v :: xs
  | [], _          => [v]
  | hd :: tl, k + 1 => hd :: listInsert tl k v

/-- Primitive unary ops on ideal reals. -/
inductive UnaryOp where
  | neg | exp2 | log2 | exp | sqrt | rsqrt | recip | silu | gelu | sigmoid | tanh | abs | relu
  deriving DecidableEq, Repr

/-- Primitive binary ops on ideal reals. -/
inductive BinaryOp where
  | add | sub | mul | div | max | min
  deriving DecidableEq, Repr

/-- Primitive reduction ops. -/
inductive ReduceOp where
  | add | max
  deriving DecidableEq, Repr

/-- Broadcast `coords` (of shape `dstShape`) down to `srcShape` (drop leading dims, map size-1 dims to 0). -/
def bcastCoords (srcShape : List Nat) (coords : List Nat) : List Nat :=
  let dropN := coords.length - srcShape.length
  let tail := coords.drop dropN
  (srcShape.zip tail).map fun (s, c) => if s == 1 then 0 else c

/-- Raw high-level tinygrad Tensor DAG — exported straight from traced `Tensor`s BEFORE any
    simplification or index pushing. -/
inductive RawTensor (R : Type) where
  | param   (slot : Nat) (shape : List Nat)
  | constR  (val : R) (shape : List Nat)
  | reshape (x : RawTensor R) (srcShape dstShape : List Nat)
  | permute (x : RawTensor R) (order : List Nat)      -- `order[i]` = which output axis feeds input axis `i` (inv perm)
  | expand  (x : RawTensor R) (srcShape : List Nat)   -- axes of size 1 in `srcShape` map to index 0
  | pad     (x : RawTensor R) (lo hi : List Nat) (srcShape : List Nat) (fill : R)
  | shrink  (x : RawTensor R) (starts : List Nat)
  | flip    (x : RawTensor R) (axes : List Bool) (shape : List Nat)
  | cat     (a b : RawTensor R) (axis : Nat) (splitAt : Nat)
  | roll    (x : RawTensor R) (axis : Nat) (shift : Int) (axisLen : Nat)
  | unary   (op : UnaryOp) (x : RawTensor R)
  | binary  (op : BinaryOp) (a b : RawTensor R) (aShape bShape : List Nat)
  | reduce  (op : ReduceOp) (x : RawTensor R) (axis : Nat) (axisLen : Nat) (keepdim : Bool)
  | whereLt (lhs rhs : List Nat → Int) (t f : RawTensor R)
  | whereEq (lhs rhs : List Nat → Int) (t f : RawTensor R)
  | whereValLt (a b t f : RawTensor R) (aShape bShape tShape fShape : List Nat)
  | whereValEq (a b t f : RawTensor R) (aShape bShape tShape fShape : List Nat)

/-- Evaluate a unary op in `BHField R`. -/
def evalUnary {R : Type} [BHField R] : UnaryOp → R → R
  | .neg,     x => neg x
  | .exp2,    x => exp2 x
  | .log2,    x => log2 x
  | .exp,     x => exp x
  | .sqrt,    x => sqrt x
  | .rsqrt,   x => rsqrt x
  | .recip,   x => recip x
  | .silu,    x => silu x
  | .gelu,    x => gelu x
  | .sigmoid, x => sigmoid x
  | .tanh,    x => tanh x
  | .abs,     x => abs x
  | .relu,    x => relu x

/-- Evaluate a binary op in `BHField R`. -/
def evalBinary {R : Type} [BHField R] : BinaryOp → R → R → R
  | .add, a, b => add a b
  | .sub, a, b => sub a b
  | .mul, a, b => mul a b
  | .div, a, b => div a b
  | .max, a, b => max a b
  | .min, a, b => min a b

/-- Check whether `coords` lies inside the non-padded region `[lo_i, lo_i + srcShape_i)`. -/
def inPadBounds : List Nat → List Nat → List Nat → Bool
  | [], _, _                   => true
  | _, [], _                   => true
  | _, _, []                   => true
  | c :: cs, l :: ls, s :: ss  => decide (l ≤ c ∧ c < l + s) && inPadBounds cs ls ss

/-- Exact denotational semantics of `RawTensor` — the ENTIRE Side-A trusted definition! -/
def evalTensor {R : Type} [BHField R] (env : Nat → List Nat → R) : RawTensor R → List Nat → R
  | .param slot shape, coords => env slot [flatIndex shape coords]
  | .constR v _, _ => v
  | .reshape x srcShape dstShape, coords =>
      evalTensor env x (unflatIndex srcShape (flatIndex dstShape coords))
  | .permute x invOrder, coords =>
      evalTensor env x (invOrder.map fun i => coords.getD i 0)
  | .expand x srcShape, coords =>
      evalTensor env x (bcastCoords srcShape coords)
  | .pad x lo _ srcShape fill, coords =>
      if inPadBounds coords lo srcShape then
        evalTensor env x ((coords.zip lo).map fun (c, l) => c - l)
      else fill
  | .shrink x starts, coords =>
      evalTensor env x ((coords.zip starts).map fun (c, st) => c + st)
  | .flip x axes shape, coords =>
      evalTensor env x (((axes.zip shape).zip coords).map fun ((fl, s), c) => if fl then s - 1 - c else c)
  | .cat a b axis splitAt, coords =>
      let ci := coords.getD axis 0
      if decide (ci < splitAt) then
        evalTensor env a coords
      else
        evalTensor env b (listSet coords axis (ci - splitAt))
  | .roll x axis shift axisLen, coords =>
      let ci := coords.getD axis 0
      let n : Int := axisLen
      let shifted : Nat := if axisLen == 0 then 0 else (((ci : Int) - shift).emod n).toNat
      evalTensor env x (listSet coords axis shifted)
  | .unary op x, coords => evalUnary op (evalTensor env x coords)
  | .binary op a b aShape bShape, coords =>
      evalBinary op (evalTensor env a (bcastCoords aShape coords))
                    (evalTensor env b (bcastCoords bShape coords))
  | .reduce op x axis axisLen keepdim, coords =>
      let body (k : Nat) : R :=
        let inCoords := if keepdim then listSet coords axis k else listInsert coords axis k
        evalTensor env x inCoords
      match op with
      | .add => sumN axisLen body
      | .max => maxN axisLen body
  | .whereLt lhs rhs t f, coords =>
      if decide (lhs coords < rhs coords) then evalTensor env t coords else evalTensor env f coords
  | .whereEq lhs rhs t f, coords =>
      if decide (lhs coords = rhs coords) then evalTensor env t coords else evalTensor env f coords
  | .whereValLt a b t f aShape bShape tShape fShape, coords =>
      if BHField.lt (evalTensor env a (bcastCoords aShape coords)) (evalTensor env b (bcastCoords bShape coords)) then
        evalTensor env t (bcastCoords tShape coords)
      else
        evalTensor env f (bcastCoords fShape coords)
  | .whereValEq a b t f aShape bShape tShape fShape, coords =>
      if BHField.eq (evalTensor env a (bcastCoords aShape coords)) (evalTensor env b (bcastCoords bShape coords)) then
        evalTensor env t (bcastCoords tShape coords)
      else
        evalTensor env f (bcastCoords fShape coords)

-- **** Hierarchical Compositional Model Lemmas (Level 2 & Level 3, including Cross-Layer Fusion!) ****

/-- Generic tensor-state function (e.g. a kernel, layer, or whole model mapping state `S → S`). -/
def comp {α β γ : Type} (g : β → γ) (f : α → β) : α → γ := fun x => g (f x)

/-- Compositional substitution: if `k1 = s1` and `k2 = s2`, then `k2 ∘ k1 = s2 ∘ s1`. -/
theorem comp_congr {α β γ : Type} {f1 f2 : α → β} {g1 g2 : β → γ}
    (hf : ∀ x, f1 x = f2 x) (hg : ∀ y, g1 y = g2 y) :
    ∀ x, comp g1 f1 x = comp g2 f2 x := by
  intro x
  simp only [comp, hf x, hg (f2 x)]

/-- Repeated N-layer composition (e.g. 16 Llama layers or 64 Qwen layers with per-layer weights `ws`). -/
def runLayers {S W : Type} (layer : W → S → S) : List W → S → S
  | [], x      => x
  | w :: ws, x => runLayers layer ws (layer w x)

/-- If ONE layer implementation equals ONE layer spec for arbitrary weights `w`, then
    running ALL `N` layers equals the `N`-layer model spec! -/
theorem runLayers_congr {S W : Type} {impl spec : W → S → S}
    (hLayer : ∀ w x, impl w x = spec w x) (ws : List W) (x : S) :
    runLayers impl ws x = runLayers spec ws x := by
  induction ws generalizing x with
  | nil => rfl
  | cons w ws ih =>
    simp only [runLayers, hLayer w x]
    exact ih (spec w x)

/-- **Cross-Layer Fusion Equivalence Theorem (Shifted Boundaries):**
    If a standard model runs `N` layers `[head_i → body_i]`, and the Blackhole schedule fuses
    `body_i` with `head_{i+1}` into a shifted repeating block `shifted(w_i, w_{i+1}) = head_{i+1} ∘ body_i`:
      `embed → head_0 → [body_0 → head_1] → [body_1 → head_2] → ... → body_{N-1}`
    equals the untouched N-layer model `runLayers (fun w x => body w (head w x))`! -/
def runShiftedLayers {S W : Type}
    (head body : W → S → S) (w0 : W) : List W → S → S
  | [], x      => body w0 x
  | w1 :: ws, x => runShiftedLayers head body w1 ws (head w1 (body w0 x))

theorem shifted_layers_equiv {S W : Type}
    (head body : W → S → S) (w0 : W) (ws : List W) (x : S) :
    runShiftedLayers head body w0 ws (head w0 x) =
    runLayers (fun w s => body w (head w s)) (w0 :: ws) x := by
  induction ws generalizing w0 x with
  | nil => rfl
  | cons w1 ws ih =>
    simp only [runShiftedLayers, runLayers]
    exact ih w1 (body w0 (head w0 x))

end Blackhole.Equiv
