/-
  Side A — Trusted Semantics: Raw, un-rewritten tinygrad Tensor DAG (`RawTensor`)
  and exact coordinate semantics (`evalTensor`).
-/
import Blackhole.Equiv.Scalar

namespace Blackhole.Equiv
open BHField

def flatIndex : List Nat → List Nat → Nat
  | [], _ | _, []     => 0
  | _ :: ss, i :: is  => i * ss.foldl (· * ·) 1 + flatIndex ss is

def unflatIndex : List Nat → Nat → List Nat
  | [], _        => []
  | _ :: ss, idx =>
    let stride := ss.foldl (· * ·) 1
    (if stride == 0 then 0 else idx / stride) :: unflatIndex ss (if stride == 0 then 0 else idx % stride)

private theorem foldl_mul_pos : ∀ (l : List Nat) (acc : Nat), acc > 0 → l.all (· > 0) = true → l.foldl (· * ·) acc > 0
  | [], _, hacc, _ => hacc
  | x :: xs, acc, hacc, hall => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
    exact foldl_mul_pos xs (acc * x) (Nat.mul_pos hacc hall.1) hall.2

theorem flatIndex_unflatIndex : ∀ (shape : List Nat) (idx : Nat),
    shape ≠ [] → shape.all (· > 0) = true → flatIndex shape (unflatIndex shape idx) = idx
  | [], _, hne, _ => absurd rfl hne
  | [_], _, _, _ => by simp [unflatIndex, flatIndex]
  | _ :: b :: ss, idx, _, hall => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
    have hpos := foldl_mul_pos (b :: ss) 1 (by decide) (by simp [hall.2.1, hall.2.2])
    have hne0 : ((b :: ss).foldl (· * ·) 1 == 0) = false := by
      cases h : ((b :: ss).foldl (· * ·) 1 == 0)
      · rfl
      · exfalso; have := beq_iff_eq.mp h; omega
    conv => lhs; unfold unflatIndex; simp only [hne0, Bool.false_eq_true, ↓reduceIte]; unfold flatIndex
    rw [flatIndex_unflatIndex (b :: ss) (idx % (b :: ss).foldl (· * ·) 1) (List.cons_ne_nil _ _) (by simp [hall.2.1, hall.2.2]), Nat.mul_comm]
    exact Nat.div_add_mod idx _

def listSet : List Nat → Nat → Nat → List Nat
  | [], _, _           => []
  | _ :: tl, 0, v      => v :: tl
  | hd :: tl, k + 1, v => hd :: listSet tl k v

def listInsert : List Nat → Nat → Nat → List Nat
  | xs, 0, v           => v :: xs
  | [], _, v           => [v]
  | hd :: tl, k + 1, v => hd :: listInsert tl k v

inductive UnaryOp where
  | neg | exp2 | log2 | exp | sqrt | rsqrt | recip | silu | gelu | sigmoid | tanh | abs | relu
  deriving DecidableEq, Repr

inductive BinaryOp where
  | add | sub | mul | div | max | min
  deriving DecidableEq, Repr

inductive ReduceOp where | add | max deriving DecidableEq, Repr

def bcastCoords (srcShape coords : List Nat) : List Nat :=
  (srcShape.zip (coords.drop (coords.length - srcShape.length))).map fun (s, c) => if s == 1 then 0 else c

inductive RawTensor (R : Type) where
  | param   (slot : Nat) (shape : List Nat)
  | constR  (val : R) (shape : List Nat)
  | reshape (x : RawTensor R) (srcShape dstShape : List Nat)
  | permute (x : RawTensor R) (order : List Nat)
  | expand  (x : RawTensor R) (srcShape : List Nat)
  | pad     (x : RawTensor R) (lo hi : List Nat) (srcShape : List Nat) (fill : R)
  | shrink  (x : RawTensor R) (starts : List Nat)
  | flip    (x : RawTensor R) (axes : List Bool) (shape : List Nat)
  | cat     (a b : RawTensor R) (axis : Nat) (splitAt : Nat)
  | unary   (op : UnaryOp) (x : RawTensor R)
  | binary  (op : BinaryOp) (a b : RawTensor R) (aShape bShape : List Nat)
  | reduce  (op : ReduceOp) (x : RawTensor R) (axis : Nat) (axisLen : Nat) (keepdim : Bool)
  | whereLt (lhs rhs : List Nat → Int) (t f : RawTensor R)
  | whereEq (lhs rhs : List Nat → Int) (t f : RawTensor R)
  | whereValLt (a b t f : RawTensor R) (aShape bShape tShape fShape : List Nat)
  | whereValEq (a b t f : RawTensor R) (aShape bShape tShape fShape : List Nat)

def evalUnary {R : Type} [BHField R] : UnaryOp → R → R
  | .neg, x => neg x | .exp2, x => exp2 x | .log2, x => log2 x | .exp, x => exp x
  | .sqrt, x => sqrt x | .rsqrt, x => rsqrt x | .recip, x => recip x | .silu, x => silu x
  | .gelu, x => gelu x | .sigmoid, x => sigmoid x | .tanh, x => tanh x | .abs, x => abs x | .relu, x => relu x

def evalBinary {R : Type} [BHField R] : BinaryOp → R → R → R
  | .add, a, b => add a b | .sub, a, b => sub a b | .mul, a, b => mul a b
  | .div, a, b => div a b | .max, a, b => max a b | .min, a, b => min a b

def inPadBounds : List Nat → List Nat → List Nat → Bool
  | c :: cs, l :: ls, s :: ss => decide (l ≤ c ∧ c < l + s) && inPadBounds cs ls ss
  | _, _, _ => true

def evalTensor {R : Type} [BHField R] (env : Nat → List Nat → R) : RawTensor R → List Nat → R
  | .param slot shape, coords => env slot [flatIndex shape coords]
  | .constR v _, _ => v
  | .reshape x srcShape dstShape, coords => evalTensor env x (unflatIndex srcShape (flatIndex dstShape coords))
  | .permute x invOrder, coords => evalTensor env x (invOrder.map fun i => coords.getD i 0)
  | .expand x srcShape, coords => evalTensor env x (bcastCoords srcShape coords)
  | .pad x lo _ srcShape fill, coords =>
      if inPadBounds coords lo srcShape then evalTensor env x ((coords.zip lo).map fun (c, l) => c - l) else fill
  | .shrink x starts, coords => evalTensor env x ((coords.zip starts).map fun (c, st) => c + st)
  | .flip x axes shape, coords => evalTensor env x (((axes.zip shape).zip coords).map fun ((fl, s), c) => if fl then s - 1 - c else c)
  | .cat a b axis splitAt, coords =>
      let ci := coords.getD axis 0
      if decide (ci < splitAt) then evalTensor env a coords else evalTensor env b (listSet coords axis (ci - splitAt))
  | .unary op x, coords => evalUnary op (evalTensor env x coords)
  | .binary op a b aShape bShape, coords =>
      evalBinary op (evalTensor env a (bcastCoords aShape coords)) (evalTensor env b (bcastCoords bShape coords))
  | .reduce op x axis axisLen keepdim, coords =>
      let body (k : Nat) := evalTensor env x (if keepdim then listSet coords axis k else listInsert coords axis k)
      match op with | .add => sumN axisLen body | .max => maxN axisLen body
  | .whereLt lhs rhs t f, coords => if decide (lhs coords < rhs coords) then evalTensor env t coords else evalTensor env f coords
  | .whereEq lhs rhs t f, coords => if decide (lhs coords = rhs coords) then evalTensor env t coords else evalTensor env f coords
  | .whereValLt a b t f aS bS tS fS, coords =>
      if BHField.lt (evalTensor env a (bcastCoords aS coords)) (evalTensor env b (bcastCoords bS coords))
      then evalTensor env t (bcastCoords tS coords) else evalTensor env f (bcastCoords fS coords)
  | .whereValEq a b t f aS bS tS fS, coords =>
      if BHField.eq (evalTensor env a (bcastCoords aS coords)) (evalTensor env b (bcastCoords bS coords))
      then evalTensor env t (bcastCoords tS coords) else evalTensor env f (bcastCoords fS coords)

-- **** Hierarchical Compositional Model Lemmas ****

def runLayers {S W : Type} (layer : W → S → S) : List W → S → S
  | [], x      => x
  | w :: ws, x => runLayers layer ws (layer w x)

theorem runLayers_congr {S W : Type} {impl spec : W → S → S}
    (hLayer : ∀ w x, impl w x = spec w x) (ws : List W) (x : S) :
    runLayers impl ws x = runLayers spec ws x := by
  induction ws generalizing x with | nil => rfl | cons w ws ih => simp only [runLayers, hLayer w x]; exact ih _

def runShiftedLayers {S W : Type} (head body : W → S → S) (w0 : W) : List W → S → S
  | [], x       => body w0 x
  | w1 :: ws, x => runShiftedLayers head body w1 ws (head w1 (body w0 x))

theorem shifted_layers_equiv {S W : Type} (head body : W → S → S) (w0 : W) (ws : List W) (x : S) :
    runShiftedLayers head body w0 ws (head w0 x) = runLayers (fun w s => body w (head w s)) (w0 :: ws) x := by
  induction ws generalizing w0 x with | nil => rfl | cons w1 ws ih => simp only [runShiftedLayers, runLayers]; exact ih w1 _

end Blackhole.Equiv
