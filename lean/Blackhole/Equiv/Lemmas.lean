import Blackhole.Equiv.Stage

/- Small, policy-free building blocks for handwritten proofs. No schedule recognition. -/
namespace Blackhole.Equiv
open BHField

/-- Contiguous assignment: each worker makes `trips` writes of `width` faces.
    This is just a candidate. `ValidBijection` checks it against the actual stream. -/
def WriteWitness.blocks (width trips : Nat) : WriteWitness where
  invCid f := f / width / trips
  invI f := f / width % trips
  invLf f := f % width

/-- Eliminate a one-chunk scratch fill without unrolling general reductions. -/
theorem loopFold_one {S : Type} (init : S) (step : Nat → S → S) :
    loopFold init step 1 = step 0 init := rfl

/-- Prove a loop summary by stating what is true after each prefix. -/
theorem loopFold_invariant {S : Type} {init : S} {step : Nat → S → S} (n : Nat)
    (inv : Nat → S → Prop) (base : inv 0 init)
    (next : ∀ i s, i < n → inv i s → inv (i+1) (step i s)) :
    inv n (loopFold init step n) := by
  induction n with
  | zero => exact base
  | succ n ih => exact next n _ (Nat.lt_succ_self n) (ih fun i s h => next i s (by omega))

/-- Simulation of a loop whose registers represent a differently shaped reference state. -/
theorem loopFold_map {S T : Type} (repr : S → T) (init : S) (step : Nat → S → S)
    (ref : Nat → T → T) (n : Nat)
    (commute : ∀ i s, i < n → repr (step i s) = ref i (repr s)) :
    repr (loopFold init step n) = loopFold (repr init) ref n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [loopFold, commute n _ (by omega), ih (fun i s h => commute i s (by omega)), loopFold]

/-- Reuse two independent contracts without unfolding their bodies. -/
theorem pipeline_congr {A B C : Type} {f f' : A → B} {g g' : B → C}
    (first : ∀ x, f x = f' x) (second : ∀ y, g y = g' y) (x : A) :
    g (f x) = g' (f' x) := by rw [first, second]

/-- A pointwise update doesn't change values outside its destination interval. -/
theorem patchTile_unchanged {R : Type} (old value : TileFn R) (off count f r c : Nat)
    (outside : f < off ∨ off + count ≤ f) :
    patchTile old off count value f r c = old f r c := by
  unfold patchTile; split <;> first | rfl | omega

end Blackhole.Equiv
