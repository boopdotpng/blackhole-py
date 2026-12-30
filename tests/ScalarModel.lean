import Problem
import Std
open Blackhole.Equiv

-- A consistency witness only. Give -1 priority as bottom and use the constant exponential.
private def join (a b : Rat) := if a = -1 then b else if b = -1 then a else max a b

@[instance_reducible] private def witness : BHField Rat where
  zero := 0
  one := 1
  negInf := -1
  ofRat := fun n d => n / (d : Rat)
  add := (· + ·)
  mul := (· * ·)
  neg := (-·)
  recip := (·⁻¹)
  max := join
  exp2 := fun _ => 1
  log2 := id
  sqrt := id
  lt := fun x y => decide (x < y)
  eq := fun x y => decide (x = y)
  ofRat_zero := by simp [Rat.div_def]
  ofRat_one := by simp [Rat.div_def]; exact Rat.inv_eq_of_mul_eq_one (by simp)
  ofRat_add := by intros; simp [Rat.div_def, Rat.add_mul]
  ofRat_mul := by intros; simp [Rat.div_def, Rat.inv_mul_rev]; grind
  ofRat_neg := by intros; simp [Rat.div_def, Rat.neg_mul]
  ofRat_cancel := by
    intro a d k _ hk
    have h : (k : Rat) ≠ 0 := by simp [Nat.ne_of_gt hk]
    simp [Rat.div_def, Rat.inv_mul_rev, ← Rat.mul_assoc, Rat.intCast_natCast]
    rw [Rat.mul_assoc _ (k : Rat), Rat.mul_inv_cancel _ h, Rat.mul_one]
  add_comm := Rat.add_comm
  add_assoc := Rat.add_assoc
  add_zero := Rat.add_zero
  add_neg := Rat.add_neg_cancel
  mul_comm := Rat.mul_comm
  mul_assoc := Rat.mul_assoc
  mul_one := Rat.mul_one
  mul_zero := Rat.mul_zero
  left_distrib := Rat.mul_add
  neg_mul := Rat.neg_mul
  neg_neg := Rat.neg_neg
  max_comm := by unfold join; grind
  max_assoc := by unfold join; grind
  max_idem := by unfold join; grind
  max_negInf := by simp [join]
  exp2_zero := rfl
  exp2_add := by intros; simp

theorem certificate : Obligation := ⟨witness, by decide⟩
