import Problem
open Blackhole.Equiv BHField Stage

-- A single worker stores one face per iteration, in increasing order.
def serial : Maps where
  k0o0 := { invCid := fun _ => 0, invI := id, invLf := fun _ => 0 }

theorem certificate : Obligation := by
  refine ⟨serial, ?_, ?_⟩
  · bh_writes [serial, k0o0Writes, ops0]
  · unfold Output0
    intro R F env u f hf
    bh_reduce [spec0] [serial, ops0, k0o0, k0o0Writes]
    -- At the first write the incoming sum is empty; at the second it contains x[0].
    have h : f = 0 ∨ f = 1 := by omega
    rcases h with rfl | rfl <;>
      simp (discharger := omega) [Nat.div_eq_of_lt, Nat.mod_eq_of_lt, sumN, zero_add] <;> bh_finish
