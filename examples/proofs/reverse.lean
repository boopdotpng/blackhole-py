import Problem
open Blackhole.Equiv BHField Stage

-- Work backwards from the output face. This isn't the default contiguous schedule.
def reversed : Maps where
  k0o0 := { invCid := fun f => 3 - f, invI := fun _ => 0, invLf := fun _ => 0 }

theorem certificate : Obligation := by
  refine ⟨reversed, ?_, ?_⟩
  · bh_writes [reversed, k0o0Writes, ops0]
  · unfold Output0
    bh_reduce [spec0] [reversed, ops0, k0o0, k0o0Writes]
    rw [← right_distrib]
    bh_finish
