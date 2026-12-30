import Problem
open Blackhole.Equiv BHField Stage
set_option linter.unusedSimpArgs false
set_option maxHeartbeats 2000000

-- Each worker owns a contiguous group of four output faces.
def groups : Maps where
  k0o0 := .blocks 4 1

theorem certificate : Obligation := by
  refine ⟨groups, ?_, ?_⟩
  · bh_writes [groups, k0o0Writes, ops0]
  · unfold Output0
    -- In this schedule, each chunk fills scratch in a single iteration.
    bh_equiv [spec0] [groups, ops0, k0o0, k0o0Writes, loopFold_one]
