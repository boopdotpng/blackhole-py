import Problem
open Blackhole.Equiv BHField Stage
set_option linter.unusedSimpArgs false

-- Both kernels write one face, on one worker.
def single : WriteWitness := { invCid := fun _ => 0, invI := fun _ => 0, invLf := fun _ => 0 }
def schedule : Maps := ⟨single, single⟩

theorem loss_correct : Output0 schedule := by
  unfold Output0
  bh_equiv [spec0] [schedule, single, ops0, k0o0, k0o0Writes]

-- Don't unfold the reduction again. Use its contract at the consumer's read.
theorem update_correct : Output1 schedule := by
  unfold Output1
  intro R F env u i hi j hj c hc
  obtain rfl : i = 0 := by omega
  obtain rfl : j = 0 := by omega
  have loss := loss_correct env u 0 (by decide) 0 (by decide) c hc
  unfold schedule single at loss
  bh_reduce [spec1] [schedule, single, ops1, k1o0, k1o0Writes]
  simp only [Nat.div_eq_of_lt hc, Nat.mod_eq_of_lt hc]
  rw [loss]
  bh_unfold [spec0]
  all_goals bh_finish

theorem certificate : Obligation := by
  refine ⟨schedule, ?_, ?_, loss_correct, update_correct⟩
  · bh_writes [schedule, single, k0o0Writes, ops0]
  · bh_writes [schedule, single, k1o0Writes, ops1]
