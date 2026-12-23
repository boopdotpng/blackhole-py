import Blackhole.Kernels.Gemv

/- One event per 32-element QKV block. Activation rows are the output of
   the preparation loop. They can contain arbitrary values. -/
namespace Qkv
open Blackhole.Semantics Blackhole.Precision Blackhole.Kernels.Gemv

def Covers (events : List Nat) (n : Nat) : Prop :=
  events.Nodup ∧ ∀ j, j ∈ events ↔ j < n

theorem coverage (events : List Nat) (n : Nat)
    (hp : (List.range n).Perm events) : Covers events n :=
  ⟨hp.nodup List.nodup_range, fun _ => hp.symm.mem_iff.trans List.mem_range⟩

structure Job where
  dst : Nat
  weight : Nat
  input : Nat
  deriving DecidableEq

-- Q, gate, relative projection and sink share the first prepared row.
-- K and V, including the two optional dynamic taps, use rows one and two.
def source (rows j : Nat) : Nat :=
  if rows == 1 || j < 204 || j == 268 then 0
  else if j < 236 || j == 269 then 1 else 2

def Job.ok (rows : Nat) (j : Job) : Bool :=
  j.weight == j.dst && j.input == source rows j.dst && j.input < rows

structure LoopPlan where
  outer : Nat
  chunk : Nat
  phases : Nat
  incr : Nat
  deriving DecidableEq

def projection : LoopPlan := ⟨36,4,3,1⟩
def experts : LoopPlan := ⟨12,12,3,1⟩

def run (p : LoopPlan) (faces : Nat) (W x : Nat → Nat → Int) (j : Job) (f lane : Nat) :=
  sumInt p.outer fun o => sumInt p.chunk fun i => sumInt 16 fun k =>
    repackBf16 W faces j.weight (o*p.chunk+i) f k lane * x j.input ((o*p.chunk+i)*16+k)

-- The streamed copy supplies one chunk, then the two unpackers walk it
-- and the input in lockstep. Prove the flattened dot for arbitrary values.
theorem flatten (p : LoopPlan) (faces : Nat) (W x : Nat → Nat → Int) (j : Job) (f lane : Nat) :
    run p faces W x j f lane = specGemv (p.outer*p.chunk*16) W (x j.input)
      (tileRow faces j.weight f lane) :=
  gemv_k_loop_eq p.outer p.chunk (fun k => W (tileRow faces j.weight f lane) k * x j.input k)

def Accuracy (p : LoopPlan) : Prop :=
  ∀ a b : Nat → Nat, (∀ i, i < 2304 → a i < 256) → (∀ i, i < 2304 → b i < 256) →
    sumNat 2304 (fun i => a i * b i) - sumNat 2304 (fun i => fpuMul p.phases (a i) (b i)) ≤ 16128

theorem three_phase {p : LoopPlan} (h : p.phases = 3) : Accuracy p := by
  intro a b ha hb
  rw [h]
  exact dot_fidelity_err_bound 3 2304 a b ha hb

def Refines (p : LoopPlan) (rows n : Nat) (jobs : List Job) : Prop :=
  Covers (jobs.map Job.dst) n ∧ Accuracy p ∧
  ∀ j ∈ jobs, j.input < rows ∧ ∀ W x f lane,
    run p 2 W x j f lane = specGemv 2304 W (x (source rows j.dst)) (j.dst*32 + f*16 + lane)

theorem certify (p : LoopPlan) (rows n : Nat) (jobs : List Job)
    (shape : p = projection) (order : (List.range n).Perm (jobs.map Job.dst))
    (addr : jobs.all (Job.ok rows)) : Refines p rows n jobs := by
  subst p
  refine ⟨coverage _ _ order, three_phase rfl, ?_⟩
  intro j mem
  have h := List.all_eq_true.mp addr j mem
  simp only [Job.ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  refine ⟨h.2, ?_⟩
  intro W x f lane
  rw [flatten, h.1.1, h.1.2]
  rfl

end Qkv
