import Blackhole.Verify.Qkv

/- Indexed gate/up GEMVs. W is the logical decoded BFP matrix, and combine
   denotes the pointwise activation, weighting and final BF16 conversion. -/
namespace Moe
open Qkv Blackhole.Kernels.Gemv

structure Route where
  dst : Nat
  idSlot : Nat
  gate : Nat
  up : Nat
  gain : Nat

def Route.ok (r : Route) : Bool :=
  r.idSlot == r.dst / 18 && r.gain == r.idSlot &&
    r.gate == r.dst % 18 && r.up == 18 + r.gate && r.dst < 144

-- IDs are read as signed 32-bit controls. The device clamps both ends.
def expert (id : Int) := min id.toNat 127

theorem bounds (id : Int) (j : Nat) (hj : j < 36) : expert id * 36 + j < 128 * 36 := by
  unfold expert
  omega

def Codec (bits bytes : Nat) : Prop :=
  (bits = 4 ∨ bits = 8) ∧ bytes = 4 * (16 + 256 * bits / 8)

instance (a b : Nat) : Decidable (Codec a b) := by unfold Codec; infer_instance

def execute (p : LoopPlan) (r : Route) (ids : Nat → Int)
    (W : Nat → Nat → Int) (x : Nat → Int) (combine : Nat → Int → Int → Int) (f l : Nat) :=
  let dot := fun off => run p 4 W (fun _ => x)
    ⟨r.dst, expert (ids r.idSlot) * 36 + off, 0⟩ f l
  combine r.gain (dot r.gate) (dot r.up)

def spec (j : Nat) (ids : Nat → Int) (W : Nat → Nat → Int) (x : Nat → Int)
    (combine : Nat → Int → Int → Int) (f l : Nat) :=
  let dot := fun branch => specGemv 2304 W x
    (((expert (ids (j/18))*2 + branch)*18 + j%18)*64 + f*16 + l)
  combine (j/18) (dot 0) (dot 1)

def Refines (p : LoopPlan) (bits bytes : Nat) (routes : List Route) : Prop :=
  Codec bits bytes ∧ Covers (routes.map Route.dst) 144 ∧ Accuracy p ∧
  ∀ r ∈ routes, r.idSlot < 8 ∧ ∀ ids W x combine f l,
    execute p r ids W x combine f l = spec r.dst ids W x combine f l

theorem certify (p : LoopPlan) (bits bytes : Nat) (routes : List Route)
    (shape : p = experts) (codec : Codec bits bytes)
    (order : (List.range 144).Perm (routes.map Route.dst))
    (addr : routes.all Route.ok) : Refines p bits bytes routes := by
  subst p
  refine ⟨codec, coverage _ _ order, three_phase rfl, ?_⟩
  intro r mem
  have h := List.all_eq_true.mp addr r mem
  simp only [Route.ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hi, hg⟩, h0⟩, h1⟩, hd⟩ := h
  refine ⟨by omega, ?_⟩
  intro ids W x combine f l
  simp only [execute, spec, flatten, Blackhole.Semantics.tileRow, hg, hi, h1, h0, experts]
  congr 2 <;> omega

end Moe
