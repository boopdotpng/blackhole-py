/- The sequential kernel order numbers the events of any finite expansion.
   A visit to a loop or guard may have an arbitrary length. Both endpoints
   see the same visits, including no visits at all. -/
namespace Sync

structure Edge where
  scope : Nat
  producer : Nat
  consumer : Nat
  post : Nat
  wait : Nat
  lag : Nat

def Edge.ok (e : Edge) : Bool :=
  e.producer < 5 && e.consumer < 5 && e.producer != e.consumer &&
    (e.post < e.wait || 0 < e.lag)

-- Each child is a (possibly nested) interval. A post follows its child
-- and a wait precedes its child. No fixed trip bound is needed.
structure Region where
  visits : Nat
  width : Nat
  enter : Nat → Nat → Nat
  leave : Nat → Nat → Nat
  between : ∀ i j a b, i < j → j < visits → a < width → b < width → leave i a < enter j b
  within : ∀ i a b, i < visits → a < b → b < width → leave i a < enter i b

/-- Wait i uses initial credit when i < lag, otherwise it requires post i-lag. -/
def Needs (e : Edge) (r : Region) (p c : Nat) : Prop :=
  ∃ i, i < r.visits ∧ e.lag ≤ i ∧ e.post < r.width ∧ e.wait < r.width ∧
    p = r.leave (i - e.lag) e.post ∧ c = r.enter i e.wait

theorem forward {e : Edge} {r : Region} {p c : Nat}
    (h : e.ok) (dep : Needs e r p c) : p < c := by
  obtain ⟨i, hi, hlag, hp, hc, rfl, rfl⟩ := dep
  by_cases z : e.lag = 0
  · simp [Edge.ok, z] at h
    rw [z, Nat.sub_zero]
    exact r.within _ _ _ hi h.2 hc
  · exact r.between _ _ _ _ (by omega) hi hp hc

-- The abstract machine removes any ready event. A local RISC dependency
-- is in program order. All other blocking dependencies use a listed edge.
def Step (need : Nat → Nat → Prop) (next pending : List Nat) : Prop :=
  ∃ c ∈ pending, (∀ p ∈ pending, ¬ need p c) ∧ next = pending.erase c

def Safe (es : List Edge) : Prop :=
  ∀ (regions : Nat → Region) (need : Nat → Nat → Prop),
    (∀ p c, need p c → p < c ∨ ∃ e ∈ es, Needs e (regions e.scope) p c) →
    WellFounded (Step need) ∧ ∀ pending, pending ≠ [] → ∃ next, Step need next pending

theorem certify (es : List Edge) (ok : es.all Edge.ok) : Safe es := by
  intro regions need localOrEdge
  constructor
  · apply Subrelation.wf _ (measure (fun l : List Nat => l.length)).wf
    rintro next pending ⟨c, mem, _, rfl⟩
    change (pending.erase c).length < pending.length
    rw [List.length_erase_of_mem mem]
    have := List.length_pos_of_mem mem
    omega
  · intro pending nonempty
    let c := pending.min nonempty
    refine ⟨pending.erase c, c, List.min_mem nonempty, ?_, rfl⟩
    intro p mem dep
    have hp : c ≤ p := List.min_le_of_mem mem
    rcases localOrEdge p c dep with h | ⟨e, he, h⟩
    · exact Nat.not_lt_of_le hp h
    · exact Nat.not_lt_of_le hp (forward (List.all_eq_true.mp ok e he) h)

-- Prefix inequalities in the counter graph compose by adding weights.
theorem path {a b c i j : Nat} (ab : b ≤ a+i) (bc : c ≤ b+j) : c ≤ a+(i+j) := by omega

theorem capacity {init posts waits bound : Nat}
    (returnPath : posts ≤ waits + bound) (fits : init + bound ≤ 15) :
    init + posts - waits ≤ 15 := by omega

theorem balanced (init visits : Nat) : init + visits - visits = init := by omega

end Sync
