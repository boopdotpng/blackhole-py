/- Logical ownership for the sequential bank projection of a TileIR kernel.
   Atomic effects describe the DSL protocol, not physical ping/pong timing. -/
namespace Banks

structure State where
  a : Bool
  b : Bool
  deriving DecidableEq

inductive Op where
  | putA | putB | borrowB
  | readA (releaseA : Bool)
  | readB (releaseB : Bool)
  | readAB (releaseA releaseB : Bool)

def step (s : State) : Op → Option State
  | .putA => if s.a then none else some { s with a := true }
  | .putB => if s.b then none else some { s with b := true }
  | .borrowB => if s.b then none else some s
  | .readA ra => if s.a then some { s with a := !ra } else none
  | .readB rb => if s.b then some { s with b := !rb } else none
  | .readAB ra rb => if s.a && s.b then some ⟨!ra, !rb⟩ else none

inductive Code where
  | skip
  | op (o : Op)
  | seq (x y : Code)
  | star (body : Code)

-- A guard can skip or run once. Admitting arbitrary repetitions covers both,
-- including independent choices on every visit in a surrounding loop.
inductive Trace : Code → List Op → Prop where
  | skip : Trace .skip []
  | op : Trace (.op o) [o]
  | seq : Trace x xs → Trace y ys → Trace (.seq x y) (xs ++ ys)
  | stop : Trace (.star x) []
  | more : Trace x xs → Trace (.star x) ys → Trace (.star x) (xs ++ ys)

def run (s : State) (ops : List Op) := ops.foldlM step s

def check : Code → State → Option State
  | .skip, s => some s
  | .op o, s => step s o
  | .seq x y, s => (check x s).bind (check y)
  | .star x, s => if check x s = some s then some s else none

theorem run_append (s : State) (xs ys : List Op) :
    run s (xs ++ ys) = (run s xs).bind (fun m => run m ys) := List.foldlM_append

theorem sound {p ops} (t : Trace p ops) {s r : State} (ok : check p s = some r) :
    run s ops = some r := by
  induction t generalizing s r with
  | skip => exact ok
  | op => simpa [run, check] using ok
  | seq hx hy ix iy =>
    simp only [check, Option.bind_eq_some_iff] at ok
    obtain ⟨mid, h₁, h₂⟩ := ok
    rw [run_append]
    rw [ix h₁]
    exact iy h₂
  | stop =>
    simp only [check] at ok
    split at ok
    · exact ok
    · contradiction
  | more hx hy ix iy =>
    unfold check at ok
    split at ok
    next h =>
      rw [run_append]
      rw [ix h]
      exact iy (by simp only [check, h, ite_true, ok])
    next => contradiction

def empty : State := ⟨false, false⟩
def Safe (p : Code) := ∀ ops, Trace p ops → run empty ops = some empty
theorem certify (p : Code) (ok : check p empty = some empty) : Safe p :=
  fun _ t => sound t ok

-- Keep B across an arbitrary number of inner products, then consume it.
example : Safe (.seq (.op .putB)
    (.seq (.star (.seq (.op .putA) (.op (.readAB true false))))
      (.seq (.op .putA) (.op (.readAB true true))))) := certify _ (by decide)

end Banks
