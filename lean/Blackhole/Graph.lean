import Blackhole.GemvCheck

/- Composition at launch boundaries. An output is a function of its row.
   A launch consumes the previous launch's result. Python checks the actual
   CALL/AFTER edges and the distinct buffer bindings before emitting this tree. -/
namespace Blackhole.Graph
open GemvCheck Blackhole.Kernels.Gemv

/-- One FP32 pack kernel with one 64-element block per worker. -/
structure Pack where
  cores : Nat
  read : Addr
  write : Addr
  cols : Nat
  relu : Bool

inductive Program where
  | projection (p : Plan)
  | pack (p : Pack) (src : Program)

def Program.eval (W : Nat → Nat → Int) (x : Nat → Int) : Program → Nat → Int
  | .projection p, n => run p W x (n / 64 / p.blocks) (n / 64 % p.blocks) (n % 64)
  | .pack p src, n =>
    if n % 16 < p.cols then
      activate p.relu (Program.eval W x src (p.read.eval (n / 64) 0 0 0 * 64 + n % 64))
    else 0

/-- Expression reconstructed from the launches. Consecutive ReLUs are idempotent. -/
def Program.relu : Program → Bool
  | .projection p => p.relu
  | .pack p src => p.relu || src.relu

def Pack.Valid (rows : Nat) (p : Pack) : Prop :=
  rows = p.cores * 64 ∧ p.cols = 16 ∧
  p.read = ⟨0, stride p.cores 1, 0, 0, 0⟩ ∧ p.write = p.read

/-- The address of the block both consumed and written by each pack worker. -/
theorem pack_address {rows : Nat} {p : Pack} (ok : p.Valid rows) {c : Nat} (hc : c < p.cores) :
    p.read.eval c 0 0 0 = c ∧ p.write.eval c 0 0 0 = c := by
  obtain ⟨_, _, rd, wr⟩ := ok
  unfold stride at rd
  split at rd
  · have : c = 0 := by omega
    simp [wr, rd, Addr.eval, this]
  · simp [wr, rd, Addr.eval]

def Ready (s : Spec) : Program → Prop
  | .projection p => Valid {s with relu := p.relu} p
  | .pack p src => p.Valid s.rows ∧ Ready s src

theorem compose {s : Spec} {g : Program} (ok : Ready s g) (W : Nat → Nat → Int) (x : Nat → Int)
    (n : Nat) (hn : n < s.rows) :
    Program.eval W x g n = activate g.relu (specGemv s.width W x n) := by
  induction g generalizing n with
  | projection p =>
    have h : Valid {s with relu := p.relu} p := ok
    obtain ⟨hc, hb, hw⟩ := coverage h n hn
    have eq := sound h W x hc hb (Nat.mod_lt n (by decide : 0 < 64))
    rw [hw] at eq
    exact eq
  | pack p src ih =>
    obtain ⟨hp, hsrc⟩ := (show p.Valid s.rows ∧ Ready s src from ok)
    have hc : n / 64 < p.cores := by rw [hp.1] at hn; omega
    rw [Program.eval, hp.2.1, ite_eq_left (Nat.mod_lt n (by decide : 0 < 16)),
        (pack_address hp hc).1, Nat.mul_comm _ 64, Nat.div_add_mod, ih hsrc n hn, Program.relu]
    cases hp' : p.relu <;> cases hs : src.relu <;> simp [activate] <;> omega

theorem verifyGraph (s : Spec) (g : Program) (ok : Ready s g) (act : g.relu = s.relu) :
    ∀ W x n, n < s.rows → Program.eval W x g n = spec s W x n := by
  intro W x n hn
  rw [compose ok W x n hn, act]
  rfl

end Blackhole.Graph
