import Blackhole.Kernels.Gemv

/- Logical semantics of a streamed four-face BF16 GEMV. The adapter checks
   the loop tree and wiring. Here we check the actual tile address maps, the
   result shape and the packer against an independently supplied contract.
   Values are exact integers. Phase precision is a separate local property. -/
namespace Blackhole.GemvCheck
open Blackhole.Semantics Blackhole.Kernels.Gemv

structure Spec where
  rows : Nat
  width : Nat
  relu : Bool
  fullProduct : Bool

/-- Affine tile address in (core, output block, outer K, inner K). -/
structure Addr where
  start : Nat
  core : Nat
  block : Nat
  outer : Nat
  inner : Nat
  deriving DecidableEq, Repr

def Addr.eval (a : Addr) (c b o i : Nat) :=
  a.start + c * a.core + b * a.block + o * a.outer + i * a.inner

/-- The five SHARE arguments as evaluated on one participating worker. -/
structure Member where
  count : Nat
  rank : Nat
  leader : Nat
  coord : Nat
  rect : Nat
  deriving DecidableEq

inductive Delivery where
  | direct
  | column (members : List Member)
  deriving DecidableEq

-- First logical column, leader (0,0), NoC1. Logical (0,y) maps to (1,y+2).
-- The firmware's delivery of the common input is assumed.
def column (cores : Nat) : Delivery :=
  let last := (cores + 1) * 64 + 1
  .column ((List.range cores).map fun c => ⟨cores, c, 0, 129, 129 + last * 4096 + 2^24⟩)

structure Plan where
  cores : Nat
  blocks : Nat
  outer : Nat
  chunk : Nat
  weights : Addr  -- DRAM start of a chunk, in 64 × 16 tiles
  localW : Addr   -- tile within that chunk
  localX : Addr   -- tile within the complete vector, in groups of 16
  output : Addr   -- DRAM destination in groups of 64
  cols : Nat
  relu : Bool
  phases : Nat
  incr : Nat
  delivery : Delivery

def Plan.tiles (p : Plan) := p.outer * p.chunk

-- A compiler can fold a one-trip loop index to zero.
def stride (count step : Nat) := if count = 1 then 0 else step

def Valid (s : Spec) (p : Plan) : Prop :=
  0 < p.blocks ∧ 0 < p.tiles ∧
  s.rows = p.cores * p.blocks * 64 ∧ s.width = p.tiles * 16 ∧
  p.weights = ⟨0, stride p.cores (p.blocks * p.tiles), stride p.blocks p.tiles, stride p.outer p.chunk, 0⟩ ∧
  p.localW = ⟨0, 0, 0, 0, stride p.chunk 1⟩ ∧
  p.localX = ⟨0, 0, 0, stride p.outer p.chunk, stride p.chunk 1⟩ ∧
  p.output = ⟨0, stride p.cores p.blocks, stride p.blocks 1, 0, 0⟩ ∧
  p.cols = 16 ∧ p.relu = s.relu ∧
  1 ≤ p.phases ∧ p.phases ≤ 4 ∧ p.incr = 1 ∧
  (p.delivery = .direct ∨ (p.cores ≤ 10 ∧ p.delivery = column p.cores)) ∧
  (s.fullProduct = true → p.phases = 4)

instance (s : Spec) (p : Plan) : Decidable (Valid s p) := by unfold Valid; infer_instance

def activate (relu : Bool) (v : Int) := if relu then max 0 v else v

def spec (s : Spec) (W : Nat → Nat → Int) (x : Nat → Int) (row : Nat) :=
  activate s.relu (specGemv s.width W x row)

def dest (p : Plan) (c b lane : Nat) := p.output.eval c b 0 0 * 64 + lane

/-- Interpret one lane, including the weight layout, two K loops, and zero fill. -/
def run (p : Plan) (W : Nat → Nat → Int) (x : Nat → Int) (c b lane : Nat) :=
  if lane % 16 < p.cols then
    activate p.relu (sumInt p.outer fun o => sumInt p.chunk fun i => sumInt 16 fun k =>
      let t := p.weights.eval c b o 0 + p.localW.eval c b o i
      repackBf16 W 4 (t / p.tiles) (t % p.tiles) (lane / 16) k (lane % 16) *
        x (p.localX.eval c b o i * 16 + k))
  else 0

private theorem mul_stride {i n : Nat} (h : i < n) (step : Nat) :
    i * stride n step = i * step := by
  unfold stride
  split
  · have : i = 0 := by omega
    simp [this]
  · rfl

private theorem sum_congr {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumInt, sumInt, ih (fun i hi => h i (by omega)), h n (by omega)]

private theorem flatten_lt {a b m n : Nat} (ha : a < m) (hb : b < n) :
    a * n + b < m * n := by
  have h := Nat.mul_le_mul_right n ha
  rw [Nat.succ_mul] at h
  omega

theorem address {s : Spec} {p : Plan} (ok : Valid s p) {c b : Nat}
    (hc : c < p.cores) (hb : b < p.blocks) (lane : Nat) :
    dest p c b lane = (c * p.blocks + b) * 64 + lane := by
  obtain ⟨_, _, _, _, _, _, _, out, _⟩ := ok
  simp [dest, out, Addr.eval, mul_stride hc, mul_stride hb]

/-- Every row has a writer. Division recovers the unique coordinates of any write. -/
theorem coverage {s : Spec} {p : Plan} (ok : Valid s p) (n : Nat) (hn : n < s.rows) :
    let c := n / 64 / p.blocks
    let b := n / 64 % p.blocks
    c < p.cores ∧ b < p.blocks ∧ dest p c b (n % 64) = n := by
  have h := ok.1
  rw [ok.2.2.1] at hn
  have hc := (Nat.div_lt_iff_lt_mul h).mpr ((Nat.div_lt_iff_lt_mul (by decide : 0 < 64)).mpr hn)
  have hb := Nat.mod_lt (n / 64) h
  refine ⟨hc, hb, ?_⟩
  rw [address ok hc hb, Nat.mul_comm _ p.blocks, Nat.div_add_mod, Nat.mul_comm _ 64, Nat.div_add_mod]

theorem writer {s : Spec} {p : Plan} (ok : Valid s p) {c b lane : Nat}
    (hc : c < p.cores) (hb : b < p.blocks) (hl : lane < 64) :
    let n := dest p c b lane
    n < s.rows ∧ n / 64 / p.blocks = c ∧ n / 64 % p.blocks = b ∧ n % 64 = lane := by
  rw [address ok hc hb, ok.2.2.1]
  refine ⟨flatten_lt (flatten_lt hc hb) hl, ?_⟩
  have d : (c * p.blocks + b) / p.blocks = c := by
    rw [Nat.mul_comm, Nat.mul_add_div ok.1, Nat.div_eq_of_lt hb, Nat.add_zero]
  have m : (c * p.blocks + b) % p.blocks = b := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
  rw [show ((c * p.blocks + b) * 64 + lane) / 64 = c * p.blocks + b by omega, d, m]
  omega

theorem sound {s : Spec} {p : Plan} (ok : Valid s p) (W : Nat → Nat → Int) (x : Nat → Int)
    {c b lane : Nat} (hc : c < p.cores) (hb : b < p.blocks) (_hl : lane < 64) :
    run p W x c b lane = spec s W x (dest p c b lane) := by
  rw [address ok hc hb]
  obtain ⟨_, ht, _, width, w, localW, localX, _, cols, act, _⟩ := ok
  unfold run spec specGemv
  rw [cols, ite_eq_left (Nat.mod_lt _ (by decide : 0 < 16)), act, width]
  rw [show p.tiles * 16 = p.outer * p.chunk * 16 from rfl, ← gemv_k_loop_eq]
  apply congrArg (activate s.relu)
  apply sum_congr
  intro o ho
  apply sum_congr
  intro i hi
  apply sum_congr
  intro k _
  have h : o * p.chunk + i < p.tiles := flatten_lt ho hi
  have wt : p.weights.eval c b o 0 + p.localW.eval c b o i =
      p.tiles * (c * p.blocks + b) + (o * p.chunk + i) := by
    simp [w, localW, Addr.eval, mul_stride hc, mul_stride hb, mul_stride ho, mul_stride hi]
    rw [Nat.mul_comm p.tiles, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  have xt : p.localX.eval c b o i = o * p.chunk + i := by
    simp [localX, Addr.eval, mul_stride ho, mul_stride hi]
  have row : tileRow 4 (c * p.blocks + b) (lane / 16) (lane % 16) =
      (c * p.blocks + b) * 64 + lane := by unfold tileRow; omega
  simp only [wt, xt, Nat.mul_add_div ht, Nat.div_eq_of_lt h, Nat.add_zero,
             Nat.mul_add_mod, Nat.mod_eq_of_lt h, repackBf16, row]

theorem full_product {s : Spec} {p : Plan} (ok : Valid s p) (requested : s.fullProduct = true)
    (a b : Nat) : Precision.fpuMul p.phases a b = a * b := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, exactPhase⟩ := ok
  rw [exactPhase requested]
  exact Precision.hifi4_exact a b

/-- The contract for a single static plan. A successful check covers all
    inputs, all live rows and every writer, without enumerating any of them. -/
structure Refines (s : Spec) (p : Plan) : Prop where
  covers : ∀ n, n < s.rows →
    let c := n / 64 / p.blocks
    let b := n / 64 % p.blocks
    c < p.cores ∧ b < p.blocks ∧ dest p c b (n % 64) = n
  writes : ∀ W x c b lane, c < p.cores → b < p.blocks → lane < 64 →
    let n := dest p c b lane
    (n < s.rows ∧ n / 64 / p.blocks = c ∧ n / 64 % p.blocks = b ∧ n % 64 = lane) ∧
    run p W x c b lane = spec s W x n
  product : s.fullProduct = true → ∀ a b, Precision.fpuMul p.phases a b = a * b

theorem verify (s : Spec) (p : Plan) (ok : Valid s p) : Refines s p where
  covers := coverage ok
  writes W x _ _ _ hc hb hl := ⟨writer ok hc hb hl, sound ok W x hc hb hl⟩
  product := full_product ok

end Blackhole.GemvCheck
