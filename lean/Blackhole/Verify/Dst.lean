import Std.Tactic.BVDecide

/- Physical row addressing on Blackhole with REMAP_ADDRS and SWIZZLE_32B.
   A wide datum occupies two rows but consults a separate valid bit. -/
namespace Dst
abbrev Row := BitVec 10

def adj16 (r : Row) : Row :=
  (r &&& 0x3c7) ^^^ ((r &&& 0x30) >>> 1) ^^^ ((r &&& 8) <<< 2)

def expand (r : Row) : Row := ((r &&& 0x1f8) <<< 1) ||| (r &&& 0x207)

def valid32 (r : Row) : Row := expand (adj16 r)

def adj32 (r : Row) : Row :=
  let x := adj16 r
  expand ((x &&& 0x3f3) ^^^ ((x &&& 0x18) >>> 1) ^^^ ((x &&& 4) <<< 1))

def un16 (r : Row) : Row :=
  (r &&& 0x3c7) ||| ((r &&& 0x18) <<< 1) ||| ((r &&& 0x20) >>> 2)

def un32 (r : Row) : Row :=
  let x := ((r &&& 0x3f0) >>> 1) ||| (r &&& 7)
  un16 ((x &&& 0x3f3) ||| ((x &&& 4) <<< 1) ||| (((x >>> 1) ^^^ (x >>> 2)) &&& 4))

theorem narrow (r : Row) : adj16 (un16 r) = r ∧ un16 (adj16 r) = r := by
  unfold adj16 un16
  bv_decide

-- Exactly one wide row owns either half. The translation preserves the
-- aligned four-wide-face / eight-narrow-face block in both directions.
theorem wide (r : Row) (h : r < 512) :
    un32 (adj32 r) = r ∧ un32 (adj32 r + 8) = r ∧
    adj32 r &&& 8 = 0 ∧ valid32 r &&& 8 = 0 ∧
    (adj32 r >>> 7) = r >>> 6 ∧ (valid32 r >>> 7) = r >>> 6 := by
  simp only [adj32, valid32, expand, adj16, un32, un16]
  bv_decide

theorem reinterpret (r : Row) :
    un32 (adj16 r) < 512 ∧ un32 (adj16 r) >>> 6 = r >>> 7 ∧
    (adj32 (un32 (adj16 r)) = adj16 r ∨ adj32 (un32 (adj16 r)) + 8 = adj16 r) := by
  simp only [adj32, expand, adj16, un32, un16]
  bv_decide

theorem valid_unique (a b : Row) (ha : a < 512) (hb : b < 512) :
    valid32 a = valid32 b → a = b := by
  simp only [valid32, expand, adj16]
  bv_decide

inductive Format where
  | bf16 | fp16 | int16 | fp32 | int32
  deriving DecidableEq

inductive State where
  | uninitialized | empty | live (format : Format)
  deriving DecidableEq

-- ZEROACC establishes only a fold identity. No data has been materialized.
def foldable : State → Bool
  | .uninitialized => false
  | _ => true

def vectorReadable : State → Bool
  | .live _ => true
  | _ => false

theorem read_live (s : State) :
    vectorReadable s ↔ ∃ f, s = .live f := by cases s <;> simp [vectorReadable]

theorem identity_only : foldable .empty ∧ ¬ vectorReadable .empty ∧
    ¬ foldable .uninitialized := by decide

abbrev Valid := Row → Bool
def update (v : Valid) (r : Row) (bit : Bool) : Valid :=
  fun x => if x = r then bit else v x

def seed (v : Valid) (block : Row) : Valid :=
  fun x => (x >>> 7 == block) || v x

-- Materializing the narrow block first establishes the bits a subsequent
-- wide write leaves untouched. No intervening ZEROACC is permitted.
theorem seeded (v : Valid) (r : Row) :
    update (seed v (r >>> 7)) (valid32 (un32 (adj16 r))) true (adj16 r) = true := by
  have hb : adj16 r >>> 7 = r >>> 7 := by unfold adj16; bv_decide
  simp [update, seed, hb]

theorem unseeded (r : Row) (h : r < 512) :
    update (fun _ => false) (valid32 r) true (adj32 r + 8) = false := by
  have ne : adj32 r + 8 ≠ valid32 r := by
    simp only [adj32, valid32, expand, adj16]
    bv_decide
  rw [update, ite_eq_right ne]

-- A port is selected by a group of 256 rows and the low three bits.
def port (r : Row) := ((r >>> 8) <<< 3) ||| (r &&& 7)

theorem collision (a b : Row) :
    port a = port b ↔ (a >>> 8 = b >>> 8 ∧ a &&& 7 = b &&& 7) := by
  unfold port
  bv_decide

inductive Writer where
  | clear
  | put (r : Row)

def uses : Writer → Row → Prop
  | .clear, _ => True
  | .put r, p => port r = p

theorem exclusive (a b : Writer) (independent : ∀ p, uses a p → ¬ uses b p) :
    ∃ x y, a = .put x ∧ b = .put y ∧ port x ≠ port y := by
  cases a <;> cases b <;> simp [uses] at *
  exact Ne.symm independent

end Dst
