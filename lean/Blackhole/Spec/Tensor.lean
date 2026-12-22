import Blackhole.Semantics

/-
General mathematical tensor-graph specification IR in Lean 4.

A tensor is a pure function `Idx → V` over an abstract algebra `MathOps V`
(`Int`, `Rat`, or any mathematical algebra with exact transcendentals).
The IR mirrors tinygrad's closed Tensor UOp dialect (Sources, 5 Movement Ops,
Index/Gather, Reduce, Elementwise ALU, Cast) plus clean semantic primitives
(`iota`, `topk`) and transparent `contract` markers carrying precision/accuracy
obligations that survive arbitrary fusion or kernel splitting.

This module is 100% model- and hardware-agnostic.
-/
namespace Blackhole.Spec

abbrev Shape := List Nat
abbrev Idx := List Nat

-- ============================================================================
-- 1. Shape & Index Algebra (row-major flatten / unflatten / broadcast / permute)
-- ============================================================================

def shapeProd : Shape → Nat
  | [] => 1
  | d :: ds => d * shapeProd ds

/-- Pointwise bounds check: `idx` has the same rank as `shape` and each coord is in range. -/
def inBounds : Shape → Idx → Prop
  | [], [] => True
  | d :: ds, i :: is => i < d ∧ inBounds ds is
  | _, _ => False

/-- Row-major linear offset of `idx` within `shape`. -/
def flattenIdx : Shape → Idx → Nat
  | [], _ => 0
  | _ :: _, [] => 0
  | _ :: ds, i :: is => i * shapeProd ds + flattenIdx ds is

/-- Row-major multi-index of linear offset `k` within `shape`. -/
def unflattenIdx : Shape → Nat → Idx
  | [], _ => []
  | _ :: ds, k => (k / shapeProd ds) :: unflattenIdx ds (k % shapeProd ds)

theorem shapeProd_pos_of_inBounds : ∀ {s : Shape} {idx : Idx}, inBounds s idx → 0 < shapeProd s
  | [], [], _ => by simp [shapeProd]
  | _ :: _, _ :: _, ⟨hi, hrest⟩ => by
      simp only [shapeProd]
      exact Nat.mul_pos (Nat.zero_lt_of_lt hi) (shapeProd_pos_of_inBounds hrest)

theorem flattenIdx_lt : ∀ {s : Shape} {idx : Idx}, inBounds s idx → flattenIdx s idx < shapeProd s
  | [], [], _ => by simp [flattenIdx, shapeProd]
  | d :: ds, i :: is, ⟨hi, hrest⟩ => by
      simp only [flattenIdx, shapeProd]
      have h1 := flattenIdx_lt hrest
      have h2 := Nat.mul_le_mul_right (shapeProd ds) hi
      rw [Nat.succ_mul] at h2
      omega

theorem unflattenIdx_inBounds : ∀ (s : Shape) {k : Nat}, k < shapeProd s → inBounds s (unflattenIdx s k)
  | [], k, _ => by simp [unflattenIdx, inBounds]
  | d :: ds, k, hk => by
      simp only [shapeProd] at hk
      simp only [unflattenIdx, inBounds]
      have hpos : 0 < shapeProd ds := by
        cases h : shapeProd ds with
        | zero => simp [h] at hk
        | succ _ => exact Nat.succ_pos _
      refine ⟨(Nat.div_lt_iff_lt_mul hpos).mpr hk, unflattenIdx_inBounds ds (Nat.mod_lt k hpos)⟩

theorem flattenIdx_unflattenIdx : ∀ (s : Shape) {k : Nat}, k < shapeProd s →
    flattenIdx s (unflattenIdx s k) = k
  | [], k, hk => by simp [shapeProd] at hk; simp [flattenIdx, hk]
  | _ :: ds, k, hk => by
      simp only [shapeProd] at hk
      have hpos : 0 < shapeProd ds := by
        cases h : shapeProd ds with
        | zero => simp [h] at hk
        | succ _ => exact Nat.succ_pos _
      simp only [unflattenIdx, flattenIdx]
      rw [flattenIdx_unflattenIdx ds (Nat.mod_lt k hpos), Nat.mul_comm, Nat.div_add_mod]

theorem unflattenIdx_flattenIdx : ∀ {s : Shape} {idx : Idx}, inBounds s idx →
    unflattenIdx s (flattenIdx s idx) = idx
  | [], [], _ => rfl
  | _ :: ds, i :: is, ⟨_, hrest⟩ => by
      have hpos : 0 < shapeProd ds := shapeProd_pos_of_inBounds hrest
      have hlt : flattenIdx ds is < shapeProd ds := flattenIdx_lt hrest
      simp only [flattenIdx, unflattenIdx]
      have hdiv : (i * shapeProd ds + flattenIdx ds is) / shapeProd ds = i := by
        rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hlt, Nat.add_zero]
      have hmod : (i * shapeProd ds + flattenIdx ds is) % shapeProd ds = flattenIdx ds is := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
      rw [hdiv, hmod, unflattenIdx_flattenIdx hrest]

/-- Right-aligned broadcasting shape (matches `tinybh`'s `_broadcast_shape`). -/
def broadcastShape (a b : Shape) : Shape :=
  let n := max a.length b.length
  let a' := List.replicate (n - a.length) 1 ++ a
  let b' := List.replicate (n - b.length) 1 ++ b
  List.zipWith max a' b'

/-- Map an output index in `outShape` back to the broadcast source coordinate in `srcShape`. -/
def broadcastIdx (srcShape outShape : Shape) (idx : Idx) : Idx :=
  let tail := idx.drop (outShape.length - srcShape.length)
  List.zipWith (fun d i => if d == 1 then 0 else i) srcShape tail

/-- Position of `target` in a permutation list, or `0` if absent. -/
def findPos (target : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => if x == target then 0 else 1 + findPos target xs

/-- Given output index `idx` of `permute src order`, recover input index in `src`. -/
def invPermuteIdx (order : List Nat) (srcRank : Nat) (idx : Idx) : Idx :=
  (List.range srcRank).map fun a => idx.getD (findPos a order) 0

/-- Check whether `idx` falls inside the unpadded region given `(offset, outSize)` bounds. -/
def inPadBounds : Shape → List (Nat × Nat) → Idx → Bool
  | [], [], _ => true
  | d :: ds, (o, _) :: bs, i :: is => decide (o ≤ i ∧ i < o + d) && inPadBounds ds bs is
  | _, _, _ => false

/-- Subtract pad offsets from `idx`. -/
def unpadIdx : List (Nat × Nat) → Idx → Idx
  | [], _ => []
  | (o, _) :: bs, i :: is => (i - o) :: unpadIdx bs is
  | _, [] => []

/-- Add shrink start offsets to `idx`. -/
def shrinkIdx : List (Nat × Nat) → Idx → Idx
  | [], _ => []
  | (o, _) :: bs, i :: is => (i + o) :: shrinkIdx bs is
  | _, [] => []

-- ============================================================================
-- 2. Tensor Expression IR (tinygrad UOp dialect + clean semantic primitives)
-- ============================================================================

inductive UnaryOp where
  | neg | recip | trunc | exp2 | log2 | sin | sqrt
  deriving DecidableEq, Repr

inductive BinaryOp where
  | add | mul | max | sub | div | idiv | mod | cmplt | cmpeq | cmpne
  deriving DecidableEq, Repr

inductive ReduceOp where
  | add | mul | max
  deriving DecidableEq, Repr

inductive SpecDType where
  | bool | int32 | uint16 | bf16 | fp16 | fp32 | bfp4 | bfp8 | fp8e4m3 | fp8e5m2
  deriving DecidableEq, Repr

/-- Logical precision / accuracy contract attached to a named tensor expression. -/
structure PrecisionContract where
  storage : Option SpecDType := none
  accumulate : Option SpecDType := none
  fullProduct : Bool := false
  maxAbsErr : Option Rat := none
  maxRelErr : Option Rat := none
  deriving DecidableEq, Repr

inductive Expr where
  | param (slot : Nat) (shape : Shape) (dtype : SpecDType)
  | constInt (v : Int) (shape : Shape)
  | constRat (num : Int) (den : Nat) (shape : Shape)
  | iota (n : Nat) (start step : Int)
  -- Core 5 tinygrad movement ops
  | reshape (src : Expr) (newShape : Shape)
  | permute (src : Expr) (order : List Nat)
  | expand (newDims : Shape) (src : Expr)            -- prepends `newDims` (tinybh Ops.EXPAND)
  | pad (src : Expr) (bounds : List (Nat × Nat))     -- (before_offset, out_size) per axis
  | shrink (src : Expr) (bounds : List (Nat × Nat))  -- (start_offset, out_size) per axis
  -- Indexing / Gather primitive: replaces `axis` of `src` with `idx.shape`
  | index (src : Expr) (axis : Nat) (idx : Expr)
  -- Reduction over leading `numAxes` dimensions (tinybh Ops.REDUCE)
  | reduce (op : ReduceOp) (numAxes : Nat) (src : Expr)
  -- Elementwise ALU & casts
  | unary (op : UnaryOp) (src : Expr)
  | binary (op : BinaryOp) (lhs rhs : Expr)
  | where_ (cond a b : Expr)
  | cast (dtype : SpecDType) (src : Expr)
  -- Clean discrete selection primitive with explicit tie policy
  | topk (k dim : Nat) (largest : Bool) (ties : String) (isIndices : Bool) (src : Expr)
  -- Transparent precision/accuracy contract marker
  | contract (name : String) (req : PrecisionContract) (src : Expr)
  deriving DecidableEq, Repr

/-- Derived shape of any `Expr` (total, mirrors `tinybh.ir.ops.UOp._shape`). -/
def Expr.shape : Expr → Shape
  | .param _ s _ => s
  | .constInt _ s => s
  | .constRat _ _ s => s
  | .iota n _ _ => [n]
  | .reshape _ s => s
  | .permute src order => order.map fun a => src.shape.getD a 0
  | .expand newDims src => newDims ++ src.shape
  | .pad _ bounds => bounds.map Prod.snd
  | .shrink _ bounds => bounds.map Prod.snd
  | .index src axis idxe => src.shape.take axis ++ idxe.shape ++ src.shape.drop (axis + 1)
  | .reduce _ numAxes src => src.shape.drop numAxes
  | .unary _ src => src.shape
  | .binary _ lhs rhs => broadcastShape lhs.shape rhs.shape
  | .where_ c a b => broadcastShape c.shape (broadcastShape a.shape b.shape)
  | .cast _ src => src.shape
  | .topk k dim _ _ _ src => src.shape.take dim ++ [k] ++ src.shape.drop (dim + 1)
  | .contract _ _ src => src.shape

/-- Collect all precision contracts attached anywhere in the expression DAG. -/
def Expr.contracts : Expr → List (String × PrecisionContract)
  | .param _ _ _ | .constInt _ _ | .constRat _ _ _ | .iota _ _ _ => []
  | .reshape s _ | .permute s _ | .expand _ s | .pad s _ | .shrink s _
  | .reduce _ _ s | .unary _ s | .cast _ s | .topk _ _ _ _ _ s => s.contracts
  | .index s _ idxe => s.contracts ++ idxe.contracts
  | .binary _ a b => a.contracts ++ b.contracts
  | .where_ c a b => c.contracts ++ a.contracts ++ b.contracts
  | .contract name req s => (name, req) :: s.contracts

-- ============================================================================
-- 3. Polymorphic Denotational Semantics: `Expr → Env → (Idx → V)`
-- ============================================================================

def foldNat {V : Type} (init : V) (step : V → V → V) : Nat → (Nat → V) → V
  | 0, _ => init
  | n + 1, f => step (foldNat init step n f) (f n)

def foldMax {V : Type} (zero : V) (mx : V → V → V) : Nat → (Nat → V) → V
  | 0, _ => zero
  | 1, f => f 0
  | n + 1, f => mx (foldMax zero mx n f) (f n)

/-- Abstract numeric algebra for evaluating `Expr` over `Int`, `Rat`, or any exact/approximate domain. -/
structure MathOps (V : Type) where
  zero : V
  one : V
  ofInt : Int → V
  ofRat : Int → Nat → V
  toBool : V → Bool
  toNat : V → Nat
  unary : UnaryOp → V → V
  binary : BinaryOp → V → V → V
  reduceAdd : Nat → (Nat → V) → V := foldNat zero (binary .add)
  reduceMul : Nat → (Nat → V) → V := foldNat one (binary .mul)
  reduceMax : Nat → (Nat → V) → V := foldMax zero (binary .max)

def reduceAxes {V : Type} (ops : MathOps V) (op : ReduceOp) : Shape → (Idx → V) → Idx → V
  | [], f, idx => f idx
  | d :: ds, f, idx =>
      let step := fun k => reduceAxes ops op ds (fun rest => f (k :: rest)) idx
      match op with
      | .add => ops.reduceAdd d step
      | .mul => ops.reduceMul d step
      | .max => ops.reduceMax d step

/-- Denotational semantics of a tensor expression as a pure function `Idx → V`. -/
def Expr.eval {V : Type} (ops : MathOps V) (env : Nat → Nat → V) : Expr → Idx → V
  | .param slot s _, idx => env slot (flattenIdx s idx)
  | .constInt v _, _ => ops.ofInt v
  | .constRat num den _, _ => ops.ofRat num den
  | .iota _ start step, idx => ops.ofInt (start + (idx.headD 0 : Int) * step)
  | .reshape src newShape, idx =>
      Expr.eval ops env src (unflattenIdx src.shape (flattenIdx newShape idx))
  | .permute src order, idx =>
      Expr.eval ops env src (invPermuteIdx order src.shape.length idx)
  | .expand newDims src, idx =>
      Expr.eval ops env src (idx.drop newDims.length)
  | .pad src bounds, idx =>
      if inPadBounds src.shape bounds idx then
        Expr.eval ops env src (unpadIdx bounds idx)
      else ops.zero
  | .shrink src bounds, idx =>
      Expr.eval ops env src (shrinkIdx bounds idx)
  | .index src axis idxe, idx =>
      let r := idxe.shape.length
      let pre := idx.take axis
      let mid := (idx.drop axis).take r
      let post := idx.drop (axis + r)
      let j := ops.toNat (Expr.eval ops env idxe mid)
      Expr.eval ops env src (pre ++ j :: post)
  | .reduce op numAxes src, idx =>
      reduceAxes ops op (src.shape.take numAxes) (Expr.eval ops env src) idx
  | .unary op src, idx =>
      ops.unary op (Expr.eval ops env src idx)
  | .binary op lhs rhs, idx =>
      let outS := broadcastShape lhs.shape rhs.shape
      let a := Expr.eval ops env lhs (broadcastIdx lhs.shape outS idx)
      let b := Expr.eval ops env rhs (broadcastIdx rhs.shape outS idx)
      ops.binary op a b
  | .where_ c a b, idx =>
      let abS := broadcastShape a.shape b.shape
      let outS := broadcastShape c.shape abS
      let cv := Expr.eval ops env c (broadcastIdx c.shape outS idx)
      let av := Expr.eval ops env a (broadcastIdx a.shape outS idx)
      let bv := Expr.eval ops env b (broadcastIdx b.shape outS idx)
      if ops.toBool cv then av else bv
  | .cast _ src, idx => Expr.eval ops env src idx
  | .topk _ _ _ _ _ _, _ => ops.zero
  | .contract _ _ src, idx => Expr.eval ops env src idx

-- ============================================================================
-- 4. Concrete Exact Instances: `Int` (exact ring/index proofs) & `Rat` (exact field)
-- ============================================================================

def intOps : MathOps Int where
  zero := 0
  one := 1
  ofInt x := x
  ofRat num den := if den = 0 then 0 else num / den
  toBool x := x != 0
  toNat x := x.toNat
  unary
    | .neg, x => -x
    | .trunc, x => x
    | _, _ => 0
  binary
    | .add, a, b => a + b
    | .mul, a, b => a * b
    | .max, a, b => max a b
    | .sub, a, b => a - b
    | .div, a, b => if b = 0 then 0 else a / b
    | .idiv, a, b => if b = 0 then 0 else a / b
    | .mod, a, b => if b = 0 then 0 else a % b
    | .cmplt, a, b => if a < b then 1 else 0
    | .cmpeq, a, b => if a == b then 1 else 0
    | .cmpne, a, b => if a != b then 1 else 0
  reduceAdd := Blackhole.Semantics.sumInt

def ratOps : MathOps Rat where
  zero := 0
  one := 1
  ofInt x := (x : Rat)
  ofRat num den := if den = 0 then 0 else (num : Rat) / (den : Rat)
  toBool x := x != 0
  toNat x := x.floor.toNat
  unary
    | .neg, x => -x
    | .recip, x => if x = 0 then 0 else 1 / x
    | .trunc, x => if 0 ≤ x then (x.floor : Rat) else -((-x).floor : Rat)
    | _, _ => 0
  binary
    | .add, a, b => a + b
    | .mul, a, b => a * b
    | .max, a, b => if a ≤ b then b else a
    | .sub, a, b => a - b
    | .div, a, b => if b = 0 then 0 else a / b
    | .idiv, a, b => if b = 0 then 0 else ((a / b).floor : Rat)
    | .mod, a, b => if b = 0 then 0 else a - ((a / b).floor : Rat) * b
    | .cmplt, a, b => if a < b then 1 else 0
    | .cmpeq, a, b => if a == b then 1 else 0
    | .cmpne, a, b => if a != b then 1 else 0

abbrev Expr.evalInt (env : Nat → Nat → Int) (e : Expr) (idx : Idx) : Int :=
  Expr.eval intOps env e idx

abbrev Expr.evalRat (env : Nat → Nat → Rat) (e : Expr) (idx : Idx) : Rat :=
  Expr.eval ratOps env e idx

/-- General exact-integer refinement: an implementation matches a Tensor spec on every in-bounds coordinate. -/
def RefinesInt (spec : Expr) (impl : (Nat → Nat → Int) → Idx → Int) : Prop :=
  ∀ env idx, inBounds spec.shape idx → impl env idx = spec.evalInt env idx

/-- General exact-rational refinement. -/
def RefinesRat (spec : Expr) (impl : (Nat → Nat → Rat) → Idx → Rat) : Prop :=
  ∀ env idx, inBounds spec.shape idx → impl env idx = spec.evalRat env idx

-- ============================================================================
-- 5. General Algebraic & Index Simplification Lemmas
-- ============================================================================

@[simp] theorem eval_contract {V : Type} (ops : MathOps V) (env : Nat → Nat → V)
    (name : String) (req : PrecisionContract) (src : Expr) (idx : Idx) :
    Expr.eval ops env (.contract name req src) idx = Expr.eval ops env src idx := rfl

@[simp] theorem eval_cast {V : Type} (ops : MathOps V) (env : Nat → Nat → V)
    (dt : SpecDType) (src : Expr) (idx : Idx) :
    Expr.eval ops env (.cast dt src) idx = Expr.eval ops env src idx := rfl

@[simp] theorem eval_expand {V : Type} (ops : MathOps V) (env : Nat → Nat → V)
    (newDims : Shape) (src : Expr) (idx : Idx) :
    Expr.eval ops env (.expand newDims src) idx = Expr.eval ops env src (idx.drop newDims.length) := rfl

@[simp] theorem eval_shrink {V : Type} (ops : MathOps V) (env : Nat → Nat → V)
    (src : Expr) (bounds : List (Nat × Nat)) (idx : Idx) :
    Expr.eval ops env (.shrink src bounds) idx = Expr.eval ops env src (shrinkIdx bounds idx) := rfl

/-- Tinygrad's `relu(x) = (0 < x).where(x, 0)` equals `max 0 x` over `Int`. -/
theorem where_gt_zero_eq_max (x : Int) :
    (if (if (0 : Int) < x then (1 : Int) else 0) != 0 then x else 0) = max 0 x := by
  by_cases h : 0 < x <;> simp [h] <;> omega

/-- ReLU of ReLU is idempotent over `Int`. -/
theorem max_zero_idempotent (x : Int) : max 0 (max 0 x) = max 0 x := by omega

/-- Nested `reduceAdd` over two axes equals a flat `sumInt` over their product. -/
theorem reduceAdd_two_axes (m n : Nat) (f : Nat → Nat → Int) :
    Blackhole.Semantics.sumInt m (fun i => Blackhole.Semantics.sumInt n (fun j => f i j)) =
    Blackhole.Semantics.sumInt (m * n) (fun k => f (k / n) (k % n)) := by
  cases n with
  | zero =>
      simp only [Nat.mul_zero, Blackhole.Semantics.sumInt]
      induction m with
      | zero => rfl
      | succ m ih => simp [Blackhole.Semantics.sumInt, ih]
  | succ n' =>
      have h := Blackhole.Semantics.nested_sumInt_eq m (n' + 1) (fun k => f (k / (n' + 1)) (k % (n' + 1)))
      rw [← h]
      have hpos : 0 < n' + 1 := Nat.succ_pos n'
      have hcongr : ∀ a (g₁ g₂ : Nat → Int), (∀ i, i < a → g₁ i = g₂ i) →
          Blackhole.Semantics.sumInt a g₁ = Blackhole.Semantics.sumInt a g₂ := by
        intro a g₁ g₂ hfg
        induction a with
        | zero => rfl
        | succ a ih =>
            simp only [Blackhole.Semantics.sumInt]
            rw [ih (fun i hi => hfg i (by omega)), hfg a (by omega)]
      apply hcongr
      intro i _
      apply hcongr
      intro j hj
      have hd : (i * (n' + 1) + j) / (n' + 1) = i := by
        rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hj, Nat.add_zero]
      have hm : (i * (n' + 1) + j) % (n' + 1) = j := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
      rw [hd, hm]

end Blackhole.Spec
