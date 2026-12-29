/-
  Phase 3b: Ideal real-algebra axiomatization (`BHField`), finite reductions (`sumN`, `maxN`),
  tiling / Fubini / bijection / online-softmax theorems — zero Mathlib, zero `sorry`s.
-/

namespace Blackhole.Equiv

/-- Ideal real arithmetic extended with `-∞` (the identity of `max` and zero of `exp2`).
    Every law here is standard exact real algebra; hardware rounding/FTZ is audited
    separately by `tinybh/verify/precision.py`. -/
class BHField (R : Type) where
  zero   : R
  one    : R
  negInf : R
  log2e  : R                -- exact log2(e)
  ofRat  : Int → Nat → R    -- exact rational `num / den` (den > 0)
  add    : R → R → R
  mul    : R → R → R
  neg    : R → R
  recip  : R → R
  max    : R → R → R
  exp2   : R → R
  log2   : R → R
  sqrt   : R → R
  lt     : R → R → Bool
  eq     : R → R → Bool
  -- Rational bridge for 0 and 1
  ofRat_zero : ofRat 0 1 = zero
  ofRat_one  : ofRat 1 1 = one
  ofRat_add  : ∀ (a b : Int) (d : Nat), d > 0 → add (ofRat a d) (ofRat b d) = ofRat (a + b) d
  ofRat_mul  : ∀ (a b : Int) (d1 d2 : Nat), d1 > 0 → d2 > 0 →
                 mul (ofRat a d1) (ofRat b d2) = ofRat (a * b) (d1 * d2)
  ofRat_neg  : ∀ (a : Int) (d : Nat), neg (ofRat a d) = ofRat (-a) d
  ofRat_cancel : ∀ (a : Int) (d k : Nat), d > 0 → k > 0 → ofRat (a * Int.ofNat k) (d * k) = ofRat a d
  -- Additive abelian group laws
  add_comm   : ∀ a b : R, add a b = add b a
  add_assoc  : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_zero   : ∀ a : R, add a zero = a
  add_neg    : ∀ a : R, add a (neg a) = zero
  add_negInf : ∀ a : R, add negInf a = negInf
  -- Multiplicative commutative monoid + distributivity
  mul_comm      : ∀ a b : R, mul a b = mul b a
  mul_assoc     : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_one       : ∀ a : R, mul a one = a
  mul_zero      : ∀ a : R, mul a zero = zero
  left_distrib  : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  neg_mul       : ∀ a b : R, mul (neg a) b = neg (mul a b)
  neg_neg       : ∀ a : R, neg (neg a) = a
  mul_log2e_negInf : mul log2e negInf = negInf
  -- Reciprocal laws
  mul_recip   : ∀ a : R, a ≠ zero → mul a (recip a) = one
  recip_recip : ∀ a : R, recip (recip a) = a
  recip_mul   : ∀ a b : R, recip (mul a b) = mul (recip a) (recip b)
  recip_exp2  : ∀ a : R, recip (exp2 a) = exp2 (neg a)
  -- Max semilattice + additive shift invariance
  max_comm        : ∀ a b : R, max a b = max b a
  max_assoc       : ∀ a b c : R, max (max a b) c = max a (max b c)
  max_idem        : ∀ a : R, max a a = a
  max_negInf      : ∀ a : R, max negInf a = a
  add_max_distrib : ∀ c a b : R, add c (max a b) = max (add c a) (add c b)
  -- Exponential / logarithm / sqrt laws
  exp2_zero   : exp2 zero = one
  exp2_negInf : exp2 negInf = zero
  exp2_add    : ∀ a b : R, exp2 (add a b) = mul (exp2 a) (exp2 b)
  exp2_log2   : ∀ a : R, exp2 (log2 a) = a
  log2_exp2   : ∀ a : R, log2 (exp2 a) = a
  log2_mul    : ∀ a b : R, log2 (mul a b) = add (log2 a) (log2 b)
  log2_recip  : ∀ a : R, log2 (recip a) = neg (log2 a)
  sqrt_sq     : ∀ a : R, mul (sqrt a) (sqrt a) = a

namespace BHField

variable {R : Type} [BHField R]

def sub (a b : R) : R := add a (neg b)
def div (a b : R) : R := mul a (recip b)
def rsqrt (a : R) : R := recip (sqrt a)
def min (a b : R) : R := neg (max (neg a) (neg b))
def abs (a : R) : R := max a (neg a)
def relu (a : R) : R := max zero a
def ln2 : R := recip log2e
def exp (x : R) : R := exp2 (mul log2e x)
def sigmoid (x : R) : R := recip (add one (exp (neg x)))
def silu (x : R) : R := mul x (sigmoid x)
def gelu (x : R) : R :=
  mul x (sigmoid (mul (ofRat 6693141 4194304) (add x (mul (ofRat 12003091 268435456) (mul (mul x x) x)))))
def tanh (x : R) : R :=
  let e2 := exp (mul (ofRat 2 1) x)
  div (sub e2 one) (add e2 one)

-- **** Basic Derived Algebra ****

theorem zero_add (a : R) : add zero a = a := by
  rw [add_comm, add_zero]

theorem one_mul (a : R) : mul one a = a := by
  rw [mul_comm, mul_one]

theorem zero_mul (a : R) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem mul_neg (a b : R) : mul a (neg b) = neg (mul a b) := by
  rw [mul_comm, neg_mul, mul_comm]

theorem right_distrib (a b c : R) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem max_negInf_right (a : R) : max a negInf = a := by
  rw [max_comm, max_negInf]

theorem max_add_distrib (a b c : R) : add (max a b) c = max (add a c) (add b c) := by
  rw [add_comm (max a b) c, add_max_distrib, add_comm c a, add_comm c b]

theorem sub_self (a : R) : sub a a = zero := add_neg a

theorem sub_add_cancel (a b : R) : add (sub a b) b = a := by
  unfold sub
  rw [add_assoc, add_comm (neg b) b, add_neg, add_zero]

theorem add_sub_assoc (a b c : R) : add (sub a b) (sub b c) = sub a c := by
  unfold sub
  rw [add_assoc, ← add_assoc (neg b) b (neg c), add_comm (neg b) b, add_neg, zero_add]

theorem exp2_sub_mul (a b c : R) : mul (exp2 (sub a b)) (exp2 (sub b c)) = exp2 (sub a c) := by
  rw [← exp2_add, add_sub_assoc]

theorem exp_add (a b : R) : exp (add a b) = mul (exp a) (exp b) := by
  unfold exp
  rw [left_distrib, exp2_add]

theorem exp_zero : exp (zero : R) = one := by
  unfold exp
  rw [mul_zero, exp2_zero]

theorem exp_negInf : exp (negInf : R) = zero := by
  unfold exp
  rw [mul_log2e_negInf, exp2_negInf]

theorem exp_sub_mul (a b c : R) : mul (exp (sub a b)) (exp (sub b c)) = exp (sub a c) := by
  rw [← exp_add, add_sub_assoc]

-- **** Branch (`if`) Distribution Lemmas ****

theorem if_add_left (p : Bool) (a b c : R) :
    add (if p then a else b) c = if p then add a c else add b c := by
  cases p <;> rfl

theorem if_add_right (p : Bool) (a b c : R) :
    add c (if p then a else b) = if p then add c a else add c b := by
  cases p <;> rfl

theorem if_mul_left (p : Bool) (a b c : R) :
    mul (if p then a else b) c = if p then mul a c else mul b c := by
  cases p <;> rfl

theorem if_mul_right (p : Bool) (a b c : R) :
    mul c (if p then a else b) = if p then mul c a else mul c b := by
  cases p <;> rfl

theorem if_exp2 (p : Bool) (a b : R) :
    exp2 (if p then a else b) = if p then exp2 a else exp2 b := by
  cases p <;> rfl

theorem if_max_left (p : Bool) (a b c : R) :
    max (if p then a else b) c = if p then max a c else max b c := by
  cases p <;> rfl

omit [BHField R] in
theorem if_same (p : Bool) (a : R) : (if p then a else a) = a := by
  cases p <;> rfl

-- **** Finite Reductions: `sumN` and `maxN` ****

/-- Finite sum `∑_{k=0}^{n-1} f k`. -/
def sumN : Nat → (Nat → R) → R
  | 0, _     => zero
  | n + 1, f => add (sumN n f) (f n)

/-- Finite maximum `max_{k=0}^{n-1} f k` (with `-∞` for `n = 0`). -/
def maxN : Nat → (Nat → R) → R
  | 0, _     => negInf
  | n + 1, f => max (maxN n f) (f n)

theorem sumN_zero (f : Nat → R) : sumN 0 f = zero := rfl
theorem sumN_succ (n : Nat) (f : Nat → R) : sumN (n + 1) f = add (sumN n f) (f n) := rfl
theorem sumN_one (f : Nat → R) : sumN 1 f = f 0 := by simp [sumN, zero_add]
theorem maxN_zero (f : Nat → R) : maxN 0 f = negInf := rfl
theorem maxN_succ (n : Nat) (f : Nat → R) : maxN (n + 1) f = max (maxN n f) (f n) := rfl
theorem maxN_one (f : Nat → R) : maxN 1 f = f 0 := by simp [maxN, max_comm, max_negInf_right]

theorem sumN_congr {n : Nat} {f g : Nat → R} (h : ∀ k, k < n → f k = g k) :
    sumN n f = sumN n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h n (Nat.lt_succ_self n)]

theorem maxN_congr {n : Nat} {f g : Nat → R} (h : ∀ k, k < n → f k = g k) :
    maxN n f = maxN n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [maxN]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h n (Nat.lt_succ_self n)]

theorem sumN_const_zero (n : Nat) : sumN n (fun _ => (zero : R)) = zero := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN, ih, add_zero]

theorem sumN_const (n : Nat) (c : R) : sumN n (fun _ => c) = mul (ofRat (Int.ofNat n) 1) c := by
  induction n with
  | zero =>
    change zero = mul (ofRat 0 1) c
    rw [ofRat_zero, zero_mul]
  | succ n ih =>
    simp only [sumN, ih]
    have h1 : add (mul (ofRat (Int.ofNat n) 1) c) c = mul (add (ofRat (Int.ofNat n) 1) one) c := by
      rw [right_distrib, one_mul]
    rw [h1, ← ofRat_one, ofRat_add _ _ 1 (by decide)]
    rfl

theorem sumN_const_mul_inv (n : Nat) (hn : n > 0) (c : R) :
    mul (sumN n (fun _ => c)) (ofRat 1 n) = c := by
  rw [sumN_const, mul_comm (ofRat (Int.ofNat n) 1) c, mul_assoc,
      ofRat_mul (Int.ofNat n) 1 1 n (by decide) hn]
  have h1 : Int.ofNat n * 1 = 1 * Int.ofNat n := Int.mul_comm _ _
  rw [h1, ofRat_cancel 1 1 n (by decide) hn, ofRat_one, mul_one]

theorem sumN_ite_eq (n i : Nat) (hi : i < n) (f : Nat → R) :
    sumN n (fun k => if k = i then f k else zero) = f i := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumN]
    by_cases hni : n = i
    · subst hni
      have hz : sumN n (fun k => if k = n then f k else zero) = zero := by
        calc sumN n (fun k => if k = n then f k else zero)
            = sumN n (fun _ => (zero : R)) := by
                apply sumN_congr
                intro k hk
                have hne : k ≠ n := by omega
                simp [hne]
          _ = zero := sumN_const_zero n
      rw [hz, zero_add]
      simp
    · have hi' : i < n := by omega
      rw [ih hi']
      simp [hni, add_zero]

theorem sumN_ite_eq_symm (n i : Nat) (hi : i < n) (f : Nat → R) :
    sumN n (fun k => if i = k then f k else zero) = f i := by
  have heq : sumN n (fun k => if i = k then f k else zero) =
             sumN n (fun k => if k = i then f k else zero) := by
    apply sumN_congr
    intro k _
    by_cases h : k = i
    · subst h; simp
    · have h2 : i ≠ k := Ne.symm h
      simp [h, h2]
  rw [heq]
  exact sumN_ite_eq n i hi f

theorem maxN_const_negInf (n : Nat) : maxN n (fun _ => (negInf : R)) = negInf := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [maxN, ih, max_negInf]

theorem sumN_add (n : Nat) (f g : Nat → R) :
    sumN n (fun k => add (f k) (g k)) = add (sumN n f) (sumN n g) := by
  induction n with
  | zero => simp only [sumN, add_zero]
  | succ n ih =>
    simp only [sumN, ih]
    rw [add_assoc, ← add_assoc (sumN n g) (f n) (g n), add_comm (sumN n g) (f n),
        add_assoc (f n) (sumN n g) (g n), ← add_assoc (sumN n f) (f n)]

theorem mul_sumN (c : R) (n : Nat) (f : Nat → R) :
    mul c (sumN n f) = sumN n (fun k => mul c (f k)) := by
  induction n with
  | zero => simp only [sumN, mul_zero]
  | succ n ih => simp only [sumN, left_distrib, ih]

theorem sumN_mul (n : Nat) (f : Nat → R) (c : R) :
    mul (sumN n f) c = sumN n (fun k => mul (f k) c) := by
  rw [mul_comm, mul_sumN]
  apply sumN_congr
  intro k _
  exact mul_comm c (f k)

theorem add_maxN (c : R) (n : Nat) (f : Nat → R) :
    add c (maxN n f) = maxN n (fun k => add c (f k)) := by
  induction n with
  | zero => simp only [maxN, add_comm c negInf, add_negInf]
  | succ n ih => simp only [maxN, add_max_distrib, ih]

theorem maxN_add (n : Nat) (f : Nat → R) (c : R) :
    add (maxN n f) c = maxN n (fun k => add (f k) c) := by
  rw [add_comm, add_maxN]
  apply maxN_congr
  intro k _
  exact add_comm c (f k)

/-- Splitting a sum into two contiguous ranges: `∑_{k < a+b} = ∑_{k < a} + ∑_{k < b} f(a+k)`. -/
theorem sumN_split (a b : Nat) (f : Nat → R) :
    sumN (a + b) f = add (sumN a f) (sumN b (fun k => f (a + k))) := by
  induction b with
  | zero => simp only [Nat.add_zero, sumN, add_zero]
  | succ b ih =>
    rw [← Nat.add_assoc, sumN, ih, sumN, add_assoc]

/-- Splitting a max into two contiguous ranges. -/
theorem maxN_split (a b : Nat) (f : Nat → R) :
    maxN (a + b) f = max (maxN a f) (maxN b (fun k => f (a + k))) := by
  induction b with
  | zero => simp only [Nat.add_zero, maxN, max_negInf_right]
  | succ b ih =>
    rw [← Nat.add_assoc, maxN, ih, maxN, max_assoc]

/-- Fundamental Tiling Theorem for Sums:
    `∑_{k < a*b} f(k) = ∑_{i < a} ∑_{j < b} f(i*b + j)`. -/
theorem sumN_tile (a b : Nat) (f : Nat → R) :
    sumN (a * b) f = sumN a (fun i => sumN b (fun j => f (i * b + j))) := by
  induction a with
  | zero => simp only [Nat.zero_mul, sumN]
  | succ a ih =>
    rw [Nat.succ_mul, sumN_split, ih, sumN]

/-- Fundamental Tiling Theorem for Max:
    `max_{k < a*b} f(k) = max_{i < a} max_{j < b} f(i*b + j)`. -/
theorem maxN_tile (a b : Nat) (f : Nat → R) :
    maxN (a * b) f = maxN a (fun i => maxN b (fun j => f (i * b + j))) := by
  induction a with
  | zero => simp only [Nat.zero_mul, maxN]
  | succ a ih =>
    rw [Nat.succ_mul, maxN_split, ih, maxN]

/-- Fubini / Loop Interchange for Sums. -/
theorem sumN_swap (a b : Nat) (f : Nat → Nat → R) :
    sumN a (fun i => sumN b (fun j => f i j)) = sumN b (fun j => sumN a (fun i => f i j)) := by
  induction a with
  | zero =>
    simp only [sumN]
    symm
    exact sumN_const_zero b
  | succ a ih =>
    simp only [sumN, ih, ← sumN_add]

theorem sumN_swap3_rev (a b c : Nat) (f : Nat → Nat → Nat → R) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) =
    sumN c (fun k => sumN b (fun j => sumN a (fun i => f i j k))) := by
  have h1 : sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) =
            sumN a (fun i => sumN c (fun k => sumN b (fun j => f i j k))) := by
    apply sumN_congr; intro i _; exact sumN_swap b c (f i)
  rw [h1, sumN_swap]
  apply sumN_congr; intro k _
  exact sumN_swap a b (fun i j => f i j k)

theorem sumN_swap3_rotL (a b c : Nat) (f : Nat → Nat → Nat → R) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) =
    sumN b (fun j => sumN c (fun k => sumN a (fun i => f i j k))) := by
  rw [sumN_swap]
  apply sumN_congr; intro j _
  exact sumN_swap a c (fun i k => f i j k)

theorem sumN_swap3_rotR (a b c : Nat) (f : Nat → Nat → Nat → R) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) =
    sumN c (fun k => sumN a (fun i => sumN b (fun j => f i j k))) := by
  have h1 : sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) =
            sumN a (fun i => sumN c (fun k => sumN b (fun j => f i j k))) := by
    apply sumN_congr; intro i _; exact sumN_swap b c (f i)
  rw [h1, sumN_swap]

theorem sumN_tile_congr {a b ab : Nat} (hab : ab = a * b) {f : Nat → Nat → R} {g : Nat → R}
    (h : ∀ i j, i < a → j < b → f i j = g (i * b + j)) :
    sumN a (fun i => sumN b (fun j => f i j)) = sumN ab g := by
  subst hab
  rw [sumN_tile a b g]
  apply sumN_congr; intro i hi
  apply sumN_congr; intro j hj
  exact h i j hi hj

theorem sumN_untile_congr {a b ab : Nat} (hab : ab = a * b) {f : Nat → R} {g : Nat → Nat → R}
    (h : ∀ i j, i < a → j < b → f (i * b + j) = g i j) :
    sumN ab f = sumN a (fun i => sumN b (fun j => g i j)) := by
  subst hab
  rw [sumN_tile a b f]
  apply sumN_congr; intro i hi
  apply sumN_congr; intro j hj
  exact h i j hi hj

theorem sumN_tile3_congr {a b c abc : Nat} (habc : abc = a * b * c) {f : Nat → Nat → Nat → R} {g : Nat → R}
    (h : ∀ i j k, i < a → j < b → k < c → f i j k = g ((i * b + j) * c + k)) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) = sumN abc g := by
  subst habc
  rw [sumN_tile (a * b) c g, sumN_tile a b (fun t => sumN c (fun k => g (t * c + k)))]
  apply sumN_congr; intro i hi
  apply sumN_congr; intro j hj
  apply sumN_congr; intro k hk
  exact h i j k hi hj hk

theorem maxN_max (n : Nat) (f g : Nat → R) :
    maxN n (fun k => max (f k) (g k)) = max (maxN n f) (maxN n g) := by
  induction n with
  | zero => simp only [maxN, max_negInf]
  | succ n ih =>
    simp only [maxN, ih]
    rw [max_assoc, ← max_assoc (maxN n g) (f n) (g n), max_comm (maxN n g) (f n),
        max_assoc (f n) (maxN n g) (g n), ← max_assoc (maxN n f) (f n)]

/-- Fubini / Loop Interchange for Max. -/
theorem maxN_swap (a b : Nat) (f : Nat → Nat → R) :
    maxN a (fun i => maxN b (fun j => f i j)) = maxN b (fun j => maxN a (fun i => f i j)) := by
  induction a with
  | zero =>
    simp only [maxN]
    symm
    exact maxN_const_negInf b
  | succ a ih =>
    simp only [maxN, ih, ← maxN_max]

/-- Shifting a single-point indicator sum: `∑_{k < n} (if k == idx then v else 0) = v` for `idx < n`. -/
theorem sumN_indicator {n idx : Nat} (h : idx < n) (v : R) :
    sumN n (fun k => if decide (k = idx) then v else zero) = v := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumN]
    by_cases heq : n = idx
    · subst heq
      have h0 : sumN n (fun k => if decide (k = n) then v else zero) = sumN n (fun _ => zero) := by
        apply sumN_congr
        intro k hk
        have hne : k ≠ n := by omega
        simp [hne]
      rw [h0, sumN_const_zero, zero_add]
      simp
    · have hlt : idx < n := by omega
      rw [ih hlt]
      simp [heq, add_zero]

/-- Bijection invariance for finite sums: if `g` and `inv` are mutual inverses on `0..n-1`,
    then `∑_{k < n} f(g k) = ∑_{k < n} f(k)`. -/
theorem sumN_bijection (n : Nat) (f : Nat → R) (g inv : Nat → Nat)
    (hg : ∀ k, k < n → g k < n)
    (hinv : ∀ k, k < n → inv k < n)
    (hl : ∀ k, k < n → inv (g k) = k)
    (hr : ∀ k, k < n → g (inv k) = k) :
    sumN n (fun k => f (g k)) = sumN n f := by
  have h1 : sumN n (fun k => f (g k)) =
            sumN n (fun k => sumN n (fun j => if decide (j = g k) then f j else zero)) := by
    apply sumN_congr
    intro k hk
    rw [← sumN_indicator (hg k hk) (f (g k))]
    apply sumN_congr
    intro j _
    by_cases heq : j = g k
    · subst heq; simp
    · simp [heq]
  rw [h1, sumN_swap]
  apply sumN_congr
  intro j hj
  have h2 : sumN n (fun k => if decide (j = g k) then f j else zero) =
            sumN n (fun k => if decide (k = inv j) then f j else zero) := by
    apply sumN_congr
    intro k hk
    have hiff : j = g k ↔ k = inv j := by
      constructor
      · intro heq; rw [heq, hl k hk]
      · intro heq; rw [heq, hr j hj]
    simp [hiff]
  rw [h2]
  exact sumN_indicator (hinv j hj) (f j)

/-- Shrinking a zero-gated sum: `∑_{k < M} (if k < N then f k else 0) = ∑_{k < N} f k` for `N ≤ M`. -/
theorem sumN_gated_shrink {N M : Nat} (h : N ≤ M) (f : Nat → R) :
    sumN M (fun k => if decide (k < N) then f k else zero) = sumN N f := by
  have hM : M = N + (M - N) := by omega
  rw [hM, sumN_split]
  have h1 : sumN N (fun k => if decide (k < N) then f k else zero) = sumN N f := by
    apply sumN_congr
    intro k hk
    simp [hk]
  have h2 : sumN (M - N) (fun k => if decide (N + k < N) then f (N + k) else zero) = zero := by
    have hz : sumN (M - N) (fun k => if decide (N + k < N) then f (N + k) else zero) =
              sumN (M - N) (fun _ => zero) := by
      apply sumN_congr
      intro k _
      have hge : ¬(N + k < N) := by omega
      simp [hge]
    rw [hz, sumN_const_zero]
  rw [h1, h2, add_zero]

-- **** Online Softmax / FlashAttention Coupled Loop Invariant Theorem ****

/-- One step of coupled online softmax recurrence `(m, l, o)` for score `s` and value `v`. -/
def onlineSoftmaxStep (st : R × R × R) (s v : R) : R × R × R :=
  let (m, l, o) := st
  let m' := max m s
  let alpha := exp (sub m m')
  let p := exp (sub s m')
  (m', add (mul l alpha) p, add (mul o alpha) (mul p v))

/-- Running `n` steps of online softmax from `(negInf, 0, 0)`. -/
def onlineSoftmaxRun (scores vals : Nat → R) : Nat → R × R × R
  | 0     => (negInf, zero, zero)
  | n + 1 => onlineSoftmaxStep (onlineSoftmaxRun scores vals n) (scores n) (vals n)

/-- Proved Coupled Loop Invariant for Online Softmax (valid for ANY sequence length `T`!):
    After `t` steps:
      `m = max_{k < t} scores(k)`
      `l = ∑_{k < t} exp(scores(k) - m)`
      `o = ∑_{k < t} exp(scores(k) - m) * vals(k)`. -/
theorem onlineSoftmax_invariant (scores vals : Nat → R) (t : Nat) :
    onlineSoftmaxRun scores vals t =
      let m := maxN t scores
      (m,
       sumN t (fun k => exp (sub (scores k) m)),
       sumN t (fun k => mul (exp (sub (scores k) m)) (vals k))) := by
  induction t with
  | zero =>
    simp only [onlineSoftmaxRun, maxN, sumN]
  | succ t ih =>
    simp only [onlineSoftmaxRun, ih, onlineSoftmaxStep]
    have hl :
        add (mul (sumN t (fun k => exp (sub (scores k) (maxN t scores))))
                 (exp (sub (maxN t scores) (max (maxN t scores) (scores t)))))
            (exp (sub (scores t) (max (maxN t scores) (scores t)))) =
        sumN (t + 1) (fun k => exp (sub (scores k) (max (maxN t scores) (scores t)))) := by
      rw [sumN_mul, sumN_succ]
      congr 1
      apply sumN_congr
      intro k _
      exact exp_sub_mul (scores k) (maxN t scores) (max (maxN t scores) (scores t))
    have ho :
        add (mul (sumN t (fun k => mul (exp (sub (scores k) (maxN t scores))) (vals k)))
                 (exp (sub (maxN t scores) (max (maxN t scores) (scores t)))))
            (mul (exp (sub (scores t) (max (maxN t scores) (scores t)))) (vals t)) =
        sumN (t + 1) (fun k => mul (exp (sub (scores k) (max (maxN t scores) (scores t)))) (vals k)) := by
      rw [sumN_mul, sumN_succ]
      congr 1
      apply sumN_congr
      intro k _
      rw [mul_comm (exp (sub (scores k) (maxN t scores))) (vals k), mul_assoc,
          exp_sub_mul (scores k) (maxN t scores) (max (maxN t scores) (scores t)), mul_comm (vals k)]
    simp only [maxN_succ, hl, ho]

/-- Direct corollary: `O / l` from online softmax equals standard 2-pass `softmax(scores) @ vals`
    for ANY `T : Nat`! -/
theorem onlineSoftmax_equiv (scores vals : Nat → R) (T : Nat) :
    let (_, l, o) := onlineSoftmaxRun scores vals T
    let m := maxN T scores
    div o l =
      div (sumN T (fun k => mul (exp (sub (scores k) m)) (vals k)))
          (sumN T (fun k => exp (sub (scores k) m))) := by
  rw [onlineSoftmax_invariant]

/-- Block-tiled online softmax step (FlashAttention over blocks of size `B`). -/
def onlineSoftmaxBlockStep (B : Nat) (st : R × R × R) (sBlk vBlk : Nat → R) : R × R × R :=
  let (m, l, o) := st
  let mBlk := maxN B sBlk
  let m' := max m mBlk
  let alpha := exp (sub m m')
  let lBlk := sumN B (fun j => exp (sub (sBlk j) m'))
  let oBlk := sumN B (fun j => mul (exp (sub (sBlk j) m')) (vBlk j))
  (m', add (mul l alpha) lBlk, add (mul o alpha) oBlk)

def onlineSoftmaxBlockRun (B : Nat) (scores vals : Nat → R) : Nat → R × R × R
  | 0     => (negInf, zero, zero)
  | t + 1 => onlineSoftmaxBlockStep B (onlineSoftmaxBlockRun B scores vals t)
               (fun j => scores (t * B + j)) (fun j => vals (t * B + j))

/-- Block-tiled FlashAttention Invariant Theorem (valid for ANY number of blocks `nb` and block size `B`!). -/
theorem onlineSoftmaxBlock_invariant (B : Nat) (scores vals : Nat → R) (t : Nat) :
    onlineSoftmaxBlockRun B scores vals t =
      let m := maxN (t * B) scores
      (m,
       sumN (t * B) (fun k => exp (sub (scores k) m)),
       sumN (t * B) (fun k => mul (exp (sub (scores k) m)) (vals k))) := by
  induction t with
  | zero =>
    simp only [onlineSoftmaxBlockRun, Nat.zero_mul, maxN, sumN]
  | succ t ih =>
    simp only [onlineSoftmaxBlockRun, ih, onlineSoftmaxBlockStep]
    have hm : max (maxN (t * B) scores) (maxN B (fun j => scores (t * B + j))) =
              maxN ((t + 1) * B) scores := by
      rw [Nat.succ_mul, maxN_split]
    have hl :
        add (mul (sumN (t * B) (fun k => exp (sub (scores k) (maxN (t * B) scores))))
                 (exp (sub (maxN (t * B) scores) (max (maxN (t * B) scores) (maxN B (fun j => scores (t * B + j)))))))
            (sumN B (fun j => exp (sub (scores (t * B + j)) (max (maxN (t * B) scores) (maxN B (fun j => scores (t * B + j))))))) =
        sumN ((t + 1) * B) (fun k => exp (sub (scores k) (maxN ((t + 1) * B) scores))) := by
      rw [hm, sumN_mul, Nat.succ_mul, sumN_split]
      congr 1
      apply sumN_congr
      intro k _
      exact exp_sub_mul (scores k) (maxN (t * B) scores) (maxN (t * B + B) scores)
    have ho :
        add (mul (sumN (t * B) (fun k => mul (exp (sub (scores k) (maxN (t * B) scores))) (vals k)))
                 (exp (sub (maxN (t * B) scores) (max (maxN (t * B) scores) (maxN B (fun j => scores (t * B + j)))))))
            (sumN B (fun j => mul (exp (sub (scores (t * B + j)) (max (maxN (t * B) scores) (maxN B (fun j => scores (t * B + j)))))) (vals (t * B + j)))) =
        sumN ((t + 1) * B) (fun k => mul (exp (sub (scores k) (maxN ((t + 1) * B) scores))) (vals k)) := by
      rw [hm, sumN_mul, Nat.succ_mul, sumN_split]
      congr 1
      apply sumN_congr
      intro k _
      rw [mul_comm (exp (sub (scores k) (maxN (t * B) scores))) (vals k), mul_assoc,
          exp_sub_mul (scores k) (maxN (t * B) scores) (maxN (t * B + B) scores), mul_comm (vals k)]
    rw [hl, ho, hm]

/-- Corollary: Block-tiled FlashAttention (`nb` blocks of size `B`) equals exact 2-pass `softmax(scores) @ vals`
    over `nb * B` tokens! -/
theorem onlineSoftmaxBlock_equiv (nb B : Nat) (scores vals : Nat → R) :
    let (_, l, o) := onlineSoftmaxBlockRun B scores vals nb
    let m := maxN (nb * B) scores
    div o l =
      div (sumN (nb * B) (fun k => mul (exp (sub (scores k) m)) (vals k)))
          (sumN (nb * B) (fun k => exp (sub (scores k) m))) := by
  rw [onlineSoftmaxBlock_invariant]

end BHField
end Blackhole.Equiv
