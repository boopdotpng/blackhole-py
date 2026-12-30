/-
  Ideal real-algebra axiomatization (`BHField`), finite reductions (`sumN`, `maxN`),
  tiling / Fubini / online-softmax theorems — zero Mathlib, zero `sorry`s.
-/

namespace Blackhole.Equiv

class BHField (R : Type) where
  zero   : R
  one    : R
  negInf : R
  log2e  : R
  ofRat  : Int → Nat → R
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
  ofRat_zero   : ofRat 0 1 = zero
  ofRat_one    : ofRat 1 1 = one
  ofRat_add    : ∀ (a b : Int) (d : Nat), d > 0 → add (ofRat a d) (ofRat b d) = ofRat (a + b) d
  ofRat_mul    : ∀ (a b : Int) (d1 d2 : Nat), d1 > 0 → d2 > 0 → mul (ofRat a d1) (ofRat b d2) = ofRat (a * b) (d1 * d2)
  ofRat_neg    : ∀ (a : Int) (d : Nat), neg (ofRat a d) = ofRat (-a) d
  ofRat_cancel : ∀ (a : Int) (d k : Nat), d > 0 → k > 0 → ofRat (a * Int.ofNat k) (d * k) = ofRat a d
  add_comm     : ∀ a b : R, add a b = add b a
  add_assoc    : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_zero     : ∀ a : R, add a zero = a
  add_neg      : ∀ a : R, add a (neg a) = zero
  add_negInf   : ∀ a : R, add negInf a = negInf
  mul_comm     : ∀ a b : R, mul a b = mul b a
  mul_assoc    : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_one      : ∀ a : R, mul a one = a
  mul_zero     : ∀ a : R, mul a zero = zero
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  neg_mul      : ∀ a b : R, mul (neg a) b = neg (mul a b)
  neg_neg      : ∀ a : R, neg (neg a) = a
  mul_log2e_negInf : mul log2e negInf = negInf
  mul_recip    : ∀ a : R, a ≠ zero → mul a (recip a) = one
  recip_recip  : ∀ a : R, recip (recip a) = a
  recip_mul    : ∀ a b : R, recip (mul a b) = mul (recip a) (recip b)
  recip_exp2   : ∀ a : R, recip (exp2 a) = exp2 (neg a)
  max_comm        : ∀ a b : R, max a b = max b a
  max_assoc       : ∀ a b c : R, max (max a b) c = max a (max b c)
  max_idem        : ∀ a : R, max a a = a
  max_negInf      : ∀ a : R, max negInf a = a
  add_max_distrib : ∀ c a b : R, add c (max a b) = max (add c a) (add c b)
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
def tanh (x : R) : R := let e2 := exp (mul (ofRat 2 1) x); div (sub e2 one) (add e2 one)

-- **** Derived Algebra ****

theorem zero_add (a : R) : add zero a = a := by rw [add_comm, add_zero]
theorem one_mul (a : R) : mul one a = a := by rw [mul_comm, mul_one]
theorem zero_mul (a : R) : mul zero a = zero := by rw [mul_comm, mul_zero]
theorem mul_neg (a b : R) : mul a (neg b) = neg (mul a b) := by rw [mul_comm, neg_mul, mul_comm]
theorem right_distrib (a b c : R) : mul (add a b) c = add (mul a c) (mul b c) := by rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]
theorem max_negInf_right (a : R) : max a negInf = a := by rw [max_comm, max_negInf]
theorem add_sub_assoc (a b c : R) : add (sub a b) (sub b c) = sub a c := by
  unfold sub; rw [add_assoc, ← add_assoc (neg b) b (neg c), add_comm (neg b) b, add_neg, zero_add]
theorem exp_add (a b : R) : exp (add a b) = mul (exp a) (exp b) := by unfold exp; rw [left_distrib, exp2_add]
theorem exp_sub_mul (a b c : R) : mul (exp (sub a b)) (exp (sub b c)) = exp (sub a c) := by rw [← exp_add, add_sub_assoc]
omit [BHField R] in theorem if_same (p : Bool) (a : R) : (if p then a else a) = a := by cases p <;> rfl

-- **** Finite Reductions: `sumN` and `maxN` ****

def sumN : Nat → (Nat → R) → R
  | 0, _     => zero
  | n + 1, f => add (sumN n f) (f n)

def maxN : Nat → (Nat → R) → R
  | 0, _     => negInf
  | n + 1, f => max (maxN n f) (f n)

theorem sumN_succ (n : Nat) (f : Nat → R) : sumN (n + 1) f = add (sumN n f) (f n) := rfl
theorem sumN_one (f : Nat → R) : sumN 1 f = f 0 := by simp [sumN, zero_add]
theorem maxN_succ (n : Nat) (f : Nat → R) : maxN (n + 1) f = max (maxN n f) (f n) := rfl
theorem maxN_one (f : Nat → R) : maxN 1 f = f 0 := by simp [maxN, max_comm, max_negInf_right]

theorem sumN_congr {n : Nat} {f g : Nat → R} (h : ∀ k, k < n → f k = g k) : sumN n f = sumN n g := by
  induction n with | zero => rfl | succ n ih => simp only [sumN]; rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h n (Nat.lt_succ_self n)]

theorem maxN_congr {n : Nat} {f g : Nat → R} (h : ∀ k, k < n → f k = g k) : maxN n f = maxN n g := by
  induction n with | zero => rfl | succ n ih => simp only [maxN]; rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h n (Nat.lt_succ_self n)]

theorem sumN_const_zero (n : Nat) : sumN n (fun _ => (zero : R)) = zero := by
  induction n with | zero => rfl | succ n ih => simp only [sumN, ih, add_zero]

theorem maxN_const_negInf (n : Nat) : maxN n (fun _ => (negInf : R)) = negInf := by
  induction n with | zero => rfl | succ n ih => simp only [maxN, ih, max_negInf]

theorem sumN_const (n : Nat) (c : R) : sumN n (fun _ => c) = mul (ofRat (Int.ofNat n) 1) c := by
  induction n with
  | zero => change zero = mul (ofRat 0 1) c; rw [ofRat_zero, zero_mul]
  | succ n ih =>
    simp only [sumN, ih]
    have h1 : add (mul (ofRat (Int.ofNat n) 1) c) c = mul (add (ofRat (Int.ofNat n) 1) one) c := by rw [right_distrib, one_mul]
    rw [h1, ← ofRat_one, ofRat_add _ _ 1 (by decide)]; rfl

theorem sumN_const_mul_inv (n : Nat) (hn : n > 0) (c : R) : mul (sumN n (fun _ => c)) (ofRat 1 n) = c := by
  rw [sumN_const, mul_comm (ofRat (Int.ofNat n) 1) c, mul_assoc, ofRat_mul (Int.ofNat n) 1 1 n (by decide) hn,
      Int.mul_comm (Int.ofNat n) 1, ofRat_cancel 1 1 n (by decide) hn, ofRat_one, mul_one]

theorem sumN_ite_eq (n i : Nat) (hi : i < n) (f : Nat → R) :
    sumN n (fun k => if k = i then f k else zero) = f i := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumN]
    by_cases hni : n = i
    · subst hni
      have hz : sumN n (fun k => if k = n then f k else zero) = zero :=
        (sumN_congr fun k hk => by have hne : k ≠ n := (by omega); simp [hne]).trans (sumN_const_zero n)
      rw [hz, zero_add]; simp
    · rw [ih (by omega)]; simp [hni, add_zero]

theorem sumN_ite_eq_symm (n i : Nat) (hi : i < n) (f : Nat → R) :
    sumN n (fun k => if i = k then f k else zero) = f i := by
  have heq : sumN n (fun k => if i = k then f k else zero) = sumN n (fun k => if k = i then f k else zero) :=
    sumN_congr fun k _ => by
      by_cases h : k = i
      · subst h; simp
      · have h2 : i ≠ k := Ne.symm h; simp [h, h2]
  rw [heq]; exact sumN_ite_eq n i hi f

theorem sumN_add (n : Nat) (f g : Nat → R) : sumN n (fun k => add (f k) (g k)) = add (sumN n f) (sumN n g) := by
  induction n with
  | zero => simp only [sumN, add_zero]
  | succ n ih => simp only [sumN, ih]; rw [add_assoc, ← add_assoc (sumN n g) (f n) (g n), add_comm (sumN n g) (f n), add_assoc (f n) (sumN n g) (g n), ← add_assoc (sumN n f) (f n)]

theorem mul_sumN (c : R) (n : Nat) (f : Nat → R) : mul c (sumN n f) = sumN n (fun k => mul c (f k)) := by
  induction n with | zero => simp only [sumN, mul_zero] | succ n ih => simp only [sumN, left_distrib, ih]

theorem sumN_mul (n : Nat) (f : Nat → R) (c : R) : mul (sumN n f) c = sumN n (fun k => mul (f k) c) := by
  rw [mul_comm, mul_sumN]; exact sumN_congr fun k _ => mul_comm c (f k)

theorem sumN_split (a b : Nat) (f : Nat → R) : sumN (a + b) f = add (sumN a f) (sumN b (fun k => f (a + k))) := by
  induction b with | zero => simp only [Nat.add_zero, sumN, add_zero] | succ b ih => rw [← Nat.add_assoc, sumN, ih, sumN, add_assoc]

theorem maxN_split (a b : Nat) (f : Nat → R) : maxN (a + b) f = max (maxN a f) (maxN b (fun k => f (a + k))) := by
  induction b with | zero => simp only [Nat.add_zero, maxN, max_negInf_right] | succ b ih => rw [← Nat.add_assoc, maxN, ih, maxN, max_assoc]

theorem sumN_tile (a b : Nat) (f : Nat → R) : sumN (a * b) f = sumN a (fun i => sumN b (fun j => f (i * b + j))) := by
  induction a with | zero => simp only [Nat.zero_mul, sumN] | succ a ih => rw [Nat.succ_mul, sumN_split, ih, sumN]

theorem sumN_swap (a b : Nat) (f : Nat → Nat → R) : sumN a (fun i => sumN b (fun j => f i j)) = sumN b (fun j => sumN a (fun i => f i j)) := by
  induction a with | zero => simp only [sumN]; exact (sumN_const_zero b).symm | succ a ih => simp only [sumN, ih, ← sumN_add]

theorem sumN_swap3_rev (a b c : Nat) (f : Nat → Nat → Nat → R) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) = sumN c (fun k => sumN b (fun j => sumN a (fun i => f i j k))) := by
  rw [sumN_congr fun i _ => sumN_swap b c (f i), sumN_swap]; exact sumN_congr fun k _ => sumN_swap a b (fun i j => f i j k)

theorem sumN_swap3_rotL (a b c : Nat) (f : Nat → Nat → Nat → R) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) = sumN b (fun j => sumN c (fun k => sumN a (fun i => f i j k))) := by
  rw [sumN_swap]; exact sumN_congr fun j _ => sumN_swap a c (fun i k => f i j k)

theorem sumN_swap3_rotR (a b c : Nat) (f : Nat → Nat → Nat → R) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) = sumN c (fun k => sumN a (fun i => sumN b (fun j => f i j k))) := by
  rw [sumN_congr fun i _ => sumN_swap b c (f i), sumN_swap]

theorem sumN_tile_congr {a b ab : Nat} (hab : ab = a * b) {f : Nat → Nat → R} {g : Nat → R}
    (h : ∀ i j, i < a → j < b → f i j = g (i * b + j)) : sumN a (fun i => sumN b (fun j => f i j)) = sumN ab g := by
  subst hab; rw [sumN_tile]; exact sumN_congr fun i hi => sumN_congr fun j hj => h i j hi hj

theorem sumN_untile_congr {a b ab : Nat} (hab : ab = a * b) {f : Nat → R} {g : Nat → Nat → R}
    (h : ∀ i j, i < a → j < b → f (i * b + j) = g i j) : sumN ab f = sumN a (fun i => sumN b (fun j => g i j)) := by
  subst hab; rw [sumN_tile]; exact sumN_congr fun i hi => sumN_congr fun j hj => h i j hi hj

theorem sumN_tile3_congr {a b c abc : Nat} (habc : abc = a * b * c) {f : Nat → Nat → Nat → R} {g : Nat → R}
    (h : ∀ i j k, i < a → j < b → k < c → f i j k = g ((i * b + j) * c + k)) :
    sumN a (fun i => sumN b (fun j => sumN c (fun k => f i j k))) = sumN abc g := by
  subst habc; rw [sumN_tile (a * b) c g, sumN_tile a b (fun t => sumN c (fun k => g (t * c + k)))]
  exact sumN_congr fun i hi => sumN_congr fun j hj => sumN_congr fun k hk => h i j k hi hj hk

theorem maxN_max (n : Nat) (f g : Nat → R) : maxN n (fun k => max (f k) (g k)) = max (maxN n f) (maxN n g) := by
  induction n with
  | zero => simp only [maxN, max_negInf]
  | succ n ih => simp only [maxN, ih]; rw [max_assoc, ← max_assoc (maxN n g) (f n) (g n), max_comm (maxN n g) (f n), max_assoc (f n) (maxN n g) (g n), ← max_assoc (maxN n f) (f n)]

theorem maxN_swap (a b : Nat) (f : Nat → Nat → R) : maxN a (fun i => maxN b (fun j => f i j)) = maxN b (fun j => maxN a (fun i => f i j)) := by
  induction a with | zero => simp only [maxN]; exact (maxN_const_negInf b).symm | succ a ih => simp only [maxN, ih, ← maxN_max]

-- **** Block-Tiled Online Softmax / FlashAttention Theorem ****

def onlineSoftmaxBlockStep (B : Nat) (st : R × R × R) (sBlk vBlk : Nat → R) : R × R × R :=
  let (m, l, o) := st
  let m' := max m (maxN B sBlk)
  let alpha := exp (sub m m')
  (m', add (mul l alpha) (sumN B fun j => exp (sub (sBlk j) m')),
       add (mul o alpha) (sumN B fun j => mul (exp (sub (sBlk j) m')) (vBlk j)))

def onlineSoftmaxBlockRun (B : Nat) (scores vals : Nat → R) : Nat → R × R × R
  | 0     => (negInf, zero, zero)
  | t + 1 => onlineSoftmaxBlockStep B (onlineSoftmaxBlockRun B scores vals t) (fun j => scores (t * B + j)) (fun j => vals (t * B + j))

theorem onlineSoftmaxBlock_invariant (B : Nat) (scores vals : Nat → R) (t : Nat) :
    onlineSoftmaxBlockRun B scores vals t =
      let m := maxN (t * B) scores
      (m, sumN (t * B) (fun k => exp (sub (scores k) m)), sumN (t * B) (fun k => mul (exp (sub (scores k) m)) (vals k))) := by
  induction t with
  | zero => simp only [onlineSoftmaxBlockRun, Nat.zero_mul, maxN, sumN]
  | succ t ih =>
    simp only [onlineSoftmaxBlockRun, ih, onlineSoftmaxBlockStep]
    have hm : max (maxN (t * B) scores) (maxN B (fun j => scores (t * B + j))) = maxN ((t + 1) * B) scores := by rw [Nat.succ_mul, maxN_split]
    have hl : add (mul (sumN (t * B) fun k => exp (sub (scores k) (maxN (t * B) scores))) (exp (sub (maxN (t * B) scores) (max (maxN (t * B) scores) (maxN B fun j => scores (t * B + j))))))
                  (sumN B fun j => exp (sub (scores (t * B + j)) (max (maxN (t * B) scores) (maxN B fun j => scores (t * B + j))))) =
              sumN ((t + 1) * B) (fun k => exp (sub (scores k) (maxN ((t + 1) * B) scores))) := by
      rw [hm, sumN_mul, Nat.succ_mul, sumN_split]; congr 1; exact sumN_congr fun k _ => exp_sub_mul _ _ _
    have ho : add (mul (sumN (t * B) fun k => mul (exp (sub (scores k) (maxN (t * B) scores))) (vals k)) (exp (sub (maxN (t * B) scores) (max (maxN (t * B) scores) (maxN B fun j => scores (t * B + j))))))
                  (sumN B fun j => mul (exp (sub (scores (t * B + j)) (max (maxN (t * B) scores) (maxN B fun j => scores (t * B + j))))) (vals (t * B + j))) =
              sumN ((t + 1) * B) (fun k => mul (exp (sub (scores k) (maxN ((t + 1) * B) scores))) (vals k)) := by
      rw [hm, sumN_mul, Nat.succ_mul, sumN_split]; congr 1
      exact sumN_congr fun k _ => by rw [mul_comm (exp _) (vals k), mul_assoc, exp_sub_mul, mul_comm (vals k)]
    rw [hl, ho, hm]

theorem onlineSoftmaxBlock_equiv (nb B : Nat) (scores vals : Nat → R) :
    let (_, l, o) := onlineSoftmaxBlockRun B scores vals nb
    let m := maxN (nb * B) scores
    div o l = div (sumN (nb * B) (fun k => mul (exp (sub (scores k) m)) (vals k))) (sumN (nb * B) (fun k => exp (sub (scores k) m))) := by
  rw [onlineSoftmaxBlock_invariant]

end BHField
end Blackhole.Equiv
