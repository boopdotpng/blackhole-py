/- BlackholeA0 SFPARECIP mode 0, before Newton refinement.
   For 2^-126 ≤ |x| < 2^126, sign cancels in x * seed and the biased
   exponents sum to 253. With i the high 7 bits and lo the low 16 bits
   of the input fraction, x * seed is scaledProduct / (32768 * 65536).
   This proof concerns the documented normal path only. -/
namespace Blackhole.Reciprocal

/-- The LUT output with its implicit 128 restored. -/
def significand (i : Fin 128) : Nat :=
  (65536 + 128 + i.val) / (257 + 2 * i.val)

def scaledProduct (i : Fin 128) (lo : Fin 65536) : Nat :=
  ((128 + i.val) * 65536 + lo.val) * significand i

private theorem endpoints : ∀ i : Fin 128,
    32768 - 183 ≤ (128 + i.val) * significand i ∧
    (129 + i.val) * significand i ≤ 32768 + 183 := by decide

/-- Relative error |seed - 1/x| / |1/x| ≤ 183/32768 for every input
    significand. Monotonicity covers the 65536 values within each bin. -/
theorem seed_bound (i : Fin 128) (lo : Fin 65536) :
    (32768 - 183) * 65536 ≤ scaledProduct i lo ∧
    scaledProduct i lo ≤ (32768 + 183) * 65536 := by
  have ⟨hmin, hmax⟩ := endpoints i
  have a := Nat.mul_le_mul_right 65536 hmin
  have b := Nat.mul_le_mul_right 65536 hmax
  rw [Nat.mul_right_comm (128 + i.val)] at a
  rw [Nat.mul_right_comm (129 + i.val)] at b
  exact ⟨Nat.le_trans a (Nat.mul_le_mul_right _ (Nat.le_add_right _ _)),
         Nat.le_trans (Nat.mul_le_mul_right _ (by omega)) b⟩

theorem attained : scaledProduct 117 0 = (32768 - 183) * 65536 := by decide

end Blackhole.Reciprocal
