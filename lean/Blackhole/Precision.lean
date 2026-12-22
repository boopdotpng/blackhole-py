/-
Blackhole Tensix precision & kernel verification starter module.

Models the Blackhole FPU fidelity-phase split on 8-bit BF16 significands
(SrcA split 7b+1b, SrcB split 5b+3b) and proves exactness of HiFi4 and
worst-case product error bounds for HiFi3, HiFi2, and LoFi.
-/

namespace Blackhole.Precision

/-- Exact 8-bit BF16 significand split: SrcA = 7 high bits + 1 low bit. -/
def srcAHi (a : Nat) : Nat := a / 2
def srcALo (a : Nat) : Nat := a % 2

/-- Exact 8-bit BF16 significand split: SrcB = 5 high bits + 3 low bits. -/
def srcBHi (b : Nat) : Nat := b / 8
def srcBLo (b : Nat) : Nat := b % 8

/-- Partial products computed across Blackhole FPU fidelity phases. -/
def lofi  (a b : Nat) : Nat := (srcAHi a * srcBHi b) * 16
def hifi2 (a b : Nat) : Nat := lofi a b + (srcAHi a * srcBLo b) * 2
def hifi3 (a b : Nat) : Nat := hifi2 a b + (srcALo a * srcBHi b) * 8
def hifi4 (a b : Nat) : Nat := hifi3 a b + srcALo a * srcBLo b

theorem bf16_split_a (a : Nat) : a = srcAHi a * 2 + srcALo a := by
  unfold srcAHi srcALo; omega

theorem bf16_split_b (b : Nat) : b = srcBHi b * 8 + srcBLo b := by
  unfold srcBHi srcBLo; omega

/-- HiFi4 computes the exact BF16 significand product for all inputs. -/
theorem hifi4_exact (a b : Nat) : hifi4 a b = a * b := by
  unfold hifi4 hifi3 hifi2 lofi srcAHi srcALo srcBHi srcBLo
  have ha : a = (a / 2) * 2 + a % 2 := by omega
  have hb : b = (b / 8) * 8 + b % 8 := by omega
  conv => rhs; rw [ha, hb]
  grind

/-- HiFi3 drops only `srcALo a * srcBLo b`, bounded by 7 LSBs of the 16-bit product. -/
theorem hifi3_err_bound (a b : Nat) : a * b - hifi3 a b ≤ 7 := by
  rw [← hifi4_exact a b]
  unfold hifi4 srcALo srcBLo
  have h1 : a % 2 ≤ 1 := by omega
  have h2 : b % 8 ≤ 7 := by omega
  have h3 : (a % 2) * (b % 8) ≤ 1 * 7 := Nat.mul_le_mul h1 h2
  omega

/-- HiFi2 drops `srcALo a * b`, bounded by 255 for all 8-bit significands `b < 256`. -/
theorem hifi2_err_bound (a b : Nat) (hb : b < 256) : a * b - hifi2 a b ≤ 255 := by
  rw [← hifi4_exact a b]
  unfold hifi4 hifi3 srcALo srcBHi srcBLo
  have h1 : a % 2 ≤ 1 := by omega
  have h2 : (b / 8) * 8 + b % 8 = b := by omega
  have h3 : (a % 2) * (b / 8) * 8 + (a % 2) * (b % 8) = (a % 2) * b := by
    calc (a % 2) * (b / 8) * 8 + (a % 2) * (b % 8)
        = (a % 2) * ((b / 8) * 8 + b % 8) := by simp [Nat.mul_add, Nat.mul_assoc]
      _ = (a % 2) * b := by rw [h2]
  have h4 : (a % 2) * b ≤ 1 * 255 := Nat.mul_le_mul h1 (by omega)
  omega

/-- LoFi drops both low terms, bounded by `7 * a + b` (at most 2033 for `a, b < 256`). -/
theorem lofi_err_bound (a b : Nat) (ha : a < 256) (hb : b < 256) : a * b - lofi a b ≤ 2033 := by
  rw [← hifi4_exact a b]
  unfold hifi4 hifi3 hifi2 srcAHi srcALo srcBHi srcBLo
  have h1 : a / 2 ≤ 127 := by omega
  have h2 : b % 8 ≤ 7 := by omega
  have h3 : a % 2 ≤ 1 := by omega
  have h4 : b / 8 ≤ 31 := by omega
  have p1 : (a / 2) * (b % 8) ≤ 127 * 7 := Nat.mul_le_mul h1 h2
  have p2 : (a % 2) * (b / 8) ≤ 1 * 31 := Nat.mul_le_mul h3 h4
  have p3 : (a % 2) * (b % 8) ≤ 1 * 7 := Nat.mul_le_mul h3 h2
  omega

end Blackhole.Precision
