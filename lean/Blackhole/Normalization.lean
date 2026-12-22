import Blackhole.Reciprocal

/- A contract for a single normalized output (softmax or weighted average).
   Rat represents exact values of finite floats. The relation p * sum = term
   specifies the ideal ratio independently of the implementation. Bounds on
   upstream terms and rounding are explicit premises, not measured constants. -/
namespace Blackhole.Normalization
open Reciprocal

def Within (v radius : Rat) : Prop := -radius ≤ v ∧ v ≤ radius

theorem Within.add {a b x y : Rat} (ha : Within a x) (hb : Within b y) :
    Within (a+b) (x+y) := by unfold Within at *; grind

theorem Within.mul {a b x y : Rat} (ha : Within a x) (hb : Within b y) :
    Within (a*b) (x*y) := by
  unfold Within at *
  have hx : 0 ≤ x := by grind
  have lo := Rat.mul_le_mul_of_nonneg_left hb.1 hx
  have hi := Rat.mul_le_mul_of_nonneg_left hb.2 hx
  by_cases h : 0 ≤ b
  · have := Rat.mul_le_mul_of_nonneg_right ha.1 h
    have := Rat.mul_le_mul_of_nonneg_right ha.2 h
    grind
  · have hn : 0 ≤ -b := by grind
    have := Rat.mul_le_mul_of_nonneg_right ha.1 hn
    have := Rat.mul_le_mul_of_nonneg_right ha.2 hn
    grind

def seedError : Rat := 183 / 32768

theorem initial {d seed : Rat} (i : Fin 128) (lo : Fin 65536)
    (bits : d * seed * 2147483648 = (scaledProduct i lo : Rat)) :
    Within (1 - d * seed) seedError := by
  have ⟨lower, upper⟩ := seed_bound i lo
  have l : (2135490560 : Rat) ≤ (scaledProduct i lo : Rat) := Rat.natCast_le_natCast.mpr lower
  have u : (scaledProduct i lo : Rat) ≤ (2159476736 : Rat) := Rat.natCast_le_natCast.mpr upper
  unfold Within seedError
  grind

/-- Exact algebra of compiler.math.recip. Actual SFPU rounding is accounted
    for by a separate bound on the scaled difference from this expression. -/
def refine (d seed : Rat) : Rat :=
  let e := 1 - d * seed
  seed * (e*e + e) + seed

theorem residual (d seed : Rat) :
    1 - d * refine d seed = (1 - d * seed)^3 := by unfold refine; grind

/-- Absolute error for one normalized output. The gain bounds the magnitude
    of the actual reciprocal. For probabilities use magnitude = 1. -/
theorem output_bound {p term total n d seed r out : Rat}
    {magnitude gain termErr sumErr refineErr finalErr : Rat}
    (i : Fin 128) (lo : Fin 65536)
    (bits : d * seed * 2147483648 = (scaledProduct i lo : Rat))
    (positive : 0 < total) (ratio : p = term / total)
    (hp : Within p magnitude) (hr : Within r gain)
    (hn : Within (n - term) termErr) (hd : Within (total - d) sumErr)
    (refinement : Within (d * (r - refine d seed)) refineErr)
    (last : Within (out - n * r) finalErr) :
    Within (out - p)
      (finalErr + (termErr + magnitude * sumErr) * gain +
       magnitude * (refineErr + seedError^3)) := by
  have ideal : p * total = term := by rw [ratio, Rat.div_mul_cancel (by grind)]
  have h := initial i lo bits
  have cube := (h.mul h).mul h
  have neg : Within (d * refine d seed - 1) (seedError^3) := by
    have hpow (a : Rat) : a ^ 3 = a*a*a := by grind
    rw [show d * refine d seed - 1 = -(1 - d * refine d seed) by grind, residual, hpow, hpow]
    unfold Within at cube ⊢
    grind
  have result := (last.add ((hn.add (hp.mul hd)).mul hr)).add (hp.mul (refinement.add neg))
  have eq : out - p = (out - n * r) + (n - term + p * (total - d)) * r +
      p * (d * (r - refine d seed) + (d * refine d seed - 1)) := by rw [← ideal]; grind
  rw [eq]
  exact result

end Blackhole.Normalization
