/-
Formal verification of Blackhole `rms_norm` tile-loop reduction and Inkling 2 Mini's
4-tap SConv / sliding-window KV cache ring addressing.
-/
import Blackhole.Precision
import Blackhole.Semantics

namespace Blackhole.Kernels.RmsNorm
open Blackhole.Precision
open Blackhole.Semantics

/-- Exact sum-of-squares spec over a flat `dim`-element vector. -/
def specSumSq (dim : Nat) (x : Nat → Int) : Int :=
  sumInt dim (fun i => x i * x i)

/-- Exact-arithmetic denotation of `rms_norm`'s tile-loop reduction (`nt` tiles of 256 lanes). -/
def implTileSumSq (nt : Nat) (x : Nat → Int) : Int :=
  sumInt nt (fun t => sumInt 256 (fun lane => x (t * 256 + lane) * x (t * 256 + lane)))

/-- Tile-loop sum-of-squares in `rms_norm` equals the flat sum-of-squares for any `nt`. -/
theorem rmsNorm_sumSq_exact (nt : Nat) (x : Nat → Int) :
    implTileSumSq nt x = specSumSq (nt * 256) x :=
  nested_sumInt_eq nt 256 (fun i => x i * x i)

/-- Extracted Layer-1 pipeline for `rms_norm(dim=2304, out_bf16=False)`. -/
def rmsNormF32Steps : List GraphStep := [
  .dramToL1 .f32,
  .dramToL1 .f32,
  .l1ToDst .f32 .f32,
  .sfpu .exact,               -- acc += x * x
  .dstReduce 8,               -- tile sum reduction
  .sfpu .rsqrt,               -- M.rsqrt(s / dim + eps)
  .l1ToDst .f32 .f32,
  .l1ToDst .f32 .f32,
  .sfpu .exact,               -- x * inv * gamma
  .dstToL1 .f32 .f32 false,
  .l1ToDram .f32
]

/-- Extracted Layer-1 pipeline for `rms_norm(dim=2304, out_bf16=True)`. -/
def rmsNormBf16Steps : List GraphStep := [
  .dramToL1 .f32,
  .dramToL1 .f32,
  .l1ToDst .f32 .f32,
  .sfpu .exact,
  .dstReduce 8,
  .sfpu .rsqrt,
  .l1ToDst .f32 .f32,
  .l1ToDst .f32 .f32,
  .sfpu .exact,
  .dstToL1 .f32 .bf16 false,
  .l1ToDram .bf16
]

/-- Full refinement for Inkling 2 Mini's `dim=2304` (`9` tiles) F32 RMSNorm sum-of-squares +
    precision budget (`≤ 20 / 2^24 ≈ 1.19e-6`). -/
theorem inkling_rmsNorm_f32_refines (x : Nat → Int) :
    KernelRefinement
      (fun (_ : Unit) => specSumSq 2304 x)
      (fun (_ : Unit) => implTileSumSq 9 x)
      rmsNormF32Steps
      20 := by
  refine ⟨fun _ => rmsNorm_sumSq_exact 9 x, by decide⟩

/-- Full refinement for Inkling 2 Mini's `dim=2304` BF16-output RMSNorm (`≤ 65556 / 2^24 ≈ 3.91e-3`). -/
theorem inkling_rmsNorm_bf16_refines (x : Nat → Int) :
    KernelRefinement
      (fun (_ : Unit) => specSumSq 2304 x)
      (fun (_ : Unit) => implTileSumSq 9 x)
      rmsNormBf16Steps
      65556 := by
  refine ⟨fun _ => rmsNorm_sumSq_exact 9 x, by decide⟩

/-- Inkling 2 Mini 4-tap short-conv ring buffer correctness for all `pos ≥ 3`. -/
theorem inkling_sconv_taps_exact (pos : Nat) (hpos : 3 ≤ pos) :
    (pos + 3) % 4 = (pos - 1) % 4 ∧
    (pos + 2) % 4 = (pos - 2) % 4 ∧
    (pos + 1) % 4 = (pos - 3) % 4 :=
  ⟨sconv_ring_slot_eq pos 1 (by omega) (by omega) (by omega),
   sconv_ring_slot_eq pos 2 (by omega) (by omega) (by omega),
   sconv_ring_slot_eq pos 3 (by omega) (by omega) (by omega)⟩

/-- Inkling 2 Mini 1024-token sliding-window attention cache slot correctness for all `pos` and `back`. -/
theorem inkling_swa_1024_slot_exact (pos back : Nat) (hb1 : back ≤ pos) (hb2 : back < 1024) :
    (pos + 1024 - back) % 1024 = (pos - back) % 1024 :=
  swa_cache_slot_eq 1024 pos back hb1 hb2

end Blackhole.Kernels.RmsNorm
