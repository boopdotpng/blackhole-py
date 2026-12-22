/-
Blackhole Tensix precision, quantization, FPU fidelity, and compositional error-calculus module.

Models:
  1. Blackhole FPU fidelity-phase split on 8-bit BF16 significands
     (SrcA = 5b + 3b, SrcB = 7b + 1b) and dot-product error accumulation.
  2. Blackhole storage/compute formats (F32, TF32, FP16, BF16, BFP8, BFP4, FP8)
     including mantissa truncation, BFP shared-exponent quantization, and the
     Blackhole BFP negative-zero (`-0 -> -inf`) hardware hazard.
  3. High-level data-movement error calculus in fixed-point units of `2^-24`
     (finer than FP32 machine epsilon) so concrete kernel error bounds check
     in milliseconds in pure Lean 4 core.
-/

namespace Blackhole.Precision

-- ============================================================================
-- 1. Blackhole FPU Fidelity-Phase Model (SrcA 5+3, SrcB 7+1)
-- ============================================================================

/-- Exact 8-bit BF16 significand split matching Blackhole `MatrixUnitArithmetic.md`:
    SrcA feeds the 5-bit multiplier (5 high bits + 3 low bits),
    SrcB feeds the 7-bit multiplier (7 high bits + 1 low bit). -/
def srcAHi (a : Nat) : Nat := a / 8
def srcALo (a : Nat) : Nat := a % 8

def srcBHi (b : Nat) : Nat := b / 2
def srcBLo (b : Nat) : Nat := b % 2

/-- Partial products computed across Blackhole FPU fidelity phases
    (phase 0: `aHi*bHi`, phase 1: `aLo*bHi`, phase 2: `aHi*bLo`, phase 3: `aLo*bLo`). -/
def lofi  (a b : Nat) : Nat := (srcAHi a * srcBHi b) * 16
def hifi2 (a b : Nat) : Nat := lofi a b + (srcALo a * srcBHi b) * 2
def hifi3 (a b : Nat) : Nat := hifi2 a b + (srcAHi a * srcBLo b) * 8
def hifi4 (a b : Nat) : Nat := hifi3 a b + srcALo a * srcBLo b

/-- Parameterized FPU significand product by number of phases (0/4 = exact HiFi4). -/
def fpuMul (phases a b : Nat) : Nat :=
  match phases with
  | 1 => lofi a b
  | 2 => hifi2 a b
  | 3 => hifi3 a b
  | _ => hifi4 a b

/-- Worst-case 16-bit product LSB error per FPU phase setting. -/
def fpuPhaseMaxErr (phases : Nat) : Nat :=
  match phases with
  | 1 => 2033
  | 2 => 255
  | 3 => 7
  | _ => 0

theorem bf16_split_a (a : Nat) : a = srcAHi a * 8 + srcALo a := by
  unfold srcAHi srcALo; omega

theorem bf16_split_b (b : Nat) : b = srcBHi b * 2 + srcBLo b := by
  unfold srcBHi srcBLo; omega

/-- HiFi4 computes the exact BF16 significand product for all inputs. -/
theorem hifi4_exact (a b : Nat) : hifi4 a b = a * b := by
  unfold hifi4 hifi3 hifi2 lofi srcAHi srcALo srcBHi srcBLo
  have ha : a = (a / 8) * 8 + a % 8 := by omega
  have hb : b = (b / 2) * 2 + b % 2 := by omega
  conv => rhs; rw [ha, hb]
  grind

/-- HiFi3 drops only `srcALo a * srcBLo b`, bounded by 7 LSBs of the 16-bit product. -/
theorem hifi3_err_bound (a b : Nat) : a * b - hifi3 a b ≤ 7 := by
  rw [← hifi4_exact a b]
  unfold hifi4 srcALo srcBLo
  have h1 : a % 8 ≤ 7 := by omega
  have h2 : b % 2 ≤ 1 := by omega
  have h3 : (a % 8) * (b % 2) ≤ 7 * 1 := Nat.mul_le_mul h1 h2
  omega

/-- HiFi2 drops `a * srcBLo b`, bounded by 255 for all 8-bit significands `a < 256`. -/
theorem hifi2_err_bound (a b : Nat) (ha : a < 256) : a * b - hifi2 a b ≤ 255 := by
  rw [← hifi4_exact a b]
  unfold hifi4 hifi3 srcAHi srcALo srcBLo
  have h1 : b % 2 ≤ 1 := by omega
  have h2 : (a / 8) * 8 + a % 8 = a := by omega
  have h3 : (a / 8) * (b % 2) * 8 + (a % 8) * (b % 2) = a * (b % 2) := by
    calc (a / 8) * (b % 2) * 8 + (a % 8) * (b % 2)
        = ((a / 8) * 8 + a % 8) * (b % 2) := by
          rw [Nat.add_mul, Nat.mul_right_comm]
      _ = a * (b % 2) := by rw [h2]
  have h4 : a * (b % 2) ≤ 255 * 1 := Nat.mul_le_mul (by omega) h1
  omega

/-- LoFi drops all three low terms, bounded by 2033 for `a, b < 256`. -/
theorem lofi_err_bound (a b : Nat) (ha : a < 256) (hb : b < 256) : a * b - lofi a b ≤ 2033 := by
  rw [← hifi4_exact a b]
  unfold hifi4 hifi3 hifi2 srcAHi srcALo srcBHi srcBLo
  have h1 : a % 8 ≤ 7 := by omega
  have h2 : b / 2 ≤ 127 := by omega
  have h3 : a / 8 ≤ 31 := by omega
  have h4 : b % 2 ≤ 1 := by omega
  have p1 : (a % 8) * (b / 2) ≤ 7 * 127 := Nat.mul_le_mul h1 h2
  have p2 : (a / 8) * (b % 2) ≤ 31 * 1 := Nat.mul_le_mul h3 h4
  have p3 : (a % 8) * (b % 2) ≤ 7 * 1 := Nat.mul_le_mul h1 h4
  omega

/-- When `SrcA` holds a BFP4 weight (`a % 8 = 0`), running just phase 0 + phase 2
    (`cfg.fidelity_plan` with `phases=2, incr=2`) is already 100% EXACT! -/
theorem hifi2_skip_exact_when_srcA_4bit (a b : Nat) (ha : a % 8 = 0) :
    lofi a b + (srcAHi a * srcBLo b) * 8 = a * b := by
  rw [← hifi4_exact a b]
  unfold hifi4 hifi3 hifi2 srcALo
  simp [ha]

/-- When `SrcA` holds a BFP4 weight (only 4 significant bits -> `srcALo a = 0` when shifted),
    HiFi3 is 100% EXACT (`hifi3 a b = a * b`)! This explains why Blackhole puts BFP4 weights in SrcA. -/
theorem hifi3_exact_when_srcA_4bit (a b : Nat) (ha : a % 8 = 0) :
    hifi3 a b = a * b := by
  rw [← hifi4_exact a b]
  unfold hifi4 srcALo
  simp [ha]

/-- Every fidelity phase mode never overestimates the exact product. -/
theorem fpuMul_le_exact (phases a b : Nat) : fpuMul phases a b ≤ a * b := by
  rw [← hifi4_exact a b]
  match phases with
  | 1 => simp only [fpuMul]; unfold hifi4 hifi3 hifi2; omega
  | 2 => simp only [fpuMul]; unfold hifi4 hifi3; omega
  | 3 => simp only [fpuMul]; unfold hifi4; omega
  | 0 | _ + 4 => simp [fpuMul]

/-- Unified per-multiply fidelity error bound for all phase modes. -/
theorem fpu_phase_err_bound (phases a b : Nat) (ha : a < 256) (hb : b < 256) :
    a * b - fpuMul phases a b ≤ fpuPhaseMaxErr phases := by
  cases phases with
  | zero => simp [fpuMul, fpuPhaseMaxErr, hifi4_exact]
  | succ p =>
    cases p with
    | zero => exact lofi_err_bound a b ha hb
    | succ p =>
      cases p with
      | zero => exact hifi2_err_bound a b ha
      | succ p =>
        cases p with
        | zero => exact hifi3_err_bound a b
        | succ _ => simp [fpuMul, fpuPhaseMaxErr, hifi4_exact]

/-- Recursive sum over `0..n-1`. -/
def sumNat (n : Nat) (f : Nat → Nat) : Nat :=
  match n with
  | 0 => 0
  | k + 1 => sumNat k f + f k

/-- Exact dot product vs FPU fidelity dot product over `K` 8-bit significands:
    total accumulated significand truncation error is at most `K * fpuPhaseMaxErr phases`. -/
theorem dot_fidelity_err_bound (phases K : Nat) (a b : Nat → Nat)
    (ha : ∀ i, i < K → a i < 256) (hb : ∀ i, i < K → b i < 256) :
    sumNat K (fun i => a i * b i) - sumNat K (fun i => fpuMul phases (a i) (b i))
      ≤ K * fpuPhaseMaxErr phases := by
  induction K with
  | zero => simp [sumNat]
  | succ k ih =>
    have ih' := ih (fun i hi => ha i (by omega)) (fun i hi => hb i (by omega))
    have hstep := fpu_phase_err_bound phases (a k) (b k) (ha k (by omega)) (hb k (by omega))
    have hle_sum : sumNat k (fun i => fpuMul phases (a i) (b i)) ≤ sumNat k (fun i => a i * b i) := by
      clear ih ih' hstep
      induction k with
      | zero => simp [sumNat]
      | succ m ihm =>
        have h1 := ihm (fun i hi => ha i (by omega)) (fun i hi => hb i (by omega))
        have h2 := fpuMul_le_exact phases (a m) (b m)
        simp only [sumNat]; omega
    have hle_k := fpuMul_le_exact phases (a k) (b k)
    simp only [sumNat, Nat.succ_mul]
    omega

-- ============================================================================
-- 2. Blackhole Numeric Formats, Mantissa Truncation & BFP Quantization
-- ============================================================================

inductive Format where
  | f32 | tf32 | fp16 | bf16 | bfp8 | bfp4 | fp8e4m3 | fp8e5m2 | i32
  deriving DecidableEq, Repr

/-- Explicit fraction/mantissa bits (excluding implicit leading 1 for IEEE/BF16,
    and excluding sign bit for BFP sign-magnitude). -/
def mantissaBits : Format → Nat
  | .f32     => 23
  | .tf32    => 10
  | .fp16    => 10
  | .bf16    => 7
  | .bfp8    => 7
  | .bfp4    => 3
  | .fp8e4m3 => 3
  | .fp8e5m2 => 2
  | .i32     => 31

/-- Dropping `shift` low bits of a mantissa incurs error strictly less than `2^shift`. -/
theorem truncate_err_bound (m shift : Nat) :
    m - (m / 2 ^ shift) * 2 ^ shift < 2 ^ shift := by
  have hpos : 0 < 2 ^ shift := Nat.two_pow_pos shift
  have hmod : m % 2 ^ shift < 2 ^ shift := Nat.mod_lt m hpos
  have hdiv : (m / 2 ^ shift) * 2 ^ shift + m % 2 ^ shift = m := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod m (2 ^ shift)
  omega

/-- BFP4 / BFP8 sign-magnitude quantization: dividing by `scale > 0` and clamping
    within `2^(bits - 1) - 1` has truncation error `< scale` when `x < (2^(bits - 1)) * scale`. -/
theorem bfp_quant_err_bound (bits x scale : Nat) (hs : 0 < scale)
    (hbound : x < 2 ^ (bits - 1) * scale) :
    let q := min (x / scale) (2 ^ (bits - 1) - 1)
    x - q * scale < scale := by
  have hq_le : x / scale ≤ 2 ^ (bits - 1) - 1 := by
    have hlt : x / scale < 2 ^ (bits - 1) := (Nat.div_lt_iff_lt_mul hs).mpr hbound
    omega
  have hmin : min (x / scale) (2 ^ (bits - 1) - 1) = x / scale := Nat.min_eq_left hq_le
  simp only [hmin]
  have hdiv : (x / scale) * scale + x % scale = x := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod x scale
  have hrem : x % scale < scale := Nat.mod_lt x hs
  omega

/-- Blackhole hardware quirk: in BFP4 (`0x8`) and BFP8 (`0x80`), sign=1 with mag=0
    decodes as `-inf`, NOT `-0.0`. Encoders must clear the sign bit when `mag == 0`. -/
def bfpDatumSafe (bits datum : Nat) : Prop := datum ≠ 2 ^ (bits - 1)

def encodeBfpDatum (bits mag : Nat) (neg : Bool) : Nat :=
  if mag == 0 then 0 else (mag % 2 ^ (bits - 1)) + (if neg then 2 ^ (bits - 1) else 0)

theorem encodeBfpDatum_safe (bits mag : Nat) (neg : Bool)
    (hmag : mag < 2 ^ (bits - 1)) :
    bfpDatumSafe bits (encodeBfpDatum bits mag neg) := by
  unfold bfpDatumSafe encodeBfpDatum
  by_cases hz : mag = 0
  · simp [hz]
    have hpos : 0 < 2 ^ (bits - 1) := Nat.two_pow_pos (bits - 1)
    omega
  · have hmod : mag % 2 ^ (bits - 1) = mag := Nat.mod_eq_of_lt hmag
    have hne : (mag == 0) = false := by simp [hz]
    cases neg <;> simp [hne, hmod] <;> omega

-- ============================================================================
-- 3. Compositional Error-Propagation Calculus (fixed-point scale = 2^24)
-- ============================================================================

/-- Fixed-point denominator `2^24 = 16,777,216` (~5.96e-8 per unit). -/
def ERR_SCALE : Nat := 16777216

/-- Rounding error bound (in units of `2^-24`, relative to magnitude or block-max)
    when casting `src -> dst`. Widening / identical casts incur 0 error. -/
def castErrUnits (src dst : Format) : Nat :=
  if mantissaBits src ≤ mantissaBits dst then 0
  else match dst with
    | .f32     => 1          -- 2^-24 (~6.0e-8)
    | .tf32    => 8192       -- 2^-11 (~4.9e-4)
    | .fp16    => 8192       -- 2^-11 (~4.9e-4)
    | .bf16    => 65536      -- 2^-8  (~3.9e-3)
    | .bfp8    => 65536      -- 2^-8  (~3.9e-3) of block-max
    | .bfp4    => 1048576    -- 2^-4  (0.0625) of block-max
    | .fp8e4m3 => 1048576    -- 2^-4  (0.0625)
    | .fp8e5m2 => 2097152    -- 2^-3  (0.125)
    | .i32     => 0

/-- Relative error bound (in units of `2^-24`) of a single FPU fidelity multiply:
    `fpuPhaseMaxErr / 2^16 = (fpuPhaseMaxErr * 256) / 2^24`. -/
def fpuPhaseErrUnits (phases : Nat) : Nat := fpuPhaseMaxErr phases * 256

/-- Measured & modeled worst-case error (in units of `2^-24`) of `tinybh.compiler.math`
    SFPU approximations on their documented domains. -/
inductive SfpuOp where
  | exact     -- add, sub, mul, neg, abs, max, min, relu, where
  | recip     -- math.recip:       <= 2.2e-7 -> 4 units
  | recipFast -- math.recip_fast:  <= 3.1e-5 -> 521 units
  | exp       -- math.exp:         <= 8.6e-7 -> 15 units
  | exp2      -- math.exp2:        <= 1.6e-7 -> 3 units
  | log2      -- math.log2:        <= 3.1e-7 -> 6 units
  | rsqrt     -- math.rsqrt:       <= 1.0e-7 -> 2 units
  | sqrt      -- math.sqrt:        <= 1.1e-7 -> 2 units
  | sigmoid   -- math.sigmoid:     <= 9.0e-7 -> 16 units
  | tanh      -- math.tanh:        <= 7.1e-7 -> 12 units
  | tanhFast  -- math.tanh_fast:   <= 1.2e-2 -> 201327 units
  | lut6      -- general 6-piece SFPLUTFP32
  deriving DecidableEq, Repr

def sfpuErrUnits : SfpuOp → Nat
  | .exact     => 1      -- FP32 rounding (1 unit = 2^-24)
  | .recip     => 4
  | .recipFast => 521
  | .exp       => 15
  | .exp2      => 3
  | .log2      => 6
  | .rsqrt     => 2
  | .sqrt      => 2
  | .sigmoid   => 16
  | .tanh      => 12
  | .tanhFast  => 201327
  | .lut6      => 201327

/-- High-level data-movement and compute hops covering EVERY Layer-1 UOp edge in `lower.py`:
    DRAM <-> L1 (`read`/`write`/`SHARE`/`FIRST`), L1 <-> L1 (`SEND`),
    L1 -> Dst (`todst`/`TILEIZE`/`BFP`), L1 -> SrcA/B (`unpack` 10-bit TF32/FP16),
    Dst -> SrcA/B (`MOVD2A`/`MOVD2B` 10-bit truncation), Dst -> Dst (`BCAST` 2-pass lossless),
    FPU (`MVMUL` with 8-lane 10-bit alignment + fidelity phases, `ELW`),
    SFPU (`SFPU`/`SFPMACRO`/`dst_reduce` + 16-bit Dst store narrowing),
    Pack (`Dst -> L1` direct or split `l1_acc` across slabs), and opaque `RAW`. -/
inductive GraphStep where
  | dramToL1    (fmt : Format)
  | l1ToDram    (fmt : Format)
  | mcast       (fmt : Format)
  | send        (fmt : Format)
  | l1ToDst     (src dst : Format)
  | unpackToSrc (src : Format)
  | movd2s      (src : Format)
  | dstBcast    (fmt : Format)
  | dstToL1     (src dst : Format) (relu : Bool)
  | packL1Acc   (dstFmt l1Fmt : Format) (slabs : Nat) (relu : Bool)
  | bfpUnpack   (bits : Nat)
  | fpuMvmul    (phases : Nat) (kTiles : Nat) (accFmt : Format)
  | fpuElw      (phases : Nat) (accFmt : Format)
  | sfpu        (op : SfpuOp)
  | sfpuStore   (dstFmt : Format)
  | dstReduce   (opCount : Nat)
  | rawOpaque
  deriving DecidableEq, Repr

/-- Per-hop error contribution (in units of `2^-24`).
    Includes Blackhole-specific truncation sites:
      - `unpackToSrc` / `movd2s`: 19-bit SrcA/SrcB holds only 10 mantissa bits (F32 -> TF32 loses 13 bits = 8192/2^24)
      - `fpuMvmul`: fidelity phase error + 10-bit 8-multiplier lane alignment (8192/2^24) + Dst rounding per K-tile
      - `packL1Acc`: split accumulation rounds `Dst + L1` once per slab in `l1Fmt` (`slabs * castErrUnits` or FP32)
      - `sfpuStore`: 32-bit LReg -> 16-bit Dst narrows on store. -/
def stepErrUnits : GraphStep → Nat
  | .dramToL1 _                 => 0
  | .l1ToDram _                 => 0
  | .mcast _                    => 0
  | .send _                     => 0
  | .l1ToDst src dst            => castErrUnits src dst
  | .unpackToSrc src            => castErrUnits src .tf32
  | .movd2s src                 => castErrUnits src .tf32
  | .dstBcast _                 => 0
  | .dstToL1 src dst _          => castErrUnits src dst
  | .packL1Acc dstFmt l1Fmt s _ =>
      if l1Fmt == .f32 then s * 2 else s * castErrUnits dstFmt l1Fmt
  | .bfpUnpack bits             => if bits == 4 then castErrUnits .bf16 .bfp4 else castErrUnits .bf16 .bfp8
  | .fpuMvmul p k accFmt        => fpuPhaseErrUnits p + 8192 + k * (if accFmt == .f32 then 2 else 65536)
  | .fpuElw p accFmt            => fpuPhaseErrUnits p + (if accFmt == .f32 then 2 else 65536)
  | .sfpu op                    => sfpuErrUnits op
  | .sfpuStore dstFmt           => if dstFmt == .f32 || dstFmt == .i32 then 0 else castErrUnits .f32 dstFmt
  | .dstReduce n                => n * 2
  | .rawOpaque                  => 0

/-- Additive first-order pipeline error budget across a sequence of Layer-1 graph hops. -/
def pipelineErrUnits : List GraphStep → Nat
  | [] => 0
  | s :: rest => stepErrUnits s + pipelineErrUnits rest

theorem pipelineErr_append (xs ys : List GraphStep) :
    pipelineErrUnits (xs ++ ys) = pipelineErrUnits xs + pipelineErrUnits ys := by
  induction xs with
  | nil => simp [pipelineErrUnits]
  | cons x xs ih => simp [pipelineErrUnits, ih, Nat.add_assoc]

/-- Split accumulation theorem: accumulating `slabs` chunks into BF16 L1 via `l1_acc`
    incurs `slabs * 65536` units (`slabs * 2^-8`), strictly worse than a single FP32 Dst
    accumulation (`1 * 65536` at final pack) whenever `slabs > 1`. -/
theorem split_l1acc_bf16_err (slabs : Nat) :
    stepErrUnits (.packL1Acc .f32 .bf16 slabs false) = slabs * 65536 := by
  simp [stepErrUnits, castErrUnits, mantissaBits]

/-- `MOVD2A`/`MOVD2B` from FP32 Dst into SrcA/SrcB truncates to 10-bit TF32 (`2^-11 = 8192/2^24`),
    whereas from BF16 Dst it is lossless (`0`). -/
theorem movd2s_trunc_bounds :
    stepErrUnits (.movd2s .f32) = 8192 ∧ stepErrUnits (.movd2s .bf16) = 0 := by
  decide

/-- Abstract triangle inequality for chaining approximate computations:
    if `d(a, b) ≤ e1` and `d(b, c) ≤ e2`, and `d(a, c) ≤ d(a, b) + d(b, c)`,
    then `d(a, c) ≤ e1 + e2`. -/
theorem err_chain {d_ab d_bc d_ac e1 e2 : Nat}
    (htri : d_ac ≤ d_ab + d_bc) (h1 : d_ab ≤ e1) (h2 : d_bc ≤ e2) :
    d_ac ≤ e1 + e2 := by omega

/-- Lossless data movements (DRAM↔L1, mcast, send, dstBcast, widening casts) add zero error. -/
theorem lossless_move_zero_err (fmt : Format) :
    stepErrUnits (.dramToL1 fmt) = 0 ∧
    stepErrUnits (.l1ToDram fmt) = 0 ∧
    stepErrUnits (.mcast fmt) = 0 ∧
    stepErrUnits (.send fmt) = 0 ∧
    stepErrUnits (.dstBcast fmt) = 0 ∧
    stepErrUnits (.l1ToDst fmt fmt) = 0 ∧
    stepErrUnits (.dstToL1 fmt fmt false) = 0 := by
  simp [stepErrUnits, castErrUnits]

end Blackhole.Precision
