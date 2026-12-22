/-
Formal verification of Blackhole BF16 GEMV kernels:
  1. `examples/inkling.py` 138-core fused QKV GEMV (`blocks=138, faces=4, k=2304, chunk=36`).
  2. Arbitrary `(blocks, cores, faces, nOuter, chunk)` BF16 GEMV:
     - Core sharding bijection (complete, race-free coverage of all output rows)
     - Exact tiled `repackBf16` + 3-level K-loop equivalence to flat `y[n] = ∑_k W[n,k] * x[k]`
     - Certified Layer-1 data-movement precision budget (`pipelineErrUnits steps ≤ maxErrUnits`).
-/
import Blackhole.Precision
import Blackhole.Semantics

namespace Blackhole.Kernels.Gemv
open Blackhole.Precision
open Blackhole.Semantics

/-- Reference mathematical spec for exact matrix-vector product `y[n] = ∑_{k < K} W[n, k] * x[k]`. -/
def specGemv (K : Nat) (W : Nat → Nat → Int) (x : Nat → Int) (n : Nat) : Int :=
  sumInt K (fun k => W n k * x k)

/-- Exact-arithmetic denotation of Blackhole's Layer-1 tiled GEMV kernel:
    reads `repackBf16 W faces` in 3 nested loops `(o < nOuter, i < chunk, ki < 16)`. -/
def implGemvExact (faces nOuter chunk : Nat) (W : Nat → Nat → Int) (x : Nat → Int)
    (job face ni : Nat) : Int :=
  sumInt nOuter (fun o =>
    sumInt chunk (fun i =>
      sumInt 16 (fun ki =>
        repackBf16 W faces job (o * chunk + i) face ki ni * x ((o * chunk + i) * 16 + ki))))

/-- Structural equivalence theorem: for EVERY output row `n`, the core/step/face/lane
    assigned by Blackhole's GEMV computes the EXACT flat dot product `specGemv`. -/
theorem gemv_structural_exact
    (blocks cores faces nOuter chunk : Nat)
    (hcores : 0 < cores) (hf : 0 < faces)
    (W : Nat → Nat → Int) (x : Nat → Int)
    (n : Nat) (hn : n < blocks * (16 * faces)) :
    let (b, f, ni) := untileRow faces n
    let core := b % cores
    let step := b / cores
    core < cores ∧
    step < coreSteps blocks cores core ∧
    implGemvExact faces nOuter chunk W x (coreJob cores core step) f ni
      = specGemv (nOuter * chunk * 16) W x n := by
  unfold untileRow
  dsimp only
  have hb : n / (16 * faces) < blocks := by
    have hpos : 0 < 16 * faces := by omega
    exact (Nat.div_lt_iff_lt_mul hpos).mpr hn
  have ⟨hc, hs, hjob⟩ := coreJob_surjective blocks cores (n / (16 * faces)) hcores hb
  refine ⟨hc, hs, ?_⟩
  rw [hjob]
  unfold implGemvExact specGemv
  have hrow : tileRow faces (n / (16 * faces)) ((n / 16) % faces) (n % 16) = n :=
    tileRow_untileRow faces n
  have hbody : (fun o => sumInt chunk (fun i => sumInt 16 (fun ki =>
      repackBf16 W faces (n / (16 * faces)) (o * chunk + i) ((n / 16) % faces) ki (n % 16) *
        x ((o * chunk + i) * 16 + ki))))
      = (fun o => sumInt chunk (fun i => sumInt 16 (fun ki =>
          W n ((o * chunk + i) * 16 + ki) * x ((o * chunk + i) * 16 + ki)))) := by
    funext o; congr 1; funext i; congr 1; funext ki
    unfold repackBf16
    rw [hrow]
  rw [hbody]
  exact gemv_k_loop_eq nOuter chunk (fun k => W n k * x k)

/-- Extracted Layer-1 data-movement pipeline for Inkling 2 Mini's 138-core QKV BF16 GEMV
    (`k=2304` -> `144` K-tiles, auto `HiFi3` phases=3 from `cfg.fidelity_plan`, FP32 Dst accumulation, F32 DRAM output). -/
def qkvSteps : List GraphStep := [
  .dramToL1 .bf16,            -- x[144, 1, 16] bf16
  .dramToL1 .bf16,            -- W[chunk=36, faces=4, 16, 16] bf16
  .unpackToSrc .bf16,         -- W -> SrcA (lossless: 7b <= 10b)
  .unpackToSrc .bf16,         -- x -> SrcB (lossless: 7b <= 10b)
  .fpuMvmul 3 144 .f32,       -- HiFi3 + 10-bit 8-lane alignment + 144 FP32 Dst steps
  .dstToL1 .f32 .f32 false,   -- Pack FP32 Dst -> FP32 L1
  .l1ToDram .f32              -- Write FP32 L1 -> DRAM
]

/-- Full refinement proof for Inkling 2 Mini's QKV GEMV (`138` cores, `8832` rows, `K=2304`):
    exact tiled/sharded indexing + certified first-order error `≤ 10272 / 2^24` (~6.12e-4,
    including HiFi3 + 10-bit 8-lane FPU alignment + 144 FP32 Dst accumulations). -/
theorem inkling_qkv_gemv_refines (W : Nat → Nat → Int) (x : Nat → Int) :
    KernelRefinement
      (fun (n : Fin 8832) => specGemv 2304 W x n.val)
      (fun (n : Fin 8832) =>
        let (b, f, ni) := untileRow 4 n.val
        implGemvExact 4 4 36 W x (coreJob 138 (b % 138) (b / 138)) f ni)
      qkvSteps
      10272 := by
  refine ⟨?_, by decide⟩
  intro ⟨n, hn⟩
  have h := gemv_structural_exact 138 138 4 4 36 (by omega) (by omega) W x n (by omega)
  exact h.2.2

/-- Extracted Layer-1 pipeline for Inkling 2 Mini's BFP4 MoE Up (`k=2304` -> `144` K-tiles,
    `phases=3` HiFi3, `M.tanh` + `M.sigmoid` SFPU, BF16 pack output). -/
def moeUpBfp4Steps : List GraphStep := [
  .mcast .bf16,               -- x[144] row-multicast
  .dramToL1 .i32,             -- W uint8 BFP4 tiles
  .bfpUnpack 4,               -- BFP4 unpack (3-bit mag)
  .fpuMvmul 3 144 .f32,       -- HiFi3 gate MVMUL
  .fpuMvmul 3 144 .f32,       -- HiFi3 up MVMUL
  .sfpu .tanh,                -- up softcap
  .sfpu .sigmoid,             -- gate sigmoid
  .sfpu .tanh,                -- gate softcap
  .sfpu .exact,               -- gate * up * sig
  .dstToL1 .f32 .bf16 false,  -- pack F32 -> BF16
  .l1ToDram .bf16
]

/-- Certified precision budget for BFP4 MoE Up (includes 2x 10-bit FPU lane alignment):
    exact sum = `1,134,697 / 2^24 ≈ 6.76%`. -/
theorem inkling_moe_up_bfp4_precision :
    pipelineErrUnits moeUpBfp4Steps = 1134697 ∧
    pipelineErrUnits moeUpBfp4Steps ≤ 1140000 := by
  decide

/-- Split-accumulation BF16 Matmul (`examples/matmul.py` Plan(k=256, slab=8, tail=64, chunk=16)):
    24 slabs of K=8 accumulated in FP32 Dst + 3 chunks of K=16, each packed via `l1_acc` into BF16 L1
    (27 BF16 L1 accumulation steps + 1 final BF16 pack = 28 BF16 roundings). -/
def matmulSplitL1AccSteps : List GraphStep := [
  .mcast .bf16,
  .mcast .bf16,
  .unpackToSrc .bf16,
  .unpackToSrc .bf16,
  .fpuMvmul 3 8 .f32,                 -- FP32 Dst per slab (8 K-tiles)
  .packL1Acc .f32 .bf16 24 false,     -- 24 slabs accumulated in BF16 L1
  .fpuMvmul 3 16 .f32,                -- FP32 Dst per tail chunk (16 K-tiles)
  .packL1Acc .f32 .bf16 3 false,      -- 3 tail chunks accumulated in BF16 L1
  .dstToL1 .f32 .bf16 false,          -- final chunk pack
  .l1ToDram .bf16
]

theorem matmul_split_l1acc_precision :
    pipelineErrUnits matmulSplitL1AccSteps ≤ 1860000 := by
  decide

end Blackhole.Kernels.Gemv
