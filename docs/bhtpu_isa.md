# `BHTPU` v0.1 — Single-Stream Mini-ISA for Tenstorrent Blackhole

`BHTPU` is a minimal, TPU-v7-style virtual ISA that sits **above** raw RV32IM + Tensix ([`tinygrad/renderer/tt/isa.py`](/home/boop/tenstorrent/tinygrad/tinygrad/renderer/tt/isa.py)) and **below** Tinygrad TT UIR (replacing hand-written 5-core `.ttrv` kernels).

One sequential `.bhtpu` program assembles mechanically into **5 RV32IM + Tensix binaries** (`brisc`, `ncrisc`, `trisc0`, `trisc1`, `trisc2`).

---

## 1. Design Principles

1. **Zero compiler magic in the assembler.** Double-buffering, L1 layout, `SrcA`/`SrcB` reuse, and SFPU `l0..l7` register allocation are **explicit** in the ISA (chosen by the author or by Tinygrad's renderer above the ISA).
2. **Face-addressed compute, `Dst` always 32-bit.** `Dst` (`fp32_dest_acc = 1`) is 64 slots of `8×16` 32-bit FP32/INT32 (`d0..d63`). Compute and pack instructions operate on `n` consecutive `8×16` faces (e.g., `n=1` decode `8×16`, `n=2` `16×16` face, `n=8` `32×32` tile, `n=16` `32×64` fused block).
3. **100% mechanical 1 → 5 lowering.** The assembler owns only the tedious silicon plumbing:
   - Role projection across the 5 RISC-V cores.
   - Hardware interlocks (`dvalid`, `math↔pack` semaphores, `Dst` bank flipping, config-dirty `trisc_cfg` waits).
   - `MOP` synthesis strictly for `fpu.mvmul`; `REPLAY` + automatic `SFPLOADMACRO` folding for `sfp.tile`; direct inline `UNPACR`/`PACR` for unpacker/packer.
   - `SFPNOP` stall-logic hole insertion driven by [`hw/sfpu_lat.py`](/home/boop/tenstorrent/blackhole-py/hw/sfpu_lat.py).
   - Blackhole NoC0/NoC1 routing, DRAM port rotation, and in-flight read capping.

---

## 2. TPU v7 ↔ Blackhole Hardware Mapping

Each Blackhole Tensix tile is a disaggregated mini-TPU: Tenstorrent replaced TPU's giant 512-bit VLIW sequencer, 256 KiB VRF, and hardware scoreboard with 5 cheap RV32IM cores and software-managed sync. `BHTPU` reconstructs the single-stream TPU programming model in software.

```text
TPU7x:
  HBM ──[dma]──► VMEM (64 MiB) ──[vld + vunpack]──► VRF (v0..v63)
                                                       │          │
                                                  [VALU/EUP]  [vmatpush -> MXU -> mrb -> vpop]
                                                       │          │
                                                       ▼          ▼
                                                  VRF (v0..v63) ──[vpack + vst]──► VMEM ──[dma]──► HBM

Blackhole Tensix:
  DRAM ──[NoC]──► L1 (1.5 MiB) ──[TRISC0 UNPACR]──► SrcA (16x16 x4) / SrcB (8x16 x8)  [x2 banks]
                       │                                       │
                       │                                [TRISC1 FPU: MVMUL / ELW]
                       └──[TRISC0 UNPACR (fp32/i32)]──────────►▼
                                                          Dst (64 x 8x16 f32, 2 halves of 32)
                                                            ▲    │
                                               [SFPSTORE]   │    │ [SFPLOAD / SFPLOADMACRO]
                                                            │    ▼
                                                       SFPU (l0..l7, 32 lanes = 1/4 of 8x16)
                                                            │
                       L1 ◄──[TRISC2 PACR]──────────────────┘
```

| TPU7x (`gfc`) | Blackhole Hardware | `BHTPU` Representation |
|---|---|---|
| Scalar ALU (`s0..s31`) | RV32IM GPRs (replicated per core) | `s0..s15` + `loop`/`if` |
| `VMEM` (64 MiB) + `SMEM` (1 MiB) | Unified 1.5 MiB L1 | `[l1:addr]` |
| `SFLAG` (4096 × 32-bit counters) | Fixed `u32[32]` array in L1 (local + NoC atomic) | `sf0..sf31` + `wait`/`sync.*` |
| `dma.hbm_to_vmem` / `vmem_to_hbm` / ICI | BRISC (NoC0) / NCRISC (NoC1) | `dma.rd`, `dma.wr`, `dma.put`, `dma.mcast` |
| `vld` + `vunpack` + `vmatpush` (`msra`) | TRISC0 `UNPACR` → `SrcA`/`SrcB`/`Dst` | `upk.a`, `upk.b`, `upk.dst` |
| `MXU` (`gmr`, `vmatmul`, `mrb`) | TRISC1 FPU `MVMUL` (`SrcB[8×16] @ SrcA[16×16] → Dst[8×16]`) | `fpu.zero`, `fpu.mvmul`, `fpu.elw` |
| `VPU` (`VALU` + `EUP`) | TRISC1 SFPU (`l0..l7`, 32 lanes) | `sfp.tile { ... }` |
| `vpack` + `vst` | TRISC2 `PACR` (`Dst → L1`) | `pack` |

---

## 3. Architectural State

### Registers
| File | Names | Width / Semantics | Hardware Backing |
|---|---|---|---|
| **Scalar** | `s0..s15` | 32-bit int / offset | RV32IM GPRs (replicated & DCE'd per core) |
| **Grid RO** | `core.id`, `core.x`, `core.y`, `grid.x`, `grid.y` | 32-bit RO | Launch header / runtime args |
| **Dst** | `d0..d63` | 64 × (`8×16` 32-bit f32/i32) | Tensix `Dst` (`512×16`, `fp32_dest_acc = 1` always). Double-buffered mode uses `d0..d31` (2 hardware halves × 32 slots); top slots may hold SFPU spills |
| **SrcA** | `srca` | 4 × (`16×16`) per bank | Double-buffered `SrcA` (`64×16` × 2 banks), `MVMUL` RHS |
| **SrcB** | `srcb` | 8 × (`8×16`) per bank | Double-buffered `SrcB` (`64×16` × 2 banks), `MVMUL` LHS |
| **SFPU** | `l0..l7` | 8 × 32-lane f32/i32 | SFPU `LReg[0..7]` (prefer `l0..l3` for active `SFPLOADMACRO` loads, `l4..l7` for loop-invariant constants) |
| **SFPU RO** | `l8..l15` | 32-lane HW constants | `l8=0.8373`, `l9=0`, `l10=1`, `l11=-1`, `l12..l14=CONFIG0..2` (`sfp.cfg`), `l15=lane_x2` |
| **Sync Flags** | `.sflag` (`sf0..sf31` or named arrays) | 32-bit counters / monotonic sequence flags | Reserved `u32` words in L1; `grid` flags live at identical L1 addresses on every core for remote NoC writes/atomics |

### Execution Model: SPMD & Spatial Core-Groups
Every core in a kernel's `.grid` runs the **exact same compiled 5-core binary**, differentiated only by `core.x`, `core.y`, and `core.id` (just like TPU7x's SPMD TensorCores reading `srdreg.tcid` / `CHIP_ID` and exchanging data via remote ICI DMAs + `sflag`s).
- **Whole-grid SPMD:** `.grid (14, 8)` or `.grid 140`. Asymmetric roles (e.g., rotating DRAM readers/multicast senders in 2D SUMMA, or core 0 reducing RMSNorm partials) are written inline with runtime `if sIsSender { ... }`.
- **Spatial Core-Groups (multi-program launch):** `.grid (x0..x1, y0..y1)` places a kernel on a specific sub-rectangle of the chip (e.g., `cols 0..3`, `cols 4..7`, `cols 8..11`), allowing multiple distinct kernels to run concurrently on disjoint column bands with zero link contention (~2.76 TB/s per 4-col band, ~8.29 TB/s across 3 bands on Blackhole P150).
  - Inside each group: `core.x`/`core.y` are physical (or group-local `group.x`/`group.y`) coordinates; cores run tensor-parallel compute + internal collectives.
  - Across groups: producer and consumer kernels declare shared `at=0x... grid` L1 buffers and `.sflag`s and stream activations Group A → Group B via `dma.mcast` / `dma.put` (VC4) + backpressure `sync.add` (VC1) — zero DRAM round-trips and zero global barriers.

### Memory Spaces & Addressing
- **`hbm`** (DRAM) and **`host`** (pinned PCIe): referenced **only** by `dma.*`.
- **`l1`**: unified 1.5 MiB per-core L1, referenced by `dma.*`, `upk.*`, `pack`, `sld`/`sst`, `l1.copy`.
- **Remote / Multicast coordinates** (valid on `l1` buffers and `.sflag`s marked `grid`):
  - Single core: `[l1:buf + off @(rx, ry)]`, `sf @(rx, ry)`
  - Multicast rect (1D row/col or 2D sub-rect, intra- or inter-group): `[l1:buf + off @(x0..x1, y0..y1)]` (`self` sets `CTRL_BRCST_SRC_INCLUDE`).

### Kernel Header
```asm
.grid   (0..3, 0..9)                    ; sub-rect placement (or .grid (14, 8) / .grid 140)
.param  A   : hbm  bf16                 ; DRAM / Host base pointers (runtime args)
.param  W   : hbm  bfp8
.param  Out : hbm  bf16

.l1     buf_a[2]   : 1024               ; local L1 buffer array (bytes per slot)
.l1     buf_w[2]   : 1088
.l1     mcast_a[2] : 4096 grid          ; identical L1 address across all workers in group
.l1     stage_out[2] : 4096 at=0x40000 grid  ; agreed L1 addr for Group A -> Group B handoff
.l1     resid      : 4096 at=0x10000 persist ; L1-resident across launches (MSA S(1))

.sflag  sf_a[2]     grid                ; named sync-flag arrays (identical L1 addr across grid)
.sflag  sf_acred[2] grid                ; backpressure credits from receivers -> sender
.sflag  sf_pipe[2]  at=0x48000 grid     ; agreed sflag addr for inter-group pipeline sync
```

---

## 4. Layout & Padding Contract (TPU/XLA Rule)

Blackhole `MVMUL` is `Dst[8×16] += SrcB[8×16] @ SrcA[16×16]`. This requires **two physical face layouts**:
- **`8×16` faces** for activations, intermediates, KV cache, and outputs (matches `Dst` and `SrcB` 1-to-1; decode `M = 1..8` wastes no rows).
- **`16×16` faces** for static `SrcA` weights (matches `SrcA` 1-to-1; required for BFP8/BFP4 where 16 rows share one 16-byte exponent block).
  *(For dynamic `bf16` RHS tensors stored as `8×16`, two row-adjacent `8×16` faces are byte-identical to one `16×16` face in L1, or gathered via `dma.gather` / `l1.copy`.)*

**Padding semantics** (matching [`TPU_FOR_BLACKHOLE.md`](/home/boop/tenstorrent/libtpu-re/TPU_FOR_BLACKHOLE.md) §1.3):
- Physical storage is always padded to whole faces. Tilize/untilize happens only at host I/O (or via `pack ..., untilize`).
- **Padding contents are garbage (don't-care).** Elementwise ops compute freely across padded lanes; there are no store masks.
- **Masking is applied only on the tail face of reduce/contract axes**, using `sfp.if` + `l15` (`lane_x2`) and the op's identity (`0.0` for sum/matmul, `-inf` for max).

---

## 5. Instruction Set

### A. Scalar ALU, L1 Scalar Ops & Control Flow
Replicated onto every core that contains at least one op inside the block; unused scalar instructions are pruned per core by DCE.

```asm
sD = smov   sA | $imm
sD = sadd / ssub / smul / sdiv / srem / sand / sor / sxor / sshl / sshr   sA, sB|$imm
sD = scmp.{eq,ne,lt,le,gt,ge}[.u]   sA, sB|$imm      ; 0 or 1
sD = sld    [l1:addr]                                 ; RV32 lw
_  = sst    [l1:addr], sA                             ; RV32 sw
l1.copy     [l1:dst], [l1:src], words=sN|$N           ; unrolled RV32 lw/sw word copy in L1

loop sI, sStart, sEnd [, step=$1] { ... }
if sCond { ... } [else { ... }]
```

### B. Async DMA & Sync Flags (BRISC = NoC0, NCRISC = NoC1)
- `dma.rd`, `dma.gather`, `dma.mcast` with `noc=0` (default when `x1 > x0`) → **BRISC (NoC0)**.
- `dma.wr`, `dma.scatter`, `dma.put`, `dma.mcast` with `noc=1` (default when `x1 == x0`), remote `sync.add` → **NCRISC (NoC1)**.

```asm
; DRAM/Host <-> L1 (non-blocking until wait; auto-rotated DRAM port = core.id/8%3, in-flight cap 2..8)
dma.rd      [l1:dst], [hbm:src], len=sN|$N [, stride=(ss,ds), steps=sK] , sf=sfN
dma.wr      [hbm:dst], [l1:src], len=sN|$N [, stride=(ss,ds), steps=sK] , sf=sfN
dma.gather  [l1:dst], [hbm:base], idx=[l1:offs], count=sN               , sf=sfN
dma.scatter [hbm:base], [l1:src], idx=[l1:offs], count=sN               , sf=sfN

; Core-to-core & Multicast (1D row/col or 2D sub-rect; ordered flag travels on same route & VC4)
dma.put     [l1:dst @(rx,ry)], [l1:src], len=sN                         , sf=sfN @(rx,ry)
dma.mcast   [l1:dst @(x0..x1,y0..y1)], [l1:src], len=sN [, noc=0|1, self]
            , flag=sfN, val=sSeq|$imm                   ; ordered 1-word mcast write on same VC after data!

; Sync flags (TPU vsyncset / vsyncadd / vsyncmov / vwait.ge / vwait.eq)
sync.set    sfN, sVal|$imm
sync.add    sfN [@(rx,ry)], sDelta|$imm                 ; remote -> NoC1 atomic inc (VC1, deadlock-free)
sD = sync.rd sfN                                        ; non-blocking read of counter
wait        sfN, sVal|$imm                              ; spin until sfN >= sVal, then sfN -= sVal (re-arming)
wait.ge     sfN, sVal|$imm                              ; spin until sfN >= sVal (monotonic, does NOT decrement)
wait.eq     sfN, sVal|$imm                              ; spin until sfN == sVal (monotonic sequence arrival)
```

> **Two-channel multicast protocol (matching [`summa_projection.ttrv`](/home/boop/tenstorrent/blackhole-py-archive/examples/prefill/summa_projection.ttrv)):**
> 1. **Data + arrival (`Sender → Receivers`):** `dma.mcast ..., flag=sfN, val=sSeq` sends the payload and then a 1-word mcast write of `sSeq` to `sfN` on the **exact same route & virtual channel (`MCAST_BUF`, VC4)**, guaranteeing data lands before `wait.eq sfN, sSeq` releases.
> 2. **Backpressure credits (`Receivers → Sender`):** after `upk.*` finishes reading the ring slot, each receiver runs `sync.add sf_cred[slot] @(next_owner_x, next_owner_y), $1`, which lowers to a NoC1 atomic increment on a **separate virtual channel (`ATOMIC_BUF`, VC1)** so credits can never deadlock against multicasts.
> 3. **Cross-NoC forwarding (`BRISC → NCRISC`):** writing `dma.rd ..., sf=sf_rd` followed by `wait sf_rd, N` and `dma.mcast ..., noc=1` automatically bridges a NoC0 DRAM read on BRISC to a NoC1 column multicast on NCRISC — no manual `staged` state machines needed.

### C. Unpacker — TRISC0
Formats `fmt` ∈ `{bf16, fp16, fp32, bfp8, bfp4, i32, u32}`. Emitted as direct inline `UNPACR` words (no MOP).

```asm
upk.a       [l1:addr], n=$1..4, fmt [, stride=sB]      ; L1 -> SrcA (n faces of 16x16)
upk.b       [l1:addr], n=$1..8, fmt [, stride=sB, xpose] ; L1 -> SrcB (n faces of 8x16)
upk.dst     dBase, [l1:addr], n=$1..32, fmt            ; L1 -> Dst[dBase..dBase+n-1]
                                                       ; (fp32/i32 direct UNPACR; bf16 via SrcA -> MOVA2D)
```

### D. Matrix / FPU — TRISC1
`fpu.mvmul` is the **only** instruction that uses TRISC1's MOP unit (loaded once in the prologue so SFPU epilogues never thrash `MOP_CFG`).

```asm
fpu.zero    dBase, n=$1..32                            ; ZEROACC Dst[dBase..dBase+n-1]
fpu.mvmul   dBase, bm=$1..8, bn=$1..4, fid=$1..4 [, keep_a, keep_b]
                                                       ; Dst[dBase + m*bn + n] += SrcB[m] @ SrcA[n]
                                                       ; (bm*bn faces of 8x16; canned ADDRMOD + REPLAY + MOP)
fpu.elw     {add|sub|mul}, dBase, n=$1..8 [, bcast={row|col|scalar}, acc, keep_a, keep_b]
                                                       ; fast FPU SrcA op SrcB -> Dst[dBase..dBase+n-1]
fpu.d2a     dBase, n=$1..8                             ; MOVD2A (fused matmul prologue)
fpu.d2b     dBase, n=$1..8                             ; MOVD2B
fpu.a2d     dBase, n=$1..8                             ; MOVA2D
fpu.b2d     dBase, n=$1..8                             ; MOVB2D
```

- **Bank reuse:** `fpu.mvmul` / `fpu.elw` releases both `SrcA` and `SrcB` banks by default; pass `keep_a` or `keep_b` to retain a bank across consecutive FPU ops.
- **Dst stall avoidance:** when `bm * bn >= 6`, the `MVMUL` MOP puts the fidelity phase loop outermost and sweeps all `bm * bn` distinct `8×16` `Dst` blocks, eliminating Blackhole's 5-cycle `Dst` accumulation stall.

### E. Vector / SFPU — TRISC1
Runs inside TRISC1's `REPLAY` buffer (driven by a tight RV32 loop + automatic `SFPLOADMACRO` folding; never touches TRISC1's MOP).

```asm
; Loop-invariant hardware constants (SFPCONFIG, emitted outside sfp.tile)
sfp.cfg     l12|l13|l14, $f32

; Tile loop: sweeps `n` consecutive 8x16 Dst faces (= 4*n 32-lane footprints).
; Default is stateless (footprints independent -> eligible for 2x interleaving + SFPLOADMACRO).
; Mark `stateful` when l0..l7 carry running state across footprints (e.g. argmax scan).
sfp.tile n=$1..32 [, stride=$1, stateful] {
  ; Dst <-> LReg (offset advances by 32 lanes per footprint automatically)
  lD = sfp.ld    dBase [, fmt=fp32|i32|u32]            ; reads Dst[dBase + footprint]
  lD = sfp.ld.f  dBase [, row=$0..7, fmt=...]          ; fixed-row/face read (does not advance across faces)
  _  = sfp.st    dBase, lS [, fmt=fp32|i32|u32]        ; writes Dst[dBase + footprint]

  ; Loads, moves & 1-to-1 SFPU ALU
  lD = sfp.li    $imm [, fmt=fp32|i32|u32]             ; SFPLOADI (auto upper+lower for 32-bit)
  lD = sfp.mov   lA
  lD = sfp.add / sfp.sub / sfp.mul / sfp.iadd / sfp.isub   lA, lB|$imm
  lD = sfp.mad                                              lA, lB, lC [, neg_ab]
  lD = sfp.abs / sfp.neg / sfp.not                          lA
  lD = sfp.and / sfp.or  / sfp.xor / sfp.shft / sfp.sar     lA, lB|$imm
  lD = sfp.cast  lA, dst_fmt                           ; SFPCAST
  lD = sfp.rnd   lA, fmt                               ; SFP_STOCH_RND
  lD = sfp.lut   lA, mode                              ; SFPLUT / SFPLUTFP32

  ; IEEE-754 bit-manipulation & cross-lane/swap ops (1-to-1 HW instructions)
  sfp.minmax     lA, lB                                ; SFPSWAP: in-place (min, max) -> (lA, lB)
  lD = sfp.shft2 lA, mode                              ; SFPSHFT2 (rotate / subvector shift)
  sfp.transp                                           ; SFPTRANSP: in-place 4x4 transpose on l0..l3
  lD = sfp.exexp  lA                                   ; SFPEXEXP
  lD = sfp.exman  lA [, hidden=$0|$1]                  ; SFPEXMAN
  lD = sfp.setexp lExp, lMan [, from=fp32]             ; SFPSETEXP
  lD = sfp.setsgn lA, lB|$0|$1                         ; SFPSETSGN
  lD = sfp.divp2  lA, $imm                             ; SFPDIVP2

  ; Structured lane predication (auto-emits SFPENCC + SFPPUSHC/SFPSETCC/SFPCOMPC/SFPPOPC)
  sfp.if lA {==|!=|<|<=|>|>=} lB|$imm {
    ...
  } [else {
    ...
  }]
  ; Raw escape hatches (optional): sfp.encc, sfp.pushc, sfp.setcc, sfp.compc, sfp.popc

  ; Register-parameterized built-in math routines (caller picks scratch/const regs -> zero hidden clobbers!)
  sfp.recip   x=lA, tmp=(lT0, lT1, lT2)
  sfp.rsqrt   x=lA, tmp=(lT0, lT1, lT2)
  sfp.sqrt    x=lA, tmp=(lT0, lT1, lT2)
  sfp.exp     x=lA, tmp=(lT0, lT1, lT2), consts=(lC0, lC1, lC2)   ; hoists lC0..lC2 + l12/l13 SFPCONFIG
  sfp.log     x=lA, tmp=(lT0, lT1, lT2), consts=(lC0, lC1, lC2)
}

; Canned cross-lane / cross-row face ops over `n` consecutive 8x16 faces
sfp.reduce.row  {add|max}, dDst, dSrc, n=$1..32        ; 16 cols -> col 0 (SFPTRANSP + SFPSHFT2)
sfp.reduce.col  {add|max}, dDst, dSrc, n=$1..32        ; 8 rows  -> row 0
sfp.bcast.row   dDst, dSrc, n=$1..32                   ; row 0 -> all 8 rows
sfp.bcast.col   dDst, dSrc, n=$1..32                   ; col 0 -> all 16 cols
```

*(Note: standalone `sfp.li` / `sfp.ld` / `sfp.st` may also appear right before or after a `stateful` `sfp.tile` to initialize or store running `l0..l7` state.)*

### F. Packer — TRISC2
Emitted as direct inline `PACR` words (no MOP).

```asm
pack        [l1:addr], dBase, n=$1..32, fmt [, untilize]   ; PACR n consecutive 8x16 faces
pack        [l1:addr], dBase, datums=sN|$N, fmt            ; partial-face pack (e.g. argmax 64 words)
```

---

## 6. Mechanical 1 → 5 Core Assembler Specification

The assembler performs six deterministic passes (no search, no heuristics):

### Pass 1 — Role Partitioning (1 Stream → 5 Cores)
| Home Core | Instructions Owned |
|---|---|
| **BRISC** | `dma.rd`, `dma.gather`, `dma.mcast` (`noc=0`), local `l1.copy` (default), NoC0 |
| **NCRISC** | `dma.wr`, `dma.scatter`, `dma.put`, `dma.mcast` (`noc=1`), remote `sync.add`, NoC1 |
| **TRISC0** | `upk.a`, `upk.b`, `upk.dst` |
| **TRISC1** | `fpu.*`, `sfp.cfg`, `sfp.tile`, `sfp.reduce.*`, `sfp.bcast.*` |
| **TRISC2** | `pack` |

- `loop`, `if`/`else`, and scalar ALU are cloned onto every core that has ≥1 op inside the block, then dead-code-eliminated per core.
- `wait` / `wait.ge` / `wait.eq` is emitted on every core that has a consumer after it. (For re-arming `wait sf, val` with multiple consumer cores, only the last consumer decrements `sf`; for monotonic `wait.eq`/`wait.ge`, every consumer reads `sf` directly with zero contention.)
- **TRISC0 → NCRISC credit bridge:** whenever a remote `sync.add ... @(rx, ry)` follows `upk.*` on a `grid` buffer, the assembler automatically inserts an internal monotonic L1 counter (`consumed`): TRISC0 emits `STALLWAIT(sync, unpack0|unpack1)` + `consumed += 1`, and NCRISC waits for `consumed` before firing the NoC1 VC1 `noc.inc`.
- **BRISC → NCRISC mcast bridge:** `dma.rd ..., sf=sf_rd` followed by `wait sf_rd, N` and `dma.mcast ..., noc=1` lowers mechanically to BRISC signaling `sf_rd` on `noc.wait` and NCRISC waiting on `sf_rd` before issuing the NoC1 multicast.

### Pass 2 — Mechanical Intra-Tensix Sync & Config Caching
- **`SrcA` / `SrcB` handshake (`TRISC0 ↔ TRISC1`):**
  - Before `upk.a` / `upk.b`: `STALLWAIT(unpack, srca_clr|srcb_clr)`.
  - Before `fpu.mvmul` / `fpu.elw`: `STALLWAIT(math, srca_vld|srcb_vld)`.
  - `release=a` / `release=b` emitted unless `keep_a` / `keep_b` is set.
- **`upk.dst` handshake (`TRISC0 ↔ TRISC1`):**
  - Shared `Dst` write-port grant via `sem0` / `sem2` (protocol from the removed compiler: `git show ae0c1b6:compiler/blackhole/pipeline.py`).
- **`Dst` ownership & double-buffering (`TRISC1 ↔ TRISC2`):**
  - Before `pack`: TRISC1 emits `STALLWAIT(math|sfpu)` + `SEMPOST(1)`; TRISC2 emits `SEMWAIT(1)` → `PACR` → `STALLWAIT(pack)` → `SEMPOST(4)`.
  - If `max_d < 32` across the kernel, `Dst` runs **double-buffered** (bank 0/1 parity flips per phase, `sem4` init = 2); otherwise single-buffered (`sem4` init = 1).
- **FPU ↔ SFPU ordering (inside TRISC1):**
  - `STALLWAIT(sfpu, math)` before `sfp.*` following `fpu.*`; `STALLWAIT(math, sfpu)` before `fpu.*` following `sfp.*`.
- **Unpack / Pack config caching (TRISC0 / TRISC2):**
  - Track active `(fmt_a, fmt_b, shape)` and `pack_fmt` symbolically. Emit config register writes + `STALLWAIT(sync, unpack0|unpack1)` + `STALLWAIT(unpack, trisc_cfg)` **only on dirty transitions** (eliminating format-switch races by construction).

### Pass 3 — Automatic `SFPLOADMACRO` Folding & 2× Interleaving (`sfp.tile`)
Inside every stateless `sfp.tile` body, the assembler greedily folds eligible `sfp.ld` chains into `SFPLOADMACRO` ([`SFPLOADMACRO.md`](/home/boop/tenstorrent/tt-isa-documentation/BlackholeA0/TensixTile/TensixCoprocessor/SFPLOADMACRO.md)):
1. **Eligibility:** loaded register `x ∈ {l0..l3}` (matching even `Dst` row parity `Addr & 1 == 0`), at most **1 op per sub-unit** (`Simple`, `MAD`, `Round`, `Store`), `x` appears once as `VB` or `VC` (commuting `add`/`mul` automatically), non-`x` operands are fixed regs (or chained through bonus `l16`), `Store` is in-place to the same `dBase`, delay ∈ `0..7`, and ≤4 shared instruction templates across the `sfp.tile`.
2. **2× Footprint Interleaving:** when `sfp.tile` is stateless, `4 * n` is even, and the body uses ≤4 active `LReg`s, clone the body across two adjacent footprints (`dst[0]` in `l0, l1` and `dst[2]` in `l2, l3`) to hide 2-cycle MAD latency and sustain >1 IPC.
3. **Strictly monotonic fallback:** any op that cannot fold into `SFPLOADMACRO` is emitted as a normal SFPU instruction inside the same `REPLAY` body. Insert the required `4 + delay` drain cycles after the loop before any `PACR`/FPU op.

### Pass 4 — `MOP` & `REPLAY` Emission
- **`fpu.mvmul`:** deduplicate `(bm, bn, fid, keep_a, keep_b)` signatures; emit `ADDRMOD`s + `REPLAY` + `MOP_CFG` **once** in the TRISC1 prologue; emit 1 `MOP` word at each call site.
- **`sfp.tile`:** record each unique `sfp.tile` body into TRISC1's `REPLAY` buffer and drive it with a tight RV32 `for` loop (`REPLAY` + `INCRWC`). Never touches `MOP_CFG`.
- **`upk.*` / `pack`:** direct inline `UNPACR` / `PACR` words.

### Pass 5 — TPU-Style Delay Converter (`SFPNOP` Pass)
Walk every `sfp.tile` body using [`hw/sfpu_lat.py`](/home/boop/tenstorrent/blackhole-py/hw/sfpu_lat.py):
- Rely on Blackhole's hardware 2-cycle MAD interlock for normal MAD → consumer chains.
- Insert `SFPNOP` **only** on documented stall-logic holes (`SFPIADD`/`SFPSHFT` reading `VD`, `SFPLOADI` half-writes after MAD, `SFPSWAP`, `SFPSHFT2` shuffles, `SFPSTORE` racing a following FPU op, and un-interlocked `SFPLOADMACRO` schedules).

### Pass 6 — NoC Policy & Static Verification
- **NoC policy:** rotate DRAM read ports (`core.id / 8 % 3`), cap in-flight DRAM reads (2–8 via `tid` groups), route orthogonal multicasts onto separate NoCs (`noc=0` for horizontal / wide rects on BRISC, `noc=1` for vertical column rects on NCRISC), and separate multicast (`STATIC_VC(4)`) from atomic credits (`STATIC_VC(1)`).
- **Static checks (hard errors):**
  - `d` slot out of bounds (`>= 64`, or `>= 32` if double-buffering requested).
  - `hbm`/`host` accessed outside `dma.*`, or remote/mcast target buffer/`sflag` missing the `grid` qualifier.
  - `fpu.zero` (`ZEROACC`) read by `sfp.ld` without an intervening FPU/store write (auto-upgraded to `sfp.li 0` + `sfp.st`, since `SFPLOAD` of a `ZEROACC`'d row is hardware-undefined).

---

## 7. Worked Examples

### Example 1: Double-Buffered `32×64` (`bm=4, bn=4`) Matmul + Fused Bias + SiLU
16 consecutive `8×16` faces (`d0..d15`) fused from `MVMUL` through `Bias + SiLU` to `PACR`, zero `Dst` stalls, 4× reuse on both `SrcA` and `SrcB`:

```asm
.grid   (14, 8)
.param  A    : hbm bf16                  ; [M/8, K/16, 8, 16]
.param  W    : hbm bfp8                  ; [K/16, N/16, 16, 16]
.param  Bias : hbm bf16                  ; [N/16, 1, 16]
.param  Out  : hbm bf16                  ; [M/8, N/16, 8, 16]

.l1     la[2] : 1024                     ; 4 faces of 8x16 bf16  = 1024 B
.l1     lw[2] : 1088                     ; 4 faces of 16x16 bfp8 = 1088 B
.l1     lbias : 128                      ; 4 x 16 bf16           = 128 B
.l1     lout  : 4096                     ; 16 faces of 8x16 bf16 = 4096 B

sM = smul core.y, $4
sN = smul core.x, $4

; Prefetch bias + K=0
dma.rd   [l1:lbias], [hbm:Bias + sN*32], len=$128,  sf=sf2
dma.rd   [l1:la[0]], [hbm:A + ...],      len=$1024, sf=sf0
dma.rd   [l1:lw[0]], [hbm:W + ...],      len=$1088, sf=sf0
fpu.zero d0, n=$16

; Double-buffered K loop -> d0..d15
loop sK, $0, sKT {
  sCur  = sand sK, $1
  sNxt  = sxor sCur, $1
  sMore = scmp.lt sK, sKT_minus_1
  if sMore {
    dma.rd [l1:la[sNxt]], [hbm:A + ...], len=$1024, sf=sf[sNxt]
    dma.rd [l1:lw[sNxt]], [hbm:W + ...], len=$1088, sf=sf[sNxt]
  }
  wait      sf[sCur], $2112
  upk.b     [l1:la[sCur]], n=$4, bf16
  upk.a     [l1:lw[sCur]], n=$4, bfp8
  fpu.mvmul d0, bm=$4, bn=$4, fid=$2     ; 16 MVMULs via 1 MOP, 0 Dst stalls
}

; Fused bias + SiLU (x / (1 + exp(-x))) across all 16 faces in Dst
wait          sf2, $128
upk.dst       d16, [l1:lbias], n=$4, bf16
sfp.bcast.row d16, d16, n=$4

loop sRow, $0, $4 {
  sBase = smul sRow, $4
  sfp.tile n=$4 {
    l0 = sfp.ld    d[sBase]              ; x
    l1 = sfp.ld    d16                   ; bias
    l0 = sfp.add   l0, l1                ; x = x + bias
    sfp.st         d[sBase], l0          ; keep x in Dst while computing sigmoid
    l0 = sfp.mul   l0, l11               ; -x  (l11 = -1.0)
    sfp.exp        x=l0, tmp=(l1, l2, l3), consts=(l4, l5, l6)
    l0 = sfp.add   l0, l10               ; 1 + exp(-x)  (l10 = 1.0)
    sfp.recip      x=l0, tmp=(l1, l2, l3)
    l1 = sfp.ld    d[sBase]              ; reload x
    l0 = sfp.mul   l1, l0                ; x * sigmoid(x)
    sfp.st         d[sBase], l0
  }
}

pack    [l1:lout], d0, n=$16, bf16
dma.wr  [hbm:Out + ...], [l1:lout], len=$4096, sf=sf3
wait    sf3, $4096
```

### Example 2: `add_odd` (`f32[77, 1000]`, padded to `80×1024`)
No masks needed (pad is garbage); `sfp.tile` auto-folds into `SFPLOADMACRO` + 2× interleaving:

```asm
.grid   80
.param  A   : hbm f32
.param  B   : hbm f32
.param  Out : hbm f32
.l1     la  : 4096                       ; 8 faces of 8x16 f32 = 4096 B
.l1     lb  : 4096
.l1     lo  : 4096

sOff = smul core.id, $4096
dma.rd   [l1:la], [hbm:A + sOff], len=$4096, sf=sf0
dma.rd   [l1:lb], [hbm:B + sOff], len=$4096, sf=sf0
wait     sf0, $8192

upk.dst  d0, [l1:la], n=$8, fp32
upk.dst  d8, [l1:lb], n=$8, fp32
sfp.tile n=$8 {
  l0 = sfp.ld  d0
  l1 = sfp.ld  d8
  l0 = sfp.add l0, l1
  sfp.st       d0, l0
}

pack     [l1:lo], d0, n=$8, fp32
dma.wr   [hbm:Out + sOff], [l1:lo], len=$4096, sf=sf1
wait     sf1, $4096
```

### Example 3: Stateful `sfp.tile` + Partial `pack` (`argmax` pattern)
Demonstrates `sfp.tile stateful` (carrying running best value/index across tiles in `l0`/`l4`), `sfp.if` (auto `SFPENCC`), and partial-face `pack`:

```asm
; Running state initialized before stateful sfp.tile
sfp.li l0, $-inf
sfp.li l4, $0, fmt=u32                   ; best_idx
sfp.li l6, sLead, fmt=u32                ; cur_idx

sfp.tile n=$8, stateful {
  l1 = sfp.ld  d0
  sfp.if l1 > l0 {
    l0 = sfp.mov l1
    l4 = sfp.mov l6
  }
  l6 = sfp.iadd l6, $32
}

sfp.st d0, l0, fmt=fp32
sfp.st d0+2, l4, fmt=i32
pack   [l1:lcand], d0, datums=$64, fp32  ; 32 (key, idx) pairs = 64 words
```

### Example 4: 2D SUMMA Prefill Matmul (Orthogonal Row + Column Multicast)
Every core runs the **exact same SPMD binary** (replacing 572-line [`summa_projection.ttrv`](/home/boop/tenstorrent/blackhole-py-archive/examples/prefill/summa_projection.ttrv) in ~40 lines):
- Activations `A`: rotating column sender (`k % 14`) reads DRAM on NoC0 and multicasts across `x = 0..13` (NoC0, VC4) with ordered arrival flag `sf_a[slot] = seq`.
- Weights `W`: rotating row sender (`k % 8`) reads DRAM on NoC0 (BRISC) → bridged via `sf_wrd` to NCRISC → multicasts down `y = 0..7` (NoC1, VC4) with ordered arrival flag `sf_w[slot] = seq`.
- Receivers unpack both slabs and return backpressure credits to the *next* sender (`(k + 2) % cols` / `(k + 2) % rows`) via NoC1 VC1 `sync.add` (automatically bridged from TRISC0 unpack completion).

```asm
.grid   (14, 8)
.param  A   : hbm bf16
.param  W   : hbm bfp8
.param  Out : hbm bf16

.l1     abuf[2] : 4096 grid              ; 2-slot activation ring (4 K-steps x 4 faces)
.l1     wbuf[2] : 4352 grid              ; 2-slot weight ring     (4 K-steps x 4 faces)
.l1     lout    : 4096

.sflag  sf_a[2]     grid                 ; ordered arrival flags (written by mcast)
.sflag  sf_w[2]     grid
.sflag  sf_acred[2] grid                 ; receiver -> next-sender backpressure credits
.sflag  sf_wcred[2] grid
.sflag  sf_ard                           ; local DRAM read completions
.sflag  sf_wrd
.sflag  sf_out

fpu.zero d0, n=$16

loop sK, $0, sSLABS {
  sSlot    = sand sK, $1
  sSeq     = sadd sK, $1
  sAx      = srem sK, $14
  sWy      = srem sK, $8
  sIsAsend = scmp.eq core.x, sAx
  sIsWsend = scmp.eq core.y, sWy
  sNeedCr  = scmp.ge sK, $2

  ; Issue both DRAM reads first so A and W are in flight concurrently on NoC0 (BRISC)
  if sIsAsend {
    if sNeedCr { wait sf_acred[sSlot], $14 }
    dma.rd [l1:abuf[sSlot]], [hbm:A + ...], len=$4096, sf=sf_ard
  }
  if sIsWsend {
    if sNeedCr { wait sf_wcred[sSlot], $8 }
    dma.rd [l1:wbuf[sSlot]], [hbm:W + ...], len=$4352, sf=sf_wrd
  }

  ; Multicast A horizontally (NoC0/BRISC) and W vertically (NoC1/NCRISC, bridged by sf_wrd)
  if sIsAsend {
    wait      sf_ard, $4096
    dma.mcast [l1:abuf[sSlot] @(0..13, core.y)], [l1:abuf[sSlot]], len=$4096, noc=0, self, flag=sf_a[sSlot], val=sSeq
  }
  if sIsWsend {
    wait      sf_wrd, $4352
    dma.mcast [l1:wbuf[sSlot] @(core.x, 0..7)],  [l1:wbuf[sSlot]], len=$4352, noc=1, self, flag=sf_w[sSlot], val=sSeq
  }

  ; Unpack + FPU once both multicasts land
  wait.eq sf_a[sSlot], sSeq
  wait.eq sf_w[sSlot], sSeq
  loop sI, $0, $4 {
    upk.b     [l1:abuf[sSlot] + sI*1024], n=$4, bf16
    upk.a     [l1:wbuf[sSlot] + sI*1088], n=$4, bfp8
    fpu.mvmul d0, bm=$4, bn=$4, fid=$2
  }

  ; Return ring-slot credits to the sender that will reuse sSlot at k + 2 (TRISC0 -> NCRISC VC1)
  sK2     = sadd sK, $2
  sNextAx = srem sK2, $14
  sNextWy = srem sK2, $8
  sync.add sf_acred[sSlot] @(sNextAx, core.y), $1
  sync.add sf_wcred[sSlot] @(core.x, sNextWy), $1
}

pack   [l1:lout], d0, n=$16, bf16
dma.wr [hbm:Out + ...], [l1:lout], len=$4096, sf=sf_out
wait   sf_out, $4096
```

**Resulting 5-core mechanical split** (same binary on all 112 cores; `if` branches appear only on cores with ops inside them):

```text
BRISC (NoC0):
  for k in 0..SLABS:
    if core.x == k % 14: (if k>=2: wait sf_acred[slot]>=14; sf_acred-=14); noc0.read A -> abuf[slot]
    if core.y == k % 8:  (if k>=2: wait sf_wcred[slot]>=8;  sf_wcred-=8);  noc0.read W -> wbuf[slot]
    if core.x == k % 14: noc0.wait(A); noc0.mcast(abuf[slot] -> x=0..13,y); noc0.mcast(seq -> sf_a[slot])
    if core.y == k % 8:  noc0.wait(W); sf_wrd += 4352           // wakes NCRISC

NCRISC (NoC1):
  for k in 0..SLABS:
    if core.y == k % 8:  wait sf_wrd>=4352; sf_wrd-=4352; noc1.mcast(wbuf[slot] -> x,y=0..7); noc1.mcast(seq -> sf_w[slot])
    wait consumed >= k+1                                        // wakes after TRISC0 unpacks slot
    noc1.inc(VC1, @((k+2)%14, core.y), sf_acred[slot], +1)
    noc1.inc(VC1, @(core.x, (k+2)%8),  sf_wcred[slot], +1)
  wait dst_packed; noc1.write(lout -> Out); noc1.wait

TRISC0 (Unpacker — zero `if` branches):
  for k in 0..SLABS:
    wait sf_a[slot] == k+1; wait sf_w[slot] == k+1
    for i in 0..4: STALLWAIT srca_clr|srcb_clr; UNPACR B (4x bf16); UNPACR A (4x bfp8)
    STALLWAIT sync, unpack0|unpack1; consumed = k+1             // wakes NCRISC credits

TRISC1 (FPU — zero `if` branches):
  ZEROACC d0..d15
  for k in 0..SLABS:
    for i in 0..4: STALLWAIT math, srca_vld|srcb_vld; MOP(MVMUL 4x4 hifi2)
  STALLWAIT sync, math; SEMPOST(1)

TRISC2 (Packer):
  SEMWAIT(1); PACR d0..d15 -> lout; STALLWAIT sync, pack0; SEMPOST(4); dst_packed = 1
```

---

## 8. Alignment Notes for Tinygrad `tt` UIR

To lower Tinygrad's `tt` branch UIR ([`tinygrad/renderer/tt/build.py`](/home/boop/tenstorrent/tinygrad/tinygrad/renderer/tt/build.py), [`verify.py`](/home/boop/tenstorrent/tinygrad/tinygrad/renderer/tt/verify.py)) cleanly to `BHTPU`:
1. **Flip padding semantics** in `build.py`: switch from "preserve zero padding across kernels" to TPU's "pad is don't-care; emit `WHERE(iota < n, x, identity)` only on `REDUCE`/`WMMA` K-tail."
2. **Represent 1D multicast explicitly** instead of a `RANGE` loop of stores over `l1_grid` (as in [`proj_down.uir`](/home/boop/tenstorrent/tinygrad/extra/tt/qwen38_batch/proj_down.uir)), so UIR lowers 1-to-1 to `dma.mcast`.
3. **Keep explicit reduction axes** instead of `PERMUTE` + `REDUCE` workarounds (as in [`rms_norm.uir`](/home/boop/tenstorrent/tinygrad/extra/tt/qwen38_batch/rms_norm.uir)), mapping directly to `sfp.reduce.row` / `sfp.reduce.col`.
4. **Always stage `REG -> GLOBAL` stores through `LOCAL`** (eliminating the implicit `Pack -> L1 CB` lint in `verify.py`) so `pack` and `dma.wr` map 1-to-1.
