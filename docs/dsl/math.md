# Math, Reductions & Shuffles

Math in `tinybh` is **pure and lazy** (hash-consed within each block; dead expressions emit nothing). Every `L1` handle and `Math` expression exposes the methods on `MathOps`, alongside Python operators `+`, `-`, `*`, `/`, `-x`, `abs(x)`, comparisons (`< <= > >= == !=`), bitwise ops (`& | ^ ~ << >>`), and matrix multiply (`@`).

- **FPU (`@`, `matmul`, `elwadd`, `elwsub`, `elwmul`)** consumes `L1` (or `.to_src()`) faces and writes FP32 results to Dst. Moving FP32 values into SrcA/SrcB truncates them to TF32 (10-bit mantissa).
- **SFPU (`+`, `-`, `*`, transcendentals, lane ops)** runs directly in FP32/I32 Dst registers and automatically fuses consecutive operations.

## Pure Constructors & Face Coordinates

::: tinybh.compiler.dsl.zeros
::: tinybh.compiler.dsl.full
::: tinybh.compiler.dsl.splat
::: tinybh.compiler.dsl.stack
::: tinybh.compiler.dsl.lane_row
::: tinybh.compiler.dsl.lane_col

## FPU Matrix & Elementwise

::: tinybh.compiler.dsl.MathOps.matmul
::: tinybh.compiler.dsl.MathOps.elwadd
::: tinybh.compiler.dsl.MathOps.elwsub
::: tinybh.compiler.dsl.MathOps.elwmul
::: tinybh.compiler.dsl.MathOps.to_src

::: tinybh.compiler.dsl.Src
    options:
      members:
        - bcast
        - matmul
        - elwadd
        - elwsub
        - elwmul

## Packing & Direct DRAM Output

::: tinybh.compiler.dsl.MathOps.pack
::: tinybh.compiler.dsl.MathOps.dram

## SFPU Lane Operations

::: tinybh.compiler.dsl._LaneOps.where
::: tinybh.compiler.dsl._LaneOps.maximum
::: tinybh.compiler.dsl._LaneOps.minimum
::: tinybh.compiler.dsl._LaneOps.cast
::: tinybh.compiler.dsl._LaneOps.bitcast
::: tinybh.compiler.dsl._LaneOps.trunc
::: tinybh.compiler.dsl._LaneOps.stoch_round

## Transcendentals

Pass `fast=True` on supported ops to opt into Blackhole's cheaper polynomial, 1-step NR, or 6-piece FP16 LUT approximations (audited automatically by `.precision()`).

::: tinybh.compiler.dsl.MathOps.recip
::: tinybh.compiler.dsl.MathOps.exp
::: tinybh.compiler.dsl.MathOps.exp2
::: tinybh.compiler.dsl.MathOps.rsqrt
::: tinybh.compiler.dsl.MathOps.sigmoid
::: tinybh.compiler.dsl.MathOps.silu
::: tinybh.compiler.dsl.MathOps.tanh
::: tinybh.compiler.dsl.MathOps.gelu
::: tinybh.compiler.dsl.MathOps.log
::: tinybh.compiler.dsl.MathOps.log2
::: tinybh.compiler.dsl.MathOps.sqrt

## Reductions & Broadcasts

Pass `over=bh.cols` (reduce across 16 columns), `over=bh.rows` (reduce across face rows), or `over=None` (full `(1, 16)` reduction).

::: tinybh.compiler.dsl.MathOps.sum
::: tinybh.compiler.dsl.MathOps.max
::: tinybh.compiler.dsl.MathOps.bcast

## Face Shuffles, RoPE & Bitonic Sorting

Require unpadded hardware faces (`valid is None`).

::: tinybh.compiler.dsl.MathOps.swap_adjacent
::: tinybh.compiler.dsl.MathOps.shift_cols
::: tinybh.compiler.dsl.MathOps.shift_rows
::: tinybh.compiler.dsl.MathOps.rope
::: tinybh.compiler.dsl.MathOps.sort_step
::: tinybh.compiler.dsl.MathOps.sort
