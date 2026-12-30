# Kernels & Lowering

A `@bh.kernel` traces Python DSL code into a 12-op worker IR (`DMA`, `COMM`, `SCALAR`, `UNPACK`, `FPU`, `SFPU`, `PACK`, `RANGE`, `IF`, `ELSE`, `END`, `SYNC`) and lowers it through five stages:

| Stage | Description |
| --- | --- |
| `trace` | Block-scoped IR produced from `Graph` |
| `select` | Instruction selection (FPU/SFPU/Unpack/Pack plans & configs) |
| `place` | L1 ring sizing, Dst register allocation & half-rotation (errors loudly on Dst overflow) |
| `streams` | Per-RISC split (`BRISC`, `NCRISC`, `TRISC0..2`) with semaphore/L1 syncs |
| `emit` | Final 5-RISC machine code image (`Program`) |

## `@bh.kernel` Decorator

::: tinybh.compiler.dsl.kernel

## `Kernel`

::: tinybh.compiler.dsl.Kernel
    options:
      members:
        - specialize
        - build
        - lower
        - compile
        - precision
        - cycles
        - enqueue
        - __call__
      inherited_members: true

## `BuiltKernel`

::: tinybh.compiler.dsl.BuiltKernel
    options:
      members:
        - lower
        - compile
        - precision
        - cycles
        - enqueue
        - __call__
      inherited_members: true

## `KernelProgram`

Returned by `kernel.lower(...)` at any stage (`trace`, `select`, `place`, `streams`, `emit`).

::: tinybh.compiler.ir.KernelProgram
    options:
      members:
        - lower
        - summary
        - precision
        - cycles
        - fit_l1
        - result

## Symbolic RV32 Scalars (`Val`)

Loop indices, `g.param(...)` launch scalars, `g.core.id`/`x`/`y`, and `tile.scalar(i)` loads are `Val` expressions with statically tracked `[vmin, vmax]` bounds.

::: tinybh.compiler.ir.Val
    options:
      members:
        - where
        - clamp
        - evaluate
