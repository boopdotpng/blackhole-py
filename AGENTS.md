# blackhole-py Agent Guide

Standalone Tenstorrent Blackhole kernel compiler, 5-RISC firmware, Python command queues, and VIZ/PMC profiler (zero `tinygrad` / `UOp` dependency, zero AST rewriting).

## Repository Layout

- `tinybh/kernel/` — Blackhole memory SSA compiler:
  - `sym.py` (affine/divmod symbolic math), `view.py` (strided views), `ir.py` (`TileIR` + `LaneExpr` + `resolve_precision`)
  - `place.py` (physical Dst slot/depth allocation + core-mask-aware `place_l1` with `depth=None` auto-cranking up to 8)
  - `sync.py` (inter-RISC edges, 8-semaphore grouping, `verify_sync`, `verify_sfpu_overlap`)
  - `lregs.py` (SFPU selector, LReg allocator, `SFPLOADMACRO` fast math), `tensix.py` (config diff, physical Dst row `STALLWAIT`, MOP/REPLAY), `asm.py` (RV32IM regalloc & encoder)
  - `emit.py` (5-RISC lowering, `FW_STREAM`, code and scratch budgets), `dsl.py` (1-way plain Python kernel builder + `ArgSpec`)
- `tinybh/hw/` — Blackhole Tensix ISA (`tensix.py`), config fields (`cfg.py`), program layout (`program.py`), disassembler (`disasm.py`), PMC (`pmc.py`), hang diagnostics (`debug.py`)
- `tinybh/` — `card.py` (KMD/PCIe + multi-card `Cluster`), `queue.py` (`CommandGraph`/`CompiledGraph`), `tensor.py` (typed tiled `Tensor`), `dtype.py`, `viz.py`
- `fw/` — Resident Blackhole RISC-V firmware (`cp.c`, `worker.c`, `dma.c`, `erisc.c`, `lib.c`, `loops.c`, `noc.c`, `hw.h`)
- `lean/` — Lean 4 precision and kernel proofs

## Hardware DSL

See [SPEC.md](SPEC.md) for the effects and storage rules and [README.md](README.md) for a compilable example. Keep a single spelling for each effect. Trace to memory SSA, validate bank transitions in `resolve_precision`, and check versions in `Kernel.schedule()` before lowering.

## Key Commands & Invariants

- **Build firmware:** `CCACHE_DISABLE=1 make -C fw` (produces `fw/build/*.bin`; required after any edit in `fw/src/`).
- **Offline compile checks (no hardware needed):**
  - `python3 -m examples.inkling --check`
  - `python3 -m examples.d4drc --offline`
  - `python3 -m examples.train_llama3 --offline`
- **Profile on silicon:** `VIZ=1` (IR, L1/Dst map, timings) or `VIZ=2` (+ hardware PMC counters), then inspect with `python3 -m tinybh.viz [kernel] [--asm] [--workers] [--json]`.
- **Worker placement.** Scratch starts at `DATA_BASE = 0x6000`. The CP caches 64-byte-aligned code spans above scratch and below persistent tensors and live graph temporaries. The entire image must fit at a common address on all active workers.
- **No AST rewriting / no UOps:** Keep `tinybh/kernel/` 100% UOp-free and zero-magic. Never add Python AST rewriters or wrapper helpers that duplicate hardware ops.
- **Safety:** Every kernel must pass `resolve_precision`, `Kernel.schedule()`, `check_dst`, `place_l1`, `verify_sync`, and `verify_sfpu_overlap` statically before touching silicon.
