# tinybh (`blackhole-py`)

A Python-native kernel DSL, 5-RISC instruction compiler, X280 runtime, Lean 4 formal verifier, offline precision auditor, GNN cycle simulator, and out-of-band hardware profiler for **Tenstorrent Blackhole** accelerators (P150, P100, P100A, P300).

## Key Design

- **Pure Python host stack**: no C++ in the host compiler or runtime — only Python plus freestanding RISC-V firmware in `fw/`.
- **12-op worker IR → 5 RISC-V binaries**: write high-level schedules in `@bh.kernel`; the compiler handles Dst allocation, SFPU fusion, ring buffering, semaphore sync, and Tensix config emission across `BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, and `TRISC2`.
- **Offline-first development**: lower kernels, audit hardware precision/quirks (`.precision()`), predict P150 cycles within ~1–2% (`.cycles()`), prove mathematical equivalence & deadlock-freedom in Lean 4 (`bh.verify.check()`), and capture full `@bh.jit` model queues under `NULL=1` — all without touching a physical card.

## Quick Example

```python exec="true" source="above" result="python"
import tinybh as bh
from tinybh import dtypes

@bh.kernel
def rms_scale(g, x, w):
  out = g.dram(x)
  wt = w.read()
  for i in g.shard(x.shape[0]):
    xi = x[i].read()
    inv = ((xi * xi).sum(over=bh.cols) * (1.0 / 16.0) + 1e-5).rsqrt()
    out[i] = xi * inv * wt
  return out

x_spec = bh.Buffer((140, 16, 16), dtypes.bf16)
w_spec = bh.Buffer((16, 16), dtypes.bf16)

print(rms_scale.lower(x_spec, w_spec, to="place").summary())
print(rms_scale.precision(x_spec, w_spec))
print(f"predicted P150 cycles: {rms_scale.cycles(x_spec, w_spec):.0f}")
```

## Documentation Map

- **[Quickstart](quickstart.md)**: Buffers, kernels, `@bh.jit` capture, `NULL=1`, and offline inspection.
- **[Kernel DSL](dsl/index.md)**: `@bh.kernel`, `Graph` control flow, `DRAM`/`L1` DMA & collectives, lazy `Math` ops, and `bh.sfpu` intrinsics.
- **[Runtime](runtime/buffer.md)**: `Buffer` layouts (`TILED`/`ROW_MAJOR`), `Queue`/`@bh.jit`, multi-card `Cluster`, and on-chip `tinybh.x280` sampling.
- **[Verification & Profiling](tools/verify.md)**: Lean 4 equivalence & safety (`bh.verify`), precision audit, P150 GNN simulator (`bh.sim`), `VIZ=1`, and OOB hardware profiling.
- **[Environment Variables](env_vars.md)**: `DEBUG`, `VIZ`, `NULL`, `TT_GRID`, and `bh.Context` / `bh.set_context`.
