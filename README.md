# tinybh

Bare-metal Python runtime, single-queue HCQ2 command processor, and 5-core kernel compiler for Tenstorrent Blackhole.
No `tt-metal`, no `ttnn`, no `tt-umd`, no `tt-llk`. ~1.0 µs back-to-back launches over 138 workers.

```sh
pip install -e .
```

### Write a kernel, capture a graph, profile it

```python
import numpy as np
import tinybh as bh
from tinybh import Axis, BufVar, DRAM, dtypes

def rmsnorm(x: DRAM, g: DRAM, y: DRAM, *, width: int, eps: float = 1e-6):
  lx, lg, ly = bh.l1(2048, depth=2), bh.l1(2048, depth=2), bh.l1(2048, depth=2)
  bh.dma_read(lx, x, 2048)
  bh.dma_read(lg, g, 2048)
  dx, dg = bh.load(lx, dtypes.bf16, faces=8), bh.load(lg, dtypes.bf16, faces=8)
  inv_rms = bh.rsqrt(bh.sum(dx * dx, Axis.COL) * (1.0 / width) + eps)
  bh.store(ly, dx * inv_rms * dg, dtypes.bf16)
  bh.dma_write(y, ly, 2048)

dev = bh.Device(0)
norm = dev.compile(rmsnorm, grid=(14, 8), width=1024)

x = dev.array(np.ones((32, 32), np.float32), dtypes.bf16)
g = dev.array(np.ones((32, 32), np.float32), dtypes.bf16)
y = dev.zeros((32, 32), dtypes.bf16)

out = BufVar("out", dtypes.bf16)
with dev.graph(profile=True) as step:
  norm(x=x, g=g, y=out)

step(out=y).wait()
print(step.profile_summary())
```

### Requirements & commands

- Linux (`/dev/tenstorrent` with IOMMU) or macOS (`macos/ttgpu-dext`), Python 3.11+, `numpy`, RISC-V `clang`/`lld`/`llvm-objcopy`
- `./smi.py` / `./smi.py -r` — telemetry and card reset (bare `python3`, no install or numpy needed)
- `pytest -q test` — CPU tests; `BH_HW=1 pytest -q test` — Blackhole silicon tests
