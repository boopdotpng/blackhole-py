"""Tenstorrent Blackhole kernel DSL, 5-RISC compiler, runtime, Lean 4 verifier, precision auditor, and profiler.

Import as `import tinybh as bh` for the full user-facing API:

- **Kernel authoring**: `kernel`, `Graph`, `DRAM`, `L1`, `Math`, `sfpu`, `zeros`, `full`, `splat`, `stack`,
  `lane_row`, `lane_col`, `rows`, `cols`.
- **Buffers & layouts**: `Buffer`, `TILED`, `ROW_MAJOR`, `dtypes`.
- **Execution & multi-card**: `Queue`, `jit`, `Variable`, `Cluster`.
- **Flags & context**: `Context`, `set_context`, `DEBUG`, `NULL`, `VIZ`.
- **Verification, sim & profiling**: `verify`, `sim`, `tools`.
"""
import importlib as _importlib
from typing import TYPE_CHECKING
from tinygrad.dtype import dtypes as dtypes
from tinygrad.uop.ops import UOp as _UOp
from tinybh.helpers import Context as Context, DEBUG as DEBUG, NULL as NULL, VIZ as VIZ, set_context as set_context

Variable = _UOp.variable
"""Create a bounded symbolic integer variable (`bh.Variable("pos", 0, max_ctx - 1)`) for `@bh.jit` dynamic scalars."""

if TYPE_CHECKING:
  from tinybh import sim as sim, tools as tools, verify as verify
  from tinybh.compiler.dsl import (
    DRAM as DRAM, Graph as Graph, L1 as L1, Math as Math,
    cols as cols, full as full, kernel as kernel, lane_col as lane_col, lane_row as lane_row,
    rows as rows, sfpu_ops as sfpu, splat as splat, stack as stack, zeros as zeros,
  )
  from tinybh.runtime.buffer import ROW_MAJOR as ROW_MAJOR, TILED as TILED, Buffer as Buffer
  from tinybh.runtime.cluster import Cluster as Cluster
  from tinybh.runtime.graph import Queue as Queue, jit as jit

_LAZY = {
  "Cluster": ("tinybh.runtime.cluster", "Cluster"),
  "Queue": ("tinybh.runtime.graph", "Queue"),
  "jit": ("tinybh.runtime.graph", "jit"),
  "sim": ("tinybh.sim", None),
  "tools": ("tinybh.tools", None),
  "verify": ("tinybh.verify", None),
  "sfpu": ("tinybh.compiler.dsl", "sfpu_ops"),
  **{n: ("tinybh.compiler.dsl", n) for n in ("DRAM", "Graph", "L1", "Math", "kernel", "zeros", "full", "splat", "stack", "lane_row", "lane_col", "rows", "cols")},
  **{n: ("tinybh.runtime.buffer", n) for n in ("Buffer", "ROW_MAJOR", "TILED")},
}

__all__ = [
  "Buffer", "Cluster", "Context", "DEBUG", "DRAM", "Graph", "L1", "Math", "NULL", "Queue", "ROW_MAJOR", "TILED", "VIZ", "Variable",
  "cols", "dtypes", "full", "jit", "kernel", "lane_col", "lane_row", "rows", "set_context", "sfpu", "sim", "splat", "stack",
  "tools", "verify", "zeros",
]

def __dir__(): return __all__

def __getattr__(name:str):
  if name in _LAZY:
    mod_name, attr = _LAZY[name]
    mod = _importlib.import_module(mod_name)
    globals()[name] = val = mod if attr is None else getattr(mod, attr)
    return val
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
