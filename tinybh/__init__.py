"""Tenstorrent Blackhole kernel DSL, compiler, runtime, verifier, precision auditor, and profiler."""
import importlib
from tinybh import autogen, precision, runtime, tools  # noqa: F401
from tinybh.dtype import AddrSpace, DType, dtypes  # noqa: F401
from tinybh.helpers import Context, ContextVar, TT_GRID, VIZ, getenv  # noqa: F401
from tinybh.runtime import (Card, Cluster, CommandGraph, CompiledGraph, Grid, L1Overflow, Mem, P100, P100A, P150, P300,  # noqa: F401
                            Param, Program, SKUS, get_card, get_cluster, jit)

def device(index:int=0) -> Card: return get_card(index)

_LAZY = {
  "sim": ("tinybh.sim", None), "sfpu": ("tinybh.compiler.authored", "sfpu_ops"), "print_uir": ("tinybh.compiler.uir", "print_uir"),
  **{n: ("tinybh.compiler.emit", n) for n in ("RawStreams", "raw_kernel")},
  **{n: ("tinybh.compiler.authored", n) for n in (
    "Graph", "build_kernel", "kernel", "DRAM", "L1", "l1", "zeros", "full", "splat", "stack",
    "const", "lane", "lane_row", "lane_col", "rows", "cols", "rect")},
  **{n: ("tinybh.runtime.buffer", n) for n in ("Buffer", "Layout", "ROW_MAJOR", "ShardPlan", "TILED", "l1_scope")},
  **{n: ("tinybh.verify", n) for n in (
    "CheckResult", "CompareResult", "DIFFERENT", "EQUAL", "LiftedKernel", "SpecGraph", "Tensor", "TraceResult", "UNKNOWN", "UOp",
    "bind_params", "canonicalize_ranges", "check", "compare", "from_spec", "function",
    "grad_spec", "lift_kernel", "lower_inline", "lower_model", "lower_spec", "nn", "param", "prove_equal", "trace", "vjp_spec")},
}

def __dir__(): return sorted(set(globals()) | _LAZY.keys())

def __getattr__(name:str):
  if name not in _LAZY: raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  mod_name, attr = _LAZY[name]
  mod = importlib.import_module(mod_name)
  globals()[name] = val = mod if attr is None else getattr(mod, attr)
  return val
