"""Tenstorrent Blackhole kernel DSL, compiler, runtime, verifier, precision auditor, and profiler."""
from tinybh import autogen, precision, runtime, tools
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import Context, ContextVar, TT_GRID, VIZ, getenv
from tinybh.runtime import (Card, Cluster, CommandGraph, CompiledGraph, Grid, L1Overflow, Mem, P100, P100A, P150, P300,
                            Param, Program, SKUS, get_card, get_cluster, jit)

def device(index:int=0) -> Card:
  """Open or reuse a visible card. Its .all selection excludes the dispatch and DMA cores."""
  return get_card(index)

_compiler_exports = (
  "Graph", "build_kernel", "kernel", "raw_kernel", "RawStreams", "print_uir", "parse_uir",
  "DRAM", "L1", "l1", "zeros", "full", "splat", "stack", "const", "lane", "lane_row", "lane_col", "sfpu", "rows", "cols", "rect",
)
_buffer_exports = ("Buffer", "Layout", "ROW_MAJOR", "ShardPlan", "TILED", "l1_scope")
_verify_exports = (
  "CheckResult", "CompareResult", "DIFFERENT", "EQUAL", "LiftedKernel",
  "SpecGraph", "Tensor", "TraceResult", "UNKNOWN", "UOp",
  "bind_params", "canonicalize_ranges", "check", "compare", "from_spec", "function",
  "grad_spec", "lift_kernel", "lower_inline", "lower_model", "lower_spec", "nn", "param", "prove_equal", "trace", "vjp_spec",
)

def __dir__():
  return sorted(set(globals()).union(_compiler_exports, _buffer_exports, _verify_exports, ("sim",)))

def __getattr__(name:str):
  value = _resolve(name)
  globals()[name] = value
  return value

def _resolve(name:str):
  if name == "sim":
    from tinybh import sim
    return sim
  if name in _compiler_exports:
    if name in ("RawStreams", "raw_kernel"):
      from tinybh.compiler import emit
      return getattr(emit, name)
    if name in ("print_uir", "parse_uir"):
      from tinybh.compiler import uir
      return getattr(uir, name)
    from tinybh.compiler import authored
    return authored.sfpu_ops if name == "sfpu" else getattr(authored, name)
  if name in _buffer_exports:
    from tinybh.runtime import buffer
    return getattr(buffer, name)
  if name in _verify_exports:
    from tinybh import verify
    return getattr(verify, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
