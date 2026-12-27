from tinybh import autogen, precision, runtime, tools
from tinybh.dtype import AddrSpace, DType, DTypeUnion, dtypes
from tinybh.helpers import Context, ContextVar, TT_GRID, VIZ, getenv
from tinybh.runtime import (Card, Cluster, CommandGraph, CompiledGraph, Grid, L1Overflow, Mem, P100, P100A, P150, P300,
                            Param, Program, SKUS, get_card, get_cluster, jit)

def device(index:int=0) -> Card:
  """Open or reuse a visible card. Its .all selection excludes the dispatch and DMA cores."""
  return get_card(index)

bf16, bf8, bfp4, bfp8, f16, f32, fp8e4m3, fp8e5m2, i32, tf32, u32 = (
  dtypes.bf16, dtypes.fp8e5m2, dtypes.bfp4, dtypes.bfp8, dtypes.f16, dtypes.f32,
  dtypes.fp8e4m3, dtypes.fp8e5m2, dtypes.i32, dtypes.tf32, dtypes.u32,
)

_compiler_exports = (
  "Graph", "build_kernel", "kernel", "raw_kernel", "RawStreams", "print_uir", "parse_uir",
  "DRAM", "L1", "SrcA", "SrcB", "Dst", "Acc", "Int",
  "loop", "blocks", "shard", "when", "otherwise",
  "dram", "l1", "zeros", "full", "splat", "var", "where", "stack", "elwadd", "lane", "lane_row", "lane_col", "sfpu", "rows", "cols",
  "core", "rect",
)
_math_exports = ("recip", "exp", "exp2", "rsqrt", "sigmoid", "silu", "tanh", "gelu", "log2", "sqrt", "log", "maximum", "minimum")
_buffer_exports = ("Buffer", "Layout", "ROW_MAJOR", "ShardPlan", "TILED", "l1_scope")
_verify_exports = (
  "CheckResult", "CompareResult", "DIFFERENT", "EQUAL", "LiftedKernel", "PROBED_OK", "PrecisionNote",
  "SpecGraph", "Tensor", "TraceResult", "UNKNOWN", "UOp",
  "audit_precision", "bind_params", "canonicalize_ranges", "check", "compare", "from_spec", "function",
  "grad_spec", "lift_kernel", "lower_inline", "lower_model", "lower_spec", "nn", "param", "trace", "vjp_spec",
)

def __dir__():
  return sorted(set(globals()).union(_compiler_exports, _math_exports, _buffer_exports, _verify_exports))

def __getattr__(name:str):
  value = _resolve(name)
  globals()[name] = value
  return value

def _resolve(name:str):
  if name in _compiler_exports or name in _math_exports:
    if name in ("RawStreams", "raw_kernel"):
      from tinybh.compiler import emit
      return getattr(emit, name)
    if name in ("print_uir", "parse_uir"):
      from tinybh.compiler import uir
      return getattr(uir, name)
    # Shared with the old DSL: inside a @dsl.kernel trace these keep their old meaning, in a graph kernel they build pure math.
    if name in ("Graph", "build_kernel", "kernel", "zeros", "full", "splat", "stack", "lane", "lane_row", "lane_col", "where", "sfpu",
                *_math_exports):
      from tinybh.compiler import authored
      return authored.sfpu_ops if name == "sfpu" else getattr(authored, name)
    from tinybh.compiler import dsl
    return getattr(dsl, name)
  if name in _buffer_exports:
    from tinybh.runtime import buffer
    return getattr(buffer, name)
  if name in _verify_exports:
    from tinybh import verify
    return getattr(verify, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
