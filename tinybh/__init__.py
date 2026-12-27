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
  "kernel", "raw_kernel", "RawStreams", "rows", "cols", "Broadcast", "Tile", "Row", "L1", "Dram", "core",
  "loop", "blocks", "when", "fold", "cond", "on", "where", "shard", "scalar", "lane", "load", "dram", "noc",
  "read", "multicast", "send", "gather", "exchange", "coord", "rect", "all_cores",
  "dst", "zeros", "stack", "unpack", "unpack_a", "unpack_b", "unpack_dst", "fpu", "mvmul", "elwadd", "pack", "sfpu", "log",
)
_math_exports = ("exp", "exp2", "log2", "recip", "sqrt", "rsqrt", "sigmoid", "silu", "tanh", "gelu",
                 "recip_fast", "exp_fast", "exp2_fast", "rsqrt_fast", "sigmoid_fast", "silu_fast", "tanh_fast", "gelu_fast")
_buffer_exports = ("Buffer", "Layout", "ROW_MAJOR", "ShardPlan", "TILED", "l1_scope")
_verify_exports = ("SpecGraph", "Tensor", "UOp", "bind_params", "function", "lower_inline", "lower_model", "lower_spec", "nn", "param")

def __dir__():
  return sorted(set(globals()).union(_compiler_exports, _math_exports, _buffer_exports, _verify_exports))

def __getattr__(name:str):
  value = _resolve(name)
  globals()[name] = value
  return value

def _resolve(name:str):
  if name in _math_exports:
    from tinybh.compiler.dsl import sfpu
    return getattr(sfpu, name)
  if name in _compiler_exports:
    if name in ("RawStreams", "raw_kernel"):
      from tinybh.compiler import emit
      return getattr(emit, name)
    from tinybh.compiler import dsl
    return getattr(dsl, name)
  if name in _buffer_exports:
    from tinybh.runtime import buffer
    return getattr(buffer, name)
  if name in _verify_exports:
    from tinybh import verify
    return getattr(verify, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
