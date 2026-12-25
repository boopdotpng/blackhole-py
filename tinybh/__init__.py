"""tinybh: minimalist Blackhole ISA, runtime, command queues, and tools (v4 compiler pending)."""
from tinybh import autogen, runtime, tools
from tinybh.dtype import AddrSpace, DType, DTypeUnion, dtypes
from tinybh.helpers import Context, ContextVar, TT_GRID, VIZ, getenv
from tinybh.runtime import (Card, Cluster, CommandGraph, CompiledGraph, Grid, L1Overflow, Mem, P100, P100A, P150, P300,
                            Param, Program, SKUS, detect_grid, get_card, get_cluster, jit)

bf16, bf8, bfp4, bfp8, f16, f32, fp8e4m3, fp8e5m2, i32, tf32, u32 = (
  dtypes.bf16, dtypes.fp8e5m2, dtypes.bfp4, dtypes.bfp8, dtypes.f16, dtypes.f32,
  dtypes.fp8e4m3, dtypes.fp8e5m2, dtypes.i32, dtypes.tf32, dtypes.u32,
)

_buffer_exports = ("Buffer", "BufferSpec", "Layout", "ROW_MAJOR", "ShardPlan", "TILED", "l1_scope")
_verify_exports = ("SpecGraph", "Tensor", "UOp", "function", "lower_inline", "lower_spec", "param")

def __getattr__(name:str):
  if name in _buffer_exports:
    from tinybh.runtime import buffer
    return getattr(buffer, name)
  if name in _verify_exports:
    from tinybh import verify
    return getattr(verify, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
