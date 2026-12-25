"""blackhole-py (`tinybh`): Blackhole ISA specs, host runtime, tooling, and v4 kernel compiler."""
from tinybh import autogen, runtime, tools
from tinybh.arch import DST_BF16_FACES, DST_F32_FACES, FACE_COLS, FACE_ROWS, GRID_COLS, GRID_ROWS, SFPU_LANE_WIDTH, SFPU_LREGS, SRCA_MAX_FACES, SRCB_MAX_FACES
from tinybh.dtype import AddrSpace, DType, DTypeUnion, dtypes
from tinybh.helpers import Context, getenv
from tinybh.runtime import (Card, Cluster, CommandGraph, CompiledGraph, DMACopier, GraphLaunch, Grid, Image, L1Overflow,
                            Mem, P100, P100A, P150, P300, Param, Program, SKUS, detect_grid, get_card, get_cluster, jit)

f32, bf16, f16, i32 = dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.i32
bfp4, bfp8, fp8e4m3, fp8e5m2 = dtypes.bfp4, dtypes.bfp8, dtypes.fp8e4m3, dtypes.fp8e5m2

# Card tools run with the standard library alone. Load NumPy only for the tensor API.
_tensor_exports = ("Layout", "ROW_MAJOR", "TILED", "Tensor", "TensorSpec", "l1_scope")
__all__ = [name for name in globals() if not name.startswith("_")] + ["tensor", *_tensor_exports]

def __getattr__(name):
  if name == "tensor" or name in _tensor_exports:
    from importlib import import_module
    tensor = import_module("tinybh.runtime.tensor")
    return tensor if name == "tensor" else getattr(tensor, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
