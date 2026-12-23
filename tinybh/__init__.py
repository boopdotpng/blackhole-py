"""blackhole-py: minimal, 1-way, zero-UOp Blackhole kernel compiler & runtime."""
from tinybh.card import Card, Cluster, Mem
from tinybh.queue import CommandGraph, CompiledGraph, GraphLaunch, Param, Program, jit
from tinybh.tensor import Tensor, get_card, get_cluster, l1_scope
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import Context, getenv
from tinybh.kernel import (Atomic, Broadcast, Gather, Index, LINK, MATH, PACK, ROW_MAJOR, Reg, Row, RowMajor, SRAM,
                           Send, SfpSeq, Spec, TILED, Tile, all_cores, arecip, at, barrier, coord, copy, core, exexp,
                           exman, exp, exp2, exp2_fast, exp_fast, fpu, full, gelu, gelu_fast, gmpool, grid, grid_2d,
                           kernel, lane, load, log, log2, loop, lut6, maximum, minimum, mm, on, output, pack, partition,
                           recip_fast, rect, reg, render_kernel, ror8, rsqrt, rsqrt_fast, scalar, setexp, sfpmacro, shard,
                           sigmoid, sigmoid_fast, silu, silu_fast, sqrt, sram, src_a, src_b, stored_rows, tanh, tanh_fast,
                           tile_idx, transpose4, where)

f32, bf16, f16, i32 = dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.i32
bfp4, bfp8, fp8e4m3, fp8e5m2 = dtypes.bfp4, dtypes.bfp8, dtypes.fp8e4m3, dtypes.fp8e5m2
