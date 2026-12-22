"""blackhole-py: minimal, zero-UOp Blackhole kernel compiler, runtime, and @kernel DSL."""
from tinybh.card import Card, Cluster, EthLink, Mem, SharedRing
from tinybh.queue import CommandGraph, CompiledGraph, Param, Program
from tinybh.tensor import Tensor, get_card, get_cluster
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import Context, getenv
from tinybh.kernel import (ArgSpec, BRISC, Broadcast, Kernel, MATH, NCRISC, PACK, UNPACK, addr, assemble_tile_kernel,
                           bcast_all, compile_tile_kernel, coord, core_id, core_x, core_y, cores, dst, dst_bcast, elwadd,
                           elwmul, elwsub, exchange, exp, exp2, gather, gelu, gemv, gemv_add, grid, grid_jobs, kernel, l1,
                           log2, loop, mcast, mcast_all, mcast_col, mcast_row, mcast_rows, mvmul, pack, recip, reduce_max,
                           reduce_sum, relu, render_asm, render_kernel, ring_shift, rsqrt, scalar, send, sfpu, share,
                           sigmoid, silu, sqrt, tanh, tileize, tiles, transpose, when)
