import os
if int(os.getenv("TYPED", "0")):
  from typeguard import install_import_hook
  install_import_hook(__name__)
from tinybh.tensor import Tensor, launch_batch                                    # noqa: F401
from tinybh.jit import TinyJit                                      # noqa: F401
from tinybh.ir.ops import UOp, Ops  # noqa: F401
from tinybh.compiler import Broadcast, lregs as L, math as M  # noqa: F401
from tinybh.dsl import empty_like, l1_like, grid_jobs, all_gather, all_reduce, bcast, bcast_all  # noqa: F401
Variable = UOp.variable
from tinybh.dtype import dtypes                                     # noqa: F401
from tinybh.helpers import GlobalCounters, Context, getenv   # noqa: F401
from tinybh.runtime.device import Device                            # noqa: F401
from tinybh.dsl import (cores, core_id, core_x, dst, kernel, l1, l1_tensor, loop, when, mcast_rows, scalar, reduce_sum, reduce_max, select, gemv, gemv_add,  # noqa: F401
                        fabs, lane, exp, exp2, log2, sqrt, rsqrt, recip, sigmoid, tanh, silu, gelu)                                      # noqa: F401
from tinybh.compiler import (tiles, grid, core_y, coord, mcast, mcast_row, mcast_col, mcast_all,                                         # noqa: F401
                             mvmul, elwadd, elwsub, elwmul, transpose, bfp, tileize, pack, share, send, gather, exchange, sfpu, sfpmacro, # noqa: F401
                             relu, dst_reduce, dst_bcast, dst_bitcast, addr, raw_tensix, raw_rv32, load_lreg,                            # noqa: F401
                             kernel_5risc, load_uir, run_kernel, launch)                                                                 # noqa: F401
