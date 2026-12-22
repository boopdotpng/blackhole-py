import os
if int(os.getenv("TYPED", "0")):
  from typeguard import install_import_hook
  install_import_hook(__name__)
from tinybh.tensor import Tensor                                    # noqa: F401
from tinybh.jit import TinyJit                                      # noqa: F401
from tinybh.ir.ops import UOp
Variable = UOp.variable
from tinybh.dtype import dtypes                                     # noqa: F401
from tinybh.helpers import GlobalCounters, fetch, Context, getenv   # noqa: F401
from tinybh.runtime.device import Device                            # noqa: F401
from tinybh.dsl import cores, dst, kernel, l1, loop, when           # noqa: F401
from tinybh.compiler import (tiles, grid, core_id, core_x, core_y, coord, mcast, mcast_row, mcast_col,                                # noqa: F401
                             mvmul, elwadd, elwsub, elwmul, transpose, bfp, tileize, pack, first, share, send, exchange, sfpu, sfpmacro,        # noqa: F401
                             relu, dst_reduce, dst_bcast, dst_bitcast, scalar, addr, raw_tensix, raw_rv32, load_lreg,                 # noqa: F401
                             kernel_5risc, load_uir, run_kernel, launch)                                                              # noqa: F401
