"""Standalone zero-UOp Blackhole kernel compiler, TileIR, SFPU, RV32IM assembler, and @kernel DSL."""
from tinybh.kernel.sym import Bin, Const, Sym, Var, Where, sided, sym
from tinybh.kernel.view import Buf, View, tiled_view
from tinybh.kernel.ir import (BRISC, DstBcast, DstReduce, DmaRead, DmaWrite, Elw, Exchange, FillDst, Gather, Group, Kernel,
                              LBinary, LCast, LConst, LParam, LSf, LUnary, LWhere, LaneExpr, Loop, MATH, Mvmul, NCRISC, Node,
                              PACK, Pack, RISC_NAMES, RawRV32, RawTensix, Send, SfpMacro, Sfpu, Share, Stmt, UNPACK,
                              UnpackToDst, When, ZeroDst, iter_stmts, render_kernel)
from tinybh.kernel.asm import (A0, A1, A2, A3, A4, A5, A6, A7, GP, GPR, PReg, RA, RInst, RV32Builder, S0, S1, SP, T0, T1,
                               T2, TP, VReg, ZERO, assemble_rv32, render_asm)
from tinybh.kernel.place import CompileError, DstState, PlacedBuf, check_dst, collect_bufs, place_dst, place_l1
from tinybh.kernel.sync import Edge, assign_semaphores, compute_edges, stmt_buf_riscs, stmt_riscs, verify_sync, write_port_edges
from tinybh.kernel.tensix import (TxConfig, TxConfigDyn, TxDrain, TxItem, TxLoop, TxMopLoad, TxRawRV32, TxRecord, TxSettle,
                                  TxStoreCtr, TxWaitCtr, TxWhen, TxWord, lower_trisc, tx, tx_config, tx_config_dyn, tx_dyn)
from tinybh.kernel.lregs import (Compiled, SFPUError, arecip, at, compile_sfpu, exexp, exman, fabs, fold_cols, fold_rows,
                                 lane, loadi, lreg, lregs_of, lregs_written, lut6, lut6_regs, ror8, setexp, transpose4)
from tinybh.kernel.emit import TileEmitter, assemble_tile_kernel, compile_tile_kernel
from tinybh.kernel.dsl import (ArgSpec, Broadcast, DstExpr, KernelDef, TileView, addr, bcast_all, coord, core_id, core_x,
                               core_y, cores, dst, dst_bcast, elwadd, elwmul, elwsub, exchange, exp, exp2, gather, gelu,
                               gemv, gemv_add, grid, grid_jobs, kernel, l1, log2, loop, mcast, mcast_all, mcast_col,
                               mcast_row, mcast_rows, mvmul, pack, recip, reduce_max, reduce_sum, relu, ring_shift, rsqrt,
                               scalar, send, sfpu, share, sigmoid, silu, sqrt, tanh, tileize, tiles, transpose, when)
