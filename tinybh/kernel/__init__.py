"""Blackhole kernel compiler, memory SSA, SFPU, RV32IM assembler, and @kernel DSL."""
from tinybh.kernel.sym import (Bin, Const, Index, Sym, Var, Where, core_mask_upper, eval_core_mask, fmt_core_mask, is_core_only,
                               sided, sym)
from tinybh.kernel.view import Buf, View, stored_rows
from tinybh.kernel.ir import (BOTH, BRISC, Atomic, Barrier, Copy, Elw, Fill, Gather, Group, Kernel, LBinary, LCast, LConst, LINK, LParam, LRef,
                              LSf, LUnary, LWhere, LaneExpr, Loop, MATH, Mov, Mvmul, NCRISC, NONE, Node, PACK, Pack,
                              RISC_NAMES, SRCA, SRCB, Send, SfpMacro, SfpSeq, Sfpu, Stmt, UNPACK, Unpack, When, ZeroDst,
                              bind_lane, dtype_fmt_name, exp, exp2, exp2_fast, exp_fast, gelu, gelu_fast, iter_stmts,
                              lane_refs, log, log2, maximum, minimum, recip_fast, render_kernel, resolve_precision, rsqrt, rsqrt_fast,
                              sigmoid, sigmoid_fast, silu, silu_fast, sqrt, tanh, tanh_fast, where)
from tinybh.kernel.asm import (A0, A1, A2, A3, A4, A5, A6, A7, GP, GPR, PReg, RA, RInst, RV32Builder, S0, S1, SP, T0, T1,
                               T2, TP, VReg, ZERO, assemble_rv32, render_asm)
from tinybh.kernel.place import CompileError, DstState, PlacedBuf, check_dst, collect_bufs, place_dst, place_l1
from tinybh.kernel.order import verify_order
from tinybh.kernel.sync import (Edge, assign_semaphores, compute_edges, stmt_riscs, verify_sync, write_port_edges)
from tinybh.kernel.tensix import (TxConfig, TxConfigDyn, TxDrain, TxItem, TxLoop, TxMopLoad, TxRecord, TxSettle,
                                  TxStoreCtr, TxWaitCtr, TxWhen, TxWord, lower_trisc, tx, tx_config, tx_config_dyn, tx_dyn)
from tinybh.kernel.lregs import (Compiled, SFPUError, SFPU_MACRO_OPS, arecip, at, compile_sfpu, exexp, exman, expand_lane,
                                 fold_cols, fold_rows, interleave2, lane, loadi, lreg, lregs_of, lregs_written,
                                 lut6, lut6_regs, ror8, setexp, sfpu_macro_for, tile_idx, transpose4)
from tinybh.kernel.emit import TileEmitter, assemble_tile_kernel, compile_tile_kernel
from tinybh.kernel.view import Layout, TILED, ROW_MAJOR
from tinybh.kernel.spec import Row, RowMajor, Spec, SRAM, Tile
from tinybh.kernel.dsl import (Broadcast, KernelDef, Reg, TileView, all_cores, barrier, coord, copy, core, fpu, full,
                               gmpool, grid, grid_2d, kernel, load, loop, mm, on, output, pack, partition, rect, reg,
                               scalar, sfpmacro, shard, sram, src_a, src_b)
