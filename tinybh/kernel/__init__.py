"""Standalone zero-UOp Blackhole Kernel IR: Sym, View/Buf, TileIR/LaneExpr, and plain RV32/Tensix Asm."""
from tinybh.kernel.sym import Bin, Const, Sym, Var, Where, affine_add, affine_mul, sided, sym
from tinybh.kernel.view import Buf, View, tiled_view
from tinybh.kernel.ir import (DmaRead, DmaWrite, DstBcast, DstReduce, Elw, Exchange, FillDst, Gather, Group, Kernel,
                              LaneExpr, LBinary, LCast, LConst, LParam, LSf, LUnary, LWhere, Loop, Mvmul, Pack, RawRV32,
                              RawTensix, Send, SfpMacro, Sfpu, Share, UnpackToDst, When, ZeroDst, render_kernel)
from tinybh.kernel.asm import (A0, A1, A2, A3, A4, A5, A6, A7, ALLOC_GPR, CALL_SAFE, GP, GPR, PReg, RInst, RV32Builder,
                               S0, S1, SP, T0, T1, TP, VReg, ZERO, assemble_rv32, render_asm)
