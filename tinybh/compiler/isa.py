"""ISA renderer base classes & virtual register helpers (used by rv32.py and regalloc.py)."""
from __future__ import annotations
import itertools
from tinybh.dtype import AddrSpace, DType
from tinybh.compiler.base import Renderer
from tinybh.ir.ops import Ops, PatternMatcher, UOp

def vreg(slot:int, dtype:DType, choices:tuple[UOp, ...]) -> UOp:
  return UOp(Ops.STACK, src=choices).after(UOp.param(slot, dtype, addrspace=AddrSpace.REG))

def regs(u:UOp, ren:ISARenderer) -> tuple[UOp, ...]:
  if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG: return (r,) if (r:=ren.regbuf_reg(u)) is not None else ()
  if u.op is not Ops.CALL: return ()
  src = u.body.src[0]
  ret = src.src if src.op is Ops.AFTER and src.src[1].op is not Ops.PARAM else (src,)
  return tuple(r.src[0] if r.op is Ops.CAST else r for r in ret)

def vdef(u:UOp, ren:ISARenderer) -> UOp|None:
  if u.op in {Ops.AFTER, Ops.BITCAST, Ops.CAST}: return vdef(u.src[0], ren)
  if not (operands:=regs(u, ren)): return None
  return operands[0].src[1] if operands[0].op is Ops.AFTER else operands[0] if operands[0].addrspace is AddrSpace.REG else None

def rdef(u:UOp, ren:ISARenderer) -> UOp|None:
  return p if (p:=vdef(u, ren)) in ren.physical_regs else None

def register_choices(u:UOp, ren:ISARenderer) -> dict[UOp, tuple[UOp, ...]]:
  operands, phys = regs(u, ren), ren.physical_regs
  return {p.src[1] if p.op is Ops.AFTER else p:(p.src[0].src if p.op is Ops.AFTER else (p,))
          for p in operands if p.op is Ops.AFTER or p in phys}

class LinearContext:
  def __init__(self, ren:ISARenderer, uops:list[UOp]):
    self.ren, self.stack_size = ren, 0
    self.vregs = itertools.count(min([0]+[p.arg.slot for u in uops for p in register_choices(u, ren)])-1, -1)
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]: return uops
  def assign_spill_slot(self, r:UOp) -> int: raise NotImplementedError("arch specific")
  def spill_class(self, r:UOp): return None

class ISARenderer(Renderer):
  pre_isel_matcher: PatternMatcher
  isel_matcher: PatternMatcher
  pre_regalloc_matcher: PatternMatcher
  post_regalloc_matcher: PatternMatcher
  linear_ctx_type: type[LinearContext] = LinearContext
  physical_regs: frozenset[UOp] = frozenset()

  def prepare_linear(self, lst:list[UOp]) -> list[UOp]:
    from tinybh.runtime.schedule import linearize_cleanups
    return linearize_cleanups(lst)

  def linearize(self, sink:UOp) -> list[UOp]:
    from tinybh.compiler.linearizer import linearize
    from tinybh.ir.match import line_rewrite
    from tinybh.compiler.regalloc import LinearScanRegallocContext, pm_regalloc_rewrite
    lst = self.prepare_linear(linearize(sink))
    ctx = self.linear_ctx_type(self, lst)
    lst = line_rewrite(lst, self.pre_regalloc_matcher, ctx)
    lst = line_rewrite(lst, pm_regalloc_rewrite, LinearScanRegallocContext(ctx, lst, self))
    return line_rewrite(ctx.insert_linearized(lst), self.post_regalloc_matcher, ctx)

  def regbuf_reg(self, x:UOp) -> UOp|None: raise NotImplementedError("arch specific")
  def is_two_address(self, x:UOp) -> bool: return False
  def choices_in(self, choices:dict[UOp, tuple[UOp, ...]], live:dict[UOp, list[int]], uops:list[UOp]) -> dict[UOp, tuple[UOp, ...]]:
    """The registers each virtual one can have, given where in uops it's live"""
    return choices
  def spill(self, spill_slot:int, x:UOp) -> UOp: raise NotImplementedError("arch specific")
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp: raise NotImplementedError("arch specific")
