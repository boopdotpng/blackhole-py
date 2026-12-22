from __future__ import annotations
from dataclasses import dataclass, replace
from tinybh.ir.ops import Ops, UOp, sint, ssimplify, GroupOp
from tinybh.dtype import DType

# an access takes its dtype from the buffer it indexes, so accessing at another dtype restates the storage on the buffer that owns it
def with_storage(x:UOp, dt:DType) -> UOp:
  if x.op in GroupOp.Defines: return x.replace(arg=replace(x.arg, dtype=dt))
  # a pointer BITCAST is a view that owns its dtype, so the storage is restated on the view and keeps the size and offset below
  if x.op is Ops.BITCAST: return x.replace(arg=dt)
  return x.replace(src=(with_storage(x.src[0], dt),)+x.src[1:])

@dataclass(frozen=True)
class Estimates:
  # number of FLOPS used in the Kernel
  ops:sint = 0
  # bytes accessed in loads and stores
  lds:sint = 0
  # total bytes accessed, counting only once for bytes that are accessed multiple times
  mem:sint = 0
  def __add__(self, o:Estimates): return Estimates(self.ops + o.ops, self.lds + o.lds, self.mem + o.mem)
  def simplify(self): return Estimates(ssimplify(self.ops), ssimplify(self.lds), ssimplify(self.mem))

class Renderer:
  def __init__(self, name:str="TT"): self.name = name
