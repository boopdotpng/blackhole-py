"""Hardware-explicit constructors for the five Tensix worker streams."""
from __future__ import annotations
from dataclasses import dataclass, replace
from enum import Enum
from functools import partialmethod, wraps
from math import prod
from tinybh.arch import FACE_COLS, FACE_ROWS, SRCA_MAX_FACES, SRCB_MAX_FACES
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.hw.tensix import Broadcast
from tinybh.kernel import lregs
from tinybh.kernel.ir import (_finish, Barrier, Copy, Elw, Fill, Gather, Group, LCast, LConst, LINK, LRef, LWhere, LaneExpr, MATH,
                              Mov, Mvmul, PACK, Pack, SRCA, SRCB, SfpMacro, Sfpu, Transpose, Unpack, as_faces, bind_lane,
                              face_shape, lane_key, lane_refs, scalar_views)
from tinybh.kernel.sym import Index, sym
from tinybh.kernel.topology import Remote, send_route
from tinybh.kernel.trace import _predicate, _trace
from tinybh.kernel.values import Dst, TileView, Value
from tinybh.kernel.validity import Validity, same
from tinybh.kernel.view import ROW_MAJOR, Spec, TILED, View, storage_shape

F32, BF16, F16, I32 = dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.i32

def _intrinsic(fn):
  """Give the public LReg primitives the same capture point as other SFPU arithmetic."""
  @wraps(fn)
  def trace(*args,**kwargs):
    result = fn(*args,**kwargs)
    return tuple(map(_finish,result)) if isinstance(result,tuple) else _finish(result)
  return trace

arecip, at, exexp, exman, lut6, ror8, setexp, transpose4 = map(_intrinsic, (
  lregs.arecip, lregs.at, lregs.exexp, lregs.exman, lregs.lut6, lregs.ror8, lregs.setexp, lregs.transpose4))

def _memory(x, space):
  if not isinstance(x,TileView) or x._view.space is not space:
    raise TypeError("expected a DRAM view" if space is AddrSpace.GLOBAL else "expected an L1 view")
  return x._snapshot()

def _l1(x): return _memory(x,AddrSpace.LOCAL)
def _dram(x): return _memory(x,AddrSpace.GLOBAL)

def _dst(x, *, write=False):
  if not isinstance(x,Dst if write else Value):
    raise TypeError("expected a mutable Dst handle" if write else "expected a Dst value")
  if write and x._view.regrouped: raise ValueError("an FPU or macro destination must have contiguous Dst faces. Use .set() to scatter rows")
  return x._snapshot()

def _allocate(spec, space, stages, at=None):
  if not isinstance(spec,Spec): raise TypeError("expected a tensor spec")
  spec.concrete({})
  return _trace().alloc(space,storage_shape(spec.shape,spec.dtype),spec.dtype,stages,at,spec.layout,
                        output=space is AddrSpace.GLOBAL,valid=spec.valid)

class _Dram:
  def alloc(self, spec):
    if isinstance(spec,Spec) and spec.space is not AddrSpace.GLOBAL: raise TypeError("dram.alloc expects a DRAM spec")
    return TileView(_allocate(spec,AddrSpace.GLOBAL,1))

class _L1:
  def alloc(self, spec, *, stages=None, at=None): return TileView(_allocate(spec,AddrSpace.LOCAL,stages,at))

class _Dst:
  def alloc(self, spec, fill=0, *, stages=None, at=None, thread=MATH):
    if not isinstance(spec,Spec) or spec.layout is not TILED: raise TypeError("dst.alloc expects a Tile or Row spec")
    spec.concrete({})
    v = _reserve(spec.shape,spec.dtype,spec.valid,stages,at)
    if fill is not None: _set(v,fill,thread)
    return Dst(v)

def _reserve(shape, dtype, valid=None, stages=None, at=None):
  if dtype not in (F32,BF16,F16,I32): raise ValueError("Dst requires f32, bf16, f16 or i32")
  if len(shape) < 2 or shape[-1] != FACE_COLS or shape[-2] not in FACE_ROWS: raise ValueError(f"invalid Dst shape {shape}")
  return _trace().alloc(AddrSpace.REG,shape,dtype,stages,at,valid=valid)

def scalar(buf_elem, *, clamp=None):
  v = _l1(buf_elem)
  if v.dtype not in (I32,dtypes.u32): raise TypeError("scalar requires a 32-bit L1 integer")
  x = Index(v._scalar())
  return x if clamp is None else x.clamp(*clamp)

class _Noc:
  def read(self, src, *, to=None, multicast=None, stages=None, where=None):
    v = _dram(src)
    if multicast is not None and not isinstance(multicast,Group): raise TypeError("multicast expects a group")
    if to is None:
      to = TileView(_trace().alloc(AddrSpace.LOCAL,v.shape,v.dtype,stages,layout=v.layout,valid=v.valid,
                                   value_range=v.buf.value_range if v.dtype is v.buf.dtype else None))
    elif stages is not None: raise ValueError("stages belongs to the existing destination")
    _trace().emit(Copy(_l1(to),v,multicast),where)
    return to

  def write(self, src, *, to, where=None): _trace().emit(Copy(_dram(to),_l1(src)),where)

  def send(self, src, *, to, peer, where=None):
    x, y = _l1(src), _l1(to)
    if isinstance(peer,Remote):
      _trace().emit(Copy(y,x,LINK,device=peer.device),where)
    else: _trace().emit(Copy(y,x,send_route(peer,where)))

  def gather(self, src, *, to, root, where=None):
    dest = sym(root)
    if where is not None: dest = _predicate(where).where(dest,0)
    _trace().emit(Copy(_l1(to),_l1(src),Gather(dest)))

  def broadcast(self, buf, *, group):
    if not isinstance(group,Group): raise TypeError("broadcast expects a group")
    v = _l1(buf)
    _trace().emit(Copy(v,v,group))

  def barrier(self, group):
    if not isinstance(group,Group): raise TypeError("barrier expects a group")
    _trace().emit(Barrier(group))

@dataclass(frozen=True, eq=False, slots=True)
class _Bank:
  bank: int
  shape: tuple[int,...]
  dtype: DType
  valid: Validity|None = None

  def use(self, bank):
    if self.bank != bank: raise TypeError("expected SrcA" if bank == SRCA else "expected SrcB")
    if _trace().banks.get(bank) is not self: raise ValueError("stale or block-local source bank")

  @property
  def T(self):
    self.use(SRCB)
    if prod(self.shape) != 256 or self.shape[-2:] != (16,16): raise ValueError("TRNSPSRCB needs one 16x16 SrcB face")
    return _stage(Transpose(),SRCB,self.shape,self.dtype,_transpose(self.valid,self.shape))

def _transpose(p,shape):
  return Validity(p.index,p.cols,p.rows).normalize(shape) if p else None

def _stage(op, bank, shape, dtype, valid):
  limit = SRCA_MAX_FACES if bank == SRCA else SRCB_MAX_FACES
  if shape[-2] not in FACE_ROWS or not 1 <= prod(shape[:-2]) <= limit: raise ValueError(f"source bank shape {shape} exceeds capacity")
  tr = _trace()
  tr.emit(op)
  tr.banks[bank] = b = _Bank(bank,shape,dtype,valid)
  return b

def _source(bank, x, transpose=False):
  if type(transpose) is not bool: raise TypeError("T must be bool")
  if isinstance(x,_Bank):
    if bank != SRCA or transpose: raise TypeError("unpack.a(b) moves SrcB to SrcA")
    x.use(SRCB)
    return _stage(Mov(SRCA,SRCB),bank,x.shape,x.dtype,x.valid)
  if isinstance(x,Value):
    if transpose: raise ValueError("unpack transpose requires L1")
    v = _dst(x)
    return _stage(Mov(bank,v),bank,v.shape,v.dtype,v.valid)
  v = as_faces(_l1(x))
  shape = face_shape(v)
  if transpose and shape[-2] != 16: raise ValueError("unpack transpose requires full faces")
  return _stage(Unpack(bank-1,v,transpose=transpose),bank,shape,v.dtype,_transpose(v.valid,shape) if transpose else v.valid)

def _broadcast(x, mode, row=0, height=16, *, stages=None, at=None):
  v, mode = _dst(x), Broadcast(mode)
  if mode is Broadcast.NONE or type(row) is not int or not 0 <= row < v.rows: raise ValueError("invalid Dst broadcast")
  if v.valid: raise ValueError("broadcast requires an unpadded source")
  shape = (*v.shape[:-2],height,16) if mode & 2 else v.shape
  out = _reserve(shape,v.dtype,stages=stages,at=at)
  _trace().emit(Mov(out,v,bcast=int(mode),row=row))
  return Value(out)

class _Unpack:
  def a(self, x, *, T=False): return _source(SRCA,x,T)
  def b(self, x): return _source(SRCB,x)
  def dst(self, x, *, T=False, bcast=None, row=0, stages=None, at=None):
    if type(T) is not bool: raise TypeError("T must be bool")
    if T:
      if isinstance(x,_Bank) or bcast is not None or row: raise ValueError("transpose into Dst requires an L1 face without broadcast")
      x = self.a(x,T=True)
    mode = Broadcast.NONE if bcast is None else Broadcast(bcast)
    if not isinstance(x,_Bank):
      v = as_faces(_l1(x))
      if mode and v.dtype is F32:
        return Dst(_broadcast(self.dst(x),mode,row,stages=stages,at=at)._view)
      if mode or row: x = self.b(x)
      elif v.dtype in (*dtypes.bfps,dtypes.fp8e4m3): x = self.a(x)
      else:
        out = _reserve(face_shape(v),v.dtype,v.valid,stages,at)
        _trace().emit(Unpack(0,v,out))
        return Dst(out)
    x.use(x.bank)
    if x.bank == SRCA and (row or mode): raise ValueError("broadcast needs SrcB")
    if x.valid and (mode or row): raise ValueError("broadcast requires an unpadded source")
    if type(row) is not int or not 0 <= row < x.shape[-2]: raise ValueError("invalid source row")
    shape = (*x.shape[:-2],16 if mode & 2 else 1 if row else x.shape[-2],16)
    dtype = F32 if x.dtype in dtypes.bfps else F16 if x.dtype is dtypes.fp8e4m3 else x.dtype
    out = _reserve(shape,dtype,x.valid,stages,at)
    _trace().emit(Mov(out,x.bank,bcast=int(mode),row=row))
    return Dst(out)

def _masked(v, p, fill, thread=MATH):
  """Materialize the consumer's identity *after* all pointwise operations."""
  from tinybh.kernel.lregs import tile_idx
  if not p or p.rows.vmin == v.rows and p.cols.vmin == 16: return v
  out = _reserve(v.shape,v.dtype)
  i,j = tile_idx()
  for k in range(v.faces):
    r,c = p.at(k)
    x,y = (a.reshape(-1,v.rows,16)[k] for a in (v,out)) if v.faces > 1 else (v,out)
    e = LRef(x,v.dtype)
    keep = []
    if r.vmin < v.rows: keep.append(i < r)
    if c.vmin < 16: keep.append(j < c)
    if keep:
      cond = keep[0] if len(keep) == 1 else keep[0] & keep[1]
      e = LWhere(cond,e,LConst(fill,v.dtype),v.dtype)
    _trace().emit(Sfpu(y,e,thread=thread))
  return out

def _sanitize(x, fill):
  # Move the currently selected bank through Dst. It may have been filled
  # from either a mutable value or a packed face with arbitrary spare bits.
  v = _dst(unpack.dst(x))
  _trace().emit(Mov(x.bank,_masked(v,x.valid,fill)))

def _cells(x):
  if x.valid: return [x.valid.at(i) for i in range(prod(x.shape[:-2]))]
  return [(sym(x.shape[-2]),sym(16))]*prod(x.shape[:-2])

def _operands(out, a, b, fidelity):
  if fidelity is not None and (type(fidelity) is not int or not 1 <= fidelity <= 4): raise ValueError("fidelity must be 1..4")
  if not isinstance(a,_Bank) or not isinstance(b,_Bank): raise TypeError("use unpack.a and unpack.b for FPU operands")
  a.use(SRCA)
  b.use(SRCB)
  return _dst(out,write=True)

class _Fpu:
  def mvmul(self, acc, b, a, *, fidelity=None, bcast=False):
    if type(bcast) is not bool: raise TypeError("mvmul bcast must be bool")
    v = _operands(acc,a,b,fidelity)
    if a.valid or b.valid or v.valid:
      aa,bb = _cells(a),_cells(b)
      if any(ar != bc for ar,_ in aa for _,bc in bb): raise ValueError("GEMM logical K extents differ")
      if _cells(v) != [(br,ac) for br,_ in bb for _,ac in aa]: raise ValueError("GEMM logical output extents differ")
      if any(ar.vmin < 16 for ar,_ in aa):
        _sanitize(a,0.)
        _sanitize(b,0.)
    _trace().emit(Mvmul(v,fidelity or 0,bcast=bcast))

  def gmpool(self, acc, a, b):
    v = _operands(acc,a,b,None)
    if a.valid or v.valid:
      if _cells(v) != [(sym(1),ac) for _,ac in _cells(a)]: raise ValueError("gmpool logical output extents differ")
      if a.valid and a.valid.rows.vmin < 16: _sanitize(a,float("-inf"))
    _trace().emit(Mvmul(v,pool=True))

  def _elw(self, op, out, a, b, *, acc=False, bcast=Broadcast.NONE, fidelity=None):
    if type(acc) is not bool: raise TypeError("acc must be bool")
    if op != "mul" and fidelity not in (None,1): raise ValueError("only mul has multiple fidelity phases")
    v = _operands(out,a,b,fidelity)
    if not same(v.valid,a.valid) or not same(v.valid,b.valid): raise ValueError("FPU elementwise logical extents differ")
    if op == "mul" and not acc: _set(v,0,MATH)
    _trace().emit(Elw(op,v,acc,int(Broadcast(bcast)),fidelity or 0))
  elwadd = partialmethod(_elw,"add")
  elwsub = partialmethod(_elw,"sub")
  elwmul = partialmethod(_elw,"mul")

dram, l1, dst = _Dram(), _L1(), _Dst()
noc, unpack, fpu = _Noc(), _Unpack(), _Fpu()

def _thread(thread):
  if type(thread) is not int or thread not in (MATH,PACK): raise ValueError("SFPU thread must be MATH or PACK")
  return thread

def _pointwise(expr, to=None, thread=MATH):
  """Eager SSA. Each operand is a snapshot at this program point, before any later writes."""
  refs = [v for v in lane_refs(expr) if isinstance(v,View)]
  if to is None:
    shape = max((v.shape for v in refs),key=lambda s:prod(s[:-2]),default=(1,16))
    shape = (*shape[:-2],max((v.rows for v in refs),default=1),16)
    dtype = expr.dtype
    if dtype is dtypes.bool: dtype = I32
    if dtype in (BF16,F16) and not isinstance(expr,LCast) and getattr(expr,"op",None) != "stoch_round": dtype = F32
    valid = next((p for v in refs if (p := v.valid)),None)
    if valid and valid.index.hi+1 != prod(shape[:-2]): raise ValueError("cannot broadcast mismatched logical extents")
    out = _reserve(shape,dtype,valid)
  else:
    out, dtype = to, to.dtype
    if dtypes.is_float(dtype) != dtypes.is_float(expr.dtype): expr = LCast(expr,dtype)
  mapped = {}
  for v in refs:
    if v.valid and not same(v.valid,out.valid): raise ValueError("SFPU logical extents differ")
    if v.faces not in (1,out.faces) or v.rows not in (1,out.rows):
      raise ValueError(f"incompatible SFPU shapes {v.shape} and {out.shape}")
    if v.rows == 1 and out.rows > 1:
      mapped[v] = _broadcast(Value(v),Broadcast.ROW,height=out.rows)._as_lane()
  if mapped: expr,_ = bind_lane(expr,transform=lambda x:replace(mapped[x.ref],dtype=x.dtype) if x.ref in mapped else x)
  _trace().emit(Sfpu(out,expr,thread=_thread(thread),virtual=to is None))
  return Value(out,dtypes.bool if expr.dtype is dtypes.bool else dtype)

def _expression(expr):
  refs = lane_refs(expr)
  # A lane/index-only formula takes its iteration shape from its first real operand.
  if not any(isinstance(v,View) or any(scalar_views(v)) for v in refs): return expr
  if getattr(expr,"op",None) == "stoch_round": return _pointwise(expr)
  cse, k = _trace().cse, lane_key(expr)
  if k not in cse: cse[k] = _pointwise(expr)
  return cse[k]

def _set(v, value, thread):
  if v.dtype is not v.buf.dtype: raise ValueError("a reinterpreted Dst view is read-only")
  if type(value) in (int,float):
    if dtypes.is_int(v.dtype) and (type(value) is not int or not -2**31 <= value < 2**31):
      raise ValueError("expected a signed integer fill")
    _trace().emit(Fill(v,value,_thread(thread)))
  else: _pointwise(LConst(0.,v.dtype)._wrap(value),v,thread)

class _Axis(Enum):
  ROWS = "rows"
  COLS = "cols"

rows, cols = _Axis

def _reduce(op, x, *, over, thread=MATH):
  v = _dst(x)
  rank = v.ndim-2
  axes = tuple(range(rank))+(rows,cols) if over is all else over if isinstance(over,tuple) else (over,)
  selected = set()
  for a in axes:
    if a is rows: i = rank
    elif a is cols: i = rank+1
    elif type(a) is int and -rank <= a < rank: i = a % rank
    else: raise ValueError("invalid reduction axes. Use tile axes, rows, cols or all")
    if i in selected: raise ValueError("duplicate reduction axes")
    selected.add(i)
  if not selected: raise ValueError("empty reduction axes")
  dims = tuple(n for i,n in enumerate(v.shape[:-2]) if i not in selected)
  height = 1 if rank in selected else v.rows
  shape = (*dims,height,16)
  valid = v.valid.reduce(v.shape,selected,shape) if v.valid else None
  if v.valid:
    identity = 0 if op == "add" else float("-inf") if dtypes.is_float(v.dtype) else -2**31
    v = _masked(v,v.valid,identity,_thread(thread))
  out = _reserve(shape,F32 if dtypes.is_float(v.dtype) else I32,valid)
  _trace().emit(Sfpu(out,LRef(v,v.dtype),thread=_thread(thread),reduce=op,axis=tuple(sorted(selected))))
  return Value(out)

class _Sfpu:
  def sum(self, x, *, over, thread=MATH): return _reduce("add",x,over=over,thread=thread)
  def max(self, x, *, over, thread=MATH): return _reduce("max",x,over=over,thread=thread)
  def macro(self, x, words, *, templates=(), seqs=(), setup=(), store_format=0, span=1, spec=None, thread=MATH):
    v = _dst(x,write=True)
    _trace().emit(SfpMacro(v,(v,),tuple(map(int,words)),tuple(map(int,templates)),tuple(seqs),
                           tuple(map(int,setup)),store_format,_thread(thread),span,spec._as_lane() if spec is not None else None))

sfpu = _Sfpu()

def pack(val, *, to=None, dtype=None, layout=None, add=False, relu=False, stages=None, where=None, mask=None, fill=None):
  if to is not None and any(x is not None for x in (dtype,layout,stages)):
    raise ValueError("dtype, layout and stages belong to the destination")
  if to is None and (where is not None or add is not False): raise ValueError("predication and accumulation need an existing L1 destination")
  if isinstance(add,Index): add = _predicate(add)
  elif type(add) is not bool: raise TypeError("pack add= requires bool or an index predicate")
  if isinstance(val,LaneExpr) and not isinstance(val,TileView): val = _pointwise(val)
  x = _dst(val)
  valid = _l1(to).valid if to is not None else x.valid
  if valid and x.valid and not same(valid,x.valid): raise ValueError("pack logical extents differ")
  edges = valid or x.valid
  if edges and (mask is not None or fill not in (None,0)): raise ValueError("pack mask conflicts with logical extents")
  r,c = mask if mask is not None else (16,16)
  if any(type(k) is not int or not 1 <= k <= 16 for k in (r,c)): raise ValueError("mask extents must be 1..16")
  if type(relu) is not bool and not (isinstance(relu, tuple) and len(relu) == 2 and relu[0] in ("min","max")
                                    and type(relu[1]) in (int,float) and 0 <= relu[1] < float("inf")):
    raise ValueError('relu must be bool, ("min", threshold), or ("max", threshold) with a nonnegative threshold')
  if to is None:
    dtype = dtype or x.dtype
    if layout is ROW_MAJOR and dtype in dtypes.bfps: raise ValueError("BFP requires tiled storage")
    width = x.shape[-3] if x.ndim >= 3 else 1
    shape = (x.rows*(x.faces//width),width*FACE_COLS) if layout is ROW_MAJOR else storage_shape(x.shape,dtype)
    out = _trace().alloc(AddrSpace.LOCAL,shape,dtype,stages,layout=layout or TILED,valid=None if layout is ROW_MAJOR else valid)
  else: out = _l1(to)
  if out.dtype is dtypes.fp8e4m3 and x.dtype in (F32,BF16):
    x = _dst(val.cast(F16))
  if fill is None: fill = 0.
  if edges:
    if edges.index.hi+1 != x.faces: raise ValueError("pack logical face count mismatch")
    if edges.rows.is_const and edges.cols.is_const:
      r,c = int(edges.rows),int(edges.cols)
    else:
      x = _masked(x,edges,0)

  # UNTILIZE handles a single row of faces per instruction sequence.
  if out.layout is ROW_MAJOR and out.ndim == 2 and out.shape[0] > x.rows:
    height,width = out.shape
    if height % x.rows or width % FACE_COLS or out.numel != x.numel: raise ValueError("invalid row-major pack shape")
    groups = height//x.rows
    src = x.reshape(groups,width//FACE_COLS,x.rows,FACE_COLS)
    for i in range(groups):
      _trace().emit(Pack(as_faces(out[i*x.rows:(i+1)*x.rows]),src[i],relu,add,c,fill,r),where)
  else: _trace().emit(Pack(as_faces(out),x,relu,add,c,fill,r),where)
  if to is None: return TileView(out)
