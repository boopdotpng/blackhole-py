"""The TT backend: a tiled kernel (the B form: tile.tile's output, or a traced @bh.kernel) -> one program per core of a
Tensix worker -> RV32IM + Tensix images.

  1. Instruction selection (Builder): the kernel graph -> one graph of TT instructions (ttops.py) for the whole worker,
     each a UOp whose src0 is the graph op it implements. Every tile STORE becomes its pipeline:
       each load   DRAM_TO_L1 (BRISC), UNPACK into Dst (TRISC0; 16-bit and block formats: UNPACK_SRCA, SRCA_TO_DST)
       the math    SFPU_* on Dst (TRISC1)
       the store   PACK with the edge mask on a partial last column tile (TRISC2), L1_TO_DRAM (NCRISC)
     The instructions are chained in program order (NOOP operands); LOOP ranges and a condition on the core alone (the
     last core's tiles) become RANGE / END and IF / ENDIF in that chain. Scalars (index math, core ids, loop bounds)
     stay the graph's own UOps.
  2. The split (split): the worker graph -> one graph per core. Each instruction goes to its core; a value crossing
     cores gets an L1 ring (RING_RESERVE / RING_PUSH on the producer, RING_WAIT / RING_POP on the consumer) or, between
     TRISCs, the Dst handoff (semaphores 0..2, stalls); loops and ifs a core has no work in are dropped. Each core's
     graph holds only the scalars its instructions use.
  3. Per core: tinygrad's linearize, then the emitters. decode() turns the linear UOps into the emitters' op records
     (mops.py), Dst slots and L1 rings are allocated (alloc.py), and rv / noc / tensix / sfpu emit the images.

Tiles are T(8) / T(16) (rows x 16 columns). Not yet: reductions, selects, matmul, DMA pipelining, multicast."""
from __future__ import annotations
import math
from tinygrad.codegen.late.linearizer import linearize
from tinygrad.dtype import AddrSpace, dtypes as tdt
from tinygrad.uop.ops import AxisType, Ops, UOp
from .. import fw
from ..dtype import DType, dtypes
from . import alloc, isa, mops, noc, rv, sfpu, tensix
from .ttops import CORE, MATH, Ring, TTOps, code, imm, is_tt, operands, src0, tt, value
from .uir import Arg, BlockDType

FROM_TG: dict = {tdt.bfloat16: dtypes.bf16, tdt.float32: dtypes.fp32, tdt.half: dtypes.fp16, tdt.int32: dtypes.i32, tdt.uint32: dtypes.u32}
_LOG2E = 1.4426950408889634
_SFPU = {Ops.ADD: TTOps.SFPU_ADD, Ops.SUB: TTOps.SFPU_SUB, Ops.MUL: TTOps.SFPU_MUL, Ops.MAX: TTOps.SFPU_MAX}

def storage(d) -> DType:
  if isinstance(d, BlockDType): return {"bfp8_b": dtypes.bfp8, "bfp4_b": dtypes.bfp4}[d.name]
  return FROM_TG[d]

def _param(u: UOp) -> UOp:
  """The kernel argument (PARAM) an instruction's src0 (an INDEX, or a STORE through one) touches."""
  ix = u.src[0] if u.op is Ops.STORE else u
  assert ix.op is Ops.INDEX and ix.src[0].op is Ops.PARAM, f"no argument behind {u.op}"
  return ix.src[0]

# ---- 1. instruction selection ----

class Builder:
  """The worker's instruction graph from a tiled kernel: `self.last` is the end of the program-order chain."""
  def __init__(self, args: dict[int, Arg]):
    self.args = args
    self.last: UOp | None = None

  def ins(self, op: TTOps, s0: UOp | None, *ops: UOp) -> UOp:
    self.last = tt(op, s0, *ops, after=(self.last,) if self.last is not None else ())
    return self.last

  # ---- effects ----
  def effect(self, u: UOp):
    if u.op is Ops.END:
      loops = sorted((r for r in u.src[1:] if r.op is Ops.RANGE and r.arg[0] is not AxisType.UPCAST), key=lambda r: r.arg[1])
      before, opened, smap = self.last, [], {}
      for r in loops:   # each RANGE after what precedes it, so nothing before the loop lands in it
        bound = r.src[0].substitute(smap)
        rw = r.replace(src=(bound.after(self.last) if self.last is not None else bound,))
        smap[r] = self.last = rw
        opened.append(rw)
      self.effect(u.src[0].substitute(smap) if smap else u.src[0])
      if opened and self.last is opened[-1]: self.last = before   # no work in the loop
      else:
        for rw in reversed(opened): self.last = UOp(Ops.END, src=(self.last, rw))
    elif u.op is Ops.AFTER:
      for s in u.src: self.effect(s)
    elif u.op is Ops.STACK and not u.src: pass
    elif u.op is Ops.STORE: self.tile_store(u)
    else: raise NotImplementedError(f"effect {u.op}")

  def _tile(self, ix: UOp) -> tuple[Arg, UOp, UOp | None, UOp | None, list[UOp]]:
    """An INDEX into an argument: (arg, the index of its tile's first element, its row range, its column range, its
    conditions)."""
    arg = self.args[ix.src[0].arg.slot]
    idx, valid = ix.src[1].get_idx(), ix.src[1].get_valid()
    ups = [r for r in idx.toposort() if r.op is Ops.RANGE and r.arg[0] is AxisType.UPCAST]
    cols = arg.shape[-1]
    zero = {r: r.const_like(0) for r in ups}
    base = idx.substitute(zero).simplify()
    rr = cr = None
    for r in ups:
      step = (idx.substitute({**zero, r: r.const_like(1)}) - base).simplify()
      if step.op is not Ops.CONST: raise NotImplementedError(f"{arg.name}: a tile dim with stride {step}")
      if step.arg == 1: cr = r
      elif step.arg == cols: rr = r
      else: raise NotImplementedError(f"{arg.name}: a tile dim with stride {step.arg} (columns {cols})")
    conds = [] if valid.op is Ops.CONST else _terms(valid)
    return arg, base, rr, cr, conds

  def _tile_offset(self, arg: Arg, base: UOp, rr: UOp | None, cr: UOp | None) -> tuple[UOp, UOp, int, int, int]:
    """(byte offset of the first tile, its column tile index, tiles across, faces, bytes) of a block starting at `base`."""
    lay, cols = arg.layout, arg.shape[-1]
    th = lay.rows
    if rr is not None and rr.src[0].arg != th: raise NotImplementedError(f"{arg.name}: blocks of {rr.src[0].arg} rows in T({th}) tiles")
    w = (cr.src[0].arg // 16) if cr is not None else 1
    row0, col0 = (base // cols).simplify(), (base % cols).simplify()
    if (row0 % th).simplify().op is not Ops.CONST or (row0 % th).simplify().arg != 0 or (col0 % 16).simplify().arg != 0:
      raise NotImplementedError(f"{arg.name}: a block not on a tile boundary ({row0}, {col0})")
    tiles_c = -(-cols // 16)
    rt, ct = (row0 // th).simplify(), (col0 // 16).simplify()
    tb = lay.elems * arg.dtype.itemsize if arg.dtype not in (dtypes.bfp8, dtypes.bfp4) else arg.dtype.tile_bytes * lay.elems // 1024
    return (rt * tiles_c + ct) * tb, ct, w, w * th // 8, w * lay.elems * arg.dtype.itemsize

  def tile_store(self, st: UOp):
    arg, base, rr, cr, conds = self._tile(st.src[0])
    core_conds = [c for c in conds if not _uses_upcast(c)]   # this core has no tile here: skip the whole pipeline
    if core_conds:
      ifu = UOp(Ops.IF, src=(_and(core_conds), *((self.last,) if self.last is not None else ())))
      before, self.last = self.last, ifu
    off, ct, w, faces, nbytes = self._tile_offset(arg, base, rr, cr)
    v = st.src[1]
    if v.op is Ops.CAST: v = v.src[0]
    d = self.value(v, faces, {})
    if not isinstance(d, UOp): d = self.ins(TTOps.SFPU_FILL, v, imm(faces))   # a constant stored: put it in Dst
    edge: UOp = imm(-1)
    if (r := arg.shape[-1] % 16):
      m, tiles_c = (1 << r) - 1, -(-arg.shape[-1] // 16)
      if ct.op is Ops.CONST: edge = imm(m if ct.arg + w == tiles_c else -1)
      else:   # m on the last column tile, else every column
        last = UOp(Ops.CMPEQ, (ct + w, ct.const_like(tiles_c))).cast(ct.dtype)
        edge = UOp(Ops.XOR, (UOp(Ops.MUL, (last, ct.const_like(0xFFFF ^ m))), ct.const_like(0xFFFF)))
    p = self.ins(TTOps.PACK, st, d, imm(faces), edge, imm(nbytes))
    self.ins(TTOps.L1_TO_DRAM, st, p, off, imm(nbytes))
    if core_conds:
      if self.last is ifu: self.last = before
      else: self.last = UOp(Ops.ENDIF, src=(ifu, self.last))

  def value(self, u: UOp, faces: int, memo: dict) -> UOp | float:
    """A tile value in Dst (the instruction making it) or a Python constant, emitting the loads and math that make it."""
    if u in memo: return memo[u]
    if u.op is Ops.CONST: out: UOp | float = float(u.arg)
    elif u.op is Ops.CAST: out = self.value(u.src[0], faces, memo)   # widening on load / narrowing on pack: the formats
    elif u.op is Ops.INDEX: out = self.tile_load(u, faces)
    elif u.op in _SFPU:
      a, b = self.value(u.src[0], faces, memo), self.value(u.src[1], faces, memo)
      op = _SFPU[u.op]
      if not isinstance(a, UOp):
        if op is TTOps.SFPU_SUB:   # c - x = -x + c
          a, b, op = self.ins(TTOps.SFPU_NEG, UOp(Ops.NEG, (u.src[1],)), b, imm(faces)), a, TTOps.SFPU_ADD
        else: a, b = b, a
      out = self.ins(op, u, a, b if isinstance(b, UOp) else imm(b), imm(faces))
    elif u.op is Ops.EXP2:
      x = u.src[0]   # exp2(x * log2 e) = exp(x)
      if x.op is Ops.MUL and x.src[1].op is Ops.CONST and abs(x.src[1].arg - _LOG2E) < 1e-12: src = self.value(x.src[0], faces, memo)
      else: src = self.ins(TTOps.SFPU_MUL, x * math.log(2), self.value(x, faces, memo), imm(math.log(2)), imm(faces))
      out = self.ins(TTOps.SFPU_EXP, u, src, imm(faces))
    elif u.op in (Ops.RECIP, Ops.SQRT, Ops.NEG):
      if u.op is Ops.RECIP and u.src[0].op is Ops.SQRT: op, x = TTOps.SFPU_RSQRT, u.src[0].src[0]
      else: op, x = {Ops.RECIP: TTOps.SFPU_RECIP, Ops.SQRT: TTOps.SFPU_SQRT, Ops.NEG: TTOps.SFPU_NEG}[u.op], u.src[0]
      out = self.ins(op, u, self.value(x, faces, memo), imm(faces))
    else: raise NotImplementedError(f"tile value {u.op}")
    memo[u] = out
    return out

  def tile_load(self, ix: UOp, faces: int) -> UOp:
    arg, base, rr, cr, _ = self._tile(ix)
    off, _, _, f, nbytes = self._tile_offset(arg, base, rr, cr)
    if f != faces: raise NotImplementedError(f"{arg.name}: a {f}-face block in a {faces}-face tile")
    t = self.ins(TTOps.DRAM_TO_L1, ix, off, imm(nbytes))
    if arg.dtype in (dtypes.fp32, dtypes.i32, dtypes.u32): return self.ins(TTOps.UNPACK, ix, t, imm(faces))
    return self.ins(TTOps.SRCA_TO_DST, ix, self.ins(TTOps.UNPACK_SRCA, ix, t, imm(faces)), imm(faces))   # 16-bit / block: via SrcA

def _terms(c: UOp) -> list[UOp]: return _terms(c.src[0]) + _terms(c.src[1]) if c.op is Ops.AND else [c]
def _and(cs: list[UOp]) -> UOp:
  out = cs[0]
  for c in cs[1:]: out = out & c
  return out
def _uses_upcast(u: UOp) -> bool: return any(r.op is Ops.RANGE and r.arg[0] is AxisType.UPCAST for r in u.toposort())

# ---- 2. the split per core ----

_S, _W = isa.Stall, isa.Wait
L1_VALUES = (TTOps.DRAM_TO_L1, TTOps.PACK)   # instructions whose value is a tile in an L1 ring slot

class Split:
  """The worker graph -> one graph per core, walking the worker's program order. Between the TRISCs, the Dst handoff:
  semaphore 0 (math -> unpack: Dst free to unpack into), 2 (unpack -> math: unpacked), 1 (math -> pack: computed, and
  pack -> math: packed); consecutive unpacks into Dst share one handoff (`pending`), and `dirty` (math wrote Dst since
  the last handoff) and `unit` (the last of FPU / SFPU) say which waits and stalls are still needed."""
  def __init__(self, args: dict[int, Arg]):
    self.args = args
    self.last: dict[mops.Role, UOp | None] = {r: None for r in mops.ROLES}
    self.new: dict[UOp, UOp] = {}                         # worker instruction -> its copy on its core
    self.subst: dict[mops.Role, dict[UOp, UOp]] = {r: {} for r in mops.ROLES}   # worker RANGE -> the core's RANGE
    self.rings: dict[UOp, Ring] = {}                      # ring PARAM -> its shape and ends
    self.ring_of: dict[UOp, UOp] = {}                     # worker instruction with an L1 value -> its ring
    self.origin: dict[UOp, UOp] = {}                      # RECV on a core -> the worker instruction it receives
    self.unit: str | None = None
    self.dirty = self.pending = False

  def ins(self, role: mops.Role, op: TTOps, s0: UOp | None, *ops: UOp) -> UOp:
    last = self.last[role]
    self.last[role] = u = tt(op, s0, *ops, after=(last,) if last is not None else ())
    return u
  def sem(self, role: mops.Role, op: TTOps, n: int, stall: int = 0): self.ins(role, op, None, imm(n), imm(int(stall)))
  def stall(self, role: mops.Role, stall: int, wait: int): self.ins(role, TTOps.STALL, None, imm(int(stall)), imm(int(wait)))

  def finish_unpack(self):
    if self.pending:
      self.stall("trisc0", _S.SYNC, _W.UNPACK0); self.sem("trisc0", TTOps.SEM_POST, 2)
      self.sem("trisc1", TTOps.SEM_WAIT_ZERO, 2, _S.MATH | _S.SFPU | _S.SYNC); self.sem("trisc1", TTOps.SEM_GET, 2)
      self.pending = False

  def run(self, worker: UOp) -> dict[mops.Role, UOp]:
    frames: list[tuple] = []
    for u in linearize(worker):
      if u.op is Ops.RANGE:
        self.finish_unpack(); self.dirty, self.unit = False, "unknown"
        frames.append(("loop", u, dict(self.last)))
        bound = u.src[0].src[0] if u.src[0].op is Ops.AFTER else u.src[0]
        for r in mops.ROLES:
          b = bound.substitute(self.subst[r])
          self.last[r] = self.subst[r][u] = u.replace(src=(b.after(self.last[r]) if self.last[r] is not None else b,))
      elif u.op is Ops.END:
        self.finish_unpack(); self.dirty, self.unit = False, "unknown"
        _, rw, before = frames.pop()
        for r in mops.ROLES:
          rc = self.subst[r][rw]
          self.last[r] = before[r] if self.last[r] is rc else UOp(Ops.END, src=(self.last[r], rc))
      elif u.op is Ops.IF:
        self.finish_unpack()
        frames.append(("if", u, dict(self.last), self.unit, self.dirty))
        for r in mops.ROLES:
          c = u.src[0].substitute(self.subst[r])
          self.last[r] = self.subst[r][u] = UOp(Ops.IF, src=(c, *((self.last[r],) if self.last[r] is not None else ())))
      elif u.op is Ops.ENDIF:
        self.finish_unpack()
        _, iw, before, _, d_in = frames.pop()
        self.unit, self.dirty = "unknown", self.dirty and d_in
        for r in mops.ROLES:
          ic = self.subst[r][iw]
          self.last[r] = before[r] if self.last[r] is ic else UOp(Ops.ENDIF, src=(ic, self.last[r]))
      elif is_tt(u): self.emit(u)
    return {r: UOp.sink(self.last[r]) for r in mops.ROLES if self.last[r] is not None}

  def operand(self, role: mops.Role, o: UOp) -> UOp:
    """A worker instruction's operand as seen on `role`: its own instructions, the ring slot or the value received from
    another core, or a scalar with the core's own RANGEs."""
    if not is_tt(o): return o.substitute(self.subst[role]) if self.subst[role] else o
    if CORE[code(o)] == role: return self.new[o]
    if code(o) in L1_VALUES: return self.ins(role, TTOps.RING_WAIT, None, self.ring_of[o])
    recv = tt(TTOps.RECV, src0(o), imm(len(self.origin)))   # a Dst / SrcA value from another TRISC
    self.origin[recv] = o
    return recv

  def emit(self, u: UOp):
    k, role = code(u), CORE[code(u)]
    def put(*extra: UOp) -> UOp:
      self.new[u] = v = self.ins(role, k, src0(u), *ops, *extra)
      return v
    if k in L1_VALUES:   # the producer of a ring: reserve a slot, fill it, publish it
      nbytes = int(value(operands(u)[-1]))
      ring = UOp.param(len(self.rings), tdt.uint8, nbytes, addrspace=AddrSpace.LOCAL, name=f"l1_{len(self.rings)}")
      cons = "trisc0" if k is TTOps.DRAM_TO_L1 else "ncrisc"
      self.rings[ring] = Ring(f"l1_{len(self.rings)}", nbytes, self.args[_param(src0(u)).arg.slot].dtype, role, cons)
      self.ring_of[u] = ring
    if k is TTOps.DRAM_TO_L1:
      ops = tuple(self.operand(role, o) for o in operands(u))
      slot = self.ins(role, TTOps.RING_RESERVE, None, ring)
      put(slot); self.ins(role, TTOps.RING_PUSH, None, ring)
    elif k in (TTOps.UNPACK, TTOps.UNPACK_SRCA):
      ops = tuple(self.operand(role, o) for o in operands(u))   # RING_WAIT for the tile
      if k is TTOps.UNPACK_SRCA: self.stall("trisc0", _S.UNPACK, _W.SRCA_CLR)
      else:
        if self.dirty:
          self.stall("trisc1", _S.SYNC, _W.MATH | _W.SFPU); self.sem("trisc1", TTOps.SEM_POST, 0)
          self.sem("trisc0", TTOps.SEM_WAIT_ZERO, 0, _S.UNPACK | _S.SYNC); self.sem("trisc0", TTOps.SEM_GET, 0)
          self.dirty = False
        elif not self.pending:
          self.stall("trisc1", _S.SYNC, _W.MATH | _W.SFPU); self.sem("trisc1", TTOps.SEM_WAIT_MAX, 1, _S.MATH | _S.SFPU | _S.SYNC)
          self.sem("trisc1", TTOps.SEM_POST, 0)
          self.sem("trisc0", TTOps.SEM_WAIT_ZERO, 0, _S.UNPACK | _S.SYNC); self.sem("trisc0", TTOps.SEM_GET, 0)
      put()
      if k is TTOps.UNPACK: self.pending = True
      self.stall("trisc0", _S.SYNC, _W.UNPACK0 | _W.UNPACK1); self.ins("trisc0", TTOps.DRAIN, None)
      self.ins("trisc0", TTOps.RING_POP, None, self.ring_of[operands(u)[0]])
    elif k in MATH:
      if not self.dirty: self.sem("trisc1", TTOps.SEM_WAIT_MAX, 1, _S.MATH | _S.SFPU | _S.SYNC)
      self.finish_unpack()
      unit = "fpu" if k is TTOps.SRCA_TO_DST else "sfpu"
      if self.unit is not None and self.unit != unit:
        if unit == "sfpu": self.stall("trisc1", _S.SFPU, _W.MATH)
        else: self.stall("trisc1", _S.MATH, _W.SFPU)
      self.unit = unit
      ops = tuple(self.operand(role, o) for o in operands(u))
      if k is TTOps.SRCA_TO_DST:
        self.stall("trisc1", _S.MATH, _W.SRCA_VLD); put(); self.ins("trisc1", TTOps.RELEASE_SRCA, None)
      else: put()
      self.dirty = True
    elif k is TTOps.PACK:
      self.finish_unpack()
      slot = self.ins(role, TTOps.RING_RESERVE, None, ring)
      self.stall("trisc1", _S.SYNC, _W.MATH | _W.SFPU)
      if not self.dirty: self.sem("trisc1", TTOps.SEM_WAIT_MAX, 1, _S.MATH | _S.SFPU | _S.SYNC)
      self.sem("trisc1", TTOps.SEM_POST, 1)
      self.dirty = False
      self.sem("trisc2", TTOps.SEM_WAIT_ZERO, 1, _S.TDMA | _S.PACK | _S.SYNC)
      ops = tuple(self.operand(role, o) for o in operands(u))
      put(slot)
      self.stall("trisc2", _S.SYNC, _W.PACK0); self.sem("trisc2", TTOps.SEM_GET, 1)
      self.ins("trisc2", TTOps.DRAIN, None); self.ins("trisc2", TTOps.RING_PUSH, None, ring)
    elif k is TTOps.L1_TO_DRAM:
      ops = tuple(self.operand(role, o) for o in operands(u))   # RING_WAIT for the packed tile first
      put()
      self.ins(role, TTOps.RING_POP, None, self.ring_of[operands(u)[0]])
    else: raise NotImplementedError(f"split {k}")

def split(worker: UOp, args: dict[int, Arg]) -> tuple[dict[mops.Role, UOp], Split]:
  s = Split(args)
  return s.run(worker), s

# ---- 3. per core: the emitters' op records ----

_SBIN = {Ops.ADD: "add", Ops.SUB: "sub", Ops.MUL: "mul", Ops.AND: "and", Ops.OR: "or", Ops.XOR: "xor", Ops.SHL: "shl",
         Ops.SHR: "shr", Ops.CMPLT: "lt", Ops.CMPNE: "ne", Ops.CMPEQ: "eq"}
_CORE = {"core_id": "id", "core_x": "x", "core_y": "y"}
_VBIN = {TTOps.SFPU_ADD: mops.VecBin.ADD, TTOps.SFPU_SUB: mops.VecBin.SUB, TTOps.SFPU_MUL: mops.VecBin.MUL, TTOps.SFPU_MAX: mops.VecBin.MAX}
_VUN = {TTOps.SFPU_NEG: mops.VecUnary.NEG, TTOps.SFPU_EXP: mops.VecUnary.EXP, TTOps.SFPU_RECIP: mops.VecUnary.RCP,
        TTOps.SFPU_SQRT: mops.VecUnary.SQRT, TTOps.SFPU_RSQRT: mops.VecUnary.RSQRT}
_SEM = {TTOps.SEM_POST: "post", TTOps.SEM_GET: "get", TTOps.SEM_WAIT_ZERO: "wait_zero", TTOps.SEM_WAIT_MAX: "wait_max"}
_RING = {TTOps.RING_RESERVE: "reserve", TTOps.RING_PUSH: "push", TTOps.RING_WAIT: "wait", TTOps.RING_POP: "pop"}

def _flag_names(v: int, flags) -> str: return "|".join(f.name.lower() for f in flags if f.bit_count() == 1 and v & f)

class Decoder:
  """Linear per-core UOps -> the emitters' op records (mops), with the worker's Dst values and the split's rings."""
  def __init__(self, args: dict[int, Arg], params: dict[int, mops.Param], s: Split):
    self.args, self.params, self.origin = args, params, s.origin
    self.l1 = {p: mops.L1Buf(r.name, r.nbytes, r.depth, dtype=r.dtype) for p, r in s.rings.items()}
    self.dst: dict[UOp, mops.DstBuf] = {}            # worker instruction -> its Dst value
    self.worker = {v: w for w, v in s.new.items()}   # core instruction -> worker instruction
    self._n = 0

  def _new(self, name: str = "") -> mops.SVal:
    self._n += 1
    return mops.SVal(self._n, name or f"s{self._n}")

  def decode(self, lin: list[UOp], role: mops.Role | None) -> list:
    """`role` None: the worker program, decoded for Dst liveness only."""
    sv: dict[UOp, mops.Scalar] = {}
    body: list = []
    stack: list[list] = [body]
    def S(u: UOp) -> mops.Scalar: return sv[u]
    def sbin(op: str, a: mops.Scalar, b: mops.Scalar) -> mops.Scalar:
      if isinstance(a, int) and isinstance(b, int): return _fold(op, a, b)
      d = self._new(); stack[-1].append(mops.SBin(d, op, a, b)); return d
    def dst(u: UOp, faces: int | None = None) -> mops.DstBuf:
      w = self.origin[u] if u in self.origin else self.worker.get(u, u)
      if w not in self.dst: self.dst[w] = mops.DstBuf(f"d_{len(self.dst)}", faces)
      return self.dst[w]
    for u in lin:
      if u.op in (Ops.SINK, Ops.NOOP): continue
      if u.op is Ops.CONST: sv[u] = u.arg if isinstance(u.arg, int) else 0   # float immediates are read where used
      elif u.op in (Ops.CAST, Ops.AFTER): sv[u] = sv[u.src[0]]
      elif u.op is Ops.SPECIAL:
        d = self._new(u.arg); stack[-1].append(mops.SCore(d, _CORE[u.arg])); sv[u] = d
      elif u.op is Ops.PARAM:
        if (a := self.args.get(u.arg.slot)) is None or a.layout is not None or u.arg.addrspace is AddrSpace.LOCAL: continue
        d = self._new(a.name); stack[-1].append(mops.SArg(d, 8 * u.arg.slot)); sv[u] = d
      elif u.op is Ops.RANGE:
        node = mops.Loop(self._new(f"i{u.arg[1]}"), 0, S(u.src[0]), 1)
        stack[-1].append(node); stack.append(node.body); sv[u] = node.iv
      elif u.op is Ops.IF:
        c = S(u.src[0])
        assert isinstance(c, mops.SVal), "an if on a constant"
        node = mops.If(c); stack[-1].append(node); stack.append(node.then_body)
      elif u.op in (Ops.END, Ops.ENDIF): stack.pop()
      elif u.op in _SBIN: sv[u] = sbin(_SBIN[u.op], S(u.src[0]), S(u.src[1]))
      elif u.op in (Ops.DIV, Ops.MOD):
        a, b = S(u.src[0]), S(u.src[1])
        if not isinstance(b, int) or b <= 0: raise NotImplementedError(f"{u.op} by {u.src[1]}")
        if u.src[0].vmin < 0:   # floor division: trunc((a - (b - 1) * (a < 0)) / b)
          q = sbin("div", sbin("sub", a, sbin("mul", sbin("lt", a, 0), b - 1)), b)
          sv[u] = q if u.op is Ops.DIV else sbin("sub", a, sbin("mul", q, b))
        else: sv[u] = sbin("div" if u.op is Ops.DIV else "rem", a, b)
      elif u.op is Ops.MAX:   # a + (b - a) * (a < b)
        a, b = S(u.src[0]), S(u.src[1])
        sv[u] = sbin("add", a, sbin("mul", sbin("sub", b, a), sbin("lt", a, b)))
      elif u.op is Ops.WHERE:   # f + (t - f) * c
        c, t, f = (S(s) for s in u.src)
        sv[u] = sbin("add", f, sbin("mul", sbin("sub", t, f), c))
      elif u.op is Ops.NEG: sv[u] = sbin("sub", 0, S(u.src[0]))
      elif is_tt(u): self.instruction(u, role, stack[-1], S, dst)
      else: raise NotImplementedError(f"decode {u.op}")
    return body

  def instruction(self, u: UOp, role: mops.Role | None, out: list, S, dst):
    k, o, s = code(u), operands(u), src0(u)
    def n(x: UOp) -> int: return int(value(x))
    def fmt() -> DType: return self.args[_param(s).arg.slot].dtype
    def ring(x: UOp) -> mops.L1Buf | None:   # the ring of a slot (RING_RESERVE / RING_WAIT); none in the worker program
      return self.l1[operands(x)[0]] if is_tt(x) and code(x) in (TTOps.RING_RESERVE, TTOps.RING_WAIT) else None
    if k in _RING:
      if role is not None: out.append(mops.CbOp(_RING[k], self.l1[o[0]], role))
    elif k is TTOps.DRAM_TO_L1:
      if role is not None: out.append(mops.DmaRd(ring(o[2]), 0, self.params[_param(s).arg.slot], S(o[0]), n(o[1])))
    elif k is TTOps.L1_TO_DRAM:
      if role is not None: out.append(mops.DmaWr(self.params[_param(s).arg.slot], S(o[1]), ring(o[0]), 0, n(o[2])))
    elif k is TTOps.UNPACK: out.append(mops.Load(dst(u, n(o[1])), ring(o[0]), 0, fmt(), n(o[1])))
    elif k is TTOps.UNPACK_SRCA: out.append(mops.Load(mops.SrcReg.A, ring(o[0]), 0, fmt(), n(o[1])))
    elif k is TTOps.SRCA_TO_DST: out.append(mops.Move(dst(u, n(o[1])), mops.SrcReg.A, n(o[1])))
    elif k is TTOps.SFPU_FILL: out.append(mops.VImm(dst(u, n(o[0])), float(value(s)), n(o[0])))
    elif k in _VBIN:
      b = dst(o[1]) if is_tt(o[1]) else float(value(o[1]))
      out.append(mops.VBin(_VBIN[k], dst(u, n(o[2])), dst(o[0]), b, n(o[2])))
    elif k in _VUN: out.append(mops.VUnary(_VUN[k], dst(u, n(o[1])), dst(o[0]), n(o[1])))
    elif k is TTOps.PACK:
      e = S(o[2])   # -1: no edge mask
      out.append(mops.Store(ring(o[4]) if len(o) > 4 else None, 0, dst(o[0]), fmt(), n(o[1]), edge=None if e == -1 else e))
    elif k is TTOps.RECV: pass
    elif k in _SEM: out.append(mops.SemOp(_SEM[k], n(o[0]), _flag_names(n(o[1]), isa.Stall) or "math|sync"))
    elif k is TTOps.STALL: out.append(mops.StallOp(_flag_names(n(o[0]), isa.Stall), _flag_names(n(o[1]), isa.Wait)))
    elif k is TTOps.DRAIN: out.append(mops.BankOp("drain"))
    elif k is TTOps.RELEASE_SRCA: out.append(mops.BankOp("rel_a"))
    else: raise NotImplementedError(f"decode {k}")

def _fold(op: str, a: int, b: int) -> int:
  return {"add": a + b, "sub": a - b, "mul": a * b, "and": a & b, "or": a | b, "xor": a ^ b, "shl": a << b, "shr": a >> b,
          "lt": int(a < b), "ne": int(a != b), "eq": int(a == b), "div": int(a / b), "rem": a - b * int(a / b)}[op]

# ---- images (from the previous compiler's __init__.py) ----

def _leaves(ops):
  for op in ops:
    if isinstance(op, mops.Loop): yield from _leaves(op.body)
    elif isinstance(op, mops.If): yield from _leaves(op.then_body); yield from _leaves(op.else_body)
    else: yield op

def _noc_clobbers(op) -> tuple[int, ...]:
  return noc.CALL_CLOBBERS if isinstance(op, (mops.DmaRd, mops.DmaWr, mops.DmaWait, mops.DmaMcast, mops.StreamFill)) else ()

def _pinned(build) -> bytes:
  """Build an image twice: once to count its constants, once with the best ones pinned in free registers."""
  info: dict = {}
  img = build(info=info)
  if not (pins := rv.choose_pins(info)): return img
  return min(img, build(pins=pins), key=len)

def images(streams: dict, lay: alloc.Layout, tile_rows: int = 32) -> dict[str, bytes]:
  out: dict[str, bytes] = {}
  for role, niu in (("brisc", 0), ("ncrisc", 1)):
    if not (ops := streams[role]): continue
    has_noc = any(_noc_clobbers(op) for op in _leaves(ops))
    def low(a, op, n=niu, role=role):
      if isinstance(op, (mops.DmaRd, mops.DmaWr)): noc.emit_dma(a, op, lay, n)
      elif isinstance(op, mops.DmaMcast): noc.emit_mcast(a, op, lay, n)
      elif isinstance(op, mops.StreamFill): noc.emit_stream_fill(a, op, lay, n)
      elif isinstance(op, mops.DmaWait): noc.emit_dma_wait(a, op, n)
      else: raise NotImplementedError(f"{role} cannot emit {op}")
    out[role] = _pinned(lambda ops=ops, role=role, niu=niu, has_noc=has_noc, low=low, **kw:
      rv.emit_role(ops, lay, low, prologue=(lambda a, n=niu: noc.emit_noc_init(a, n)) if has_noc else None,
                   clobbers=_noc_clobbers, role=role, calls_fw=has_noc, **kw))
  if streams["trisc0"]:
    def t0(**kw):
      upk = tensix.UnpackEmitter(lay)
      return rv.emit_role(streams["trisc0"], lay, upk.emit, mmio_base=fw.INSTRN_BUF,
                          clobbers=lambda op: (rv.RA,) if isinstance(op, mops.Load) else (), flow=upk, role="trisc0", **kw)
    out["trisc0"] = _pinned(t0)
  if streams["trisc1"]:
    def t1(**kw):
      fpu = tensix.FpuEmitter(lay)
      ve = sfpu.SfpuEmitter(lay, tile_rows, fpu.st)
      def seq(a, s, i) -> int:   # contiguous same-size SFPU runs fuse into 32-lane REPLAY loops
        if not isinstance(s[i], sfpu.FUSABLE_SFPU): return 0
        n, j, sv0 = s[i].n, i + 1, sfpu._op_sval(s[i])
        while j < len(s) and isinstance(s[j], sfpu.FUSABLE_SFPU) and s[j].n == n:
          if (sv := sfpu._op_sval(s[j])) is not None:
            if sv0 is None: sv0 = sv
            elif sv.id != sv0.id: break
          j += 1
        fpu.emit_prologue(a); ve.emit_run(a, s[i:j])
        return j - i
      def op1(a, op):
        if isinstance(op, (mops.VRowReduce, mops.VExpand)):
          fpu.emit_prologue(a); (ve.emit_row_reduce if isinstance(op, mops.VRowReduce) else ve.emit_expand)(a, op)
        else: fpu.emit(a, op)
      uses_exp = any(isinstance(op, mops.VUnary) and op.op is mops.VecUnary.EXP for op in _leaves(streams["trisc1"]))
      return rv.emit_role(streams["trisc1"], lay, op1, lower_seq=seq, mmio_base=fw.INSTRN_BUF,
                          prologue=ve.init_exp if uses_exp else None, flow=fpu, role="trisc1", **kw)
    out["trisc1"] = _pinned(t1)
  if streams["trisc2"]:
    def t2(**kw):
      pk = tensix.PackEmitter(lay)
      counts = {pk.pacr_count(op) for op in _leaves(streams["trisc2"]) if isinstance(op, mops.Store)} - {1}
      if len(counts) == 1: pk.fixed_mop = counts.pop()
      return rv.emit_role(streams["trisc2"], lay, pk.emit, prologue=pk.init_mop, mmio_base=fw.INSTRN_BUF,
                          clobbers=lambda op: (rv.RA,) if isinstance(op, mops.Store) else (), flow=pk, role="trisc2", **kw)
    out["trisc2"] = _pinned(t2)
  return out

def lower(sink: UOp, args: list[Arg]) -> tuple[dict[str, bytes], alloc.Layout, dict[str, list], list[mops.Param], dict[str, list[UOp]]]:
  """A tiled kernel -> (images, L1 / Dst layout, per-core op records, kernel params, per-core linear instructions)."""
  amap = {a.slot: a for a in args}
  b = Builder(amap)
  for e in sink.src: b.effect(e)
  if b.last is None: raise NotImplementedError("a kernel with no tile stores")
  worker = UOp.sink(b.last)
  cores, s = split(worker, amap)
  params = {a.slot: mops.Param(a.name, 8 * a.slot, mops.Space.ARG if a.layout is None else mops.Space.HOST if a.host else mops.Space.DRAM,
                               a.dtype) for a in args}
  dec = Decoder(amap, params, s)
  program = dec.decode(linearize(worker), None)   # the worker program: Dst liveness for the Dst allocation
  lin = {r: linearize(c) for r, c in cores.items()}
  streams = {r: dec.decode(lin[r], r) if r in lin else [] for r in mops.ROLES}
  lay = alloc.alloc_layout(list(dec.l1.values()), [], list(dec.dst.values()), program,
                           cb_prod_role={r.name: r.prod for r in s.rings.values()}, cb_cons_roles={r.name: (r.cons,) for r in s.rings.values()})
  return images(streams, lay), lay, streams, [params[a.slot] for a in args], lin
