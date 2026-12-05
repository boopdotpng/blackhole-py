"""The TT backend: a tiled kernel (the B form: tile.tile's output, or a traced @bh.kernel) -> one program per core of a
Tensix worker -> RV32IM + Tensix images.

  1. Instruction selection (Builder): the kernel graph -> one graph of TT instructions (ttops.py) for the whole worker,
     each a UOp whose src0 is the graph op it implements. Every tile STORE becomes its pipeline:
       each load   DRAM_TO_L1 (BRISC), UNPACK into Dst (TRISC0; 16-bit and block formats: UNPACK_SRCA, SRCA_TO_DST);
                   a load without the tile's row or column range is broadcast: UNPACK_SRCB, then SRCB_TO_DST (MOVB2D)
                   repeats its row down the tile, its column 0 across it, or its one value over it
       the math    SFPU_* on Dst (TRISC1); a compare is a 1.0 / 0.0 tile (SFPU_LT), a select SFPU_WHERE, the tile's
                   column range its column index (SFPU_COL_INDEX). A reduction loop whose body selects on it (an edge
                   mask) runs its last trip on its own, so only that trip selects, on the column alone
       a matmul    a REDUCE(ADD) of x * w over an in-tile K, x with the tile's rows and w its columns: an accumulator
                   (SFPU_FILL 0), then per loop trip and 16-wide slice of K x's 8 x 16 block into SrcB (UNPACK_SRCB; with
                   no row range, its one row in SrcB row 0), w's 16 x 16 block into SrcA (UNPACK_SRCA, transposed on unpack
                   when w is [N, K]; a T(8) w in two 8-row halves) and MVMUL into it, in fidelity phases
       the store   PACK with the edge mask on a partial last column tile (TRISC2), L1_TO_DRAM (NCRISC)
     The instructions are chained in program order (NOOP operands); LOOP ranges and a condition on the core alone (the
     last core's tiles) become RANGE / END and IF / ENDIF in that chain. Scalars (index math, core ids, loop bounds)
     stay the graph's own UOps.
     The Dst allocation (alloc.alloc_dst) writes each Dst value's register and each SFPU instruction's last reads into
     the worker graph.
  2. The split (split): the worker graph -> one graph per core. Each instruction goes to its core; a value crossing
     cores gets an L1 ring (RING_RESERVE / RING_PUSH on the producer, RING_WAIT / RING_POP on the consumer) or, between
     TRISCs, the Dst handoff (semaphores 0..2, stalls); loops and ifs a core has no work in are dropped. Each core's
     graph holds only the scalars its instructions use.
     Scalars become ops RV32IM has (rv_isel: floor division, max, where).
  3. Per core: tinygrad's linearize, then the emitters read the linear UOps directly: L1 rings and Dst slots are
     allocated (alloc.py), and rv / noc / tensix / sfpu emit the images.

Tiles are T(8) / T(16) (rows x 16 columns). Not yet: compares other than <, runtime scalars in tile math, matmuls into
T(16) outputs, operand reuse (each 16-wide K slice is its own DRAM read), DMA pipelining, multicast."""
from __future__ import annotations
import itertools, math
from tinygrad.codegen.late.linearizer import linearize
from tinygrad.dtype import AddrSpace, dtypes as tdt
from tinygrad.uop.ops import AxisType, Ops, UOp
from tinygrad.uop.symbolic import uop_given_valid
from .. import fw
from ..dtype import DType, dtypes
from . import alloc, isa, noc, rv, sfpu, tensix
from .ttops import CORE, FPU, MATH, ROLES, SFPU_ROW, TO_DST, dst_of, Param, Role, Space, TTOps, code, imm, is_tt, operands, src0, tt, value
from .uir import Arg, BlockDType
from ..layout import Linear

FROM_TG: dict = {tdt.bfloat16: dtypes.bf16, tdt.float32: dtypes.fp32, tdt.half: dtypes.fp16, tdt.int32: dtypes.i32, tdt.uint32: dtypes.u32}
_LOG2E = 1.4426950408889634
_SFPU = {Ops.ADD: TTOps.SFPU_ADD, Ops.SUB: TTOps.SFPU_SUB, Ops.MUL: TTOps.SFPU_MUL, Ops.MAX: TTOps.SFPU_MAX}

def storage(d) -> DType:
  """The format a tinygrad dtype is stored in. A bool is a bf16 1.0 / 0.0: the form a compare makes in Dst
  (SFPU_LT) and a select tests (SFPU_WHERE: != 0), so a bool tile needs no conversion either way."""
  if d == tdt.bool: return dtypes.bf16
  if isinstance(d, BlockDType): return {"bfp8_b": dtypes.bfp8, "bfp4_b": dtypes.bfp4}[d.name]
  if d not in FROM_TG: raise NotImplementedError(f"a {d} buffer (no storage format for it yet)")
  return FROM_TG[d]

# ---- 1. instruction selection ----

class Builder:
  """The worker's instruction graph from a tiled kernel: `self.last` is the end of the program-order chain."""
  def __init__(self, args: dict[int, Arg], fidelity: int | None = None):
    self.args = args
    self.fidelity = fidelity   # MVMUL fidelity phases (uir.Fidelity)
    self.ids = itertools.count(5000)   # ranges the lowering makes (a matmul's 16-wide K slices and loops)
    self.bind: dict[UOp, UOp] = {}     # a plain loop range -> the RANGE opened in the program (open_loops)
    self.last: UOp | None = None
    # the in-tile ranges of the tile being computed: its rows (the store's) and columns (the store's, or inside a row
    # reduction the reduced one). A load without one of them is broadcast along it.
    self.tile_r: UOp | None = None
    self.tile_c: UOp | None = None
    self.store_conds: set[UOp] = set()   # the gates of the store being built: its loads' own gates are the others

  def ins(self, op: TTOps, s0: UOp | None, *ops: UOp) -> UOp:
    if self.bind:   # a loop's index math is on a plain range; the instruction gets the opened one (see open_loops)
      s0, ops = _isub(s0, self.bind) if s0 is not None else None, tuple(_isub(o, self.bind) for o in ops)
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
    conditions). A range is the tile's rows or columns by identity (tile_r / tile_c), else by its stride: 1 along a
    row, the argument's columns down a column (a one-column argument: down a column)."""
    arg = self.args[ix.src[0].arg.slot]
    idx, valid = ix.src[1].get_idx(), ix.src[1].get_valid()
    ups = [r for r in _index_vars(idx) if r.op is Ops.RANGE and r.arg[0] is AxisType.UPCAST]
    cols = arg.shape[-1]
    zero = {r: r.const_like(0) for r in ups}
    base = _isub(idx, zero).simplify()
    rr = cr = None
    lin = isinstance(arg.layout, Linear)
    for r in ups:
      step = (_isub(idx, {**zero, r: r.const_like(1)}) - base).simplify()
      if step.op is not Ops.CONST: raise NotImplementedError(f"{arg.name}: a tile dim with stride {step}")
      if lin:   # linear storage: a tile's rows are any stride apart, each one 16 contiguous values (a tile column is a 16-wide range)
        is_row = r is self.tile_r or (r is not self.tile_c and (step.arg != 1 or r.src[0].arg != 16))
        if not is_row and step.arg != 1: raise NotImplementedError(f"{arg.name}: a transposed operand (the tile's rows along its columns)")
        if is_row: rr = r
        else: cr = r
        continue
      is_row = r is self.tile_r or (r is not self.tile_c and step.arg == cols)
      if step.arg != (cols if is_row else 1):
        if step.arg == (1 if is_row else cols): raise NotImplementedError(f"{arg.name}: a transposed operand (the tile's rows along its columns)")
        raise NotImplementedError(f"{arg.name}: a tile dim with stride {step.arg} (columns {cols})")
      if is_row: rr = r
      else: cr = r
    conds = [] if valid.op is Ops.CONST else _terms(valid)
    return arg, base, rr, cr, conds

  def linear_rows(self, ix: UOp, arg: Arg, base: UOp, rr: UOp | None, cr: UOp | None, conds) -> tuple[UOp, int, int, int, UOp, UOp]:
    """A block of a linear argument as rows: (byte offset of row 0, bytes between rows, rows, bytes of a row, the valid
    bytes of each row, the valid rows). A row is 16 values (one value with no column range); the valid parts are where
    the block's gates on its row and column ranges hold (`r + c < e`: a count from the block's start)."""
    if arg.dtype in (dtypes.bfp8, dtypes.bfp4): raise NotImplementedError(f"{arg.name}: a block format in linear storage")
    isz = arg.dtype.itemsize
    if cr is not None and cr.src[0].arg != 16: raise NotImplementedError(f"{arg.name}: a linear block of {cr.src[0].arg // 16} column tiles")
    rows = rr.src[0].arg if rr is not None else 1
    rstride = _stride(ix, rr) if rr is not None else 0
    def valid(r: UOp | None, n: int) -> UOp:
      out: UOp | None = None
      for c in conds:
        if r is None or r not in _index_vars(c): continue
        if c.op is not Ops.CMPLT or _step(c.src[0], r) != 1: raise NotImplementedError(f"{arg.name}: a tile gate {c} (not `r + .. < e`)")
        first = {x: x.const_like(0) for x in _index_vars(c.src[0]) if x.op is Ops.RANGE and x.arg[0] is AxisType.UPCAST}
        k = (c.src[1] - _isub(c.src[0], first)).simplify()
        out = k if out is None else out.minimum(k)
      if out is None: return imm(n)
      return out.maximum(0).minimum(n).simplify()
    vcols = valid(cr, 16) if cr is not None else imm(1)
    vbytes = (vcols * isz).simplify() if vcols.op is not Ops.CONST else imm(int(value(vcols)) * isz)
    return (base * isz).simplify(), rstride * isz, rows, 16 * isz, vbytes, valid(rr, rows)

  def linear_read(self, ix: UOp, arg: Arg, base: UOp, rr: UOp | None, cr: UOp | None, conds, faces: int) -> UOp:
    """DRAM_TO_L1 of a block of a linear argument, row by row into the slot's rows; past the valid parts: zeros."""
    off, rstride, rows, rbytes, vbytes, vrows = self.linear_rows(ix, arg, base, rr, cr, conds)
    slot = faces * 128 * arg.dtype.itemsize
    if rows * rbytes > slot: raise NotImplementedError(f"{arg.name}: {rows} rows of {rbytes} B in a {slot} B slot")
    own = [c for c in conds if not _uses_upcast(c) and c not in self.store_conds]
    g = self.scalars(_and(own)) if own else imm(1)
    return self.ins(TTOps.DRAM_TO_L1, ix, self.scalars(off), imm(rbytes), g, imm(1), imm(rows), imm(rstride),
                    self.scalars(vbytes), self.scalars(vrows), imm(slot))

  def _tile_offset(self, arg: Arg, base: UOp, rr: UOp | None, cr: UOp | None, conds=()) -> tuple[UOp, UOp, int, int, int]:
    """(byte offset of the block, its column tile index, tiles across, faces, bytes) of a block starting at `base`: 8
    rows (no row range: its first row is the block's), a whole T(8) tile or half a T(16) one. Its row and column are
    simplified where its gates (`conds`) hold."""
    lay, cols = arg.layout, arg.shape[-1]
    th = lay.rows
    bh = rr.src[0].arg if rr is not None else min(th, 8)
    if rr is not None and (th % bh or bh % 8): raise NotImplementedError(f"{arg.name}: blocks of {bh} rows in T({th}) tiles")
    w = (cr.src[0].arg // 16) if cr is not None else 1
    if bh != th and w != 1: raise NotImplementedError(f"{arg.name}: a block of {w} column tiles of {bh} rows in T({th}) tiles")
    blk = arg.dtype in (dtypes.bfp8, dtypes.bfp4)
    if bh != th and blk: raise NotImplementedError(f"{arg.name}: part of a block-format tile")
    row0, col0 = _given(conds, base // cols), _given(conds, base % cols)
    if (row0 % bh).simplify().op is not Ops.CONST or (row0 % bh).simplify().arg != 0 or (col0 % 16).simplify().arg != 0:
      raise NotImplementedError(f"{arg.name}: a block not on a tile boundary ({row0}, {col0})")
    tiles_c = -(-cols // 16)
    rt, ct = (row0 // th).simplify(), (col0 // 16).simplify()
    tb = lay.elems * arg.dtype.itemsize if not blk else arg.dtype.tile_bytes * lay.elems // 1024
    if bh == th: return (rt * tiles_c + ct) * tb, ct, w, w * th // 8, w * lay.elems * arg.dtype.itemsize
    off = ((rt * tiles_c + ct) * tb + (row0 % th) * 16 * arg.dtype.itemsize).simplify()
    return off, ct, w, 1, 8 * 16 * arg.dtype.itemsize

  def _row_offset(self, arg: Arg, base: UOp, cr: UOp | None, conds=()) -> tuple[UOp, UOp, int, int, int]:
    """(byte offset, column tile index, tiles across, faces, bytes) of one row of 16 values starting at `base`, at any
    row of its tile: a store writes just those bytes, from the packed tile's first row. L1 -> DRAM writes need only the
    two addresses congruent mod 16 (NoC/Alignment.md), and a tile row is 16 values."""
    lay, cols = arg.layout, arg.shape[-1]
    if arg.dtype in (dtypes.bfp8, dtypes.bfp4): raise NotImplementedError(f"{arg.name}: one row of a block-format tile")
    if cr is not None and cr.src[0].arg != 16: raise NotImplementedError(f"{arg.name}: one row of {cr.src[0].arg // 16} column tiles")
    row0, col0 = _given(conds, base // cols), _given(conds, base % cols)
    if (c := (col0 % 16).simplify()).op is not Ops.CONST or c.arg != 0: raise NotImplementedError(f"{arg.name}: a row not on a tile column ({col0})")
    rt, ct = (row0 // lay.rows).simplify(), (col0 // 16).simplify()
    off = ((rt * -(-cols // 16) + ct) * lay.elems * arg.dtype.itemsize + (row0 % lay.rows) * 16 * arg.dtype.itemsize).simplify()
    return off, ct, 1, 1, 16 * arg.dtype.itemsize

  def tile_store(self, st: UOp):
    arg, base, rr, cr, conds = self._tile(st.src[0])
    core_conds = [c for c in conds if not _uses_upcast(c)]   # this core has no tile here: skip the whole pipeline
    if core_conds:
      ifu = UOp(Ops.IF, src=(_and(core_conds), *((self.last,) if self.last is not None else ())))
      before, self.last = self.last, ifu
    self.store_conds = set(conds)
    if isinstance(arg.layout, Linear):   # row by row: only the rows and columns inside the tensor
      off, rstride, rows, rbytes, vbytes, vrows = self.linear_rows(st.src[0], arg, base, rr, cr, conds)
      faces = max(1, rows // 8)
      v = st.src[1]
      if v.op is Ops.CAST: v = v.src[0]
      self.tile_r, self.tile_c = rr, cr
      d = self.value(v, faces, {})
      if not isinstance(d, UOp): d = self.ins(TTOps.SFPU_FILL, v, imm(faces))
      p = self.ins(TTOps.PACK, st, d, imm(faces), imm(-1), imm(faces * 128 * arg.dtype.itemsize))
      self.ins(TTOps.L1_TO_DRAM, st, p, self.scalars(off), imm(rbytes), imm(rows), imm(rstride), self.scalars(vbytes), self.scalars(vrows))
      if core_conds:
        if self.last is ifu: self.last = before
        else: self.last = UOp(Ops.ENDIF, src=(ifu, self.last))
      return
    one_row = rr is None and arg.shape[0] > 1   # e.g. a KV-cache row: the tile's row 0 goes to its row in the buffer's tile
    off, ct, w, faces, nbytes = self._row_offset(arg, base, cr, conds) if one_row else self._tile_offset(arg, base, rr, cr, conds)
    v = st.src[1]
    if v.op is Ops.CAST: v = v.src[0]
    self.tile_r, self.tile_c = rr, cr
    d = self.value(v, faces, {})
    if not isinstance(d, UOp): d = self.ins(TTOps.SFPU_FILL, v, imm(faces))   # a constant stored: put it in Dst
    edge: UOp = imm(-1)
    if (r := arg.shape[-1] % 16):
      m, tiles_c = (1 << r) - 1, -(-arg.shape[-1] // 16)
      if ct.op is Ops.CONST: edge = imm(m if ct.arg + w == tiles_c else -1)
      else:   # m on the last column tile, else every column
        last = UOp(Ops.CMPEQ, (ct + w, ct.const_like(tiles_c))).cast(ct.dtype)
        edge = UOp(Ops.XOR, (UOp(Ops.MUL, (last, ct.const_like(0xFFFF ^ m))), ct.const_like(0xFFFF)))
    tile_bytes = arg.layout.elems * arg.dtype.itemsize if one_row else nbytes
    p = self.ins(TTOps.PACK, st, d, imm(faces), edge, imm(tile_bytes))
    self.ins(TTOps.L1_TO_DRAM, st, p, off, imm(nbytes))
    if core_conds:
      if self.last is ifu: self.last = before
      else: self.last = UOp(Ops.ENDIF, src=(ifu, self.last))

  def value(self, u: UOp, faces: int, memo: dict) -> UOp | float:
    """A tile value in Dst (the instruction making it) or a Python constant, emitting the loads and math that make it."""
    if u in memo: return memo[u]
    if u.op is Ops.CONST: out: UOp | float = float(u.arg)
    elif u.op is Ops.CAST:   # between float formats: widening on load / narrowing on pack, the unpacker's and packer's job
      if tdt.is_float(u.dtype) != tdt.is_float(u.src[0].dtype) and u.src[0].dtype != tdt.bool:
        raise NotImplementedError(f"a cast {u.src[0].dtype} -> {u.dtype} (int <-> float conversion on the SFPU)")
      out = self.value(u.src[0], faces, memo)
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
    elif u.op is Ops.REDUCE: out = self.reduce(u, faces, memo)
    elif u.op is Ops.CMPLT:   # a bool tile: 1.0 / 0.0
      a, b = self.value(u.src[0], faces, memo), self.value(u.src[1], faces, memo)
      if not isinstance(a, UOp) and not isinstance(b, UOp): out = float(a < b)
      else: out = self.ins(TTOps.SFPU_LT, u, *(x if isinstance(x, UOp) else imm(x) for x in (a, b)), imm(faces))
    elif u.op is Ops.WHERE:
      c, t, f = (self.value(x, faces, memo) for x in u.src)
      if not isinstance(c, UOp): out = t if c else f
      else: out = self.ins(TTOps.SFPU_WHERE, u, c, *(x if isinstance(x, UOp) else imm(x) for x in (t, f)), imm(faces))
    elif u.op is Ops.RANGE and u is self.tile_c and u.src[0].arg == 16: out = self.ins(TTOps.SFPU_COL_INDEX, u, imm(faces))
    elif u.op in (Ops.RANGE, Ops.SPECIAL): raise NotImplementedError(f"a runtime scalar operand ({u.op} {u.arg})")
    elif u.op in (Ops.RECIP, Ops.SQRT, Ops.NEG):
      if u.op is Ops.RECIP and u.src[0].op is Ops.SQRT: op, x = TTOps.SFPU_RSQRT, u.src[0].src[0]
      else: op, x = {Ops.RECIP: TTOps.SFPU_RECIP, Ops.SQRT: TTOps.SFPU_SQRT, Ops.NEG: TTOps.SFPU_NEG}[u.op], u.src[0]
      out = self.ins(op, u, self.value(x, faces, memo), imm(faces))
    else: raise NotImplementedError(f"tile value {u.op}")
    memo[u] = out
    return out

  def reduce(self, u: UOp, faces: int, memo: dict) -> UOp:
    """REDUCE over loop ranges and the in-tile column range: an accumulator in Dst (the identity, then acc += v in each
    iteration, in acc's own register), then one row reduction (each row's result in every column)."""
    op = u.arg if not isinstance(u.arg, tuple) else u.arg[0]
    if op not in (Ops.ADD, Ops.MAX): raise NotImplementedError(f"REDUCE {op}")
    if op is Ops.ADD and (mm := self.contraction(u)) is not None: return self.matmul(u, *mm, faces)
    loops = sorted((r for r in u.src[1:] if r.arg[0] is not AxisType.UPCAST), key=lambda r: r.arg[1])
    cols = [r for r in u.src[1:] if r.arg[0] is AxisType.UPCAST]
    if len(cols) > 1: raise NotImplementedError("a REDUCE over more than the columns of a tile")
    outer_c = self.tile_c
    if cols: self.tile_c = cols[0]   # inside, the reduced range runs along the tile's columns
    if loops:
      acc = self.ins(TTOps.SFPU_FILL, UOp(Ops.CONST, arg=0.0 if op is Ops.ADD else -math.inf), imm(faces))
      acc_op = TTOps.SFPU_ACC_ADD if op is Ops.ADD else TTOps.SFPU_ACC_MAX
      body, last = u.src[0], None
      if (peel := _peel(body, loops)) is not None: loops, body, last = [peel[0]], peel[1], peel[2]
      smap: dict[UOp, UOp] = {}
      for r in loops:
        smap[r] = self.last = r.replace(src=(r.src[0].substitute(smap).after(self.last),))
      v = self.value(body.substitute(smap), faces, memo)
      self.ins(acc_op, u, acc, v if isinstance(v, UOp) else imm(v), imm(faces))
      for rw in reversed(list(smap.values())): self.last = UOp(Ops.END, src=(self.last, rw))
      if last is not None:   # the peeled last iteration
        v = self.value(last, faces, memo)
        self.ins(acc_op, u, acc, v if isinstance(v, UOp) else imm(v), imm(faces))
      x: UOp | float = acc
    else: x = self.value(u.src[0], faces, memo)
    self.tile_c = outer_c
    if not cols: return x
    if faces != 1: raise NotImplementedError(f"a row reduction of {faces} faces combined with them (no expand yet)")
    if not isinstance(x, UOp): x = self.ins(TTOps.SFPU_FILL, UOp(Ops.CONST, arg=float(x)), imm(faces))
    return self.ins(TTOps.SFPU_ROW_SUM if op is Ops.ADD else TTOps.SFPU_ROW_MAX, u, x, imm(faces))

  def contraction(self, u: UOp) -> tuple[UOp, UOp, UOp] | None:
    """A REDUCE(ADD) of x * w over one in-tile range K (and loops) that the matrix unit computes: (x's load, the tile's
    rows by K: SrcB; w's load, K by the tile's columns: SrcA, either way round in memory; K). None if it isn't one."""
    ks = [r for r in u.src[1:] if r.arg[0] is AxisType.UPCAST]
    body = _uncast(u.src[0])
    if len(ks) != 1 or body.op is not Ops.MUL or self.tile_c is None: return None
    a, b = (_uncast(s) for s in body.src)
    if a.op is not Ops.INDEX or b.op is not Ops.INDEX: return None
    def uses(ix: UOp, r: UOp) -> bool: return r in _index_vars(ix.src[1])
    k, rr, cr = ks[0], self.tile_r, self.tile_c
    for x, w in ((a, b), (b, a)):   # no row range (one output row: a matvec, decode): x is one row
      if uses(x, k) and not uses(x, cr) and uses(w, k) and uses(w, cr) and (rr is None or (uses(x, rr) and not uses(w, rr))):
        return x, w, k
    return None

  def matmul(self, u: UOp, x: UOp, w: UOp, k: UOp, faces: int) -> UOp:
    """acc = 0, then for each trip of the loops and each 16-wide slice of K: x's 8 x 16 block into SrcB, w's 16 x 16
    block into SrcA (w as [N, K] in memory: transposed by the unpacker; a T(8) w in two 8-row halves), MVMUL into acc.
    Weights in SrcA: the unpacker can transpose only there, and from HiFi2 on SrcA's bits are all used. Fidelity: the
    kernel's uir.Fidelity, else HiFi2 for 16-bit operands and HiFi4 for an fp32 one (TF32 in Src: HiFi2 would keep 7
    of an activation's 11 mantissa bits, fewer than bf16's 8)."""
    if faces != 1: raise NotImplementedError(f"a matmul into a tile of {8 * faces} rows (one 8-row face so far)")
    if (n := k.src[0].arg) % 16: raise NotImplementedError(f"a matmul over an in-tile K of {n} (16 at a time)")
    loops = sorted((r for r in u.src[1:] if r.arg[0] is not AxisType.UPCAST), key=lambda r: r.arg[1])
    rr, cr = self.tile_r, self.tile_c
    wide = any(self.args[ix.src[0].arg.slot].dtype is dtypes.fp32 for ix in (x, w))
    phases = self.fidelity if self.fidelity is not None else 4 if wide else 2
    acc = self.ins(TTOps.SFPU_FILL, UOp(Ops.CONST, arg=0.0), imm(faces))
    smap = self.open_loops(loops)
    for s in range(n // 16):
      kk = UOp.range(16, next(self.ids), AxisType.UPCAST)
      sub = {**smap, k: kk + 16 * s}
      xs, ws = x.substitute(sub), w.substitute(sub)
      self.tile_r, self.tile_c = rr, kk
      if (arg := self.args[xs.src[0].arg.slot]).dtype in (dtypes.bfp8, dtypes.bfp4):
        raise NotImplementedError(f"{arg.name}: a block-format matmul activation (SrcB)")
      srcb = self.ins(TTOps.UNPACK_SRCB, xs, self.operand_load(xs, 1), imm(128), imm(0))
      # w's 16 x 16 block: K down its rows (SrcA as is), or along them ([N, K] in memory: transposed on unpack)
      arg = self.args[ws.src[0].arg.slot]
      tr = _stride(ws, kk) == 1 and _stride(ws, cr) != 1
      br, self.tile_c = (cr, kk) if tr else (kk, cr)   # the block's rows and columns in memory
      if isinstance(arg.layout, Linear) or arg.layout.rows == 16:
        self.tile_r = br
        srca = self.ins(TTOps.UNPACK_SRCA, ws, self.operand_load(ws, 2), imm(2), imm(int(tr)))
      else:   # T(8): two 8-row tiles into SrcA rows 0..7 and 8..15 (transposed: its columns); the second marks SrcA full
        for h in (0, 1):
          self.tile_r = r8 = UOp.range(8, next(self.ids), AxisType.UPCAST)
          wh = ws.substitute({br: r8 + 8 * h})
          srca = self.ins(TTOps.UNPACK_SRCA, wh, self.operand_load(wh, 1), imm(1), imm(int(tr)), imm(8 * h), imm(h))
      self.ins(TTOps.MVMUL, u, acc, srca, srcb, imm(phases))
    for p in reversed(list(smap.values())): self.last = UOp(Ops.END, src=(self.last, self.bind[p]))
    self.tile_r, self.tile_c = rr, cr
    return acc

  def open_loops(self, loops: list[UOp]) -> dict[UOp, UOp]:
    """Open `loops` after the program so far: {loop: a plain range}. The RANGE in the program waits for the last
    instruction (its bound is AFTER it), so it holds the whole program before it: index math built on it would be
    rebuilt through that program by every substitute / simplify, copying instructions. So index math uses the plain
    range, and ins() puts the opened RANGE in each instruction (self.bind)."""
    smap: dict[UOp, UOp] = {}
    for r in loops:
      p = UOp.range(r.src[0].substitute(smap), next(self.ids), AxisType.LOOP)
      self.bind[p] = self.last = p.replace(src=(_isub(p.src[0], self.bind).after(self.last),))
      smap[r] = p
    return smap

  def operand_load(self, ix: UOp, faces: int) -> UOp:
    """A matmul operand's block (the tile's rows and columns are tile_r / tile_c) read into L1: DRAM_TO_L1. No row range
    (one output row): the row's 16 values, at the slot's start (SrcB row 0) unless it opens its tile. A block wholly past
    an edge of its buffer (its first row or column is: K's last slice of a T(8) weight) reads zeros instead."""
    arg, base, rr, cr, conds = self._tile(ix)
    if cr is None: raise NotImplementedError(f"{arg.name}: a matmul operand broadcast along its columns")
    if isinstance(arg.layout, Linear): return self.linear_read(ix, arg, base, rr, cr, conds, faces)
    first = {r: r.const_like(0) for c in conds for r in _index_vars(c) if r.op is Ops.RANGE and r.arg[0] is AxisType.UPCAST}
    own = [g for c in conds if c not in self.store_conds and not ((g := _isub(c, first).simplify()).op is Ops.CONST and g.arg)]
    gate = _and(own) if own else None
    row0 = _given(conds, base // arg.shape[-1])
    if rr is None and arg.shape[0] > 1 and ((r := (row0 % 8).simplify()).op is not Ops.CONST or r.arg != 0):
      off, _, _, _, nbytes = self._row_offset(arg, base, cr, conds)
      return self.dram_read(ix, off, nbytes, faces * 128 * arg.dtype.itemsize, gate, maybe_misaligned=True)
    off, _, _, f, nbytes = self._tile_offset(arg, base, rr, cr, conds)
    if f != faces: raise NotImplementedError(f"{arg.name}: a {f}-face matmul operand block (want {faces})")
    return self.dram_read(ix, off, nbytes, gate=gate)

  def scalars(self, x: UOp) -> UOp:
    """x with each value it loads from a buffer (an INDEX with no in-tile range: the token id of a gather) read by the
    data mover into a register (READ_SCALAR). Only BRISC has them, so they may appear in a load's address and gate."""
    memo: dict[UOp, UOp] = {}
    def go(u: UOp) -> UOp:
      if u in memo: return memo[u]
      if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM:
        if _uses_upcast(u): raise NotImplementedError("a tile value in an address")
        arg = self.args[u.src[0].arg.slot]
        if arg.dtype not in (dtypes.i32, dtypes.u32): raise NotImplementedError(f"{arg.name}: a {arg.dtype} value in an address")
        # its gate (the tile's edge) is dropped: the value is only used where that gate holds, and a DRAM read past a
        # buffer's end faults nothing
        i = go(u.src[1].get_idx())
        out = self.ins(TTOps.READ_SCALAR, u, _elem_offset(arg, i))
      elif not u.src or u.op is Ops.RANGE: out = u
      else: out = u.replace(src=tuple(go(s) for s in u.src))
      memo[u] = out
      return out
    return go(x)

  def dram_read(self, ix: UOp, off: UOp, nbytes: int, slot_bytes: int | None = None, gate: UOp | None = None,
                maybe_misaligned: bool = False) -> UOp:
    """DRAM_TO_L1 of nbytes at byte offset `off` into a ring slot of slot_bytes (default nbytes), zeros where `gate` is
    false. Tiles and half T(16) tiles are 64-byte aligned by construction; a single row may not be (`maybe_misaligned`,
    unless its offset simplifies to a multiple of 64): it's read through the scratch area."""
    off = self.scalars(off)
    m = (off % 64).simplify() if maybe_misaligned and not _has_tt(off) else None
    mis = maybe_misaligned and not (m is not None and m.op is Ops.CONST and m.arg == 0)
    g = self.scalars(gate) if gate is not None else imm(1)
    return self.ins(TTOps.DRAM_TO_L1, ix, off, imm(nbytes), g, imm(int(mis)), imm(slot_bytes or nbytes))

  def tile_load(self, ix: UOp, faces: int) -> UOp:
    arg, base, rr, cr, conds = self._tile(ix)
    no_r, no_c = self.tile_r is not None and rr is None, self.tile_c is not None and cr is None
    if no_r or no_c: return self.broadcast_load(ix, arg, base, rr, cr, faces)
    if isinstance(arg.layout, Linear): t = self.linear_read(ix, arg, base, rr, cr, conds, faces)
    else: t = self.tiled_read(ix, arg, base, rr, cr, conds, faces)
    if arg.dtype in (dtypes.fp32, dtypes.i32, dtypes.u32): return self.ins(TTOps.UNPACK, ix, t, imm(faces))
    return self.ins(TTOps.SRCA_TO_DST, ix, self.ins(TTOps.UNPACK_SRCA, ix, t, imm(faces)), imm(faces))   # 16-bit / block: via SrcA

  def tiled_read(self, ix: UOp, arg: Arg, base: UOp, rr: UOp | None, cr: UOp | None, conds, faces: int) -> UOp:
    # a gate on this load alone (not its tile's store): one value per tile, e.g. a gather's bounds check -> zeros
    own = [c for c in conds if not _uses_upcast(c) and c not in self.store_conds]
    gate = _and(own) if own else None
    row0 = _given(conds, base // arg.shape[-1])
    if rr is None and arg.shape[0] > 1 and ((r := (row0 % 8).simplify()).op is not Ops.CONST or r.arg != 0):
      # one row of a buffer with other rows (a gathered table row): just its 16 values, at the slot's start
      off, _, _, f, nbytes = self._row_offset(arg, base, cr, conds)
      t = self.dram_read(ix, off, nbytes, faces * 128 * arg.dtype.itemsize, gate, maybe_misaligned=True)
    else:
      off, _, _, f, nbytes = self._tile_offset(arg, base, rr, cr, conds)
      if f != faces: raise NotImplementedError(f"{arg.name}: a {f}-face block in a {faces}-face tile")
      t = self.dram_read(ix, off, nbytes, gate=gate)
    return t

  def broadcast_load(self, ix: UOp, arg: Arg, base: UOp, rr: UOp | None, cr: UOp | None, faces: int) -> UOp:
    """A load the tile is broadcast from, through SrcB: a row (its tile's first 16 values: a 1-row operand, broadcast
    down the tile's rows), a column (a whole tile of rows, column 0 broadcast across each row), or a scalar (one value).
    The unpack puts it in SrcB rows from 0, and SRCB_TO_DST broadcasts it into a full Dst tile."""
    if arg.dtype in (dtypes.bfp8, dtypes.bfp4): raise NotImplementedError(f"{arg.name}: a broadcast operand in a block format")
    if self.tile_c is not None and self.tile_c.src[0].arg != 16: raise NotImplementedError(f"{arg.name}: a broadcast into a block of tiles")
    if isinstance(arg.layout, Linear):   # its rows (or the one row) into the slot's rows from 0: a row, a column (each row's first value), a value
      bc = isa.Broadcast.ROW if cr is not None else isa.Broadcast.COLUMN if rr is not None else isa.Broadcast.SCALAR
      if bc is isa.Broadcast.COLUMN and rr.src[0].arg != 8 * faces:
        raise NotImplementedError(f"{arg.name}: a column operand of {rr.src[0].arg} rows in a {8 * faces}-row tile")
      conds = [] if (v := ix.src[1].get_valid()).op is Ops.CONST else _terms(v)
      t = self.linear_read(ix, arg, base, rr if bc is isa.Broadcast.COLUMN else None, cr, conds, faces)
      unp = self.ins(TTOps.UNPACK_SRCB, ix, t, imm(128 * faces if bc is isa.Broadcast.COLUMN else 16), imm(0))
      return self.ins(TTOps.SRCB_TO_DST, ix, unp, imm(int(bc)), imm(faces))
    if cr is not None:   # a row: the first row of its tile
      bc, rr = isa.Broadcast.ROW, None
    elif rr is not None:   # a column: the tile's rows, then column 0 of each
      bc = isa.Broadcast.COLUMN
      if rr.src[0].arg != 8 * faces: raise NotImplementedError(f"{arg.name}: a column operand of {rr.src[0].arg} rows in a {8 * faces}-row tile")
    else: bc = isa.Broadcast.SCALAR
    lay = arg.layout
    if bc is not isa.Broadcast.COLUMN:   # one row of 16 values from the first element's tile; the value must open a row
      row0, col0 = (base // arg.shape[-1]).simplify(), (base % arg.shape[-1]).simplify()
      if (c := (col0 % 16).simplify()).op is not Ops.CONST or c.arg != 0:
        raise NotImplementedError(f"{arg.name}: a broadcast value not at the start of a tile row")
      tiles_c = -(-arg.shape[-1] // 16)
      off = ((((row0 // lay.rows) * tiles_c + col0 // 16) * lay.elems + (row0 % lay.rows) * 16) * arg.dtype.itemsize).simplify()
      # DRAM reads are 64-byte aligned: read the 64 bytes holding the row (a 16-bit row is 32), unpack from inside them
      inner = (off % 64).simplify()
      t = self.dram_read(ix, (off - inner).simplify(), 64)
      unp = self.ins(TTOps.UNPACK_SRCB, ix, t, imm(16), inner)
    else:
      off, _, _, _, nbytes = self._tile_offset(arg, base, rr, None)
      t = self.dram_read(ix, off, nbytes)
      unp = self.ins(TTOps.UNPACK_SRCB, ix, t, imm(128 * faces), imm(0))
    return self.ins(TTOps.SRCB_TO_DST, ix, unp, imm(int(bc)), imm(faces))

def _peel(body: UOp, loops: list[UOp]) -> tuple[UOp, UOp, UOp] | None:
  """A reduction over one loop whose body selects on it (tile.tile's edge mask on a partial last tile: `WHERE(16 * j + c
  < C, x, identity)`): (the loop with one trip less, the body over it, the body of the last trip), each simplified, so
  the loop has no select and the last trip selects on the column alone (`c < C % 16`). None if there's nothing to peel."""
  from tinygrad.uop.ops import graph_rewrite
  from tinygrad.uop.symbolic import symbolic
  if len(loops) != 1 or (r := loops[0]).src[0].op is not Ops.CONST or (n := r.src[0].arg) < 2: return None
  seen: set[UOp] = set()
  def selects(x: UOp) -> bool:   # a WHERE in the values (not an INDEX's gate) that depends on r
    if x in seen or x.op is Ops.INDEX: return False
    seen.add(x)
    return (x.op is Ops.WHERE and r in x.src[0].toposort()) or any(selects(s) for s in x.src)
  if not selects(body): return None
  r1 = r.replace(src=(r.src[0].const_like(n - 1),))
  return r1, graph_rewrite(body.substitute({r: r1}), symbolic), graph_rewrite(body.substitute({r: r.const_like(n - 1)}), symbolic)

def _has_tt(u: UOp) -> bool: return any(is_tt(x) for x in u.toposort())
def _elem_offset(arg: Arg, i: UOp) -> UOp:
  """The byte offset of element i of a tiled argument (row-major [rows, P] in T(r) tiles)."""
  lay, cols, sz = arg.layout, arg.shape[-1], arg.dtype.itemsize
  if isinstance(lay, Linear): return i * sz
  row, col = i // cols, i % cols
  return ((row // lay.rows) * -(-cols // 16) + col // 16) * lay.elems * sz + ((row % lay.rows) * 16 + col % 16) * sz
def _given(conds: list[UOp], x: UOp) -> UOp:
  """x simplified where every condition holds (tinygrad's uop_given_valid: a gated address where its gate is true)."""
  return uop_given_valid(_and(conds), x).simplify() if conds else x.simplify()
def _terms(c: UOp) -> list[UOp]: return _terms(c.src[0]) + _terms(c.src[1]) if c.op is Ops.AND else [c]
def _and(cs: list[UOp]) -> UOp:
  out = cs[0]
  for c in cs[1:]: out = out & c
  return out
def _uncast(u: UOp) -> UOp:
  while u.op is Ops.CAST: u = u.src[0]
  return u
def _step(x: UOp, r: UOp) -> int | None:
  """How far one step of range r moves x (every in-tile range at 0), or None if not a constant."""
  zero = {v: v.const_like(0) for v in _index_vars(x) if v.op is Ops.RANGE and v.arg[0] is AxisType.UPCAST}
  d = (_isub(x, {**zero, r: r.const_like(1)}) - _isub(x, zero)).simplify()
  return d.arg if d.op is Ops.CONST else None
def _stride(ix: UOp, r: UOp) -> int | None:
  """How far one step of in-tile range r moves an INDEX (every in-tile range at 0), or None if not a constant."""
  idx = ix.src[1].get_idx()
  zero = {x: x.const_like(0) for x in _index_vars(idx) if x.op is Ops.RANGE and x.arg[0] is AxisType.UPCAST}
  d = (_isub(idx, {**zero, r: r.const_like(1)}) - _isub(idx, zero)).simplify()
  return d.arg if d.op is Ops.CONST else None
def _index_vars(u: UOp) -> list[UOp]:
  """u's subgraph down to its ranges, not into them: an opened loop's RANGE comes after the instruction before it
  (AFTER), so walking into one walks the program built so far."""
  seen: dict[UOp, None] = {}
  def go(x: UOp):
    if x in seen: return
    if x.op is not Ops.RANGE:
      for s in x.src: go(s)
    seen[x] = None
  go(u)
  return list(seen)
def _isub(u: UOp, m: dict[UOp, UOp]) -> UOp:
  """u.substitute(m) with ranges as leaves (_index_vars): rebuilding through a RANGE's AFTER would copy the program."""
  memo: dict[UOp, UOp] = {}
  def go(x: UOp) -> UOp:
    if x in m: return m[x]
    if x.op is Ops.RANGE or not x.src or is_tt(x): return x
    if x not in memo: memo[x] = x.replace(src=tuple(go(s) for s in x.src))
    return memo[x]
  return go(u)
def _uses_upcast(u: UOp) -> bool: return any(r.op is Ops.RANGE and r.arg[0] is AxisType.UPCAST for r in _index_vars(u))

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
    self.last: dict[Role, UOp | None] = {r: None for r in ROLES}
    self.new: dict[UOp, UOp] = {}                         # worker instruction -> its copy on its core
    self.subst: dict[Role, dict[UOp, UOp]] = {r: {} for r in ROLES}   # worker RANGE -> the core's RANGE
    self.rings = alloc.Rings()
    self.ring_of: dict[UOp, UOp] = {}                     # worker instruction with an L1 value -> its RING
    self.unit: str | None = None
    self.dirty = self.pending = False
    self.isel: dict[UOp, UOp] = {}
    # the role's latest IF / ENDIF: the scalars an instruction uses are computed after it (see scalar)
    self.ctl: dict[Role, UOp | None] = {r: None for r in ROLES}

  def ins(self, role: Role, op: TTOps, s0: UOp | None, *ops: UOp) -> UOp:
    last = self.last[role]
    self.last[role] = u = tt(op, s0, *ops, after=(last,) if last is not None else ())
    return u
  def sem(self, role: Role, op: TTOps, n: int, stall: int = 0): self.ins(role, op, None, imm(n), imm(int(stall)))
  def stall(self, role: Role, stall: int, wait: int): self.ins(role, TTOps.STALL, None, imm(int(stall)), imm(int(wait)))

  def finish_unpack(self):
    if self.pending:
      self.stall("trisc0", _S.SYNC, _W.UNPACK0); self.sem("trisc0", TTOps.SEM_POST, 2)
      self.sem("trisc1", TTOps.SEM_WAIT_ZERO, 2, _S.MATH | _S.SFPU | _S.SYNC); self.sem("trisc1", TTOps.SEM_GET, 2)
      self.pending = False

  def run(self, worker: list[UOp]) -> dict[Role, UOp]:
    frames: list[tuple] = []
    for u in worker:
      if u.op is Ops.RANGE:
        self.finish_unpack(); self.dirty, self.unit = False, "unknown"
        frames.append(("loop", u, dict(self.last)))
        bound = u.src[0].src[0] if u.src[0].op is Ops.AFTER else u.src[0]
        for r in ROLES:
          b = self.scalar(r, bound)
          self.last[r] = self.subst[r][u] = u.replace(src=(b.after(self.last[r]) if self.last[r] is not None else b,))
      elif u.op is Ops.END:
        self.finish_unpack(); self.dirty, self.unit = False, "unknown"
        _, rw, before = frames.pop()
        for r in ROLES:
          rc = self.subst[r][rw]
          self.last[r] = before[r] if self.last[r] is rc else UOp(Ops.END, src=(self.last[r], rc))
      elif u.op is Ops.IF:
        self.finish_unpack()
        frames.append(("if", u, dict(self.last), self.unit, self.dirty, dict(self.ctl)))
        for r in ROLES:
          c = self.scalar(r, u.src[0])
          self.last[r] = self.subst[r][u] = self.ctl[r] = UOp(Ops.IF, src=(c, *((self.last[r],) if self.last[r] is not None else ())))
      elif u.op is Ops.ENDIF:
        self.finish_unpack()
        _, iw, before, _, d_in, ctl = frames.pop()
        self.unit, self.dirty = "unknown", self.dirty and d_in
        for r in ROLES:
          ic = self.subst[r][iw]
          if self.last[r] is ic: self.last[r], self.ctl[r] = before[r], ctl[r]
          else: self.last[r] = self.ctl[r] = UOp(Ops.ENDIF, src=(ic, self.last[r]))
      elif is_tt(u): self.emit(u)
    return {r: UOp.sink(self.last[r]) for r in ROLES if self.last[r] is not None}

  def scalar(self, role: Role, x: UOp) -> UOp:
    """A worker scalar on `role`: its ranges the core's own, its leaves (core id, loop counters) taken after the role's
    latest IF / ENDIF, and every part of it with no leaf folded to a constant. The linearizer knows nothing of an IF's
    extent, so otherwise a scalar used after an IF (the next IF's condition, a later address, a `0 * 16` inside one)
    could be computed inside it, where a core that skips the IF never computes it and reads whatever its last kernel
    left in the register."""
    x = rv_isel(x, self.isel)   # first: it stops at leaves, where the rebuild below adds AFTERs on control flow
    c, subst = self.ctl[role], self.subst[role]
    memo: dict[UOp, tuple[UOp, bool]] = {}
    def fix(u: UOp) -> tuple[UOp, bool]:   # (u rebuilt, has a leaf); by hand: no walking into a RANGE's bound, an IF or
                                           # an instruction (their sources are the program chain)
      if u not in memo:
        if u.op in (Ops.SPECIAL, Ops.RANGE):
          v = subst.get(u, u)   # the core's own RANGE
          memo[u] = (v.after(c) if c is not None else v, True)
        elif is_tt(u):   # a scalar an instruction made (READ_SCALAR): only on that instruction's core
          if CORE[code(u)] != role: raise NotImplementedError(f"a scalar read on {CORE[code(u)]} used on {role}")
          memo[u] = (self.new[u], True)
        elif u.op is Ops.PARAM: memo[u] = (u, True)
        elif not u.src: memo[u] = (u, False)
        else:
          srcs = [fix(v) for v in u.src]
          n, leaf = u.replace(src=tuple(v for v, _ in srcs)), any(lf for _, lf in srcs)
          memo[u] = (n if leaf or u.op is Ops.AFTER else rv_isel(n.simplify(), self.isel), leaf)
      return memo[u]
    return fix(x)[0]

  def operand(self, role: Role, o: UOp) -> UOp:
    """A worker instruction's operand as seen on `role`: its own instructions, the ring slot or the value received from
    another core, or a scalar with the core's own RANGEs."""
    if not is_tt(o): return self.scalar(role, o)
    if CORE[code(o)] == role: return self.new[o]
    if code(o) in L1_VALUES: return self.ins(role, TTOps.RING_WAIT, None, self.ring_of[o])
    return tt(TTOps.RECV, src0(o), *((dst_of(o),) if code(o) in TO_DST else ()))   # a Dst / SrcA value from another TRISC

  def emit(self, u: UOp):
    k, role = code(u), CORE[code(u)]
    def put(*extra: UOp) -> UOp:
      self.new[u] = v = self.ins(role, k, src0(u), *ops, *extra)
      return v
    if k in L1_VALUES:   # the producer of a ring: reserve a slot, fill it, publish it
      self.ring_of[u] = ring = self.rings.new(int(value(operands(u)[-1])))
    if k is TTOps.DRAM_TO_L1:
      ops = tuple(self.operand(role, o) for o in operands(u))
      slot = self.ins(role, TTOps.RING_RESERVE, None, ring)
      put(slot); self.ins(role, TTOps.RING_PUSH, None, ring)
    elif k is TTOps.READ_SCALAR:
      ops = tuple(self.operand(role, o) for o in operands(u))
      put()
    elif k in (TTOps.UNPACK, TTOps.UNPACK_SRCA, TTOps.UNPACK_SRCB):
      ops = tuple(self.operand(role, o) for o in operands(u))   # RING_WAIT for the tile
      if k is TTOps.UNPACK_SRCA: self.stall("trisc0", _S.UNPACK, _W.SRCA_CLR)
      elif k is TTOps.UNPACK_SRCB: self.stall("trisc0", _S.UNPACK, _W.SRCB_CLR)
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
      unit = "fpu" if k in FPU else "sfpu"
      if self.unit is not None and self.unit != unit:
        if unit == "sfpu": self.stall("trisc1", _S.SFPU, _W.MATH)
        else: self.stall("trisc1", _S.MATH, _W.SFPU)
      self.unit = unit
      ops = tuple(self.operand(role, o) for o in operands(u))
      if k is TTOps.SRCA_TO_DST:
        self.stall("trisc1", _S.MATH, _W.SRCA_VLD); put(); self.ins("trisc1", TTOps.RELEASE_SRCA, None)
      elif k is TTOps.SRCB_TO_DST:
        self.stall("trisc1", _S.MATH, _W.SRCB_VLD); put(); self.ins("trisc1", TTOps.RELEASE_SRCB, None)
      elif k is TTOps.MVMUL:
        self.stall("trisc1", _S.MATH, _W.SRCA_VLD | _W.SRCB_VLD); put()
        self.ins("trisc1", TTOps.RELEASE_SRCA, None); self.ins("trisc1", TTOps.RELEASE_SRCB, None)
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

def split(worker: list[UOp], args: dict[int, Arg]) -> tuple[dict[Role, UOp], Split]:
  s = Split(args)
  return s.run(worker), s

# ---- 3. per core: RISC-V scalars, then the emitters ----

def rv_isel(u: UOp, cache: dict[UOp, UOp]) -> UOp:
  """A scalar in ops RV32IM has: floor DIV / MOD -> TRUNCDIV / TRUNCMOD (corrected when the numerator may be negative),
  MAX and WHERE -> arithmetic on a compare, NEG -> 0 - x. Ranges, core ids and arguments are leaves."""
  if u.op in (Ops.RANGE, Ops.SPECIAL, Ops.PARAM, Ops.CONST) or is_tt(u): return u   # an instruction: a scalar it made
  if (hit := cache.get(u)) is not None: return hit
  src = tuple(rv_isel(s, cache) for s in u.src)
  def alu(op: Ops, *s: UOp) -> UOp: return UOp(op, src=s)
  def flag(c: UOp) -> UOp: return c.cast(src[0].dtype)   # a compare as 0 / 1
  if u.op in (Ops.DIV, Ops.MOD):
    a, b = src
    if b.op is not Ops.CONST or b.arg <= 0: raise NotImplementedError(f"{u.op} by {u.src[1]}")
    if u.src[0].vmin < 0:   # floor division: trunc((a - (b - 1) * (a < 0)) / b)
      q = alu(Ops.TRUNCDIV, alu(Ops.SUB, a, alu(Ops.MUL, flag(alu(Ops.CMPLT, a, a.const_like(0))), a.const_like(b.arg - 1))), b)
      out = q if u.op is Ops.DIV else alu(Ops.SUB, a, alu(Ops.MUL, q, b))
    else: out = alu(Ops.TRUNCDIV if u.op is Ops.DIV else Ops.TRUNCMOD, a, b)
  elif u.op is Ops.MAX:   # a + (b - a) * (a < b)
    a, b = src
    out = alu(Ops.ADD, a, alu(Ops.MUL, alu(Ops.SUB, b, a), flag(alu(Ops.CMPLT, a, b))))
  elif u.op is Ops.WHERE:   # f + (t - f) * c
    c, t, f = src
    out = alu(Ops.ADD, f, alu(Ops.MUL, alu(Ops.SUB, t, f), c.cast(t.dtype)))
  elif u.op is Ops.NEG: out = alu(Ops.SUB, src[0].const_like(0), src[0])
  else: out = u.replace(src=src)
  cache[u] = out
  return out

def program(lin: list[UOp], args: dict[int, Arg]) -> list[UOp]:
  """What a core's image is made from: scalars, loops, ifs and instructions. CONSTs (immediates), CASTs / AFTERs (the
  same register), RECVs (a Dst value another TRISC made), rings and buffer arguments emit no code."""
  def keep(u: UOp) -> bool:
    if u.op is Ops.PARAM: return u.arg.addrspace is not AddrSpace.REG and (a := args.get(u.arg.slot)) is not None and a.layout is None
    if is_tt(u): return code(u) not in (TTOps.RECV, TTOps.RING)
    return u.op in rv.SCALAR_OPS or u.op in (Ops.SPECIAL, Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF)
  return [u for u in lin if keep(u)]

def _pinned(build) -> bytes:
  """Build an image twice: once to count its constants, once with the best ones pinned in free registers."""
  info: dict = {}
  img = build(info=info)
  if not (pins := rv.choose_pins(info)): return img
  return min(img, build(pins=pins), key=len)

def _has(ops: list[UOp], *codes: TTOps) -> bool: return any(is_tt(u) and code(u) in codes for u in ops)

def images(cores: dict[Role, list[UOp]], lay: alloc.Layout, params: dict[int, Param], tile_rows: int = 32) -> dict[str, bytes]:
  out: dict[str, bytes] = {}
  def dma_clobbers(u: UOp) -> tuple[int, ...]: return noc.CALL_CLOBBERS if is_tt(u) and code(u) in noc.CALLS else ()
  for role, niu in (("brisc", 0), ("ncrisc", 1)):
    if not (ops := cores.get(role)): continue
    has_noc = _has(ops, *noc.CALLS)
    def low(a, u, n=niu, role=role):
      if is_tt(u) and code(u) in noc.DMA: noc.emit_dma(a, u, lay, params, n)
      elif is_tt(u) and code(u) is TTOps.READ_SCALAR: noc.emit_read_scalar(a, u, lay, params, n)
      else: raise NotImplementedError(f"{role} cannot emit {u.op}")
    out[role] = _pinned(lambda ops=ops, role=role, niu=niu, has_noc=has_noc, low=low, **kw:
      rv.emit_role(ops, lay, low, prologue=(lambda a, n=niu: noc.emit_noc_init(a, n)) if has_noc else None,
                   clobbers=dma_clobbers, role=role, calls_fw=has_noc, **kw))
  if ops0 := cores.get("trisc0"):
    def t0(**kw):
      upk = tensix.UnpackEmitter(lay)
      return rv.emit_role(ops0, lay, upk.emit, mmio_base=fw.INSTRN_BUF, role="trisc0", flow=upk,
                          clobbers=lambda u: (rv.RA,) if is_tt(u) and code(u) in tensix.UNPACKS else (), **kw)
    out["trisc0"] = _pinned(t0)
  if ops1 := cores.get("trisc1"):
    def t1(**kw):
      fpu = tensix.FpuEmitter(lay)
      ve = sfpu.SfpuEmitter(lay, tile_rows, fpu.st)
      def op1(a, u):
        if is_tt(u) and code(u) in SFPU_ROW: fpu.emit_prologue(a); ve.emit_row_reduce(a, u)
        elif is_tt(u) and code(u) is TTOps.SFPU_COL_INDEX: fpu.emit_prologue(a); ve.emit_col_index(a, u)
        else: fpu.emit(a, u)
      def seq(a, s, i) -> int:   # contiguous SFPU instructions on the same number of faces fuse into one 32-lane loop
        if not (is_tt(s[i]) and code(s[i]) in sfpu.FUSABLE_SFPU): return 0
        n, j = sfpu.faces(s[i]), i + 1
        while j < len(s) and is_tt(s[j]) and code(s[j]) in sfpu.FUSABLE_SFPU and sfpu.faces(s[j]) == n: j += 1
        fpu.emit_prologue(a); ve.emit_run(a, s[i:j])
        return j - i
      return rv.emit_role(ops1, lay, op1, lower_seq=seq, mmio_base=fw.INSTRN_BUF, role="trisc1", flow=fpu,
                          prologue=ve.init_exp if _has(ops1, TTOps.SFPU_EXP) else None, **kw)
    out["trisc1"] = _pinned(t1)
  if ops2 := cores.get("trisc2"):
    def t2(**kw):
      pk = tensix.PackEmitter(lay)
      counts = {pk.pacr_count(pk.job(u)) for u in ops2 if is_tt(u) and code(u) is TTOps.PACK} - {1}
      if len(counts) == 1: pk.fixed_mop = counts.pop()
      return rv.emit_role(ops2, lay, pk.emit, prologue=pk.init_mop, mmio_base=fw.INSTRN_BUF, role="trisc2", flow=pk,
                          clobbers=lambda u: (rv.RA,) if is_tt(u) and code(u) is TTOps.PACK else (), **kw)
    out["trisc2"] = _pinned(t2)
  return out

def lower(sink: UOp, args: list[Arg]) -> tuple[dict[str, bytes], alloc.Layout, dict[str, list[UOp]], list[Param]]:
  """A tiled kernel -> (images, L1 / Dst layout, each core's linear program, kernel params)."""
  amap = {a.slot: a for a in args}
  from .uir import Fidelity
  fid = next((o.phases for o in (sink.arg.opts_to_apply or ()) if isinstance(o, Fidelity)), None) if sink.arg is not None else None
  b = Builder(amap, fid)
  for e in sink.src: b.effect(e)
  if b.last is None: raise NotImplementedError("a kernel with no tile stores")
  worker = linearize(alloc.alloc_dst(linearize(UOp.sink(b.last))))
  graphs, s = split(worker, amap)
  cores = {r: program(linearize(g), amap) for r, g in graphs.items()}
  lay = s.rings.layout(amap)
  params = {a.slot: Param(a.name, 8 * a.slot, Space.ARG if a.layout is None else Space.HOST if a.host else Space.DRAM, a.dtype)
            for a in args}
  return images(cores, lay, params), lay, cores, [params[a.slot] for a in args]
