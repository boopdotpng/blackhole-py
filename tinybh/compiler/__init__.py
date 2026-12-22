"""Blackhole kernels in tinygrad UOps, tile by tile. The author says what runs where, the compiler does the bookkeeping.

A kernel is a UOp graph. LOCAL buffers are L1, REG buffers are Dst, and a STORE between them is the data movement:
  L1 <- PARAM: DRAM read (or `share`: one core reads and multicasts)    L1 <- Dst: pack    Dst <- L1: unpack to Dst
  PARAM <- L1: DRAM write    Dst <- 0: zero Dst    Dst <- mvmul, elw*, sfpu, sfpmacro, dst_*: math, its L1 operands are unpacked
  L1 <- send: another core's L1
A view with gaps, rows a pitch apart, is a 2D transfer to or from DRAM, and tileize or an untileized pack in L1. `scalar` is a number L1 holds, in
the indices, bounds and conditions the RISCs work out.
`l1` and `dst` buffers are rings: the leading axis is the depth, only slot 0 is used here. The compiler picks the slot.

You choose: the grid and multicasts, loops, depths, what stays in L1, Dst rows and their width, the unit and thread of each op.
Every op is short for something you can write in its place, in the same kernel: raw_tensix words and their config, or raw_rv32 statements for any
RISC, with fw_call for the NoC library, addr() for where a buffer is, and the sync of the buffers they are given.
It does: sync, L1 addresses, config registers, FW_STREAM, MOP and REPLAY, stalls, SFPU registers. It never spills or moves your data.

lower.py makes this one stream of instruction UOps per RISC (layer 2, seen with VIZ=1 or DEBUG=5), tensix.py the machine code."""
from __future__ import annotations
import contextlib, functools, itertools, linecache, pathlib, re, sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Callable, cast
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import Context, all_int, prod
from tinybh.compiler.base import Estimates, Renderer, with_storage
from tinybh.compiler import lregs
from tinybh.compiler.tensix import SETTLE, Config, ConfigDyn, Record, Settle, config, config_dyn, dyn, tx
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.cfg import Field, Set, Space  # noqa: F401  # for UIR eval of RAW.config
from tinybh.hw.tensix import Broadcast, SfpuFormat  # noqa: F401  # for UIR eval of ELW/SFPMACRO
from tinybh.hw.program import GRID_ROWS, Grid, scalar_dtype, worker_x, worker_y
from tinybh.ir.ops import AxisType, GroupOp, KernelInfo, Ops, Ring, UOp

UNPACK, MATH, PACK, BRISC, NCRISC = range(5)  # the RISCs: TRISC0..2, then the two that drive the NoCs

@dataclass(frozen=True)
class MVMUL:
  """dst += srcb @ srca. phases: the fidelity, 0 for the fewest that keep the operands' mantissas"""
  phases: int = 0
@dataclass(frozen=True)
class ELW:
  """dst = srca op srcb. MUL adds to Dst whatever acc says, as the hardware does. bcast: of SrcB, one ROW, COLUMN or SCALAR of it"""
  op: Ops
  bcast: tt.Broadcast = tt.Broadcast.NONE
  acc: bool = False
  phases: int = 0
@dataclass(frozen=True)
class TRANSPOSE:
  """An L1 operand of SrcA with each 16x16 face transposed as it is unpacked"""
@dataclass(frozen=True)
class BFP:
  """L1 bytes that are block floats: faces of 16x16, a shared exponent per 16 datums, all the exponents first"""
  bits: int
@dataclass(frozen=True)
class TILEIZE:
  """An L1 operand that lies there row by row: r rows of c x 16, up to a pitch apart, read as c tiles of r x 16"""
@dataclass(frozen=True)
class ADDR:
  """The L1 address of a view, in the slot of the ring that its place in the loops uses"""
@dataclass(frozen=True)
class SCALAR:
  """The element at that address, loaded by the RISC that computes with it"""
@dataclass(frozen=True)
class SFPU:
  """SFPU expression in tinygrad ops of PARAM i (a lane of operand i, or its value if that is a scalar), stored as the NATIVE's src[0]."""
  thread: int = MATH
  span: int = 1
@dataclass(frozen=True)
class BCAST:
  """Dst to Dst through SrcB: one ROW, a COLUMN or a SCALAR of the operand to all of the result"""
  kind: tt.Broadcast
  row: int = 0
@dataclass(frozen=True)
class Seq:
  """What one SFPLOADMACRO schedules: a (template, delay[, flags]) per unit. Flags are SequenceBits: 0x80 VB (not VC) is the loaded LReg,
  0x40 the result (or the stored value) is LReg[16]. store: (delay[, flags])"""
  simple: tuple[int, ...]|None = None
  mad: tuple[int, ...]|None = None
  round: tuple[int, ...]|None = None
  store: tuple[int, ...]|None = None
@dataclass(frozen=True)
class SFPMACRO:
  """Raw SFPU words with SFPLOADMACRO's templates and sequences. setup runs once, after those are loaded and before the words (LReg constants)"""
  words: tuple[int, ...]
  templates: tuple[int, ...] = ()
  seqs: tuple[Seq, ...] = ()
  setup: tuple[int, ...] = ()
  store_format: tt.SfpuFormat = tt.SfpuFormat.FP32
  thread: int = MATH
@dataclass(frozen=True)
class PACKER:
  """Dst -> L1 with what the packer does on the way at no cost: relu, `fill` in the columns from `cols` on, and tiles to rows. The call's
  optional second operand is a bool, whether to add to what L1 holds"""
  relu: bool = False
  cols: int = 16
  fill: float = 0.0
  untileize: bool = False
@dataclass(frozen=True)
class SHARE:
  """A DRAM read by one core of a rectangle, multicast to the rest. Operands: the source, then Group's fields"""
@dataclass(frozen=True)
class EXCHANGE:
  """Swap a contiguous L1 view with the same worker on the paired device"""
@dataclass(frozen=True)
class SEND:
  """L1 to another core's L1. Operands: the source, the NoC coordinates of the core it goes to and of the one whose data arrives here"""
@dataclass(frozen=True)
class GATHER:
  """All-to-one L1 gather over NoC1 into a leader's L1 buffer at each sender's slice."""
@dataclass(frozen=True)
class RAW:
  """Your own Tensix words or, as operands, statements: `tx` and `dyn` words, RV32 ones. They still get sync for the buffers they are given.
  config: the registers the words need set. replay: how many slots at the top of the replay buffer are theirs"""
  risc: int
  words: tuple[int, ...] = ()
  config: tuple[cfg.Set, ...] = ()
  replay: int = 0
  reads: int = 0
@dataclass(frozen=True)
class L2:
  """Layer 2 kernel metadata: explicit 5-RISC instruction UOp streams (skips Stage A)."""
  ctrl: int = 0
  flags: int = 0
@dataclass(frozen=True)
class Role:
  """One RISC's explicit Layer 2 UOp stream (BRISC, NCRISC, UNPACK, MATH, PACK)."""
  risc: int
  replay: int = 0
NATIVES = (MVMUL, ELW, TRANSPOSE, BFP, TILEIZE, ADDR, SCALAR, BCAST, SFPU, SFPMACRO, PACKER, SHARE, SEND, GATHER, EXCHANGE, RAW, L2)

# ***** the grid *****

def grid() -> Grid:
  """Use TT_GRID=cols,banks for offline compilation, otherwise query the default card when present."""
  from tinybh.helpers import TT_GRID
  from tinybh.runtime.device import Device
  if TT_GRID:
    cols, banks = map(int, TT_GRID.value.split(","))
    if not (1 <= cols <= Grid.cols and 1 <= banks <= Grid.banks): raise ValueError(f"invalid TT_GRID={TT_GRID.value}")
    return Grid(cols, banks)
  return Device.default.iface.grid if Device.available() else Grid()
def core_id(n:int|None=None) -> UOp: return UOp.special(grid().workers if n is None else n, "core_id").cast(dtypes.int)
def core_x(n:int|None=None) -> UOp: return UOp.special(grid().cols if n is None else n, "core_x").cast(dtypes.int)
def core_y(n:int=GRID_ROWS) -> UOp: return UOp.special(n, "core_y").cast(dtypes.int)
def coord(x, y) -> UOp:
  v = (worker_y(y) * 64) + worker_x(x)
  return UOp.const(v, dtypes.int) if isinstance(v, int) else v.cast(dtypes.int)

@dataclass(frozen=True)
class Group:
  """A multicast group: `n` cores, this one's position and the leader's, the leader's NoC coordinate, FW_BCAST's rect_niu"""
  n: UOp
  me: UOp
  lead: UOp
  coord: UOp
  rect: UOp
def _int(x) -> UOp: return (x if isinstance(x, UOp) else UOp.const(x, dtypes.int)).cast(dtypes.int)
def mcast(x0, y0, w, h, lead_x, lead_y, noc:int) -> Group:
  """The w x h cores from (x0, y0), led by (lead_x, lead_y). NoC0 routes right then down, NoC1 up then left"""
  x0, y0, w, h, lead_x, lead_y = map(_int, (x0, y0, w, h, lead_x, lead_y))
  return Group(w*h, (core_y() - y0)*w + core_x() - x0, (lead_y - y0)*w + lead_x - x0, coord(lead_x, lead_y),
               coord(x0, y0) + coord(x0 + w - 1, y0 + h - 1)*4096 + (noc << 24))
def mcast_row(cols) -> Group:
  """Each row its own group on NoC0, led from the diagonal"""
  return mcast(0, core_y(), cols, 1, core_y() % cols, core_y(), 0)
def mcast_rows(n:int) -> Group:
  """mcast_row for the first n cores, column by column as a launch counts them: each row is as wide as the launch is there"""
  full, more = divmod(n, GRID_ROWS)
  w = (core_y() < more).where(full + 1, max(full, 1)) if more else _int(full)
  return mcast(0, core_y(), w, 1, core_y() if full >= GRID_ROWS else core_y() % w, core_y(), 0)
def mcast_col(rows) -> Group:
  """Each column its own group on NoC1, led from beside mcast_row's diagonal"""
  return mcast(core_x(), 0, 1, rows, core_x(), (core_x() + 1) % rows, 1)
def mcast_all(n:int|None=None, noc:int=1) -> Group:
  """All `n` active workers of the launch (default: whole grid), led by worker 0 via firmware RECT_ALL (1..3 hardware rects)."""
  cnt = grid().workers if n is None else n
  return Group(_int(cnt), core_id(cnt), _int(0), coord(0, 0), _int(cfg.RECT_ALL | (noc << 24)))

# ***** tiles: the element of every buffer is a tile of `rows` x 16, so only tiles are ever indexed *****

_numbers = [itertools.count(1)]  # what the buffers and when()s of the kernel being built are numbered by, the last one's
@contextlib.contextmanager
def numbered():
  """A kernel's buffers and when()s count from 0, so building it twice gives the same UOps"""
  _numbers.append(itertools.count())
  try: yield
  finally: _numbers.pop()
def written_at() -> tuple[str, str]:
  """The author's lines that are being run, innermost first and up to the kernel's own, and the text of the first"""
  f, lines, text = sys._getframe(1), list[str](), ""
  while f is not None:
    ours = f.f_globals.get("__name__", "").startswith("tinybh.")
    if ours and lines: break
    if not ours:
      lines.append(f"{pathlib.Path(f.f_code.co_filename).name}:{f.f_lineno}")
      text = text or linecache.getline(f.f_code.co_filename, f.f_lineno).strip()
    f = f.f_back
  return ", from ".join(lines[:4]), text
def _ring(n:tuple[int, ...], rows:int, dtype:DType, depth:int, addrspace:AddrSpace, at:int|None) -> UOp:
  (line, text), shape = written_at(), (*n, rows, 16)
  name = f"{m[1]} " if (m:=re.match(r"(\w+) *:?= *[^=]", text)) else ""
  buf = UOp.alloc((prod(shape),), dtype, next(_numbers[-1]), addrspace, name=f"{name}at {line.split(',')[0]}" if line else None)
  return buf.replace(arg=replace(buf.arg, ring=Ring(shape, depth, at))).reshape(shape)
def _stored_rows(rows:int, dtype:DType) -> int:
  """The rows of 16 elements that a tile of so many rows is stored in: a block float's are bytes, its exponents among them"""
  if dtype not in dtypes.bfps: return rows
  if rows % 16: raise ValueError(f"{dtype} tiles are whole faces of 16 rows, not {rows} rows")
  return rows//16 * (1 + 2*_bits(dtype))
def _bits(dtype:DType) -> int: return 8 if dtype is dtypes.bfp8 else 4
def l1(*n:int, dtype:DType, depth:int=1, rows:int=16, at:int|None=None) -> UOp:
  """at: a fixed address. Buffers there may overlap, which waits for the earlier one and keeps its bytes: a second view of them.
  A bfp8 or bfp4 tile of `rows` rows (64 for one of 32 x 32) has the shape of the bytes that hold it"""
  return _ring(n, _stored_rows(rows, dtype), dtype, depth, AddrSpace.LOCAL, at)
def dst(*n:int, at:int|None=0, dtype:DType=dtypes.float32, depth:int|None=2, rows:int=16) -> UOp:
  """Tiles of Dst from slot `at` (None: placed by the compiler), counted in 16x16 tiles of this dtype: Dst holds 32 of 32 bits or 64 of 16,
  half as many at depth 2 (the halves, filled and packed in turn; depth=None: compiler picks 2 when pipelined in a loop, else 1).
  Buffers may overlap: that reuses the rows, and the later one waits for the earlier"""
  return _ring(n, rows, dtype, 0 if depth is None else depth, AddrSpace.REG, at)
def tiles(buf:UOp, *n:int, rows:int=16, dtype:DType|None=None) -> UOp:
  """A param as tiles. dtype reads its bytes as another type of that size, also as block floats: bfp8 or bfp4, of 64 rows for tiles of 32 x 32"""
  return (buf if dtype is None else with_storage(buf, dtype)).reshape((*n, _stored_rows(rows, buf.dtype if dtype is None else dtype), 16))

def put(buf:UOp, val:UOp) -> UOp:
  """buf once val is in it: a DRAM read, a pack, an unpack or an op on Dst, by where the two live"""
  return buf.after(buf.store(faces(val) if buf.addrspace is AddrSpace.REG else val))
def accumulate(acc:UOp, loops:tuple[UOp, ...], step:Callable[[UOp], UOp], outer:tuple[UOp, ...]=()) -> UOp:
  """acc = 0 in each iteration of outer, then acc = step(acc) over loops"""
  zero = (acc.after(*outer) if outer else acc).store(UOp.const(0.0, acc.dtype).expand(acc.shape))
  cur = acc.after(zero, *loops)
  st = cur.store(step(cur))
  for r in reversed(loops): st = st.end(r)
  return acc.after(st)
def when(cond:UOp, body:UOp|None=None, slot:int|None=None) -> UOp:
  """A conditional: a RANGE of the axis type IF, over the condition as 0 or 1.
  - `when(cond, store)`: runs `store` only where `cond` is true (attaches `.after(g)` and `.end(g)`).
  - `g = when(cond)`: returns the RANGE; attach `.after(g)` to root ops inside it and `.end(g)` at the end."""
  g = UOp.range(cond.cast(dtypes.bool).cast(dtypes.int), next(_numbers[-1]) if slot is None else slot, AxisType.IF, dtype=dtypes.int)
  if body is None: return g
  if body.op is Ops.STORE: return body.replace(src=(body.src[0].after(g), body.src[1])).end(g)
  return body.after(g).end(g)

def addr(x:UOp) -> UOp:
  """The L1 address of a view, for the statements of a raw_rv32 that is given its buffer"""
  return UOp.native(ADDR(), dtype=dtypes.int32).call(x)
def scalar(x:UOp) -> UOp:
  """The one int32 or float32 of the L1 view x, for indices, loop bounds, when() and arithmetic. Every RISC that computes with it loads it, each
  time it does, which makes them all readers of the buffer: it is written again once they are through. Short for mem_ld(addr(x)) with that sync"""
  if x.dtype.itemsize != 4 or prod(x.shape) != 1: raise ValueError(f"scalar takes one int32 or float32 element, not {x.dtype} {x.shape}")
  return UOp.native(SCALAR(), dtype=x.dtype).call(x)

# ***** ops *****

def native(code, *args:UOp, like:UOp) -> UOp:
  """A hardware op on args. The NATIVE's src states the type of its result, that of `like`"""
  return UOp.native(code, shape=like.shape, dtype=like.dtype).call(*args)
def _fpu(code, a:UOp, b:UOp, acc:UOp|None) -> UOp:
  """An op of the FPU, which works in place: its result is in the Dst buffer it's stored to. acc is that buffer, for the ops that also read it.
  Without one it has no shape yet, that of the store is it, and tinybh.dsl's `d += ` gives it its acc"""
  args = [faces(x) for x in (a, b)] + ([] if acc is None else [acc])
  return native(code, *args, like=acc) if acc is not None else UOp.native(code, dtype=dtypes.float32).call(*args)
def mvmul(srca:UOp, srcb:UOp, acc:UOp|None=None, phases:int=0) -> UOp:
  """acc[m, n] += srcb[m] @ srca[n], tiles of K x 16 and up to 16 x K. With one tile of SrcB the m axis can go. An operand of this or of an elw*
  can be in Dst instead of L1: it costs a move of 4 rows a cycle, and is truncated to the 10 bit mantissas of SrcA and SrcB as one from L1 is"""
  return _fpu(MVMUL(phases), srca, srcb, acc)
def elwadd(a:UOp, b:UOp, acc:UOp|None=None, bcast=tt.Broadcast.NONE, add:bool=False) -> UOp:
  """a + b, and with add= also + what is in acc"""
  return _fpu(ELW(Ops.ADD, bcast, add), a, b, acc)
def elwsub(a:UOp, b:UOp, acc:UOp|None=None, bcast=tt.Broadcast.NONE, add:bool=False) -> UOp: return _fpu(ELW(Ops.SUB, bcast, add), a, b, acc)
def elwmul(a:UOp, b:UOp, acc:UOp|None=None, bcast=tt.Broadcast.NONE, phases:int=0) -> UOp:
  """acc += a * b: the hardware has no product that doesn't add"""
  return _fpu(ELW(Ops.MUL, bcast, True, phases), a, b, acc)
def adds(code) -> bool:
  """Whether an op of the FPU adds to what Dst holds"""
  return isinstance(code, MVMUL) or isinstance(code, ELW) and code.acc
def transpose(x:UOp) -> UOp: return native(TRANSPOSE(), x:=faces(x), like=x)
def faces(x:UOp) -> UOp:
  """An L1 view of a block float dtype as the faces in it, which is what an op reads. The ops of this file do it themselves"""
  return bfp(x.bitcast(dtypes.uint8), _bits(x.dtype)) if x.dtype in dtypes.bfps else x
def bfp(x:UOp, bits:int) -> UOp:
  """An L1 operand of the FPU, or an unpack to a bf16 Dst: the uint8 view x holds faces of 8 (272 bytes) or 4 bit (144 bytes) block floats.
  A 32x32 tile is l1(rows=68, dtype=uint8) or rows=36. A negative zero in them reads as -inf"""
  faces, rest = divmod(int(prod(x.shape)), 16 + 32*bits)
  if bits not in (4, 8) or rest or x.dtype is not dtypes.uint8: raise ValueError(f"bfp{bits} faces are {16 + 32*bits} uint8, not {x.dtype} {x.shape}")
  return UOp.native(BFP(bits), shape=(faces, 16, 16), dtype=dtypes.bfloat16).call(x)
def tileize(x:UOp) -> UOp:
  """The L1 view x[r, c, 1, 16], r rows of c x 16 as a row-major tensor has them, read as c tiles of r x 16, to Dst or to the FPU. Rows of a wider
  buffer lie its pitch apart. Costs an UNPACR per row and tile"""
  return UOp.native(TILEIZE(), shape=(x.shape[1], x.shape[0], 16), dtype=x.dtype).call(x)
def pack(x:UOp, relu:bool=False, cols:int=16, fill:float=0.0, l1_acc:UOp|bool=False, untileize:bool=False) -> UOp:
  """Only for what the packer does on the way: put(l1, dst) packs. l1_acc: add to what L1 holds, a bool of the loops around it too.
  untileize: c tiles of r x 16 go to a view [r, c, 1, 16], tileize's inverse"""
  acc = () if l1_acc is False else (UOp.const(True, dtypes.bool) if l1_acc is True else l1_acc,)
  shape = (x.shape[-2], int(prod(x.shape[:-2])), 1, 16) if untileize else x.shape
  return UOp.native(PACKER(relu, cols, fill, untileize), shape=shape, dtype=x.dtype).call(x, *acc)
def share(src:UOp, g:Group) -> UOp: return native(SHARE(), src, g.n, g.me, g.lead, g.coord, g.rect, like=src)
def exchange(src:UOp) -> UOp:
  """Swap L1 data with the same worker on the peer. Launch both kernels together with matching cores, sizes and trip counts."""
  return native(EXCHANGE(), src, like=src)

def send(src:UOp, to:UOp, frm:UOp) -> UOp:
  """For put(l1, send(...)): this core's src goes to that buffer on the core `to`, and it gets there what the core `frm` sends, as counted by the
  loops around it. They are coord()s, 0 for nobody: then nothing goes, or the buffer stays as it is. It takes NoC1, which runs up and left"""
  return native(SEND(), src, to, frm, like=src)
def gather(src:UOp, to:UOp, count:int|UOp) -> UOp:
  """For out[slot] = gather(src, to, count): each core with to!=0 writes src to out[slot] on core `to` over NoC1; cores with count!=0 wait for
  `count` arrivals into `out`."""
  return native(GATHER(), src, _int(to), _int(count), like=src)
def load_lreg(n:int, value:UOp) -> tuple[UOp, UOp]:
  """The two raw_tensix words that put an int32 or float32 the RISC computes in every lane of LReg n, for lregs.lreg(n)"""
  v = value.bitcast(dtypes.uint32) if value.dtype is dtypes.float32 else value.cast(dtypes.uint32)
  return dyn(tt.SFPLOADI(lreg=n, mode=tt.LoadImm.UPPER), v >> 16), dyn(tt.SFPLOADI(lreg=n, mode=tt.LoadImm.LOWER), v & 0xffff)
def _is_const(x:UOp) -> bool: return x.op is Ops.CONST or x.op is Ops.CAST and _is_const(x.src[0])
def sfpu(fxn:Callable[..., UOp|float], *xs:UOp, thread:int=MATH, like:UOp|None=None, span:int=1) -> UOp:
  """fxn of a lane of each x, in tinygrad ops and those of lregs.py, for each lane of the result, which is like the first tile in xs or `like`.
  An x of shape () is a value the RISC computes, an int32 or float32 that is the same in every lane: a Variable, a RANGE, a SPECIAL, integer
  arithmetic on them. It costs an LReg for the whole op (7, then down, past those fxn names) and, each time the op runs, two words the RISC
  builds and pushes. It is short for raw_tensix(d, thread, load_lreg(7, x), d) and then lregs.lreg(7) in fxn, and makes the same words.
  An x of one tile, where the result has more, is read again for each of them. If no x is a tile and there is no `like`, the result has no shape
  yet: that of the store is it.
  fxn runs per 4 rows and column half, 32 lanes. span: how many of those, in that order, each run stores its result to: 2 for all 16 columns,
  max(2, rows//2) for a whole tile, 0 for all of the result. The operands are then where the first of them is, lregs.at() reads the others"""
  out = like if like is not None else max((x for x in xs if x.shape != ()), key=lambda x: prod(x.shape), default=None)
  xs = tuple(x.cast(dtypes.int32) if x.dtype is dtypes.weakint else x for x in xs)
  # a constant is part of fxn, the operands are what it's a function of
  slots = itertools.count()
  body = fxn(*[x if _is_const(x) else UOp.param(next(slots), x.dtype, (), addrspace=AddrSpace.ALU) for x in xs])
  xs = tuple(x for x in xs if not _is_const(x))
  dtype = scalar_dtype(body.dtype if isinstance(body, UOp) else dtypes.from_py(body)) if out is None else out.dtype
  if not isinstance(body, UOp): body = UOp.const(body, dtype)
  if body.dtype in dtypes.weaks: body = body.cast(dtype)
  return UOp.native(SFPU(thread, span), body if out is None else body.expand(out.shape)).call(*xs)
def sfpmacro(x:UOp, words:tuple[tt.Tensix, ...], templates:tuple[tt.Tensix, ...]=(), seqs:tuple[Seq, ...]=(), setup:tuple[tt.Tensix, ...]=(),
             thread:int=MATH, store_format:tt.SfpuFormat=tt.SfpuFormat.FP32) -> UOp:
  """Your words, once per 4 rows and column half of x: the Dst addresses in them are relative to it"""
  return native(SFPMACRO(tuple(map(int, words)), tuple(map(int, templates)), seqs, tuple(map(int, setup)), store_format, thread), x, like=x)
def relu(x:UOp, thread:int=MATH) -> UOp: return sfpu(lambda v: v.maximum(0.0), x, thread=thread)
def dst_reduce(x:UOp, op:Ops, like:UOp, axis:tuple[int, ...]=(1, 2), thread:int=MATH) -> UOp:
  """ADD or MAX of x, (n, rows, 16) in Dst, over axis, broadcast to `like` along it, in float32 or int32. An sfpu() with at() and the folds of
  lregs.py, which you can also mix into your own. axis: (2,) each row, (1, 2) each tile, (0,) or (0, 2) also or only across the tiles,
  (0, 1, 2) everything. Cycles to add up a tile of 16 rows, 8 or 1 to a tile: 53, 45, 36, its MAX 61, 49, 37, and each of its rows 105, 53, 26.
  Each further tile is 16 loads and ops: add many up in a loop first"""
  (n, rows), over = map(int, x.shape[:2]), [a in axis for a in range(3)]
  if over[1] and not over[2]: raise NotImplementedError("dst_reduce over the rows alone: the columns of a tile are in two halves, reduce both")
  def fold(v:UOp) -> UOp:
    y = functools.reduce(lambda a,b: a.alu(op, b), [lregs.at(v, t, r, bool(h)) for t in range(n if over[0] else 1)
                                                    for r in range(0, rows if over[1] else 1, 4) for h in range(1 + over[2])])
    if over[1]: y = lregs.fold_rows(y, op, min(4, rows))
    return lregs.fold_cols(y, op) if over[2] else y
  return sfpu(fold, x, thread=thread, like=like, span=1 if not over[2] else 2 if not over[1] else 0 if over[0] else max(2, int(like.shape[-2])//2))
def dst_bcast(x:UOp, kind:tt.Broadcast, like:UOp, row:int=0) -> UOp:
  """Dst to Dst, all 32 bits: row `row`, that row's first element (SCALAR) or the first COLUMN of x in all of `like`. x has 1 tile or as many
  as `like`, up to 4. It is MOVD2B and MOVB2D on the math thread and a bank of SrcB given by the unpack thread, twice for a 32 bit Dst:
  34 cycles for a tile, 44 for a column"""
  return native(BCAST(kind, row), x, like=like)
def raw_tensix(out:UOp, thread:int, words:tuple[tt.Tensix|UOp, ...], *reads:UOp, config:tuple[cfg.Set, ...]=(), replay:int=0) -> UOp:
  """The value of `out` that these words leave there. The Dst rows of a half and pinned L1 addresses are yours to write into them.
  A word can be dyn(word, value): the RISC computes value, ors it into the word (keep it inside its field) and pushes that, in order"""
  dynamic = any(isinstance(w, UOp) for w in words)
  stmts = [UOp(Ops.LINEAR, src=tuple(w if isinstance(w, UOp) else tx(w)[0] for w in words))] if dynamic else []
  return native(RAW(thread, () if dynamic else tuple(int(cast(int, w)) for w in words), config, replay, len(reads)), *reads, *stmts, like=out)
def raw_rv32(out:UOp, risc:int, stmts:tuple[UOp, ...], *reads:UOp) -> UOp:
  """The value of `out`, L1, Dst or DRAM, that these statements of any RISC leave there: RV32 ones (mem_ld, mem_st, fw_call, RANGE and END), and on a
  TRISC tx, dyn, config and config_dyn too. addr and scalar say where the buffers are, params are the NoC library's buf_ptr"""
  return native(RAW(risc, reads=len(reads)), *reads, UOp(Ops.LINEAR, src=tuple(stmts)), like=out)
def dst_bitcast(x:UOp, dtype:DType) -> UOp: return x.bitcast(dtype)

Cores = int|Callable[..., int|UOp]|None
def _cores(cores:Cores, params:tuple[UOp, ...]) -> int|UOp: return grid().workers if cores is None else cores(*params) if callable(cores) else cores

def kernel(name:str, fxn:Callable[..., UOp], cores:Cores=None, estimates:Estimates|None=None, lines:Sequence[str]=()) -> Callable[..., UOp]:
  """A Tensor.custom_kernel of fxn(*params), which returns the kernel's last STOREs ended, run on the first `cores` cores, column by column: all
  the card has, if you don't say. cores may be a callable of *params returning a symbolic count (gates core_id < cores at launch, up to cores.vmax).
  lines: where each STORE was written, in the order they run, if that is the only one there is"""
  def build(*params:UOp) -> UOp:
    with numbered(): body, c = fxn(*params), _cores(cores, params)
    most = c if isinstance(c, int) else int(c.vmax)
    for u in body.toposort():
      if u.op is Ops.SPECIAL and u.arg == "core_id" and u.src[0].vmax < most:
        raise ValueError(f"{name} runs on {most} cores, but has a core_id({u.src[0].vmax}): it would be taken for less than it is")
    return UOp.sink(body, UOp.special(c, "cores"), arg=KernelInfo(name=name, opts_to_apply=(), estimates=estimates, lines=tuple(lines)))
  return build

def kernel_5risc(name:str, fxn:Callable[..., dict[int, Any]], cores:Cores=None, ctrl:int=0, flags:int=0,
                 estimates:Estimates|None=None) -> Callable[..., UOp]:
  """A Layer 2 Tensor.custom_kernel: fxn(*params) returns {risc: stream} or {risc: (stream, reserved_replay_slots)}."""
  def build(*params:UOp) -> UOp:
    c = _cores(cores, params)
    streams = fxn(*params)
    roles:list[UOp] = []
    for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
      entry = streams.get(t, ())
      body:Sequence[UOp]
      if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], int): body, replay = entry
      else: body, replay = entry, 0
      roles.append(UOp(Ops.LINEAR, src=tuple(body), arg=Role(t, replay)))
    return UOp.sink(*roles, UOp.special(c, "cores"), UOp.native(L2(ctrl, flags)), *params,
                    arg=KernelInfo(name=name, opts_to_apply=(), estimates=estimates))
  return build

def load_uir(source:str|pathlib.Path, **params:int|float) -> UOp:
  """Load a TT kernel from UIR text or a .uir file, optionally specializing TEMPLATE params."""
  from tinybh.ir.uir import parse_uir
  text = source.read_text(encoding="utf-8") if isinstance(source, pathlib.Path) else source
  with Context(SPEC=0): u = parse_uir(text)
  return u.specialize(**params) if params else u

def _placeholder(s:UOp, i:int) -> UOp:
  if s.is_variable: return s.replace(arg=replace(s.arg, slot=i, val=None))
  if s.addrspace in (None, AddrSpace.ALU) and s.base.op is not Ops.COPY:
    # a constant is passed too, so the kernel must not be made for its value. Whether it's negative it may know: that is most of what helps an index
    lo, hi = s.vmin, s.vmax
    vv = (0 if lo >= 0 else dtypes.int32.min, dtypes.int32.max) if isinstance(lo, int) and s.dtype is not dtypes.bool and s.op is Ops.CONST else \
      (lo, hi) if isinstance(lo, int) and isinstance(hi, int) else None
    return UOp.param(i, scalar_dtype(s.dtype), (), vmin_vmax=vv, addrspace=AddrSpace.ALU)
  if s.addrspace is AddrSpace.LOCAL:
    return UOp.param(i, s.dtype, s.max_shard_shape if all_int(s.shape) else (s.max_numel(),), addrspace=AddrSpace.LOCAL)
  return UOp.placeholder_like(s, i) if all_int(s.shape) else UOp.placeholder((s.max_numel(),), s.dtype, i)

def _whole(u:UOp) -> tuple[UOp, int]|None:
  """The storage that u is a slice of and the element it starts at, None if u is all of its storage. What it isn't is a copy: that takes a kernel"""
  if u.addrspace in (None, AddrSpace.ALU) or u.has_buffer_identity(after_ok=True): return None
  if (v:=u.contiguous_view()) is None or not v[0].has_buffer_identity(after_ok=True):
    raise ValueError(f"a kernel takes a Tensor that lies in one piece in a buffer, not {u.shape} of {u.base.shape}: realize() it or slice its first axes")
  return v
def _call(kern:UOp|Callable[..., UOp], args:tuple[Any, ...], grad_fxn:Callable|None=None) -> tuple[list[tuple[Any, UOp]], UOp]:
  """The args that are passed, each with its UOp, and the CALL. A number isn't: it's compiled into the kernel. A Variable or UOp.const(number) is.
  Of a slice the storage is passed, and after all args where in it the slice starts: any slice of that size is the same program"""
  from tinybh.tensor import Tensor
  passed = [(a, a.uop if isinstance(a, Tensor) else a) for a in args if not isinstance(a, (int, float))]
  of = [_whole(u) for _,u in passed]
  starts = {i:len(passed) + n for n,i in enumerate(i for i,w in enumerate(of) if w is not None)}
  # Preserve 16-byte alignment in the symbolic L1 offset so unpack and pack
  # can address slices without specializing the program for each start.
  units = {i:16 // u.dtype.itemsize if u.addrspace is AddrSpace.LOCAL and w[1]*u.dtype.itemsize % 16 == 0 else 1
           for i,((_,u),w) in enumerate(zip(passed, of)) if w is not None}
  def param(i:int, u:UOp) -> UOp:
    if (w:=of[i]) is None: return _placeholder(u, i)
    limit = (int(w[0].numel()) - int(prod(u.shape))) // units[i]
    start = UOp.param(starts[i], dtypes.int32, (), vmin_vmax=(0, limit), addrspace=AddrSpace.ALU)
    if units[i] > 1: start = start * units[i]
    return UOp.param(i, u.dtype, int(w[0].numel()), addrspace=u.addrspace).shrink(((start, start + int(prod(u.shape))),)).reshape(u.shape)
  slots = itertools.count()
  params = [UOp.const(a, dtypes.int32 if isinstance(a, int) else dtypes.float32) if isinstance(a, (int, float)) else
            param(i:=next(slots), passed[i][1]) for a in args]
  if not isinstance(kern, UOp): body = kern(*params)
  elif len(passed) == len(args) and not starts: body = kern
  else:
    ps = {p:params[p.arg.slot] for p in kern.toposort() if p.op is Ops.PARAM and p.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.ALU)}
    def given(p:UOp, v:UOp) -> UOp:
      if (w:=v.src[0] if v.op is Ops.RESHAPE else v).op is Ops.PARAM: return p.replace(arg=replace(p.arg, slot=w.arg.slot))
      return v.cast(p.dtype) if p.addrspace is AddrSpace.ALU else with_storage(v, p.dtype).reshape(p.shape)
    body = kern.substitute({p:given(p, v) for p,v in ps.items()}, walk=True)
  srcs = [u if w is None else w[0] for (_,u),w in zip(passed, of)] + [UOp.const(w[1] // units[i]) for i,w in enumerate(of) if w is not None]
  return passed, body.call(*srcs, grad_fxn=grad_fxn)
def _after(u:UOp, call:UOp) -> UOp:
  """u once the call has run: of a slice, its storage is"""
  return u.after(call) if (w:=_whole(u)) is None else u.substitute({w[0]: w[0].after(call)}, walk=True)
def run_kernel(kern:UOp|Callable[..., UOp], *args:Any, grad_fxn:Callable|None=None) -> list[Any]:
  """Run a TT kernel (Layer 1/2 builder or parsed .uir SINK) on Tensors, Variables or other UOps the host computes, and numbers.
  Returns every Tensor arg as it is after the kernel, the args themselves stay what they were: launch() updates them instead"""
  from tinybh.tensor import Tensor
  passed, call = _call(kern, args, grad_fxn)
  return [Tensor(_after(u, call)) for a,u in passed if isinstance(a, Tensor)]
def launch(kern:UOp|Callable[..., UOp], *args:Any) -> list[Any]:
  """run_kernel in place: the Tensors the kernel stores to are their new contents from here on, and what this returns, in the order of args. If one is
  a slice so is the Tensor it was taken from, and its other slices. Like run_kernel it's lazy, nothing runs before a realize(). Realize what a
  launch wrote no later than what overwrites its inputs"""
  from tinybh.tensor import Tensor, all_tensors, _launches, flush_launches
  flat = bool(_launches) and not any(isinstance(a, Tensor) and isinstance(a.device, tuple) for a in args)
  if flat:
    pending = [a for a in args if isinstance(a, Tensor) and a.uop.base.needs_storage() and a.uop.storage_base.op is not Ops.ALLOC]
    if pending: Tensor.realize(*pending)
    # Give new tensor storage a stable identity without allocating device memory.
    allocs = {a.uop.storage_base for a in args if isinstance(a, Tensor) and a.uop.storage_base.op is Ops.ALLOC}
    if allocs:
      from tinybh.tensor import _apply_map_to_tensors
      _apply_map_to_tensors({u:UOp.new_buffer(u.device, u.max_numel(), u.dtype, addrspace=u.addrspace) for u in allocs}, "launch")
  else: flush_launches()
  passed, call = _call(kern, args)
  stored = sorted({b.arg.slot for u in call.body.toposort() if u.op is Ops.STORE and (b:=u.src[0].buf_uop).op is Ops.PARAM})
  if not stored: raise ValueError(f"{call.body.arg.name} has no STORE to an argument to tell what it writes (is it a kernel_5risc?): use run_kernel")
  if any(not isinstance(passed[i][0], Tensor) for i in stored): raise TypeError(f"{call.body.arg.name} writes an argument that isn't a Tensor")
  if flat: _launches[-1].append(call)
  else:
    # Every view, including a full reshape, observes one version of the same storage.
    def viewed(u:UOp) -> UOp:
      while u.op in GroupOp.Movement or u.op is Ops.BITCAST: u = u.src[0]
      return u
    updates = {u:u.after(call) for i in stored for u in (viewed(passed[i][1]),)}
    for ref in list(all_tensors):
      if (t:=ref()) is not None and (base:=viewed(t.uop)) in updates:
        t.uop = t.uop.substitute({base:updates[base]}, walk=True)
  return [passed[i][0] for i in stored]

class TTRenderer(Renderer):
  device = "TT"
  has_local = has_shared = False
  def supported_dtypes(self):
    return {dtypes.float, dtypes.bfloat16, dtypes.half, dtypes.fp8e4m3, dtypes.int, dtypes.uint, dtypes.bool, dtypes.uint8}
  def is_lowered(self, sink:UOp) -> bool: return any(u.op is Ops.SPECIAL and u.arg == "cores" for u in sink.src)
  def assemble_program(self, prg:UOp, sink:UOp) -> UOp:
    from tinybh.compiler.lower import assemble
    image, estimates = assemble(sink)
    if sink.arg.estimates is None: sink = sink.replace(arg=replace(sink.arg, estimates=estimates))
    return prg.replace(src=(sink, UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=image)))
  def asm(self, prg:UOp, sink:UOp) -> bytes:
    from tinybh.compiler.lower import compile_kernel
    if not self.is_lowered(sink): raise NotImplementedError(f"TT only runs kernels written with tinybh.compiler, not {sink.arg.name}")
    return compile_kernel(sink)

__all__ = [
  "UNPACK", "MATH", "PACK", "BRISC", "NCRISC",
  "MVMUL", "ELW", "TRANSPOSE", "BFP", "TILEIZE", "ADDR", "SCALAR", "BCAST", "SFPU", "Seq", "SFPMACRO", "PACKER",
  "SHARE", "SEND", "GATHER", "EXCHANGE", "RAW", "L2", "Role", "NATIVES",
  "Broadcast", "SfpuFormat", "Field", "Set", "Space",
  "Config", "ConfigDyn", "Record", "Settle", "SETTLE", "tx", "dyn", "config", "config_dyn",
  "grid", "core_id", "core_x", "core_y", "coord", "Group", "mcast", "mcast_row", "mcast_rows", "mcast_col", "mcast_all",
  "l1", "dst", "tiles", "put", "accumulate", "when", "addr", "scalar", "dst_bitcast",
  "native", "mvmul", "elwadd", "elwsub", "elwmul", "transpose", "bfp", "faces", "tileize", "pack", "share", "send", "gather", "exchange", "load_lreg", "sfpu",
  "sfpmacro", "relu", "dst_reduce", "dst_bcast", "raw_tensix", "raw_rv32",
  "kernel", "kernel_5risc", "load_uir", "run_kernel", "launch", "TTRenderer",
]
