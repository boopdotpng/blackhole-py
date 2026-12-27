from contextvars import ContextVar
from dataclasses import replace
from enum import Enum
from functools import partial, update_wrapper
from math import prod
from types import FunctionType

from tinybh.asm import S0, ZERO, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.dtype import dtypes
from tinybh.runtime import P150, abi
from tinybh.runtime.card import Workers

from .hazard import Scoreboard, check_words, validate
from .select import InstPlan
from .split import COUNTERS, semaphore
from .uop import (
  BRISC,
  MATH,
  NCRISC,
  PACK,
  TX,
  UNPACK,
  Base,
  Multicast,
  val,
)

_raw_stream: ContextVar["Stream | None"] = ContextVar("_raw_stream", default=None)
_TENSIX_OPS = {
  k: v for k, v in vars(tt).items() if isinstance(v, partial) and isinstance(v.func, type) and issubclass(v.func, tt.Inst)
}
_TENSIX_ENUMS = {
  k: v for k, v in vars(tt).items() if isinstance(v, type) and issubclass(v, Enum) and not k.startswith("_") and k not in ("Enum", "IntEnum", "IntFlag", "O")
}
_CFG_EXPORTS = {
  k: getattr(cfg, k)
  for k in ("THREAD", "ADDR_MOD", "PACK_ADDR_MOD", "MATH", "UNPACK", "PACK", "SWIZZLE_32B", "REMAP_ADDRS", "SCRATCH", "DataFormat")
}


def _coerce_enum(enum, v):
  if enum is None or not isinstance(v, str):
    return v
  out = 0
  for part in v.split("|"):
    out |= enum[part.strip().upper()]
  return out


def _build_ten(op, *args, **kwargs):
  cls, off = op.func, len(op.args)
  args = tuple(_coerce_enum(cls._fields[off + i].enum, v) if off + i < len(cls._fields) else v for i, v in enumerate(args))
  if kwargs:
    fmap = cls._field_map
    kwargs = {k: _coerce_enum(fmap[k].enum, v) if k in fmap else v for k, v in kwargs.items()}
  return op(*args, **kwargs)


class _RawLoop:
  def __init__(self, stream, n):
    self.s, self.n = stream, n

  def __enter__(self):
    s = self.s
    self.i, self.lim, self.top, self.end = s.vreg(), s.li(self.n), s.label(), s.label()
    s.emit(RInst("li", self.i, imm=0))
    s.emit(RInst("beq", rs1=self.lim, rs2=ZERO, label=self.end))
    s.emit(RInst("label", label=self.top))
    return self.i

  def __exit__(self, exc_type, *_):
    if exc_type is not None:
      return
    s = self.s
    if s.role >= UNPACK:
      s.score.boundary()
    s.emit(RInst("addi", self.i, self.i, imm=1))
    s.emit(RInst("blt", rs1=self.i, rs2=self.lim, label=self.top))
    s.emit(RInst("label", label=self.end))

  def __iter__(self):
    with self as i:
      yield i


class _CfgProxy:
  def __call__(self, *settings):
    _cur_stream().cfg(*settings)

  def __getattr__(self, name):
    return getattr(cfg, name)


def _cur_stream():
  if (s := _raw_stream.get()) is None:
    raise RuntimeError("call inside `with brisc/ncrisc/unpack/math/pack:`")
  return s


_RAW_NS = {
  **_TENSIX_ENUMS,
  **_CFG_EXPORTS,
  **{name: (lambda *a, _op=op, **kw: _cur_stream().ten(_build_ten(_op, *a, **kw))) for name, op in _TENSIX_OPS.items()},
  "cfg": _CfgProxy(),
  "read": lambda *a, **kw: _cur_stream().read(*a, **kw),
  "write": lambda *a, **kw: _cur_stream().write(*a, **kw),
  "signal": lambda *a, **kw: _cur_stream().signal(*a, **kw),
  "wait": lambda *a, **kw: _cur_stream().wait(*a, **kw),
  "loop": lambda n: _cur_stream().loop(n),
}


class Stream(RV32Builder):
  def __init__(self, role, *, audit=True):
    super().__init__()
    self.role = role
    self.score = Scoreboard(role, self.word)
    self.audit = [] if audit else None
    self.ctrl_end = 0
    self._tokens = []

  def __enter__(self):
    self._tokens.append(_raw_stream.set(self))
    return self

  def __exit__(self, *_):
    _raw_stream.reset(self._tokens.pop())

  def __getattr__(self, name):
    if (op := _TENSIX_OPS.get(name) or _TENSIX_OPS.get(name.upper())) is not None:
      return lambda *a, _op=op, **kw: self.ten(_build_ten(_op, *a, **kw))
    raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

  def _touch_ctrl(self, addr, size=4):
    if abi.KERNEL_CTRL <= addr < abi.KERNEL_CTRL + abi.CTRL_MAX:
      self.ctrl_end = max(self.ctrl_end, addr + size - abi.KERNEL_CTRL)

  def word(self, w):
    if self.role < UNPACK:
      raise ValueError("only TRISCs can issue Tensix instructions")
    if self.audit is None:
      validate(w)
    else:
      self.audit.append(w)
    self.words(tt.inline(int(w)))

  def ten(self, *words):
    self.score.tx(*words)

  def cfg(self, *settings):
    self.score.configure(*settings)

  def _noc_stream(self, arg, local, nbytes, off=0, post_addr=0, post_val=0):
    desc = abi.KERNEL_CTRL + 80 * self.role
    self._touch_ctrl(desc, 80)
    if post_addr:
      self._touch_ctrl(post_addr, 4)
    for i, v in enumerate(
      (
        self.op("addi", S0, imm=8 * arg),
        self.li(off),
        ZERO,
        self.li(local),
        self.li(nbytes),
        self.li(1),
        self.li(1),
        ZERO,
        self.li(post_addr),
        self.li(post_val),
      )
    ):
      self.st(ZERO, v, desc + i * 4)
    self.emit(RInst("fence"))
    self.fw.stream(desc)

  def read(self, arg, to, nbytes, *, off=0, post_addr=0, post_val=0):
    if self.role != BRISC:
      raise ValueError("only BRISC/NCRISC can issue NoC transfers, use BRISC for reads")
    self._noc_stream(arg, to, nbytes, off, post_addr, post_val)

  def write(self, src, arg, nbytes, *, off=0, post_addr=0, post_val=0):
    if self.role != NCRISC:
      raise ValueError("only BRISC/NCRISC can issue NoC transfers, use NCRISC for writes")
    self._noc_stream(arg, src, nbytes, off, post_addr, post_val)

  def signal(self, addr, value=1):
    self._touch_ctrl(addr, 4)
    if self.role >= UNPACK:
      self.score.boundary(forget=())
      pc = self.li(cfg.PC_BUF)
      self.st(pc, ZERO, 4)
      self.op("andi", self.ld(pc, 4), imm=0)
    else:
      self.fw.drain()
    self.st(ZERO, self.li(value), addr)
    self.emit(RInst("fence"))

  def wait(self, addr, target=1):
    self._touch_ctrl(addr, 4)
    if self.role < UNPACK:
      self.fw.wait(addr, target)
    else:
      top, tgt = self.label(), self.li(target)
      self.emit(RInst("label", label=top))
      self.emit(RInst("fence"))
      self.emit(RInst("blt", rs1=self.ld(ZERO, addr), rs2=tgt, label=top))
      self.emit(RInst("fence"))

  def loop(self, n):
    return _RawLoop(self, n)

  def assemble(self):
    if self.audit is not None:
      check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)


class RawStreams:
  def __init__(self):
    self.brisc, self.ncrisc, self.unpack, self.math, self.pack = (Stream(i) for i in range(5))

  def compile(self, *, cores, name="", ctrl=None, scratch=(), grid=None):
    from tinybh.helpers import VIZ

    streams = self.brisc, self.ncrisc, self.unpack, self.math, self.pack
    ctrl = max(s.ctrl_end for s in streams) if ctrl is None else ctrl
    if not 1 <= cores <= 140 or not 0 <= ctrl <= abi.CTRL_MAX:
      raise ValueError("invalid cores or control size")
    built = tuple(s.assemble() for s in streams)
    prog = abi.Program.pack(tuple(b[0] for b in built), active=cores, name=name, ctrl=ctrl, scratch=scratch)
    if VIZ:
      from tinybh.tools.viz import record_raw_program

      record_raw_program(prog, grid=grid, assembly=tuple(b[1] for b in built))
    return prog


def launch_config(grid, cores, card=None):
  if isinstance(cores, Workers):
    if card is not None and card is not cores.card:
      raise ValueError("kernel inputs and workers must share a device")
    card, cores = cores.card, len(cores)
  if card is not None:
    if grid is not None and grid != card.grid:
      raise ValueError("grid does not match the selected device")
    grid = card.grid
  grid = grid or P150
  n = grid.workers if cores is None else cores
  if type(n) is not int or not 1 <= n <= grid.workers:
    raise ValueError(f"invalid worker count {n} for {grid.label}")
  return grid, n


class RawKernel:
  def __init__(self, fn, *, cores=None, ctrl=None, scratch=()):
    update_wrapper(self, fn)
    self.fn, self.cores, self.ctrl, self.scratch = fn, cores, ctrl, scratch

  def compile(self, *args, grid=None, cores=None, ctrl=None, scratch=None, **kwargs):
    s = RawStreams()
    env = {
      **self.fn.__globals__,
      **_RAW_NS,
      "brisc": s.brisc,
      "ncrisc": s.ncrisc,
      "unpack": s.unpack,
      "math": s.math,
      "pack": s.pack,
    }
    bound = FunctionType(self.fn.__code__, env, self.fn.__name__, self.fn.__defaults__, self.fn.__closure__)
    bound.__kwdefaults__ = self.fn.__kwdefaults__
    bound(*args, **kwargs)
    grid, n = launch_config(grid, self.cores if cores is None else cores)
    return s.compile(
      cores=n,
      name=self.fn.__name__,
      ctrl=self.ctrl if ctrl is None else ctrl,
      scratch=self.scratch if scratch is None else scratch,
      grid=grid,
    )

  def explain(self, *args, **kwargs):
    from tinybh.tools.disasm import disassemble

    prog = self.compile(*args, **kwargs)
    print(f"{prog.name}: {prog.cores} core(s), {len(prog.image)} B, ctrl={prog.ctrl:#x}")
    for tab in disassemble(prog.image):
      print(f"\n[{tab['name']}]\n{tab['src']}")


def raw_kernel(fn=None, *, cores=None, ctrl=None, scratch=()):
  """Write the five RISC streams directly. The author supplies synchronization and data movement."""
  if fn is None:
    return lambda f: RawKernel(f, cores=cores, ctrl=ctrl, scratch=scratch)
  return RawKernel(fn, cores=cores, ctrl=ctrl, scratch=scratch)


def _depends(v, index):
  return v is index or any(_depends(s, index) for s in v.src)


class Emitter(Stream):
  def __init__(self, p, role, credits):
    # Generated streams already issue through the scoreboard. Check fields
    # at issue and audit opaque REPLAY bodies separately in _prepare_replay.
    super().__init__(role, audit=False)
    self.credits = credits
    self.p = p
    self.args = {x.id: 8 * i for i, x in enumerate(p.inputs + p.outputs)}
    self.args.update({i: self.args[s.output] for i, s in p.placement.items() if s.output is not None})
    base = 8 * (len(p.inputs) + len(p.outputs))
    self.param_offs = {i: base + 4 * i for i in range(len(p.params))}
    self.indices, self.control = {}, []
    self.scalar_stack = [{}]
    self.dma_dirty, self.region_dirty, self.region_forget = False, [], []
    self.replay_body, self.mop_cfg = None, None
    self.resident_bodies = {}
    self.stepped = {}
    self.branches = {o.id for o in p.ops if o.kind == "IF"}

  def _drain_dma(self):
    if self.dma_dirty:
      self.fw.drain()
      self.dma_dirty = False

  def scalar(self, v):
    if isinstance(v, int):
      return self.li(v)
    if v.op == "const":
      return self.li(v.arg)
    if v.op == "index":
      return self.indices[v.arg]
    key = id(v)
    for scope in reversed(self.scalar_stack):
      if (hit := scope.get(key)) is not None and hit[0] is v:
        return hit[1]
    res = self._scalar(v)
    self.scalar_stack[-1][key] = (v, res)
    return res

  def _scalar(self, v):
    if v.op == "special":
      return self.ld(ZERO, {"id": abi.CORE_ID, "x": abi.CORE_X, "y": abi.CORE_Y}[v.arg])
    if v.op == "param":
      return self.ld(S0, self.param_offs[v.arg[0]])
    if v.op == "load_l1":
      x, (idx,) = v.arg, v.src
      self._drain_dma()
      addr = self.address(x)
      if idx.op == "const" and -2048 <= idx.arg * 4 <= 2047:
        return self.ld(addr, idx.arg * 4)
      return self.ld(self.op("add", addr, self.op("slli", self.scalar(idx), imm=2)), 0)
    if v.op == "clamp":
      x, lo, hi = v.src
      xv = self.scalar(x)
      if x.vmin < lo.arg:
        lov = self.scalar(lo)
        m = self.op("sub", ZERO, self.op("slt", xv, lov))
        xv = self.op("xor", xv, self.op("and", m, self.op("xor", lov, xv)))
      if x.vmax > hi.arg:
        hiv = self.scalar(hi)
        m = self.op("sub", ZERO, self.op("slt", hiv, xv))
        xv = self.op("xor", xv, self.op("and", m, self.op("xor", hiv, xv)))
      return xv
    if v.op == "mul":
      a, b = v.src
      if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0:
        return self.op("slli", self.scalar(a), imm=b.arg.bit_length() - 1)
      if a.op == "const" and a.arg > 0 and (a.arg & (a.arg - 1)) == 0:
        return self.op("slli", self.scalar(b), imm=a.arg.bit_length() - 1)
    elif v.op == "rem":
      a, b = v.src
      if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0:
        return self.op("andi", self.scalar(a), imm=b.arg - 1) if b.arg <= 2048 else self.op("and", self.scalar(a), self.li(b.arg - 1))
    elif v.op == "div":
      a, b = v.src
      if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0:
        return self.op("srli", self.scalar(a), imm=b.arg.bit_length() - 1)
    elif v.op in ("sll", "sra") and v.src[1].op == "const":
      return self.op(v.op + "i", self.scalar(v.src[0]), imm=v.src[1].arg)
    elif v.op in ("add", "and", "or", "xor", "slt") and v.src[1].op == "const" and -2048 <= v.src[1].arg <= 2047:
      return self.op({"add": "addi", "and": "andi", "or": "ori", "xor": "xori", "slt": "slti"}[v.op], self.scalar(v.src[0]), imm=v.src[1].arg)
    elif v.op == "add" and v.src[0].op == "const" and -2048 <= v.src[0].arg <= 2047:
      return self.op("addi", self.scalar(v.src[1]), imm=v.src[0].arg)
    elif v.op == "sub" and v.src[1].op == "const" and -2047 <= v.src[1].arg <= 2048:
      return self.op("addi", self.scalar(v.src[0]), imm=-v.src[1].arg)
    a, b, *rest = map(self.scalar, v.src)
    if v.op == "select":
      (c,) = rest
      return self.op("xor", c, self.op("and", self.op("sub", ZERO, self.op("sltu", ZERO, a)), self.op("xor", b, c)))
    if v.op == "eq":
      return self.op("sltiu", self.op("xor", a, b), imm=1)
    if v.op == "ne":
      return self.op("sltu", ZERO, self.op("xor", a, b))
    return self.op(v.op, a, b)

  def _is_static_l1(self, x):
    return x.id not in self.args and (self.p.placement[x.id].index is None or self.p.placement[x.id].depth == 1) and x.offset.op == "const"

  def _step_unpack(self, r, ops):
    # Set up both operands once, then let DValid pace the K loop.
    if (self.role != UNPACK or r.index is None or r.bound.op != "const" or r.bound.arg < 2
        or len(ops) != 2 or any(o.kind != "MOVE" for o in ops) or {o.dst[0].space for o in ops} != {"A", "B"}):
      return False
    walks = []
    for o in ops:
      x = o.src[0]
      if x.rows != 16:
        return False
      if x.pitch == 1 and not _depends(x.offset, r.index):
        walks.append((x, None))
        continue
      start, step = x.offset.src if x.offset.op == "add" else (val(0), x.offset)
      stride = x.faces if x.pitch == 1 else 1
      k = step.src[0] if step.op == "mul" and step.src[1] is val(stride) else step
      cycle = k.op == "rem" and k.src[0] is r.index and k.src[1].op == "const"
      n = k.src[1].arg if cycle else r.bound.arg
      if (x.nbytes * n > 1 << 18 or n > 255 or step is not k * stride or _depends(start, r.index)
          or (x.pitch != 1 and x.pitch != n)
          or not (cycle or k is r.index) or (cycle and x.dtype in dtypes.bfps)):
        return False
      walks.append((replace(x, offset=start), k))

    counters, reads = [], []
    both = tt.Adc.UNPACK0 | tt.Adc.UNPACK1
    self.score.tx(tt.SETADCZW(counters=both, mask=15), tt.SETADCXY(counters=both, mask=11))
    for o, (x, k) in zip(ops, walks):
      self.score.configure(*o.arg.cfg)
      base, zw, _, xx, *unpacks = o.arg.body
      read = unpacks[-1]
      unit = read.unpacker
      up = cfg.UNPACK[unit]
      bfp = k is not None and x.dtype in dtypes.bfps
      self.base(base.field, x, bias=x.nbytes // 16 if bfp else 0)
      self.score.tx(xx)
      setup = ()
      if x.pitch != 1:
        # Y selects the K column. The four UNPACRs walk the rows via Z.
        counters.extend((zw.replace(mask=5), (tt.SETADC(counters=xx.counters, channel=0, dim=1), k)))
        reads.append(tuple(unpacks))
        continue
      if bfp:
        # Exponent sections advance with the base, not the Z counter.
        self.score.configure(cfg.SCRATCH[unit](x.nbytes // 16))
        setup = (tt.STALLWAIT(stall=tt.Stall.CFG, wait=base.field.reader),
                 tt.CFGSHIFTMASK(keep_old=1, operation=3, mask_width=31, scratch=unit, word=base.field.word), tt.NOP())
      elif k is r.index:
        self.score.configure(up.z_dim(r.bound.arg))
        read = read.replace(steps=1)
      elif k is not None:
        n = k.src[1].arg
        if n > len(up.base_addr):
          counters.append((tt.SETADC(counters=xx.counters, channel=0, dim=3), k))
        else:
          # Context selection is bounded by the unit's actual base register count.
          for i in range(1, n):
            self.base(up.base_addr[i], replace(x, offset=x.offset + i * x.faces))
            self.score.configure(up.disable_zero_compress[i](1), up.unpack_to_dst[i](0), up.offset_addr[i % 4](0),
                                 up.context_in_fmt[i](self.score.known[up.context_in_fmt[0]]),
                                 up.context_out_fmt[i](self.score.known[up.context_out_fmt[0]]))
            if not unit:
              self.score.configure(up.tile_x_dim[i % 4](x.faces * 256), up.dst_addr[i % 4](64))
          read = (read, k << 10)
      reads.append((*setup, read))
    self.stepped[ops[0].id] = (*counters, *reads[0])
    self.stepped[ops[1].id] = reads[1]
    return True

  def _resident_moves(self, ops):
    # Semaphore handoffs do not touch the address registers.
    ops = [o for o in ops if o.kind not in ("SIGNAL", "WAIT") or o.arg.kind != "sem"]
    if self.role == PACK and len(ops) == 1 and ops[0].kind == "PACK":
      o = ops[0]
      x, y = o.src[0], o.dst[0]
      if not (self._is_static_l1(y) or (y.id in self.args and y.offset.op == "const")):
        return False
      self.base(cfg.PACK.ctx[0].l1_dest_addr, y)
      # The final PACR clears Y and source Z. A sliced tile may need
      # nonzero Z again, or a strided strip may have changed W mid-row.
      _, xx, xy, zw, src_w, dst_w, *packs = o.arg.body
      self.score.tx(xx, xy, dst_w)
      reset = []
      z = zw.bind(self.row) if isinstance(zw, TX) else zw
      if z.ch0_z:
        reset.append(z)
      else:
        self.score.tx(z)
      if self.p.placement[x.id].depth == 2 or (y.row_major and self.row(x) % 64):
        reset.append(src_w)
      else:
        self.score.tx(src_w.bind(self.row))
      self.resident_bodies[o.id] = reset + packs
      return True
    if self.role != UNPACK or not ops:
      return False
    banks = set()
    for o in ops:
      if o.kind != "MOVE" or (o.dst[0].space == "Dst" and len(ops) != 1) or o.dst[0].space in banks:
        return False
      if o.src[0].id not in self.args or o.src[0].offset.op != "const":
        return False
      banks.add(o.dst[0].space)
    for o in ops:
      # SrcA's fixed destination is a volatile CFG field. Program it
      # alongside the base once for this resident bank.
      self.score.configure(*o.arg.cfg)
      # A multi-piece transfer steps Z on both channels. Only Z/W
      # must be reset on each trip, while a single piece never steps.
      bases = 2 if o.dst[0].space == "Dst" else 1
      for item in o.arg.body[:bases]:
        self.base(item.field, item.ref)
      zw, xy, xx, *reads = o.arg.body[bases:]
      self.score.tx(xy, xx)
      if any(w.steps for w in reads):
        reads.insert(0, zw)
      else:
        self.score.tx(zw)
      self.resident_bodies[o.id] = reads
    return True

  def _op_cfg(self, o):
    if not isinstance(o.arg, InstPlan):
      return (), ()
    sets, dyn = list(o.arg.cfg), []
    if o.arg.accumulate is not None and o.arg.accumulate.op != "const":
      dyn.append(cfg.PACK.ctx[0].l1_acc)
    for item in o.arg.body:
      if isinstance(item, Base):
        if item.ref.space == "Dst":
          sets.append(item.field(64 + 16 * self.row(item.ref)))
        elif self._is_static_l1(item.ref):
          sets.append(item.field((self.p.placement[item.ref.id].at + item.ref.stride * item.ref.offset.arg) // 16 - 1))
        else:
          dyn.append(item.field)
    return tuple(sets), tuple(dyn)

  def _loop_needs_drain(self, body_ops, forget):
    if forget or self.score.prev is not None:
      return True
    if self.role == MATH:
      return any(
        (isinstance(b.arg, InstPlan) and b.arg.uses_sfpu) or (b.kind in ("SIGNAL", "WAIT") and b.arg.kind == "counter")
        for b in body_ops
      )
    return True

  def region(self, o, body_ops=()):
    r = o.arg
    if o.kind in ("RANGE", "IF"):
      # A skipped loop must skip its invariant CFG writes and REPLAY setup
      # too. Drain earlier work before the paths diverge.
      loop = o.kind == "RANGE"
      optional = loop and r.bound.vmin == 0
      if optional or not loop:
        self.score.boundary(forget=())
      n, start, end = self.scalar(r.bound), self.label(), self.label()
      if not loop or optional:
        self.emit(RInst("beq", rs1=n, rs2=ZERO, label=end))
      hoist, forget, seen = [], set(), {}
      if self.role >= UNPACK and body_ops:
        varying = set()
        for b in body_ops:
          sets, dyn = self._op_cfg(b)
          varying.update(dyn)
          for s in sets:
            f = s.field
            if f.volatile or (f in seen and seen[f] != s.value):
              varying.add(f)
            else:
              seen[f] = s.value
        if loop:
          hoist = [f(v) for f, v in seen.items() if f not in varying]
          forget = varying
        else:
          forget = set(seen) | varying
      if hoist:
        self.score.configure(*hoist)
      # A peeled tail or an unrelated map outside this loop must not force
      # invariant constants and macro templates into every iteration.
      if loop and self.role == MATH:
        lanes = [b for b in body_ops if isinstance(b.arg, InstPlan) and b.arg.uses_sfpu]
        if len(lanes) == 1 and lanes[0].arg.setup and lanes[0].id not in self.hoisted:
          self.score.tx(*lanes[0].arg.setup)
          self.hoisted.add(lanes[0].id)
      rep_specs = [s for b in body_ops if (s := self._repeat_spec(b)) is not None] if self.role in (MATH, PACK) and body_ops else []
      if loop and len(rep_specs) == 1 and not any(b.kind == "IF" for b in body_ops):
        self._prepare_replay(*rep_specs[0])
      elif rep_specs:
        self.replay_body = self.mop_cfg = None
      resident = loop and (self._step_unpack(r, body_ops) or self._resident_moves(body_ops))
      drain = not loop or (not resident and self._loop_needs_drain(body_ops, forget))
      if drain:
        self.score.boundary(forget=forget)
      if optional:
        forget.update(seen)
      self.region_forget.append((forget, drain, bool(rep_specs)))
      if r.index is not None:
        i = self.indices[r.opener] = self.vreg()
        self.emit(RInst("li", i, imm=0))
      self.emit(RInst("label", label=start))
      self.scalar_stack.append({})
      self.control.append((n, start, end))
      self.region_dirty.append([self.dma_dirty, False])
      if o.kind == "RANGE" and r.bound.vmax > 1 and any(b.kind == "COPY" for b in body_ops):
        last_dma = max(i for i, b in enumerate(body_ops) if b.kind == "COPY")
        if not any(b.kind == "SIGNAL" for b in body_ops[last_dma + 1 :]):
          self.dma_dirty = True
    elif o.kind == "ELSE":
      forget, drain, has_rep = self.region_forget[-1]
      if drain:
        self.score.boundary(forget=forget)
      if has_rep:
        self.replay_body = self.mop_cfg = None
      self.scalar_stack[-1] = {}
      entry_dirty, _ = self.region_dirty[-1]
      self.region_dirty[-1][1] |= self.dma_dirty
      self.dma_dirty = entry_dirty
      n, start, end = self.control.pop()
      done = self.label()
      self.emit(RInst("j", label=done))
      self.emit(RInst("label", label=end))
      self.control.append((n, start, done))
    else:
      forget, drain, has_rep = self.region_forget.pop()
      if drain:
        self.score.boundary(forget=forget)
      else:
        self.score.forget(forget)
      if has_rep and (r.index is None or r.bound.vmin == 0):
        self.replay_body = self.mop_cfg = None
      self.scalar_stack.pop()
      entry_dirty, branch_dirty = self.region_dirty.pop()
      self.dma_dirty = self.dma_dirty or branch_dirty or (entry_dirty and r.bound.vmin == 0)
      n, start, end = self.control.pop()
      if r.index is not None:
        i = self.indices.pop(r.opener)
        if r.bound.vmax > 1:
          self.emit(RInst("addi", i, i, imm=1))
          self.emit(RInst("blt", rs1=i, rs2=n, label=start))
      self.emit(RInst("label", label=end))

  def channel(self, o):
    c, signal = o.arg, o.kind == "SIGNAL"
    if c.kind == "sem":
      self.score.tx(*semaphore(o))
      return
    if signal:
      if self.role >= UNPACK:
        self.score.boundary(forget=())
        pc = self.li(cfg.PC_BUF)
        self.st(pc, ZERO, 4)
        self.op("andi", self.ld(pc, 4), imm=0)
      else:
        self._drain_dma()
    addr = c.slot if signal else c.slot + 4
    seq = self.op("addi", self.ld(ZERO, addr), imm=1)
    self.st(ZERO, seq, addr)
    self.emit(RInst("fence"))
    if not signal:
      target = seq
      if c.credits:
        target = self.op("addi", seq, imm=-c.credits) if c.credits <= 2048 else self.op("sub", seq, self.li(c.credits))
      if self.role < UNPACK:
        self.fw.wait(c.slot, target)
      else:
        top = self.label()
        self.emit(RInst("label", label=top))
        self.emit(RInst("fence"))
        self.emit(RInst("blt", rs1=self.ld(ZERO, c.slot), rs2=target, label=top))
        self.emit(RInst("fence"))

  def _local(self, x, unit=1):
    s = self.p.placement[x.id]
    offset = x.offset * (x.stride // unit)
    if s.depth > 1:
      offset += (s.index % s.depth) * (s.size // s.depth // unit)
    return offset + s.at // unit

  def address(self, x):
    if x.id in self.args:
      return self.op("add", self.ld(S0, self.args[x.id]), self.scalar(x.offset * x.stride))
    return self.scalar(self._local(x))

  def row(self, x):
    if x.offset.op != "const":
      raise ValueError("dynamic Dst indexing")
    return self.p.placement[x.id].at + x.offset.arg * 16

  def _multicast(self, o, first):
    # Only the leader fills StreamDesc. Peers lend a slot before its reuse.
    group = o.arg
    slot = self.p.placement[o.dst[0].id]
    depth = slot.depth
    fresh = (depth == 1 or slot.ring == o.scope) and all(
      s is slot or slot.end <= s.at or s.end <= slot.at for s in self.p.placement.values() if s.output is None)
    leader, done = self.scalar(group.leader), self.label()
    self.scalar_stack.append({})
    if not fresh or o.scope != slot.ring or (slot.index is not None and slot.index.vmax >= depth):
      root, issue = self.label(), self.label()
      if fresh:
        self.emit(RInst("blt", rs1=first, rs2=self.li(depth), label=issue))
      # A fast peer cannot spend its next credit on behalf of a slow peer.
      credit = self.li(self.credits[o.id] + 16)
      if depth > 1:
        offset = self.op("rem", first, self.li(depth))
        credit = self.op("add", credit, self.op("slli", offset, imm=4))
      visit = self.op("div", first, self.li(depth)) if depth > 1 else first
      target = self.op("mul", visit if fresh else self.op("addi", visit, imm=1), self.scalar(group.peers))
      dest = self.scalar(group.target)
      self.emit(RInst("bne", rs1=leader, rs2=ZERO, label=root))
      self.fw.atomic(credit, dest)
      self.emit(RInst("j", label=done))
      self.emit(RInst("label", label=root))
      self.fw.wait(credit, target)
      self.emit(RInst("label", label=issue))
      self.scalar_stack[-1].clear()
    self.emit(RInst("beq", rs1=leader, rs2=ZERO, label=done))
    return done

  def dma(self, o, post=None):
    src, dst = o.src[0], o.dst[0]
    remote, local = (src, dst) if src.space == "DRAM" else (dst, src)
    desc = abi.KERNEL_CTRL + 80 * self.role
    group = o.arg if isinstance(o.arg, Multicast) else None
    # A broadcast publishes the same sequence to the unpacker on every worker.
    # Without an adjacent handoff, wait locally before issuing subsequent work.
    flag = post.slot if post else self.credits[o.id] if group else 0
    first = self.ld(ZERO, flag + 8) if flag else ZERO
    if flag:
      seq = self.op("addi", first, imm=1)
      self.st(ZERO, seq, flag + 8)
    if group:
      done = self._multicast(o, first)
    rows = remote.shape[0] if remote.row_pitch else 1
    size = local.nbytes // rows
    fields = (self.op("addi", S0, imm=self.args[remote.id]), self.scalar(remote.offset * remote.stride),
              ZERO, self.address(local), self.li(size), self.li(1), self.li(1), ZERO, self.li(flag), first,
              self.scalar(group.rect) if group else ZERO, ZERO, ZERO, ZERO, self.li(rows if rows > 1 else 0),
              self.li(remote.row_pitch * remote.stride), self.li(size if rows > 1 else 0))
    for i, v in enumerate(fields):
      self.st(ZERO, v, desc + i * 4)
    self.emit(RInst("fence"))
    self.fw.stream(desc)
    if group:
      self.scalar_stack.pop()
      self.emit(RInst("label", label=done))
      if not post:
        self.fw.wait(flag, seq)
    self.dma_dirty = True

  def _copy_l1_words(self, dst_reg, src_reg, nbytes):
    if nbytes <= 0:
      return
    d, s, left, top = self.vreg(), self.vreg(), self.vreg(), self.label()
    self.emit(RInst("addi", d, dst_reg, imm=0))
    self.emit(RInst("addi", s, src_reg, imm=0))
    self.emit(RInst("li", left, imm=nbytes))
    self.emit(RInst("label", label=top))
    w = self.ld(s, 0)
    self.st(d, w, 0)
    self.emit(RInst("addi", s, s, imm=4))
    self.emit(RInst("addi", d, d, imm=4))
    self.emit(RInst("addi", left, left, imm=-4))
    self.emit(RInst("bne", rs1=left, rs2=ZERO, label=top))
    self.emit(RInst("fence"))

  def collective(self, o):
    self._drain_dma()
    flag = self.credits[o.id]
    credit = flag + 16
    first = self.ld(ZERO, flag + 8)
    seq = self.op("addi", first, imm=1)
    self.st(ZERO, seq, flag + 8)
    src, dst = o.src[0], o.dst[0]
    if o.kind == "BCAST_L1":
      g = o.arg
      leader, root_lbl, done_lbl = self.scalar(g.leader), self.label(), self.label()
      self.emit(RInst("bne", rs1=leader, rs2=ZERO, label=root_lbl))
      self.scalar_stack.append({})
      self.fw.atomic(self.li(credit), self.scalar(g.target))
      self.fw.wait(self.li(flag), seq)
      self.scalar_stack.pop()
      self.emit(RInst("j", label=done_lbl))
      self.emit(RInst("label", label=root_lbl))
      self.scalar_stack.append({})
      self.fw.wait(self.li(credit), self.op("mul", seq, self.scalar(g.peers)))
      same_slot = (src.id in self.p.placement and dst.id in self.p.placement
                   and self.p.placement[src.id].at == self.p.placement[dst.id].at
                   and src.offset is val(0) and self.p.placement[src.id].depth == 1)
      if not same_slot:
        self._copy_l1_words(self.address(dst), self.address(src), dst.nbytes)
      self.fw.bcast(self.address(dst), self.li(dst.nbytes), self.scalar(g.rect), self.li(flag), seq)
      self.scalar_stack.pop()
      self.emit(RInst("label", label=done_lbl))
    elif o.kind == "SEND":
      s = o.arg
      sp, rp = self.scalar(s.send_pred), self.scalar(s.recv_pred)
      skip1, skip2, skip3, skip4 = self.label(), self.label(), self.label(), self.label()
      # 1) Receiver grants credit to its sender so loops never overwrite unread dst.
      self.emit(RInst("beq", rs1=rp, rs2=ZERO, label=skip1))
      self.scalar_stack.append({})
      self.fw.atomic(self.li(credit), self.scalar(s.from_peer | (1 << 24)))
      self.scalar_stack.pop()
      self.emit(RInst("label", label=skip1))
      # 2) Sender waits for peer credit, then sends src -> peer's dst + flag=seq.
      self.emit(RInst("beq", rs1=sp, rs2=ZERO, label=skip2))
      self.scalar_stack.append({})
      self.fw.wait(self.li(credit), seq)
      self.fw.send(self.scalar(s.peer), self.address(dst), self.address(src), self.li(src.nbytes), self.li(flag), seq)
      self.scalar_stack.pop()
      self.emit(RInst("label", label=skip2))
      # 3) Receiver waits for incoming payload flag.
      self.emit(RInst("beq", rs1=rp, rs2=ZERO, label=skip3))
      self.scalar_stack.append({})
      self.fw.wait(self.li(flag), seq)
      self.scalar_stack.pop()
      self.emit(RInst("label", label=skip3))
      # 4) Sender drains so src is safe to reuse on subsequent iterations.
      self.emit(RInst("beq", rs1=sp, rs2=ZERO, label=skip4))
      self.scalar_stack.append({})
      self.fw.drain()
      self.scalar_stack.pop()
      self.emit(RInst("label", label=skip4))
    elif o.kind == "GATHER":
      g = o.arg
      loops = {op.id: op.arg.bound.vmax for op in self.p.ops if op.kind == "RANGE"}
      in_loop = any(loops.get(k, 1) > 1 for k in o.scope)
      pred, is_root = self.scalar(g.pred), self.scalar(g.is_root)
      if in_loop:
        # On iterations after the first, root broadcasts ready once its previous consumer finishes.
        no_wait = self.label()
        self.emit(RInst("beq", rs1=first, rs2=ZERO, label=no_wait))
        self.scalar_stack.append({})
        r_skip, s_skip = self.label(), self.label()
        self.emit(RInst("beq", rs1=is_root, rs2=ZERO, label=r_skip))
        self.fw.bcast(ZERO, ZERO, self.li(abi.RECT_ALL | (1 << 24)), self.li(credit), first)
        self.emit(RInst("label", label=r_skip))
        self.emit(RInst("beq", rs1=pred, rs2=ZERO, label=s_skip))
        self.fw.wait(self.li(credit), first)
        self.emit(RInst("label", label=s_skip))
        self.scalar_stack.pop()
        self.emit(RInst("label", label=no_wait))
      skip_s, skip_r = self.label(), self.label()
      self.emit(RInst("beq", rs1=pred, rs2=ZERO, label=skip_s))
      self.scalar_stack.append({})
      dst_addr = self.op("add", self.address(dst), self.scalar(g.at * src.nbytes))
      self.fw.send(self.scalar(g.root), dst_addr, self.address(src), self.li(src.nbytes), ZERO, ZERO)
      self.fw.drain()
      self.fw.atomic(self.li(flag), self.scalar(g.root | (1 << 24)))
      self.scalar_stack.pop()
      self.emit(RInst("label", label=skip_s))
      self.emit(RInst("beq", rs1=is_root, rs2=ZERO, label=skip_r))
      self.scalar_stack.append({})
      self.fw.wait(self.li(flag), self.op("mul", seq, self.li(g.count)))
      self.scalar_stack.pop()
      self.emit(RInst("label", label=skip_r))
    elif o.kind == "EXCHANGE":
      self.fw.exchange(self.address(src), self.address(dst), self.li(src.nbytes), self.li(self.p.cores), self.li(flag))

  def base(self, field, x, bias=0):
    if x.space == "Dst":
      self.score.configure(field(64 + 16 * self.row(x)))
      return
    # UNPACR and PACR address 16-byte units, biased by one unit.
    if self._is_static_l1(x):
      self.score.configure(field((self.p.placement[x.id].at + x.stride * x.offset.arg) // 16 - 1 - bias))
      return
    reg = 4 + field.word // 48
    if x.id not in self.args:
      # Calculate in the hardware's 16-byte units. Constant halfwords can go inline.
      addr = self._local(x, 16) - (1 + bias)
      for i, bits in enumerate((addr if addr.vmax <= 65535 else addr & 65535, addr >> 16)):
        word = tt.SETDMAREG(half_reg=2 * reg + i)
        if bits.vmin == bits.vmax:
          self.score.tx(word.replace(imm=bits.vmin))
        else:
          self._push(word, bits << 8)
    else:
      v = self.op("addi", self.op("srli", self.address(x), imm=4), imm=-1 - bias)
      for i in range(2):
        half = self.op("slli", v, imm=16) if not i else v
        bits = self.op("slli", self.op("srli", half, imm=16), imm=8)
        self.emit(RInst("push_word", rs1=self.op("or", bits, self.li(int(tt.SETDMAREG(half_reg=2 * reg + i))))))
    self.score.tx(
      tt.STALLWAIT(stall=tt.Stall.CFG, wait=field.reader | tt.Wait.THCON), tt.WRCFG(gpr=reg, word=field.word), tt.NOP(), tt.NOP()
    )

  def _bind_body(self, plan, *, add_off=0):
    row_of = (lambda ref: self.row(ref) + add_off) if add_off else self.row
    return [it.bind(row_of) if isinstance(it, TX) else it for it in plan.body]

  @staticmethod
  def _advance_dst(body):
    last = max(i for i, w in enumerate(body) if isinstance(w, tt.SfpuMem))
    body[last] = body[last].replace(addr_mod=7)

  def _repeat_spec(self, o, passes=1):
    if o.kind == "PACK" and not o.dst[0].row_major and o.src[0].faces == 16 and o.src[0].rows == 16:
      return o.arg.body[-64:], 64
    if o.id in self.math_loops:
      return tuple(self._bind_body(o.arg)), self.math_loops[o.id], o.arg.fidelity or 1
    if not isinstance(o.arg, InstPlan) or o.arg.repeat is None:
      return None
    (x,) = o.dst
    stride, drain, lane = o.arg.repeat
    if lane is not None or any(v.faces != x.faces for v in o.src):
      return None
    # Short faces still occupy 16 Dst rows. Replay their live groups together
    # and advance one physical face, skipping the unused rows.
    if x.rows < 16 and (passes == 1 or drain):
      return None
    # Keep the matrix template resident across a short in-place
    # epilogue. Limit expansion to one load, ALU op and store per
    # group of a full half (384 instructions).
    words = len(o.arg.body) * x.faces * 16 // stride
    if self.p.placement[x.id].depth == 2 and words <= 384:
      return None
    # A short branch must re-record REPLAY each time the other arm runs.
    threshold = 128 if any(max(k, ~k) in self.branches for k in o.scope) else 48
    if passes == 1 and (words < threshold or len(o.arg.body) == 1):
      return None
    step = stride if x.rows == 16 else 16
    offsets = (0,) if x.rows == 16 else range(0, max(x.rows, 4), stride)
    if passes > 1 and len(o.arg.body) * len(offsets) > tt.REPLAY_LEN:
      return None
    body = [w for off in offsets for w in self._bind_body(o.arg, add_off=off)]
    self._advance_dst(body)
    return tuple(body), x.faces * 16 // step

  def _prepare_replay(self, body, n, passes=1):
    # Record slots 0..len-1 and MOP_CFG only when the body/config changed (safe re-recording).
    if body[0].op is tt.TensixOp.PACR:
      record = ()
      cfg_words = tt.mop_cfg_t1(1, n, body[0], l0_last=body[-1], l1_last=body[-1])
    elif body[0].op is tt.TensixOp.MOVA2D:
      record = ()
      cfg_words = tt.mop_cfg_t1(n, len(body) - 1, body[0], l0_last=body[-2], l1_last=body[-2], ends=(body[-1],))
    elif body[0].op is tt.TensixOp.MVMUL:
      # Each phase has the same prefix. Only its last instruction changes:
      # advance fidelity, or reset the counters and release both banks.
      width = len(body) // passes
      record = body[:width - 1]
      loop = tt.replay_exec(len(record)) if record else body[0]
      cfg_words = tt.mop_cfg_t1(n, passes, loop, loop1=body[width - 1] if record else None,
                                l0_last=body[-1], l1_last=body[-1])
    elif len(body) > tt.REPLAY_LEN + 1:
      # A long SFPU body leaves its tail inline. Replaying a prefix
      # does not change MOP_CFG.
      record, cfg_words = body[:tt.REPLAY_LEN], self.mop_cfg
    elif len(body) == 1:
      # Reset the Dst counter on the final load macro without a bubble.
      record = ()
      last = body[0].replace(addr_mod=2)
      cfg_words = tt.mop_cfg_t1(passes, n, body[0], l0_last=last, l1_last=last)
    elif passes > 1:
      record = body
      cfg_words = tt.mop_cfg_t1(passes, n, tt.replay_exec(len(body)), ends=(tt.SETRWC(mask=4),))
    else:
      record = body[:-1]
      cfg_words = tt.mop_cfg_t1(n, 1, body[-1], start=tt.replay_exec(len(record)))
    rec_key = tuple(map(int, record)) if record else self.replay_body
    if self.replay_body == rec_key and self.mop_cfg == cfg_words:
      return
    check_words(body)
    self.score.boundary(forget=())
    pc = self.li(cfg.PC_BUF)
    self.st(pc, ZERO, 8)
    self.op("andi", self.ld(pc, 8), imm=0)
    self.emit(RInst("fence"))
    if self.replay_body != rec_key:
      self.words(0x13)
      for w in tt.replay_record(record):
        self.words(tt.inline(int(w)), 0x13)
      self.replay_body = rec_key
    if self.mop_cfg != cfg_words:
      base = self.li(cfg.MOP_CFG)
      for i, w in enumerate(cfg_words):
        self.st(base, self.li(w), 4 * i)
      self.emit(RInst("fence"))
      self.mop_cfg = cfg_words

  def repeat(self, body, n, passes=1):
    self._prepare_replay(body, n, passes)
    if self.score.busy & int(tt.Wait.MATH):
      self.score.stall(tt.Stall.THREAD, int(tt.Wait.MATH))
      self.score.busy &= ~int(tt.Wait.MATH)
    if len(body) > tt.REPLAY_LEN + 1:
      count, top = self.vreg(), self.label()
      self.emit(RInst("li", count, imm=n))
      self.emit(RInst("label", label=top))
      self.word(tt.replay_exec(tt.REPLAY_LEN))
      for w in body[tt.REPLAY_LEN:]:
        self.word(w)
      self.emit(RInst("addi", count, count, imm=-1))
      self.emit(RInst("blt", rs1=ZERO, rs2=count, label=top))
    else:
      self.word(tt.MOP(template=1))
    self.score.busy |= int(tt.Wait.SFPU)
    if passes == 1:
      self.score.tx(tt.SETRWC(mask=4))

  def _push(self, word, bits):
    self.emit(RInst("push_word", rs1=self.op("or", self.li(int(word)), self.scalar(bits))))

  def emit_plan(self, o):
    plan = o.arg
    if o.id in self.stepped:
      for ins in self.stepped[o.id]:
        if isinstance(ins, tuple):
          self._push(*ins)
          self.score.busy |= int(ins[0].unit)
        else:
          self.score.tx(ins)
      return
    if plan.cfg and not (self.role == UNPACK and o.id in self.resident_bodies):
      self.score.configure(*plan.cfg)
    if o.id in self.math_loops:
      self._prepare_replay(*self._repeat_spec(o))
      # A cache hit skips the replay programming fence. The MOP itself
      # does not tell the scoreboard that its expansion reads Dst.
      if self.score.busy & int(tt.Wait.SFPU):
        self.score.boundary(forget=())
      self.word(tt.MOP(template=1))
      self.score.busy |= int(tt.Wait.MATH)
      return
    if plan.kind == "zeroacc" and (slot := self.p.placement[o.dst[0].id]).depth == 2:
      bank = slot.index % 2
      self.score.stall(tt.Stall.CFG, self.score.busy & int(tt.Wait.MATH))
      self._push(tt.SETC16(word=cfg.THREAD.dst_offset.word), bank << 8)
      self._push(tt.ZEROACC(mode=2, fp32=1), bank)
      self.score.busy |= int(tt.Wait.MATH)
      return
    if plan.accumulate is not None and plan.accumulate.op != "const":
      # RMWCIB writes a single bit without disturbing the pack format.
      field = cfg.PACK.ctx[0].l1_acc
      byte, bit = divmod(field.shift, 8)
      clear = cfg.RMW_OPS[byte](word=field.word, mask=1 << bit, data=0)
      data = self.op("slli", self.scalar(plan.accumulate), imm=8 + bit)
      self.score.tx(tt.STALLWAIT(stall=tt.Stall.CFG, wait=field.reader))
      self.emit(RInst("push_word", rs1=self.op("or", data, self.li(int(clear)))))
      self.score.forget((field,))
    if plan.setup and o.id not in self.hoisted:
      self.score.tx(*plan.setup)
    if plan.repeat is not None:
      (x,) = o.dst
      stride, drain, lane = plan.repeat
      if drain and self.row(o.src[0]) != self.row(x):
        raise ValueError("macro requires an in-place destination")
      if (spec := self._repeat_spec(o)) is not None:
        self.repeat(*spec)
      else:
        # A broadcast needs one face of code. The final store steps the
        # Dst counter for non-broadcast operands only, including the output.
        broadcast = any(v.faces != x.faces for v in o.src)
        if broadcast:
          if self.score.busy & int(tt.Wait.MATH):
            self.score.stall(tt.Stall.THREAD, int(tt.Wait.MATH))
            self.score.busy &= ~int(tt.Wait.MATH)
          count, top = self.vreg(), self.label()
          self.emit(RInst("li", count, imm=x.faces))
          self.emit(RInst("label", label=top))
        for i in range(1 if broadcast else x.faces):
          for j in range(0, max(x.rows, 4), stride):
            if lane is not None:
              self.score.tx(tt.SFPIADD(imm=j // 2 % 2, src=15, dest=lane, mode=5))
            body = self._bind_body(plan, add_off=16 * i + j)
            if broadcast and j + stride >= max(x.rows, 4):
              self._advance_dst(body)
            self.score.tx(*body)
        if broadcast:
          self.emit(RInst("addi", count, count, imm=-1))
          self.emit(RInst("blt", rs1=ZERO, rs2=count, label=top))
          self.score.tx(tt.SETRWC(mask=4))
      if drain:
        self.score.tx(*([tt.SFPNOP()] * drain))
      return
    pacr = self._repeat_spec(o) if o.kind == "PACK" else None
    body = self.resident_bodies.get(o.id, plan.body)
    for item in body[:-pacr[1]] if pacr else body:
      if isinstance(item, Base):
        self.base(item.field, item.ref)
      elif isinstance(item, TX):
        word = item.bind(self.row)
        if (o.kind == "PACK" and isinstance(item.word, tt.SetAdc) and (slot := self.p.placement[o.src[0].id]).depth == 2):
          self._push(word, (slot.index % 2) << 2)
        else:
          self.score.tx(word)
      else:
        self.score.tx(item)
    if pacr:
      self._prepare_replay(*pacr)
      self.word(tt.MOP(template=1))
      self.score.busy |= int(tt.Wait.PACK0)

  def _map_loop(self, loop, ops):
    # Use both MOP loops for in-place recurrences. Independent maps
    # with the same stride can share a single recording and Dst step.
    n = loop.arg.bound
    if len(ops) == 1 and ops[0].id in self.math_loops:
      if n.op != "const" or n.arg > tt.MOP_MAX:
        return False
      self.emit_plan(ops[0])
      return True
    if (loop.scope or not ops or len(ops) != len(loop.dst) or n.op != "const" or not 1 < n.arg <= tt.MOP_MAX
        or any(o.kind != "MAP" or len(o.src) != 1 or o.src[0] is not x or self.row(x) != self.row(o.dst[0])
               for o, x in zip(ops, loop.dst))):
      return False
    op = ops[0]
    if (spec := self._repeat_spec(op, n.arg)) is None:
      return False
    stride, drain, _ = op.arg.repeat
    if len(ops) > 1:
      if any(o.arg.setup or o.arg.repeat != (stride, 0, None) or o.arg.cfg != op.arg.cfg or o.dst[0].rows != 16
             or o.dst[0].faces != op.dst[0].faces for o in ops):
        return False
      words = [w for o in ops for w in self._bind_body(o.arg)]
      if len(words) > tt.REPLAY_LEN:
        return False
      self._advance_dst(words)
      spec = tuple(words), spec[1]
    self.score.configure(*op.arg.cfg, *cfg.addr_mod_sets(7, dst_incr=stride if op.dst[0].rows == 16 else 16))
    if len(spec[0]) == 1:
      self.score.configure(*cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1))
    if op.id not in self.hoisted:
      self.score.tx(*op.arg.setup)
    self.repeat(*spec, passes=n.arg)
    self.score.tx(*([tt.SFPNOP()] * drain))
    return True

  def run(self, stream):
    if self.role == MATH and any(isinstance(o.arg, InstPlan) for o in stream):
      self.score.configure(cfg.THREAD.dst_offset(0))
    # Initial free slots belong to the producer, before its first release.
    for o in stream:
      if o.kind == "SIGNAL" and o.arg.kind == "sem":
        for _ in range(o.arg.credits):
          self.score.tx(tt.SEMPOST(sems=1 << o.arg.slot))
    staged = {o.scope[-1] for o in stream if o.kind == "MAP" and self.p.placement[o.dst[0].id].depth == 2}
    self.hoisted = set()
    ends = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "END"}
    # A single math phase fits REPLAY even for a 4x4 product. Keep
    # an RV loop around one MOP for dynamic or oversized counts.
    self.math_loops = {}
    for idx, op in enumerate(stream):
      if op.kind != "RANGE" or ends[op.id] != idx + 2:
        continue
      body, n = stream[idx + 1], op.arg.bound
      if body.kind == "FPU" or (body.kind == "MOVE" and body.arg.kind == "widen" and body.dst[0].rows == 16):
        width = len(body.arg.body) // (body.arg.fidelity or 1)
        if width <= tt.REPLAY_LEN + 1 and n.vmax > 0:
          self.math_loops[body.id] = n.arg if n.op == "const" and n.arg <= tt.MOP_MAX else 1
    # A forwarded NoC1 read is consumed on the very same RISC. It must
    # wait for the broadcast locally even if TRISC0 also receives a signal.
    forwarded = {o.src[0].id for o in stream if o.kind == "COPY" and o.arg == "write"}
    skip = set()
    for idx, o in enumerate(stream):
      if idx in skip:
        continue
      if o.kind in ("RANGE", "IF"):
        body = stream[idx + 1 : ends[o.id]]
        if o.kind == "RANGE" and self._map_loop(o, body):
          skip.update(range(idx + 1, ends[o.id] + 1))
        else:
          self.region(o, body)
      elif o.kind in ("ELSE", "END"):
        self.region(o)
        if o.arg.opener in staged:
          self.score.configure(cfg.THREAD.dst_offset(0))
      elif o.kind in ("SIGNAL", "WAIT"):
        self.channel(o)
      elif o.kind == "COPY":
        nxt = stream[idx + 1] if idx + 1 < len(stream) else None
        if (o.dst[0].id not in forwarded and nxt is not None and nxt.kind == "SIGNAL" and nxt.scope == o.scope
            and nxt.arg.kind == "counter" and not nxt.arg.credits):
          self.dma(o, post=nxt.arg)
          skip.add(idx + 1)
        else:
          self.dma(o)
      elif o.kind in ("BCAST_L1", "SEND", "GATHER", "EXCHANGE"):
        self.collective(o)
      elif isinstance(o.arg, InstPlan):
        self.emit_plan(o)
      else:
        raise ValueError(f"unhandled {o.kind}")
    if stream and self.role < UNPACK:
      self._drain_dma()
    return self.assemble()


def emit(p):
  if 8 * (len(p.inputs) + len(p.outputs)) + 4 * len(p.params) > abi.ARG_BYTES:
    raise ValueError("too many kernel arguments")
  ctrl = max((o.arg.slot + 16 for s in p.streams for o in s if o.kind == "WAIT" and o.arg.kind == "counter"), default=COUNTERS)
  credits, traffic = {}, [0, 0]
  ex_size, ex_rounds = 0, 0
  trips = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  for o in p.ops:
    if o.kind in ("BCAST_L1", "SEND", "GATHER", "EXCHANGE"):
      credits[o.id] = ctrl
      ctrl += 32
      if o.kind == "EXCHANGE":
        sz = o.src[0].nbytes
        if ex_size and ex_size != sz:
          raise ValueError("all noc.exchange ops in a kernel must have the same byte size")
        ex_size = sz
        ex_rounds += prod(trips.get(i, 1) for i in o.scope)
      continue
    if o.kind != "COPY":
      continue
    size = o.src[0].nbytes * prod(trips.get(i, 1) for i in o.scope)
    # Weight NoC0 vs NoC1 DRAM traffic by measured single-port ceilings (428 GB/s read vs 348 GB/s write on P150A)
    # so the shared 3rd bank endpoint goes to whichever NoC would otherwise bottleneck first.
    if isinstance(o.arg, Multicast):
      credits[o.id] = ctrl
      ctrl += 16 * (1 + p.placement[o.dst[0].id].depth)
      traffic[o.role] += (size // (1 + o.arg.peers.vmax)) * 348
    else:
      traffic[o.role] += size * (428 if o.arg == "write" else 348)
  if ctrl > abi.KERNEL_CTRL + abi.CTRL_MAX:
    raise abi.L1Overflow("multicast credits exceed control region")
  code, asm = zip(*(Emitter(p, i, credits).run(s) for i, s in enumerate(p.streams)))
  end = max((s.end for s in p.placement.values() if s.output is None), default=abi.DATA_BASE)
  flags = (abi.PROG_READ_PORTS if traffic[0] > traffic[1] else 0) | (abi.PROG_EXCHANGE if ex_rounds else 0)
  binary = abi.Program.pack(
    code, name=p.name, active=p.cores, ctrl=ctrl - abi.KERNEL_CTRL,
    flags=flags, exchange=(ex_size, ex_rounds), scratch=(max(abi.DATA_BASE, end),) * p.cores
  )
  return replace(p, stage="emit", binary=binary, assembly=asm)
