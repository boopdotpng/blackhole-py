from __future__ import annotations
from contextlib import contextmanager
from dataclasses import replace
from functools import update_wrapper
from math import prod
from tinybh.asm import S0, ZERO, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg, tensix as tt
from tinybh.dtype import dtypes
from tinybh.runtime import P150, abi
from tinybh.runtime.card import Workers
from .collectives import emit_collective, emit_dma
from .hazard import Scoreboard, check_words, validate
from .replay import ReplayCache, ReplaySpec
from .select import InstPlan, MatrixPlan, PackPlan, UnpackPlan, WidenPlan, ZeroAccPlan
from .split import COUNTERS, semaphore
from .uop import BRISC, MATH, NCRISC, PACK, TX, UNPACK, Base, Multicast, val

class RawLoop:
  def __init__(self, stream: Stream, n: int):
    self.s, self.n = stream, n

  def __enter__(self):
    s = self.s
    self.i, self.lim, self.top, self.end = s.vreg(), s.li(self.n), s.label(), s.label()
    s.emit(RInst("li", self.i, imm=0))
    s.emit(RInst("beq", rs1=self.lim, rs2=ZERO, label=self.end))
    s.emit(RInst("label", label=self.top))
    return self.i

  def __exit__(self, exc_type, *_):
    if exc_type is not None: return
    s = self.s
    if s.role >= UNPACK: s.score.boundary()
    s.emit(RInst("addi", self.i, self.i, imm=1))
    s.emit(RInst("blt", rs1=self.i, rs2=self.lim, label=self.top))
    s.emit(RInst("label", label=self.end))

  def __iter__(self):
    with self as i: yield i

class Stream(RV32Builder):
  def __init__(self, role: int, *, audit: bool = True):
    super().__init__()
    self.role = role
    self.score = Scoreboard(role, self.word)
    self.audit = [] if audit else None
    self.ctrl_end = 0

  def _touch_ctrl(self, addr: int, size: int = 4):
    if abi.KERNEL_CTRL <= addr < abi.KERNEL_CTRL + abi.CTRL_MAX:
      self.ctrl_end = max(self.ctrl_end, addr + size - abi.KERNEL_CTRL)

  def word(self, w):
    if self.role < UNPACK: raise ValueError("only TRISCs can issue Tensix instructions")
    if self.audit is None: validate(w)
    else: self.audit.append(w)
    self.words(tt.inline(int(w)))

  def ten(self, *words): self.score.tx(*words)
  tx = ten
  def cfg(self, *settings): self.score.configure(*settings)

  def _noc_stream(self, arg: int, local: int, nbytes: int, off: int = 0, post_addr: int = 0, post_val: int = 0):
    desc = abi.KERNEL_CTRL + 80 * self.role
    self._touch_ctrl(desc, 80)
    if post_addr: self._touch_ctrl(post_addr, 4)
    fields = (
      self.op("addi", S0, imm=8 * arg), self.li(off), ZERO, self.li(local),
      self.li(nbytes), self.li(1), self.li(1), ZERO, self.li(post_addr), self.li(post_val),
    )
    for i, v in enumerate(fields): self.st(ZERO, v, desc + i * 4)
    self.emit(RInst("fence"))
    self.fw.stream(desc)

  def read(self, arg: int, to: int, nbytes: int, *, off: int = 0, post_addr: int = 0, post_val: int = 0):
    if self.role != BRISC: raise ValueError("only BRISC/NCRISC can issue NoC transfers, use BRISC for reads")
    self._noc_stream(arg, to, nbytes, off, post_addr, post_val)

  def write(self, src: int, arg: int, nbytes: int, *, off: int = 0, post_addr: int = 0, post_val: int = 0):
    if self.role != NCRISC: raise ValueError("only BRISC/NCRISC can issue NoC transfers, use NCRISC for writes")
    self._noc_stream(arg, src, nbytes, off, post_addr, post_val)

  def signal(self, addr: int, value: int = 1):
    self._touch_ctrl(addr, 4)
    if self.role >= UNPACK:
      self.score.boundary(forget=())
      pc = self.li(cfg.PC_BUF)
      self.st(pc, ZERO, 4)
      self.op("andi", self.ld(pc, 4), imm=0)
    else: self.fw.drain()
    self.st(ZERO, self.li(value), addr)
    self.emit(RInst("fence"))

  def wait(self, addr: int, target: int = 1):
    self._touch_ctrl(addr, 4)
    if self.role < UNPACK: self.fw.wait(addr, target)
    else:
      top, tgt = self.label(), self.li(target)
      self.emit(RInst("label", label=top))
      self.emit(RInst("fence"))
      self.emit(RInst("blt", rs1=self.ld(ZERO, addr), rs2=tgt, label=top))
      self.emit(RInst("fence"))

  def loop(self, n: int) -> RawLoop: return RawLoop(self, n)

  def assemble(self):
    if self.audit is not None: check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)

class RawStreams:
  def __init__(self):
    self.brisc, self.ncrisc, self.unpack, self.math, self.pack = (Stream(i) for i in range(5))

  def __iter__(self):
    return iter((self.brisc, self.ncrisc, self.unpack, self.math, self.pack))

  def compile(self, *, cores: int, name: str = "", ctrl: int | None = None, scratch=(), grid=None):
    from tinybh.helpers import VIZ
    streams = tuple(self)
    ctrl = max(s.ctrl_end for s in streams) if ctrl is None else ctrl
    if not 1 <= cores <= 140 or not 0 <= ctrl <= abi.CTRL_MAX: raise ValueError("invalid cores or control size")
    built = tuple(s.assemble() for s in streams)
    prog = abi.Program.pack(tuple(b[0] for b in built), active=cores, name=name, ctrl=ctrl, scratch=scratch)
    if VIZ:
      from tinybh.tools.viz import record_raw_program
      record_raw_program(prog, grid=grid, assembly=tuple(b[1] for b in built))
    return prog

def launch_config(grid, cores):
  if isinstance(cores, Workers):
    if grid is not None and grid != cores.card.grid: raise ValueError("grid does not match the selected device")
    grid, cores = cores.card.grid, len(cores)
  grid = grid or P150
  n = grid.workers if cores is None else cores
  if type(n) is not int or not 1 <= n <= grid.workers: raise ValueError(f"invalid worker count {n} for {grid.label}")
  return grid, n

class RawKernel:
  """Low-level 5-stream escape hatch: function receives `s: RawStreams` (iterable as `b, n, u, m, p = s`), no global rebinding."""
  def __init__(self, fn, *, cores=None, ctrl=None, scratch=()):
    update_wrapper(self, fn)
    self.fn, self.cores, self.ctrl, self.scratch = fn, cores, ctrl, scratch

  def compile(self, *args, grid=None, cores=None, ctrl=None, scratch=None, **kwargs):
    s = RawStreams()
    self.fn(s, *args, **kwargs)
    grid, n = launch_config(grid, self.cores if cores is None else cores)
    return s.compile(
      cores=n, name=self.fn.__name__,
      ctrl=self.ctrl if ctrl is None else ctrl,
      scratch=self.scratch if scratch is None else scratch, grid=grid,
    )

  def explain(self, *args, **kwargs):
    from tinybh.tools.disasm import disassemble
    prog = self.compile(*args, **kwargs)
    print(f"{prog.name}: {prog.cores} core(s), {len(prog.image)} B, ctrl={prog.ctrl:#x}")
    for tab in disassemble(prog.image): print(f"\n[{tab['name']}]\n{tab['src']}")

def raw_kernel(fn=None, *, cores=None, ctrl=None, scratch=()):
  return (lambda f: RawKernel(f, cores=cores, ctrl=ctrl, scratch=scratch)) if fn is None else RawKernel(fn, cores=cores, ctrl=ctrl, scratch=scratch)

def _depends(v, index) -> bool:
  return v is index or any(_depends(s, index) for s in v.src)

_IMM_OPS = {"add": "addi", "and": "andi", "or": "ori", "xor": "xori", "slt": "slti"}

class Emitter(Stream):
  def __init__(self, p, role: int, credit_slots: dict[int, int]):
    super().__init__(role, audit=False)
    self.credit_slots, self.p = credit_slots, p
    self.args = {x.id: 8 * i for i, x in enumerate(p.inputs + p.outputs)}
    self.args.update({i: self.args[s.output] for i, s in p.placement.items() if s.output is not None})
    base = 8 * (len(p.inputs) + len(p.outputs))
    self.param_offs = {i: base + 4 * i for i in range(len(p.params))}
    self.indices: dict = {}
    self.control: list = []
    self.scalar_stack: list[dict] = [{}]
    self.dma_dirty = False
    self.region_dirty: list[list[bool]] = []
    self.region_forget: list[tuple] = []
    self.replay = ReplayCache()
    self.resident_bodies: dict[int, list] = {}
    self.stepped: dict[int, tuple] = {}
    self.branches = {o.id for o in p.ops if o.kind == "IF"}
    self.hoisted: set[int] = set()
    self.math_loops: dict[int, int] = {}

  @contextmanager
  def scoped_scalars(self):
    self.scalar_stack.append({})
    try: yield
    finally: self.scalar_stack.pop()

  @contextmanager
  def when(self, pred_reg):
    skip = self.label()
    self.emit(RInst("beq", rs1=pred_reg, rs2=ZERO, label=skip))
    with self.scoped_scalars(): yield
    self.emit(RInst("label", label=skip))

  def _drain_dma(self):
    if self.dma_dirty:
      self.fw.drain()
      self.dma_dirty = False

  def scalar(self, v):
    if isinstance(v, int): return self.li(v)
    if v.op == "const": return self.li(v.arg)
    if v.op == "index": return self.indices[v.arg]
    key = id(v)
    for scope in reversed(self.scalar_stack):
      if (hit := scope.get(key)) is not None and hit[0] is v: return hit[1]
    res = self._scalar(v)
    self.scalar_stack[-1][key] = (v, res)
    return res

  def _scalar(self, v):
    match v.op:
      case "special": return self.ld(ZERO, {"id": abi.CORE_ID, "x": abi.CORE_X, "y": abi.CORE_Y}[v.arg])
      case "param": return self.ld(S0, self.param_offs[v.arg[0]])
      case "load_l1":
        x, (idx,) = v.arg, v.src
        self._drain_dma()
        addr = self.address(x)
        if idx.op == "const" and -2048 <= idx.arg * 4 <= 2047: return self.ld(addr, idx.arg * 4)
        return self.ld(self.op("add", addr, self.op("slli", self.scalar(idx), imm=2)), 0)
      case "clamp":
        x, lo, hi = v.src
        xv = self.scalar(x)
        if x.vmin < lo.arg:
          lov = self.scalar(lo)
          xv = self.op("xor", xv, self.op("and", self.op("sub", ZERO, self.op("slt", xv, lov)), self.op("xor", lov, xv)))
        if x.vmax > hi.arg:
          hiv = self.scalar(hi)
          xv = self.op("xor", xv, self.op("and", self.op("sub", ZERO, self.op("slt", hiv, xv)), self.op("xor", hiv, xv)))
        return xv
      case "mul":
        a, b = v.src
        if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0: return self.op("slli", self.scalar(a), imm=b.arg.bit_length() - 1)
        if a.op == "const" and a.arg > 0 and (a.arg & (a.arg - 1)) == 0: return self.op("slli", self.scalar(b), imm=a.arg.bit_length() - 1)
      case "rem":
        a, b = v.src
        if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0:
          return self.op("andi", self.scalar(a), imm=b.arg - 1) if b.arg <= 2048 else self.op("and", self.scalar(a), self.li(b.arg - 1))
      case "div":
        a, b = v.src
        if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0: return self.op("srli", self.scalar(a), imm=b.arg.bit_length() - 1)
      case "sll" | "sra" if v.src[1].op == "const":
        return self.op(v.op + "i", self.scalar(v.src[0]), imm=v.src[1].arg)
      case "add" | "and" | "or" | "xor" | "slt" if v.src[1].op == "const" and -2048 <= v.src[1].arg <= 2047:
        return self.op(_IMM_OPS[v.op], self.scalar(v.src[0]), imm=v.src[1].arg)
      case "add" if v.src[0].op == "const" and -2048 <= v.src[0].arg <= 2047:
        return self.op("addi", self.scalar(v.src[1]), imm=v.src[0].arg)
      case "sub" if v.src[1].op == "const" and -2047 <= v.src[1].arg <= 2048:
        return self.op("addi", self.scalar(v.src[0]), imm=-v.src[1].arg)
    a, b, *rest = map(self.scalar, v.src)
    match v.op:
      case "select": return self.op("xor", rest[0], self.op("and", self.op("sub", ZERO, self.op("sltu", ZERO, a)), self.op("xor", b, rest[0])))
      case "eq": return self.op("sltiu", self.op("xor", a, b), imm=1)
      case "ne": return self.op("sltu", ZERO, self.op("xor", a, b))
      case _: return self.op(v.op, a, b)

  def _is_static_l1(self, x) -> bool:
    return x.id not in self.args and (self.p.placement[x.id].index is None or self.p.placement[x.id].depth == 1) and x.offset.op == "const"

  def _step_unpack(self, r, ops) -> bool:
    if (self.role != UNPACK or r.index is None or r.bound.op != "const" or r.bound.arg < 2
        or len(ops) != 2 or any(not isinstance(o.arg, UnpackPlan) for o in ops) or {o.dst[0].space for o in ops} != {"A", "B"}):
      return False
    walks = []
    for o in ops:
      x = o.src[0]
      if x.rows != 16: return False
      if x.pitch == 1 and not _depends(x.offset, r.index):
        walks.append((x, None))
        continue
      start, step = x.offset.src if x.offset.op == "add" else (val(0), x.offset)
      stride = x.faces if x.pitch == 1 else 1
      k = step.src[0] if step.op == "mul" and step.src[1] is val(stride) else step
      cycle = k.op == "rem" and k.src[0] is r.index and k.src[1].op == "const"
      n = k.src[1].arg if cycle else r.bound.arg
      if (x.nbytes * n > 1 << 18 or n > 255 or step is not k * stride or _depends(start, r.index)
          or (x.pitch != 1 and x.pitch != n) or not (cycle or k is r.index) or (cycle and x.dtype in dtypes.bfps)):
        return False
      walks.append((replace(x, offset=start), k))
    counters, reads = [], []
    both = tt.Adc.UNPACK0 | tt.Adc.UNPACK1
    self.score.tx(tt.SETADCZW(counters=both, mask=15), tt.SETADCXY(counters=both, mask=11))
    for o, (x, k) in zip(ops, walks):
      plan: UnpackPlan = o.arg
      self.score.configure(*plan.cfg)
      read_w = plan.reads[-1]
      up = cfg.UNPACK[plan.unit]
      bfp = k is not None and x.dtype in dtypes.bfps
      self.base(plan.base.field, x, bias=x.nbytes // 16 if bfp else 0)  # type: ignore[union-attr]
      self.score.tx(plan.xx)
      setup: tuple = ()
      if x.pitch != 1:
        counters.extend((plan.zw.replace(mask=5), (tt.SETADC(counters=plan.xx.counters, channel=0, dim=1), k)))  # type: ignore[union-attr]
        reads.append(plan.reads)
        continue
      if bfp:
        self.score.configure(cfg.SCRATCH[plan.unit](x.nbytes // 16))
        setup = (tt.STALLWAIT(stall=tt.Stall.CFG, wait=plan.base.field.reader),  # type: ignore[union-attr]
                 tt.CFGSHIFTMASK(keep_old=1, operation=3, mask_width=31, scratch=plan.unit, word=plan.base.field.word), tt.NOP())  # type: ignore[union-attr]
      elif k is r.index:
        self.score.configure(up.z_dim(r.bound.arg))
        read_w = read_w.replace(steps=1)
      elif k is not None:
        n = k.src[1].arg
        if n > len(up.base_addr):
          counters.append((tt.SETADC(counters=plan.xx.counters, channel=0, dim=3), k))  # type: ignore[union-attr]
        else:
          for i in range(1, n):
            self.base(up.base_addr[i], replace(x, offset=x.offset + i * x.faces))
            self.score.configure(
              up.disable_zero_compress[i](1), up.unpack_to_dst[i](0), up.offset_addr[i % 4](0),
              up.context_in_fmt[i](self.score.known[up.context_in_fmt[0]]),
              up.context_out_fmt[i](self.score.known[up.context_out_fmt[0]]),
            )
            if not plan.unit: self.score.configure(up.tile_x_dim[i % 4](x.faces * 256), up.dst_addr[i % 4](64))
          read_w = (read_w, k << 10)
      reads.append((*setup, read_w))
    self.stepped[ops[0].id] = (*counters, *reads[0])
    self.stepped[ops[1].id] = reads[1]
    return True

  def _resident_moves(self, ops) -> bool:
    ops = [o for o in ops if o.kind not in ("SIGNAL", "WAIT") or o.arg.kind != "sem"]
    if self.role == PACK and len(ops) == 1 and isinstance(ops[0].arg, PackPlan):
      o = ops[0]
      x, y, plan = o.src[0], o.dst[0], o.arg
      if not (self._is_static_l1(y) or (y.id in self.args and y.offset.op == "const")): return False
      self.base(plan.l1_base.field, y)
      self.score.tx(plan.xx, plan.xy, plan.dst_w)
      reset = []
      z = plan.zw.bind(self.row) if isinstance(plan.zw, TX) else plan.zw
      if z.ch0_z: reset.append(z)
      else: self.score.tx(z)
      if self.p.placement[x.id].depth == 2 or (y.row_major and self.row(x) % 64): reset.append(plan.src_w)
      else: self.score.tx(plan.src_w.bind(self.row))
      self.resident_bodies[o.id] = reset + list(plan.packs)
      return True
    if self.role != UNPACK or not ops: return False
    banks: set[str] = set()
    for o in ops:
      if not isinstance(o.arg, UnpackPlan) or (o.dst[0].space == "Dst" and len(ops) != 1) or o.dst[0].space in banks: return False
      if o.src[0].id not in self.args or o.src[0].offset.op != "const": return False
      banks.add(o.dst[0].space)
    for o in ops:
      plan = o.arg
      self.score.configure(*plan.cfg)
      if plan.dst_base is not None: self.base(plan.dst_base.field, plan.dst_base.ref)
      self.base(plan.base.field, plan.base.ref)
      self.score.tx(plan.xy, plan.xx)
      reads = list(plan.reads)
      if any(w.steps for w in reads): reads.insert(0, plan.zw)
      else: self.score.tx(plan.zw)
      self.resident_bodies[o.id] = reads
    return True

  def _op_cfg(self, o):
    if not isinstance(o.arg, InstPlan): return (), ()
    sets, dyn = list(o.arg.cfg), []
    if o.arg.accumulate is not None and o.arg.accumulate.op != "const": dyn.append(cfg.PACK.ctx[0].l1_acc)
    for item in o.arg.body:
      if isinstance(item, Base):
        if item.ref.space == "Dst": sets.append(item.field(64 + 16 * self.row(item.ref)))
        elif self._is_static_l1(item.ref):
          sets.append(item.field((self.p.placement[item.ref.id].at + item.ref.stride * item.ref.offset.arg) // 16 - 1))
        else: dyn.append(item.field)
    return tuple(sets), tuple(dyn)

  def _loop_needs_drain(self, body_ops, forget) -> bool:
    if forget or self.score.prev is not None: return True
    if self.role == MATH:
      return any((isinstance(b.arg, InstPlan) and b.arg.uses_sfpu) or (b.kind in ("SIGNAL", "WAIT") and b.arg.kind == "counter") for b in body_ops)
    return True

  def region(self, o, body_ops=()):
    r = o.arg
    match o.kind:
      case "RANGE" | "IF":
        is_loop = o.kind == "RANGE"
        optional = is_loop and r.bound.vmin == 0
        if optional or not is_loop: self.score.boundary(forget=())
        n, start, end = self.scalar(r.bound), self.label(), self.label()
        if not is_loop or optional: self.emit(RInst("beq", rs1=n, rs2=ZERO, label=end))
        hoist, forget, seen = [], set(), {}
        if self.role >= UNPACK and body_ops:
          varying = set()
          for b in body_ops:
            sets, dyn = self._op_cfg(b)
            varying.update(dyn)
            for s in sets:
              f = s.field
              if f.volatile or (f in seen and seen[f] != s.value): varying.add(f)
              else: seen[f] = s.value
          if is_loop: hoist, forget = [f(v) for f, v in seen.items() if f not in varying], varying
          else: forget = set(seen) | varying
        if hoist: self.score.configure(*hoist)
        if is_loop and self.role == MATH:
          lanes = [b for b in body_ops if isinstance(b.arg, InstPlan) and b.arg.uses_sfpu]
          if len(lanes) == 1 and lanes[0].arg.setup and lanes[0].id not in self.hoisted:
            self.score.tx(*lanes[0].arg.setup)
            self.hoisted.add(lanes[0].id)
        rep_specs = [s for b in body_ops if (s := self._repeat_spec(b)) is not None] if self.role in (MATH, PACK) and body_ops else []
        if is_loop and len(rep_specs) == 1 and not any(b.kind == "IF" for b in body_ops):
          self.replay.prepare(self, rep_specs[0])
        elif rep_specs:
          self.replay.invalidate()
        resident = is_loop and (self._step_unpack(r, body_ops) or self._resident_moves(body_ops))
        drain = not is_loop or (not resident and self._loop_needs_drain(body_ops, forget))
        if drain: self.score.boundary(forget=forget)
        if optional: forget.update(seen)
        self.region_forget.append((forget, drain, bool(rep_specs)))
        if r.index is not None:
          i = self.indices[r.opener] = self.vreg()
          self.emit(RInst("li", i, imm=0))
        self.emit(RInst("label", label=start))
        self.scalar_stack.append({})
        self.control.append((n, start, end))
        self.region_dirty.append([self.dma_dirty, False])
        if is_loop and r.bound.vmax > 1 and any(b.kind == "COPY" for b in body_ops):
          last_dma = max(i for i, b in enumerate(body_ops) if b.kind == "COPY")
          if not any(b.kind == "SIGNAL" for b in body_ops[last_dma + 1:]): self.dma_dirty = True
      case "ELSE":
        forget, drain, has_rep = self.region_forget[-1]
        if drain: self.score.boundary(forget=forget)
        if has_rep: self.replay.invalidate()
        self.scalar_stack[-1] = {}
        entry_dirty, _ = self.region_dirty[-1]
        self.region_dirty[-1][1] |= self.dma_dirty
        self.dma_dirty = entry_dirty
        n, start, end = self.control.pop()
        done = self.label()
        self.emit(RInst("j", label=done))
        self.emit(RInst("label", label=end))
        self.control.append((n, start, done))
      case "END":
        forget, drain, has_rep = self.region_forget.pop()
        if drain: self.score.boundary(forget=forget)
        else: self.score.forget(forget)
        if has_rep and (r.index is None or r.bound.vmin == 0): self.replay.invalidate()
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
    c, is_sig = o.arg, o.kind == "SIGNAL"
    if c.kind == "sem":
      self.score.tx(*semaphore(o))
      return
    if is_sig:
      if self.role >= UNPACK:
        self.score.boundary(forget=())
        pc = self.li(cfg.PC_BUF)
        self.st(pc, ZERO, 4)
        self.op("andi", self.ld(pc, 4), imm=0)
      else: self._drain_dma()
    addr = c.slot if is_sig else c.slot + 4
    seq = self.op("addi", self.ld(ZERO, addr), imm=1)
    self.st(ZERO, seq, addr)
    self.emit(RInst("fence"))
    if not is_sig:
      target = seq
      if c.credits: target = self.op("addi", seq, imm=-c.credits) if c.credits <= 2048 else self.op("sub", seq, self.li(c.credits))
      if self.role < UNPACK: self.fw.wait(c.slot, target)
      else:
        top = self.label()
        self.emit(RInst("label", label=top))
        self.emit(RInst("fence"))
        self.emit(RInst("blt", rs1=self.ld(ZERO, c.slot), rs2=target, label=top))
        self.emit(RInst("fence"))

  def _local(self, x, unit: int = 1):
    s = self.p.placement[x.id]
    offset = x.offset * (x.stride // unit)
    if s.depth > 1: offset += (s.index % s.depth) * (s.size // s.depth // unit)
    return offset + s.at // unit

  def address(self, x):
    if x.id in self.args: return self.op("add", self.ld(S0, self.args[x.id]), self.scalar(x.offset * x.stride))
    return self.scalar(self._local(x))

  def row(self, x) -> int:
    if x.offset.op != "const": raise ValueError("dynamic Dst indexing")
    return self.p.placement[x.id].at + x.offset.arg * 16

  def base(self, field, x, bias: int = 0):
    if x.space == "Dst":
      self.score.configure(field(64 + 16 * self.row(x)))
      return
    if self._is_static_l1(x):
      self.score.configure(field((self.p.placement[x.id].at + x.stride * x.offset.arg) // 16 - 1 - bias))
      return
    reg = 4 + field.word // 48
    if x.id not in self.args:
      addr = self._local(x, 16) - (1 + bias)
      for i, b in enumerate((addr if addr.vmax <= 65535 else addr & 65535, addr >> 16)):
        word = tt.SETDMAREG(half_reg=2 * reg + i)
        if b.vmin == b.vmax: self.score.tx(word.replace(imm=b.vmin))
        else: self._push(word, b << 8)
    else:
      v = self.op("addi", self.op("srli", self.address(x), imm=4), imm=-1 - bias)
      for i in range(2):
        half = self.op("slli", v, imm=16) if not i else v
        b = self.op("slli", self.op("srli", half, imm=16), imm=8)
        self.emit(RInst("push_word", rs1=self.op("or", b, self.li(int(tt.SETDMAREG(half_reg=2 * reg + i))))))
    self.score.tx(tt.STALLWAIT(stall=tt.Stall.CFG, wait=field.reader | tt.Wait.THCON), tt.WRCFG(gpr=reg, word=field.word), tt.NOP(), tt.NOP())

  def _bind_body(self, plan, *, add_off: int = 0) -> list:
    row_of = (lambda ref: self.row(ref) + add_off) if add_off else self.row
    return [it.bind(row_of) if isinstance(it, TX) else it for it in plan.body]

  @staticmethod
  def _advance_dst(body: list):
    last = max(i for i, w in enumerate(body) if isinstance(w, tt.SfpuMem))
    body[last] = body[last].replace(addr_mod=7)

  def _repeat_spec(self, o, passes: int = 1) -> ReplaySpec | None:
    if isinstance(o.arg, PackPlan) and not o.dst[0].row_major and o.src[0].faces == 16 and o.src[0].rows == 16:
      return ReplaySpec("pack", o.arg.packs, 64)
    if o.id in self.math_loops:
      kind = "widen" if isinstance(o.arg, WidenPlan) else ("mma" if isinstance(o.arg, MatrixPlan) and o.arg.kind == "mma" else "sfpu")
      return ReplaySpec(kind, tuple(self._bind_body(o.arg)), self.math_loops[o.id], o.arg.fidelity or 1)
    if not isinstance(o.arg, InstPlan) or o.arg.repeat is None: return None
    (x,) = o.dst
    stride, drain, lane = o.arg.repeat
    if lane is not None or any(v.faces != x.faces for v in o.src): return None
    if x.rows < 16 and (passes == 1 or drain): return None
    words = len(o.arg.body) * x.faces * 16 // stride
    if self.p.placement[x.id].depth == 2 and words <= 384: return None
    threshold = 128 if any((~k if k < 0 else k) in self.branches for k in o.scope) else 48
    if passes == 1 and (words < threshold or len(o.arg.body) == 1): return None
    step = stride if x.rows == 16 else 16
    offsets = (0,) if x.rows == 16 else range(0, max(x.rows, 4), stride)
    if passes > 1 and len(o.arg.body) * len(offsets) > tt.REPLAY_LEN: return None
    body = [w for off in offsets for w in self._bind_body(o.arg, add_off=off)]
    self._advance_dst(body)
    return ReplaySpec("sfpu", tuple(body), x.faces * 16 // step, passes)

  def _push(self, word, bits_val):
    self.emit(RInst("push_word", rs1=self.op("or", self.li(int(word)), self.scalar(bits_val))))

  def emit_plan(self, o):
    plan = o.arg
    if o.id in self.stepped:
      for ins in self.stepped[o.id]:
        if isinstance(ins, tuple):
          self._push(*ins)
          self.score.busy |= int(ins[0].unit)
        else: self.score.tx(ins)
      return
    if plan.cfg and not (self.role == UNPACK and o.id in self.resident_bodies): self.score.configure(*plan.cfg)
    if o.id in self.math_loops:
      self.replay.prepare(self, self._repeat_spec(o))
      if self.score.busy & int(tt.Wait.SFPU): self.score.boundary(forget=())
      self.word(tt.MOP(template=1))
      self.score.busy |= int(tt.Wait.MATH)
      return
    if isinstance(plan, ZeroAccPlan) and (slot := self.p.placement[o.dst[0].id]).depth == 2:
      bank = slot.index % 2
      self.score.stall(tt.Stall.CFG, self.score.busy & int(tt.Wait.MATH))
      self._push(tt.SETC16(word=cfg.THREAD.dst_offset.word), bank << 8)
      self._push(tt.ZEROACC(mode=2, fp32=1), bank)
      self.score.busy |= int(tt.Wait.MATH)
      return
    if plan.accumulate is not None and plan.accumulate.op != "const":
      field = cfg.PACK.ctx[0].l1_acc
      byte, bit = divmod(field.shift, 8)
      clear = cfg.RMW_OPS[byte](word=field.word, mask=1 << bit, data=0)
      data = self.op("slli", self.scalar(plan.accumulate), imm=8 + bit)
      self.score.tx(tt.STALLWAIT(stall=tt.Stall.CFG, wait=field.reader))
      self.emit(RInst("push_word", rs1=self.op("or", data, self.li(int(clear)))))
      self.score.forget((field,))
    if plan.setup and o.id not in self.hoisted: self.score.tx(*plan.setup)
    if plan.repeat is not None:
      (x,) = o.dst
      stride, drain, lane = plan.repeat
      if drain and self.row(o.src[0]) != self.row(x): raise ValueError("macro requires an in-place destination")
      if (spec := self._repeat_spec(o)) is not None: self.replay.repeat(self, spec)
      else:
        broadcast = any(v.faces != x.faces for v in o.src)
        if broadcast:
          if self.score.busy & int(tt.Wait.MATH):
            self.score.stall(tt.Stall.THREAD, int(tt.Wait.MATH))
            self.score.busy &= ~int(tt.Wait.MATH)
          cnt, top = self.vreg(), self.label()
          self.emit(RInst("li", cnt, imm=x.faces))
          self.emit(RInst("label", label=top))
        for i in range(1 if broadcast else x.faces):
          for j in range(0, max(x.rows, 4), stride):
            if lane is not None: self.score.tx(tt.SFPIADD(imm=j // 2 % 2, src=15, dest=lane, mode=5))
            body = self._bind_body(plan, add_off=16 * i + j)
            if broadcast and j + stride >= max(x.rows, 4): self._advance_dst(body)
            self.score.tx(*body)
        if broadcast:
          self.emit(RInst("addi", cnt, cnt, imm=-1))
          self.emit(RInst("blt", rs1=ZERO, rs2=cnt, label=top))
          self.score.tx(tt.SETRWC(mask=4))
      if drain: self.score.tx(*([tt.SFPNOP()] * drain))
      return
    pacr = self._repeat_spec(o) if isinstance(plan, PackPlan) else None
    body = self.resident_bodies.get(o.id, plan.body)
    for item in (body[:-pacr.n] if pacr else body):
      if isinstance(item, Base): self.base(item.field, item.ref)
      elif isinstance(item, TX):
        word = item.bind(self.row)
        if isinstance(plan, PackPlan) and isinstance(item.word, tt.SetAdc) and (slot := self.p.placement[o.src[0].id]).depth == 2:
          self._push(word, (slot.index % 2) << 2)
        else: self.score.tx(word)
      else: self.score.tx(item)
    if pacr:
      self.replay.prepare(self, pacr)
      self.word(tt.MOP(template=1))
      self.score.busy |= int(tt.Wait.PACK0)

  def _map_loop(self, loop, ops) -> bool:
    n = loop.arg.bound
    if len(ops) == 1 and ops[0].id in self.math_loops:
      if n.op != "const" or n.arg > tt.MOP_MAX: return False
      self.emit_plan(ops[0])
      return True
    if (loop.scope or not ops or len(ops) != len(loop.dst) or n.op != "const" or not 1 < n.arg <= tt.MOP_MAX
        or any(o.kind != "MAP" or len(o.src) != 1 or o.src[0] is not x or self.row(x) != self.row(o.dst[0]) for o, x in zip(ops, loop.dst))):
      return False
    op = ops[0]
    if (spec := self._repeat_spec(op, n.arg)) is None: return False
    stride, drain, _ = op.arg.repeat
    if len(ops) > 1:
      if any(o.arg.setup or o.arg.repeat != (stride, 0, None) or o.arg.cfg != op.arg.cfg or o.dst[0].rows != 16
             or o.dst[0].faces != op.dst[0].faces for o in ops):
        return False
      words = [w for o in ops for w in self._bind_body(o.arg)]
      if len(words) > tt.REPLAY_LEN: return False
      self._advance_dst(words)
      spec = ReplaySpec("sfpu", tuple(words), spec.n, n.arg)
    self.score.configure(*op.arg.cfg, *cfg.addr_mod_sets(7, dst_incr=stride if op.dst[0].rows == 16 else 16))
    if len(spec.body) == 1: self.score.configure(*cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1))
    if op.id not in self.hoisted: self.score.tx(*op.arg.setup)
    self.replay.repeat(self, spec)
    self.score.tx(*([tt.SFPNOP()] * drain))
    return True

  def run(self, stream):
    if self.role == MATH and any(isinstance(o.arg, InstPlan) for o in stream):
      self.score.configure(cfg.THREAD.dst_offset(0))
    for o in stream:
      if o.kind == "SIGNAL" and o.arg.kind == "sem":
        for _ in range(o.arg.credits): self.score.tx(tt.SEMPOST(sems=1 << o.arg.slot))
    staged = {o.scope[-1] for o in stream if o.kind == "MAP" and self.p.placement[o.dst[0].id].depth == 2}
    ends = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "END"}
    for idx, op in enumerate(stream):
      if op.kind != "RANGE" or ends[op.id] != idx + 2: continue
      body, n = stream[idx + 1], op.arg.bound
      if isinstance(body.arg, MatrixPlan) or (isinstance(body.arg, WidenPlan) and body.dst[0].rows == 16):
        width = len(body.arg.body) // (body.arg.fidelity or 1)
        if width <= tt.REPLAY_LEN + 1 and n.vmax > 0:
          self.math_loops[body.id] = n.arg if n.op == "const" and n.arg <= tt.MOP_MAX else 1
    forwarded = {o.src[0].id for o in stream if o.kind == "COPY" and o.arg == "write"}
    skip: set[int] = set()
    for idx, o in enumerate(stream):
      if idx in skip: continue
      match o.kind:
        case "RANGE" | "IF":
          body = stream[idx + 1 : ends[o.id]]
          if o.kind == "RANGE" and self._map_loop(o, body): skip.update(range(idx + 1, ends[o.id] + 1))
          else: self.region(o, body)
        case "ELSE" | "END":
          self.region(o)
          if o.arg.opener in staged: self.score.configure(cfg.THREAD.dst_offset(0))
        case "SIGNAL" | "WAIT": self.channel(o)
        case "COPY":
          nxt = stream[idx + 1] if idx + 1 < len(stream) else None
          if (o.dst[0].id not in forwarded and nxt is not None and nxt.kind == "SIGNAL" and nxt.scope == o.scope
              and nxt.arg.kind == "counter" and not nxt.arg.credits):
            emit_dma(self, o, post=nxt.arg)
            skip.add(idx + 1)
          else: emit_dma(self, o)
        case "BCAST_L1" | "SEND" | "GATHER" | "EXCHANGE": emit_collective(self, o)
        case _ if isinstance(o.arg, InstPlan): self.emit_plan(o)
        case _: raise ValueError(f"unhandled {o.kind}")
    if stream and self.role < UNPACK: self._drain_dma()
    return self.assemble()

def emit(p):
  if 8 * (len(p.inputs) + len(p.outputs)) + 4 * len(p.params) > abi.ARG_BYTES: raise ValueError("too many kernel arguments")
  ctrl = max((o.arg.slot + 16 for s in p.streams for o in s if o.kind == "WAIT" and o.arg.kind == "counter"), default=COUNTERS)
  credit_slots, traffic = {}, [0, 0]
  ex_size, ex_rounds = 0, 0
  trips = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  for o in p.ops:
    match o.kind:
      case "BCAST_L1" | "SEND" | "GATHER" | "EXCHANGE":
        credit_slots[o.id] = ctrl
        ctrl += 32
        if o.kind == "EXCHANGE":
          sz = o.src[0].nbytes
          if ex_size and ex_size != sz: raise ValueError("all noc.exchange ops in a kernel must have the same byte size")
          ex_size = sz
          ex_rounds += prod(trips.get(i, 1) for i in o.scope)
      case "COPY":
        size = o.src[0].nbytes * prod(trips.get(i, 1) for i in o.scope)
        if isinstance(o.arg, Multicast):
          credit_slots[o.id] = ctrl
          ctrl += 16 * (1 + p.placement[o.dst[0].id].depth)
          traffic[o.role] += (size // (1 + o.arg.peers.vmax)) * 348
        else:
          traffic[o.role] += size * (428 if o.arg == "write" else 348)
  if ctrl > abi.KERNEL_CTRL + abi.CTRL_MAX: raise abi.L1Overflow("multicast credits exceed control region")
  code, asm = zip(*(Emitter(p, i, credit_slots).run(s) for i, s in enumerate(p.streams)))
  end = max((s.end for s in p.placement.values() if s.output is None), default=abi.DATA_BASE)
  flags = (abi.PROG_READ_PORTS if traffic[0] > traffic[1] else 0) | (abi.PROG_EXCHANGE if ex_rounds else 0)
  binary = abi.Program.pack(
    code, name=p.name, active=p.cores, ctrl=ctrl - abi.KERNEL_CTRL,
    flags=flags, exchange=(ex_size, ex_rounds), scratch=(max(abi.DATA_BASE, end),) * p.cores,
  )
  return replace(p, stage="emit", binary=binary, assembly=asm)
