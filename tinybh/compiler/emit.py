"""Bind physical addresses and symbolic TX operands, then link five PIC entries."""

from contextlib import contextmanager
from dataclasses import replace

from tinybh.asm import S0, ZERO, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.runtime import abi

from .hazard import Scoreboard, check_words
from .select import InstPlan
from .split import COUNTERS, check_streams, semaphore
from .uop import BRISC, MATH, TX, UNPACK, Base


class Stream(RV32Builder):
  """One physical core stream: Tensix (.ten/.cfg) on TRISCs, NoC (.read/.write) on BRISC/NCRISC, no RV32 required."""

  def __init__(self, role):
    super().__init__()
    self.role = role
    self.score = Scoreboard(role, self.word)
    self.audit = []

  def word(self, w):
    if self.role < UNPACK:
      raise ValueError("only TRISCs can issue Tensix instructions")
    self.audit.append(w)
    self.words(tt.inline(int(w)))

  def ten(self, *words):
    self.score.tx(*words)

  def cfg(self, *settings):
    self.score.configure(*settings)

  def _noc_stream(self, arg, local, nbytes, off=0, post_addr=0, post_val=0):
    if self.role >= UNPACK:
      raise ValueError("only BRISC/NCRISC can issue NoC transfers")
    desc = abi.KERNEL_CTRL + 80 * self.role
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
    self._noc_stream(arg, to, nbytes, off, post_addr, post_val)

  def write(self, src, arg, nbytes, *, off=0, post_addr=0, post_val=0):
    self._noc_stream(arg, src, nbytes, off, post_addr, post_val)

  def signal(self, addr, value=1):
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
    if self.role < UNPACK:
      self.fw.wait(addr, target)
    else:
      top, tgt = self.label(), self.li(target)
      self.emit(RInst("label", label=top))
      self.emit(RInst("fence"))
      self.emit(RInst("blt", rs1=self.ld(ZERO, addr), rs2=tgt, label=top))
      self.emit(RInst("fence"))

  @contextmanager
  def loop(self, n):
    i, lim, top, end = self.vreg(), self.li(n), self.label(), self.label()
    self.emit(RInst("li", i, imm=0))
    self.emit(RInst("beq", rs1=lim, rs2=ZERO, label=end))
    self.emit(RInst("label", label=top))
    yield i
    if self.role >= UNPACK:
      self.score.boundary()
    self.emit(RInst("addi", i, i, imm=1))
    self.emit(RInst("blt", rs1=i, rs2=lim, label=top))
    self.emit(RInst("label", label=end))

  def assemble(self):
    check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)


class FiveStreams:
  """Manual physical programs have local instruction checks only. The author owns protocols."""

  def __init__(self):
    self.brisc, self.ncrisc, self.unpack, self.math, self.pack = (Stream(i) for i in range(5))

  def compile(self, *, cores, name="", ctrl=0, scratch=()):
    from tinybh.helpers import VIZ

    streams = self.brisc, self.ncrisc, self.unpack, self.math, self.pack
    if not 1 <= cores <= 140 or not 0 <= ctrl <= abi.CTRL_MAX:
      raise ValueError("invalid cores or control size")
    built = tuple(s.assemble() for s in streams)
    prog = abi.Program.pack(tuple(b[0] for b in built), active=cores, name=name, ctrl=ctrl, scratch=scratch)
    if VIZ:
      from tinybh.tools.viz import record_raw_program

      record_raw_program(prog, assembly=tuple(b[1] for b in built))
    return prog


class Emitter(Stream):
  def __init__(self, p, role):
    super().__init__(role)
    self.p = p
    self.args = {x.id: 8 * i for i, x in enumerate(p.inputs + p.outputs)}
    base = 8 * (len(p.inputs) + len(p.outputs))
    self.param_offs = {i: base + 4 * i for i in range(len(p.params))}
    self.indices, self.control = {}, []
    self.scalar_stack = [{}]
    self.dma_dirty, self.region_dirty, self.region_forget = False, [], []
    self.replay_body, self.mop_cfg = None, None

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

  def _op_cfg(self, o):
    """Static CFG sets and dynamic fields directly from the selected InstPlan."""
    if not isinstance(o.arg, InstPlan):
      return (), ()
    sets, dyn = list(o.arg.cfg), []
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
      hoist, forget = [], set()
      if self.role >= UNPACK and body_ops:
        seen, varying = {}, set()
        for b in body_ops:
          sets, dyn = self._op_cfg(b)
          varying.update(dyn)
          for s in sets:
            f = s.field
            if f.volatile or (f in seen and seen[f] != s.value):
              varying.add(f)
            else:
              seen[f] = s.value
        if o.kind == "RANGE":
          hoist = [f(v) for f, v in seen.items() if f not in varying]
          forget = varying
        else:
          forget = set(seen) | varying
      if hoist:
        self.score.configure(*hoist)
      rep_specs = [s for b in body_ops if (s := self._repeat_spec(b)) is not None] if self.role == MATH and body_ops else []
      if o.kind == "RANGE" and len(rep_specs) == 1 and not any(b.kind == "IF" for b in body_ops):
        self._prepare_replay(*rep_specs[0])
      elif rep_specs:
        self.replay_body = self.mop_cfg = None
      drain = o.kind == "IF" or self._loop_needs_drain(body_ops, forget)
      if drain:
        self.score.boundary(forget=forget)
      self.region_forget.append((forget, drain, bool(rep_specs)))
      n, start, end = self.scalar(r.bound), self.label(), self.label()
      if r.index is not None:
        i = self.indices[r.opener] = self.vreg()
        self.emit(RInst("li", i, imm=0))
      self.emit(RInst("beq", rs1=n, rs2=ZERO, label=end))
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
      if has_rep and r.index is None:
        self.replay_body = self.mop_cfg = None
      self.scalar_stack.pop()
      entry_dirty, branch_dirty = self.region_dirty.pop()
      self.dma_dirty = self.dma_dirty or branch_dirty or (entry_dirty and r.bound.vmin == 0)
      n, start, end = self.control.pop()
      if r.index is not None:
        i = self.indices.pop(r.opener)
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
      target = self.op("addi", seq, imm=-c.credits) if c.credits else seq
      if self.role < UNPACK:
        self.fw.wait(c.slot, target)
      else:
        top = self.label()
        self.emit(RInst("label", label=top))
        self.emit(RInst("fence"))
        self.emit(RInst("blt", rs1=self.ld(ZERO, c.slot), rs2=target, label=top))
        self.emit(RInst("fence"))

  def address(self, x):
    offset = x.offset * x.stride
    if x.id in self.args:
      return self.op("add", self.ld(S0, self.args[x.id]), self.scalar(offset))
    s = self.p.placement[x.id]
    if s.index is not None:
      offset += (s.index % s.depth) * (s.size // s.depth)
    return self.scalar(offset + s.at)

  def row(self, x):
    if x.offset.op != "const":
      raise ValueError("dynamic Dst indexing")
    return self.p.placement[x.id].at + x.offset.arg * 16

  def dma(self, o, post=None):
    src, dst = o.src[0], o.dst[0]
    remote, local = (src, dst) if self.role == BRISC else (dst, src)
    desc = abi.KERNEL_CTRL + 80 * self.role
    if post is not None:
      seq = self.ld(ZERO, post.slot + 8)
      self.st(ZERO, self.op("addi", seq, imm=1), post.slot + 8)
      out_addr, first_val = self.li(post.slot), seq
    else:
      out_addr, first_val = ZERO, ZERO
    for i, v in enumerate(
      (
        self.op("addi", S0, imm=self.args[remote.id]),
        self.scalar(remote.offset * remote.stride),
        ZERO,
        self.address(local),
        self.li(local.nbytes),
        self.li(1),
        self.li(1),
        ZERO,
        out_addr,
        first_val,
      )
    ):
      self.st(ZERO, v, desc + i * 4)
    self.emit(RInst("fence"))
    self.fw.stream(desc)
    self.dma_dirty = True

  def base(self, field, x):
    if x.space == "Dst":
      self.score.configure(field(64 + 16 * self.row(x)))
      return
    # UNPACR and PACR address 16-byte units, biased by one unit.
    if self._is_static_l1(x):
      self.score.configure(field((self.p.placement[x.id].at + x.stride * x.offset.arg) // 16 - 1))
      return
    v = self.op("addi", self.op("srli", self.address(x), imm=4), imm=-1)
    reg = 4 + field.word // 48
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

  def _repeat_spec(self, o):
    if not isinstance(o.arg, InstPlan) or o.arg.repeat is None:
      return None
    (x,) = o.dst
    stride, _, lane = o.arg.repeat
    if not (x.rows == 16 and lane is None and len(o.arg.body) * x.faces * 16 // stride >= 48 and len(o.arg.body) > 1):
      return None
    if len(o.arg.body) > tt.REPLAY_LEN + 1:
      return None
    body = self._bind_body(o.arg)
    last = max(i for i, w in enumerate(body) if isinstance(w, tt.SfpuMem))
    body[last] = body[last].replace(addr_mod=7)
    return tuple(body), x.faces * 16 // stride

  def _prepare_replay(self, body, n):
    """Record slots 0..len-1 and MOP_CFG only when the body/config changed (safe re-recording)."""
    rec_key = tuple(int(w) for w in body[:-1])
    cfg_words = tt.mop_cfg_t1(n, 1, body[-1], start=tt.replay_exec(len(body) - 1))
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
      for w in tt.replay_record(body[:-1]):
        self.words(tt.inline(int(w)), 0x13)
      self.replay_body = rec_key
    if self.mop_cfg != cfg_words:
      base = self.li(cfg.MOP_CFG)
      for i, w in enumerate(cfg_words):
        self.st(base, self.li(w), 4 * i)
      self.emit(RInst("fence"))
      self.mop_cfg = cfg_words

  def repeat(self, body, n):
    """Use a fixed SFPU address step and replay a checked vector body."""
    if len(body) <= tt.REPLAY_LEN + 1:
      self._prepare_replay(body, n)
      if self.score.busy & int(tt.Wait.MATH):
        self.score.stall(tt.Stall.THREAD, int(tt.Wait.MATH))
        self.score.busy &= ~int(tt.Wait.MATH)
      self.word(tt.MOP(template=1))
    else:
      check_words(body)
      self.score.boundary(forget=())
      left, top = self.li(n), self.label()
      self.emit(RInst("label", label=top))
      self.score.tx(*body)
      self.emit(RInst("addi", left, left, imm=-1))
      self.emit(RInst("bne", rs1=left, rs2=ZERO, label=top))
    self.score.busy |= int(tt.Wait.SFPU)
    self.score.tx(tt.SETRWC(mask=4))

  def emit_plan(self, o):
    """Unified TRISC emitter for MOVE, FPU, MAP, REDUCE, and PACK."""
    plan = o.arg
    if plan.cfg:
      self.score.configure(*plan.cfg)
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
        for i in range(x.faces):
          for j in range(0, max(x.rows, 4), stride):
            if lane is not None:
              self.score.tx(tt.SFPIADD(imm=j // 2 % 2, src=15, dest=lane, mode=5))
            self.score.tx(*self._bind_body(plan, add_off=16 * i + j))
      if drain:
        self.score.tx(*([tt.SFPNOP()] * drain))
      return
    for item in plan.body:
      if isinstance(item, Base):
        self.base(item.field, item.ref)
      elif isinstance(item, TX):
        self.score.tx(item.bind(self.row))
      else:
        self.score.tx(item)

  def run(self, stream):
    if self.role == MATH and any(isinstance(o.arg, InstPlan) for o in stream):
      self.score.configure(cfg.THREAD.dst_offset(0))
    self.hoisted = set()
    lanes = [o for o in stream if isinstance(o.arg, InstPlan) and o.arg.repeat is not None]
    if len(lanes) == 1 and lanes[0].scope and lanes[0].arg.setup:
      self.score.tx(*lanes[0].arg.setup)
      self.hoisted.add(lanes[0].id)
    ends = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "END"}
    skip = set()
    for idx, o in enumerate(stream):
      if idx in skip:
        continue
      if o.kind in ("RANGE", "IF"):
        self.region(o, stream[idx + 1 : ends[o.id]])
      elif o.kind in ("ELSE", "END"):
        self.region(o)
      elif o.kind in ("SIGNAL", "WAIT"):
        self.channel(o)
      elif o.kind == "COPY":
        nxt = stream[idx + 1] if idx + 1 < len(stream) else None
        if nxt is not None and nxt.kind == "SIGNAL" and nxt.scope == o.scope and nxt.arg.kind == "counter" and not nxt.arg.credits:
          self.dma(o, post=nxt.arg)
          skip.add(idx + 1)
        else:
          self.dma(o)
      elif isinstance(o.arg, InstPlan):
        self.emit_plan(o)
      else:
        raise ValueError(f"unhandled {o.kind}")
    if stream and self.role < UNPACK:
      self._drain_dma()
    return self.assemble()


def emit(p):
  check_streams(p)
  if 8 * (len(p.inputs) + len(p.outputs)) + 4 * len(p.params) > abi.ARG_BYTES:
    raise ValueError("too many kernel arguments")
  code, asm = zip(*(Emitter(p, i).run(s) for i, s in enumerate(p.streams)))
  ctrl = max((o.arg.slot + 16 for s in p.streams for o in s if o.kind == "WAIT" and o.arg.kind == "counter"), default=COUNTERS)
  end = max((s.end for s in p.placement.values()), default=abi.DATA_BASE)
  binary = abi.Program.pack(
    code, name=p.name, active=p.cores, ctrl=ctrl - abi.KERNEL_CTRL, scratch=(max(abi.DATA_BASE, end),) * p.cores
  )
  return replace(p, stage="emit", binary=binary, assembly=asm)
