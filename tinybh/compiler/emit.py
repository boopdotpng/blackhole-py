"""Emission: from five scheduled streams to RV32 and Tensix code.

The scoreboard inserts the stalls and NOPs the hardware needs. ReplayCache programs REPLAY buffers and MOP templates.
Stream is the raw per-process assembler behind @raw_kernel, and Emitter drives it from a placed program.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import update_wrapper
from math import prod
from tinybh.asm import S0, ZERO, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg, tensix as tt
from tinybh.dtype import dtypes
from tinybh.runtime import P150, abi
from tinybh.runtime.card import Workers
from .ir import BRISC, MATH, NCRISC, PACK, TX, UNPACK, Barrier, Base, Gather, Multicast, Port, Push, RemoteRead, Route, Send, Store, load_refs, val
from .lower import ACCUMULATING, COUNTERS, InstPlan, MatrixPlan, PackPlan, SfpuPlan, Step, UnpackPlan, WidenPlan, ZeroAccPlan, semaphore

# **** Hazards: instruction checks and the scoreboard ****

W, S, O = tt.Wait, tt.Stall, tt.TensixOp
ENGINES = W.UNPACK0 | W.UNPACK1 | W.MATH | W.SFPU | W.PACK0
_MATH, _SFPU, _ENGINES, _SYNC = int(W.MATH), int(W.SFPU), int(ENGINES), int(S.SYNC)
_STALL_THREAD, _STALL_SYNC, _STALL_CFG = S.THREAD, S.SYNC, S.CFG
_OP_STALL, _OP_SEMPOST = O.STALLWAIT, O.SEMPOST

def validate(word):
  if not isinstance(word, tt.Tensix): raise ValueError(f"invalid TX {word!r}")
  w = int(word)
  cls = tt.TENSIX.get(w >> 24)
  if cls is None or (w & ~cls._valid_mask & 0xFFFFFFFF): raise ValueError(f"invalid TX {word!r}")
  if error := word.check_hw(): raise ValueError(error)
  if word.sem_mask & ~255: raise ValueError("semaphore index out of range")

def check_words(words):
  prev, busy = None, 0
  for w in words:
    validate(w)
    if w.is_sfpu:
      if prev is not None and tt.needs_sfp_nop(prev, w): raise ValueError(f"missing SFPNOP before {w}")
      prev, busy = w, busy | _SFPU
      continue
    op = w.op
    if op is _OP_STALL and (int(w.stall) & _SYNC): busy &= ~int(w.wait)
    if op is _OP_SEMPOST and busy: raise ValueError("SEMPOST before completion")
    busy |= int(w.unit) & _ENGINES

class Scoreboard:
  def __init__(self, role: int, write):
    self.role, self.write = role, write
    self.busy, self.prev, self.known = 0, None, {}

  def stall(self, stall, wait: int):
    if wait: self.write(tt.STALLWAIT(stall=stall, wait=wait))

  def boundary(self, forget=None):
    self.stall(_STALL_THREAD, self.busy)
    if self.prev is not None and (self.prev.sfpu_post_nop or self.prev.lreg_late_writes): self.write(tt.SFPNOP())
    self.busy, self.prev = 0, None
    if forget is None: self.known = {}
    else: self.forget(forget)

  def forget(self, fields):
    for f in fields:
      self.known.pop(f, None)
      self.known.pop((f.space, f.word), None)

  def prepare_sfpu(self, w):
    if self.prev is not None and tt.needs_sfp_nop(self.prev, w): self.write(tt.SFPNOP())
    self.prev = w
    if self.busy & _MATH:
      self.stall(_STALL_THREAD, self.busy)
      self.busy = 0
    self.busy |= _SFPU

  def tx(self, *words):
    for w in words:
      unit = int(w.unit)
      if unit == _SFPU:
        self.prepare_sfpu(w)
        self.write(w)
        continue
      op = w.op
      if unit & _MATH and self.busy & _SFPU:
        self.stall(_STALL_THREAD, self.busy)
        self.busy = 0
      elif op is O.SETRWC and self.busy & _SFPU:
        self.stall(_STALL_THREAD, _SFPU)
        self.busy &= ~_SFPU
        self.prev = None
      if op is _OP_SEMPOST: self.stall(_STALL_SYNC, self.busy)
      self.write(w)
      if op is _OP_STALL and w.stall == _STALL_THREAD:
        self.busy &= ~int(w.wait)
        if int(w.wait) & _SFPU: self.prev = None
      self.busy |= unit & _ENGINES

  def configure(self, *settings):
    changes, wait = {}, 0
    for f, v in settings:
      if f.space is cfg.C and f.owner not in (-1, self.role - 2): raise ValueError(f"wrong owner for {f.name}")
      key = f.space, f.word
      old, bits = self.known.get(key, 0), v << f.shift
      if not f.volatile and key in self.known and old & f.mask == bits and f.space is cfg.T: continue
      if not f.volatile and self.known.get(f) == v: continue
      self.known[f] = v
      self.known[key] = old & ~f.mask | bits
      changes[key] = changes.get(key, 0) | f.mask
      wait |= f.reader
    self.stall(_STALL_CFG, self.busy & wait)
    for (space, word), mask in changes.items():
      bits = self.known[space, word]
      if space is cfg.T: self.write(tt.SETC16(word=word, value=bits))
      else:
        for byte, rmw in enumerate(cfg.RMW_OPS):
          if m := mask >> (byte * 8) & 255: self.write(rmw(word=word, mask=m, data=(bits >> (byte * 8)) & m))

# **** REPLAY buffers and MOP templates ****

@dataclass(frozen=True, slots=True)
class ReplaySpec:
  kind: str  # "pack" | "widen" | "mma" | "sfpu"
  body: tuple
  n: int
  passes: int = 1

class ReplayCache:
  """Tracks the TRISC REPLAY buffer and MOP_CFG state to avoid redundant reprogramming."""
  __slots__ = ("replay_body", "mop_cfg")

  def __init__(self):
    self.replay_body: tuple[int, ...] | None = None
    self.mop_cfg: tuple[int, ...] | None = None

  def invalidate(self):
    self.replay_body = self.mop_cfg = None

  def prepare(self, e, spec: ReplaySpec):
    body, n, passes = spec.body, spec.n, spec.passes
    match spec.kind:
      case "pack":
        record = ()
        cfg_words = tt.mop_cfg_t1(1, n, body[0], l0_last=body[-1], l1_last=body[-1])
      case "widen":
        record = ()
        cfg_words = tt.mop_cfg_t1(n, len(body) - 1, body[0], l0_last=body[-2], l1_last=body[-2], ends=(body[-1],))
      case "mma":
        width = len(body) // passes
        record = body[:width - 1]
        loop_w = tt.replay_exec(len(record)) if record else body[0]
        cfg_words = tt.mop_cfg_t1(n, passes, loop_w, loop1=body[width - 1] if record else None, l0_last=body[-1], l1_last=body[-1])
      case _ if len(body) > tt.REPLAY_LEN + 1:
        record, cfg_words = body[:tt.REPLAY_LEN], self.mop_cfg
      case _ if len(body) == 1:
        record = ()
        last = body[0].replace(addr_mod=2)
        cfg_words = tt.mop_cfg_t1(passes, n, body[0], l0_last=last, l1_last=last)
      case _ if passes > 1:
        record = body
        cfg_words = tt.mop_cfg_t1(passes, n, tt.replay_exec(len(body)), ends=(tt.SETRWC(mask=4),))
      case _:
        record = body[:-1]
        cfg_words = tt.mop_cfg_t1(n, 1, body[-1], start=tt.replay_exec(len(record)))
    rec_key = tuple(map(int, record)) if record else self.replay_body
    if self.replay_body == rec_key and self.mop_cfg == cfg_words: return
    check_words(body)
    e.score.boundary(forget=())
    pc = e.li(cfg.PC_BUF)
    e.st(pc, ZERO, 8)
    e.op("andi", e.ld(pc, 8), imm=0)
    e.emit(RInst("fence"))
    if self.replay_body != rec_key:
      e.words(0x13)
      for w in tt.replay_record(record): e.words(tt.inline(int(w)), 0x13)
      self.replay_body = rec_key
    if self.mop_cfg != cfg_words:
      base = e.li(cfg.MOP_CFG)
      for i, w in enumerate(cfg_words): e.st(base, e.li(w), 4 * i)
      e.emit(RInst("fence"))
      self.mop_cfg = cfg_words

  def repeat(self, e, spec: ReplaySpec):
    self.prepare(e, spec)
    if e.score.busy & int(tt.Wait.MATH):
      e.score.stall(tt.Stall.THREAD, int(tt.Wait.MATH))
      e.score.busy &= ~int(tt.Wait.MATH)
    if len(spec.body) > tt.REPLAY_LEN + 1:
      count, top = e.vreg(), e.label()
      e.emit(RInst("li", count, imm=spec.n))
      e.emit(RInst("label", label=top))
      e.word(tt.replay_exec(tt.REPLAY_LEN))
      for w in spec.body[tt.REPLAY_LEN:]: e.word(w)
      e.emit(RInst("addi", count, count, imm=-1))
      e.emit(RInst("blt", rs1=ZERO, rs2=count, label=top))
    else:
      e.word(tt.MOP(template=1))
    e.score.busy |= int(tt.Wait.SFPU)
    if spec.passes == 1: e.score.tx(tt.SETRWC(mask=4))

# **** Raw streams ****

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

  def tx(self, *words): self.score.tx(*words)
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

# **** Emitter ****

def _depends(v, index) -> bool:
  return v is index or any(_depends(s, index) for s in v.src)

_IMM_OPS = {"add": "addi", "and": "andi", "or": "ori", "xor": "xori", "slt": "slti"}

class Emitter(Stream):
  def __init__(self, p, role: int, credit_slots: dict[int | str, int]):
    super().__init__(role, audit=False)
    self.credit_slots, self.p = credit_slots, p
    self.args = {x.id: 8 * i for i, x in enumerate(p.inputs + p.outputs)}
    self.args.update({i: self.args[s.output] for i, s in p.placement.items() if s.output is not None})
    base = 8 * (len(p.inputs) + len(p.outputs))
    self.param_offs = {i: base + 4 * i for i in range(len(p.params))}
    self.indices: dict = {}
    # Explicit scratch and updated arguments can change through PACK, a NoC copy or a word store.
    self.mutable = {x.id for x in p.scratch} | {p.inputs[i].id for _, i in p.updates if p.inputs[i].space == "L1"}
    self.scalar_stack: list[dict] = [{}]
    self.dma_dirty = False
    self.replay = ReplayCache()
    self.resident_bodies: dict[int, list] = {}
    self.stepped: dict[int, tuple] = {}
    self.stepped_loops: set[int] = set()
    self.branches = {o.id for o in p.ops if o.kind == "IF"}
    self.hoisted: set[int] = set()
    self.math_loops: dict[int, int] = {}
    self.notes: dict[int, list[str]] = {}  # per loop, the fast path this process gave it or why it got none: `explain()` prints them

  # Walking the stream

  def run(self, stream):
    if self.role == MATH and any(isinstance(o.arg, InstPlan) for o in stream):
      self.score.configure(cfg.THREAD.dst_offset(0))
    for o in stream:
      if self.signals(o) and o.arg.via == "sem":
        for _ in range(o.arg.credits): self.score.tx(tt.SEMPOST(sems=1 << o.arg.slot))
    self.stream = stream
    self.ends = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "END"}
    self.elses = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "ELSE"}
    # Regions that rotate Dst halves leave the offset register moved, so they put it back on the way out.
    self.staged = {o.scope[-1] for o in stream if o.kind == "SFPU" and self.p.placement[o.dst[0].id].depth == 2}
    self.forwarded = {o.src[0].id for o in stream if o.kind == "COPY" and o.arg == "write"}
    self.l1_written = {o.dst[0].id for o in stream if o.kind == "COPY" and o.arg == "l1_copy" and o.dst}
    for idx, op in enumerate(stream):
      if op.kind == "RANGE" and isinstance(trips := self._mop_trips(op, stream[idx + 1:self.ends[op.id]]), int):
        self.math_loops[stream[idx + 1].id] = trips
    self.block(0, len(stream))
    if stream and self.role < UNPACK: self._drain_dma()
    # No outstanding return credit may arrive after the firmware clears this launch's control region.
    channels = {self.credit_slots[o.id]: len(o.arg.targets) for o in stream if isinstance(o.arg, Push)}
    for base, n in channels.items():
      for i in self.loop(n):
        line = self.op("add", self.li(base), self.op("slli", i, imm=4))
        self.fw.wait(line, self.ld(line, 4))
    return self.assemble()

  def block(self, lo: int, hi: int):
    """Emit `stream[lo:hi]` in order. A region opener hands its span to `region`, which recurses back here."""
    idx = lo
    while idx < hi:
      o = self.stream[idx]
      match o.kind:
        case "RANGE" | "IF":
          self.region(o, idx + 1, self.ends[o.id])
          idx = self.ends[o.id]
        case "SYNC": self.channel(o)
        case "COPY" if isinstance(o.arg, Step):
          # All RHSs see the old registers, including a bare reference in a swap.
          values = [self.scalar(x) for x in o.arg.values]
          regs = [self.indices[o.arg.opener, i] for i in range(len(values))]
          values = [self.op("mv", v) if v in regs[:i] else v for i, v in enumerate(values)]
          for reg, value in zip(regs, values):
            if reg != value: self.emit(RInst("mv", reg, value))
        case "COPY" if isinstance(o.arg, Store):
          self._drain_dma()
          addr, offset = self.word_addr(o.dst[0], o.arg.index)
          self.st(addr, self.scalar(o.arg.value), offset)
          self.emit(RInst("fence"))
        case "COPY" if o.arg == "l1_copy":
          if o.src[0].id in self.l1_written: self._drain_dma()
          nxt = self.stream[idx + 1] if idx + 1 < len(self.stream) else None
          if (o.dst[0].id not in self.forwarded and nxt is not None and self.signals(nxt) and nxt.scope == o.scope
              and nxt.arg.via == "counter" and not nxt.arg.credits):
            flag = nxt.arg.slot
            seq = self.op("addi", self.ld(ZERO, flag + 8), imm=1)
            self.st(ZERO, seq, flag + 8)
            self.fw.send(self.ld(ZERO, abi.CORE_NOC), self.address(o.dst[0]), self.address(o.src[0]), self.li(o.src[0].nbytes), self.li(flag), seq)
            idx += 1
          else:
            self.fw.send(self.ld(ZERO, abi.CORE_NOC), self.address(o.dst[0]), self.address(o.src[0]), self.li(o.src[0].nbytes), ZERO, ZERO)
          self.dma_dirty = True
        case "COPY" if isinstance(o.arg, RemoteRead):
          peer = self.scalar(o.arg.peer)
          nxt = self.stream[idx + 1] if idx + 1 < len(self.stream) else None
          if (o.dst[0].id not in self.forwarded and nxt is not None and self.signals(nxt) and nxt.scope == o.scope
              and nxt.arg.via == "counter" and not nxt.arg.credits):
            _pull(self, peer, self.address(o.src[0]), self.address(o.dst[0]), o.src[0].nbytes, post=nxt.arg)
            idx += 1
          else:
            _pull(self, peer, self.address(o.src[0]), self.address(o.dst[0]), o.src[0].nbytes)
        case "COPY" if isinstance(o.arg, Barrier):
          self._drain_dma()
          if isinstance(o.arg, Route): _route(self, o)
          else: _barrier(self, o)
        case "COPY" if isinstance(o.arg, Port): _port(self, o)
        case "COPY" if not o.dma: emit_collective(self, o)
        case "COPY":
          if o.arg == "write" and o.src[0].id in self.l1_written: self._drain_dma()
          nxt = self.stream[idx + 1] if idx + 1 < len(self.stream) else None
          if (o.dst[0].id not in self.forwarded and nxt is not None and self.signals(nxt) and nxt.scope == o.scope
              and nxt.arg.via == "counter" and not nxt.arg.credits):
            emit_dma(self, o, post=nxt.arg)
            idx += 1
          else: emit_dma(self, o)
        case _ if isinstance(o.arg, InstPlan): self.emit_plan(o)
        case _: raise ValueError(f"unhandled {o.kind}")
      idx += 1

  def region(self, o, lo: int, hi: int):
    """Emit the device loop or branch whose body is `stream[lo:hi]`. What the region must restore on exit lives in this frame."""
    r, body, is_loop = o.arg, self.stream[lo:hi], o.kind == "RANGE"
    if is_loop and r.test is None and not r.scalars and self._map_loop(o, body): return
    optional = is_loop and r.optional
    if optional or not is_loop: self.score.boundary(forget=())
    n, start, end = self.scalar(r.bound), self.label(), self.label()
    for slot, x in enumerate(r.scalars): self.indices[r.opener, slot] = self.op("mv", self.scalar(x))
    if not is_loop or optional: self.emit(RInst("beq", rs1=n, rs2=ZERO, label=end))
    hoist, forget, seen = self._config_split(body, is_loop)
    if hoist: self.score.configure(*hoist)
    if is_loop and self.role == PACK:
      # Every pack writes l1_acc. A shared predicate can move only as far
      # out as its last index, and a load from mutable L1 must stay put.
      def invariant(v):
        if v.op == "index": return v.arg in self.indices
        return v.op not in ("state", "result", "load_l1") and all(map(invariant, v.src))
      packs = [b for b in body if isinstance(b.arg, PackPlan)]
      if packs and packs[0].id not in self.hoisted:
        pred = packs[0].arg.accumulate
        if pred is not None and pred.op != "const" and invariant(pred) and all(b.arg.accumulate is pred for b in packs):
          self._l1_acc(pred)
          self.hoisted.update(b.id for b in packs)
    if is_loop and self.role == MATH:
      lanes = [b for b in body if isinstance(b.arg, InstPlan) and b.arg.uses_sfpu]
      if len(lanes) == 1 and lanes[0].arg.setup and lanes[0].id not in self.hoisted:
        self.score.tx(*lanes[0].arg.setup)
        self.hoisted.add(lanes[0].id)
    replays = [spec for b in body if (spec := self._repeat_spec(b)) is not None] if self.role in (MATH, PACK) and body else []
    if is_loop and len(replays) == 1 and not any(b.kind == "IF" for b in body): self.replay.prepare(self, replays[0])
    elif replays: self.replay.invalidate()
    resident = is_loop and not r.scalars and (self._step_unpack(r, body) or self._resident_moves(body))
    if is_loop and self.role >= UNPACK: self._note_loop(o, body, hoist, bool(replays), resident)
    drain = not is_loop or (not resident and self._loop_needs_drain(body, forget))
    if drain: self.score.boundary(forget=forget)
    if optional: forget.update(seen)
    if is_loop:
      i = self.indices[r.opener] = self.vreg()
      self.emit(RInst("li", i, imm=0))
    self.emit(RInst("label", label=start))
    entry_dirty, branch_dirty = self.dma_dirty, False
    async_ops = [k for k, b in enumerate(body) if b.dma or b.arg == "l1_copy" or isinstance(b.arg, (RemoteRead, Push))]
    if is_loop and r.bound.vmax > 1 and async_ops:
      if not any(self.signals(b) for b in body[async_ops[-1] + 1:]): self.dma_dirty = True
    restore_dst = o.id in self.staged
    split = self.elses.get(o.id, hi)
    with self.scoped_scalars():
      if r.test is not None: self.emit(RInst("beq", rs1=self.scalar(r.test), rs2=ZERO, label=end))
      self.block(lo, split)
    if split != hi:
      if drain: self.score.boundary(forget=forget)
      if replays: self.replay.invalidate()
      branch_dirty, self.dma_dirty = self.dma_dirty, entry_dirty
      skipped, end = end, self.label()
      self.emit(RInst("j", label=end))
      self.emit(RInst("label", label=skipped))
      if restore_dst: self.score.configure(cfg.THREAD.dst_offset(0))
      with self.scoped_scalars(): self.block(split + 1, hi)
    if drain: self.score.boundary(forget=forget)
    else: self.score.forget(forget)
    if replays and (not is_loop or optional): self.replay.invalidate()
    self.dma_dirty = self.dma_dirty or branch_dirty or (entry_dirty and r.optional)
    if is_loop:
      del self.indices[r.opener]
      if r.bound.vmax > 1:
        self.emit(RInst("addi", i, i, imm=1))
        self.emit(RInst("blt", rs1=i, rs2=n, label=start))
    self.emit(RInst("label", label=end))
    if restore_dst: self.score.configure(cfg.THREAD.dst_offset(0))

  def _note_loop(self, loop, body, hoist, replayed: bool, resident: bool):
    """Record what an RV32 loop kept out of its body, for `explain()`."""
    notes = self.notes.setdefault(loop.id, [])
    if self.role == MATH:
      trips, n = self._mop_trips(loop, body), loop.arg.bound
      if isinstance(trips, str): notes.append(f"RV32 loop, no MOP: {trips}")
      elif n.op != "const": notes.append("RV32 loop around one MOP per trip: the trip count is a runtime value")
      elif n.arg > tt.MOP_MAX: notes.append(f"RV32 loop around one MOP per trip: {n.arg} trips, a MOP counts to {tt.MOP_MAX}")
    else: notes.append("RV32 loop")
    if hoist: notes.append(f"{len(hoist)} config writes hoisted")
    if replayed: notes.append("REPLAY recorded once before the loop")
    if resident and loop.id in self.stepped_loops: notes.append("hardware counters step the SrcA and SrcB addresses")
    elif resident: notes.append("addresses set once before the loop")
    elif self.role in (UNPACK, PACK) and any(isinstance(b.arg, InstPlan) for b in body): notes.append("addresses set every trip")

  def _config_split(self, body, is_loop: bool):
    """Sort a region's config writes into the ones a loop can make once up front and the fields the scoreboard must forget afterwards."""
    seen, varying = {}, set()
    if self.role >= UNPACK:
      for b in body:
        sets, dyn = self._op_cfg(b)
        varying.update(dyn)
        for w in sets:
          f = w.field
          if f.volatile or (f in seen and seen[f] != w.value): varying.add(f)
          else: seen[f] = w.value
    if is_loop:
      # SETC16 replaces the entire thread word. Hoisting just its invariant
      # fields would lose them on the first write after forgetting the word.
      words = {f.word for f in varying if f.space is cfg.T}
      varying.update(f for f in seen if f.space is cfg.T and f.word in words)
      return [f(v) for f, v in seen.items() if f not in varying], varying, seen
    return [], set(seen) | varying, seen

  def _loop_needs_drain(self, body, forget) -> bool:
    if forget or self.score.prev is not None: return True
    if self.role == MATH:
      return any((isinstance(b.arg, InstPlan) and b.arg.uses_sfpu) or (b.kind == "SYNC" and b.arg.via == "counter") for b in body)
    return True

  def signals(self, o) -> bool:
    """Whether `o` is a `SYNC` this process is the sender of."""
    return o.kind == "SYNC" and o.arg.src == self.role

  def _finish_tensix(self):
    # A Tensix SEMWAIT can still be queued when the issuing RV32 is
    # already reading the next loop's trip count from L1.
    self.score.boundary(forget=())
    pc = self.li(cfg.PC_BUF)
    self.st(pc, ZERO, 4)
    self.op("andi", self.ld(pc, 4), imm=0)

  def channel(self, o):
    c, is_sig = o.arg, self.signals(o)
    if c.via == "sem":
      self.score.tx(*semaphore(o))
      return
    if is_sig:
      if self.role >= UNPACK: self._finish_tensix()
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

  # Loop fast paths: a whole loop as one MOP, or its addressing left to the hardware counters

  def _mop_trips(self, loop, body) -> int | str:
    """How many trips of `loop` one MOP runs, or why its body is not a MOP."""
    if loop.arg.test is not None or loop.arg.scalars: return "the RV32 evaluates the loop state each trip"
    if len(body) != 1: return f"its body has {len(body)} ops in this process and a MOP repeats one"
    (b,), n = body, loop.arg.bound
    if not (isinstance(b.arg, MatrixPlan) or (isinstance(b.arg, WidenPlan) and b.dst[0].rows == 16)):
      return "its body is not a matrix product or a full-face widen"
    width = len(b.arg.body) // (b.arg.fidelity if isinstance(b.arg, MatrixPlan) else 1)
    if width > tt.REPLAY_LEN + 1: return f"one trip is {width} words and REPLAY holds {tt.REPLAY_LEN}"
    if n.vmax <= 0: return "it never runs"
    return n.arg if n.op == "const" and n.arg <= tt.MOP_MAX else 1

  def _map_loop(self, loop, ops) -> bool:
    n = loop.arg.bound
    if len(ops) == 1 and ops[0].id in self.math_loops:
      if n.op != "const" or n.arg > tt.MOP_MAX: return False
      self.emit_plan(ops[0])
      self.notes[loop.id] = [f"one MOP runs all {n.arg} trips"]
      return True
    if (loop.scope or not ops or len(ops) != len(loop.dst) or n.op != "const" or not 1 < n.arg <= tt.MOP_MAX
        or any(o.kind != "SFPU" or len(o.src) != 1 or len(o.dst) != 1 or o.src[0] is not x or self.row(x) != self.row(o.dst[0])
               for o, x in zip(ops, loop.dst))):
      return False
    op = ops[0]
    if (spec := self._repeat_spec(op, n.arg)) is None: return False
    stride, drain, _ = op.arg.repeat
    if len(ops) > 1:
      if any(not isinstance(o.arg, SfpuPlan) or o.arg.setup or o.arg.repeat != (stride, 0, None) or o.arg.cfg != op.arg.cfg or o.dst[0].rows != 16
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
    self.notes[loop.id] = [f"one REPLAY runs all {n.arg} trips of the lane pass"]
    return True

  def _repeat_spec(self, o, passes: int = 1) -> ReplaySpec | None:
    if isinstance(o.arg, PackPlan) and not o.dst[0].row_major and o.src[0].faces == 16 and o.src[0].rows == 16:
      return ReplaySpec("pack", o.arg.packs, 64)
    if o.id in self.math_loops:
      kind = "widen" if isinstance(o.arg, WidenPlan) else ("mma" if isinstance(o.arg, MatrixPlan) and o.arg.kind in ACCUMULATING else "sfpu")
      return ReplaySpec(kind, tuple(self._bind_body(o.arg)), self.math_loops[o.id], o.arg.fidelity if isinstance(o.arg, MatrixPlan) else 1)
    if not isinstance(o.arg, SfpuPlan) or o.arg.repeat is None: return None
    x = o.dst[0]
    stride, drain, lane = o.arg.repeat
    if lane is not None or any(v.faces != x.faces for v in o.src): return None
    if x.rows < 16 and (passes == 1 or drain): return None
    words = len(o.arg.body) * x.faces * 16 // stride
    if any(self.p.placement[v.id].depth == 2 for v in o.dst) and words <= 384: return None
    threshold = 128 if any((~k if k < 0 else k) in self.branches for k in o.scope) else 48
    if passes == 1 and (words < threshold or len(o.arg.body) == 1): return None
    step = stride if x.rows == 16 else 16
    offsets = (0,) if x.rows == 16 else range(0, max(x.rows, 4), stride)
    if passes > 1 and len(o.arg.body) * len(offsets) > tt.REPLAY_LEN: return None
    body = [w for off in offsets for w in self._bind_body(o.arg, add_off=off)]
    self._advance_dst(body)
    return ReplaySpec("sfpu", tuple(body), x.faces * 16 // step, passes)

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
    self.stepped_loops.add(r.opener)
    return True

  def _resident_moves(self, ops) -> bool:
    ops = [o for o in ops if o.kind != "SYNC" or o.arg.via != "sem"]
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

  # Instruction plans

  def _l1_acc(self, pred):
    field = cfg.PACK.ctx[0].l1_acc
    byte, bit = divmod(field.shift, 8)
    clear = cfg.RMW_OPS[byte](word=field.word, mask=1 << bit, data=0)
    data = self.op("slli", self.scalar(pred), imm=8 + bit)
    self.score.tx(tt.STALLWAIT(stall=tt.Stall.CFG, wait=field.reader))
    self.emit(RInst("push_word", rs1=self.op("or", data, self.li(int(clear)))))
    self.score.forget((field,))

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
    if isinstance(plan, PackPlan) and plan.accumulate is not None and plan.accumulate.op != "const" and o.id not in self.hoisted:
      self._l1_acc(plan.accumulate)
    if plan.setup and o.id not in self.hoisted: self.score.tx(*plan.setup)
    if isinstance(plan, SfpuPlan) and plan.repeat is not None: return self._lanes(o)
    pacr = self._repeat_spec(o) if isinstance(plan, PackPlan) else None
    body = self.resident_bodies.get(o.id, plan.body)
    for item in (body[:-pacr.n] if pacr else body):
      if isinstance(item, Base): self.base(item.field, item.ref)
      elif isinstance(item, tt.SfpuLoadImm) and isinstance(plan, SfpuPlan) and plan.scalar is not None and plan.scalar.op != "const":
        # SFPLOADI has an unshifted 16-bit immediate. Mask off sign extension after RV32 SRAI.
        v = plan.scalar >> 16 if item.mode == tt.LoadImm.UPPER else plan.scalar
        validate(item)
        self.score.prepare_sfpu(item)
        self._push(item, v & 0xFFFF)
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

  def _lanes(self, o):
    """A compiled lane expression: one REPLAY when it is long enough to pay, else its words once per group of rows."""
    plan, x = o.arg, o.dst[0]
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
          if lane is not None:
            base = (j & ~3) * 16 if plan.lane_row else 0
            self.score.tx(tt.SFPIADD(imm=base + (j // 2 % 2), src=tt.LReg.LANE_X2, dest=lane, mode=5))
          body = self._bind_body(plan, add_off=16 * i + j)
          if broadcast and j + stride >= max(x.rows, 4): self._advance_dst(body)
          self.score.tx(*body)
      if broadcast:
        self.emit(RInst("addi", cnt, cnt, imm=-1))
        self.emit(RInst("blt", rs1=ZERO, rs2=cnt, label=top))
        self.score.tx(tt.SETRWC(mask=4))
    if drain: self.score.tx(*([tt.SFPNOP()] * drain))

  def _op_cfg(self, o):
    if not isinstance(o.arg, InstPlan): return (), ()
    sets, dyn = list(o.arg.cfg), []
    if isinstance(o.arg, PackPlan) and o.arg.accumulate is not None and o.arg.accumulate.op != "const": dyn.append(cfg.PACK.ctx[0].l1_acc)
    for item in o.arg.body:
      if isinstance(item, Base):
        if item.ref.space == "Dst": sets.append(item.field(64 + 16 * self.row(item.ref)))
        elif self._is_static_l1(item.ref):
          sets.append(item.field((self.p.placement[item.ref.id].at + item.ref.stride * item.ref.offset.arg) // 16 - 1))
        else: dyn.append(item.field)
    return tuple(sets), tuple(dyn)

  def _bind_body(self, plan, *, add_off: int = 0) -> list:
    row_of = (lambda ref: self.row(ref) + add_off) if add_off else self.row
    return [it.bind(row_of) if isinstance(it, TX) else it for it in plan.body]

  @staticmethod
  def _advance_dst(body: list):
    last = max(i for i, w in enumerate(body) if isinstance(w, tt.SfpuMem))
    body[last] = body[last].replace(addr_mod=7)

  def _push(self, word, bits_val):
    self.emit(RInst("push_word", rs1=self.op("or", self.li(int(word)), self.scalar(bits_val))))

  # Storage: L1 addresses, Dst rows and base registers

  def _is_static_l1(self, x) -> bool:
    return x.id not in self.args and (self.p.placement[x.id].index is None or self.p.placement[x.id].depth == 1) and x.offset.op == "const"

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

  # RV32 scalars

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

  def scalar(self, v):
    if isinstance(v, int): return self.li(v)
    if v.op == "const": return self.li(v.arg)
    if v.op in ("index", "state", "result"): return self.indices[v.arg]
    if self.mutable and any(x.id in self.mutable for x in load_refs(v)): return self._scalar(v)
    key = id(v)
    for scope in reversed(self.scalar_stack):
      if (hit := scope.get(key)) is not None and hit[0] is v: return hit[1]
    res = self._scalar(v)
    self.scalar_stack[-1][key] = (v, res)
    return res

  def word_addr(self, x, idx):
    addr = self.address(x)
    if idx.op == "const" and -2048 <= idx.arg * 4 <= 2047: return addr, idx.arg * 4
    return self.op("add", addr, self.op("slli", self.scalar(idx), imm=2)), 0

  def _scalar(self, v):
    match v.op:
      case "special": return self.ld(ZERO, {"id": abi.CORE_ID, "x": abi.CORE_X, "y": abi.CORE_Y}[v.arg])
      case "param": return self.ld(S0, self.param_offs[v.arg[0]])
      case "load_l1":
        if self.role >= UNPACK: self._finish_tensix()
        else: self._drain_dma()
        # PACK and NoC writes do not invalidate the RV32's four-line L0 cache.
        self.emit(RInst("fence"))
        return self.ld(*self.word_addr(v.arg, v.src[0]))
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

  def _drain_dma(self):
    if self.dma_dirty:
      self.fw.drain()
      self.dma_dirty = False

# **** DMA and collectives ****

def _emit_multicast(e, o, first):
  group = o.arg
  slot = e.p.placement[o.dst[0].id]
  depth = slot.depth
  fresh = (depth == 1 or slot.ring == o.scope) and all(
    s is slot or slot.end <= s.at or s.end <= slot.at for s in e.p.placement.values() if s.output is None
  )
  leader, done = e.scalar(group.leader), e.label()
  e.scalar_stack.append({})
  if not fresh or o.scope != slot.ring or (slot.index is not None and slot.index.vmax >= depth):
    root, issue = e.label(), e.label()
    if fresh: e.emit(RInst("blt", rs1=first, rs2=e.li(depth), label=issue))
    credit = e.li(e.credit_slots[o.id] + 16)
    if depth > 1:
      offset = e.op("rem", first, e.li(depth))
      credit = e.op("add", credit, e.op("slli", offset, imm=4))
    visit = e.op("div", first, e.li(depth)) if depth > 1 else first
    target = e.op("mul", visit if fresh else e.op("addi", visit, imm=1), e.scalar(group.peers))
    dest = e.scalar(group.target)
    e.emit(RInst("bne", rs1=leader, rs2=ZERO, label=root))
    e.fw.atomic(credit, dest)
    e.emit(RInst("j", label=done))
    e.emit(RInst("label", label=root))
    e.fw.wait(credit, target)
    e.emit(RInst("label", label=issue))
    e.scalar_stack[-1].clear()
  e.emit(RInst("beq", rs1=leader, rs2=ZERO, label=done))
  return done

def _transfer(e, ptr, offset, local, size, *, flag=0, first=ZERO, rect=ZERO, rows=1, pitch=0):
  desc = abi.KERNEL_CTRL + 80 * e.role
  fields = (ptr, offset, ZERO, local, e.li(size), e.li(1), e.li(1), ZERO, e.li(flag), first, rect, ZERO, ZERO, ZERO,
            e.li(rows if rows > 1 else 0), e.li(pitch), e.li(size if rows > 1 else 0))
  for i, v in enumerate(fields): e.st(ZERO, v, desc + i * 4)
  e.emit(RInst("fence"))
  e.fw.stream(desc)
  e.dma_dirty = True

def _pull(e, peer, src, dst, size, *, post=None, drain=False):
  # The last two words of StreamDesc are flags and dims_ptr. Keep the tile address separate.
  ptr = e.credit_slots["pull"]
  e.st(ZERO, src, ptr)
  e.st(ZERO, e.op("or", peer, e.li(1 << 30)), ptr + 4)
  flag = post.slot if post else 0
  first = e.ld(ZERO, flag + 8) if flag else ZERO
  if flag: e.st(ZERO, e.op("addi", first, imm=1), flag + 8)
  _transfer(e, e.li(ptr), ZERO, dst, size, flag=flag, first=first)
  if drain: e._drain_dma()

def _port(e, o):
  """Each source/target pair has a private FIFO. Senders track (freed, sent), receivers (ready, popped)."""
  from .trace import Core, _physical, worker_rank
  a, base = o.arg, e.credit_slots[o.id]
  ring, item = a.buffers(o)
  cid, peer = Core(e.p.cores, e.p.grid).id, a.peer.clamp(0, e.p.cores - 1)
  push = isinstance(a, Push)
  if push and item.id in e.l1_written: e._drain_dma()
  src = worker_rank(cid if push else peer, a.sources)
  dst = worker_rank(peer if push else cid, a.targets)
  free, ready = e.scalar(base + dst * 16), e.scalar(base + src * 16 + 8)
  here = free if push else ready
  index = e.ld(here, 4)
  seq = e.op("addi", index, imm=1)
  e.st(here, seq, 4)
  e.fw.wait(here, e.op("sub", seq, e.li(a.depth)) if push else seq)
  target = e.scalar(_physical(peer // e.p.grid.rows, peer % e.p.grid.rows))
  slot = e.scalar(e._local(ring) + src * (a.depth * item.nbytes))
  if a.depth > 1:
    slot = e.op("add", slot, e.op("mul", e.op("remu", index, e.li(a.depth)), e.li(item.nbytes)))
  if push:
    e.fw.send(target, slot, e.address(item), item.nbytes, ready, seq)
    e.dma_dirty = True
  else:
    _pull(e, e.ld(ZERO, abi.CORE_NOC), slot, e.address(item), item.nbytes, drain=True)
    e.fw.atomic(free, target)

def emit_dma(e, o, post=None):
  src, dst = o.src[0], o.dst[0]
  remote, local = (src, dst) if src.space == "DRAM" else (dst, src)
  group = o.arg if isinstance(o.arg, Multicast) else None
  flag = post.slot if post else e.credit_slots[o.id] if group else 0
  first = e.ld(ZERO, flag + 8) if flag else ZERO
  if flag:
    seq = e.op("addi", first, imm=1)
    e.st(ZERO, seq, flag + 8)
  if group: done = _emit_multicast(e, o, first)
  rows = remote.tiles[0] if remote.row_pitch else 1
  size = local.nbytes // rows
  _transfer(e, e.op("addi", S0, imm=e.args[remote.id]), e.scalar(remote.offset * remote.stride), e.address(local), size,
            flag=flag, first=first, rect=e.scalar(group.rect) if group else ZERO, rows=rows, pitch=remote.row_pitch * remote.stride)
  if group:
    e.scalar_stack.pop()
    e.emit(RInst("label", label=done))
    if not post: e.fw.wait(flag, seq)

def _barrier(e, o):
  """Each non-root arrives once per round. Only the root releases the group."""
  group, flag = o.arg, e.credit_slots[o.id]
  seq = e.op("addi", e.ld(ZERO, flag + 8), imm=1)
  e.st(ZERO, seq, flag + 8)
  root, done = e.label(), e.label()
  e.emit(RInst("bne", rs1=e.scalar(group.leader), rs2=ZERO, label=root))
  with e.scoped_scalars():
    # Under fan-in a posted arrival at the root can race a returning slot
    # increment at that same NIU. Keep both operations non-posted for route.
    e.fw.atomic(flag + 16, e.scalar(group.target), response=flag + 32 if isinstance(group, Route) else 0)
    e.fw.wait(flag, seq)
  e.emit(RInst("j", label=done))
  e.emit(RInst("label", label=root))
  with e.scoped_scalars():
    e.fw.wait(flag + 16, e.op("mul", seq, e.scalar(group.peers)))
    e.fw.bcast(0, 0, e.scalar(group.rect), flag, seq)
  e.emit(RInst("label", label=done))

def _route(e, o):
  (src,), (inbox, count), a = o.src, o.dst, o.arg
  response = e.credit_slots[o.id] + 32
  counter, cap = e.address(count), e.li(a.capacity)
  e.st(counter, ZERO, 0)
  e.emit(RInst("fence"))
  _barrier(e, o)
  with e.when(e.scalar(a.valid)):
    peer = e.scalar(a.peer)
    e.fw.atomic(counter, e.op("or", peer, e.li(1 << 24)), response=response)
    index = e.ld(ZERO, response)
    with e.when(e.op("slt", index, cap)):
      addr = e.op("add", e.address(inbox), e.op("mul", index, e.li(src.nbytes)))
      e.fw.send(peer, addr, e.address(src), src.nbytes)
      e.fw.drain()
  _barrier(e, o)
  with e.when(e.op("slt", cap, e.ld(counter, 0))): e.st(counter, cap, 0)
  e.emit(RInst("fence"))

def _copy_l1_words(e, dst_reg, src_reg, nbytes: int):
  if nbytes <= 0: return
  d, s, left, top = e.vreg(), e.vreg(), e.vreg(), e.label()
  e.emit(RInst("addi", d, dst_reg, imm=0))
  e.emit(RInst("addi", s, src_reg, imm=0))
  e.emit(RInst("li", left, imm=nbytes))
  e.emit(RInst("label", label=top))
  e.st(d, e.ld(s, 0), 0)
  e.emit(RInst("addi", s, s, imm=4))
  e.emit(RInst("addi", d, d, imm=4))
  e.emit(RInst("addi", left, left, imm=-4))
  e.emit(RInst("bne", rs1=left, rs2=ZERO, label=top))
  e.emit(RInst("fence"))

def emit_collective(e, o):
  e._drain_dma()
  flag = e.credit_slots[o.id]
  credit = flag + 16
  first = e.ld(ZERO, flag + 8)
  seq = e.op("addi", first, imm=1)
  e.st(ZERO, seq, flag + 8)
  src, dst = o.src[0], o.dst[0]
  match o.arg:
    case Multicast() as g:
      leader, root_lbl, done_lbl = e.scalar(g.leader), e.label(), e.label()
      e.emit(RInst("bne", rs1=leader, rs2=ZERO, label=root_lbl))
      with e.scoped_scalars():
        e.fw.atomic(e.li(credit), e.scalar(g.target))
        e.fw.wait(e.li(flag), seq)
      e.emit(RInst("j", label=done_lbl))
      e.emit(RInst("label", label=root_lbl))
      with e.scoped_scalars():
        e.fw.wait(e.li(credit), e.op("mul", seq, e.scalar(g.peers)))
        same_slot = (src.id in e.p.placement and dst.id in e.p.placement
                     and e.p.placement[src.id].at == e.p.placement[dst.id].at
                     and src.offset is val(0) and e.p.placement[src.id].depth == 1)
        if not same_slot:
          if dst.nbytes > 128:
            e.fw.send(e.ld(ZERO, abi.CORE_NOC), e.address(dst), e.address(src), e.li(dst.nbytes), ZERO, ZERO)
            e.fw.drain()
          else:
            _copy_l1_words(e, e.address(dst), e.address(src), dst.nbytes)
        e.fw.bcast(e.address(dst), e.li(dst.nbytes), e.scalar(g.rect), e.li(flag), seq)
      e.emit(RInst("label", label=done_lbl))
    case Send() as s:
      sp, rp = e.scalar(s.send_pred), e.scalar(s.recv_pred)
      with e.when(rp): e.fw.atomic(e.li(credit), e.scalar(s.from_peer | (1 << 24)))
      with e.when(sp):
        e.fw.wait(e.li(credit), seq)
        e.fw.send(e.scalar(s.peer), e.address(dst), e.address(src), e.li(src.nbytes), e.li(flag), seq)
      with e.when(rp): e.fw.wait(e.li(flag), seq)
      with e.when(sp): e.fw.drain()
    case Gather() as g:
      loops = {op.id: op.arg.bound.vmax for op in e.p.ops if op.kind == "RANGE"}
      pred, is_root = e.scalar(g.pred), e.scalar(g.is_root)
      if any(loops.get(k, 1) > 1 for k in o.scope):
        with e.when(first):
          with e.when(is_root): e.fw.bcast(ZERO, ZERO, e.li(abi.RECT_ALL | (1 << 24)), e.li(credit), first)
          with e.when(pred): e.fw.wait(e.li(credit), first)
      with e.when(pred):
        dst_addr = e.op("add", e.address(dst), e.scalar(g.at * src.nbytes))
        e.fw.send(e.scalar(g.root), dst_addr, e.address(src), e.li(src.nbytes), ZERO, ZERO)
        e.fw.drain()
        e.fw.atomic(e.li(flag), e.scalar(g.root | (1 << 24)))
      with e.when(is_root): e.fw.wait(e.li(flag), e.op("mul", seq, e.li(g.count)))
    case _:
      e.fw.exchange(e.address(src), e.address(dst), e.li(src.nbytes), e.li(e.p.cores), e.li(flag))

# **** Program assembly ****

def emit(p):
  if 8 * (len(p.inputs) + len(p.outputs)) + 4 * len(p.params) > abi.ARG_BYTES: raise ValueError("too many kernel arguments")
  ctrl = max((o.arg.slot + 16 for o in p.ops if o.kind == "SYNC" and o.arg.via == "counter"), default=COUNTERS)
  credit_slots, traffic = {}, [0, 0]
  if any(isinstance(o.arg, (Port, RemoteRead)) for o in p.ops):
    credit_slots["pull"] = ctrl
    ctrl += 16
  ex_size, ex_rounds = 0, 0
  ports = {}
  trips = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  for o in p.ops:
    if o.kind != "COPY" or isinstance(o.arg, (Step, Store, RemoteRead)) or o.arg == "l1_copy": continue
    if isinstance(o.arg, Port):
      key = o.arg.buffers(o)[0].id
      if key not in ports:
        ports[key] = ctrl
        ctrl += 16 * max(len(o.arg.sources), len(o.arg.targets))
      credit_slots[o.id] = ports[key]
      continue
    if isinstance(o.arg, Barrier):
      credit_slots[o.id] = ctrl
      ctrl += 48 if isinstance(o.arg, Route) else 32
      continue
    calls = prod(trips.get(i, 1) for i in o.scope)
    size = o.src[0].nbytes * calls
    if not o.dma:
      credit_slots[o.id] = ctrl
      ctrl += 32
      if o.arg == "exchange":
        if ex_size and ex_size != o.src[0].nbytes: raise ValueError("all exchanges in a kernel must have the same byte size")
        ex_size = o.src[0].nbytes
        ex_rounds += calls
    elif isinstance(o.arg, Multicast):
      credit_slots[o.id] = ctrl
      ctrl += 16 * (1 + p.placement[o.dst[0].id].depth)
      traffic[o.role] += (size // (1 + o.arg.peers.vmax)) * 348
    else:
      traffic[o.role] += size * (428 if o.arg == "write" else 348)
  if ctrl > abi.KERNEL_CTRL + abi.CTRL_MAX: raise abi.L1Overflow("communication credits exceed control region")
  emitters = [Emitter(p, i, credit_slots) for i in range(len(p.streams))]
  code, asm = zip(*(e.run(s) for e, s in zip(emitters, p.streams)))
  end = max((s.end for s in p.placement.values() if s.output is None), default=abi.DATA_BASE)
  flags = (abi.PROG_READ_PORTS if traffic[0] > traffic[1] else 0) | (abi.PROG_EXCHANGE if ex_rounds else 0)
  binary = abi.Program.pack(
    code, name=p.name, active=p.cores, ctrl=ctrl - abi.KERNEL_CTRL,
    flags=flags, exchange=(ex_size, ex_rounds), scratch=(max(abi.DATA_BASE, end),) * p.cores,
  )
  return replace(p, stage="emit", binary=binary, assembly=asm, notes=tuple(e.notes for e in emitters))
