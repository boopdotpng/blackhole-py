"""Quarantined low-level 5-RISC assembly escape hatch (`raw_kernel`, `RawKernel`, `RawStreams`, `Stream`).

Everything here (and below it: `tinybh.asm`, `tinybh.autogen`, `tinybh.runtime.abi`) bypasses the safe `@bh.kernel`
compiler guarantees and is intentionally excluded from top-level `tinybh` exports and verified execution modes.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import update_wrapper
from typing import Any, Callable, Iterator, TYPE_CHECKING, overload
from tinybh.asm import S0, ZERO, Reg, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg, tensix as tt
from tinybh.runtime import abi
from tinybh.runtime.card import Workers
from tinybh.runtime.grid import Grid, launch_config
from tinybh.compiler.ir import BRISC, NCRISC, PACK, UNPACK

if TYPE_CHECKING:
  from tinybh.runtime.graph import Queue

W, S, O = tt.Wait, tt.Stall, tt.TensixOp
ENGINES = int(W.UNPACK0 | W.UNPACK1 | W.MATH | W.SFPU | W.PACK0)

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
      prev, busy = w, busy | W.SFPU
      continue
    if w.op is O.STALLWAIT and (int(w.stall) & S.SYNC): busy &= ~int(w.wait)
    if w.op is O.SEMPOST and busy: raise ValueError("SEMPOST before completion")
    busy |= int(w.unit) & ENGINES

class Scoreboard:
  def __init__(self, role: int, write):
    self.role, self.write = role, write
    self.busy, self.prev, self.known = 0, None, {}

  def stall(self, stall, wait: int):
    if wait: self.write(tt.STALLWAIT(stall=stall, wait=wait))

  def drain(self, wait: int):
    if w := self.busy & wait:
      self.stall(S.THREAD, w)
      self.busy &= ~w
      if w & W.SFPU: self.prev = None

  def boundary(self, forget=None):
    self.stall(S.THREAD, self.busy)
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
    if self.busy & W.MATH: self.drain(self.busy)
    self.prev = w
    self.busy |= W.SFPU

  def tx(self, *words):
    for w in words:
      unit = int(w.unit)
      if unit == W.SFPU:
        self.prepare_sfpu(w)
        self.write(w)
        continue
      op = w.op
      if unit & W.MATH and self.busy & W.SFPU: self.drain(self.busy)
      elif op is O.SETRWC and self.busy & W.SFPU: self.drain(W.SFPU)
      if op is O.SEMPOST: self.stall(S.SYNC, self.busy)
      self.write(w)
      if op is O.STALLWAIT and w.stall == S.THREAD:
        self.busy &= ~int(w.wait)
        if int(w.wait) & W.SFPU: self.prev = None
      self.busy |= unit & ENGINES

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
    self.stall(S.CFG, self.busy & wait)
    for (space, word), mask in changes.items():
      bits = self.known[space, word]
      if space is cfg.T: self.write(tt.SETC16(word=word, value=bits))
      else:
        for byte, rmw in enumerate(cfg.RMW_OPS):
          if m := mask >> (byte * 8) & 255: self.write(rmw(word=word, mask=m, data=(bits >> (byte * 8)) & m))

class RawLoop:
  """Counted RV32 loop builder returned by `Stream.loop(n)` (usable as `for i in s.loop(n):` or `with s.loop(n) as i:`)."""
  def __init__(self, stream: Stream, n: int):
    self.s, self.n = stream, n

  def __enter__(self) -> Reg:
    s = self.s
    self.i, self.lim, self.top, self.end = s.vreg(), s.li(self.n), s.label(), s.label()
    s.emit(RInst("li", self.i, imm=0))
    s.br("beq", self.lim, ZERO, self.end)
    s.lbl(self.top)
    return self.i

  def __exit__(self, exc_type: Any, *_: Any) -> None:
    if exc_type is not None: return
    s = self.s
    if s.role >= UNPACK: s.score.boundary()
    s.emit(RInst("addi", self.i, self.i, imm=1))
    s.br("blt", self.i, self.lim, self.top)
    s.lbl(self.end)

  def __iter__(self) -> Iterator[Reg]:
    with self as i: yield i

class Stream(RV32Builder):
  """Per-RISC RV32 + Tensix assembler stream (`.brisc`, `.ncrisc`, `.trisc0`, `.trisc1`, `.trisc2` on `RawStreams`)."""
  def __init__(self, role: int, *, audit: bool = True, parent: RawStreams | None = None):
    super().__init__()
    self.role, self._parent = role, parent
    self.score = Scoreboard(role, self.word)
    self.audit = [] if audit else None
    self.ctrl_end = 0
    self.dma_dirty = False

  def lbl(self, name: str) -> None:
    """Emit a branch target label."""
    self.emit(RInst("label", label=name))
  def fence(self) -> None:
    """Emit an RV32 memory `fence` instruction."""
    self.emit(RInst("fence"))
  def j(self, target: str) -> None:
    """Emit an unconditional jump to `target`."""
    self.emit(RInst("j", label=target))
  def br(self, op: str, a: Reg, b: Reg, target: str) -> None:
    """Emit a conditional RV32 branch (`beq`, `bne`, `blt`, `bge`, `bltu`, `bgeu`) to `target`."""
    self.emit(RInst(op, rs1=a, rs2=b, label=target))

  def bump(self, off: int, base: Reg = ZERO) -> tuple[Reg, Reg]:
    """Load `base[off]`, increment by 1, store back, and return `(old, new)`."""
    old = self.ld(base, off)
    new = self.op("addi", old, imm=1)
    self.st(base, new, off)
    return old, new

  @contextmanager
  def countdown(self, n: int, step: int = 1) -> Iterator[None]:
    """Emit a decrementing countdown loop running `ceil(n / step)` iterations."""
    cnt, top = self.vreg(), self.label()
    self.emit(RInst("li", cnt, imm=n))
    self.lbl(top)
    yield
    self.emit(RInst("addi", cnt, cnt, imm=-step))
    self.br("blt", ZERO, cnt, top)

  def finish_tensix(self, off: int = 4) -> None:
    """Drain all in-flight Tensix units on this TRISC and synchronize with the PC buffer."""
    self.score.boundary(forget=())
    pc = self.li(cfg.PC_BUF)
    self.st(pc, ZERO, off)
    self.op("andi", self.ld(pc, off), imm=0)

  def _touch_ctrl(self, addr: int, size: int = 4):
    if abi.KERNEL_CTRL <= addr < abi.KERNEL_CTRL + abi.CTRL_MAX:
      self.ctrl_end = max(self.ctrl_end, addr + size - abi.KERNEL_CTRL)

  def word(self, w: tt.Tensix) -> None:
    """Emit one validated Tensix instruction word directly onto this TRISC's instruction FIFO."""
    if self.role < UNPACK: raise ValueError("only TRISCs can issue Tensix instructions")
    if self.audit is None: validate(w)
    else: self.audit.append(w)
    self.words(tt.inline(int(w)))

  def tx(self, *words: tt.Tensix) -> None:
    """Emit one or more Tensix instructions through the hazard scoreboard (auto-inserting STALLWAIT/SFPNOP)."""
    self.score.tx(*words)
  def cfg(self, *settings: cfg.Set) -> None:
    """Write Tensix `cfg.*` ThreadConfig/Config register settings with automatic CFG stall insertion."""
    self.score.configure(*settings)

  def _transfer(self, ptr, offset, local, size: int, *, flag: int = 0, val: Reg | int = 0, rect: Reg = ZERO, rows: int = 1, pitch: int = 0):
    if flag: self._touch_ctrl(flag, 4)
    if rows <= 1 or pitch == size: rows, pitch, size = 1, 0, size * max(rows, 1)
    self.fw.dma(ptr, offset, local, size, flag, val, rect, rows, pitch)
    self.dma_dirty = True

  def read(self, arg: int, to: int, nbytes: int, *, off: int = 0, post_addr: int = 0, post_val: int = 0) -> None:
    """BRISC only: DMA `nbytes` from kernel argument `arg` (DRAM + `off`) into worker L1 address `to`."""
    if self.role != BRISC: raise ValueError("only BRISC/NCRISC can issue NoC transfers, use BRISC for reads")
    self._transfer(self.op("addi", S0, imm=8 * arg), off, to, nbytes, flag=post_addr, val=post_val)

  def write(self, src: int, arg: int, nbytes: int, *, off: int = 0, post_addr: int = 0, post_val: int = 0) -> None:
    """NCRISC only: DMA `nbytes` from worker L1 address `src` out to kernel argument `arg` (DRAM + `off`)."""
    if self.role != NCRISC: raise ValueError("only BRISC/NCRISC can issue NoC transfers, use NCRISC for writes")
    self._transfer(self.op("addi", S0, imm=8 * arg), off, src, nbytes, flag=post_addr, val=post_val)

  def _flag_addr(self, tag) -> int:
    if tag is None:
      tag = "brisc->trisc0" if self.role in (BRISC, UNPACK) else "trisc2->ncrisc" if self.role in (PACK, NCRISC) else None
      if tag is None: raise ValueError("pass tag= to signal/wait on TRISC1")
    if isinstance(tag, int) and abi.KERNEL_CTRL <= tag < abi.KERNEL_CTRL + abi.CTRL_MAX: return tag
    if self._parent is None: raise ValueError("raw address required outside RawStreams")
    return self._parent._flag(tag)

  def signal(self, value: int = 1, *, tag: Any = None) -> None:
    """Drain this RISC's engines/DMA and store `value` into the shared L1 control flag named by `tag`."""
    addr = self._flag_addr(tag)
    self._touch_ctrl(addr, 4)
    if self.role >= UNPACK: self.finish_tensix()
    else: self.fw.drain()
    self.st(ZERO, self.li(value), addr)
    self.fence()

  def _wait_addr(self, addr: int, target: Reg | int = 1):
    self._touch_ctrl(addr, 4)
    if self.role < UNPACK: self.fw.wait(addr, target)
    else:
      top, tgt = self.label(), self.li(target) if isinstance(target, int) else target
      self.lbl(top)
      self.fence()
      self.br("blt", self.ld(ZERO, addr), tgt, top)
      self.fence()

  def wait(self, target: Reg | int = 1, *, tag: Any = None) -> None:
    """Spin until the shared L1 control flag named by `tag` reaches at least `target`."""
    self._wait_addr(self._flag_addr(tag), target)

  def loop(self, n: int) -> RawLoop:
    """Return a counted RV32 loop (`for i in s.loop(n):`) yielding the loop index register `i`."""
    return RawLoop(self, n)

  def __getattr__(self, name: str) -> Any:
    if name.isupper() and hasattr(tt, name) and callable(fn := getattr(tt, name)):
      return lambda *args, **kw: self.tx(fn(*args, **kw))
    raise AttributeError(name)

  def assemble(self) -> tuple[bytes, list[str]]:
    """Audit emitted Tensix instructions and assemble this stream into RV32 machine code + disassembly."""
    if self.audit is not None: check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)

class RawStreams:
  """5-RISC raw assembler context passed to `@raw_kernel`: `.brisc`, `.trisc0`, `.trisc1`, `.trisc2`, `.ncrisc`, `.l1()`."""
  def __init__(self):
    self.brisc, self.ncrisc, self.trisc0, self.trisc1, self.trisc2 = (Stream(i, parent=self) for i in range(5))
    self._l1_ptr = abi.DATA_BASE
    self._flags: dict[object, int] = {}

  def l1(self, nbytes: int, *, align: int = 16) -> int:
    """Bump-allocate `nbytes` of worker L1 scratch starting at `DATA_BASE` (0x16000) and return its L1 byte address."""
    if nbytes <= 0 or align <= 0 or (align & (align - 1)): raise ValueError("invalid L1 allocation")
    addr = (self._l1_ptr + align - 1) & ~(align - 1)
    self._l1_ptr = addr + nbytes
    return addr

  def _flag(self, tag) -> int:
    if (addr := self._flags.get(tag)) is None:
      addr = self._flags[tag] = abi.KERNEL_CTRL + 4 * len(self._flags)
    return addr

  def compile(self, *, cores: int, name: str = "", ctrl: int | None = None, scratch: tuple[int, ...] = (), grid: Grid | None = None) -> abi.Program:
    """Assemble all 5 RISC streams into a launchable `Program` binary."""
    from tinybh.helpers import DEBUG, VIZ
    streams = (self.brisc, self.ncrisc, self.trisc0, self.trisc1, self.trisc2)
    ctrl = max(s.ctrl_end for s in streams) if ctrl is None else ctrl
    if not 1 <= cores <= 140 or not 0 <= ctrl <= abi.CTRL_MAX: raise ValueError("invalid cores or control size")
    if not scratch and self._l1_ptr > abi.DATA_BASE: scratch = ((self._l1_ptr + 15) & ~15,) * cores
    built = tuple(s.assemble() for s in streams)
    prog = abi.Program.pack(tuple(b[0] for b in built), active=cores, name=name, ctrl=ctrl, scratch=scratch)
    if VIZ:
      from tinybh.tools.viz import record_raw_program
      record_raw_program(prog, grid=grid, assembly=tuple(b[1] for b in built))
    if DEBUG:
      print(f"raw_kernel {prog.name}: {prog.cores}c, {len(prog.image)} B, ctrl={prog.ctrl:#x}, L1 {prog.l1_end:#x}")
      if int(DEBUG.value) >= 4:
        from tinybh.tools.disasm import disassemble
        for tab in disassemble(prog.image): print(f"\n[{tab['name']}]\n{tab['src']}")
    return prog

class RawKernel:
  """Low-level 5-RISC escape hatch: `def fn(k: RawStreams): k.brisc / k.trisc0 / k.trisc1 / k.trisc2 / k.ncrisc`."""
  def __init__(self, fn: Callable[..., Any], *, cores: int | Workers | None = None, ctrl: int | None = None,
               scratch: tuple[int, ...] = (), **options: Any):
    update_wrapper(self, fn)
    self.fn, self.cores, self.ctrl, self.scratch, self.options = fn, cores, ctrl, scratch, options

  def specialize(self, **options: Any) -> RawKernel:
    """Return a new `RawKernel` with compile-time keyword `options` bound."""
    return RawKernel(self.fn, cores=self.cores, ctrl=self.ctrl, scratch=self.scratch, **(self.options | options))

  def compile(self, *args: Any, grid: Grid | None = None, cores: int | Workers | None = None,
              ctrl: int | None = None, scratch: tuple[int, ...] | None = None, **kwargs: Any) -> abi.Program:
    """Run the raw builder and assemble all 5 RISC streams into a `Program` binary."""
    s = RawStreams()
    self.fn(s, *args, **(self.options | kwargs))
    grid, n = launch_config(grid, self.cores if cores is None else cores)
    return s.compile(
      cores=n, name=self.fn.__name__,
      ctrl=self.ctrl if ctrl is None else ctrl,
      scratch=self.scratch if scratch is None else scratch, grid=grid,
    )

  def enqueue(self, q: Queue, /, *args: Any, timed: bool = False) -> None:
    """Compile and enqueue this raw kernel onto `q` with positional buffer/scalar kernargs."""
    from tinybh.runtime.buffer import Buffer
    from tinybh.runtime.cluster import get_card
    card = next((a.card for a in args if isinstance(a, Buffer) and a.mem is not None), None) or get_card()
    prog = self.compile(grid=card.grid)
    kernargs = [a.mem if isinstance(a, Buffer) else a for a in args]
    q.exec(card, prog, kernargs, timed=timed)

  def __call__(self, *args: Any) -> None:
    """Execute this raw kernel eagerly (or record it into the active `@bh.jit`/`Queue.capture` queue)."""
    from tinybh.runtime.graph import Queue, _capture
    if (q := _capture.get()) is not None: return self.enqueue(q, *args)
    q = Queue()
    self.enqueue(q, *args)
    q.compile().run(wait=True)

@overload
def raw_kernel(fn: Callable[..., Any], *, cores: int | Workers | None = None, ctrl: int | None = None,
               scratch: tuple[int, ...] = (), **options: Any) -> RawKernel: ...
@overload
def raw_kernel(fn: None = None, *, cores: int | Workers | None = None, ctrl: int | None = None,
               scratch: tuple[int, ...] = (), **options: Any) -> Callable[[Callable[..., Any]], RawKernel]: ...
def raw_kernel(fn: Callable[..., Any] | None = None, *, cores: int | Workers | None = None, ctrl: int | None = None,
               scratch: tuple[int, ...] = (), **options: Any) -> RawKernel | Callable[[Callable[..., Any]], RawKernel]:
  """Decorator for low-level 5-RISC assembly kernels receiving a `RawStreams` context (`k.brisc`, `k.trisc0..2`, `k.ncrisc`)."""
  return (lambda f: RawKernel(f, cores=cores, ctrl=ctrl, scratch=scratch, **options)) if fn is None else RawKernel(fn, cores=cores, ctrl=ctrl, scratch=scratch, **options)

__all__ = ["RawKernel", "RawLoop", "RawStreams", "Stream", "raw_kernel"]
