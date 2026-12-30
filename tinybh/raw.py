"""Quarantined low-level 5-RISC assembly escape hatch (`raw_kernel`, `RawKernel`, `RawStreams`, `Stream`).

Everything here (and below it: `tinybh.asm`, `tinybh.autogen`, `tinybh.runtime.abi`) bypasses the safe `@bh.kernel`
compiler guarantees and is intentionally excluded from top-level `tinybh` exports and verified execution modes.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import update_wrapper
import inspect
from math import prod
from typing import Any, Callable, Iterator, TYPE_CHECKING
from tinygrad.dtype import AddrSpace
from tinybh.asm import S0, ZERO, Reg, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg, tensix as tt
from tinybh.runtime import abi
from tinybh.runtime.card import Workers
from tinybh.runtime.grid import Grid, launch_config
from tinybh.compiler.ir import UNPACK

if TYPE_CHECKING:
  from tinybh.runtime.buffer import Buffer
  from tinybh.runtime.graph import Queue

@dataclass(frozen=True, slots=True)
class RawArg:
  """Buffer argument handle passed to `@raw_kernel(cores=...)` builders (`def fn(k, a, b, c):`)."""
  index: int
  buf: Buffer

  @property
  def faces(self) -> int: return int(prod(self.buf.tiles)) if self.buf.face is not None else 1
  def __getattr__(self, name: str) -> Any: return getattr(self.buf, name)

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
    if w.op is O.STALLWAIT and (int(w.stall) & S.SYNC):
      busy &= ~int(w.wait)
      if int(w.wait) & W.SFPU: prev = None
    if w.op is O.SEMPOST and busy: raise ValueError("SEMPOST before completion")
    busy |= int(w.unit) & ENGINES

def encode_cfg_words(settings: tuple[cfg.Set, ...], owner: int) -> list[tt.Tensix]:
  words: dict[tuple[cfg.Space, int], tuple[int, int]] = {}
  for f, v in settings:
    if f.space is cfg.C and f.owner not in (-1, owner): raise ValueError(f"wrong owner for {f.name}")
    mask, bits = words.get((f.space, f.word), (0, 0))
    words[(f.space, f.word)] = mask | f.mask, (bits & ~f.mask) | (v << f.shift)
  out: list[tt.Tensix] = []
  for (space, word), (mask, bits) in words.items():
    if space is cfg.T: out.append(tt.SETC16(word=word, value=bits))
    else:
      for byte, rmw in enumerate(cfg.RMW_OPS):
        if m := mask >> (byte * 8) & 255: out.append(rmw(word=word, mask=m, data=(bits >> (byte * 8)) & m))
  return out

class RawLoop:
  """Counted RV32 loop. Use `for i in s.loop(n)` or `with s.loop(n) as i` to get the index register."""
  def __init__(self, stream: Stream, n: int): self.s, self.n = stream, n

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
    s.emit(RInst("addi", self.i, self.i, imm=1))
    s.br("blt", self.i, self.lim, self.top)
    s.lbl(self.end)

  def __iter__(self) -> Iterator[Reg]:
    with self as i: yield i

class Stream(RV32Builder):
  """Per-RISC raw RV32 + 1:1 Tensix assembler stream."""
  def __init__(self, role: int, *, audit: bool = True, parent: RawStreams | None = None):
    super().__init__()
    self.role, self._parent, self.audit, self.ctrl_end, self.dma_dirty = role, parent, ([] if audit else None), 0, False

  def lbl(self, name: str) -> None: self.emit(RInst("label", label=name))
  def fence(self) -> None: self.emit(RInst("fence"))
  def j(self, target: str) -> None: self.emit(RInst("j", label=target))
  def br(self, op: str, a: Reg, b: Reg, target: str) -> None: self.emit(RInst(op, rs1=a, rs2=b, label=target))
  def loop(self, n: int) -> RawLoop: return RawLoop(self, n)

  def finish_tensix(self, off: int = 4) -> None:
    """Drain the Tensix units on this TRISC and synchronize with the PC buffer."""
    self.word(tt.STALLWAIT(stall=S.THREAD, wait=ENGINES))
    pc = self.li(cfg.PC_BUF)
    self.st(pc, ZERO, off)
    self.op("andi", self.ld(pc, off), imm=0)

  def _touch_ctrl(self, addr: int, size: int = 4):
    if abi.KERNEL_CTRL <= addr < abi.KERNEL_CTRL + abi.CTRL_MAX:
      self.ctrl_end = max(self.ctrl_end, addr + size - abi.KERNEL_CTRL)

  def word(self, w: tt.Tensix) -> None:
    """Emit one Tensix instruction on this TRISC. Assembly checks the instruction sequence."""
    if self.role < UNPACK: raise ValueError("only TRISCs can issue Tensix instructions")
    if self.audit is None: validate(w)
    else: self.audit.append(w)
    self.words(tt.inline(int(w)))

  def _transfer(self, ptr, offset, local, size: int, *, flag: int = 0, val: Reg | int = 0, rect: Reg = ZERO, rows: int = 1, pitch: int = 0):
    if flag: self._touch_ctrl(flag, 4)
    if rows <= 1 or pitch == size: rows, pitch, size = 1, 0, size * max(rows, 1)
    self.fw.dma(ptr, offset, local, size, flag, val, rect, rows, pitch)
    self.dma_dirty = True

  def _resolve_arg(self, arg: int | RawArg, nbytes: int | None, op: str) -> tuple[int, int]:
    if isinstance(arg, RawArg):
      if arg.space is AddrSpace.LOCAL: raise ValueError(f"{op}() expects a DRAM buffer")
      return arg.index, arg.nbytes if nbytes is None else nbytes
    if nbytes is None: raise TypeError(f"{op}() requires nbytes when arg is an integer index")
    return arg, nbytes

  def _wait_addr(self, addr: int, target: Reg | int = 1):
    self._touch_ctrl(addr, 4)
    if self.role < UNPACK: self.fw.wait(addr, target)
    else:
      top, tgt = self.label(), self.li(target) if isinstance(target, int) else target
      self.lbl(top); self.fence()
      self.br("blt", self.ld(ZERO, addr), tgt, top)
      self.fence()

  def assemble(self) -> tuple[bytes, list[RInst]]:
    if self.audit is not None: check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)

class BriscStream(Stream):
  def read(self, arg: int | RawArg, to: int, nbytes: int | None = None, *, off: int = 0, post_addr: int = 0, post_val: int = 0) -> None:
    """Copy from DRAM at `arg + off` to L1 at `to`. A `RawArg` supplies the default byte count."""
    idx, sz = self._resolve_arg(arg, nbytes, "read")
    self._transfer(self.op("addi", S0, imm=8 * idx), off, to, sz, flag=post_addr, val=post_val)

class NcriscStream(Stream):
  def write(self, src: int, arg: int | RawArg, nbytes: int | None = None, *, off: int = 0, post_addr: int = 0, post_val: int = 0) -> None:
    """Copy from L1 at `src` to DRAM at `arg + off`. A `RawArg` supplies the default byte count."""
    idx, sz = self._resolve_arg(arg, nbytes, "write")
    self._transfer(self.op("addi", S0, imm=8 * idx), off, src, sz, flag=post_addr, val=post_val)

class TriscStream(Stream):
  def cfg(self, *settings: cfg.Set) -> None:
    """Emit configuration writes directly. The caller supplies any required stalls."""
    for w in encode_cfg_words(settings, self.role - 2): self.word(w)
  def __getattr__(self, name: str) -> Any:
    if name.isupper() and callable(fn := getattr(tt, name, None)):
      return lambda *args, **kw: self.word(fn(*args, **kw))
    raise AttributeError(name)

class RawStreams:
  """5-RISC raw assembler context passed to `@raw_kernel(cores=...)`."""
  def __init__(self):
    self.brisc, self.ncrisc = BriscStream(0, parent=self), NcriscStream(1, parent=self)
    self.trisc0, self.trisc1, self.trisc2 = (TriscStream(i, parent=self) for i in (2, 3, 4))
    self._l1_ptr, self._nflags = abi.DATA_BASE, 0

  def alloc_l1(self, nbytes: int | RawArg, *, align: int = 16) -> int:
    """Reserve aligned scratch space on each worker and return its local L1 address."""
    if isinstance(nbytes, RawArg): nbytes = nbytes.nbytes
    if nbytes <= 0 or align <= 0 or (align & (align - 1)): raise ValueError("invalid L1 allocation")
    addr = (self._l1_ptr + align - 1) & ~(align - 1)
    self._l1_ptr = addr + nbytes
    return addr

  def sync(self, src: Stream, dst: Stream, value: int = 1) -> None:
    """Drain `src`, signal a fresh L1 counter, and make `dst` wait for that signal."""
    if src._parent is not self or dst._parent is not self or src is dst:
      raise ValueError("sync expects two distinct streams from this kernel")
    addr = abi.KERNEL_CTRL + 4 * self._nflags
    self._nflags += 1
    src._touch_ctrl(addr, 4)
    if src.role >= UNPACK: src.finish_tensix()
    else: src.fw.drain()
    src.st(ZERO, src.li(value), addr)
    src.fence()
    dst._wait_addr(addr, value)

  def compile(self, *, cores: int | Workers, name: str = "", grid: Grid | None = None, _runtime: bool = False) -> abi.Program:
    """Assemble all five RISC streams into a launchable program."""
    from tinybh.helpers import DEBUG, VIZ
    grid, n = launch_config(grid, cores)
    streams = (self.brisc, self.ncrisc, self.trisc0, self.trisc1, self.trisc2)
    ctrl = max(s.ctrl_end for s in streams)
    if not 1 <= n <= 140 or not 0 <= ctrl <= abi.CTRL_MAX: raise ValueError("invalid cores or control size")
    scratch = ((self._l1_ptr + 15) & ~15,) * n if self._l1_ptr > abi.DATA_BASE else ()
    assembled = [s.assemble() for s in streams]
    prog = abi.Program.pack(tuple(b for b, _ in assembled), active=n, name=name, ctrl=ctrl, scratch=scratch)
    if VIZ:
      from tinybh.tools.viz import record_raw_program
      record_raw_program(prog, grid=grid, assembly=tuple(a for _, a in assembled))
    if DEBUG:
      from tinybh.helpers import colored
      lvl, lbl = int(DEBUG.value), f"{prog.name or 'raw'}_{prog.cores}"
      if lvl >= 3:
        from tinybh.tools.disasm import format_disasm
        print(colored(lbl, "WHITE"))
        print(format_disasm(prog.image, color=True, fold_cfg=lvl < 4))
      elif not _runtime: print(colored(lbl, "WHITE"))
    return prog

class RawKernel:
  """Low-level 5-RISC escape hatch: `def fn(k: RawStreams, *args: RawArg)`."""
  def __init__(self, fn: Callable[..., Any], *, cores: int | Workers, name: str | None = None, **options: Any):
    if cores is None: raise TypeError("raw_kernel requires explicit cores=... (e.g. @raw_kernel(cores=1))")
    update_wrapper(self, fn)
    self.fn, self.cores, self.name, self.options = fn, cores, fn.__name__ if name is None else name, options
    params = list(inspect.signature(fn).parameters.values())[1:]
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
      if bad := options.keys() - {p.name for p in params if p.kind is not inspect.Parameter.POSITIONAL_ONLY}:
        raise TypeError(f"@raw_kernel({self.name}): unexpected option(s) {', '.join(sorted(bad))}")
    self._takes_args = any(
      p.kind is inspect.Parameter.VAR_POSITIONAL
      or (p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and p.default is inspect.Parameter.empty)
      for p in params
    )

  def compile(self, *args: Any, grid: Grid | None = None, cores: int | Workers | None = None, _runtime: bool = False, **kwargs: Any) -> abi.Program:
    """Run the builder with each buffer wrapped as a `RawArg`, then assemble the five streams."""
    from tinybh.runtime.buffer import Buffer
    s = RawStreams()
    self.fn(s, *(RawArg(i, a) if isinstance(a, Buffer) else a for i, a in enumerate(args)), **(self.options | kwargs))
    grid, n = launch_config(grid, self.cores if cores is None else cores)
    return s.compile(cores=n, name=self.name, grid=grid, _runtime=_runtime)

  def enqueue(self, q: Queue, /, *args: Any, timed: bool = False) -> None:
    """Compile and enqueue the kernel with live buffers and scalar arguments."""
    from tinybh.runtime.buffer import Buffer
    from tinybh.runtime.cluster import get_card
    card = next((a.card for a in args if isinstance(a, Buffer) and a.mem is not None), None) or get_card()
    prog = self.compile(*(args if self._takes_args else ()), grid=card.grid, _runtime=True)
    kernargs = [a.mem if isinstance(a, Buffer) else a for a in args]
    if any(a is None for a in kernargs): raise ValueError("raw kernel launch expects live Buffer allocations, not offline descriptors")
    q.exec(card, prog, kernargs, timed=timed)

  def __call__(self, *args: Any) -> None:
    """Record the launch during queue capture or run it immediately and wait for completion."""
    from tinybh.runtime.graph import Queue, _capture
    if (q := _capture.get()) is not None: return self.enqueue(q, *args)
    q = Queue()
    self.enqueue(q, *args)
    q.compile().run(wait=True)

def raw_kernel(fn: Callable[..., Any] | None = None, *, cores: int | Workers | None = None, name: str | None = None, **options: Any) -> Any:
  """Decorator for low-level 5-RISC assembly kernels (`@raw_kernel(cores=1)`)."""
  if cores is None: raise TypeError("raw_kernel requires explicit cores=... (e.g. @raw_kernel(cores=1))")
  return (lambda f: RawKernel(f, cores=cores, name=name, **options)) if fn is None else RawKernel(fn, cores=cores, name=name, **options)

__all__ = ["BriscStream", "NcriscStream", "RawArg", "RawKernel", "RawLoop", "RawStreams", "Stream", "TriscStream", "raw_kernel"]
