"""Quarantined low-level 5-RISC assembly escape hatch (`raw_kernel`, `RawKernel`, `RawStreams`, `Stream`).

Everything here (and below it: `tinybh.asm`, `tinybh.autogen`, `tinybh.runtime.abi`) bypasses the safe `@bh.kernel`
compiler guarantees and is intentionally excluded from top-level `tinybh` exports and verified execution modes.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import update_wrapper
import inspect
from math import prod
from typing import Any, Callable, Iterator, TYPE_CHECKING, overload
from tinygrad.dtype import AddrSpace, DType
from tinybh.asm import S0, ZERO, Reg, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg, tensix as tt
from tinybh.runtime import abi
from tinybh.runtime.card import Workers
from tinybh.runtime.grid import Grid, launch_config
from tinybh.compiler.ir import BRISC, NCRISC, PACK, UNPACK

if TYPE_CHECKING:
  from tinybh.autogen.tensix import Adc, Broadcast, LReg, LoadImm, Release, SemWait, SfpuFormat, Stall, Wait
  from tinybh.runtime.buffer import Buffer, Layout
  from tinybh.runtime.graph import Queue

@dataclass(frozen=True, slots=True)
class RawArg:
  """Buffer argument handle passed to `@raw_kernel(cores=...)` builders (`def fn(k, a, b, c):`)."""
  index: int
  buf: Buffer

  @property
  def shape(self) -> tuple[int, ...]: return self.buf.shape
  @property
  def dtype(self) -> DType: return self.buf.dtype
  @property
  def nbytes(self) -> int: return self.buf.nbytes
  @property
  def numel(self) -> int: return self.buf.numel
  @property
  def face(self) -> tuple[int, int] | None: return self.buf.face
  @property
  def faces(self) -> int: return int(prod(self.buf.tiles)) if self.buf.face is not None else 1
  @property
  def layout(self) -> Layout: return self.buf.layout
  @property
  def space(self) -> AddrSpace: return self.buf.space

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
    s.emit(RInst("addi", self.i, self.i, imm=1))
    s.br("blt", self.i, self.lim, self.top)
    s.lbl(self.end)

  def __iter__(self) -> Iterator[Reg]:
    with self as i: yield i

class Stream(RV32Builder):
  """Per-RISC raw RV32 + 1:1 Tensix assembler stream (`.brisc`, `.ncrisc`, `.trisc0`, `.trisc1`, `.trisc2` on `RawStreams`)."""
  def __init__(self, role: int, *, audit: bool = True, parent: RawStreams | None = None):
    super().__init__()
    self.role, self._parent = role, parent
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

  def finish_tensix(self, off: int = 4) -> None:
    """Drain all in-flight Tensix units on this TRISC and synchronize with the PC buffer."""
    self.word(tt.STALLWAIT(stall=S.THREAD, wait=ENGINES))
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
      self.lbl(top)
      self.fence()
      self.br("blt", self.ld(ZERO, addr), tgt, top)
      self.fence()

  def loop(self, n: int) -> RawLoop:
    """Return a counted RV32 loop (`for i in s.loop(n):`) yielding the loop index register `i`."""
    return RawLoop(self, n)

  def assemble(self) -> tuple[bytes, list[RInst]]:
    """Audit emitted Tensix instructions and assemble this stream into RV32 machine code + disassembly."""
    if self.audit is not None: check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)

class BriscStream(Stream):
  """BRISC (NoC read + RV32) stream on `RawStreams`."""
  def read(self, arg: int | RawArg, to: int, nbytes: int | None = None, *, off: int = 0, post_addr: int = 0, post_val: int = 0) -> None:
    """DMA `nbytes` (defaults to `arg.nbytes` for a `RawArg`) from DRAM kernel argument `arg` (+ `off`) into L1 address `to`."""
    idx, sz = self._resolve_arg(arg, nbytes, "read")
    self._transfer(self.op("addi", S0, imm=8 * idx), off, to, sz, flag=post_addr, val=post_val)

class NcriscStream(Stream):
  """NCRISC (NoC write + RV32) stream on `RawStreams`."""
  def write(self, src: int, arg: int | RawArg, nbytes: int | None = None, *, off: int = 0, post_addr: int = 0, post_val: int = 0) -> None:
    """DMA `nbytes` (defaults to `arg.nbytes` for a `RawArg`) from L1 address `src` out to DRAM kernel argument `arg` (+ `off`)."""
    idx, sz = self._resolve_arg(arg, nbytes, "write")
    self._transfer(self.op("addi", S0, imm=8 * idx), off, src, sz, flag=post_addr, val=post_val)

class TriscStream(Stream):
  """TRISC0/1/2 (1:1 Tensix + RV32) stream on `RawStreams`."""
  def cfg(self, *settings: cfg.Set) -> None:
    """Encode named `cfg.*` fields directly into `SETC16` / `RMWCIB0..3` words (stateless; no dedupe or auto-stalls)."""
    words: dict[tuple[cfg.Space, int], tuple[int, int]] = {}
    for f, v in settings:
      if f.space is cfg.C and f.owner not in (-1, self.role - 2): raise ValueError(f"wrong owner for {f.name}")
      key = f.space, f.word
      mask, bits = words.get(key, (0, 0))
      words[key] = mask | f.mask, (bits & ~f.mask) | (v << f.shift)
    for (space, word), (mask, bits) in words.items():
      if space is cfg.T: self.word(tt.SETC16(word=word, value=bits))
      else:
        for byte, rmw in enumerate(cfg.RMW_OPS):
          if m := mask >> (byte * 8) & 255: self.word(rmw(word=word, mask=m, data=(bits >> (byte * 8)) & m))

  if TYPE_CHECKING:
    def NOP(self) -> None:
      "Do nothing and delay the issuing thread's next Tensix instruction by 1 cycle (not an SFPU nop)."
    def TRNSPSRCB(self) -> None:
      'Transpose the 16x16 matrix in `SrcB` rows 16..31 in-place on the Matrix Unit.'
    def SFPNOP(self) -> None:
      'Occupy the SFPU Load sub-unit for 1 cycle; covers 2-cycle MAD scoreboard blind spots and post-`SFPCONFIG` hazards.'
    def MOP(self, template: int=0, loop_count: int=0, mask_lo: int=0) -> None:
      'Expand a pre-programmed Macro-Op sequence (`template` 0=mask-driven, 1=nested loop via `MOP_CFG` MMIO; `loop_count` <= 127).'
    def MOP_CFG(self, mask_hi: int=0) -> None:
      'Provide the upper 16 bits (`mask_hi`) of the 32-bit mask for the following template-0 `MOP` instruction.'
    def REPLAY(self, start: int=0, length: int=0, execute: int=0, record: int=0) -> None:
      'Record (`record=1`, optionally also executing if `execute=1`) or play back (`record=0`) `length` instructions at slot `start` (0..31).'
    def STALLWAIT(self, stall: Stall | int=0, wait: Wait | int=0) -> None:
      'Block pipelines in `stall` (`Stall` mask) until all conditions in `wait` (`Wait` mask) clear (`SRCB_CLR` and `XMOV` unsupported on Blackhole).'
    def SEMINIT(self, max: int=0, init: int=0, sems: int=0) -> None:
      'Set value=`init` and max=`max` on every semaphore selected in bitmask `sems` (bit `i` = semaphore `i`, 0..7).'
    def SEMWAIT(self, stall: Stall | int=0, sems: int=0, cond: SemWait | int=0) -> None:
      'Block pipelines in `stall` (`Stall` mask) while any semaphore in bitmask `sems` meets `cond` (`STALL_ON_ZERO` or `STALL_ON_MAX`).'
    def SEMPOST(self, sems: int=0) -> None:
      'Increment the counter of every semaphore selected in bitmask `sems` (bit `i` = semaphore `i`).'
    def SEMGET(self, sems: int=0) -> None:
      'Decrement the counter of every semaphore selected in bitmask `sems` (bit `i` = semaphore `i`).'
    def SETC16(self, word: int=0, value: int=0) -> None:
      'Write 16-bit `value` to per-thread `ThreadConfig[word]` (word 0 is UB with Auto TTSync; word 1 `dst_offset` must be in `[0, 1024)`).'
    def WRCFG(self, gpr: int=0, wide: int=0, word: int=0) -> None:
      'Copy 32 bits (`wide=0`) or 128 bits (`wide=1`, 4 aligned GPRs) from Tensix `GPR[gpr]` to shared `Config[word]`.'
    def RDCFG(self, gpr: int=0, word: int=0) -> None:
      'Read 32-bit shared `Config[word]` into Tensix `GPR[gpr]`.'
    def CFGSHIFTMASK(self, keep_old: int=0, operation: int=0, mask_width: int=0, rotate: int=0, scratch: int=0, word: int=0) -> None:
      'Mutate shared `Config[word]` by rotating/masking `SCRATCH_SEC[scratch]` (`keep_old=1` preserves unmasked bits).'
    def RMWCIB0(self, mask: int=0, data: int=0, word: int=0) -> None:
      'Read-modify-write byte 0 (bits 7:0) of shared `Config[word]`: updates bits where `mask` is 1 with `data`.'
    def RMWCIB1(self, mask: int=0, data: int=0, word: int=0) -> None:
      'Read-modify-write byte 1 (bits 15:8) of shared `Config[word]`: updates bits where `mask` is 1 with `data`.'
    def RMWCIB2(self, mask: int=0, data: int=0, word: int=0) -> None:
      'Read-modify-write byte 2 (bits 23:16) of shared `Config[word]`: updates bits where `mask` is 1 with `data`.'
    def RMWCIB3(self, mask: int=0, data: int=0, word: int=0) -> None:
      'Read-modify-write byte 3 (bits 31:24) of shared `Config[word]`: updates bits where `mask` is 1 with `data`.'
    def SETDMAREG(self, imm: int=0, signals_mode: int=0, half_reg: int=0) -> None:
      'Write 16-bit `imm` to 16-bit half-GPR `half_reg` (`signals_mode=0`), or read packer state/config into GPRs (`signals_mode=1`).'
    def ADDDMAREG(self, b_is_imm: int=0, dest: int=0, b: int=0, a: int=0) -> None:
      'Scalar Unit 32-bit add: `GPR[dest] = GPR[a] + (b if b_is_imm else GPR[b])`.'
    def SUBDMAREG(self, b_is_imm: int=0, dest: int=0, b: int=0, a: int=0) -> None:
      'Scalar Unit 32-bit subtract: `GPR[dest] = GPR[a] - (b if b_is_imm else GPR[b])`.'
    def MULDMAREG(self, b_is_imm: int=0, dest: int=0, b: int=0, a: int=0) -> None:
      'Scalar Unit unsigned 16x16->32-bit multiply: `GPR[dest] = (GPR[a] & 0xFFFF) * (b if b_is_imm else GPR[b] & 0xFFFF)`.'
    def SHIFTDMAREG(self, b_is_imm: int=0, right: int=0, dest: int=0, b: int=0, a: int=0) -> None:
      'Scalar Unit logical shift of `GPR[a]` left (`right=0`) or right (`right=1`) by 5-bit `b` (`b_is_imm=1`) or `GPR[b]` into `GPR[dest]`.'
    def LOADIND(self, size: int=0, offset_reg: int=0, inc: int=0, data_reg: int=0, addr_reg: int=0) -> None:
      'Read 8..128 bits (`size`) from L1 at `GPR[addr_reg] + half_GPR[offset_reg]` into `GPR[data_reg]` with optional offset increment `inc`.'
    def STOREIND(self, mmio: int=0, size: int=0, reg_size: int=0, offset_reg: int=0, inc: int=0, data_reg: int=0, addr_reg: int=0) -> None:
      'Write `GPR[data_reg]` to L1, MMIO, or SrcA/SrcB (mode selected by `mmio`/`size`/`reg_size`; discouraged on Blackhole).'
    def LOADREG(self, reg: int=0, addr: int=0) -> None:
      'Read 32 bits from MMIO `0xFFB00000 + (addr << 2)` into Tensix `GPR[reg]`.'
    def STOREREG(self, reg: int=0, addr: int=0) -> None:
      'Write 32 bits from Tensix `GPR[reg]` to MMIO `0xFFB00000 + (addr << 2)` (NoC overlay stream registers on Blackhole).'
    def SETADC(self, counters: Adc | int=0, channel: int=0, dim: int=0, value: int=0) -> None:
      'Set one ADC counter (and `_Cr`) to `value` on engines in `counters` (`Adc`), `channel` (0=src/L1, 1=dst), `dim` (0=X, 1=Y, 2=Z, 3=W).'
    def SETADCXX(self, counters: Adc | int=0, x_end: int=0, x_start: int=0) -> None:
      'Set channel-0 X (`x_start`) and channel-1 X (`x_end`) ADC counters on engines in `counters` (`Adc` mask).'
    def INCADCXY(self, counters: Adc | int=0, ch1_y: int=0, ch1_x: int=0, ch0_y: int=0, ch0_x: int=0) -> None:
      'Increment X and Y ADC counters on channels 0 and 1 for engines in `counters` (`Adc` mask).'
    def INCADCZW(self, counters: Adc | int=0, ch1_w: int=0, ch1_z: int=0, ch0_w: int=0, ch0_z: int=0) -> None:
      'Increment Z and W ADC counters on channels 0 and 1 for engines in `counters` (`Adc` mask).'
    def SETADCXY(self, counters: Adc | int=0, ch1_y: int=0, ch1_x: int=0, ch0_y: int=0, ch0_x: int=0, mask: int=0) -> None:
      'Set selected X/Y ADC counters (and `_Cr`) on `counters` (`Adc`); `mask` bits: 0=`ch0_x`, 1=`ch0_y`, 2=`ch1_x`, 3=`ch1_y`.'
    def ADDRCRXY(self, counters: Adc | int=0, ch1_y: int=0, ch1_x: int=0, ch0_y: int=0, ch0_x: int=0, mask: int=0) -> None:
      'Advance X/Y `_Cr` carriage-return counters by deltas and copy to current counters on `counters`; `mask` bits: 0=`ch0_x`, 1=`ch0_y`, 2=`ch1_x`, 3=`ch1_y`.'
    def SETADCZW(self, counters: Adc | int=0, ch1_w: int=0, ch1_z: int=0, ch0_w: int=0, ch0_z: int=0, mask: int=0) -> None:
      'Set selected Z/W ADC counters (and `_Cr`) on `counters` (`Adc`); `mask` bits: 0=`ch0_z`, 1=`ch0_w`, 2=`ch1_z`, 3=`ch1_w`.'
    def ADDRCRZW(self, counters: Adc | int=0, ch1_w: int=0, ch1_z: int=0, ch0_w: int=0, ch0_z: int=0, mask: int=0) -> None:
      'Advance Z/W `_Cr` carriage-return counters by deltas and copy to current counters on `counters`; `mask` bits: 0=`ch0_z`, 1=`ch0_w`, 2=`ch1_z`, 3=`ch1_w`.'
    def UNPACR(self, unpacker: int=0, steps: int=0, ctx_inc: int=0, ctx: int=0, adc_ctx: int=0, per_ctx: int=0, set_dvalid: int=0, srcb_bcast: int=0, zero: int=0, auto_ctx: int=0, row_search: int=0, cache_flush: int=0, last: int=0) -> None:
      'Unpack datums from L1 to `SrcA` (`unpacker=0`), `SrcB` (`unpacker=1`), or `Dst`; `set_dvalid=1` hands the bank to FPU (Blackhole: `unpacker=1` requires `ctx < 2`).'
    def UNPACR_NOP(self, unpacker: int=0, stream: int=0, msg_clear: int=0, set_dvalid: int=0, clear_fmt: int=0, stall_own_bank: int=0, bank_clear: int=0, fill_neg_inf: int=0, mode: int=0) -> None:
      'Sequenced unpacker control op (`mode=1` on Blackhole): set DValid (`set_dvalid`), zero own bank, or clear stream messages without unpacking L1.'
    def PACR(self, ctx: int=0, row_pad: int=0, strided: int=0, addr_mod: int=0, adc_ctx: int=0, zero: int=0, rows: int=0, override_thread: int=0, concat: int=0, ctx_ctrl: int=0, flush: int=0, last: int=0) -> None:
      'Pack rows from `Dst` to L1 via pack context `ctx` (0..3); `rows` is a 4-bit row mask (`0` = all 4 rows, bits 0..3 select +0..+3); never set `flush=1` on Blackhole.'
    def XMOV(self, block: int=0, last: int=0) -> None:
      'Trigger an asynchronous Mover bulk copy in 16-byte units between L1 and L1/Config/IRAM.'
    def MVMUL(self, release: Release | int=0, single_row: int=0, addr_mod: int=0, dst: int=0) -> None:
      'Matrix multiply-accumulate `Dst += SrcB[8x16] @ SrcA[16x16]` (`single_row` broadcasts one SrcB row); `release` clears SrcA/SrcB DValid.'
    def GAPOOL(self, release: Release | int=0, mode: int=0, addr_mod: int=0, index: int=0, dst: int=0) -> None:
      'Matrix multiply-accumulate `Dst += SrcB @ SrcA` (like `MVMUL` without SrcB row broadcast); `release` clears SrcA/SrcB DValid.'
    def GMPOOL(self, release: Release | int=0, mode: int=0, addr_mod: int=0, index: int=0, dst: int=0) -> None:
      'Column-wise max reduction over a 16x16 `SrcA` block merged into a 1x16 `Dst` row (Blackhole ignores `index`/ArgMax); `release` clears SrcA/SrcB DValid.'
    def ELWADD(self, release: Release | int=0, accumulate: int=0, broadcast: Broadcast | int=0, addr_mod: int=0, dst: int=0) -> None:
      'Element-wise `Dst = SrcA + SrcB` (`accumulate=1` for `Dst +=`) on an 8x16 block with optional `SrcB` `broadcast`; `release` clears SrcA/SrcB DValid.'
    def ELWSUB(self, release: Release | int=0, accumulate: int=0, broadcast: Broadcast | int=0, addr_mod: int=0, dst: int=0) -> None:
      'Element-wise `Dst = SrcA - SrcB` (`accumulate=1` for `Dst +=`) on an 8x16 block with optional `SrcB` `broadcast`; `release` clears SrcA/SrcB DValid.'
    def ELWMUL(self, release: Release | int=0, accumulate: int=0, broadcast: Broadcast | int=0, addr_mod: int=0, dst: int=0) -> None:
      'Element-wise `Dst += SrcA * SrcB` on an 8x16 block with optional `SrcB` `broadcast`; `release` clears SrcA/SrcB DValid.'
    def MOVA2D(self, lo16: int=0, src: int=0, addr_mod: int=0, rows: int=0, dst: int=0) -> None:
      'Move 1 row (`rows=0`) or 8 aligned rows (`rows=2`) from `SrcA[src]` to `Dst[dst]` (`lo16=1` targets low 16 bits of 32-bit Dst).'
    def MOVD2A(self, lo16: int=0, src: int=0, addr_mod: int=0, rows: int=0, dst: int=0) -> None:
      'Move 1 row (`rows=0`) or 4 aligned rows (`rows=2`) from `Dst[dst]` to `SrcA[src]` (`lo16=1` reads low 16 bits of 32-bit Dst).'
    def MOVD2B(self, lo16: int=0, src: int=0, addr_mod: int=0, rows: int=0, dst: int=0) -> None:
      'Move 1 row (`rows=0`) or 4 aligned rows (`rows=2`) from `Dst[dst]` to `SrcB[src]` (`lo16=1` reads low 16 bits of 32-bit Dst).'
    def MOVB2D(self, lo16: int=0, src: int=0, addr_mod: int=0, mode: int=0, dst: int=0) -> None:
      'Move `SrcB[src]` to `Dst[dst]`; `mode` bits: 0=broadcast col 0, 1=broadcast 1 row to 8, 2=move 4 rows (`lo16=1` targets low 16 bits of 32-bit Dst).'
    def MOVB2A(self, srca: int=0, addr_mod: int=0, rows: int=0, srcb: int=0) -> None:
      'Move 1 row (`rows=0`) or 4 aligned rows (`rows=2`) from `SrcB[srcb]` to `SrcA[srca]`.'
    def ZEROACC(self, mode: int=0, fp32: int=0, set_defined: int=0, addr_mod: int=0, where: int=0) -> None:
      'Mark `Dst` rows undefined (or defined if `set_defined=1`): `mode` 0=1 row, 1=16-row face `where`, 2=half (`where&1`), 3=all Dst (`fp32=1` for 32-bit Dst).'
    def ZEROSRC(self, neg_inf: int=0, math_bank: int=0, both_banks: int=0, srcs: int=0) -> None:
      "Zero `SrcA` (`srcs` bit 0) and/or `SrcB` (`srcs` bit 1) for the FPU's current bank (`math_bank=1`) or both banks (`both_banks=1`)."
    def CLEARDVALID(self, release: Release | int=0, reset: int=0) -> None:
      "Clear DValid and flip the FPU's `SrcA`/`SrcB` banks in `release` (`Release`) back to the unpackers (leave `reset=0`)."
    def SETRWC(self, release: Release | int=0, cr: int=0, dst: int=0, srcb: int=0, srca: int=0, mask: int=0) -> None:
      'Set FPU RWC counters and optionally release `release` banks; `mask` bits: 0=SrcA, 1=SrcB, 2=Dst, 3=Fidelity, 4=Sp; `cr` bits select `_Cr` updates.'
    def INCRWC(self, cr: int=0, dst: int=0, srcb: int=0, srca: int=0) -> None:
      'Increment FPU RWC `SrcA`, `SrcB`, and `Dst` counters by the given offsets (`cr` selects `_Cr` carriage-return mode).'
    def SFPLOAD(self, lreg: LReg | int=0, format: SfpuFormat | int=0, addr_mod: int=0, addr: int=0) -> None:
      'Load up to 32 datums (4 rows, even or odd columns) from `Dst[addr]` into `LReg[lreg]` using conversion `format` (`SfpuFormat`).'
    def SFPSTORE(self, lreg: LReg | int=0, format: SfpuFormat | int=0, addr_mod: int=0, addr: int=0) -> None:
      'Store up to 32 datums from `LReg[lreg]` to `Dst[addr]` (4 rows, even or odd columns) using conversion `format` (`SfpuFormat`).'
    def SFPLOADMACRO(self, lreg: LReg | int=0, format: SfpuFormat | int=0, addr_mod: int=0, addr: int=0) -> None:
      'Load from `Dst[addr]` into `LReg` (index from `lreg` and `addr` LSB) and schedule up to 4 pre-configured `SFPCONFIG` macro ops.'
    def SFPLOADI(self, lreg: LReg | int=0, mode: LoadImm | int=0, imm: int=0) -> None:
      'Broadcast 16-bit `imm` into all 32 lanes of `LReg[lreg]` using `mode` (`LoadImm`: BF16, FP16, u16, i16, or upper/lower 16-bit half).'
    def SFPCONFIG(self, imm: int=0, target: int=0, mode: int=0) -> None:
      'Write SFPU config (`target` 0..7=LoadMacro, 11..14=constants `L11..L14`, 15=LaneConfig; `mode&1` selects `imm` vs `L0`; targets <=8 or 15 need `SFPNOP`).'
    def SFPMAD(self, src_a: LReg | int=0, src_b: LReg | int=0, src_c: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise FP32 `LReg[dest] = ±(LReg[src_a] * LReg[src_b]) ± LReg[src_c]` (2-cycle MAD); `mode` bits: 0=neg A, 1=neg C, 2=indirect A, 3=indirect D.'
    def SFPADD(self, src_a: LReg | int=0, src_b: LReg | int=0, src_c: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise FP32 add via MAD unit (use `src_a=LReg.ONE` for `LReg[dest] = ±LReg[src_b] ± LReg[src_c]`); `mode` bits match `SFPMAD`.'
    def SFPMUL(self, src_a: LReg | int=0, src_b: LReg | int=0, src_c: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise FP32 multiply via MAD unit (use `src_c=LReg.ZERO` for `LReg[dest] = ±(LReg[src_a] * LReg[src_b])`); `mode` bits match `SFPMAD`.'
    def SFPMUL24(self, src_a: LReg | int=0, src_b: LReg | int=0, src_c: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 23x23-bit integer multiply of low 23 bits of `src_a` and `src_b` into `dest` (`mode`: bit 0=upper 23 bits, bit 2=indirect A, bit 3=indirect D).'
    def SFPADDI(self, imm: int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise FP32 `LReg[dest] = BF16ToFP32(imm) ± LReg[dest]` on the 2-cycle MAD sub-unit.'
    def SFPMULI(self, imm: int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise FP32 `LReg[dest] = ±LReg[dest] * BF16ToFP32(imm) + 0` on the 2-cycle MAD sub-unit.'
    def SFPLUT(self, lreg: LReg | int=0, mode: int=0, addr: int=0) -> None:
      'Piecewise-linear FP32 LUT `L3 = slope * |L3| + offset` from packed 8-bit coefficients in `L0..L2`/`L4..L6` (`mode`: bit 2=retain sign, bit 3=indirect VD).'
    def SFPLUTFP32(self, dest: int=0, mode: int=0) -> None:
      'Piecewise-linear FP32 LUT `LReg[dest] = a * |L3| + c` from tables in `L0..L2` (slopes) and `L4..L6` (offsets); `mode` selects 3/6-entry format and sign retain.'
    def SFPCAST(self, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 32-bit cast from `LReg[src]` to `LReg[dest]`; Blackhole `mode`: 0=SM32->FP32 RNE, 1=SM32->FP32 stoch, 2=i32 abs, 3=i32 <-> SM32.'
    def SFP_STOCH_RND(self, rounding: int=0, imm: int=0, src_b: LReg | int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise narrow/round `LReg[src]` into `LReg[dest]`; `rounding`: 0=RNE, 1=stoch, 2=RTZ; `mode`: 0=FP16A, 1=FP16B, 2/3=u8/i8, 4/5=i32->u8/i8, 6/7=u16/i16.'
    def SFPARECIP(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise approximate FP32 reciprocal (`mode=0`: `1/src`, `mode=1`: conditional recip using `VB=imm&15`) or exponential (`mode=2`: `exp(src)`).'
    def SFPMOV(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Copy `LReg[src]` to `LReg[dest]`; `mode`: 0=move, 1=negate FP32 sign, 2=all lanes enabled (ignore CC), 8=read special register.'
    def SFPABS(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      "Lanewise absolute value of `LReg[src]` into `LReg[dest]`: `mode=0` for two's-complement int32, `mode=1` for FP32."
    def SFPAND(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 32-bit bitwise AND: `LReg[dest] = LReg[vb] & LReg[src]`, where `vb = imm & 15` if `mode & 1` (Blackhole 3-op) else `dest`.'
    def SFPOR(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 32-bit bitwise OR: `LReg[dest] = LReg[vb] | LReg[src]`, where `vb = imm & 15` if `mode & 1` (Blackhole 3-op) else `dest`.'
    def SFPXOR(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 32-bit bitwise XOR: `LReg[dest] = LReg[dest] ^ LReg[src]`.'
    def SFPNOT(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 32-bit bitwise NOT: `LReg[dest] = ~LReg[src]`.'
    def SFPLZ(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise count leading zeros of `LReg[src]` into `LReg[dest]`; `mode` bits: 1=set CC if !=0, 2=mask sign bit, 3=complement CC.'
    def SFPSHFT(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 32-bit shift (+left, -right); `mode` bits: 0=signed 12-bit `imm` (else `LReg[src]`), 1=arithmetic right shift, 2=shift `src` instead of `dest`.'
    def SFPSHFT2(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Cross-lane shuffle or bitwise shift on the Round sub-unit; `mode`: 0=COPY4, 1=CHAINED_COPY4, 2=SHFLROR1+COPY4, 3=SHFLROR1, 4=SHFLSHR1, 5=SHFT_LREG (`VB=imm&15`).'
    def SFPIADD(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise 32-bit integer add/sub + optional CC; `mode` bits 1:0: 0=`dest+src`, 1=`src+sext12(imm)`, 2=`src-dest`; bits 3:2: 0=CC(<0), 4=no CC, 8=CC(>=0).'
    def SFPEXEXP(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Extract FP32 exponent from `LReg[src]` into `LReg[dest]`; `mode` bits: 0=raw 0..255 (else debiased -127..128), 1=set CC from sign, 3=complement CC.'
    def SFPEXMAN(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Extract 23-bit FP32 mantissa from `LReg[src]` into `LReg[dest]`; `mode=0` sets implicit bit 23 (`1`), `mode=1` zero-pads top 9 bits.'
    def SFPDIVP2(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Adjust FP32 exponent of `LReg[src]` into `LReg[dest]`: `mode=0` sets exponent to `imm`, `mode=1` adds signed `imm` (scales by `2^imm`).'
    def SFPSETEXP(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Replace FP32 exponent of `LReg[src]` into `LReg[dest]` from `imm` (`mode & 1`) or `LReg[dest]` (`mode & 2` reads bits 30:23 instead of 7:0).'
    def SFPSETMAN(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Replace FP32 mantissa of `LReg[src]` into `LReg[dest]` from 12-bit `imm` (`mode & 1`) or `LReg[dest]` (`mode=0`).'
    def SFPSETSGN(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Replace FP32 sign bit of `LReg[src]` into `LReg[dest]` from `imm & 1` (`mode & 1`) or sign bit of `LReg[dest]` (`mode=0`).'
    def SFPSWAP(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise swap or min/max between `LReg[dest]` and `LReg[src]`; `mode`: 0=swap, 1=dest=min/src=max, 2..8=subvector min/max, 9=dest=max/src=min.'
    def SFPTRANSP(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Transpose 4x4 lane sub-blocks across `L0..L3` and across `L4..L7` (each LReg viewed as a 4x8 lane grid).'
    def SFPENCC(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Enable/disable SFPU lane predication (`UseLaneFlagsForLaneEnable`) and set `LaneFlags`; `mode` bits: 0=EC, 1=EI (`imm` bit 0), 3=RI (`imm` bit 1).'
    def SFPSETCC(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Set per-lane `LaneFlags` by comparing `LReg[src]` to zero; `mode`: 0=`<0`, 2=`!=0`, 4=`>=0`, 6=`==0`, bit 0=use `imm` bit 0, bit 3=clear flags.'
    def SFPGT(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise sign-magnitude int32 compare `LReg[dest] > LReg[src]`; `mode` bits: 0=set CC, 1=mutate CC stack, 2=OR with stack, 3=write 0/1 to `LReg[dest]`.'
    def SFPLE(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Lanewise sign-magnitude int32 compare `LReg[dest] <= LReg[src]`; `mode` bits: 0=set CC, 1=mutate CC stack, 2=OR with stack, 3=write 0/1 to `LReg[dest]`.'
    def SFPPUSHC(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Push current per-lane predication masks (`LaneFlags` and enable) onto the SFPU conditional execution stack.'
    def SFPPOPC(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Pop (or peek/combine depending on `mode`) per-lane predication masks from the SFPU conditional execution stack.'
    def SFPCOMPC(self, imm: int=0, src: LReg | int=0, dest: LReg | int=0, mode: int=0) -> None:
      'Invert `LaneFlags` for lanes enabled at the parent stack level (implements SIMT `else` branch).'
  if not TYPE_CHECKING:
    def __getattr__(self, name: str) -> Any:
      if name.isupper() and hasattr(tt, name) and callable(fn := getattr(tt, name)):
        return lambda *args, **kw: self.word(fn(*args, **kw))
      raise AttributeError(name)

class RawStreams:
  """5-RISC raw assembler context passed to `@raw_kernel(cores=...)`: `.brisc`, `.trisc0..2`, `.ncrisc`, `.alloc_l1()`, `.sync()`."""
  def __init__(self):
    self.brisc = BriscStream(0, parent=self)
    self.ncrisc = NcriscStream(1, parent=self)
    self.trisc0 = TriscStream(2, parent=self)
    self.trisc1 = TriscStream(3, parent=self)
    self.trisc2 = TriscStream(4, parent=self)
    self._l1_ptr = abi.DATA_BASE
    self._nflags = 0

  def alloc_l1(self, nbytes: int | RawArg, *, align: int = 16) -> int:
    """Bump-allocate `nbytes` (or `arg.nbytes` for a `RawArg`) of worker L1 scratch starting at `DATA_BASE` (0x16000)."""
    if isinstance(nbytes, RawArg): nbytes = nbytes.nbytes
    if nbytes <= 0 or align <= 0 or (align & (align - 1)): raise ValueError("invalid L1 allocation")
    addr = (self._l1_ptr + align - 1) & ~(align - 1)
    self._l1_ptr = addr + nbytes
    return addr

  def sync(self, src: Stream, dst: Stream, value: int = 1) -> None:
    """Synchronize `src -> dst` via a fresh 4-byte L1 counter in `KERNEL_CTRL`: drains `src`, writes `value`, and spins on `dst`."""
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
    """Assemble all 5 RISC streams into a launchable `Program` binary."""
    from tinybh.helpers import DEBUG, VIZ
    grid, n = launch_config(grid, cores)
    streams = (self.brisc, self.ncrisc, self.trisc0, self.trisc1, self.trisc2)
    ctrl = max(s.ctrl_end for s in streams)
    if not 1 <= n <= 140 or not 0 <= ctrl <= abi.CTRL_MAX: raise ValueError("invalid cores or control size")
    scratch = ((self._l1_ptr + 15) & ~15,) * n if self._l1_ptr > abi.DATA_BASE else ()
    b0, b1, b2, b3, b4 = (s.assemble() for s in streams)
    prog = abi.Program.pack((b0[0], b1[0], b2[0], b3[0], b4[0]), active=n, name=name, ctrl=ctrl, scratch=scratch)
    if VIZ:
      from tinybh.tools.viz import record_raw_program
      record_raw_program(prog, grid=grid, assembly=(b0[1], b1[1], b2[1], b3[1], b4[1]))
    if DEBUG:
      from tinybh.helpers import colored
      lvl = int(DEBUG.value)
      lbl = f"{prog.name or 'raw'}_{prog.cores}"
      if lvl >= 3:
        print(colored(lbl, "WHITE"))
        from tinybh.tools.disasm import format_disasm
        print(format_disasm(prog.image, color=True, fold_cfg=lvl < 4))
      elif not _runtime:
        print(colored(lbl, "WHITE"))
    return prog

class RawKernel:
  """Low-level 5-RISC escape hatch: `def fn(k: RawStreams, *args: RawArg): k.brisc / k.trisc0..2 / k.ncrisc`."""
  def __init__(self, fn: Callable[..., Any], *, cores: int | Workers, name: str | None = None, **options: Any):
    if cores is None: raise TypeError("raw_kernel requires explicit cores=... (e.g. @raw_kernel(cores=1))")
    update_wrapper(self, fn)
    self.fn, self.cores, self.name, self.options = fn, cores, fn.__name__ if name is None else name, options
    params = list(inspect.signature(fn).parameters.values())[1:]
    has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    if not has_varkw and (bad := options.keys() - {p.name for p in params if p.kind is not inspect.Parameter.POSITIONAL_ONLY}):
      raise TypeError(f"@raw_kernel({self.name}): unexpected option(s) {', '.join(sorted(bad))}")
    self._takes_args = any(
      p.kind is inspect.Parameter.VAR_POSITIONAL
      or (p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and p.default is inspect.Parameter.empty)
      for p in params
    )

  def compile(self, *args: Any, grid: Grid | None = None, cores: int | Workers | None = None, _runtime: bool = False, **kwargs: Any) -> abi.Program:
    """Run the raw builder (wrapping any `Buffer` args as `RawArg`) and assemble all 5 RISC streams into a `Program` binary."""
    from tinybh.runtime.buffer import Buffer
    s = RawStreams()
    wrapped = tuple(RawArg(i, a) if isinstance(a, Buffer) else a for i, a in enumerate(args))
    self.fn(s, *wrapped, **(self.options | kwargs))
    grid, n = launch_config(grid, self.cores if cores is None else cores)
    return s.compile(cores=n, name=self.name, grid=grid, _runtime=_runtime)

  def enqueue(self, q: Queue, /, *args: Any, timed: bool = False) -> None:
    """Compile and enqueue this raw kernel onto `q` with positional buffer/scalar kernargs."""
    from tinybh.runtime.buffer import Buffer
    from tinybh.runtime.cluster import get_card
    card = next((a.card for a in args if isinstance(a, Buffer) and a.mem is not None), None) or get_card()
    prog = self.compile(*(args if self._takes_args else ()), grid=card.grid, _runtime=True)
    kernargs = [a.mem if isinstance(a, Buffer) else a for a in args]
    if any(a is None for a in kernargs): raise ValueError("raw kernel launch expects live Buffer allocations, not offline descriptors")
    q_args: list[Any] = kernargs
    q.exec(card, prog, q_args, timed=timed)

  def __call__(self, *args: Any) -> None:
    """Execute this raw kernel eagerly (or record it into the active `@bh.jit`/`Queue.capture` queue)."""
    from tinybh.runtime.graph import Queue, _capture
    if (q := _capture.get()) is not None: return self.enqueue(q, *args)
    q = Queue()
    self.enqueue(q, *args)
    q.compile().run(wait=True)

@overload
def raw_kernel(fn: Callable[..., Any], *, cores: int | Workers, name: str | None = None, **options: Any) -> RawKernel: ...
@overload
def raw_kernel(fn: None = None, *, cores: int | Workers, name: str | None = None, **options: Any) -> Callable[[Callable[..., Any]], RawKernel]: ...
def raw_kernel(fn: Callable[..., Any] | None = None, *, cores: int | Workers | None = None, name: str | None = None, **options: Any) -> RawKernel | Callable[[Callable[..., Any]], RawKernel]:
  """Decorator for low-level 5-RISC assembly kernels (`@raw_kernel(cores=1)`)."""
  if cores is None: raise TypeError("raw_kernel requires explicit cores=... (e.g. @raw_kernel(cores=1))")
  return (lambda f: RawKernel(f, cores=cores, name=name, **options)) if fn is None else RawKernel(fn, cores=cores, name=name, **options)

__all__ = ["BriscStream", "NcriscStream", "RawArg", "RawKernel", "RawLoop", "RawStreams", "Stream", "TriscStream", "raw_kernel"]
