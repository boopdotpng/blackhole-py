# flake8: noqa: E702
from enum import Enum, IntEnum, IntFlag
from typing import Any, dataclass_transform

# ---- Bitfield DSL: one Inst subclass per encoding, fields declared as `name: type = bits[hi:lo]` ----

class BitField:
  __slots__ = ("hi", "lo", "mask", "name", "enum", "vmap", "index")
  def __init__(self, hi:int, lo:int):
    self.hi, self.lo, self.mask = hi, lo, (1 << (hi - lo + 1)) - 1
    self.name: str = ""
    self.enum: type[Enum] | None = None
    self.vmap: dict[Any, Enum] | None = None
  def __set_name__(self, owner, name:str): self.name = name
  def encode(self, v:int) -> int:
    if not 0 <= v <= self.mask: raise ValueError(f"{self.name}={v} does not fit {self.hi - self.lo + 1} bits")
    return v << self.lo
  def decode(self, w:int) -> int: return (w >> self.lo) & self.mask
  def __get__(self, obj, objtype=None):
    if obj is None: return self
    v = (obj >> self.lo) & self.mask
    if (vmap := self.vmap) is None: return v
    if (m := vmap.get(v)) is not None: return m
    if self.enum is not None:
      try: return self.enum(v)
      except ValueError: return v
    return v

class _Bits:
  def __getitem__(self, k:slice | int) -> Any: return BitField(k.start, k.stop) if isinstance(k, slice) else BitField(k, k)
bits = _Bits()

def _enum_repr(v:Enum) -> str:
  if not v.name: return str(int(v)) if isinstance(v, IntEnum) else repr(v)
  cls = type(v).__name__
  return "|".join(f"{cls}.{p}" for p in v.name.split("|")) if isinstance(v, IntFlag) else f"{cls}.{v.name}"

@dataclass_transform()
class Inst(int):
  _fields: tuple[BitField, ...] = ()
  _field_map: dict[str, BitField] = {}
  _valid_mask: int = 0
  _hidden: tuple[str, ...] = ()

  def __init_subclass__(cls):
    own = [f for f in cls.__dict__.values() if isinstance(f, BitField)]
    for f in own:
      t = cls.__annotations__.get(f.name)
      e = next((a for a in getattr(t, "__args__", (t,)) if isinstance(a, type) and issubclass(a, Enum)), None)
      f.enum = e
      f.vmap = e._value2member_map_ if e is not None else None
    cls._fields = cls._fields + tuple(own)
    cls._field_map = {f.name: f for f in cls._fields}
    for i, f in enumerate(cls._fields): f.index = i
    cls._valid_mask = sum(f.mask << f.lo for f in cls._fields)

  def __new__(cls, *args, **kwargs):
    fields = cls._fields
    if len(args) > len(fields): raise TypeError(f"{cls.__name__} takes at most {len(fields)} fields")
    word = 0
    for i, v in enumerate(args):
      f = fields[i]
      if v: word |= f.encode(int(v))
    if kwargs:
      fmap = cls._field_map
      for k, v in kwargs.items():
        if (f := fmap.get(k)) is None: raise TypeError(f"{cls.__name__}: unexpected field {k!r}")
        if f.index < len(args):
          raise TypeError(f"{cls.__name__}: repeated field {k!r}")
        if v: word |= f.encode(int(v))
    return int.__new__(cls, word)

  def __getnewargs__(self): return tuple(getattr(self, f.name) for f in self._fields)
  def replace(self, **kwargs):
    w = int(self)
    fmap = type(self)._field_map
    for k, v in kwargs.items():
      if (f := fmap.get(k)) is None: raise TypeError(f"{type(self).__name__}: unexpected field {k!r}")
      w = (w & ~(f.mask << f.lo)) | f.encode(int(v))
    return int.__new__(type(self), w)
  def fields(self) -> dict[str, Any]: return {f.name: getattr(self, f.name) for f in self._fields}
  def __repr__(self):
    args = ", ".join(f"{k}={_enum_repr(v) if isinstance(v, Enum) else v}" for k, v in self.fields().items() if v and k not in self._hidden)
    return f"{self.name}({args})"
  @property
  def name(self) -> str: return type(self).__name__

# ---- Tensix: field values ----

class _NamedEnum(IntEnum):
  def __repr__(self) -> str: return _enum_repr(self)

class _NamedFlag(IntFlag):
  def __repr__(self) -> str: return _enum_repr(self)

class Stall(_NamedFlag):
  """Bitmask of Tensix execution pipelines blocked by `STALLWAIT` or `SEMWAIT` (`THREAD` blocks all 9)."""
  TDMA, SYNC, PACK, UNPACK, XMOV, THCON, MATH, CFG, SFPU = (1 << x for x in range(9))
  THREAD = 0x1FF

class Wait(_NamedFlag):
  """Bitmask of hardware busy/bank conditions waited on by `STALLWAIT` (`SRCB_CLR` and `XMOV` are unsupported on Blackhole)."""
  THCON, UNPACK0, UNPACK1, PACK0, MATH, SRCA_CLR, SRCB_CLR, SRCA_VLD, SRCB_VLD, XMOV, TRISC_CFG, SFPU, CFGEXU = (1 << x for x in range(13))

class SemWait(_NamedEnum):
  """Semaphore wait condition for `SEMWAIT`: stall while value == 0 (`STALL_ON_ZERO`) or value >= max (`STALL_ON_MAX`)."""
  STALL_ON_ZERO, STALL_ON_MAX = 1, 2

class Adc(_NamedFlag):
  """Bitmask selecting which engine's Address Counters (`UNPACK0`, `UNPACK1`, `PACK`) are updated by ADC instructions."""
  UNPACK0, UNPACK1, PACK = 1, 2, 4

class Release(_NamedFlag):
  """Bitmask of FPU input banks (`A`=SrcA, `B`=SrcB, `AB`=both) whose DValid is cleared and flipped back to the unpackers."""
  A, B = 1, 2
  AB = 3

class LReg(_NamedEnum):
  """SFPU 32-lane vector register index (`L0..L7` general-purpose, `8..11` constants, `12..14` `SFPCONFIG` constants, `15` lane*2, `16` LoadMacro)."""
  L0, L1, L2, L3, L4, L5, L6, L7 = range(8)
  CONST_0_8373, ZERO, ONE = 8, 9, 10
  NEG_ONE, CONFIG0, CONFIG1, CONFIG2 = 11, 12, 13, 14
  LANE_X2, LOAD_MACRO = 15, 16

class SfpuFormat(_NamedEnum):
  """Data format conversion for `SFPLOAD`/`SFPSTORE` between `Dst` and 32-bit `LReg` lanes (`SRCB`/`DEFAULT` uses configured Dst/SrcB format)."""
  SRCB = DEFAULT = 0
  FP16, BF16, FP32, INT32 = range(1, 5)
  INT8, UINT16, HI16, INT16, LO16 = range(5, 10)
  INT32_ALL, ZERO = 10, 11
  LO16_ONLY, HI16_ONLY = 14, 15

class LoadImm(_NamedEnum):
  """Immediate conversion mode for `SFPLOADI`: `FLOATB` (BF16), `FLOATA` (FP16), `USHORT`/`SHORT` (u16/i16), `UPPER`/`LOWER` (half-word write)."""
  FLOATB, FLOATA, USHORT, SHORT, UPPER, LOWER = 0, 1, 2, 4, 8, 10

class Broadcast(_NamedEnum):
  """`SrcB` broadcast mode for `ELWADD`/`ELWSUB`/`ELWMUL`: `NONE`, `COLUMN` (col 0), `ROW` (row 0), or `SCALAR` (`[0, 0]`)."""
  NONE, COLUMN, ROW, SCALAR = range(4)

class SfpuSubunit(_NamedEnum):
  """Blackhole SFPU execution sub-unit (`LOAD`, `SIMPLE`, `MAD`, `ROUND`, `STORE`); 2-cycle `MAD` writers have scoreboard blind spots."""
  LOAD, SIMPLE, MAD, ROUND, STORE = 0, 1, 2, 3, 4

class TensixOp(_NamedEnum):
  """8-bit opcode byte (bits 31:24 of unrotated instruction words) for all Blackhole Tensix instructions."""
  MOP, NOP, MOP_CFG, REPLAY, MOVD2A, MOVD2B, MOVB2A, ZEROACC, ZEROSRC, MOVA2D, MOVB2D = 1, 2, 3, 4, 8, 0xA, 0xB, 0x10, 0x11, 0x12, 0x13
  TRNSPSRCB, MVMUL, ELWMUL, ELWADD, ELWSUB, GMPOOL, GAPOOL, CLEARDVALID, SETRWC, INCRWC = 0x16, 0x26, 0x27, 0x28, 0x30, 0x33, 0x34, 0x36, 0x37, 0x38
  XMOV, PACR, UNPACR, UNPACR_NOP, SETDMAREG, LOADIND, SETADC, SETADCXY, INCADCXY = 0x40, 0x41, 0x42, 0x43, 0x45, 0x49, 0x50, 0x51, 0x52
  ADDRCRXY, SETADCZW, INCADCZW, ADDRCRZW, ADDDMAREG, SUBDMAREG, MULDMAREG, SHIFTDMAREG = 0x53, 0x54, 0x55, 0x56, 0x58, 0x59, 0x5A, 0x5C
  SETADCXX, STOREIND, STOREREG, LOADREG = 0x5E, 0x66, 0x67, 0x68
  SFPLOAD, SFPLOADI, SFPSTORE, SFPLUT, SFPMULI, SFPADDI, SFPDIVP2, SFPEXEXP, SFPEXMAN = 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78
  SFPIADD, SFPSHFT, SFPSETCC, SFPMOV, SFPABS, SFPAND, SFPOR, SFPNOT, SFPLZ = 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E, 0x7F, 0x80, 0x81
  SFPSETEXP, SFPSETMAN, SFPMAD, SFPADD, SFPMUL, SFPPUSHC, SFPPOPC, SFPSETSGN = 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89
  SFPENCC, SFPCOMPC, SFPTRANSP, SFPXOR, SFP_STOCH_RND, SFPNOP, SFPCAST, SFPCONFIG = 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F, 0x90, 0x91
  SFPSWAP, SFPLOADMACRO, SFPSHFT2, SFPLUTFP32, SFPLE, SFPGT, SFPMUL24, SFPARECIP = 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99
  STALLWAIT, SEMINIT, SEMPOST, SEMGET, SEMWAIT, WRCFG, RDCFG, SETC16 = 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xB0, 0xB1, 0xB2
  RMWCIB0, RMWCIB1, RMWCIB2, RMWCIB3, CFGSHIFTMASK = 0xB3, 0xB4, 0xB5, 0xB6, 0xB8

# ---- Tensix: encodings (one class per field layout; words are unrotated, see inline()) ----

class Tensix(Inst):
  _hidden = ("op",)
  op: TensixOp = bits[31:24]
  @property
  def name(self) -> str: return _NAME_TBL[self >> 24]
  @property
  def is_sfpu(self) -> bool: return _IS_SFPU_TBL[self >> 24]
  @property
  def unit(self) -> Wait: return _UNIT_TBL[self >> 24]
  @property
  def writes_cfg(self) -> bool: return _WRITES_CFG_TBL[self >> 24]
  @property
  def writes_shared_cfg(self) -> bool: return _SHARED_CFG_TBL[self >> 24]
  @property
  def stall_block(self) -> Stall: return _STALL_BLOCK_TBL[self >> 24]
  @property
  def sfpu_subunit(self) -> SfpuSubunit | None: return _SUBUNIT_TBL[self >> 24]
  @property
  def sfpu_post_nop(self) -> bool: return False
  @property
  def lreg_writes(self) -> int: return 0
  @property
  def lreg_reads(self) -> int: return 0
  @property
  def lreg_late_writes(self) -> int:
    # Bitmask of LRegs written 1 cycle late (2-cycle MAD-subunit writers subject to scoreboard blind spots).
    return (self.lreg_writes & 0xFF) if self.sfpu_subunit is SfpuSubunit.MAD else 0
  @property
  def lreg_unchecked_reads(self) -> int:
    # Bitmask of LRegs read without hardware automatic stalling (BlackholeA0 SFPMAD.md errata).
    return 0
  @property
  def bank_effects(self) -> tuple[int, int, int]:
    # Return `(gives, uses, releases)` SrcA(1)/SrcB(2) bitmasks directly implied by this instruction.
    return (0, 2, 0) if self.op is TensixOp.TRNSPSRCB else (0, 0, 0)
  @property
  def sem_mask(self) -> int: return 0
  def check_hw(self) -> str | None:
    return None

class NoArgs(Tensix): pass

# control
class Mop(Tensix):
  template: int = bits[23:23]; loop_count: int = bits[22:16]; mask_lo: int = bits[15:0]
  def check_hw(self) -> str | None: return None if self.loop_count <= 127 else f"MOP loop_count={self.loop_count} > 127"
class MopCfg(Tensix): mask_hi: int = bits[23:0]
class Replay(Tensix):
  start: int = bits[23:14]; length: int = bits[13:4]; execute: int = bits[3:1]; record: int = bits[0:0]
  def check_hw(self) -> str | None:
    return None if self.length >= 1 and self.start + self.length <= 32 else f"REPLAY({self.start}, {self.length}) exceeds 32-slot buffer"
class StallWait(Tensix):
  stall: Stall | int = bits[23:15]; wait: Wait | int = bits[14:0]
  def check_hw(self) -> str | None:
    if not self.stall or not self.wait: return f"STALLWAIT with zero block/wait mask: {self}"
    if self.wait & (Wait.SRCB_CLR | Wait.XMOV): return f"STALLWAIT uses unsupported C6/C9 condition: {self}"
    return None
class SemInit(Tensix):
  max: int = bits[23:20]; init: int = bits[19:16]; sems: int = bits[15:2]
  @property
  def sem_mask(self) -> int: return self.sems
class SemOp(Tensix):
  sems: int = bits[23:2]
  @property
  def sem_mask(self) -> int: return self.sems
class SemWaitInst(Tensix):
  stall: Stall | int = bits[23:15]; sems: int = bits[14:2]; cond: SemWait | int = bits[1:0]
  @property
  def sem_mask(self) -> int: return self.sems

# configuration
class SetC16(Tensix):
  word: int = bits[23:16]; value: int = bits[15:0]
  def check_hw(self) -> str | None:
    if self.word == 0: return "SETC16(word=0, CFG_STATE_ID) is UndefinedBehavior with Auto TTSync"
    return f"SETC16 dst_offset={self.value} out of [0, 1024)" if self.word == 1 and not (0 <= self.value < 1024) else None
class RmwCib(Tensix): mask: int = bits[23:16]; data: int = bits[15:8]; word: int = bits[7:0]
class WrCfg(Tensix): gpr: int = bits[23:16]; wide: int = bits[15:15]; word: int = bits[14:0]
class RdCfg(Tensix): gpr: int = bits[23:16]; word: int = bits[15:0]
class CfgShiftMask(Tensix):
  keep_old: int = bits[23:23]; operation: int = bits[22:20]; mask_width: int = bits[19:15]; rotate: int = bits[14:10]
  scratch: int = bits[9:8]; word: int = bits[7:0]

# scalar unit (the thread's 64 Tensix GPRs)
class SetDmaReg(Tensix): imm: int = bits[23:8]; signals_mode: int = bits[7:7]; half_reg: int = bits[6:0]
class DmaRegOp(Tensix): b_is_imm: int = bits[23:23]; dest: int = bits[22:12]; b: int = bits[11:6]; a: int = bits[5:0]
class ShiftDmaReg(Tensix):
  b_is_imm: int = bits[23:23]; right: int = bits[22:18]; dest: int = bits[17:12]; b: int = bits[11:6]; a: int = bits[5:0]
class LoadInd(Tensix):
  size: int = bits[23:22]; offset_reg: int = bits[21:14]; inc: int = bits[13:12]; data_reg: int = bits[11:6]; addr_reg: int = bits[5:0]
class StoreInd(Tensix):
  mmio: int = bits[23:23]; size: int = bits[22:22]; reg_size: int = bits[21:21]; offset_reg: int = bits[20:14]; inc: int = bits[13:12]
  data_reg: int = bits[11:6]; addr_reg: int = bits[5:0]
class RegMem(Tensix): reg: int = bits[23:18]; addr: int = bits[17:0]

# address counters (ADCs) of unpacker 0, unpacker 1 and the packer
class SetAdc(Tensix): counters: Adc | int = bits[23:21]; channel: int = bits[20:20]; dim: int = bits[19:18]; value: int = bits[17:0]
class SetAdcXX(Tensix): counters: Adc | int = bits[23:21]; x_end: int = bits[20:10]; x_start: int = bits[9:0]
class AdcXY(Tensix):
  counters: Adc | int = bits[23:21]; ch1_y: int = bits[20:15]; ch1_x: int = bits[14:12]; ch0_y: int = bits[11:9]; ch0_x: int = bits[8:6]
  mask: int = bits[5:0]
class AdcZW(Tensix):
  counters: Adc | int = bits[23:21]; ch1_w: int = bits[20:15]; ch1_z: int = bits[14:12]; ch0_w: int = bits[11:9]; ch0_z: int = bits[8:6]
  mask: int = bits[5:0]
class IncAdcXY(Tensix):
  counters: Adc | int = bits[23:21]; ch1_y: int = bits[20:15]; ch1_x: int = bits[14:12]; ch0_y: int = bits[11:9]; ch0_x: int = bits[8:6]
class IncAdcZW(Tensix):
  counters: Adc | int = bits[23:21]; ch1_w: int = bits[20:15]; ch1_z: int = bits[14:12]; ch0_w: int = bits[11:9]; ch0_z: int = bits[8:6]

# unpack, pack, mover
class Unpacr(Tensix):
  unpacker: int = bits[23:23]; steps: int = bits[22:15]; ctx_inc: int = bits[14:13]; ctx: int = bits[12:10]; adc_ctx: int = bits[9:8]
  per_ctx: int = bits[7:7]; set_dvalid: int = bits[6:6]; srcb_bcast: int = bits[5:5]; zero: int = bits[4:4]; auto_ctx: int = bits[3:3]
  row_search: int = bits[2:2]; cache_flush: int = bits[1:1]; last: int = bits[0:0]
  @property
  def unit(self) -> Wait: return Wait.UNPACK1 if self.unpacker else Wait.UNPACK0
  @property
  def stall_block(self) -> Stall: return Stall.TDMA | Stall.UNPACK
  @property
  def bank_effects(self) -> tuple[int, int, int]: return ((1 << self.unpacker) if self.set_dvalid else 0, 0, 0)
  def check_hw(self) -> str | None:
    return f"UNPACR(unpacker=1) ctx={self.ctx} >= 2 hangs Blackhole" if self.unpacker == 1 and self.ctx >= 2 else None

class UnpacrNop(Tensix):
  unpacker: int = bits[23:23]; stream: int = bits[22:16]; msg_clear: int = bits[15:12]; set_dvalid: int = bits[11:8]
  clear_fmt: int = bits[7:6]; stall_own_bank: int = bits[5:5]; bank_clear: int = bits[4:4]; fill_neg_inf: int = bits[3:2]
  mode: int = bits[1:0]
  @property
  def unit(self) -> Wait: return Wait.UNPACK1 if self.unpacker else Wait.UNPACK0
  @property
  def stall_block(self) -> Stall: return Stall.TDMA | Stall.UNPACK
  @property
  def bank_effects(self) -> tuple[int, int, int]: return ((1 << self.unpacker) if self.set_dvalid else 0, 0, 0)
  def check_hw(self) -> str | None:
    if self.mode != 1: return f"UNPACR_NOP unsupported mode={self.mode}"
    if self.bank_clear: return "UNPACR_NOP bank_clear (both banks) races other unpacker"
    return None

class Pacr(Tensix):
  ctx: int = bits[23:21]; row_pad: int = bits[20:18]; strided: int = bits[17:17]; addr_mod: int = bits[16:15]; adc_ctx: int = bits[14:13]
  zero: int = bits[12:12]; rows: int = bits[11:8]; override_thread: int = bits[7:7]; concat: int = bits[6:4]; ctx_ctrl: int = bits[3:2]
  flush: int = bits[1:1]; last: int = bits[0:0]
  @property
  def unit(self) -> Wait: return Wait.PACK0
  @property
  def stall_block(self) -> Stall: return Stall.TDMA | Stall.PACK
  def check_hw(self) -> str | None:
    if self.flush: return "PACR(flush=1) hangs Blackhole after any prior PACR"
    if self.ctx >= 4: return f"PACR ctx={self.ctx} >= 4"
    if self.ctx_ctrl or self.override_thread or self.concat:
      return f"PACR uses unsupported ctx_ctrl/override_thread/concat: {self}"
    return None

class Xmov(Tensix): block: int = bits[23:23]; last: int = bits[22:0]

# FPU (matrix unit)
class MvMul(Tensix):
  release: Release | int = bits[23:22]; single_row: int = bits[21:19]; addr_mod: int = bits[18:14]; dst: int = bits[13:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]: return (0, 3, int(self.release))
  def check_hw(self) -> str | None: return f"MVMUL dst={self.dst} out of [0, 1024)" if self.dst >= 1024 else None

class Elw(Tensix):
  release: Release | int = bits[23:22]; accumulate: int = bits[21:21]; broadcast: Broadcast | int = bits[20:19]; addr_mod: int = bits[18:14]
  dst: int = bits[13:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]: return (0, 3, int(self.release))
  def check_hw(self) -> str | None: return f"{self.name} dst={self.dst} out of [0, 1024)" if self.dst >= 1024 else None

class Pool(Tensix):
  release: Release | int = bits[23:22]; mode: int = bits[21:19]; addr_mod: int = bits[18:15]; index: int = bits[14:14]; dst: int = bits[13:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]: return (0, 3, int(self.release))
  def check_hw(self) -> str | None: return f"{self.name} dst={self.dst} out of [0, 1024)" if self.dst >= 1024 else None

class MovSrcDst(Tensix):
  lo16: int = bits[23:23]; src: int = bits[22:17]; addr_mod: int = bits[16:14]; rows: int = bits[13:12]; dst: int = bits[11:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]:
    if self.op is TensixOp.MOVA2D: return (0, 1, 0)
    if self.op is TensixOp.MOVD2A: return (1, 0, 0)
    return (2, 0, 0)
  def check_hw(self) -> str | None:
    return f"{self.name} dst={self.dst} out of [0, 1024)" if self.op is TensixOp.MOVA2D and self.dst >= 1024 else None

class MovB2D(Tensix):
  lo16: int = bits[23:23]; src: int = bits[22:17]; addr_mod: int = bits[16:14]; mode: int = bits[13:11]; dst: int = bits[10:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]: return (0, 2, 0)
  def check_hw(self) -> str | None: return f"MOVB2D dst={self.dst} out of [0, 1024)" if self.dst >= 1024 else None

class MovB2A(Tensix):
  srca: int = bits[23:17]; addr_mod: int = bits[16:14]; rows: int = bits[13:12]; srcb: int = bits[11:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]: return (1, 2, 0)

class ZeroAcc(Tensix):
  mode: int = bits[23:19]; fp32: int = bits[18:18]; set_defined: int = bits[17:17]; addr_mod: int = bits[16:14]; where: int = bits[13:0]
  def check_hw(self) -> str | None:
    limit = 32 if self.fp32 else 64
    return f"ZEROACC face={self.where} out of [0, {limit})" if self.mode == 1 and self.where >= limit else None

class ZeroSrc(Tensix): neg_inf: int = bits[23:4]; math_bank: int = bits[3:3]; both_banks: int = bits[2:2]; srcs: int = bits[1:0]

class ClearDvalid(Tensix):
  release: Release | int = bits[23:22]; reset: int = bits[21:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]: return (0, int(self.release), int(self.release))

class SetRwc(Tensix):
  release: Release | int = bits[23:22]; cr: int = bits[21:18]; dst: int = bits[17:14]; srcb: int = bits[13:10]; srca: int = bits[9:6]; mask: int = bits[5:0]
  @property
  def bank_effects(self) -> tuple[int, int, int]: return (0, int(self.release), int(self.release))

class IncRwc(Tensix): cr: int = bits[23:18]; dst: int = bits[17:14]; srcb: int = bits[13:10]; srca: int = bits[9:6]

# SFPU (vector unit); register operands are LReg numbers
class SfpuMem(Tensix):
  lreg: LReg | int = bits[23:20]; format: SfpuFormat | int = bits[19:16]; addr_mod: int = bits[15:13]; addr: int = bits[12:0]
  @property
  def lreg_writes(self) -> int:
    if self.op is TensixOp.SFPSTORE: return 0
    if self.op is TensixOp.SFPLOADMACRO: return 1 << ((int(self.lreg) & 3) | ((self.addr & 1) << 2))
    return 1 << int(self.lreg)
  @property
  def lreg_reads(self) -> int:
    if self.op is TensixOp.SFPSTORE: return 1 << int(self.lreg)
    return self.lreg_unchecked_reads
  @property
  def lreg_unchecked_reads(self) -> int:
    return (1 << int(self.lreg)) if self.op is TensixOp.SFPLOAD and int(self.format) in (SfpuFormat.LO16_ONLY, SfpuFormat.HI16_ONLY) else 0
  def check_hw(self) -> str | None:
    return f"{self.name} Dst addr={self.addr} out of [0, 1024)" if self.addr >= 1024 else None

class SfpuLoadImm(Tensix):
  lreg: LReg | int = bits[23:20]; mode: LoadImm | int = bits[19:16]; imm: int = bits[15:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.lreg)
  @property
  def lreg_reads(self) -> int: return self.lreg_unchecked_reads
  @property
  def lreg_unchecked_reads(self) -> int:
    return (1 << int(self.lreg)) if int(self.mode) in (LoadImm.UPPER, LoadImm.LOWER) else 0

class SfpuConfig(Tensix):
  imm: int = bits[23:8]; target: int = bits[7:4]; mode: int = bits[3:0]
  @property
  def sfpu_post_nop(self) -> bool: return self.target <= 8 or self.target == 15
  @property
  def lreg_reads(self) -> int: return self.lreg_unchecked_reads
  @property
  def lreg_unchecked_reads(self) -> int: return 1 if (self.target < 4 or not (self.mode & 1)) else 0
  def check_hw(self) -> str | None:
    return f"SFPCONFIG unsupported target={self.target}" if self.target in (9, 10) else None

class SfpuMad(Tensix):
  src_a: LReg | int = bits[23:16]; src_b: LReg | int = bits[15:12]; src_c: LReg | int = bits[11:8]; dest: LReg | int = bits[7:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.dest)
  @property
  def lreg_reads(self) -> int: return (1 << int(self.src_a)) | (1 << int(self.src_b)) | (1 << int(self.src_c))

class SfpuImm16(Tensix):
  imm: int = bits[23:8]; dest: LReg | int = bits[7:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.dest)
  @property
  def lreg_reads(self) -> int: return 1 << int(self.dest)

class SfpuLut(Tensix):
  lreg: LReg | int = bits[23:20]; mode: int = bits[19:16]; addr: int = bits[15:0]
  @property
  def lreg_writes(self) -> int: return 1 << 3
  @property
  def lreg_reads(self) -> int: return (1 << int(self.lreg)) | 0x77

class SfpuLutFp32(Tensix):
  dest: int = bits[23:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << (self.dest & 15)
  @property
  def lreg_reads(self) -> int: return 0x7F  # L0..L2 slopes, L3 input, L4..L6 offsets

class SfpuAlu(Tensix):
  imm: int = bits[23:12]; src: LReg | int = bits[11:8]; dest: LReg | int = bits[7:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int:
    op = self.op
    if op in _SFPU_NO_LREG_WRITE: return 0
    if op is TensixOp.SFPTRANSP: return 0xFF
    if op is TensixOp.SFPSWAP: return (1 << int(self.src)) | (1 << int(self.dest))
    if op is TensixOp.SFPSHFT2 and self.mode in (0, 1, 2): return 0xF
    return 1 << int(self.dest)
  @property
  def lreg_reads(self) -> int:
    op, s, d = self.op, int(self.src), int(self.dest)
    if op in (TensixOp.SFPENCC, TensixOp.SFPPUSHC, TensixOp.SFPPOPC, TensixOp.SFPCOMPC): return 0
    if op is TensixOp.SFPTRANSP: return 0xFF
    if op is TensixOp.SFPSETCC: return 1 << s
    mask = (1 << s) | (1 << d) if op in (TensixOp.SFPSWAP, TensixOp.SFPGT, TensixOp.SFPLE, TensixOp.SFPXOR) else (1 << s)
    return mask | self.lreg_unchecked_reads
  @property
  def lreg_unchecked_reads(self) -> int:
    op, m, s, d, vb = self.op, self.mode, int(self.src), int(self.dest), self.imm & 15
    if op is TensixOp.SFPSWAP and m != 0: return (1 << s) | (1 << d)
    if op is TensixOp.SFPSHFT2:
      if m in (2, 3, 4): return (1 << s) | (0xE if m == 2 else 0)
      if m in (5, 6): return (1 << vb) & ~(1 << d)
      return 0
    if op is TensixOp.SFPIADD and not (m & 1): return (1 << d) & ~(1 << s)
    if op is TensixOp.SFPSHFT:
      if not (m & 1): return (1 << d) & ~(1 << s)
      return (1 << d) if not (m & 4) else 0
    if op in (TensixOp.SFPSETEXP, TensixOp.SFPSETMAN, TensixOp.SFPSETSGN) and not (m & 1): return (1 << d) & ~(1 << s)
    if op in (TensixOp.SFPAND, TensixOp.SFPOR) and (m & 1): return (1 << vb) & ~(1 << s)
    if op is TensixOp.SFPARECIP and m == 1: return (1 << vb) & ~(1 << s)
    return 0
  def check_hw(self) -> str | None:
    if self.op is TensixOp.SFPSHFT and (self.mode > 7 or self.mode in (4, 6)): return f"SFPSHFT reserved mode={self.mode}"
    if self.op is TensixOp.SFPSHFT2 and self.mode == 6 and int(self.dest) < 12: return "SFPSHFT2 SHFT_IMM issued directly (only valid in SFPLOADMACRO)"
    if self.op is TensixOp.SFPENCC and (self.mode & 4): return f"SFPENCC reserved mode={self.mode}"
    return None

class SfpuCast(Tensix):
  src: LReg | int = bits[23:8]; dest: LReg | int = bits[7:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.dest)
  @property
  def lreg_reads(self) -> int: return 1 << int(self.src)

class SfpuStochRnd(Tensix):
  rounding: int = bits[23:21]; imm: int = bits[20:16]; src_b: LReg | int = bits[15:12]; src: LReg | int = bits[11:8]; dest: LReg | int = bits[7:4]
  mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.dest)
  @property
  def lreg_reads(self) -> int: return (1 << int(self.src)) | (1 << int(self.src_b))

# ---- Fast opcode lookup tables ----

O = TensixOp
_MATH_UNIT_OPS = frozenset({
  O.MOVD2A, O.MOVD2B, O.MOVB2A, O.ZEROACC, O.ZEROSRC, O.MOVA2D, O.MOVB2D,
  O.TRNSPSRCB, O.MVMUL, O.ELWMUL, O.ELWADD, O.ELWSUB, O.GMPOOL, O.GAPOOL,
})
_THCON_UNIT_OPS = frozenset({
  O.SETDMAREG, O.LOADIND, O.ADDDMAREG, O.SUBDMAREG, O.MULDMAREG, O.SHIFTDMAREG,
  O.STOREIND, O.STOREREG, O.LOADREG,
})
_SHARED_CFG_OPS = frozenset({O.RMWCIB0, O.RMWCIB1, O.RMWCIB2, O.RMWCIB3, O.WRCFG, O.CFGSHIFTMASK})
_SFPU_NO_LREG_WRITE = frozenset({O.SFPENCC, O.SFPCOMPC, O.SFPSETCC, O.SFPGT, O.SFPLE, O.SFPPUSHC, O.SFPPOPC})
_SFPU_SUBUNIT: dict[TensixOp, SfpuSubunit] = {
  **dict.fromkeys((O.SFPLOAD, O.SFPLOADI, O.SFPLOADMACRO, O.SFPNOP), SfpuSubunit.LOAD),
  O.SFPSTORE: SfpuSubunit.STORE,
  **dict.fromkeys((O.SFPMAD, O.SFPADD, O.SFPMUL, O.SFPMUL24, O.SFPADDI, O.SFPMULI, O.SFPLUT, O.SFPLUTFP32), SfpuSubunit.MAD),
  **dict.fromkeys((O.SFP_STOCH_RND, O.SFPSHFT2), SfpuSubunit.ROUND),
  **dict.fromkeys((O.SFPEXEXP, O.SFPEXMAN, O.SFPDIVP2, O.SFPIADD, O.SFPSHFT, O.SFPSETCC, O.SFPMOV, O.SFPABS, O.SFPAND,
                   O.SFPOR, O.SFPNOT, O.SFPLZ, O.SFPSETEXP, O.SFPSETMAN, O.SFPPUSHC, O.SFPPOPC, O.SFPSETSGN, O.SFPENCC,
                   O.SFPCOMPC, O.SFPTRANSP, O.SFPXOR, O.SFPCONFIG, O.SFPSWAP, O.SFPLE, O.SFPGT, O.SFPARECIP, O.SFPCAST), SfpuSubunit.SIMPLE),
}
_ADC_OPS = frozenset({O.SETADC, O.SETADCXX, O.SETADCXY, O.INCADCXY, O.ADDRCRXY, O.SETADCZW, O.INCADCZW, O.ADDRCRZW})
_OP_BY_BYTE: tuple[TensixOp | None, ...] = tuple(TensixOp(i) if i in TensixOp._value2member_map_ else None for i in range(256))
_NAME_TBL = tuple(op.name if op is not None else f"op{i:#x}" for i, op in enumerate(_OP_BY_BYTE))
_IS_SFPU_TBL = tuple(op is not None and 0x70 <= i <= 0x99 for i, op in enumerate(_OP_BY_BYTE))
_UNIT_TBL = tuple(
  Wait.SFPU if _IS_SFPU_TBL[i] else Wait.MATH if op in _MATH_UNIT_OPS else Wait.THCON if op in _THCON_UNIT_OPS else
  Wait.XMOV if op is O.XMOV else Wait(0) for i, op in enumerate(_OP_BY_BYTE))
_SHARED_CFG_TBL = tuple(op in _SHARED_CFG_OPS for op in _OP_BY_BYTE)
_WRITES_CFG_TBL = tuple(op in _SHARED_CFG_OPS or op is O.SETC16 for op in _OP_BY_BYTE)
_STALL_BLOCK_TBL = tuple(
  Stall.THREAD if op in (O.STALLWAIT, O.SEMWAIT) else Stall(0) if op is O.NOP else Stall.SFPU if _IS_SFPU_TBL[i] else
  Stall.MATH if op in _MATH_UNIT_OPS or op in (O.SETRWC, O.INCRWC, O.CLEARDVALID) else
  Stall.CFG if _WRITES_CFG_TBL[i] or op is O.RDCFG else Stall.SYNC if op in (O.SEMINIT, O.SEMPOST, O.SEMGET) else
  (Stall.TDMA | Stall.THCON) if op in _THCON_UNIT_OPS else (Stall.TDMA | Stall.XMOV) if op is O.XMOV else
  Stall.TDMA if op in _ADC_OPS else Stall(0) for i, op in enumerate(_OP_BY_BYTE))
_SUBUNIT_TBL = tuple(_SFPU_SUBUNIT.get(op) if op is not None else None for op in _OP_BY_BYTE)

# ---- Instruction constructors ----

# control & sync

def NOP() -> NoArgs:
  """Do nothing and delay the issuing thread's next Tensix instruction by 1 cycle (not an SFPU nop)."""
  return NoArgs(O.NOP)

def TRNSPSRCB() -> NoArgs:
  """Transpose the 16x16 matrix in `SrcB` rows 16..31 in-place on the Matrix Unit."""
  return NoArgs(O.TRNSPSRCB)

def SFPNOP() -> NoArgs:
  """Occupy the SFPU Load sub-unit for 1 cycle; covers 2-cycle MAD scoreboard blind spots and post-`SFPCONFIG` hazards."""
  return NoArgs(O.SFPNOP)

def MOP(template: int = 0, loop_count: int = 0, mask_lo: int = 0) -> Mop:
  """Expand a pre-programmed Macro-Op sequence (`template` 0=mask-driven, 1=nested loop via `MOP_CFG` MMIO; `loop_count` <= 127)."""
  return Mop(O.MOP, template, loop_count, mask_lo)

def MOP_CFG(mask_hi: int = 0) -> MopCfg:
  """Provide the upper 16 bits (`mask_hi`) of the 32-bit mask for the following template-0 `MOP` instruction."""
  return MopCfg(O.MOP_CFG, mask_hi)

def REPLAY(start: int = 0, length: int = 0, execute: int = 0, record: int = 0) -> Replay:
  """Record (`record=1`, optionally also executing if `execute=1`) or play back (`record=0`) `length` instructions at slot `start` (0..31)."""
  return Replay(O.REPLAY, start, length, execute, record)

def STALLWAIT(stall: Stall | int = 0, wait: Wait | int = 0) -> StallWait:
  """Block pipelines in `stall` (`Stall` mask) until all conditions in `wait` (`Wait` mask) clear (`SRCB_CLR` and `XMOV` unsupported on Blackhole)."""
  return StallWait(O.STALLWAIT, stall, wait)

def SEMINIT(max: int = 0, init: int = 0, sems: int = 0) -> SemInit:
  """Set value=`init` and max=`max` on every semaphore selected in bitmask `sems` (bit `i` = semaphore `i`, 0..7)."""
  return SemInit(O.SEMINIT, max, init, sems)

def SEMWAIT(stall: Stall | int = 0, sems: int = 0, cond: SemWait | int = 0) -> SemWaitInst:
  """Block pipelines in `stall` (`Stall` mask) while any semaphore in bitmask `sems` meets `cond` (`STALL_ON_ZERO` or `STALL_ON_MAX`)."""
  return SemWaitInst(O.SEMWAIT, stall, sems, cond)

def SEMPOST(sems: int = 0) -> SemOp:
  """Increment the counter of every semaphore selected in bitmask `sems` (bit `i` = semaphore `i`)."""
  return SemOp(O.SEMPOST, sems)

def SEMGET(sems: int = 0) -> SemOp:
  """Decrement the counter of every semaphore selected in bitmask `sems` (bit `i` = semaphore `i`)."""
  return SemOp(O.SEMGET, sems)

# configuration

def SETC16(word: int = 0, value: int = 0) -> SetC16:
  """Write 16-bit `value` to per-thread `ThreadConfig[word]` (word 0 is UB with Auto TTSync; word 1 `dst_offset` must be in `[0, 1024)`)."""
  return SetC16(O.SETC16, word, value)

def WRCFG(gpr: int = 0, wide: int = 0, word: int = 0) -> WrCfg:
  """Copy 32 bits (`wide=0`) or 128 bits (`wide=1`, 4 aligned GPRs) from Tensix `GPR[gpr]` to shared `Config[word]`."""
  return WrCfg(O.WRCFG, gpr, wide, word)

def RDCFG(gpr: int = 0, word: int = 0) -> RdCfg:
  """Read 32-bit shared `Config[word]` into Tensix `GPR[gpr]`."""
  return RdCfg(O.RDCFG, gpr, word)

def CFGSHIFTMASK(keep_old: int = 0, operation: int = 0, mask_width: int = 0, rotate: int = 0, scratch: int = 0, word: int = 0) -> CfgShiftMask:
  """Mutate shared `Config[word]` by rotating/masking `SCRATCH_SEC[scratch]` (`keep_old=1` preserves unmasked bits)."""
  return CfgShiftMask(O.CFGSHIFTMASK, keep_old, operation, mask_width, rotate, scratch, word)

def RMWCIB0(mask: int = 0, data: int = 0, word: int = 0) -> RmwCib:
  """Read-modify-write byte 0 (bits 7:0) of shared `Config[word]`: updates bits where `mask` is 1 with `data`."""
  return RmwCib(O.RMWCIB0, mask, data, word)

def RMWCIB1(mask: int = 0, data: int = 0, word: int = 0) -> RmwCib:
  """Read-modify-write byte 1 (bits 15:8) of shared `Config[word]`: updates bits where `mask` is 1 with `data`."""
  return RmwCib(O.RMWCIB1, mask, data, word)

def RMWCIB2(mask: int = 0, data: int = 0, word: int = 0) -> RmwCib:
  """Read-modify-write byte 2 (bits 23:16) of shared `Config[word]`: updates bits where `mask` is 1 with `data`."""
  return RmwCib(O.RMWCIB2, mask, data, word)

def RMWCIB3(mask: int = 0, data: int = 0, word: int = 0) -> RmwCib:
  """Read-modify-write byte 3 (bits 31:24) of shared `Config[word]`: updates bits where `mask` is 1 with `data`."""
  return RmwCib(O.RMWCIB3, mask, data, word)

# scalar unit (Tensix GPRs)

def SETDMAREG(imm: int = 0, signals_mode: int = 0, half_reg: int = 0) -> SetDmaReg:
  """Write 16-bit `imm` to 16-bit half-GPR `half_reg` (`signals_mode=0`), or read packer state/config into GPRs (`signals_mode=1`)."""
  return SetDmaReg(O.SETDMAREG, imm, signals_mode, half_reg)

def ADDDMAREG(b_is_imm: int = 0, dest: int = 0, b: int = 0, a: int = 0) -> DmaRegOp:
  """Scalar Unit 32-bit add: `GPR[dest] = GPR[a] + (b if b_is_imm else GPR[b])`."""
  return DmaRegOp(O.ADDDMAREG, b_is_imm, dest, b, a)

def SUBDMAREG(b_is_imm: int = 0, dest: int = 0, b: int = 0, a: int = 0) -> DmaRegOp:
  """Scalar Unit 32-bit subtract: `GPR[dest] = GPR[a] - (b if b_is_imm else GPR[b])`."""
  return DmaRegOp(O.SUBDMAREG, b_is_imm, dest, b, a)

def MULDMAREG(b_is_imm: int = 0, dest: int = 0, b: int = 0, a: int = 0) -> DmaRegOp:
  """Scalar Unit unsigned 16x16->32-bit multiply: `GPR[dest] = (GPR[a] & 0xFFFF) * (b if b_is_imm else GPR[b] & 0xFFFF)`."""
  return DmaRegOp(O.MULDMAREG, b_is_imm, dest, b, a)

def SHIFTDMAREG(b_is_imm: int = 0, right: int = 0, dest: int = 0, b: int = 0, a: int = 0) -> ShiftDmaReg:
  """Scalar Unit logical shift of `GPR[a]` left (`right=0`) or right (`right=1`) by 5-bit `b` (`b_is_imm=1`) or `GPR[b]` into `GPR[dest]`."""
  return ShiftDmaReg(O.SHIFTDMAREG, b_is_imm, right, dest, b, a)

def LOADIND(size: int = 0, offset_reg: int = 0, inc: int = 0, data_reg: int = 0, addr_reg: int = 0) -> LoadInd:
  """Read 8..128 bits (`size`) from L1 at `GPR[addr_reg] + half_GPR[offset_reg]` into `GPR[data_reg]` with optional offset increment `inc`."""
  return LoadInd(O.LOADIND, size, offset_reg, inc, data_reg, addr_reg)

def STOREIND(mmio: int = 0, size: int = 0, reg_size: int = 0, offset_reg: int = 0, inc: int = 0, data_reg: int = 0, addr_reg: int = 0) -> StoreInd:
  """Write `GPR[data_reg]` to L1, MMIO, or SrcA/SrcB (mode selected by `mmio`/`size`/`reg_size`; discouraged on Blackhole)."""
  return StoreInd(O.STOREIND, mmio, size, reg_size, offset_reg, inc, data_reg, addr_reg)

def LOADREG(reg: int = 0, addr: int = 0) -> RegMem:
  """Read 32 bits from MMIO `0xFFB00000 + (addr << 2)` into Tensix `GPR[reg]`."""
  return RegMem(O.LOADREG, reg, addr)

def STOREREG(reg: int = 0, addr: int = 0) -> RegMem:
  """Write 32 bits from Tensix `GPR[reg]` to MMIO `0xFFB00000 + (addr << 2)` (NoC overlay stream registers on Blackhole)."""
  return RegMem(O.STOREREG, reg, addr)

# address counters (ADCs)

def SETADC(counters: Adc | int = 0, channel: int = 0, dim: int = 0, value: int = 0) -> SetAdc:
  """Set one ADC counter (and `_Cr`) to `value` on engines in `counters` (`Adc`), `channel` (0=src/L1, 1=dst), `dim` (0=X, 1=Y, 2=Z, 3=W)."""
  return SetAdc(O.SETADC, counters, channel, dim, value)

def SETADCXX(counters: Adc | int = 0, x_end: int = 0, x_start: int = 0) -> SetAdcXX:
  """Set channel-0 X (`x_start`) and channel-1 X (`x_end`) ADC counters on engines in `counters` (`Adc` mask)."""
  return SetAdcXX(O.SETADCXX, counters, x_end, x_start)

def INCADCXY(counters: Adc | int = 0, ch1_y: int = 0, ch1_x: int = 0, ch0_y: int = 0, ch0_x: int = 0) -> IncAdcXY:
  """Increment X and Y ADC counters on channels 0 and 1 for engines in `counters` (`Adc` mask)."""
  return IncAdcXY(O.INCADCXY, counters, ch1_y, ch1_x, ch0_y, ch0_x)

def INCADCZW(counters: Adc | int = 0, ch1_w: int = 0, ch1_z: int = 0, ch0_w: int = 0, ch0_z: int = 0) -> IncAdcZW:
  """Increment Z and W ADC counters on channels 0 and 1 for engines in `counters` (`Adc` mask)."""
  return IncAdcZW(O.INCADCZW, counters, ch1_w, ch1_z, ch0_w, ch0_z)

def SETADCXY(counters: Adc | int = 0, ch1_y: int = 0, ch1_x: int = 0, ch0_y: int = 0, ch0_x: int = 0, mask: int = 0) -> AdcXY:
  """Set selected X/Y ADC counters (and `_Cr`) on `counters` (`Adc`); `mask` bits: 0=`ch0_x`, 1=`ch0_y`, 2=`ch1_x`, 3=`ch1_y`."""
  return AdcXY(O.SETADCXY, counters, ch1_y, ch1_x, ch0_y, ch0_x, mask)

def ADDRCRXY(counters: Adc | int = 0, ch1_y: int = 0, ch1_x: int = 0, ch0_y: int = 0, ch0_x: int = 0, mask: int = 0) -> AdcXY:
  """Advance X/Y `_Cr` carriage-return counters by deltas and copy to current counters on `counters`; `mask` bits: 0=`ch0_x`, 1=`ch0_y`, 2=`ch1_x`, 3=`ch1_y`."""
  return AdcXY(O.ADDRCRXY, counters, ch1_y, ch1_x, ch0_y, ch0_x, mask)

def SETADCZW(counters: Adc | int = 0, ch1_w: int = 0, ch1_z: int = 0, ch0_w: int = 0, ch0_z: int = 0, mask: int = 0) -> AdcZW:
  """Set selected Z/W ADC counters (and `_Cr`) on `counters` (`Adc`); `mask` bits: 0=`ch0_z`, 1=`ch0_w`, 2=`ch1_z`, 3=`ch1_w`."""
  return AdcZW(O.SETADCZW, counters, ch1_w, ch1_z, ch0_w, ch0_z, mask)

def ADDRCRZW(counters: Adc | int = 0, ch1_w: int = 0, ch1_z: int = 0, ch0_w: int = 0, ch0_z: int = 0, mask: int = 0) -> AdcZW:
  """Advance Z/W `_Cr` carriage-return counters by deltas and copy to current counters on `counters`; `mask` bits: 0=`ch0_z`, 1=`ch0_w`, 2=`ch1_z`, 3=`ch1_w`."""
  return AdcZW(O.ADDRCRZW, counters, ch1_w, ch1_z, ch0_w, ch0_z, mask)

# unpack, pack, mover

def UNPACR(unpacker: int = 0, steps: int = 0, ctx_inc: int = 0, ctx: int = 0, adc_ctx: int = 0, per_ctx: int = 0,
           set_dvalid: int = 0, srcb_bcast: int = 0, zero: int = 0, auto_ctx: int = 0, row_search: int = 0,
           cache_flush: int = 0, last: int = 0) -> Unpacr:
  """Unpack datums from L1 to `SrcA` (`unpacker=0`), `SrcB` (`unpacker=1`), or `Dst`; `set_dvalid=1` hands the bank to FPU (Blackhole: `unpacker=1` requires `ctx < 2`)."""
  return Unpacr(O.UNPACR, unpacker, steps, ctx_inc, ctx, adc_ctx, per_ctx, set_dvalid, srcb_bcast, zero, auto_ctx, row_search, cache_flush, last)

def UNPACR_NOP(unpacker: int = 0, stream: int = 0, msg_clear: int = 0, set_dvalid: int = 0, clear_fmt: int = 0,
               stall_own_bank: int = 0, bank_clear: int = 0, fill_neg_inf: int = 0, mode: int = 0) -> UnpacrNop:
  """Sequenced unpacker control op (`mode=1` on Blackhole): set DValid (`set_dvalid`), zero own bank, or clear stream messages without unpacking L1."""
  return UnpacrNop(O.UNPACR_NOP, unpacker, stream, msg_clear, set_dvalid, clear_fmt, stall_own_bank, bank_clear, fill_neg_inf, mode)

def PACR(ctx: int = 0, row_pad: int = 0, strided: int = 0, addr_mod: int = 0, adc_ctx: int = 0, zero: int = 0,
         rows: int = 0, override_thread: int = 0, concat: int = 0, ctx_ctrl: int = 0, flush: int = 0, last: int = 0) -> Pacr:
  """Pack rows from `Dst` to L1 via pack context `ctx` (0..3); `rows` is a 4-bit row mask (`0` = all 4 rows, bits 0..3 select +0..+3); never set `flush=1` on Blackhole."""
  return Pacr(O.PACR, ctx, row_pad, strided, addr_mod, adc_ctx, zero, rows, override_thread, concat, ctx_ctrl, flush, last)

def XMOV(block: int = 0, last: int = 0) -> Xmov:
  """Trigger an asynchronous Mover bulk copy in 16-byte units between L1 and L1/Config/IRAM."""
  return Xmov(O.XMOV, block, last)

# FPU (matrix unit)

def MVMUL(release: Release | int = 0, single_row: int = 0, addr_mod: int = 0, dst: int = 0) -> MvMul:
  """Matrix multiply-accumulate `Dst += SrcB[8x16] @ SrcA[16x16]` (`single_row` broadcasts one SrcB row); `release` clears SrcA/SrcB DValid."""
  return MvMul(O.MVMUL, release, single_row, addr_mod, dst)

def GAPOOL(release: Release | int = 0, mode: int = 0, addr_mod: int = 0, index: int = 0, dst: int = 0) -> Pool:
  """Matrix multiply-accumulate `Dst += SrcB @ SrcA` (like `MVMUL` without SrcB row broadcast); `release` clears SrcA/SrcB DValid."""
  return Pool(O.GAPOOL, release, mode, addr_mod, index, dst)

def GMPOOL(release: Release | int = 0, mode: int = 0, addr_mod: int = 0, index: int = 0, dst: int = 0) -> Pool:
  """Column-wise max reduction over a 16x16 `SrcA` block merged into a 1x16 `Dst` row (Blackhole ignores `index`/ArgMax); `release` clears SrcA/SrcB DValid."""
  return Pool(O.GMPOOL, release, mode, addr_mod, index, dst)

def ELWADD(release: Release | int = 0, accumulate: int = 0, broadcast: Broadcast | int = 0, addr_mod: int = 0, dst: int = 0) -> Elw:
  """Element-wise `Dst = SrcA + SrcB` (`accumulate=1` for `Dst +=`) on an 8x16 block with optional `SrcB` `broadcast`; `release` clears SrcA/SrcB DValid."""
  return Elw(O.ELWADD, release, accumulate, broadcast, addr_mod, dst)

def ELWSUB(release: Release | int = 0, accumulate: int = 0, broadcast: Broadcast | int = 0, addr_mod: int = 0, dst: int = 0) -> Elw:
  """Element-wise `Dst = SrcA - SrcB` (`accumulate=1` for `Dst +=`) on an 8x16 block with optional `SrcB` `broadcast`; `release` clears SrcA/SrcB DValid."""
  return Elw(O.ELWSUB, release, accumulate, broadcast, addr_mod, dst)

def ELWMUL(release: Release | int = 0, accumulate: int = 0, broadcast: Broadcast | int = 0, addr_mod: int = 0, dst: int = 0) -> Elw:
  """Element-wise `Dst += SrcA * SrcB` on an 8x16 block with optional `SrcB` `broadcast`; `release` clears SrcA/SrcB DValid."""
  return Elw(O.ELWMUL, release, accumulate, broadcast, addr_mod, dst)

def MOVA2D(lo16: int = 0, src: int = 0, addr_mod: int = 0, rows: int = 0, dst: int = 0) -> MovSrcDst:
  """Move 1 row (`rows=0`) or 8 aligned rows (`rows=2`) from `SrcA[src]` to `Dst[dst]` (`lo16=1` targets low 16 bits of 32-bit Dst)."""
  return MovSrcDst(O.MOVA2D, lo16, src, addr_mod, rows, dst)

def MOVD2A(lo16: int = 0, src: int = 0, addr_mod: int = 0, rows: int = 0, dst: int = 0) -> MovSrcDst:
  """Move 1 row (`rows=0`) or 4 aligned rows (`rows=2`) from `Dst[dst]` to `SrcA[src]` (`lo16=1` reads low 16 bits of 32-bit Dst)."""
  return MovSrcDst(O.MOVD2A, lo16, src, addr_mod, rows, dst)

def MOVD2B(lo16: int = 0, src: int = 0, addr_mod: int = 0, rows: int = 0, dst: int = 0) -> MovSrcDst:
  """Move 1 row (`rows=0`) or 4 aligned rows (`rows=2`) from `Dst[dst]` to `SrcB[src]` (`lo16=1` reads low 16 bits of 32-bit Dst)."""
  return MovSrcDst(O.MOVD2B, lo16, src, addr_mod, rows, dst)

def MOVB2D(lo16: int = 0, src: int = 0, addr_mod: int = 0, mode: int = 0, dst: int = 0) -> MovB2D:
  """Move `SrcB[src]` to `Dst[dst]`; `mode` bits: 0=broadcast col 0, 1=broadcast 1 row to 8, 2=move 4 rows (`lo16=1` targets low 16 bits of 32-bit Dst)."""
  return MovB2D(O.MOVB2D, lo16, src, addr_mod, mode, dst)

def MOVB2A(srca: int = 0, addr_mod: int = 0, rows: int = 0, srcb: int = 0) -> MovB2A:
  """Move 1 row (`rows=0`) or 4 aligned rows (`rows=2`) from `SrcB[srcb]` to `SrcA[srca]`."""
  return MovB2A(O.MOVB2A, srca, addr_mod, rows, srcb)

def ZEROACC(mode: int = 0, fp32: int = 0, set_defined: int = 0, addr_mod: int = 0, where: int = 0) -> ZeroAcc:
  """Mark `Dst` rows undefined (or defined if `set_defined=1`): `mode` 0=1 row, 1=16-row face `where`, 2=half (`where&1`), 3=all Dst (`fp32=1` for 32-bit Dst)."""
  return ZeroAcc(O.ZEROACC, mode, fp32, set_defined, addr_mod, where)

def ZEROSRC(neg_inf: int = 0, math_bank: int = 0, both_banks: int = 0, srcs: int = 0) -> ZeroSrc:
  """Zero `SrcA` (`srcs` bit 0) and/or `SrcB` (`srcs` bit 1) for the FPU's current bank (`math_bank=1`) or both banks (`both_banks=1`)."""
  return ZeroSrc(O.ZEROSRC, neg_inf, math_bank, both_banks, srcs)

def CLEARDVALID(release: Release | int = 0, reset: int = 0) -> ClearDvalid:
  """Clear DValid and flip the FPU's `SrcA`/`SrcB` banks in `release` (`Release`) back to the unpackers (leave `reset=0`)."""
  return ClearDvalid(O.CLEARDVALID, release, reset)

def SETRWC(release: Release | int = 0, cr: int = 0, dst: int = 0, srcb: int = 0, srca: int = 0, mask: int = 0) -> SetRwc:
  """Set FPU RWC counters and optionally release `release` banks; `mask` bits: 0=SrcA, 1=SrcB, 2=Dst, 3=Fidelity, 4=Sp; `cr` bits select `_Cr` updates."""
  return SetRwc(O.SETRWC, release, cr, dst, srcb, srca, mask)

def INCRWC(cr: int = 0, dst: int = 0, srcb: int = 0, srca: int = 0) -> IncRwc:
  """Increment FPU RWC `SrcA`, `SrcB`, and `Dst` counters by the given offsets (`cr` selects `_Cr` carriage-return mode)."""
  return IncRwc(O.INCRWC, cr, dst, srcb, srca)

# SFPU (vector unit)

def SFPLOAD(lreg: LReg | int = 0, format: SfpuFormat | int = 0, addr_mod: int = 0, addr: int = 0) -> SfpuMem:
  """Load up to 32 datums (4 rows, even or odd columns) from `Dst[addr]` into `LReg[lreg]` using conversion `format` (`SfpuFormat`)."""
  return SfpuMem(O.SFPLOAD, lreg, format, addr_mod, addr)

def SFPSTORE(lreg: LReg | int = 0, format: SfpuFormat | int = 0, addr_mod: int = 0, addr: int = 0) -> SfpuMem:
  """Store up to 32 datums from `LReg[lreg]` to `Dst[addr]` (4 rows, even or odd columns) using conversion `format` (`SfpuFormat`)."""
  return SfpuMem(O.SFPSTORE, lreg, format, addr_mod, addr)

def SFPLOADMACRO(lreg: LReg | int = 0, format: SfpuFormat | int = 0, addr_mod: int = 0, addr: int = 0) -> SfpuMem:
  """Load from `Dst[addr]` into `LReg` (index from `lreg` and `addr` LSB) and schedule up to 4 pre-configured `SFPCONFIG` macro ops."""
  return SfpuMem(O.SFPLOADMACRO, lreg, format, addr_mod, addr)

def SFPLOADI(lreg: LReg | int = 0, mode: LoadImm | int = 0, imm: int = 0) -> SfpuLoadImm:
  """Broadcast 16-bit `imm` into all 32 lanes of `LReg[lreg]` using `mode` (`LoadImm`: BF16, FP16, u16, i16, or upper/lower 16-bit half)."""
  return SfpuLoadImm(O.SFPLOADI, lreg, mode, imm)

def SFPCONFIG(imm: int = 0, target: int = 0, mode: int = 0) -> SfpuConfig:
  """Write SFPU config (`target` 0..7=LoadMacro, 11..14=constants `L11..L14`, 15=LaneConfig; `mode&1` selects `imm` vs `L0`; targets <=8 or 15 need `SFPNOP`)."""
  return SfpuConfig(O.SFPCONFIG, imm, target, mode)

def SFPMAD(src_a: LReg | int = 0, src_b: LReg | int = 0, src_c: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuMad:
  """Lanewise FP32 `LReg[dest] = ±(LReg[src_a] * LReg[src_b]) ± LReg[src_c]` (2-cycle MAD); `mode` bits: 0=neg A, 1=neg C, 2=indirect A, 3=indirect D."""
  return SfpuMad(O.SFPMAD, src_a, src_b, src_c, dest, mode)

def SFPADD(src_a: LReg | int = 0, src_b: LReg | int = 0, src_c: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuMad:
  """Lanewise FP32 add via MAD unit (use `src_a=LReg.ONE` for `LReg[dest] = ±LReg[src_b] ± LReg[src_c]`); `mode` bits match `SFPMAD`."""
  return SfpuMad(O.SFPADD, src_a, src_b, src_c, dest, mode)

def SFPMUL(src_a: LReg | int = 0, src_b: LReg | int = 0, src_c: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuMad:
  """Lanewise FP32 multiply via MAD unit (use `src_c=LReg.ZERO` for `LReg[dest] = ±(LReg[src_a] * LReg[src_b])`); `mode` bits match `SFPMAD`."""
  return SfpuMad(O.SFPMUL, src_a, src_b, src_c, dest, mode)

def SFPMUL24(src_a: LReg | int = 0, src_b: LReg | int = 0, src_c: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuMad:
  """Lanewise 23x23-bit integer multiply of low 23 bits of `src_a` and `src_b` into `dest` (`mode`: bit 0=upper 23 bits, bit 2=indirect A, bit 3=indirect D)."""
  return SfpuMad(O.SFPMUL24, src_a, src_b, src_c, dest, mode)

def SFPADDI(imm: int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuImm16:
  """Lanewise FP32 `LReg[dest] = BF16ToFP32(imm) ± LReg[dest]` on the 2-cycle MAD sub-unit."""
  return SfpuImm16(O.SFPADDI, imm, dest, mode)

def SFPMULI(imm: int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuImm16:
  """Lanewise FP32 `LReg[dest] = ±LReg[dest] * BF16ToFP32(imm) + 0` on the 2-cycle MAD sub-unit."""
  return SfpuImm16(O.SFPMULI, imm, dest, mode)

def SFPLUT(lreg: LReg | int = 0, mode: int = 0, addr: int = 0) -> SfpuLut:
  """Piecewise-linear FP32 LUT `L3 = slope * |L3| + offset` from packed 8-bit coefficients in `L0..L2`/`L4..L6` (`mode`: bit 2=retain sign, bit 3=indirect VD)."""
  return SfpuLut(O.SFPLUT, lreg, mode, addr)

def SFPLUTFP32(dest: int = 0, mode: int = 0) -> SfpuLutFp32:
  """Piecewise-linear FP32 LUT `LReg[dest] = a * |L3| + c` from tables in `L0..L2` (slopes) and `L4..L6` (offsets); `mode` selects 3/6-entry format and sign retain."""
  return SfpuLutFp32(O.SFPLUTFP32, dest, mode)

def SFPCAST(src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuCast:
  """Lanewise 32-bit cast from `LReg[src]` to `LReg[dest]`; Blackhole `mode`: 0=SM32->FP32 RNE, 1=SM32->FP32 stoch, 2=i32 abs, 3=i32 <-> SM32."""
  return SfpuCast(O.SFPCAST, src, dest, mode)

def SFP_STOCH_RND(rounding: int = 0, imm: int = 0, src_b: LReg | int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuStochRnd:
  """Lanewise narrow/round `LReg[src]` into `LReg[dest]`; `rounding`: 0=RNE, 1=stoch, 2=RTZ; `mode`: 0=FP16A, 1=FP16B, 2/3=u8/i8, 4/5=i32->u8/i8, 6/7=u16/i16."""
  return SfpuStochRnd(O.SFP_STOCH_RND, rounding, imm, src_b, src, dest, mode)

def SFPARECIP(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise approximate FP32 reciprocal (`mode=0`: `1/src`, `mode=1`: conditional recip using `VB=imm&15`) or exponential (`mode=2`: `exp(src)`)."""
  return SfpuAlu(O.SFPARECIP, imm, src, dest, mode)

def SFPMOV(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Copy `LReg[src]` to `LReg[dest]`; `mode`: 0=move, 1=negate FP32 sign, 2=all lanes enabled (ignore CC), 8=read special register."""
  return SfpuAlu(O.SFPMOV, imm, src, dest, mode)

def SFPABS(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise absolute value of `LReg[src]` into `LReg[dest]`: `mode=0` for two's-complement int32, `mode=1` for FP32."""
  return SfpuAlu(O.SFPABS, imm, src, dest, mode)

def SFPAND(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise 32-bit bitwise AND: `LReg[dest] = LReg[vb] & LReg[src]`, where `vb = imm & 15` if `mode & 1` (Blackhole 3-op) else `dest`."""
  return SfpuAlu(O.SFPAND, imm, src, dest, mode)

def SFPOR(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise 32-bit bitwise OR: `LReg[dest] = LReg[vb] | LReg[src]`, where `vb = imm & 15` if `mode & 1` (Blackhole 3-op) else `dest`."""
  return SfpuAlu(O.SFPOR, imm, src, dest, mode)

def SFPXOR(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise 32-bit bitwise XOR: `LReg[dest] = LReg[dest] ^ LReg[src]`."""
  return SfpuAlu(O.SFPXOR, imm, src, dest, mode)

def SFPNOT(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise 32-bit bitwise NOT: `LReg[dest] = ~LReg[src]`."""
  return SfpuAlu(O.SFPNOT, imm, src, dest, mode)

def SFPLZ(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise count leading zeros of `LReg[src]` into `LReg[dest]`; `mode` bits: 1=set CC if !=0, 2=mask sign bit, 3=complement CC."""
  return SfpuAlu(O.SFPLZ, imm, src, dest, mode)

def SFPSHFT(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise 32-bit shift (+left, -right); `mode` bits: 0=signed 12-bit `imm` (else `LReg[src]`), 1=arithmetic right shift, 2=shift `src` instead of `dest`."""
  return SfpuAlu(O.SFPSHFT, imm, src, dest, mode)

def SFPSHFT2(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Cross-lane shuffle or bitwise shift on the Round sub-unit; `mode`: 0=COPY4, 1=CHAINED_COPY4, 2=SHFLROR1+COPY4, 3=SHFLROR1, 4=SHFLSHR1, 5=SHFT_LREG (`VB=imm&15`)."""
  return SfpuAlu(O.SFPSHFT2, imm, src, dest, mode)

def SFPIADD(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise 32-bit integer add/sub + optional CC; `mode` bits 1:0: 0=`dest+src`, 1=`src+sext12(imm)`, 2=`src-dest`; bits 3:2: 0=CC(<0), 4=no CC, 8=CC(>=0)."""
  return SfpuAlu(O.SFPIADD, imm, src, dest, mode)

def SFPEXEXP(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Extract FP32 exponent from `LReg[src]` into `LReg[dest]`; `mode` bits: 0=raw 0..255 (else debiased -127..128), 1=set CC from sign, 3=complement CC."""
  return SfpuAlu(O.SFPEXEXP, imm, src, dest, mode)

def SFPEXMAN(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Extract 23-bit FP32 mantissa from `LReg[src]` into `LReg[dest]`; `mode=0` sets implicit bit 23 (`1`), `mode=1` zero-pads top 9 bits."""
  return SfpuAlu(O.SFPEXMAN, imm, src, dest, mode)

def SFPDIVP2(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Adjust FP32 exponent of `LReg[src]` into `LReg[dest]`: `mode=0` sets exponent to `imm`, `mode=1` adds signed `imm` (scales by `2^imm`)."""
  return SfpuAlu(O.SFPDIVP2, imm, src, dest, mode)

def SFPSETEXP(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Replace FP32 exponent of `LReg[src]` into `LReg[dest]` from `imm` (`mode & 1`) or `LReg[dest]` (`mode & 2` reads bits 30:23 instead of 7:0)."""
  return SfpuAlu(O.SFPSETEXP, imm, src, dest, mode)

def SFPSETMAN(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Replace FP32 mantissa of `LReg[src]` into `LReg[dest]` from 12-bit `imm` (`mode & 1`) or `LReg[dest]` (`mode=0`)."""
  return SfpuAlu(O.SFPSETMAN, imm, src, dest, mode)

def SFPSETSGN(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Replace FP32 sign bit of `LReg[src]` into `LReg[dest]` from `imm & 1` (`mode & 1`) or sign bit of `LReg[dest]` (`mode=0`)."""
  return SfpuAlu(O.SFPSETSGN, imm, src, dest, mode)

def SFPSWAP(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise swap or min/max between `LReg[dest]` and `LReg[src]`; `mode`: 0=swap, 1=dest=min/src=max, 2..8=subvector min/max, 9=dest=max/src=min."""
  return SfpuAlu(O.SFPSWAP, imm, src, dest, mode)

def SFPTRANSP(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Transpose 4x4 lane sub-blocks across `L0..L3` and across `L4..L7` (each LReg viewed as a 4x8 lane grid)."""
  return SfpuAlu(O.SFPTRANSP, imm, src, dest, mode)

def SFPENCC(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Enable/disable SFPU lane predication (`UseLaneFlagsForLaneEnable`) and set `LaneFlags`; `mode` bits: 0=EC, 1=EI (`imm` bit 0), 3=RI (`imm` bit 1)."""
  return SfpuAlu(O.SFPENCC, imm, src, dest, mode)

def SFPSETCC(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Set per-lane `LaneFlags` by comparing `LReg[src]` to zero; `mode`: 0=`<0`, 2=`!=0`, 4=`>=0`, 6=`==0`, bit 0=use `imm` bit 0, bit 3=clear flags."""
  return SfpuAlu(O.SFPSETCC, imm, src, dest, mode)

def SFPGT(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise sign-magnitude int32 compare `LReg[dest] > LReg[src]`; `mode` bits: 0=set CC, 1=mutate CC stack, 2=OR with stack, 3=write 0/1 to `LReg[dest]`."""
  return SfpuAlu(O.SFPGT, imm, src, dest, mode)

def SFPLE(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Lanewise sign-magnitude int32 compare `LReg[dest] <= LReg[src]`; `mode` bits: 0=set CC, 1=mutate CC stack, 2=OR with stack, 3=write 0/1 to `LReg[dest]`."""
  return SfpuAlu(O.SFPLE, imm, src, dest, mode)

def SFPPUSHC(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Push current per-lane predication masks (`LaneFlags` and enable) onto the SFPU conditional execution stack."""
  return SfpuAlu(O.SFPPUSHC, imm, src, dest, mode)

def SFPPOPC(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Pop (or peek/combine depending on `mode`) per-lane predication masks from the SFPU conditional execution stack."""
  return SfpuAlu(O.SFPPOPC, imm, src, dest, mode)

def SFPCOMPC(imm: int = 0, src: LReg | int = 0, dest: LReg | int = 0, mode: int = 0) -> SfpuAlu:
  """Invert `LaneFlags` for lanes enabled at the parent stack level (implements SIMT `else` branch)."""
  return SfpuAlu(O.SFPCOMPC, imm, src, dest, mode)

TENSIX: dict[int, type[Tensix]] = {
  O.NOP: NoArgs, O.TRNSPSRCB: NoArgs, O.SFPNOP: NoArgs,
  O.MOP: Mop, O.MOP_CFG: MopCfg, O.REPLAY: Replay,
  O.STALLWAIT: StallWait, O.SEMINIT: SemInit, O.SEMWAIT: SemWaitInst, O.SEMPOST: SemOp, O.SEMGET: SemOp,
  O.SETC16: SetC16, O.WRCFG: WrCfg, O.RDCFG: RdCfg, O.CFGSHIFTMASK: CfgShiftMask,
  O.RMWCIB0: RmwCib, O.RMWCIB1: RmwCib, O.RMWCIB2: RmwCib, O.RMWCIB3: RmwCib,
  O.SETDMAREG: SetDmaReg, O.SHIFTDMAREG: ShiftDmaReg,
  O.ADDDMAREG: DmaRegOp, O.SUBDMAREG: DmaRegOp, O.MULDMAREG: DmaRegOp,
  O.LOADIND: LoadInd, O.STOREIND: StoreInd, O.LOADREG: RegMem, O.STOREREG: RegMem,
  O.SETADC: SetAdc, O.SETADCXX: SetAdcXX, O.INCADCXY: IncAdcXY, O.INCADCZW: IncAdcZW,
  O.SETADCXY: AdcXY, O.ADDRCRXY: AdcXY, O.SETADCZW: AdcZW, O.ADDRCRZW: AdcZW,
  O.UNPACR: Unpacr, O.UNPACR_NOP: UnpacrNop, O.PACR: Pacr, O.XMOV: Xmov,
  O.MVMUL: MvMul, O.GAPOOL: Pool, O.GMPOOL: Pool, O.ELWADD: Elw, O.ELWSUB: Elw, O.ELWMUL: Elw,
  O.MOVA2D: MovSrcDst, O.MOVD2A: MovSrcDst, O.MOVD2B: MovSrcDst, O.MOVB2D: MovB2D, O.MOVB2A: MovB2A,
  O.ZEROACC: ZeroAcc, O.ZEROSRC: ZeroSrc, O.CLEARDVALID: ClearDvalid, O.SETRWC: SetRwc, O.INCRWC: IncRwc,
  O.SFPLOAD: SfpuMem, O.SFPSTORE: SfpuMem, O.SFPLOADMACRO: SfpuMem,
  O.SFPLOADI: SfpuLoadImm, O.SFPCONFIG: SfpuConfig,
  O.SFPMAD: SfpuMad, O.SFPADD: SfpuMad, O.SFPMUL: SfpuMad, O.SFPMUL24: SfpuMad,
  O.SFPADDI: SfpuImm16, O.SFPMULI: SfpuImm16, O.SFPLUT: SfpuLut, O.SFPLUTFP32: SfpuLutFp32,
  O.SFPCAST: SfpuCast, O.SFP_STOCH_RND: SfpuStochRnd,
  O.SFPARECIP: SfpuAlu, O.SFPMOV: SfpuAlu, O.SFPABS: SfpuAlu, O.SFPAND: SfpuAlu,
  O.SFPOR: SfpuAlu, O.SFPXOR: SfpuAlu, O.SFPNOT: SfpuAlu, O.SFPLZ: SfpuAlu,
  O.SFPSHFT: SfpuAlu, O.SFPSHFT2: SfpuAlu, O.SFPIADD: SfpuAlu,
  O.SFPEXEXP: SfpuAlu, O.SFPEXMAN: SfpuAlu, O.SFPDIVP2: SfpuAlu,
  O.SFPSETEXP: SfpuAlu, O.SFPSETMAN: SfpuAlu, O.SFPSETSGN: SfpuAlu,
  O.SFPSWAP: SfpuAlu, O.SFPTRANSP: SfpuAlu, O.SFPENCC: SfpuAlu, O.SFPSETCC: SfpuAlu,
  O.SFPGT: SfpuAlu, O.SFPLE: SfpuAlu, O.SFPPUSHC: SfpuAlu, O.SFPPOPC: SfpuAlu, O.SFPCOMPC: SfpuAlu,
}

def decode(w:int) -> Tensix | None:
  """Decode an unrotated 32-bit Tensix instruction word into its `Tensix` subclass, or `None` if invalid."""
  if (cls := TENSIX.get(w >> 24)) is None or w & ~cls._valid_mask & 0xFFFFFFFF: return None
  return int.__new__(cls, w)

def inline(w:int) -> int:
  """Rotate an unrotated 32-bit Tensix word left by 2 bits for inline TRISC RV32I instruction-stream encoding."""
  return (w << 2 | w >> 30) & 0xFFFFFFFF

def outline(w:int) -> int:
  """Rotate an inline-encoded Tensix word right by 2 bits back to standard unrotated `INSTRN_BUF`/`MOP_CFG` layout."""
  return (w >> 2 | w << 30) & 0xFFFFFFFF

MOP_CFG_WORDS, MOP_MAX, REPLAY_LEN = 9, 1023, 32
BAD_MOP_OPS = frozenset({O.MOP, O.MOP_CFG, O.REPLAY})
_MOP_NOP = int(NOP())

# ---- Pure ISA helpers: SFPU hazards, MOP Template 1, REPLAY ----

def needs_sfp_nop(prev:Tensix, curr:Tensix) -> bool:
  """Return True iff `curr` needs an `SFPNOP` after `prev` (2-cycle MAD scoreboard blind spot or post-`SFPCONFIG` hazard)."""
  if curr >> 24 == O.SFPNOP: return False
  if prev.sfpu_post_nop: return True
  late = prev.lreg_late_writes
  return bool(late and late & curr.lreg_unchecked_reads)

def insert_sfp_nops(insns:list[Tensix] | tuple[Tensix, ...], cyclic:bool=False) -> list[Tensix]:
  """Insert `SFPNOP` instructions wherever consecutive SFPU ops trigger a Blackhole pipeline hazard (`cyclic=True` checks wrap-around)."""
  out: list[Tensix] = []
  first = prev = None
  for w in insns:
    if w.is_sfpu:
      if first is None: first = w
      if prev is not None and needs_sfp_nop(prev, w): out.append(SFPNOP())
      prev = w
    elif isinstance(w, StallWait) and (w.wait & Wait.SFPU): prev = None
    out.append(w)
  if cyclic and prev is not None and first is not None and needs_sfp_nop(prev, first): out.append(SFPNOP())
  return out

def mop_cfg_t1(outer:int, inner:int, loop:int, ends:tuple[int, ...]=(), start:int|None=None,
               loop1:int|None=None, l0_last:int|None=None, l1_last:int|None=None) -> tuple[int, ...]:
  """Build the 9-word `MOP_CFG` MMIO payload for MOP Template 1 nested loops (`outer` x `inner`, optional `start`/`loop1`/`ends`/last overrides)."""
  if not (1 <= outer <= MOP_MAX and 1 <= inner <= MOP_MAX): raise ValueError(f"MOP counts ({outer}, {inner}) out of [1, {MOP_MAX}]")
  st = _MOP_NOP if start is None else int(start)
  l1 = _MOP_NOP if loop1 is None else int(loop1)
  e0 = int(ends[0]) if len(ends) > 0 else _MOP_NOP
  e1 = int(ends[1]) if len(ends) > 1 else _MOP_NOP
  last_d = int(loop) if l1 == _MOP_NOP else l1
  return (outer, inner, st, e0, e1, int(loop), l1, last_d if l0_last is None else int(l0_last), last_d if l1_last is None else int(l1_last))

def replay_record(insns:list[Tensix] | tuple[Tensix, ...], start:int=0, execute:bool=False) -> list[Tensix]:
  """Prepend `REPLAY(start, len(insns), execute, record=1)` to record `insns` into replay buffer slots `[start, start + len(insns))`."""
  if not (1 <= len(insns) and start + len(insns) <= REPLAY_LEN):
    raise ValueError(f"REPLAY({start}, {len(insns)}) does not fit {REPLAY_LEN}-slot buffer")
  return [REPLAY(start=start, length=len(insns), execute=int(execute), record=1), *insns]

def replay_exec(length:int, start:int=0) -> Replay:
  """Return a `REPLAY` instruction that plays back `length` recorded instructions starting at replay buffer slot `start`."""
  return REPLAY(start=start, length=length, execute=0, record=0)
