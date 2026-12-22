# flake8: noqa: E702
# allow semicolons to put multiple fields on one line
from enum import Enum, IntEnum, IntFlag
from functools import partial
from typing import Any, dataclass_transform

# ---- Bitfield DSL: one Inst subclass per encoding, fields declared as `name: type = bits[hi:lo]` ----

class BitField:
  enum: type[Enum] | None = None
  def __init__(self, hi:int, lo:int): self.hi, self.lo, self.mask = hi, lo, (1 << (hi - lo + 1)) - 1
  def __set_name__(self, owner, name:str): self.name = name
  def encode(self, v:int) -> int:
    if not 0 <= v <= self.mask: raise ValueError(f"{self.name}={v} does not fit {self.hi - self.lo + 1} bits")
    return v << self.lo
  def decode(self, w:int) -> int: return w >> self.lo & self.mask
  def __get__(self, obj, objtype=None):
    if obj is None: return self
    v = int(obj) >> self.lo & self.mask
    if (e := self.enum) is None: return v
    if (m := e._value2member_map_.get(v)) is not None: return m
    try: return e(v)
    except ValueError: return v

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
  _hidden: tuple[str, ...] = ()
  def __init_subclass__(cls):
    own = [f for f in cls.__dict__.values() if isinstance(f, BitField)]
    for f in own:
      t = cls.__annotations__.get(f.name)
      f.enum = next((a for a in getattr(t, "__args__", (t,)) if isinstance(a, type) and issubclass(a, Enum)), None)
    cls._fields = cls._fields + tuple(own)
  def __new__(cls, *args, **kwargs):
    names = [f.name for f in cls._fields]
    if len(args) > len(names): raise TypeError(f"{cls.__name__} takes at most {len(names)} fields")
    vals = dict(zip(names, args))
    for k, v in kwargs.items():
      if k not in names or k in vals: raise TypeError(f"{cls.__name__}: unexpected or repeated field {k!r}")
      vals[k] = v
    return super().__new__(cls, sum(f.encode(int(vals.get(f.name, 0))) for f in cls._fields))
  def __getnewargs__(self): return tuple(getattr(self, f.name) for f in self._fields)
  def replace(self, **kwargs): return type(self)(**{f.name: getattr(self, f.name) for f in self._fields} | kwargs)
  def fields(self) -> dict[str, Any]: return {f.name: getattr(self, f.name) for f in self._fields}
  def __repr__(self):
    args = ", ".join(f"{k}={_enum_repr(v) if isinstance(v, Enum) else v}" for k, v in self.fields().items() if v and k not in self._hidden)
    return f"{self.name}({args})"
  @property
  def name(self) -> str: return type(self).__name__

# descriptions of every instruction and field are in boop-docs isa/index.html

# ---- Tensix: field values ----

class _NamedEnum(IntEnum): __repr__ = _enum_repr
class _NamedFlag(IntFlag): __repr__ = _enum_repr

class Stall(_NamedFlag):
  TDMA, SYNC, PACK, UNPACK, XMOV, THCON, MATH, CFG, SFPU = (1 << x for x in range(9))
  THREAD = 0x1FF

class Wait(_NamedFlag):
  THCON, UNPACK0, UNPACK1, PACK0, MATH, SRCA_CLR, SRCB_CLR, SRCA_VLD, SRCB_VLD, XMOV, TRISC_CFG, SFPU, CFGEXU = (1 << x for x in range(13))

class SemWait(_NamedEnum): STALL_ON_ZERO, STALL_ON_MAX = 1, 2

class Adc(_NamedFlag): UNPACK0, UNPACK1, PACK = 1, 2, 4

class LReg(_NamedEnum):
  L0, L1, L2, L3, L4, L5, L6, L7 = range(8)
  CONST_0_8373, ZERO, ONE = 8, 9, 10
  NEG_ONE, CONFIG0, CONFIG1, CONFIG2 = 11, 12, 13, 14
  LANE_X2, LOAD_MACRO = 15, 16

class SfpuFormat(_NamedEnum):
  SRCB = DEFAULT = 0
  FP16, BF16, FP32, INT32 = range(1, 5)
  INT8, UINT16, HI16, INT16, LO16 = range(5, 10)
  INT32_ALL, ZERO = 10, 11
  LO16_ONLY, HI16_ONLY = 14, 15

class LoadImm(_NamedEnum): FLOATB, FLOATA, USHORT, SHORT, UPPER, LOWER = 0, 1, 2, 4, 8, 10

class Broadcast(_NamedEnum): NONE, COLUMN, ROW, SCALAR = range(4)

class SfpuSubunit(_NamedEnum): LOAD, SIMPLE, MAD, ROUND, STORE = range(5)

class TensixOp(_NamedEnum):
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
  def writes_shared_cfg(self) -> bool: return _SHARED_CFG_TBL[self >> 24]
  @property
  def writes_cfg(self) -> bool: return _WRITES_CFG_TBL[self >> 24]
  @property
  def modifies_rwc(self) -> bool: return _MOD_RWC_TBL[self >> 24]
  @property
  def stall_block(self) -> Stall: return _STALL_BLOCK_TBL[self >> 24]
  @property
  def cfg_post_nops(self) -> int: return 2 if (self >> 24) == 0xB0 else 0
  @property
  def sfpu_subunit(self) -> SfpuSubunit | None: return _SUBUNIT_TBL[self >> 24]
  @property
  def sfpu_latency(self) -> int:
    """SFPU execution/write latency in cycles (BlackholeA0 ISA)."""
    b = self >> 24
    if not _IS_SFPU_TBL[b]: return 0
    if _SUBUNIT_TBL[b] is SfpuSubunit.MAD or b == 0x92: return 2
    if b == 0x94 and int(getattr(self, "mode", 0)) in (2, 3, 4): return 2
    return 1
  @property
  def sfpu_post_nop(self) -> bool: return False
  @property
  def lreg_writes(self) -> int: return 0
  @property
  def lreg_late_writes(self) -> int:
    """Bitmask of LRegs written 1 cycle late (2-cycle MAD-subunit writers subject to scoreboard blind spots)."""
    return (self.lreg_writes & 0xFF) if self.sfpu_subunit is SfpuSubunit.MAD else 0
  @property
  def lreg_unchecked_reads(self) -> int:
    """Bitmask of LRegs read without hardware automatic stalling (BlackholeA0 SFPMAD.md errata)."""
    return 0
  def check_hw(self) -> str | None:
    """Per-instruction static Blackhole hardware field validation; returns error string or None."""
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
class SemInit(Tensix): max: int = bits[23:20]; init: int = bits[19:16]; sems: int = bits[15:2]
class SemOp(Tensix): sems: int = bits[23:2]
class SemWaitInst(Tensix): stall: Stall | int = bits[23:15]; sems: int = bits[14:2]; cond: SemWait | int = bits[1:0]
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
  release: int = bits[23:22]; single_row: int = bits[21:19]; addr_mod: int = bits[18:14]; dst: int = bits[13:0]
  def check_hw(self) -> str | None: return f"MVMUL dst={self.dst} out of [0, 256)" if self.dst >= 256 else None
class Elw(Tensix):
  release: int = bits[23:22]; accumulate: int = bits[21:21]; broadcast: Broadcast | int = bits[20:19]; addr_mod: int = bits[18:14]
  dst: int = bits[13:0]
  def check_hw(self) -> str | None: return f"{self.name} dst={self.dst} out of [0, 256)" if self.dst >= 256 else None
class Pool(Tensix):
  release: int = bits[23:22]; mode: int = bits[21:19]; addr_mod: int = bits[18:15]; index: int = bits[14:14]; dst: int = bits[13:0]
  def check_hw(self) -> str | None: return f"{self.name} dst={self.dst} out of [0, 256)" if self.dst >= 256 else None
class MovSrcDst(Tensix):
  lo16: int = bits[23:23]; src: int = bits[22:17]; addr_mod: int = bits[16:14]; rows: int = bits[13:12]; dst: int = bits[11:0]
  def check_hw(self) -> str | None:
    return f"{self.name} dst={self.dst} out of [0, 256)" if self.op is TensixOp.MOVA2D and self.dst >= 256 else None
class MovB2D(Tensix):
  lo16: int = bits[23:23]; src: int = bits[22:17]; addr_mod: int = bits[16:14]; mode: int = bits[13:11]; dst: int = bits[10:0]
  def check_hw(self) -> str | None: return f"MOVB2D dst={self.dst} out of [0, 256)" if self.dst >= 256 else None
class MovB2A(Tensix): srca: int = bits[23:17]; addr_mod: int = bits[16:14]; rows: int = bits[13:12]; srcb: int = bits[11:0]
class ZeroAcc(Tensix):
  mode: int = bits[23:19]; fp32: int = bits[18:18]; set_defined: int = bits[17:17]; addr_mod: int = bits[16:14]; where: int = bits[13:0]
  def check_hw(self) -> str | None:
    return f"ZEROACC face={self.where} out of [0, 16)" if self.mode == 1 and self.where >= 16 else None
class ZeroSrc(Tensix): neg_inf: int = bits[23:4]; math_bank: int = bits[3:3]; both_banks: int = bits[2:2]; srcs: int = bits[1:0]
class ClearDvalid(Tensix): release: int = bits[23:22]; reset: int = bits[21:0]
class SetRwc(Tensix):
  release: int = bits[23:22]; cr: int = bits[21:18]; dst: int = bits[17:14]; srcb: int = bits[13:10]; srca: int = bits[9:6]; mask: int = bits[5:0]
class IncRwc(Tensix): cr: int = bits[23:18]; dst: int = bits[17:14]; srcb: int = bits[13:10]; srca: int = bits[9:6]
# SFPU (vector unit); register operands are LReg numbers
class SfpuMem(Tensix):
  lreg: LReg | int = bits[23:20]; format: SfpuFormat | int = bits[19:16]; addr_mod: int = bits[15:13]; addr: int = bits[12:0]
  @property
  def lreg_writes(self) -> int: return 0 if self.op is TensixOp.SFPSTORE else (1 << int(self.lreg))
  @property
  def lreg_unchecked_reads(self) -> int:
    return (1 << int(self.lreg)) if self.op is TensixOp.SFPLOAD and int(self.format) in (SfpuFormat.LO16_ONLY, SfpuFormat.HI16_ONLY) else 0
  def check_hw(self) -> str | None:
    if self.addr >= 1024: return f"{self.name} Dst addr={self.addr} out of [0, 1024)"
    return None
class SfpuLoadImm(Tensix):
  lreg: LReg | int = bits[23:20]; mode: LoadImm | int = bits[19:16]; imm: int = bits[15:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.lreg)
  @property
  def lreg_unchecked_reads(self) -> int:
    return (1 << int(self.lreg)) if int(self.mode) in (LoadImm.UPPER, LoadImm.LOWER) else 0
class SfpuConfig(Tensix):
  imm: int = bits[23:8]; target: int = bits[7:4]; mode: int = bits[3:0]
  @property
  def sfpu_post_nop(self) -> bool: return self.target <= 8 or self.target == 15
  @property
  def lreg_unchecked_reads(self) -> int: return 1 if (self.target < 4 or not (self.mode & 1)) else 0
  def check_hw(self) -> str | None:
    return f"SFPCONFIG unsupported target={self.target}" if self.target in (9, 10) else None
class SfpuMad(Tensix):
  a: LReg | int = bits[23:16]; b: LReg | int = bits[15:12]; c: LReg | int = bits[11:8]; dest: LReg | int = bits[7:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.dest)
class SfpuImm16(Tensix):
  imm: int = bits[23:8]; dest: LReg | int = bits[7:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.dest)
class SfpuLut(Tensix):
  lreg: LReg | int = bits[23:20]; mode: int = bits[19:16]; addr: int = bits[15:0]
  @property
  def lreg_writes(self) -> int: return 1 << 3
class SfpuLutFp32(Tensix):
  dest: int = bits[23:4]; mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << (self.dest & 15)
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
class SfpuStochRnd(Tensix):
  rounding: int = bits[23:21]; imm: int = bits[20:16]; b: LReg | int = bits[15:12]; src: LReg | int = bits[11:8]; dest: LReg | int = bits[7:4]
  mode: int = bits[3:0]
  @property
  def lreg_writes(self) -> int: return 1 << int(self.dest)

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
_OP_BY_BYTE = tuple(TensixOp._value2member_map_.get(i) for i in range(256))
_NAME_TBL = tuple(op.name if op is not None else f"op{i:#x}" for i, op in enumerate(_OP_BY_BYTE))
_IS_SFPU_TBL = tuple(op is not None and 0x70 <= i <= 0x99 for i, op in enumerate(_OP_BY_BYTE))
_UNIT_TBL = tuple(
  Wait.SFPU if _IS_SFPU_TBL[i] else Wait.MATH if op in _MATH_UNIT_OPS else Wait.THCON if op in _THCON_UNIT_OPS else
  Wait.XMOV if op is O.XMOV else Wait(0) for i, op in enumerate(_OP_BY_BYTE))
_SHARED_CFG_TBL = tuple(op in _SHARED_CFG_OPS for op in _OP_BY_BYTE)
_WRITES_CFG_TBL = tuple(op in _SHARED_CFG_OPS or op is O.SETC16 for op in _OP_BY_BYTE)
_MOD_RWC_TBL = tuple(op in (O.SETRWC, O.INCRWC) for op in _OP_BY_BYTE)
_STALL_BLOCK_TBL = tuple(
  Stall.THREAD if op in (O.STALLWAIT, O.SEMWAIT) else Stall(0) if op is O.NOP else Stall.SFPU if _IS_SFPU_TBL[i] else
  Stall.MATH if op in _MATH_UNIT_OPS or op in (O.SETRWC, O.INCRWC, O.CLEARDVALID) else
  Stall.CFG if _WRITES_CFG_TBL[i] or op is O.RDCFG else Stall.SYNC if op in (O.SEMINIT, O.SEMPOST, O.SEMGET) else
  (Stall.TDMA | Stall.THCON) if op in _THCON_UNIT_OPS else (Stall.TDMA | Stall.XMOV) if op is O.XMOV else
  Stall.TDMA if op in _ADC_OPS else Stall(0) for i, op in enumerate(_OP_BY_BYTE))
_SUBUNIT_TBL = tuple(_SFPU_SUBUNIT.get(op) if op is not None else None for op in _OP_BY_BYTE)
NOP, TRNSPSRCB, SFPNOP = partial(NoArgs, O.NOP), partial(NoArgs, O.TRNSPSRCB), partial(NoArgs, O.SFPNOP)
MOP, MOP_CFG, REPLAY = partial(Mop, O.MOP), partial(MopCfg, O.MOP_CFG), partial(Replay, O.REPLAY)
STALLWAIT, SEMINIT, SEMWAIT = partial(StallWait, O.STALLWAIT), partial(SemInit, O.SEMINIT), partial(SemWaitInst, O.SEMWAIT)
SEMPOST, SEMGET = partial(SemOp, O.SEMPOST), partial(SemOp, O.SEMGET)
SETC16, WRCFG, RDCFG = partial(SetC16, O.SETC16), partial(WrCfg, O.WRCFG), partial(RdCfg, O.RDCFG)
CFGSHIFTMASK = partial(CfgShiftMask, O.CFGSHIFTMASK)
RMWCIB0, RMWCIB1, RMWCIB2, RMWCIB3 = partial(RmwCib, O.RMWCIB0), partial(RmwCib, O.RMWCIB1), partial(RmwCib, O.RMWCIB2), partial(RmwCib, O.RMWCIB3)
SETDMAREG, SHIFTDMAREG = partial(SetDmaReg, O.SETDMAREG), partial(ShiftDmaReg, O.SHIFTDMAREG)
ADDDMAREG, SUBDMAREG, MULDMAREG = partial(DmaRegOp, O.ADDDMAREG), partial(DmaRegOp, O.SUBDMAREG), partial(DmaRegOp, O.MULDMAREG)
LOADIND, STOREIND = partial(LoadInd, O.LOADIND), partial(StoreInd, O.STOREIND)
LOADREG, STOREREG = partial(RegMem, O.LOADREG), partial(RegMem, O.STOREREG)
SETADC, SETADCXX = partial(SetAdc, O.SETADC), partial(SetAdcXX, O.SETADCXX)
INCADCXY, INCADCZW = partial(IncAdcXY, O.INCADCXY), partial(IncAdcZW, O.INCADCZW)
SETADCXY, ADDRCRXY = partial(AdcXY, O.SETADCXY), partial(AdcXY, O.ADDRCRXY)
SETADCZW, ADDRCRZW = partial(AdcZW, O.SETADCZW), partial(AdcZW, O.ADDRCRZW)
UNPACR, UNPACR_NOP, PACR, XMOV = partial(Unpacr, O.UNPACR), partial(UnpacrNop, O.UNPACR_NOP), partial(Pacr, O.PACR), partial(Xmov, O.XMOV)
MVMUL, GAPOOL, GMPOOL = partial(MvMul, O.MVMUL), partial(Pool, O.GAPOOL), partial(Pool, O.GMPOOL)
ELWADD, ELWSUB, ELWMUL = partial(Elw, O.ELWADD), partial(Elw, O.ELWSUB), partial(Elw, O.ELWMUL)
MOVA2D, MOVD2A, MOVD2B = partial(MovSrcDst, O.MOVA2D), partial(MovSrcDst, O.MOVD2A), partial(MovSrcDst, O.MOVD2B)
MOVB2D, MOVB2A = partial(MovB2D, O.MOVB2D), partial(MovB2A, O.MOVB2A)
ZEROACC, ZEROSRC, CLEARDVALID = partial(ZeroAcc, O.ZEROACC), partial(ZeroSrc, O.ZEROSRC), partial(ClearDvalid, O.CLEARDVALID)
SETRWC, INCRWC = partial(SetRwc, O.SETRWC), partial(IncRwc, O.INCRWC)
SFPLOAD, SFPSTORE, SFPLOADMACRO = partial(SfpuMem, O.SFPLOAD), partial(SfpuMem, O.SFPSTORE), partial(SfpuMem, O.SFPLOADMACRO)
SFPLOADI, SFPCONFIG = partial(SfpuLoadImm, O.SFPLOADI), partial(SfpuConfig, O.SFPCONFIG)
SFPMAD, SFPADD, SFPMUL, SFPMUL24 = partial(SfpuMad, O.SFPMAD), partial(SfpuMad, O.SFPADD), partial(SfpuMad, O.SFPMUL), partial(SfpuMad, O.SFPMUL24)
SFPADDI, SFPMULI = partial(SfpuImm16, O.SFPADDI), partial(SfpuImm16, O.SFPMULI)
SFPLUT, SFPLUTFP32 = partial(SfpuLut, O.SFPLUT), partial(SfpuLutFp32, O.SFPLUTFP32)
SFPCAST, SFP_STOCH_RND = partial(SfpuCast, O.SFPCAST), partial(SfpuStochRnd, O.SFP_STOCH_RND)
SFPARECIP, SFPMOV, SFPABS, SFPAND = partial(SfpuAlu, O.SFPARECIP), partial(SfpuAlu, O.SFPMOV), partial(SfpuAlu, O.SFPABS), partial(SfpuAlu, O.SFPAND)
SFPOR, SFPXOR, SFPNOT, SFPLZ = partial(SfpuAlu, O.SFPOR), partial(SfpuAlu, O.SFPXOR), partial(SfpuAlu, O.SFPNOT), partial(SfpuAlu, O.SFPLZ)
SFPSHFT, SFPSHFT2, SFPIADD = partial(SfpuAlu, O.SFPSHFT), partial(SfpuAlu, O.SFPSHFT2), partial(SfpuAlu, O.SFPIADD)
SFPEXEXP, SFPEXMAN, SFPDIVP2 = partial(SfpuAlu, O.SFPEXEXP), partial(SfpuAlu, O.SFPEXMAN), partial(SfpuAlu, O.SFPDIVP2)
SFPSETEXP, SFPSETMAN, SFPSETSGN = partial(SfpuAlu, O.SFPSETEXP), partial(SfpuAlu, O.SFPSETMAN), partial(SfpuAlu, O.SFPSETSGN)
SFPSWAP, SFPTRANSP = partial(SfpuAlu, O.SFPSWAP), partial(SfpuAlu, O.SFPTRANSP)
SFPENCC, SFPSETCC = partial(SfpuAlu, O.SFPENCC), partial(SfpuAlu, O.SFPSETCC)
SFPGT, SFPLE = partial(SfpuAlu, O.SFPGT), partial(SfpuAlu, O.SFPLE)
SFPPUSHC, SFPPOPC, SFPCOMPC = partial(SfpuAlu, O.SFPPUSHC), partial(SfpuAlu, O.SFPPOPC), partial(SfpuAlu, O.SFPCOMPC)

TENSIX: dict[int, type[Tensix]] = {f.args[0]: f.func for f in dict(globals()).values()
                                   if isinstance(f, partial) and isinstance(f.func, type) and issubclass(f.func, Tensix)}

def decode(w:int) -> Tensix | None:
  # an unrotated Tensix word, or None if it isn't one we encode (unknown opcode or stray bits)
  if (cls := TENSIX.get(w >> 24)) is None or w & ~sum(f.mask << f.lo for f in cls._fields) & 0xFFFFFFFF: return None
  return int.__new__(cls, w)

def inline(w:int) -> int: return (w << 2 | w >> 30) & 0xFFFFFFFF  # as stored in a TRISC instruction stream

def outline(w:int) -> int: return (w >> 2 | w << 30) & 0xFFFFFFFF

MOP_CFG_WORDS, MOP_MAX, REPLAY_LEN = 9, 1023, 32
BAD_MOP_OPS = frozenset({O.MOP, O.MOP_CFG, O.REPLAY})
_MOP_NOP = int(NOP())

# ---- Pure-Python ISA templates (no UOps): SFPU hazards, MOP Template 1, REPLAY, SFPLOADMACRO ----

def needs_sfp_nop(prev:Tensix, curr:Tensix) -> bool:
  """True iff `curr` needs an SFPNOP after `prev` (2-cycle MAD scoreboard blind spot or post-SFPCONFIG hazard)."""
  if curr.op is O.SFPNOP: return False
  return prev.sfpu_post_nop or bool(prev.lreg_late_writes & curr.lreg_unchecked_reads)

def insert_sfp_nops(insns:list[Tensix]|tuple[Tensix, ...], cyclic:bool=False) -> list[Tensix]:
  """Insert required SFPNOPs into a straight-line (or cyclic loop/MOP) Tensix sequence."""
  out: list[Tensix] = []
  first: Tensix|None = None
  prev: Tensix|None = None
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
  """Build the 9-word MOP_CFG block for Blackhole MOP Template 1 (2D nested loop)."""
  if not (1 <= outer <= MOP_MAX and 1 <= inner <= MOP_MAX): raise ValueError(f"MOP counts ({outer}, {inner}) out of [1, {MOP_MAX}]")
  st = _MOP_NOP if start is None else int(start)
  l1 = _MOP_NOP if loop1 is None else int(loop1)
  e0 = int(ends[0]) if len(ends) > 0 else _MOP_NOP
  e1 = int(ends[1]) if len(ends) > 1 else _MOP_NOP
  last_d = int(loop) if l1 == _MOP_NOP else l1
  return (outer, inner, st, e0, e1, int(loop), l1, last_d if l0_last is None else int(l0_last), last_d if l1_last is None else int(l1_last))

def replay_record(insns:list[Tensix]|tuple[Tensix, ...], start:int=0, execute:bool=False) -> list[Tensix]:
  """Emit REPLAY record header + body instructions into the per-thread 32-slot replay buffer."""
  if not (1 <= len(insns) and start + len(insns) <= REPLAY_LEN):
    raise ValueError(f"REPLAY({start}, {len(insns)}) does not fit {REPLAY_LEN}-slot buffer")
  return [REPLAY(start=start, length=len(insns), execute=int(execute), record=1), *insns]

def replay_exec(length:int, start:int=0) -> Tensix: return REPLAY(start=start, length=length, execute=0, record=0)

def mop_repeat_words(n:int, body:list[Tensix]|tuple[Tensix, ...], replay_start:int=0) -> tuple[tuple[int, ...]|None, list[Tensix], list[Tensix]]:
  """Lower `n` repetitions of constant Tensix words `body` to `(mop_cfg9, replay_setup, exec_words)`.
  Inserts SFPU NOPs (including loop backedge) automatically. Falls back to inline unroll when MOP doesn't fit or doesn't save words."""
  if not body or n <= 0: return None, [], []
  fixed = insert_sfp_nops(body, cyclic=n > 1) if any(w.is_sfpu for w in body) else list(body)
  if n == 1 or len(fixed) * n < 4 or n > MOP_MAX or len(fixed) > REPLAY_LEN + 1 or any(w.op in BAD_MOP_OPS for w in fixed):
    return None, [], fixed * n
  if len(fixed) == 1: return mop_cfg_t1(1, n, int(fixed[0])), [], [MOP(template=1)]
  if len(fixed) == 2: return mop_cfg_t1(1, n, int(fixed[0]), loop1=int(fixed[1])), [], [MOP(template=1)]
  rec = fixed[:-1]
  cfg9 = mop_cfg_t1(n, 1, int(fixed[-1]), start=int(replay_exec(len(rec), replay_start)))
  return cfg9, replay_record(rec, start=replay_start), [MOP(template=1)]

def sfpmacro_setup(seqs:list[tuple[tuple[int, int, Tensix, int, bool], ...]]|tuple[tuple[tuple[int, int, Tensix, int, bool], ...], ...],
                   fmt_ld:SfpuFormat, fmt_st:SfpuFormat, use_l16:bool, paired:bool=False) -> list[Tensix]|None:
  """Encode 1..4 SFPLOADMACRO sequences (up to 4 templates total) into pure Tensix setup words (including target=8 enable), else None.
  Each stage is `(subunit 0=Simple/1=MAD/2=Round, use_vb, template_insn, latency, is_swap)`."""
  if len(seqs) > 4 or sum(len(s) for s in seqs) > 4: return None
  setup: list[Tensix] = []
  t = 0
  for m, stages in enumerate(seqs):
    seq_val, delay = 0, 2 if paired and (m & 1) else 0
    for idx_s, (su, use_vb, tmpl, lat, is_sw) in enumerate(stages):
      if is_sw:
        if t > 2: return None  # LReg[12..14] writable via SFPCONFIG; LReg[15] is read-only LANE_X2
        setup += [SFPLOADI(lreg=0, mode=LoadImm.FLOATB, imm={9: 0x0000, 10: 0x3F80, 11: 0xBF80}[tmpl.imm]),
                  SFPCONFIG(imm=0, target=12 + t, mode=0)]
        tmpl = tmpl.replace(imm=0)
      setup.append(tmpl.replace(dest=12 + t))
      seq_val |= ((use_vb << 7) | (0x40 if idx_s == len(stages) - 1 and use_l16 and not is_sw else 0) | (delay << 3) | (4 + t)) << (8 * su)
      delay, t = delay + lat, t + 1
    if delay > 4: return None  # keep 3 + store_delay <= 7 cycles (Dst half-lock protection)
    if not paired or (m & 1): seq_val |= ((0x40 if use_l16 else 0) | (delay << 3) | 3) << 24
    setup += [SFPLOADI(lreg=0, mode=LoadImm.UPPER, imm=(seq_val >> 16) & 0xFFFF),
              SFPLOADI(lreg=0, mode=LoadImm.LOWER, imm=seq_val & 0xFFFF), SFPCONFIG(imm=0, target=4 + m, mode=0)]
  mask = ((1 << len(seqs)) - 1) if fmt_ld == fmt_st else 0
  mod0 = 0 if fmt_ld == fmt_st else int(fmt_st)
  setup.append(SFPCONFIG(imm=(mask << 4) | mod0, target=8, mode=1))
  return setup
