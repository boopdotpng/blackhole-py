from __future__ import annotations
import math, struct
from dataclasses import dataclass
from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes
from .lane import GELU_LUT, SIG_LUT, SILU_LUT, TANH_LUT, lut6_regs

def bits(v, dtype: DType) -> int:
  return struct.unpack("<I", struct.pack("<f", float(v)))[0] if dtypes.is_float(dtype) else int(v) & 0xFFFFFFFF

def loadi(reg: int, v: int) -> list[tt.Tensix]:
  m = tt.LoadImm
  v &= 0xFFFFFFFF
  if v & 0xFFFF == 0: return [tt.SFPLOADI(lreg=reg, mode=m.FLOATB, imm=v >> 16)]
  if v <= 0xFFFF: return [tt.SFPLOADI(lreg=reg, mode=m.USHORT, imm=v)]
  if v >= 0xFFFF8000: return [tt.SFPLOADI(lreg=reg, mode=m.SHORT, imm=v & 0xFFFF)]
  return [tt.SFPLOADI(lreg=reg, mode=m.UPPER, imm=v >> 16), tt.SFPLOADI(lreg=reg, mode=m.LOWER, imm=v & 0xFFFF)]

# SFPLOADMACRO resource contracts: (open_lregs_needed, fixed_clobbered_lregs)
_LUT6 = frozenset({0, 1, 2, 3, 4, 5, 6})
SFPU_MACRO_OPS: dict[str, tuple[int, frozenset[int]]] = {
  "recip_fast": (1, frozenset({16})),
  "tanh_fast": (0, _LUT6 | {16}),
  "sigmoid_fast": (0, _LUT6 | {12, 16}),
  "silu_fast": (0, _LUT6 | {7, 12, 16}),
  "gelu_fast": (0, _LUT6 | {7, 12, 16}),
  "exp_fast": (4, frozenset({12, 13, 14, 16})),
  "exp2_fast": (4, frozenset({12, 13, 14, 16})),
}

_LUT_MAD = {
  "sigmoid_fast": (SIG_LUT, 7, 3, tt.LReg.ONE, 12),
  "silu_fast": (SILU_LUT, 3, 7, 12, 7),
  "gelu_fast": (GELU_LUT, 2, 7, 12, 7),
}

def _lm(seq: int, vd: int, addr: int) -> int:
  return int(tt.SFPLOADMACRO(lreg=(seq << 2) | (vd & 3), format=0, addr_mod=0, addr=addr | ((vd >> 2) & 1)))

def _lut_setup(lut: tuple[tuple[float, ...], tuple[float, ...]], with_half: bool = False) -> tuple[int, ...]:
  pre = [*loadi(0, bits(0.5, dtypes.float32)), tt.SFPCONFIG(target=12), tt.SFPNOP()] if with_half else []
  return tuple(int(w) for w in [*pre, *(w for r, v in lut6_regs(*lut).items() for w in loadi(r, v))])

@dataclass(frozen=True, slots=True)
class SfpSeq:
  simple: tuple[int, ...] | None = None
  mad: tuple[int, ...] | None = None
  round: tuple[int, ...] | None = None
  store: tuple[int, ...] | None = None

@dataclass(frozen=True, slots=True)
class SfpMacro:
  words: tuple[int, ...]
  templates: tuple[int, ...]
  seqs: tuple[SfpSeq, ...]
  setup: tuple[int, ...]
  span: int = 1

def sfpu_macro_for(op: str, rows: int, avoid: frozenset[int] = frozenset()) -> SfpMacro | None:
  if op not in SFPU_MACRO_OPS or 0 in avoid: return None
  open_lregs, clobbers = SFPU_MACRO_OPS[op]
  if avoid & clobbers: return None
  free = [r for r in range(8) if r not in avoid and r not in clobbers]
  if len(free) < open_lregs: return None
  match op:
    case "recip_fast":
      return SfpMacro(
        (_lm(0, free[0], 0),), (int(tt.SFPARECIP(src=0, dest=12, mode=0)),),
        (SfpSeq(simple=(0, 0, 0x40), store=(1, 0x40)),), (),
      )
    case "tanh_fast":
      return SfpMacro(
        (_lm(0, 3, 0),), (int(tt.SFPLUTFP32(dest=12, mode=6)),),
        (SfpSeq(mad=(0, 0, 0x40), store=(2, 0x40)),), _lut_setup(TANH_LUT),
      )
    case "sigmoid_fast" | "silu_fast" | "gelu_fast":
      lut, mode, lut_d, mad_a, mad_c = _LUT_MAD[op]
      return SfpMacro(
        (_lm(0, 3, 0), int(tt.SFPLUTFP32(dest=lut_d, mode=mode)), int(tt.SFPNOP())),
        (int(tt.SFPMAD(a=mad_a, b=0, c=mad_c, dest=12, mode=0)),),
        (SfpSeq(mad=(0, 2, 0xC0), store=(4, 0x40)),), _lut_setup(lut, True),
      )
    case "exp_fast" | "exp2_fast" if rows == 16:
      regs = free[:4]
      scale = (256.0 / math.log(2.0)) if op == "exp_fast" else 256.0
      bias, lo_clamp = 127.0 * 256.0 - 11.181640625, (-87.9 if op == "exp_fast" else -126.9)
      setup = tuple(int(w) for w in [
        *loadi(0, bits(scale, dtypes.float32)), tt.SFPCONFIG(target=12),
        *loadi(0, bits(bias, dtypes.float32)), tt.SFPCONFIG(target=13),
        *loadi(0, bits(lo_clamp, dtypes.float32)), tt.SFPCONFIG(target=14), tt.SFPNOP(),
      ])
      ws = (int(tt.SFPNOP()),) * 3 + tuple(_lm(seq, regs[i % 4], 2 * i) for seq in (1, 0) for i in range(8))
      tmpls = (
        int(tt.SFPSWAP(imm=0, src=0, dest=14, mode=1)),
        int(tt.SFPMAD(a=12, b=0, c=13, dest=0, mode=0)),
        int(tt.SFP_STOCH_RND(rounding=0, imm=0, b=0, src=0, dest=0, mode=14)),
        int(tt.SFPSHFT(imm=15, src=0, dest=0, mode=1)),
      )
      seqs = (SfpSeq(mad=(1, 0, 0x80), round=(2, 2, 0), simple=(3, 3, 0xC0), store=(4, 0x40)), SfpSeq(simple=(0, 0, 0), store=(2, 0)))
      return SfpMacro(ws, tmpls, seqs, setup, 8)
    case _: return None

def macro_words(macro: SfpMacro):
  setup, late = [], 0
  for i, v in enumerate(macro.templates):
    w = tt.decode(v)
    if isinstance(w, tt.SfpuLutFp32): setup.append(w.replace(dest=(w.dest & ~15) | (12 + i)))
    elif w.dest >= 12: setup.extend([*loadi(0, v), tt.SFPCONFIG(target=i), tt.SFPNOP()])
    else: setup.append(w.replace(dest=12 + i))
  for i, seq in enumerate(macro.seqs):
    word = 0
    for byte, entry in enumerate((seq.simple, seq.mad, seq.round, seq.store)):
      if not entry: continue
      index, delay, flags = (3, *entry) if byte == 3 else (4 + entry[0], *entry[1:])
      word |= (flags | delay << 3 | index) << (8 * byte)
      late = max(late, delay)
    setup.extend([*loadi(0, word), tt.SFPCONFIG(target=4 + i)])
  setup.extend([tt.SFPCONFIG(target=8, mode=1), tt.SFPNOP(), *map(tt.decode, macro.setup)])
  return tuple(tt.insert_sfp_nops(setup)), tuple(map(tt.decode, macro.words)), late + 2
