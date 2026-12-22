# Tensix config register fields, MMIO addresses, dtype table, ADDR_MOD presets, and ConfigState diff tracker.
# Per-field notes: boop-docs isa/index.html. Pure ISA module (zero UOp imports).
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import NamedTuple
from tinybh.runtime.autogen.tt import tensix as tt

# ---- MMIO & L1 hardware addresses (fw hw.h) ----

INSTRN_BUF = 0xFFE40000       # TRISC: store pushes one Tensix instruction
PC_BUF = 0xFFE80000           # TRISC: blocking pop of the BRISC -> TRISC FIFO
PC_BUF_MOP_SYNC = 0xFFE80008  # TRISC: load returns once this thread's MOP expander is idle
PC_BUF_SEM = 0xFFE80020       # TRISC: SemaphoreAccess[0..7] MMIO (no back-to-back unconsumed loads)
MOP_CFG = 0xFFB80000          # TRISC: nine write-only MOP template words
TENSIX_CFG = 0xFFEF0000       # Shared Config bank, 4 bytes per word (BRISC/TRISC MMIO)
CORE_X = 0x10                 # logical worker column (0..GRID_X-1), written by BRISC at boot
CORE_Y = 0x14                 # logical worker row (0..9), written by BRISC at boot
CORE_ID = 0x18                # dense worker index 0..cores-1, written by BRISC at boot
CORE_NOC = 0x1C               # translated NoC0 coord (y << 6 | x)
GRID_X = 0x20                 # logical worker columns
GRID_Y = 0x24                 # logical worker rows (10)
NUM_WORKERS = 0x28            # active participants (cores 0..N-1)

# Resident NoC library jump table in worker L1 (fw hw.h FW_*, lib.c)
FW_DMA, FW_DMA2D, FW_WAIT, FW_BCAST, FW_INDEXED, FW_SEND = 0x200, 0x204, 0x208, 0x20C, 0x210, 0x21C
NO_LIMIT = 0xFFFFFFFF

# ---- Register spaces & fields ----

class Space(Enum):
  THREAD = "ThreadConfig"
  CONFIG = "Config"
  def __repr__(self) -> str: return f"Space.{self.name}"
T, C = Space.THREAD, Space.CONFIG
W = tt.Wait
_RMW_OPS = (tt.RMWCIB0, tt.RMWCIB1, tt.RMWCIB2, tt.RMWCIB3)

class Field(NamedTuple):
  space: Space
  word: int
  shift: int
  width: int
  name: str
  owner: int = -1         # owning TRISC (0, 1, 2) for shared Config fields; -1 for per-thread ThreadConfig
  reader: int = 0         # tt.Wait bitmask of engines that read this field (for STALLWAIT(CFG))
  volatile: bool = False  # loop/emitter-owned dynamic field (never deduplicated or hoisted)
  @property
  def mask(self) -> int: return ((1 << self.width) - 1) << self.shift
  def __call__(self, value) -> Set:
    value = int(value)
    if not 0 <= value < 1 << self.width: raise ValueError(f"{self.name}: {value} does not fit {self.width} bits")
    return Set(self, value)

class Set(NamedTuple):
  field: Field
  value: int
  @property
  def bits(self) -> int: return self.value << self.field.shift

class DataFormat(IntEnum):
  FLOAT32, FLOAT16, BFP8, BFP4, TF32, FLOAT16_B, BFP8_B, BFP4_B, INT32, UINT16, LF8, BFP2 = range(12)
  INT8, BFP2_B = 14, 15

def _t(word:int, shift:int, width:int, name:str, reader:int=0, volatile:bool=False) -> Field:
  return Field(T, word, shift, width, name, -1, int(reader), volatile)
def _c(word:int, shift:int, width:int, name:str, owner:int=-1, reader:int=0, volatile:bool=False) -> Field:
  return Field(C, word, shift, width, name, owner, int(reader), volatile)

# ---- ThreadConfig (per TRISC, written whole-word with SETC16) ----

@dataclass(frozen=True)
class AddrMod:
  # one of 8 math RWC address-modifier slots; ThreadConfig words 12+s and 28+s
  srca_incr: Field
  srca_cr: Field
  srca_clear: Field
  srcb_incr: Field
  srcb_cr: Field
  srcb_clear: Field
  dst_incr: Field
  dst_cr: Field
  dst_clear: Field
  dst_c_to_cr: Field
  fidelity_incr: Field
  fidelity_clear: Field

  @staticmethod
  def slot(s:int) -> AddrMod:
    a, d, p = 12 + s, 28 + s, f"addr_mod[{s}]"
    return AddrMod(
      srca_incr=_t(a, 0, 6, f"{p}.srca_incr", W.MATH), srca_cr=_t(a, 6, 1, f"{p}.srca_cr", W.MATH),
      srca_clear=_t(a, 7, 1, f"{p}.srca_clear", W.MATH), srcb_incr=_t(a, 8, 6, f"{p}.srcb_incr", W.MATH),
      srcb_cr=_t(a, 14, 1, f"{p}.srcb_cr", W.MATH), srcb_clear=_t(a, 15, 1, f"{p}.srcb_clear", W.MATH),
      dst_incr=_t(d, 0, 10, f"{p}.dst_incr", W.MATH), dst_cr=_t(d, 10, 1, f"{p}.dst_cr", W.MATH),
      dst_clear=_t(d, 11, 1, f"{p}.dst_clear", W.MATH), dst_c_to_cr=_t(d, 12, 1, f"{p}.dst_c_to_cr", W.MATH),
      fidelity_incr=_t(d, 13, 2, f"{p}.fidelity_incr", W.MATH), fidelity_clear=_t(d, 15, 1, f"{p}.fidelity_clear", W.MATH),
    )

@dataclass(frozen=True)
class PackAddrMod:
  # one of 4 packer ADC address-modifier slots; ThreadConfig word 37+s
  ysrc_incr: Field
  ysrc_cr: Field
  ysrc_clear: Field
  ydst_incr: Field
  ydst_cr: Field
  ydst_clear: Field
  zsrc_incr: Field
  zsrc_clear: Field
  zdst_incr: Field
  zdst_clear: Field

  @staticmethod
  def slot(s:int) -> PackAddrMod:
    w, p = 37 + s, f"pack_addr_mod[{s}]"
    return PackAddrMod(
      ysrc_incr=_t(w, 0, 4, f"{p}.ysrc_incr", W.PACK0), ysrc_cr=_t(w, 4, 1, f"{p}.ysrc_cr", W.PACK0),
      ysrc_clear=_t(w, 5, 1, f"{p}.ysrc_clear", W.PACK0), ydst_incr=_t(w, 6, 4, f"{p}.ydst_incr", W.PACK0),
      ydst_cr=_t(w, 10, 1, f"{p}.ydst_cr", W.PACK0), ydst_clear=_t(w, 11, 1, f"{p}.ydst_clear", W.PACK0),
      zsrc_incr=_t(w, 12, 1, f"{p}.zsrc_incr", W.PACK0), zsrc_clear=_t(w, 13, 1, f"{p}.zsrc_clear", W.PACK0),
      zdst_incr=_t(w, 14, 1, f"{p}.zdst_incr", W.PACK0), zdst_clear=_t(w, 15, 1, f"{p}.zdst_clear", W.PACK0),
    )

@dataclass(frozen=True)
class ThreadCfg:
  cfg_bank: Field
  dst_offset: Field
  disable_implied_srca: Field
  sfpu_dst_fmt_en: Field
  sfpu_dst_fmt: Field
  srca_override_addr: Field
  disable_clr_dvalid_a: Field
  disable_clr_dvalid_b: Field
  fidelity_phase: Field
  unpack_ctx_offset: tuple[Field, Field]
  unpack_ctx_reset: tuple[Field, Field]
  unpack_ctx_inc: tuple[Field, Field]
  addr_mod: tuple[AddrMod, ...]
  pack_addr_mod: tuple[PackAddrMod, ...]

def _per_unpacker(f:Callable[[int], Field]) -> tuple[Field, Field]: return f(0), f(1)

THREAD = ThreadCfg(
  cfg_bank=_t(0, 0, 1, "thread.cfg_bank", volatile=True),
  dst_offset=_t(1, 0, 12, "thread.dst_offset", W.MATH | W.SFPU | W.PACK0, volatile=True),
  disable_implied_srca=_t(2, 0, 1, "thread.disable_implied_srca", W.MATH),
  sfpu_dst_fmt_en=_t(4, 0, 1, "thread.sfpu_dst_fmt_en", W.SFPU),
  sfpu_dst_fmt=_t(4, 1, 4, "thread.sfpu_dst_fmt", W.SFPU),
  srca_override_addr=_t(5, 2, 1, "thread.srca_override_addr", W.MATH),
  disable_clr_dvalid_a=_t(7, 0, 1, "thread.disable_clr_dvalid_a", W.MATH),
  disable_clr_dvalid_b=_t(7, 1, 1, "thread.disable_clr_dvalid_b", W.MATH),
  fidelity_phase=_t(11, 0, 2, "thread.fidelity_phase", W.MATH),
  unpack_ctx_offset=_per_unpacker(lambda i: _t(41, 8 * i, 4, f"thread.unpack_ctx_offset[{i}]", W.UNPACK1 if i else W.UNPACK0)),
  unpack_ctx_reset=_per_unpacker(lambda i: _t(41, 4 + 8 * i, 1, f"thread.unpack_ctx_reset[{i}]", W.UNPACK1 if i else W.UNPACK0, volatile=True)),
  unpack_ctx_inc=_per_unpacker(lambda i: _t(41, 5 + 8 * i, 1, f"thread.unpack_ctx_inc[{i}]", W.UNPACK1 if i else W.UNPACK0, volatile=True)),
  addr_mod=tuple(AddrMod.slot(s) for s in range(8)),
  pack_addr_mod=tuple(PackAddrMod.slot(s) for s in range(4)),
)
ADDR_MOD, PACK_ADDR_MOD = THREAD.addr_mod, THREAD.pack_addr_mod

# ---- Config (shared; RMWCIB, WRCFG, or MMIO at TENSIX_CFG) ----

@dataclass(frozen=True)
class MathCfg:
  srca_fmt: Field
  srcb_fmt: Field
  dst_fmt: Field
  fp32_dst_acc: Field
  sfpu_fp32_acc: Field
  int8_math_enabled: Field
  zero_flag_disabled_src: Field
  srca_unsigned: Field
  srcb_unsigned: Field
  relu_mode: Field
  relu_threshold: Field
  state_reset: Field

MATH = MathCfg(
  srca_fmt=_c(1, 17, 4, "math.srca_fmt", 1, W.MATH),
  srcb_fmt=_c(1, 21, 4, "math.srcb_fmt", 1, W.MATH),
  dst_fmt=_c(1, 25, 4, "math.dst_fmt", 1, W.MATH | W.SFPU),
  fp32_dst_acc=_c(1, 29, 1, "math.fp32_dst_acc", 1, W.MATH | W.SFPU),
  sfpu_fp32_acc=_c(1, 30, 1, "math.sfpu_fp32_acc", 1, W.SFPU),
  int8_math_enabled=_c(1, 31, 1, "math.int8_math_enabled", 1, W.MATH),
  zero_flag_disabled_src=_c(2, 0, 1, "math.zero_flag_disabled_src", 1, W.MATH),
  srca_unsigned=_c(1, 15, 1, "math.srca_unsigned", 0, W.UNPACK0),  # read by unpacker 0: INT8 bytes unpack as 0..255
  srcb_unsigned=_c(1, 16, 1, "math.srcb_unsigned", 0, W.UNPACK1),  # read by unpacker 1
  relu_mode=_c(2, 2, 2, "math.relu_mode", 2, W.PACK0),             # read by packer
  relu_threshold=_c(2, 6, 16, "math.relu_threshold", 2, W.PACK0),
  state_reset=_c(4, 0, 1, "math.state_reset", 1, W.MATH, volatile=True),
)

UNPACK_A_CONTEXTS, UNPACK_B_CONTEXTS = 8, 2  # unpacker 1 on contexts 2..7 hangs the card

@dataclass(frozen=True)
class UnpackerCfg:
  in_fmt: Field
  uncompressed: Field
  x_dim: Field
  y_dim: Field
  z_dim: Field
  w_dim: Field
  out_fmt: Field
  lf8_e4m3: Field
  transpose: Field
  tileize_mode: Field
  tileize_row_pitch: Field
  override_fmt: Field
  force_shared_exp: Field
  shared_exp: Field
  add_dst_addr_cntr: Field
  row_stride: Field
  face_stride: Field
  w_stride: Field
  context_count: Field
  context_count_en: Field
  context_reset: Field
  disable_zero_compress: tuple[Field, ...]
  unpack_to_dst: tuple[Field, ...]
  context_in_fmt: tuple[Field, ...]
  context_out_fmt: tuple[Field, ...]
  base_addr: tuple[Field, ...]
  offset_addr: tuple[Field, ...]
  dst_addr: tuple[Field, ...]
  tile_x_dim: tuple[Field, ...]
  out_base: Field

  @staticmethod
  def unit(i:int) -> UnpackerCfg:
    sec, p, n = 64 + 48 * i, f"unpack[{i}]", UNPACK_B_CONTEXTS if i else UNPACK_A_CONTEXTS
    xy, zw, e = (56, 57, 50) if i == 0 else (58, 59, 62)
    r = W.UNPACK1 if i else W.UNPACK0
    return UnpackerCfg(
      in_fmt=_c(sec, 0, 4, f"{p}.in_fmt", 0, r),
      uncompressed=_c(sec, 4, 1, f"{p}.uncompressed", 0, r),
      x_dim=_c(sec, 16, 16, f"{p}.x_dim", 0, r),
      y_dim=_c(sec + 1, 0, 16, f"{p}.y_dim", 0, r),
      z_dim=_c(sec + 1, 16, 16, f"{p}.z_dim", 0, r),
      w_dim=_c(sec + 2, 0, 16, f"{p}.w_dim", 0, r),
      out_fmt=_c(sec + 8, 0, 4, f"{p}.out_fmt", 0, r),
      lf8_e4m3=_c(sec + 7, 22, 1, f"{p}.lf8_e4m3", 0, r),
      transpose=_c(sec + 8, 8, 1, f"{p}.transpose", 0, r),
      tileize_mode=_c(sec + 8, 9, 1, f"{p}.tileize_mode", 0, r),
      tileize_row_pitch=_c(sec + 8, 16, 12, f"{p}.tileize_row_pitch", 0, r),
      override_fmt=_c(sec + 8, 14, 1, f"{p}.override_fmt", 0, r),
      force_shared_exp=_c(sec + 9, 8, 1, f"{p}.force_shared_exp", 0, r),
      shared_exp=_c(e, 0, 8, f"{p}.shared_exp", 0, r),
      add_dst_addr_cntr=_c(e, 8, 1, f"{p}.add_dst_addr_cntr", 0, r),
      row_stride=_c(xy, 16, 16, f"{p}.row_stride", 0, r),
      face_stride=_c(zw, 0, 16, f"{p}.face_stride", 0, r),
      w_stride=_c(zw, 16, 16, f"{p}.w_stride", 0, r),
      context_count=_c(sec + 9, 9, 3, f"{p}.context_count", 0, r),
      context_count_en=_c(sec + 9, 12, 1, f"{p}.context_count_en", 0, r),
      context_reset=THREAD.unpack_ctx_reset[i],
      disable_zero_compress=tuple(_c(sec + 9, (c & 3) + (c >> 2) * 16, 1, f"{p}.disable_zero_compress[{c}]", 0, r) for c in range(8)),
      unpack_to_dst=tuple(_c(sec + 9, 4 + (c & 3) + (c >> 2) * 16, 1, f"{p}.unpack_to_dst[{c}]", 0, r) for c in range(8)),
      context_in_fmt=tuple(_c(sec + 28 + (c & 3), 16 + (c >> 2) * 8, 4, f"{p}.context_in_fmt[{c}]", 0, r) for c in range(n)),
      context_out_fmt=tuple(_c(sec + 28 + (c & 3), 20 + (c >> 2) * 8, 4, f"{p}.context_out_fmt[{c}]", 0, r) for c in range(n)),
      base_addr=tuple(_c(sec + 12 + c, 0, 32, f"{p}.base_addr[{c}]", 0, r, volatile=True) for c in range(n)),
      offset_addr=tuple(_c(sec + 28 + c, 0, 16, f"{p}.offset_addr[{c}]", 0, r, volatile=True) for c in range(min(n, 4))),
      dst_addr=tuple(_c(sec + 20 + (c >> 1), (c & 1) * 16, 16, f"{p}.dst_addr[{c}]", 0, r, volatile=True) for c in range(4)),
      tile_x_dim=tuple(_c(sec + 22 + (c >> 1), (c & 1) * 16, 16, f"{p}.tile_x_dim[{c}]", 0, r) for c in range(4)),
      out_base=_c(49 if i == 0 else 61, 0, 18, f"{p}.out_base", 0, r),
    )

UNPACK = (UnpackerCfg.unit(0), UnpackerCfg.unit(1))

PACK_CONTEXTS = 4

@dataclass(frozen=True)
class PackContext:
  exp_section_size: Field
  l1_dest_addr: Field
  disable_zero_compress: Field
  disable_pack_zero_flags: Field
  out_fmt: Field
  in_fmt: Field
  l1_acc: Field
  downsample_mask: Field
  pack_per_xy_plane: Field
  pack_reads_per_xy_plane: Field
  pack_xys_per_tile: Field
  dst_target_offset: Field

  @staticmethod
  def unit(c:int) -> PackContext:
    r, w, p = (68, 96, 116, 144)[c], 28 + c, f"pack.ctx[{c}]"
    return PackContext(
      exp_section_size=_c(r, 16, 16, f"{p}.exp_section_size", 2, W.PACK0),
      l1_dest_addr=_c(r + 1, 0, 32, f"{p}.l1_dest_addr", 2, W.PACK0, volatile=True),
      disable_zero_compress=_c(r + 2, 0, 1, f"{p}.disable_zero_compress", 2, W.PACK0),
      disable_pack_zero_flags=_c(r + 2, 2, 1, f"{p}.disable_pack_zero_flags", 2, W.PACK0),
      out_fmt=_c(r + 2, 4, 4, f"{p}.out_fmt", 2, W.PACK0),
      in_fmt=_c(r + 2, 8, 4, f"{p}.in_fmt", 2, W.PACK0),
      l1_acc=_c(r + 3, 19, 1, f"{p}.l1_acc", 2, W.PACK0),
      downsample_mask=_c(r + 3, 0, 16, f"{p}.downsample_mask", 2, W.PACK0),
      pack_per_xy_plane=_c(w, 0, 8, f"{p}.pack_per_xy_plane", 2, W.PACK0),
      pack_reads_per_xy_plane=_c(w, 8, 8, f"{p}.pack_reads_per_xy_plane", 2, W.PACK0),
      pack_xys_per_tile=_c(w, 16, 7, f"{p}.pack_xys_per_tile", 2, W.PACK0),
      dst_target_offset=_c(180 + c, 0, 12, f"{p}.dst_target_offset", 2, W.PACK0),
    )

@dataclass(frozen=True)
class PackerCfg:
  lf8_e4m3: Field
  read_32b: Field
  read_unsigned: Field
  read_int8: Field
  round_10b: Field
  y_stride: Field
  z_stride: Field
  w_stride: Field
  l1_y_stride: Field
  l1_z_stride: Field
  l1_w_stride: Field
  edge_mode: Field
  row_set_select: Field
  face_set_select: Field
  face_set_en: Field
  ctx: tuple[PackContext, ...]
  edge_mask: tuple[Field, ...]
  row_set_mapping: tuple[Field, ...]
  face_set_mapping: tuple[Field, ...]

SWIZZLE_32B = _c(220, 0, 1, "dest_access.swizzle_32b", 1, W.MATH | W.SFPU | W.PACK0)
REMAP_ADDRS = _c(220, 1, 1, "dest_access.remap_addrs", 1, W.MATH | W.SFPU | W.PACK0)

PACK = PackerCfg(
  lf8_e4m3=_c(71, 23, 1, "pack.lf8_e4m3", 2, W.PACK0),
  read_32b=_c(18, 0, 1, "pack.read_32b", 2, W.PACK0),
  read_unsigned=_c(18, 1, 1, "pack.read_unsigned", 2, W.PACK0),  # INT8 output saturation: unsigned 255 instead of signed +-127
  read_int8=_c(18, 2, 1, "pack.read_int8", 2, W.PACK0),
  round_10b=_c(18, 3, 1, "pack.round_10b", 2, W.PACK0),
  y_stride=_c(12, 16, 16, "pack.y_stride", 2, W.PACK0),
  z_stride=_c(13, 0, 16, "pack.z_stride", 2, W.PACK0),
  w_stride=_c(13, 16, 16, "pack.w_stride", 2, W.PACK0),
  l1_y_stride=_c(14, 16, 16, "pack.l1_y_stride", 2, W.PACK0),
  l1_z_stride=_c(15, 0, 16, "pack.l1_z_stride", 2, W.PACK0),
  l1_w_stride=_c(15, 16, 16, "pack.l1_w_stride", 2, W.PACK0),
  edge_mode=_c(24, 16, 1, "pack.edge_mode", 2, W.PACK0),
  row_set_select=_c(24, 17, 8, "pack.row_set_select", 2, W.PACK0),
  face_set_select=_c(19, 0, 8, "pack.face_set_select", 2, W.PACK0),
  face_set_en=_c(19, 8, 1, "pack.face_set_en", 2, W.PACK0),
  ctx=tuple(PackContext.unit(c) for c in range(PACK_CONTEXTS)),
  edge_mask=tuple(_c(24 + s, 0, 16, f"pack.edge_mask[{s}]", 2, W.PACK0) for s in range(4)),
  row_set_mapping=tuple(_c(20 + s, 0, 32, f"pack.row_set_mapping[{s}]", 2, W.PACK0) for s in range(4)),
  face_set_mapping=tuple(_c(36 + s, 0, 32, f"pack.face_set_mapping[{s}]", 2, W.PACK0) for s in range(4)),
)

# ---- Closed Blackhole dtype table (fp8e5m2 removed; f32 = TF32 on FPU; fp8e4m3 = LF8->LF8 with lf8_e4m3=1) ----

class DTypeFmt(NamedTuple):
  l1_fmt: DataFormat
  src_fmt: DataFormat
  exp_bits: int          # 5 (FP16/FP8/BFP*a) or 8 (TF32/BF16/BFP*_B), 0 for non-float
  man_bits: int          # Src mantissa bits for fidelity_plan
  itemsize: int
  lf8_e4m3: int = 0
  bfp_face_bytes: int = 0

DF = DataFormat
DTYPE_FMT: dict[str, DTypeFmt] = {
  "float":    DTypeFmt(DF.FLOAT32,   DF.TF32,      8, 10, 4),
  "bfloat16": DTypeFmt(DF.FLOAT16_B, DF.FLOAT16_B, 8,  7, 2),
  "half":     DTypeFmt(DF.FLOAT16,   DF.FLOAT16,   5, 10, 2),
  "fp8e4m3":  DTypeFmt(DF.LF8,       DF.LF8,       5,  3, 1, lf8_e4m3=1),  # LF8->FP16 hangs Blackhole
  "bfp8":     DTypeFmt(DF.BFP8_B,    DF.BFP8_B,    8,  6, 1, bfp_face_bytes=272),
  "bfp4":     DTypeFmt(DF.BFP4_B,    DF.BFP4_B,    8,  3, 1, bfp_face_bytes=144),
  "bfp8a":    DTypeFmt(DF.BFP8,      DF.BFP8,      5,  6, 1, bfp_face_bytes=272),
  "bfp4a":    DTypeFmt(DF.BFP4,      DF.BFP4,      5,  3, 1, bfp_face_bytes=144),
  "int":      DTypeFmt(DF.INT32,     DF.INT32,     0,  0, 4),
  "uint":     DTypeFmt(DF.INT32,     DF.INT32,     0,  0, 4),
  "short":    DTypeFmt(DF.UINT16,    DF.UINT16,    0,  0, 2),
  "ushort":   DTypeFmt(DF.UINT16,    DF.UINT16,    0,  0, 2),
  "char":     DTypeFmt(DF.INT8,      DF.INT8,      0,  0, 1),
  "uchar":    DTypeFmt(DF.INT8,      DF.INT8,      0,  0, 1),
  "bool":     DTypeFmt(DF.INT8,      DF.INT8,      0,  0, 1),
}

def _round_up(x:int, a:int) -> int: return (x + a - 1) // a * a

def bfp_bytes(n:int, name:str) -> int:
  f = DTYPE_FMT[name]
  if n % 256 != 0 or not f.bfp_face_bytes: raise ValueError(f"BFP requires whole 16x16 faces, got n={n}, fmt={name}")
  return (n // 256) * f.bfp_face_bytes

def pack_write_bytes(n:int, val_name:str, out_name:str, *, accumulates:bool=False) -> int:
  """Exact L1 bytes written by Blackhole PACR including end-of-tile completion rules (GATHER.md)."""
  vf, of = DTYPE_FMT[val_name], DTYPE_FMT[out_name]
  if of.bfp_face_bytes: return bfp_bytes(n, out_name)
  n = _round_up(n, 16) if n > 16 else n
  dst_32b = vf.itemsize == 4
  early_narrow = dst_32b and out_name in ("bfloat16", "fp8e4m3") and not accumulates
  if dst_32b and of.itemsize == 2 and not early_narrow: return _round_up(n * 2, 64)
  if dst_32b and not early_narrow: return _round_up(n * 4, 32)
  return _round_up(n * of.itemsize, 32 if (dst_32b and out_name == "fp8e4m3") else 16)

def fidelity_plan(a_name:str, b_name:str, exact:bool=False) -> tuple[int, int]:
  """Return `(phases, fidelity_incr)` for FPU 5b SrcA x 7b SrcB multiplier."""
  ma, mb = DTYPE_FMT[a_name].man_bits, DTYPE_FMT[b_name].man_bits
  if ma <= 4 and (mb <= 6 or (mb <= 7 and not exact)): return 1, 0
  if ma <= 4: return 2, 2
  if mb <= 6: return 2, 1
  if ma <= 7 and mb <= 7 and not exact: return 3, 1
  return 4, 1

# ---- Standard ADDR_MOD presets (pure tuples of cfg.Set) ----

_MOD_FIELDS = ("srca_incr", "srca_cr", "srca_clear", "srcb_incr", "srcb_cr", "srcb_clear",
               "dst_incr", "dst_cr", "dst_clear", "dst_c_to_cr", "fidelity_incr", "fidelity_clear")

def addr_mod_sets(s:int, **kw:int) -> tuple[Set, ...]:
  return tuple(getattr(ADDR_MOD[s], n)(kw.get(n, 0)) for n in _MOD_FIELDS)

def fixed_addr_sets() -> tuple[Set, ...]: return addr_mod_sets(4) + addr_mod_sets(5, dst_incr=16)

def elw_addr_sets(bcast:bool=False, f_incr:int=1) -> tuple[Set, ...]:
  tail = addr_mod_sets(2, srca_clear=1, srcb_cr=1, dst_cr=1, fidelity_incr=f_incr) + \
         addr_mod_sets(3, srca_clear=1, srcb_cr=1, dst_incr=8, dst_c_to_cr=1, fidelity_clear=1)
  if bcast:
    return addr_mod_sets(1, srca_incr=8, dst_incr=8) + tail + \
           addr_mod_sets(4, srca_incr=8, srcb_incr=1, dst_incr=8) + addr_mod_sets(5, srca_incr=8, srcb_clear=1, dst_incr=8)
  return addr_mod_sets(1, srca_incr=8, srcb_incr=8, dst_incr=8) + tail

def mvmul_addr_sets(phases:int, halves:int=2, f_incr:int=1) -> tuple[Set, ...]:
  dstep = 16 if halves == 1 else 8
  return (addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1) if phases > 1 else ()) + \
         addr_mod_sets(3, srca_clear=1, srcb_cr=1, srcb_incr=16, dst_incr=dstep) + \
         addr_mod_sets(4, srcb_incr=8, dst_incr=8) + \
         addr_mod_sets(5, srca_incr=16, srcb_cr=1, dst_incr=dstep) + \
         addr_mod_sets(6, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_incr=f_incr if phases > 1 else 0, fidelity_clear=int(phases == 1))

# ---- Per-TRISC ConfigState diff tracker ----

@dataclass
class ConfigState:
  """Tracks known ThreadConfig, shared Config, MOP_CFG, and SFPCONFIG LReg[12..14] state for one TRISC."""
  role: int|None = None  # 0=TRISC0, 1=TRISC1, 2=TRISC2 (enforces shared-config ownership when set)
  thread_val: dict[int, int] = field(default_factory=dict)
  thread_known: dict[int, int] = field(default_factory=dict)
  cfg_val: dict[int, int] = field(default_factory=dict)
  cfg_known: dict[int, int] = field(default_factory=dict)
  mop_cfg: tuple[int, ...]|None = None
  cregs: dict[int, int] = field(default_factory=dict)
  dirty_readers: int = 0

  def copy(self) -> ConfigState:
    return ConfigState(self.role, dict(self.thread_val), dict(self.thread_known), dict(self.cfg_val),
                       dict(self.cfg_known), self.mop_cfg, dict(self.cregs), self.dirty_readers)

  def mark_ran(self, wait_mask:int) -> None: self.dirty_readers |= int(wait_mask)

  def invalidate(self, fields:Iterable[Field]|None=None) -> None:
    if fields is None:
      self.thread_known.clear(); self.cfg_known.clear(); self.mop_cfg = None; self.cregs.clear()
      return
    for f in fields:
      if f.space is T: self.thread_known[f.word] = self.thread_known.get(f.word, 0) & ~f.mask
      else: self.cfg_known[f.word] = self.cfg_known.get(f.word, 0) & ~f.mask

  def join(self, other:ConfigState) -> None:
    """Meet at control-flow merge: keep only bits known and equal on both paths."""
    for val, known, oval, oknown in ((self.thread_val, self.thread_known, other.thread_val, other.thread_known),
                                     (self.cfg_val, self.cfg_known, other.cfg_val, other.cfg_known)):
      for w in list(known):
        both = known[w] & oknown.get(w, 0)
        same = both & ~(val.get(w, 0) ^ oval.get(w, 0))
        if same: known[w] = same
        else: known.pop(w, None)
    if self.mop_cfg != other.mop_cfg: self.mop_cfg = None
    self.cregs = {k: v for k, v in self.cregs.items() if other.cregs.get(k) == v}
    self.dirty_readers |= other.dirty_readers

  def need_mop_cfg(self, cfg9:tuple[int, ...]) -> bool:
    if self.mop_cfg == cfg9: return False
    self.mop_cfg = cfg9
    return True

  def need_creg(self, slot:int, val_u32:int) -> bool:
    if self.cregs.get(slot) == val_u32: return False
    self.cregs[slot] = val_u32
    return True

  def diff(self, sets:Sequence[Set]) -> list[tt.Tensix]:
    """Emit minimal STALLWAIT(CFG) + SETC16 / RMWCIB writes to satisfy `sets`, updating tracked state."""
    t_req: dict[int, tuple[int, int, bool]] = {}     # word -> (mask, val, any_volatile)
    c_req: dict[tuple[int, int], list[int]] = {}     # (word, byte) -> [mask, data, any_volatile]
    need_wait = 0
    for s in sets:
      f = s.field
      if self.role is not None and f.space is C and f.owner != -1 and f.owner != self.role:
        raise ValueError(f"TRISC{self.role} cannot write {f.name} (owned by TRISC{f.owner})")
      if f.space is T:
        if not f.volatile and (self.thread_known.get(f.word, 0) & f.mask) == f.mask and (self.thread_val.get(f.word, 0) & f.mask) == s.bits:
          continue
        need_wait |= f.reader & self.dirty_readers
        pm, pv, pvol = t_req.get(f.word, (0, 0, False))
        t_req[f.word] = (pm | f.mask, (pv & ~f.mask) | s.bits, pvol or f.volatile)
      else:
        for b in range(4):
          bm = (f.mask >> (8 * b)) & 0xFF
          if not bm: continue
          bd = (s.bits >> (8 * b)) & 0xFF
          sh = 8 * b
          if not f.volatile and ((self.cfg_known.get(f.word, 0) >> sh) & bm) == bm and ((self.cfg_val.get(f.word, 0) >> sh) & bm) == bd:
            continue
          need_wait |= f.reader & self.dirty_readers
          e = c_req.setdefault((f.word, b), [0, 0, 0])
          e[0] |= bm; e[1] = (e[1] & ~bm) | bd; e[2] |= int(f.volatile)

    out: list[tt.Tensix] = []
    if need_wait:
      out.append(tt.STALLWAIT(stall=tt.Stall.CFG, wait=need_wait))
      self.dirty_readers &= ~need_wait
    for (w, b), (bm, bd, vol) in sorted(c_req.items()):
      out.append(_RMW_OPS[b](mask=bm, data=bd, word=w))
      sh = 8 * b
      if vol: self.cfg_known[w] = self.cfg_known.get(w, 0) & ~(bm << sh)
      else:
        self.cfg_val[w] = (self.cfg_val.get(w, 0) & ~(bm << sh)) | (bd << sh)
        self.cfg_known[w] = self.cfg_known.get(w, 0) | (bm << sh)
    for w, (m, v, vol) in sorted(t_req.items()):
      full_v = (self.thread_val.get(w, 0) & self.thread_known.get(w, 0) & ~m) | v
      out.append(tt.SETC16(word=w, value=full_v & 0xFFFF))
      if vol: self.thread_known[w] = self.thread_known.get(w, 0) & ~m
      else:
        self.thread_val[w] = full_v & 0xFFFF
        self.thread_known[w] = (self.thread_known.get(w, 0) | m) & 0xFFFF
    return out
