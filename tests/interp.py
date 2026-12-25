"""Executable Layer 1 Choreography IR reference interpreter (pure CPU, offline).

Executes Blackhole Choreography IR (`tinybh.kernel.ir.Kernel`) directly in
lockstep across cores `0..cores-1` with:
  - Shared DRAM, per-core L1, per-core Dst, and per-core SrcA/SrcB banks
  - Byte-exact initialization tracking & deterministic NaN/sentinel poisoning
  - Full View stride/offset/bitcast/layout/Validity support
  - Physical Dst `adj16`/`adj32` reinterpretation (`Dst.read(dtype)`)
  - All Choreography statements: Scope, Copy (DRAM/Group/Send/Gather/Atomic/LINK),
    Barrier, Unpack (incl. transpose & tileize), Mov (incl. bcast & regroup),
    Transpose, Release, Fill, ZeroDst, Mvmul (incl. gmpool & bcast), Elw,
    Sfpu (full 32-lane LaneExpr + reduce), SfpMacro (with spec expr), and
    Pack (dtype conversion, BFP4/BFP8/FP8E4M3, relu, l1_acc, mask/fill, untileize).
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from math import prod
import struct
from typing import Any, Callable
import numpy as np

from tinybh.arch import FACE_COLS
from tinybh.dtype import AddrSpace, DType, DTypeUnion, dtypes
from tinybh.hw.program import GRID_ROWS, worker_x, worker_y
from tinybh.hw.tensix import Broadcast
from tinybh.kernel.ir import (
  Atomic, Barrier, Copy, Elw, Fill, Gather, Group, Kernel, LBinary, LCast, LConst, LINK, LParam, LRef, LSf,
  LUnary, LWhere, LaneExpr, Mov, Mvmul, Node, Pack, Release, SRCA, SRCB, Scope, Send, SfpMacro, Sfpu, Stmt,
  Transpose, Unpack, ZeroDst, bind_lane, face_shape, is_tileize,
)
from tinybh.kernel.lregs import _UNARY_MATH
from tinybh.kernel.place import adj16, adj32
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.trace import KernelDef
from tinybh.kernel.view import Buf, ROW_MAJOR, Spec, TILED, View, public_shape, storage_shape

# **** Exceptions ****

class PoisonReadError(RuntimeError):
  """Raised when an IR statement reads uninitialized DRAM, L1, or Dst storage."""

class ZeroAccSfpuError(RuntimeError):
  """Raised when SFPU reads raw ZEROACC Dst rows (with strict_zeroacc=True)."""

# **** NumPy / Blackhole dtype codecs ****

_DT_TO_NP: dict[DType, Any] = {
  dtypes.f32: np.float32, dtypes.f16: np.float16, dtypes.f64: np.float64,
  dtypes.bf16: np.uint16, dtypes.fp8e4m3: np.uint8, dtypes.fp8e5m2: np.uint8,
  dtypes.bfp8: np.uint8, dtypes.bfp4: np.uint8,
  dtypes.i8: np.int8, dtypes.i16: np.int16, dtypes.i32: np.int32, dtypes.i64: np.int64,
  dtypes.u8: np.uint8, dtypes.u16: np.uint16, dtypes.u32: np.uint32, dtypes.u64: np.uint64,
  dtypes.bool: np.bool_,
}

_NP_TO_DT: dict[Any, DType] = {
  np.float32: dtypes.f32, np.float16: dtypes.f16, np.float64: dtypes.f64,
  np.int8: dtypes.i8, np.int16: dtypes.i16, np.int32: dtypes.i32, np.int64: dtypes.i64,
  np.uint8: dtypes.u8, np.uint16: dtypes.u16, np.uint32: dtypes.u32, np.uint64: dtypes.u64,
  np.bool_: dtypes.bool,
}

def _build_fp8e4m3_table() -> np.ndarray:
  tbl = np.empty(256, dtype=np.float32)
  for i in range(256):
    s = -1.0 if (i >> 7) else 1.0
    e = (i >> 3) & 0xF
    m = i & 0x7
    if e == 0: tbl[i] = s * (m / 8.0) * (2.0 ** -6)
    elif e == 15 and m == 7: tbl[i] = np.float32(np.nan)
    else: tbl[i] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
  return tbl

_FP8E4M3_DECODE = _build_fp8e4m3_table()

def f32_to_bf16(x: np.ndarray) -> np.ndarray:
  f = np.ascontiguousarray(x, dtype=np.float32)
  u = f.view(np.uint32)
  bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
  out = ((u + bias) >> np.uint32(16)).astype(np.uint16)
  if np.any(nan := np.isnan(f)): out = np.where(nan, np.uint16(0x7FC0), out)
  return out

def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)

def f32_to_fp8e4m3(x: np.ndarray) -> np.ndarray:
  f = np.asarray(x, dtype=np.float32)
  out = np.empty(f.shape, dtype=np.uint8)
  flat_f, flat_o = f.ravel(), out.ravel()
  # Use finite table of positive values for exact RNE quantization
  pos_tbl = _FP8E4M3_DECODE[:127]  # 0..126 are nonnegative finite E4M3FN values (sorted!)
  for idx in range(flat_f.size):
    val = float(flat_f[idx])
    if np.isnan(val):
      flat_o[idx] = 0x7F
      continue
    sign = 0x80 if np.signbit(val) else 0
    mag = abs(val)
    if mag >= 448.0:
      flat_o[idx] = sign | 0x7E
      continue
    pos = int(np.searchsorted(pos_tbl, mag))
    if pos == 0: best = 0
    elif pos >= len(pos_tbl): best = len(pos_tbl) - 1
    else:
      lo_d, hi_d = mag - float(pos_tbl[pos - 1]), float(pos_tbl[pos]) - mag
      if lo_d < hi_d: best = pos - 1
      elif hi_d < lo_d: best = pos
      else: best = pos - 1 if ((pos - 1) & 1) == 0 else pos  # ties-to-even
    flat_o[idx] = sign | best
  return out

def fp8e4m3_to_f32(u8: np.ndarray) -> np.ndarray:
  return _FP8E4M3_DECODE[np.asarray(u8, dtype=np.uint8)]

def encode_bfp(x: np.ndarray, bits: int) -> np.ndarray:
  """Encode float32 faces `(..., 16, 16)` to Tenstorrent BFP8_B (`(..., 17, 16)`) or BFP4_B (`(..., 9, 16)`)."""
  f = np.ascontiguousarray(x, dtype=np.float32)
  lead = f.shape[:-2]
  faces = f.reshape(-1, 16, 16)
  n_faces = faces.shape[0]
  man_bits = 7 if bits == 8 else 3
  max_mag = (1 << man_bits) - 1
  base_rshift = 24 - man_bits  # 17 for bfp8, 21 for bfp4
  out_rows = 17 if bits == 8 else 9
  out = np.zeros((n_faces, out_rows, 16), dtype=np.uint8)
  u = faces.view(np.uint32)
  sign = (u >> np.uint32(31)) & np.uint32(1)
  exp = (u >> np.uint32(23)) & np.uint32(0xFF)
  frac = u & np.uint32(0x7FFFFF)
  nz = exp != 0
  # Shared exponent per face row (16 rows per face)
  se = np.max(np.where(nz, exp, np.uint32(0)), axis=-1)  # (n_faces, 16)
  out[:, 0, :] = se.astype(np.uint8)
  full_man = np.where(nz, np.uint32(1 << 23) | frac, np.uint32(0))
  shift = (se[:, :, None] - exp).astype(np.int64)
  rshift = base_rshift + shift
  valid_shift = nz & (rshift < 32)
  safe_rs = np.where(valid_shift, np.maximum(rshift, 0), 0).astype(np.uint32)
  half = np.where(safe_rs > 0, np.uint32(1) << (safe_rs - np.uint32(1)), np.uint32(0))
  mag = np.where(valid_shift, (full_man + half) >> safe_rs, np.uint32(0))
  mag = np.minimum(mag, np.uint32(max_mag))
  if bits == 8:
    enc = np.where(mag != 0, (sign << np.uint32(7)) | mag, np.uint32(0)).astype(np.uint8)
    out[:, 1:, :] = enc
  else:
    nib = np.where(mag != 0, (sign << np.uint32(3)) | mag, np.uint32(0)).astype(np.uint8)
    packed = nib[:, :, 0::2] | (nib[:, :, 1::2] << np.uint8(4))  # (n_faces, 16, 8)
    out[:, 1:, :] = packed.reshape(n_faces, 8, 16)
  return out.reshape(*lead, out_rows, 16)

def decode_bfp(raw: np.ndarray, bits: int) -> np.ndarray:
  """Decode Tenstorrent BFP8_B (`(..., 17, 16)`) or BFP4_B (`(..., 9, 16)`) bytes to float32 `(..., 16, 16)`."""
  arr = np.ascontiguousarray(raw, dtype=np.uint8)
  out_rows = 17 if bits == 8 else 9
  if arr.shape[-2:] != (out_rows, 16):
    raise ValueError(f"expected BFP{bits} shape (..., {out_rows}, 16), got {arr.shape}")
  lead = arr.shape[:-2]
  faces = arr.reshape(-1, out_rows, 16)
  se = faces[:, 0, :].astype(np.int32)  # (n_faces, 16)
  scale = np.ldexp(np.ones_like(se, dtype=np.float32), se - 127)[:, :, None]
  if bits == 8:
    m = faces[:, 1:, :]
    sign = np.where((m & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    mag = (m & 0x7F).astype(np.float32)
    vals = np.where(mag == 0, np.float32(0.0), sign * (mag / np.float32(64.0)) * scale)
  else:
    packed = faces[:, 1:, :].reshape(-1, 16, 8)
    lo = packed & np.uint8(0xF)
    hi = (packed >> np.uint8(4)) & np.uint8(0xF)
    nib = np.empty((faces.shape[0], 16, 16), dtype=np.uint8)
    nib[:, :, 0::2] = lo
    nib[:, :, 1::2] = hi
    sign = np.where((nib & 0x8) != 0, -1.0, 1.0).astype(np.float32)
    mag = (nib & 0x7).astype(np.float32)
    vals = np.where(mag == 0, np.float32(0.0), sign * (mag / np.float32(4.0)) * scale)
  return vals.astype(np.float32).reshape(*lead, 16, 16)

def decode_storage_to_compute(raw_arr: np.ndarray, dtype: DType) -> np.ndarray:
  """Convert raw storage typed array to compute array (`float32` for floats/bfp, `int32` for ints, `bool` for bool)."""
  if dtype is dtypes.f32: return np.ascontiguousarray(raw_arr, dtype=np.float32)
  if dtype is dtypes.bf16: return bf16_to_f32(raw_arr)
  if dtype is dtypes.f16: return np.asarray(raw_arr, dtype=np.float16).astype(np.float32)
  if dtype is dtypes.fp8e4m3: return fp8e4m3_to_f32(raw_arr)
  if dtype is dtypes.bfp8: return decode_bfp(raw_arr, 8)
  if dtype is dtypes.bfp4: return decode_bfp(raw_arr, 4)
  if dtype is dtypes.bool: return np.asarray(raw_arr, dtype=np.bool_)
  if dtypes.is_int(dtype):
    if dtype is dtypes.u32: return np.asarray(raw_arr, dtype=np.uint32).view(np.int32)
    return np.asarray(raw_arr, dtype=np.int32)
  return np.asarray(raw_arr, dtype=np.float32)

def encode_compute_to_storage(val: np.ndarray, dtype: DType) -> np.ndarray:
  """Convert compute array (`float32`/`int32`/`bool`) to raw storage typed array."""
  if dtype is dtypes.f32: return np.ascontiguousarray(val, dtype=np.float32)
  if dtype is dtypes.bf16: return f32_to_bf16(val)
  if dtype is dtypes.f16: return np.ascontiguousarray(val, dtype=np.float16)
  if dtype is dtypes.fp8e4m3: return f32_to_fp8e4m3(val)
  if dtype is dtypes.bfp8: return encode_bfp(val, 8)
  if dtype is dtypes.bfp4: return encode_bfp(val, 4)
  if dtype is dtypes.bool: return np.ascontiguousarray(val, dtype=np.bool_)
  if dtype is dtypes.i32: return np.ascontiguousarray(val, dtype=np.int32)
  if dtype is dtypes.u32: return np.ascontiguousarray(val, dtype=np.int32).view(np.uint32)
  if dtype is dtypes.i8: return np.clip(np.asarray(val, dtype=np.int64), -127, 127).astype(np.int8)
  if dtype is dtypes.u8: return np.clip(np.asarray(val, dtype=np.int64), 0, 255).astype(np.uint8)
  if dtype is dtypes.i16: return np.asarray(val, dtype=np.int16)
  if dtype is dtypes.u16: return np.asarray(val, dtype=np.uint16)
  raise NotImplementedError(f"unsupported storage dtype {dtype}")

# **** Memory & Bank Buffers with Byte-Level Poisoning ****

_POISON_PATTERN = np.array([0xFF, 0xFF, 0xC0, 0x7F], dtype=np.uint8)  # quiet NaN in f32/bf16/f16

class MemBuf:
  """Byte-addressed buffer with per-byte initialization and ZEROACC tracking."""
  __slots__ = ("buf", "data", "init", "zeroacc", "poison")

  def __init__(self, buf: Buf, *, poison: bool = True):
    self.buf = buf
    n = buf.slot_bytes
    self.poison = poison
    self.data = np.empty(n, dtype=np.uint8)
    self.init = np.zeros(n, dtype=np.bool_)
    self.zeroacc = np.zeros(n, dtype=np.bool_)
    if poison:
      self._fill_poison()
    else:
      self.data.fill(0)

  def _fill_poison(self):
    n = self.data.size
    if n:
      reps = (n + 3) // 4
      self.data[:] = np.tile(_POISON_PATTERN, reps)[:n]

  def reset(self):
    self.init.fill(False)
    self.zeroacc.fill(False)
    if self.poison: self._fill_poison()
    else: self.data.fill(0)

  def load_bytes(self, raw: bytes | np.ndarray):
    arr = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.ascontiguousarray(raw).view(np.uint8).ravel()
    if arr.size != self.data.size:
      raise ValueError(f"{self.buf.tag}: expected {self.data.size} bytes, got {arr.size}")
    self.data[:] = arr
    self.init[:] = True
    self.zeroacc[:] = False

  def _byte_indices(self, v: View, off: int) -> tuple[np.ndarray, bool]:
    esz = v.dtype.itemsize
    shape = tuple(int(d) for d in v.shape)
    strides = tuple(int(s) for s in v.strides)
    numel = int(prod(shape)) if shape else 1
    if v.is_contiguous():
      lo, hi = off * esz, (off + numel) * esz
      if lo < 0 or hi > self.data.size:
        raise IndexError(f"OOB access on {v.render()}: bytes [{lo}, {hi}) vs {self.data.size}")
      return slice(lo, hi), True
    # General strided indexing
    if not shape:
      lo, hi = off * esz, (off + 1) * esz
      if lo < 0 or hi > self.data.size:
        raise IndexError(f"OOB access on {v.render()}: bytes [{lo}, {hi}) vs {self.data.size}")
      return slice(lo, hi), True
    idx = np.full(shape, off, dtype=np.int64)
    for ax, (d, st) in enumerate(zip(shape, strides)):
      if d > 1 and st != 0:
        bcast = [1] * len(shape)
        bcast[ax] = d
        idx = idx + (np.arange(d, dtype=np.int64) * st).reshape(bcast)
    bidx = idx[..., None] * esz + np.arange(esz, dtype=np.int64)
    if bidx.size and (int(bidx.min()) < 0 or int(bidx.max()) >= self.data.size):
      raise IndexError(f"OOB strided access on {v.render()} (max byte {int(bidx.max())} vs {self.data.size})")
    return bidx.ravel(), False

  def read_raw(self, v: View, off: int, *, check_poison: bool = True, ctx: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Read raw typed storage array for view `v` at evaluated offset `off`. Returns `(typed_arr, zeroacc_elem_mask)`."""
    if v.buf.dst and v.dtype is not v.buf.dtype:
      return self._read_dst_reinterpreted(v, off, check_poison=check_poison, ctx=ctx)
    sel, is_contig = self._byte_indices(v, off)
    if check_poison and self.poison:
      init_slice = self.init[sel]
      if not bool(np.all(init_slice)):
        raise PoisonReadError(f"uninitialized read of {v.render()} ({ctx})")
    raw_u8 = self.data[sel].copy() if is_contig else self.data[sel]
    z_bytes = self.zeroacc[sel]
    shape = tuple(int(d) for d in v.shape)
    np_dt = _DT_TO_NP[v.dtype]
    arr = raw_u8.view(np_dt).reshape(shape) if shape else raw_u8.view(np_dt).reshape(())
    esz = v.dtype.itemsize
    z_elem = z_bytes.reshape(-1, esz).any(axis=-1).reshape(shape) if shape else np.array(bool(z_bytes.any()))
    return arr, z_elem

  def _read_dst_reinterpreted(self, v: View, off: int, *, check_poison: bool = True, ctx: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Model physical Blackhole Dst `adj16`/`adj32` swizzle for `Dst.read(dtype)`."""
    b = self.buf
    if check_poison and self.poison and not bool(np.all(self.init)):
      raise PoisonReadError(f"uninitialized reinterpreted Dst read of {v.render()} ({ctx})")
    old_wide, new_wide = b.dtype.itemsize == 4, v.dtype.itemsize == 4
    if old_wide == new_wide:
      # Same width: pure bitcast without swizzle change
      raw = self.data.view(_DT_TO_NP[v.dtype]).reshape(b.shape)
    elif old_wide and not new_wide:
      # 32-bit -> 16-bit physical Dst layout
      n32 = b.numel // 16
      wide_u32 = self.data.view(np.uint32).reshape(n32, 16)
      phys = np.zeros((2 * n32, 16), dtype=np.uint16)
      for i in range(n32):
        r = wide_u32[i]
        phys[adj32(i)] = (r >> np.uint32(16)).astype(np.uint16)
        phys[adj32(i) + 8] = ((r & np.uint32(0x8000)) | ((r & np.uint32(255)) << np.uint32(7)) | ((r >> np.uint32(8)) & np.uint32(127))).astype(np.uint16)
      narrow_u16 = phys[[adj16(i) for i in range(2 * n32)]]
      raw = narrow_u16.view(_DT_TO_NP[v.dtype]).reshape(-1)
    else:
      # 16-bit -> 32-bit physical Dst layout
      n16 = b.numel // 16
      narrow_u16 = self.data.view(np.uint16).reshape(n16, 16)
      phys = np.zeros((n16, 16), dtype=np.uint16)
      for i in range(n16):
        phys[adj16(i)] = narrow_u16[i]
      n32 = n16 // 2
      wide_u32 = np.empty((n32, 16), dtype=np.uint32)
      for i in range(n32):
        hi = phys[adj32(i)].astype(np.uint32)
        lo_enc = phys[adj32(i) + 8].astype(np.uint32)
        lo = ((lo_enc & np.uint32(0x7F80)) >> np.uint32(7)) | ((lo_enc & np.uint32(0x7F)) << np.uint32(8)) | (lo_enc & np.uint32(0x8000))
        wide_u32[i] = (hi << np.uint32(16)) | lo
      raw = wide_u32.view(_DT_TO_NP[v.dtype]).reshape(-1)
    # Apply view offset, shape, strides on `raw`
    flat = raw.ravel()
    shape = tuple(int(d) for d in v.shape)
    strides = tuple(int(s) for s in v.strides)
    idx = np.full(shape, off, dtype=np.int64)
    for ax, (d, st) in enumerate(zip(shape, strides)):
      if d > 1 and st != 0:
        bcast = [1] * len(shape)
        bcast[ax] = d
        idx = idx + (np.arange(d, dtype=np.int64) * st).reshape(bcast)
    out = flat[idx].copy()
    return out, np.zeros(shape, dtype=np.bool_)

  def write_raw(self, v: View, off: int, arr: np.ndarray, *, zeroacc: bool = False):
    sel, _ = self._byte_indices(v, off)
    np_dt = _DT_TO_NP[v.dtype]
    raw_u8 = np.ascontiguousarray(arr, dtype=np_dt).view(np.uint8).ravel()
    self.data[sel] = raw_u8
    self.init[sel] = True
    self.zeroacc[sel] = zeroacc

@dataclass
class BankState:
  data: np.ndarray   # (faces, rows, 16) float32 or int32
  dtype: DType

# **** Host Input Wrapper (optional convenience alongside plain NumPy arrays) ****

@dataclass(frozen=True)
class HostBuf:
  """Pair a NumPy array (or per-core dict for L1) with an explicit `Spec`."""
  data: np.ndarray | dict[int, np.ndarray]
  spec: Spec

def host_buf(arr: np.ndarray | dict[int, np.ndarray], spec: Spec) -> HostBuf:
  return HostBuf(arr, spec)

def _pad_logical_to_physical(arr: np.ndarray, spec: Spec) -> np.ndarray:
  """Pad a logical-shaped array into physical tiled shape (matching `Tensor.from_numpy`)."""
  physical = storage_shape(spec.shape, spec.dtype)
  valid = spec.valid
  if not valid or spec.dtype in dtypes.bfps:
    return np.ascontiguousarray(arr)
  logical = spec.logical_shape
  if arr.shape != logical:
    if arr.shape == physical:
      return np.ascontiguousarray(arr)
    raise ValueError(f"expected logical shape {logical} (or physical {physical}), got {arr.shape}")
  rank = len(valid.extent)
  if rank == 1:
    padded = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, int(prod(physical[-3:])) - logical[-1])])
  else:
    nr, nc = valid.grid(physical)
    h, w = physical[-2:]
    padded = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, nr * h - logical[-2]), (0, nc * w - logical[-1])])
    padded = padded.reshape(*logical[:-2], nr, h, nc, w).swapaxes(-3, -2)
  return np.ascontiguousarray(padded.reshape(physical))

def _extract_logical_from_physical(arr: np.ndarray, buf: Buf) -> np.ndarray:
  """Extract logical shape from physical output array (matching `Tensor.numpy`)."""
  valid = buf.result.valid if buf.result else buf.valid
  shape = buf.public_shape
  arr = arr.reshape(storage_shape(shape, buf.dtype))
  if not valid or buf.dtype in dtypes.bfps:
    return arr
  logical = valid.logical(shape)
  if len(valid.extent) == 1:
    return arr.reshape(*logical[:-1], -1)[..., :logical[-1]].copy()
  nr, nc = valid.grid(shape)
  h, w = shape[-2:]
  dense = arr.reshape(*logical[:-2], nr, nc, h, w).swapaxes(-3, -2).reshape(*logical[:-2], nr * h, nc * w)
  return dense[..., :logical[-2], :logical[-1]].copy()

# **** SFPU 32-Lane Evaluator ****

def _fp16_lut_word(w: int) -> tuple[float, float]:
  def dec(h: int) -> float:
    return 0.0 if h == 0x7C00 else float(struct.unpack("<e", struct.pack("<H", h))[0])
  return dec(w & 0xFFFF), dec((w >> 16) & 0xFFFF)

def _eval_lut6(x: np.ndarray, reg_words: tuple[int, ...], mode: int) -> np.ndarray:
  slopes, offsets = [], []
  for w in reg_words[:3]: slopes.extend(_fp16_lut_word(w))
  for w in reg_words[3:6]: offsets.extend(_fp16_lut_word(w))
  cut = (mode & 3) + 1
  odd = bool(mode & 4)
  ax = np.abs(x).astype(np.float32)
  # Breakpoints: [0, 0.5), [0.5, 1.0), [1.0, 1.5), [1.5, 2.0), [2.0, cut), [cut, inf)
  idx = np.where(ax < 0.5, 0,
        np.where(ax < 1.0, 1,
        np.where(ax < 1.5, 2,
        np.where(ax < 2.0, 3,
        np.where(ax < float(cut), 4, 5)))))
  s_arr = np.array(slopes, dtype=np.float32)[idx]
  o_arr = np.array(offsets, dtype=np.float32)[idx]
  y = (s_arr * ax + o_arr).astype(np.float32)
  if odd: y = np.where(x < 0, -y, y)
  return y

def _broadcast_32(val: Any, dtype: DType) -> np.ndarray:
  if dtype is dtypes.bool: return np.full(32, bool(val), dtype=np.bool_)
  if dtypes.is_float(dtype): return np.full(32, np.float32(val), dtype=np.float32)
  return np.full(32, np.int32(int(val) & 0xFFFFFFFF if int(val) >= 2**31 else int(val)), dtype=np.int32)

# **** Core Interpreter Engine ****

class _Interpreter:
  def __init__(self, k: Kernel, inputs: dict[Buf | Var, Any], *,
               poison: bool = True, strict_zeroacc: bool = False,
               link_fn: Callable | None = None, body: tuple[Node, ...] | None = None):
    self.k = k
    self.cores = int(k.cores)
    self.poison = poison
    self.strict_zeroacc = strict_zeroacc
    self.link_fn = link_fn
    self.body = k.body if body is None else body

    self.dram: dict[Buf, MemBuf] = {}
    self.l1: list[dict[Buf, MemBuf]] = [{} for _ in range(self.cores)]
    self.dst: list[dict[Buf, MemBuf]] = [{} for _ in range(self.cores)]
    self.srca: list[BankState | None] = [None] * self.cores
    self.srcb: list[BankState | None] = [None] * self.cores
    self.param_vals: dict[Var, int] = {}

    self.workers: dict[int, int] = {
      worker_y(c % GRID_ROWS) * 64 + worker_x(c // GRID_ROWS): c
      for c in range(self.cores)
    }

    # Allocate all buffers declared in params and bufs
    all_bufs: list[Buf] = []
    seen_ids: set[int] = set()
    for b in (*k.params, *k.bufs, *k.outputs):
      if isinstance(b, Buf) and id(b) not in seen_ids:
        seen_ids.add(id(b))
        all_bufs.append(b)
    # Also scan IR body in case lowered IR introduced new Bufs not in k.bufs
    self._discover_bufs(self.body, all_bufs, seen_ids)

    for b in all_bufs:
      if b.dram:
        self.dram[b] = MemBuf(b, poison=poison)
      elif b.l1:
        for c in range(self.cores):
          self.l1[c][b] = MemBuf(b, poison=poison)
      elif b.dst:
        for c in range(self.cores):
          self.dst[c][b] = MemBuf(b, poison=poison)

    # Load provided inputs
    for key, val in inputs.items():
      if isinstance(key, Var):
        self.param_vals[key] = int(val)
      elif isinstance(key, Buf):
        if key.dram:
          self.dram[key].load_bytes(self._prep_input_bytes(key, val))
        elif key.l1:
          if isinstance(val, dict):
            for c, arr in val.items():
              self.l1[c][key].load_bytes(self._prep_input_bytes(key, arr))
          else:
            raw = self._prep_input_bytes(key, val)
            for c in range(self.cores):
              if key.core_mask is None or (key.core_mask >> c & 1):
                self.l1[c][key].load_bytes(raw)
        else:
          raise ValueError(f"cannot pass Dst buffer {key.tag} as input")
      else:
        raise TypeError(f"unexpected input key {key!r}")

  def _discover_bufs(self, nodes, all_bufs: list[Buf], seen_ids: set[int]):
    for n in nodes:
      if isinstance(n, Scope):
        for b in n.locals:
          if id(b) not in seen_ids: seen_ids.add(id(b)); all_bufs.append(b)
        self._discover_bufs(n.body, all_bufs, seen_ids)
      else:
        for v in (*n.read_views, *n.write_views):
          if id(v.buf) not in seen_ids: seen_ids.add(id(v.buf)); all_bufs.append(v.buf)

  def _prep_input_bytes(self, b: Buf, val: Any) -> np.ndarray:
    arr = np.asarray(val)
    if arr.nbytes == b.slot_bytes:
      return np.ascontiguousarray(arr).view(np.uint8).ravel()
    # Allow logical-shaped array for valid-padded buffers
    if b.valid and b.dtype not in dtypes.bfps:
      spec = Spec(b.public_shape, b.dtype, b.space, layout=b.layout, valid=b.valid)
      arr = _pad_logical_to_physical(arr, spec)
      if arr.nbytes == b.slot_bytes:
        return np.ascontiguousarray(arr).view(np.uint8).ravel()
    raise ValueError(f"input for {b.tag}: got {arr.nbytes} B (shape {arr.shape}, {arr.dtype}), expected {b.slot_bytes} B ({b.shape}, {b.dtype})")

  def _buf_mem(self, b: Buf, c: int) -> MemBuf:
    if b.dram: return self.dram[b]
    if b.l1: return self.l1[c][b]
    return self.dst[c][b]

  def _coord_of(self, c: int) -> int:
    return worker_y(c % GRID_ROWS) * 64 + worker_x(c // GRID_ROWS)

  def _eval_sym(self, expr: Sym | int, c: int, env: dict[str | Var, int], *, ctx: str = "") -> int | bool:
    if isinstance(expr, int): return expr
    if isinstance(expr, Const): return expr.val
    # Resolve any scalar L1 Vars dynamically
    local = env
    scalar_vars = [v for v in expr.vars() if v.kind == "scalar"]
    if scalar_vars:
      local = env.copy()
      for sv in scalar_vars:
        v: View = sv.ref
        off = int(self._eval_sym(v.offset, c, env, ctx=ctx))
        raw, _ = self._buf_mem(v.buf, c).read_raw(v, off, ctx=f"scalar {ctx}")
        local[sv] = int(raw.item())
    return expr.eval(local)

  def _eval_view_off(self, v: View, c: int, env: dict[str | Var, int], *, ctx: str = "") -> int:
    for chk in v.checks:
      if not bool(self._eval_sym(chk, c, env, ctx=ctx)):
        raise IndexError(f"view bounds check {chk.render()} failed on {v.render()} (core {c}, {ctx})")
    return int(self._eval_sym(v.offset, c, env, ctx=ctx))

  def run(self):
    envs = {}
    for c in range(self.cores):
      e: dict[str | Var, int] = {
        "core_id": c, "core_x": c // GRID_ROWS, "core_y": c % GRID_ROWS,
      }
      e.update(self.param_vals)
      envs[c] = e
    self._exec_nodes(self.body, list(range(self.cores)), envs)

  def _exec_nodes(self, nodes: tuple[Node, ...], active: list[int], envs: dict[int, dict[str | Var, int]]):
    if not active: return
    for n in nodes:
      if isinstance(n, Scope):
        if n.is_guard:
          sub = [c for c in active if bool(self._eval_sym(n.cond, c, envs[c], ctx=n.render()))]
          if sub:
            self._exec_nodes(n.body, sub, envs)
        else:
          counts = {}
          for c in active:
            cnt = int(self._eval_sym(n.n, c, envs[c], ctx=n.render()))
            if cnt < 0: raise RuntimeError(f"negative loop count {cnt} on core {c} in {n.render()}")
            counts[c] = cnt
          max_trips = max(counts.values(), default=0)
          for i in range(max_trips):
            sub = [c for c in active if i < counts[c]]
            for c in sub:
              envs[c][n.var] = i
              for lb in n.locals:
                if lb.l1: self.l1[c][lb].reset()
                elif lb.dst: self.dst[c][lb].reset()
            self._exec_nodes(n.body, sub, envs)
          for c in active:
            envs[c].pop(n.var, None)
      else:
        self._exec_stmt(n, active, envs)

  def _exec_stmt(self, s: Stmt, active: list[int], envs: dict[int, dict[str | Var, int]]):
    if isinstance(s, Barrier):
      self._exec_barrier(s, active, envs)
    elif isinstance(s, Copy):
      self._exec_copy(s, active, envs)
    else:
      for c in active:
        self._exec_local_stmt(s, c, envs[c])

  def _exec_barrier(self, s: Barrier, active: list[int], envs: dict[int, dict[str | Var, int]]):
    g = s.route
    groups: dict[tuple[int, int], list[int]] = {}
    for c in active:
      key = (int(self._eval_sym(g.coord, c, envs[c])), int(self._eval_sym(g.rect, c, envs[c])))
      groups.setdefault(key, []).append(c)
    for key, members in groups.items():
      expected_n = int(self._eval_sym(g.n, members[0], envs[members[0]]))
      if len(members) != expected_n:
        raise RuntimeError(f"Barrier group {key} has {len(members)} active cores, expected {expected_n}")

  def _exec_copy(self, s: Copy, active: list[int], envs: dict[int, dict[str | Var, int]]):
    r = s.route
    if r is None:
      for c in active:
        s_off = self._eval_view_off(s.src, c, envs[c], ctx="copy src")
        d_off = self._eval_view_off(s.dst, c, envs[c], ctx="copy dst")
        raw, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"copy core {c}")
        self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, raw)
      return

    if isinstance(r, Group):
      groups: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
      for c in active:
        coord_v = int(self._eval_sym(r.coord, c, envs[c]))
        rect_v = int(self._eval_sym(r.rect, c, envs[c]))
        me_v = int(self._eval_sym(r.me, c, envs[c]))
        lead_v = int(self._eval_sym(r.lead, c, envs[c]))
        groups.setdefault((coord_v, rect_v), []).append((c, me_v, lead_v))
      # Snapshot from each group's leader before writing to all group members
      deliveries = []
      for key, members in groups.items():
        leaders = [c for c, me_v, lead_v in members if me_v == lead_v]
        if len(leaders) != 1:
          raise RuntimeError(f"Group multicast {key}: expected 1 leader, got {leaders}")
        leader = leaders[0]
        s_off = self._eval_view_off(s.src, leader, envs[leader], ctx="multicast src")
        payload, _ = self._buf_mem(s.src.buf, leader).read_raw(s.src, s_off, ctx=f"multicast core {leader}")
        for c, _, _ in members:
          d_off = self._eval_view_off(s.dst, c, envs[c], ctx="multicast dst")
          deliveries.append((c, d_off, payload))
      for c, d_off, payload in deliveries:
        self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, payload)
      return

    if isinstance(r, Send):
      active_set = set(active)
      deliveries = []
      for c in active:
        to_coord = int(self._eval_sym(r.to, c, envs[c], ctx="send to"))
        if to_coord == 0: continue
        if to_coord not in self.workers or self.workers[to_coord] not in active_set:
          raise RuntimeError(f"Send from core {c} targets inactive coord {to_coord:#x}")
        peer = self.workers[to_coord]
        frm_coord = int(self._eval_sym(r.frm, peer, envs[peer], ctx="send frm"))
        if frm_coord != self._coord_of(c):
          raise RuntimeError(f"Unmatched Send: core {c} -> core {peer}, peer expects {frm_coord:#x}")
        s_off = self._eval_view_off(s.src, c, envs[c], ctx="send src")
        d_off = self._eval_view_off(s.dst, c, envs[c], ctx="send dst")
        payload, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"send core {c}")
        deliveries.append((peer, d_off, payload))
      for peer, d_off, payload in deliveries:
        self._buf_mem(s.dst.buf, peer).write_raw(s.dst, d_off, payload)
      return

    if isinstance(r, Gather):
      active_set = set(active)
      deliveries = []
      for c in active:
        to_coord = int(self._eval_sym(r.to, c, envs[c], ctx="gather to"))
        if to_coord == 0: continue
        if to_coord not in self.workers or self.workers[to_coord] not in active_set:
          raise RuntimeError(f"Gather from core {c} targets inactive coord {to_coord:#x}")
        peer = self.workers[to_coord]
        s_off = self._eval_view_off(s.src, c, envs[c], ctx="gather src")
        d_off = self._eval_view_off(s.dst, c, envs[c], ctx="gather dst")
        payload, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"gather core {c}")
        deliveries.append((peer, d_off, payload))
      for peer, d_off, payload in deliveries:
        self._buf_mem(s.dst.buf, peer).write_raw(s.dst, d_off, payload)
      return

    if isinstance(r, Atomic):
      if r.op != "add": raise NotImplementedError(f"unsupported atomic op {r.op}")
      for c in active:
        s_off = self._eval_view_off(s.src, c, envs[c], ctx="atomic src")
        d_off = self._eval_view_off(s.dst, c, envs[c], ctx="atomic dst")
        sv, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"atomic src core {c}")
        dv, _ = self._buf_mem(s.dst.buf, c).read_raw(s.dst, d_off, ctx=f"atomic dst core {c}")
        res = (int(dv.item()) + int(sv.item())) & 0xFFFFFFFF
        np_dt = _DT_TO_NP[s.dst.dtype]
        val = np.array(res, dtype=np.uint32).view(np_dt).reshape(s.dst.shape)
        self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, val)
      return

    if r is LINK:
      if self.link_fn is None:
        raise NotImplementedError("LINK transfer requires a multi-rank link_fn callback")
      payloads = {}
      d_offs = {}
      for c in active:
        s_off = self._eval_view_off(s.src, c, envs[c], ctx="link src")
        d_offs[c] = self._eval_view_off(s.dst, c, envs[c], ctx="link dst")
        raw, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"link core {c}")
        payloads[c] = raw
      received = self.link_fn(s.device, payloads)
      for c in active:
        self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_offs[c], received[c])
      return

    raise NotImplementedError(f"unsupported Copy route {r!r}")

  def _release_banks(self, c: int, rel: int):
    if rel & SRCA: self.srca[c] = None
    if rel & SRCB: self.srcb[c] = None

  def _get_bank(self, c: int, bank: int) -> BankState:
    st = self.srca[c] if bank == SRCA else self.srcb[c]
    if st is None:
      raise PoisonReadError(f"read of empty {'SrcA' if bank == SRCA else 'SrcB'} on core {c}")
    return st

  def _set_bank(self, c: int, bank: int, st: BankState):
    if bank == SRCA: self.srca[c] = st
    else: self.srcb[c] = st

  def _exec_local_stmt(self, s: Stmt, c: int, env: dict[str | Var, int]):
    if isinstance(s, Unpack):
      s_off = self._eval_view_off(s.src, c, env, ctx="unpack src")
      raw, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"unpack core {c}")
      vals = decode_storage_to_compute(raw, s.src.dtype)
      if s.tileize:
        # [rows, cols_tiles, 1, 16] -> [cols_tiles, rows, 16]
        vals = vals[:, :, 0, :].swapaxes(0, 1).copy()
      if s.transpose:
        vals = vals.swapaxes(-2, -1).copy()
      fshape = face_shape(s.src)
      vals = vals.reshape(fshape)
      if s.dst is not None:
        d_off = self._eval_view_off(s.dst, c, env, ctx="unpack dst")
        enc = encode_compute_to_storage(vals.reshape(s.dst.shape), s.dst.dtype)
        self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc)
      else:
        bank = 1 << s.unit
        faces = int(prod(fshape[:-2])) if len(fshape) > 2 else 1
        self._set_bank(c, bank, BankState(vals.reshape(faces, fshape[-2], 16).copy(), s.src.dtype))
      return

    if isinstance(s, Transpose):
      st = self._get_bank(c, SRCB)
      self.srcb[c] = BankState(st.data.swapaxes(-2, -1).copy(), st.dtype)
      return

    if isinstance(s, Release):
      self._release_banks(c, s.release)
      return

    if isinstance(s, Mov):
      if isinstance(s.src, int) and isinstance(s.dst, int):
        # SrcB -> SrcA
        st = self._get_bank(c, s.src)
        self._set_bank(c, s.dst, BankState(st.data.copy(), st.dtype))
      elif isinstance(s.src, View) and isinstance(s.dst, int):
        # Dst -> SrcA/SrcB
        s_off = self._eval_view_off(s.src, c, env, ctx="mov src")
        raw, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"mov core {c}")
        vals = decode_storage_to_compute(raw, s.src.dtype)
        faces = s.src.faces
        self._set_bank(c, s.dst, BankState(vals.reshape(faces, s.src.rows, 16).copy(), s.src.dtype))
      elif isinstance(s.src, int) and isinstance(s.dst, View):
        # SrcA/SrcB -> Dst
        st = self._get_bank(c, s.src)
        arr = self._apply_mov_bcast(st.data, s.dst.faces, s.dst.rows, s.bcast, s.row)
        d_off = self._eval_view_off(s.dst, c, env, ctx="mov dst")
        enc = encode_compute_to_storage(arr.reshape(s.dst.shape), s.dst.dtype)
        self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc)
      elif isinstance(s.src, View) and isinstance(s.dst, View):
        # Dst -> Dst (regroup or bcast)
        s_off = self._eval_view_off(s.src, c, env, ctx="mov dst->dst src")
        d_off = self._eval_view_off(s.dst, c, env, ctx="mov dst->dst dst")
        raw, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"mov dst->dst core {c}")
        vals = decode_storage_to_compute(raw, s.src.dtype)
        if s.regroup:
          out = vals.reshape(s.dst.shape)
        else:
          out = self._apply_mov_bcast(vals.reshape(s.src.faces, s.src.rows, 16), s.dst.faces, s.dst.rows, s.bcast, s.row).reshape(s.dst.shape)
        enc = encode_compute_to_storage(out, s.dst.dtype)
        self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc)
      self._release_banks(c, s.release)
      return

    if isinstance(s, Fill):
      d_off = self._eval_view_off(s.dst, c, env, ctx="fill")
      if dtypes.is_float(s.dst.dtype):
        vals = np.full(s.dst.shape, np.float32(s.value), dtype=np.float32)
      else:
        vals = np.full(s.dst.shape, np.int32(int(s.value)), dtype=np.int32)
      enc = encode_compute_to_storage(vals, s.dst.dtype)
      self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc, zeroacc=False)
      return

    if isinstance(s, ZeroDst):
      d_off = self._eval_view_off(s.dst, c, env, ctx="zeroacc")
      vals = np.zeros(s.dst.shape, dtype=np.float32 if dtypes.is_float(s.dst.dtype) else np.int32)
      enc = encode_compute_to_storage(vals, s.dst.dtype)
      self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc, zeroacc=True)
      return

    if isinstance(s, Mvmul):
      sa, sb = self._get_bank(c, SRCA), self._get_bank(c, SRCB)
      d_off = self._eval_view_off(s.dst, c, env, ctx="mvmul")
      raw_d, z_d = self._buf_mem(s.dst.buf, c).read_raw(s.dst, d_off, ctx=f"mvmul core {c}")
      acc = decode_storage_to_compute(raw_d, s.dst.dtype).reshape(s.dst.faces, s.dst.rows, 16)
      if s.pool:
        # ZEROACC acts as -inf for GMPOOL
        acc = np.where(z_d.reshape(acc.shape), np.float32(-np.inf), acc)
        peak = np.max(sa.data[0], axis=0, keepdims=True)  # (1, 16)
        res = np.maximum(acc[0], peak)[None, :, :]
      else:
        na, nb = sa.data.shape[0], sb.data.shape[0]
        res = acc.copy()
        for bi in range(nb):
          for ai in range(na):
            res[bi * na + ai] = (res[bi * na + ai] + (sb.data[bi] @ sa.data[ai])).astype(np.float32)
      enc = encode_compute_to_storage(res.reshape(s.dst.shape), s.dst.dtype)
      self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc, zeroacc=False)
      self._release_banks(c, s.release)
      return

    if isinstance(s, Elw):
      sa, sb = self._get_bank(c, SRCA), self._get_bank(c, SRCB)
      a = sa.data
      b = sb.data
      bc = Broadcast(s.bcast)
      if bc is Broadcast.COLUMN: b = np.broadcast_to(b[:, :, :1], a.shape)
      elif bc is Broadcast.ROW: b = np.broadcast_to(b[:1, :1, :], a.shape)
      elif bc is Broadcast.SCALAR: b = np.broadcast_to(b[:1, :1, :1], a.shape)
      if s.op == "add": res = a + b
      elif s.op == "sub": res = a - b
      elif s.op == "mul": res = a * b
      else: raise NotImplementedError(f"unsupported Elw op {s.op}")
      d_off = self._eval_view_off(s.dst, c, env, ctx=f"elw.{s.op}")
      if s.acc or s.op == "mul":
        raw_d, _ = self._buf_mem(s.dst.buf, c).read_raw(s.dst, d_off, ctx=f"elw.{s.op} core {c}")
        acc = decode_storage_to_compute(raw_d, s.dst.dtype).reshape(a.shape)
        res = acc + res
      enc = encode_compute_to_storage(res.reshape(s.dst.shape), s.dst.dtype)
      self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc, zeroacc=False)
      self._release_banks(c, s.release)
      return

    if isinstance(s, Sfpu):
      self._exec_sfpu(s, c, env)
      return

    if isinstance(s, SfpMacro):
      if s.expr is None:
        raise NotImplementedError("SfpMacro without spec expr cannot be interpreted at Choreography IR level")
      self._exec_sfpu(Sfpu(s.dst, s.expr, s.args, s.thread, s.span, origin=s.origin), c, env)
      return

    if isinstance(s, Pack):
      self._exec_pack(s, c, env)
      return

    raise TypeError(f"unsupported statement {type(s).__name__}: {s}")

  def _apply_mov_bcast(self, src: np.ndarray, dst_faces: int, dst_rows: int, bcast: int, row: int) -> np.ndarray:
    n_src, r_src, _ = src.shape
    bc = Broadcast(bcast)
    out = np.empty((dst_faces, dst_rows, 16), dtype=src.dtype)
    for t in range(dst_faces):
      f = src[t % n_src]
      if bc is Broadcast.NONE:
        if row or dst_rows < r_src: out[t] = f[row : row + dst_rows]
        else: out[t] = f[:dst_rows]
      elif bc is Broadcast.COLUMN:
        out[t] = np.broadcast_to(f[:dst_rows, :1], (dst_rows, 16))
      elif bc is Broadcast.ROW:
        out[t] = np.broadcast_to(f[row : row + 1, :], (dst_rows, 16))
      elif bc is Broadcast.SCALAR:
        out[t] = np.broadcast_to(f[row : row + 1, :1], (dst_rows, 16))
    return out

  def _exec_sfpu(self, s: Sfpu, c: int, env: dict[str | Var, int]):
    if s.reduce:
      self._exec_sfpu_reduce(s, c, env)
      return
    expr, args = bind_lane(s.expr, s.args)
    dst = s.dst
    n_faces, rows = dst.faces, dst.rows
    # Snapshot all input Views and Sym scalars up front (before writing dst, for in-place ops!)
    arg_vals: list[Any] = []
    for a in args:
      if isinstance(a, View):
        off = self._eval_view_off(a, c, env, ctx="sfpu arg")
        raw, z_mask = self._buf_mem(a.buf, c).read_raw(a, off, ctx=f"sfpu arg core {c}")
        if self.strict_zeroacc and bool(np.any(z_mask)):
          raise ZeroAccSfpuError(f"SFPU reads raw ZEROACC Dst {a.render()} on core {c}")
        comp = decode_storage_to_compute(raw, a.dtype).reshape(a.faces, a.rows, 16)
        arg_vals.append(("view", a, comp))
      elif isinstance(a, Var) and a.kind == "scalar":
        # Scalar L1 ref: keep raw 32-bit bits so float32 L1 scalars aren't truncated to int!
        v: View = a.ref
        off = self._eval_view_off(v, c, env, ctx="sfpu l1 scalar")
        raw, _ = self._buf_mem(v.buf, c).read_raw(v, off, ctx=f"sfpu l1 scalar core {c}")
        bits_u32 = int(np.ascontiguousarray(raw).view(np.uint32).item())
        arg_vals.append(("raw32", bits_u32))
      elif isinstance(a, Sym):
        val = int(self._eval_sym(a, c, env, ctx="sfpu sym"))
        arg_vals.append(("sym", val))
      else:
        raise TypeError(f"unsupported sfpu arg {a!r}")

    out_dt = np.float32 if dtypes.is_float(dst.dtype) else np.int32
    out = np.empty((n_faces, rows, 16), dtype=out_dt)

    def load_vec(slot: int, face_i: int, r0: int, odd: int, off_units: int = 0) -> np.ndarray:
      kind = arg_vals[slot][0]
      if kind == "raw32":
        return arg_vals[slot][1]
      if kind == "sym":
        return arg_vals[slot][1]
      _, av, comp = arg_vals[slot]
      # Compute Dst address in units of 2 rows (16 per face, 4 per 4-row group, +2 for odd cols)
      start = (r0 + 2 * odd) if av.faces == 1 else (16 * face_i + r0 + 2 * odd)
      addr = start + off_units
      f_idx = addr // 16
      rem = addr % 16
      row_base = rem & ~3
      col_odd = 1 if (rem & 2) else 0
      vec = np.zeros((4, 8), dtype=comp.dtype)
      avail = min(4, max(0, av.rows - row_base))
      if avail > 0 and 0 <= f_idx < av.faces:
        vec[:avail, :] = comp[f_idx, row_base : row_base + avail, col_odd::2]
      return vec.reshape(32)

    # Evaluate each 32-lane vector (4 rows x 8 even/odd cols)
    for f_i in range(n_faces):
      for r0 in range(0, rows, 4):
        for odd in (0, 1):
          # Lane indices: 16 * row + col (for 4 rows starting at r0, 8 even or odd cols)
          r_ids = np.repeat(np.arange(r0, r0 + 4, dtype=np.int32), 8)
          c_ids = np.tile(np.arange(odd, 16, 2, dtype=np.int32), 4)
          lane_vec = r_ids * np.int32(16) + c_ids
          memo: dict[LaneExpr, np.ndarray] = {}

          def ev(u: LaneExpr) -> np.ndarray:
            if u in memo: return memo[u]
            res = _ev_node(u)
            memo[u] = res
            return res

          def _ev_node(u: LaneExpr) -> np.ndarray:
            if isinstance(u, LConst):
              return _broadcast_32(u.val, u.dtype)
            if isinstance(u, LParam):
              kind = arg_vals[u.slot][0]
              if kind == "raw32":
                bits_u32 = arg_vals[u.slot][1]
                if dtypes.is_float(u.dtype):
                  val = np.array(bits_u32, dtype=np.uint32).view(np.float32).item()
                  return np.full(32, val, dtype=np.float32)
                if u.dtype is dtypes.bool:
                  return np.full(32, bits_u32 != 0, dtype=np.bool_)
                return np.full(32, np.array(bits_u32, dtype=np.uint32).view(np.int32).item(), dtype=np.int32)
              if kind == "sym":
                return _broadcast_32(arg_vals[u.slot][1], u.dtype)
              vec = load_vec(u.slot, f_i, r0, odd)
              if u.dtype is dtypes.bool: return vec != 0
              if dtypes.is_float(u.dtype): return vec.astype(np.float32)
              return vec.astype(np.int32)
            if isinstance(u, LUnary):
              if dtypes.is_float(u.dtype) and u.op in _UNARY_MATH:
                return ev(_UNARY_MATH[u.op](u.x))
              x = ev(u.x)
              if u.op == "neg": return (-x).astype(x.dtype)
              if u.op == "not": return np.logical_not(x) if u.dtype is dtypes.bool else (~x).astype(np.int32)
              if u.op == "trunc": return np.trunc(x).astype(np.float32) if dtypes.is_float(u.dtype) else x
              if u.op == "stoch_round":
                if u.dtype is dtypes.bf16: return bf16_to_f32(f32_to_bf16(x))
                return x.astype(np.float16).astype(np.float32)
              raise NotImplementedError(f"unsupported LUnary {u.op}")
            if isinstance(u, LBinary):
              a, b = ev(u.a), ev(u.b)
              op = u.op
              if op == "add": return (a + b).astype(a.dtype)
              if op == "sub": return (a - b).astype(a.dtype)
              if op == "mul": return (a * b).astype(a.dtype)
              if op == "and": return np.logical_and(a, b) if u.dtype is dtypes.bool else (a & b).astype(np.int32)
              if op == "or": return np.logical_or(a, b) if u.dtype is dtypes.bool else (a | b).astype(np.int32)
              if op == "xor": return np.logical_xor(a, b) if u.dtype is dtypes.bool else (a ^ b).astype(np.int32)
              if op == "shl": return (a.astype(np.int32) << (b.astype(np.int32) & np.int32(31))).astype(np.int32)
              if op == "shr": return (a.astype(np.int32) >> (b.astype(np.int32) & np.int32(31))).astype(np.int32)
              if op == "lt": return (a < b).astype(np.bool_)
              if op == "eq": return (a == b).astype(np.bool_)
              if op == "ne": return (a != b).astype(np.bool_)
              if op == "min": return np.minimum(a, b).astype(a.dtype)
              if op == "max": return np.maximum(a, b).astype(a.dtype)
              raise NotImplementedError(f"unsupported LBinary {op}")
            if isinstance(u, LWhere):
              return np.where(ev(u.cond), ev(u.t), ev(u.f))
            if isinstance(u, LCast):
              x = ev(u.x)
              if u.bitcast:
                if dtypes.is_float(u.dtype): return np.ascontiguousarray(x).view(np.float32)
                if u.dtype is dtypes.i32: return np.ascontiguousarray(x).view(np.int32)
                raise NotImplementedError(f"unsupported bitcast to {u.dtype}")
              if u.dtype is dtypes.bool: return (x != 0).astype(np.bool_)
              if u.dtype is dtypes.f32: return x.astype(np.float32)
              if u.dtype is dtypes.bf16: return bf16_to_f32(f32_to_bf16(x.astype(np.float32)))
              if u.dtype is dtypes.f16: return x.astype(np.float32).astype(np.float16).astype(np.float32)
              if u.dtype is dtypes.i32:
                return np.trunc(x).astype(np.int32) if dtypes.is_float(u.x.dtype) else x.astype(np.int32)
              raise NotImplementedError(f"unsupported LCast {u.x.dtype} -> {u.dtype}")
            if isinstance(u, LSf):
              op = u.op
              if op == "lane": return lane_vec.copy()
              if op == "abs": return np.abs(ev(u.args[0])).astype(np.float32)
              if op == "at":
                p = u.args[0]
                assert isinstance(p, LParam)
                return load_vec(p.slot, f_i, r0, odd, int(u.args[1].val)).astype(
                  np.float32 if dtypes.is_float(u.dtype) else np.int32)
              if op == "ror8":
                return np.roll(ev(u.args[0]).reshape(4, 8), 1, axis=1).reshape(32)
              if op == "transpose":
                xs = [ev(x).reshape(4, 8) for x in u.args[:-1]]
                idx = int(u.args[-1].val)
                if len(xs) == 4:
                  return np.stack(xs, axis=0).swapaxes(0, 1)[idx].reshape(32)
                grp, sub = divmod(idx, 4)
                return np.stack(xs[4 * grp : 4 * grp + 4], axis=0).swapaxes(0, 1)[sub].reshape(32)
              if op == "arecip":
                with np.errstate(divide="ignore", invalid="ignore"):
                  return (np.float32(1.0) / ev(u.args[0]).astype(np.float32)).astype(np.float32)
              if op == "exexp":
                bits_u = np.ascontiguousarray(ev(u.args[0]), dtype=np.float32).view(np.uint32)
                return (((bits_u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - np.int32(127))
              if op == "exman":
                bits_u = np.ascontiguousarray(ev(u.args[0]), dtype=np.float32).view(np.uint32)
                return ((bits_u & np.uint32(0x7FFFFF)) | np.uint32(1 << 23)).astype(np.int32)
              if op == "setexp":
                bits_u = np.ascontiguousarray(ev(u.args[0]), dtype=np.float32).view(np.uint32)
                e = np.uint32(int(u.args[1].val) & 0xFF)
                return ((bits_u & np.uint32(0x807FFFFF)) | (e << np.uint32(23))).view(np.float32)
              if op == "lut":
                return _eval_lut6(ev(u.args[0]), tuple(int(a.val) for a in u.args[1:7]), int(u.args[7].val))
              raise NotImplementedError(f"unsupported LSf {op}")
            raise TypeError(f"unsupported LaneExpr {type(u).__name__}")

          vec = ev(expr).reshape(4, 8)
          avail = min(4, rows - r0)
          out[f_i, r0 : r0 + avail, odd::2] = vec[:avail, :]

    d_off = self._eval_view_off(dst, c, env, ctx="sfpu dst")
    enc = encode_compute_to_storage(out.reshape(dst.shape), dst.dtype)
    self._buf_mem(dst.buf, c).write_raw(dst, d_off, enc, zeroacc=False)

  def _exec_sfpu_reduce(self, s: Sfpu, c: int, env: dict[str | Var, int]):
    src, = s.read_views
    s_off = self._eval_view_off(src, c, env, ctx="sfpu reduce src")
    raw, z_mask = self._buf_mem(src.buf, c).read_raw(src, s_off, ctx=f"sfpu reduce core {c}")
    if self.strict_zeroacc and bool(np.any(z_mask)):
      raise ZeroAccSfpuError(f"SFPU reduce reads raw ZEROACC Dst {src.render()} on core {c}")
    vals = decode_storage_to_compute(raw, src.dtype)
    axes = tuple(s.axis)
    if s.reduce == "add":
      res = np.sum(vals, axis=axes, keepdims=True, dtype=np.float32 if dtypes.is_float(s.dst.dtype) else np.int32)
    elif s.reduce == "max":
      res = np.max(vals, axis=axes, keepdims=True)
    else:
      raise NotImplementedError(f"unsupported SFPU reduce {s.reduce}")
    # Squeeze reduced tile axes (< ndim-2); keep rows dim (=1 if reduced); broadcast cols back to 16 if reduced
    rank = src.ndim - 2
    squeeze_axes = tuple(a for a in axes if a < rank)
    if squeeze_axes: res = np.squeeze(res, axis=squeeze_axes)
    if (src.ndim - 1) in axes:
      res = np.broadcast_to(res, (*res.shape[:-1], FACE_COLS)).copy()
    d_off = self._eval_view_off(s.dst, c, env, ctx="sfpu reduce dst")
    enc = encode_compute_to_storage(res.reshape(s.dst.shape), s.dst.dtype)
    self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc, zeroacc=False)

  def _exec_pack(self, s: Pack, c: int, env: dict[str | Var, int]):
    s_off = self._eval_view_off(s.src, c, env, ctx="pack src")
    d_off = self._eval_view_off(s.dst, c, env, ctx="pack dst")
    raw_s, _ = self._buf_mem(s.src.buf, c).read_raw(s.src, s_off, ctx=f"pack src core {c}")
    vals = decode_storage_to_compute(raw_s, s.src.dtype).reshape(s.src.faces, s.src.rows, 16).copy()

    # ReLU
    if s.relu is True:
      vals = np.maximum(vals, np.float32(0.0) if dtypes.is_float(s.src.dtype) else np.int32(0))
    elif isinstance(s.relu, tuple):
      kind, thresh = s.relu
      t = np.float32(thresh)
      if kind == "min": vals = np.where(vals < t, np.float32(0.0), vals)
      elif kind == "max": vals = np.where(vals <= np.float32(0.0), np.float32(0.0), np.minimum(vals, t))

    # Edge mask + fill
    if s.rows < s.src.rows or s.cols < 16:
      fill_val = np.float32(s.fill if s.fill is not None else 0.0) if dtypes.is_float(s.src.dtype) else np.int32(int(s.fill or 0))
      if s.rows < s.src.rows: vals[:, s.rows:, :] = fill_val
      if s.cols < 16: vals[:, :, s.cols:] = fill_val

    # Untileize: (faces, rows, 16) -> (rows, faces, 1, 16)
    if s.untileize:
      vals = vals.swapaxes(0, 1)[:, :, None, :].copy()
    else:
      vals = vals.reshape(public_shape(s.dst.shape, s.dst.dtype))

    # L1 accumulation
    acc_on = bool(self._eval_sym(s.l1_acc, c, env, ctx="pack l1_acc")) if isinstance(s.l1_acc, Sym) else bool(s.l1_acc)
    if acc_on:
      raw_prev, _ = self._buf_mem(s.dst.buf, c).read_raw(s.dst, d_off, ctx=f"pack l1_acc core {c}")
      prev = decode_storage_to_compute(raw_prev, s.dst.dtype).reshape(vals.shape)
      vals = (prev + vals).astype(vals.dtype)

    enc = encode_compute_to_storage(vals, s.dst.dtype)
    self._buf_mem(s.dst.buf, c).write_raw(s.dst, d_off, enc)

# **** Public API ****

def interpret_ir(k: Kernel, inputs: dict[Buf | Var, Any], *,
                 poison: bool = True, strict_zeroacc: bool = False,
                 link_fn: Callable | None = None, body: tuple[Node, ...] | None = None,
                 raw: bool = False) -> dict[Buf, Any]:
  """Execute Layer 1 Choreography IR (or lowered body) directly on `inputs`.

  Returns a dict mapping each output `Buf` and mutable param `Buf` to its
  NumPy array (or `{core_id: array}` dict for L1 buffers).
  """
  eng = _Interpreter(k, inputs, poison=poison, strict_zeroacc=strict_zeroacc, link_fn=link_fn, body=body)
  eng.run()
  results: dict[Buf, Any] = {}
  targets = list(k.outputs) + [p for p in k.params if isinstance(p, Buf) and p.mutable and p not in k.outputs]
  for b in targets:
    if b.dram:
      mb = eng.dram[b]
      if poison and not bool(np.all(mb.init)):
        raise PoisonReadError(f"DRAM output {b.tag} was not completely initialized")
      arr = mb.data.view(_DT_TO_NP[b.dtype]).reshape(b.shape).copy()
      results[b] = arr if raw else _extract_logical_from_physical(arr, b)
    elif b.l1:
      per_core = {}
      for c in range(eng.cores):
        if b.core_mask is not None and not (b.core_mask >> c & 1): continue
        mb = eng.l1[c][b]
        if not bool(np.all(mb.init)):
          if b.core_mask is not None:
            raise PoisonReadError(f"L1 output {b.tag} not initialized on core {c}")
          continue
        arr = mb.data.view(_DT_TO_NP[b.dtype]).reshape(b.shape).copy()
        per_core[c] = arr if raw else _extract_logical_from_physical(arr, b)
      results[b] = per_core
  return results

def _infer_spec(ann: Any, arg: Any) -> Spec | int:
  if ann is int: return int(arg)
  if isinstance(arg, HostBuf): return arg.spec
  if not isinstance(arg, np.ndarray):
    raise TypeError(f"expected np.ndarray, HostBuf, or int; got {type(arg).__name__}")
  if isinstance(ann, Spec):
    dt = ann.dtype
    if isinstance(dt, DTypeUnion):
      inferred = _NP_TO_DT.get(arg.dtype.type)
      if inferred is None: raise TypeError(f"cannot infer dtype from {arg.dtype}")
      dt = inferred
    if ann.valid and arg.shape == ann.logical_shape:
      return replace(ann, dtype=dt)
    return Spec(arg.shape, dt, ann.space, layout=ann.layout, valid=ann.valid,
                value_range=ann.value_range, core_mask=ann.core_mask, mutable=ann.mutable)
  dt = _NP_TO_DT.get(arg.dtype.type)
  if dt is None: raise TypeError(f"unsupported numpy dtype {arg.dtype}")
  return Spec(arg.shape, dt)

def interpret(kernel: Kernel | KernelDef, *args,
              poison: bool = True, strict_zeroacc: bool = False,
              link_fn: Callable | None = None, raw: bool = False, **kwargs):
  """Trace (if `KernelDef`) and execute a kernel on NumPy arrays / `HostBuf`s / ints.

  Mutable DRAM NumPy array arguments are updated in-place.
  Returns `None` if the kernel has no outputs, a single output array if it has 1,
  or a tuple of output arrays otherwise.
  """
  if isinstance(kernel, KernelDef):
    sig = kernel.signature
    params = sig.args + ([sig.rest] * max(0, len(args) - len(sig.args)) if sig.rest else [])
    specs = tuple(_infer_spec(p.annotation, a) for p, a in zip(params, args))
    k = kernel.trace(*specs, **kwargs)
  elif isinstance(kernel, Kernel):
    k = kernel
  else:
    raise TypeError(f"expected Kernel or KernelDef, got {type(kernel).__name__}")

  # Map positional args to k.params (skipping output-only params appended at the end)
  input_params = [p for p in k.params if not (isinstance(p, Buf) and p.output)]
  if len(args) != len(input_params):
    raise TypeError(f"{k.name}: expected {len(input_params)} arguments, got {len(args)}")
  inputs: dict[Buf | Var, Any] = {}
  mut_targets: list[tuple[Buf, Any]] = []
  for p, a in zip(input_params, args):
    if isinstance(p, Var):
      inputs[p] = int(a)
    else:
      val = a.data if isinstance(a, HostBuf) else a
      inputs[p] = val
      if p.mutable: mut_targets.append((p, a))

  res = interpret_ir(k, inputs, poison=poison, strict_zeroacc=strict_zeroacc, link_fn=link_fn, raw=raw)

  # Propagate in-place mutations back to caller's mutable arrays/dicts
  for b, orig in mut_targets:
    updated = res[b]
    target = orig.data if isinstance(orig, HostBuf) else orig
    if isinstance(target, np.ndarray) and isinstance(updated, np.ndarray):
      target[...] = updated.reshape(target.shape)
    elif isinstance(target, dict) and isinstance(updated, dict):
      for cid, arr in updated.items():
        if cid in target: target[cid][...] = arr.reshape(target[cid].shape)
        else: target[cid] = arr

  if not k.outputs: return None
  outs = [res[b] for b in k.outputs]
  return outs[0] if len(outs) == 1 else tuple(outs)
