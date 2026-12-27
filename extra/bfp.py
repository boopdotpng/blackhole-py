"""Bit-exact Blackhole BFP8_B and BFP4_B face packing and unpacking (pure NumPy).

Blackhole BFP faces are 16x16 elements grouped into `group` faces (typically 1, 2, or 4)
that share a contiguous leading exponent header (`group * 16` uint8 bytes, bias 127,
one exponent per 16-element row) followed by signed-magnitude mantissas:

- BFP8 (`dtypes.bfp8`): 1 sign + 7 magnitude bits per element -> physical shape `(..., 17, 16)` uint8.
- BFP4 (`dtypes.bfp4`): 1 sign + 3 magnitude bits, 2 columns per byte (`lo | (hi << 4)`) -> `(..., 9, 16)` uint8.

Zero magnitudes are always encoded as `+0` (never negative zero, which Blackhole unpacks as `-Inf`).
Upload packed arrays directly via `bh.Buffer.from_numpy(packed, dtypes.bfp8, layout=bh.TILED)`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _to_faces(arr: np.ndarray, *, tilize: bool, transpose: bool) -> np.ndarray:
  a = np.asarray(arr, dtype=np.float32)
  if tilize:
    if a.ndim < 2:
      raise ValueError(f"tilize requires at least 2 dims, got {a.shape}")
    h, w = a.shape[-2:]
    nr, nc = (h + 15) // 16, (w + 15) // 16
    if (h, w) != (nr * 16, nc * 16):
      a = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, nr * 16 - h), (0, nc * 16 - w)])
    a = a.reshape(*a.shape[:-2], nr, 16, nc, 16).swapaxes(-3, -2)
  elif a.ndim < 2 or a.shape[-2:] != (16, 16):
    raise ValueError(f"expected trailing (16, 16) faces (or pass tilize=True), got {a.shape}")
  if transpose:
    a = a.swapaxes(-2, -1)
  return np.ascontiguousarray(a)


def _pack(arr: np.ndarray, *, mag_bits: int, group: int = 1, tilize: bool = False, transpose: bool = False) -> np.ndarray:
  faces = _to_faces(arr, tilize=tilize, transpose=transpose)
  if group < 1:
    raise ValueError("group must be >= 1")
  if group > 1 and (faces.ndim < 3 or faces.shape[-3] != group):
    raise ValueError(f"group={group} expects axis -3 to have size {group}, got faces shape {faces.shape}")

  # Round via BF16 exponent/mantissa layout to match Blackhole's BFP_B shared 8-bit exponent.
  bits = faces.view(np.uint32)
  sign = ((bits >> 31) & 1).astype(np.uint8)
  exp = ((bits >> 23) & 0xFF).astype(np.int32)
  mant = (bits & 0x7FFFFF).astype(np.int32)
  is_nz = (exp > 0) & (exp < 0xFF)
  eff_exp = np.where(is_nz, exp, 0)
  se = eff_exp.max(axis=-1, keepdims=True)
  shift = np.clip(se - eff_exp, 0, 24)

  # Convert 24-bit significand (1.mant) into `mag_bits` rounded magnitude under shared exponent `se`.
  # Value represented by `mag` is `mag * 2^(se - 127 - (mag_bits - 1))`, so right-shift is (24 - mag_bits) + shift.
  rshift = (24 - mag_bits) + shift
  sig = np.where(is_nz & (shift <= mag_bits), (1 << 23) | mant, 0)
  half = np.where(rshift > 0, np.left_shift(1, np.minimum(rshift - 1, 30)), 0)
  mag = np.where(sig > 0, (sig + half) >> np.minimum(rshift, 30), 0)
  max_mag = (1 << mag_bits) - 1
  mag = np.minimum(mag, max_mag).astype(np.uint8)

  if mag_bits == 7:
    m_bytes = np.where(mag == 0, 0, (sign << 7) | mag).astype(np.uint8)
    out_rows = 17
  elif mag_bits == 3:
    nib = np.where(mag == 0, 0, (sign << 3) | mag).astype(np.uint8)
    m_bytes = (nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8)
    out_rows = 9
  else:
    raise ValueError(f"unsupported mag_bits={mag_bits}")

  se_u8 = se[..., 0].astype(np.uint8)
  if group == 1:
    exps = se_u8[..., None, :]
    mants = m_bytes.reshape(*faces.shape[:-2], out_rows - 1, 16)
    return np.ascontiguousarray(np.concatenate([exps, mants], axis=-2))

  prefix = faces.shape[:-3]
  exps = se_u8.reshape(*prefix, -1)
  mants = m_bytes.reshape(*prefix, -1)
  return np.ascontiguousarray(np.concatenate([exps, mants], axis=-1).reshape(*faces.shape[:-2], out_rows, 16))


def _unpack(raw: np.ndarray, *, mag_bits: int, group: int = 1, transpose: bool = False) -> np.ndarray:
  out_rows = 17 if mag_bits == 7 else 9
  a = np.asarray(raw, dtype=np.uint8)
  if a.ndim < 2 or a.shape[-2:] != (out_rows, 16):
    raise ValueError(f"expected trailing ({out_rows}, 16) uint8 BFP storage, got {a.shape}")
  if group > 1 and (a.ndim < 3 or a.shape[-3] != group):
    raise ValueError(f"group={group} expects axis -3 to have size {group}, got {a.shape}")

  if group == 1:
    e = a[..., :1, :].reshape(*a.shape[:-2], 16, 1).astype(np.int32)
    m_raw = a[..., 1:, :]
  else:
    prefix = a.shape[:-3]
    flat = a.reshape(*prefix, -1)
    e = flat[..., : group * 16].reshape(*prefix, group, 16, 1).astype(np.int32)
    m_raw = flat[..., group * 16 :]

  if mag_bits == 7:
    m = m_raw.reshape(*a.shape[:-2], 16, 16)
    sign = np.where((m & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7F).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 6)
  else:
    mp = m_raw.reshape(*a.shape[:-2], 16, 8)
    m = np.empty((*a.shape[:-2], 16, 16), dtype=np.uint8)
    m[..., 0::2], m[..., 1::2] = mp & 0xF, (mp >> 4) & 0xF
    sign = np.where((m & 0x8) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 2)

  if transpose:
    val = val.swapaxes(-2, -1)
  return np.ascontiguousarray(val)


def pack_bfp8(arr: np.ndarray, *, group: int = 1, tilize: bool = False, transpose: bool = False) -> np.ndarray:
  """Pack float faces `(..., 16, 16)` (or dense matrices with `tilize=True`) into Blackhole BFP8 uint8 `(..., 17, 16)`."""
  return _pack(arr, mag_bits=7, group=group, tilize=tilize, transpose=transpose)


def pack_bfp4(arr: np.ndarray, *, group: int = 1, tilize: bool = False, transpose: bool = False) -> np.ndarray:
  """Pack float faces `(..., 16, 16)` (or dense matrices with `tilize=True`) into Blackhole BFP4 uint8 `(..., 9, 16)`."""
  return _pack(arr, mag_bits=3, group=group, tilize=tilize, transpose=transpose)


def unpack_bfp8(raw: np.ndarray, *, group: int = 1, transpose: bool = False) -> np.ndarray:
  """Unpack Blackhole BFP8 uint8 `(..., 17, 16)` storage back into float32 `(..., 16, 16)` faces."""
  return _unpack(raw, mag_bits=7, group=group, transpose=transpose)


def unpack_bfp4(raw: np.ndarray, *, group: int = 1, transpose: bool = False) -> np.ndarray:
  """Unpack Blackhole BFP4 uint8 `(..., 9, 16)` storage back into float32 `(..., 16, 16)` faces."""
  return _unpack(raw, mag_bits=3, group=group, transpose=transpose)


def main(argv: list[str] | None = None) -> None:
  ap = argparse.ArgumentParser(description="Pack a .npy tensor into Blackhole BFP8 or BFP4 uint8 faces")
  ap.add_argument("src", type=Path, help="input .npy float array")
  ap.add_argument("dst", type=Path, help="output .npy uint8 packed array")
  ap.add_argument("--fmt", choices=("bfp8", "bfp4"), default="bfp8")
  ap.add_argument("--group", type=int, default=1, help="faces per shared exponent header (1, 2, or 4)")
  ap.add_argument("--tilize", action="store_true", help="tilize dense trailing (H, W) into 16x16 faces first")
  ap.add_argument("--transpose", action="store_true", help="transpose each 16x16 face before packing")
  args = ap.parse_args(argv)
  arr = np.load(args.src)
  fn = pack_bfp8 if args.fmt == "bfp8" else pack_bfp4
  packed = fn(arr, group=args.group, tilize=args.tilize, transpose=args.transpose)
  np.save(args.dst, packed)
  print(f"packed {arr.shape} {arr.dtype} -> {packed.shape} {args.fmt} ({packed.nbytes} B) -> {args.dst}")


if __name__ == "__main__":
  main()
