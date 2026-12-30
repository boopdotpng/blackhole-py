"""CLI and helper wrappers for Blackhole BFP8/BFP4 face quantization."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from tinygrad.dtype import DType, dtypes
from tinybh.helpers import prod


def _pack_bfp(faces: np.ndarray, dt: DType, group: int) -> np.ndarray:
  mag_bits, out_rows = (7, 17) if dt is dtypes.bfp8 else (3, 9)
  prefix = faces.shape[:-2]
  nfaces = int(prod(prefix)) if prefix else 1
  if group < 1 or nfaces % group: raise ValueError(f"BFP group={group} does not divide {nfaces} faces")
  bits = np.ascontiguousarray(faces, dtype=np.float32).reshape(nfaces // group, group, 16, 16).view(np.uint32)
  sign, exp, mant = ((bits >> 31) & 1).astype(np.uint8), ((bits >> 23) & 0xFF).astype(np.int32), (bits & 0x7FFFFF).astype(np.int32)
  is_nz = (exp > 0) & (exp < 0xFF)
  eff_exp = np.where(is_nz, exp, 0)
  se = eff_exp.max(axis=-1, keepdims=True)
  shift = np.clip(se - eff_exp, 0, 24)
  rshift = (24 - mag_bits) + shift
  sig = np.where(is_nz & (shift <= mag_bits), (1 << 23) | mant, 0)
  half = np.where(rshift > 0, np.left_shift(1, np.minimum(rshift - 1, 30)), 0)
  mag = np.minimum(np.where(sig > 0, (sig + half) >> np.minimum(rshift, 30), 0), (1 << mag_bits) - 1).astype(np.uint8)
  signed = np.where(mag == 0, 0, (sign << mag_bits) | mag).astype(np.uint8)
  m_bytes = signed if mag_bits == 7 else (signed[..., 0::2] | (signed[..., 1::2] << 4)).astype(np.uint8)
  exps = se[..., 0].astype(np.uint8).reshape(nfaces // group, group * 16)
  return np.ascontiguousarray(np.concatenate([exps, m_bytes.reshape(nfaces // group, -1)], axis=-1).reshape(*prefix, out_rows, 16))


def _unpack_bfp(raw: np.ndarray, dt: DType, group: int) -> np.ndarray:
  mag_bits, out_rows = (7, 17) if dt is dtypes.bfp8 else (3, 9)
  a = np.asarray(raw, dtype=np.uint8)
  prefix = a.shape[:-2]
  nfaces = int(prod(prefix)) if prefix else 1
  if a.ndim < 2 or a.shape[-2:] != (out_rows, 16) or group < 1 or nfaces % group:
    raise ValueError(f"invalid {dt} storage shape {a.shape} for group={group}")
  flat = a.reshape(nfaces // group, group * out_rows * 16)
  e, m_raw = flat[:, :group * 16].reshape(nfaces // group, group, 16, 1).astype(np.int32), flat[:, group * 16:]
  if mag_bits == 7: m = m_raw.reshape(nfaces // group, group, 16, 16)
  else:
    mp = m_raw.reshape(nfaces // group, group, 16, 8)
    m = np.stack([mp & 0xF, (mp >> 4) & 0xF], axis=-1).reshape(nfaces // group, group, 16, 16)
  sbit, mmask = 1 << mag_bits, (1 << mag_bits) - 1
  val = np.where((m & sbit) != 0, -1.0, 1.0).astype(np.float32) * (m & mmask).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - (mag_bits - 1))
  return np.ascontiguousarray(val.reshape(*prefix, 16, 16))


def _to_faces(arr: np.ndarray, *, tilize: bool, transpose: bool) -> np.ndarray:
  a = np.asarray(arr, dtype=np.float32)
  if tilize:
    if a.ndim < 2: raise ValueError(f"tilize requires at least 2 dims, got {a.shape}")
    h, w = a.shape[-2:]
    nr, nc = (h + 15) // 16, (w + 15) // 16
    if (h, w) != (nr * 16, nc * 16): a = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, nr * 16 - h), (0, nc * 16 - w)])
    a = a.reshape(*a.shape[:-2], nr, 16, nc, 16).swapaxes(-3, -2)
  elif a.ndim < 2 or a.shape[-2:] != (16, 16):
    raise ValueError(f"expected trailing (16, 16) faces (or pass tilize=True), got {a.shape}")
  return np.ascontiguousarray(a.swapaxes(-2, -1) if transpose else a)


def _pack(arr: np.ndarray, *, dt, group: int = 1, tilize: bool = False, transpose: bool = False) -> np.ndarray:
  faces = _to_faces(arr, tilize=tilize, transpose=transpose)
  if group > 1 and (faces.ndim < 3 or faces.shape[-3] != group):
    raise ValueError(f"group={group} expects axis -3 to have size {group}, got faces shape {faces.shape}")
  return _pack_bfp(faces, dt, group)


def _unpack(raw: np.ndarray, *, dt, group: int = 1, transpose: bool = False) -> np.ndarray:
  a = np.asarray(raw, dtype=np.uint8)
  if group > 1 and (a.ndim < 3 or a.shape[-3] != group):
    raise ValueError(f"group={group} expects axis -3 to have size {group}, got {a.shape}")
  val = _unpack_bfp(a, dt, group)
  return np.ascontiguousarray(val.swapaxes(-2, -1) if transpose else val)


def pack_bfp8(arr: np.ndarray, *, group: int = 1, tilize: bool = False, transpose: bool = False) -> np.ndarray:
  return _pack(arr, dt=dtypes.bfp8, group=group, tilize=tilize, transpose=transpose)

def pack_bfp4(arr: np.ndarray, *, group: int = 1, tilize: bool = False, transpose: bool = False) -> np.ndarray:
  return _pack(arr, dt=dtypes.bfp4, group=group, tilize=tilize, transpose=transpose)

def unpack_bfp8(raw: np.ndarray, *, group: int = 1, transpose: bool = False) -> np.ndarray:
  return _unpack(raw, dt=dtypes.bfp8, group=group, transpose=transpose)

def unpack_bfp4(raw: np.ndarray, *, group: int = 1, transpose: bool = False) -> np.ndarray:
  return _unpack(raw, dt=dtypes.bfp4, group=group, transpose=transpose)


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
  packed = (pack_bfp8 if args.fmt == "bfp8" else pack_bfp4)(arr, group=args.group, tilize=args.tilize, transpose=args.transpose)
  np.save(args.dst, packed)
  print(f"packed {arr.shape} {arr.dtype} -> {packed.shape} {args.fmt} ({packed.nbytes} B) -> {args.dst}")


if __name__ == "__main__":
  main()
