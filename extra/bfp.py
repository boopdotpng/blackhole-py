"""CLI and helper wrappers around `tinybh.runtime.buffer` BFP8/BFP4 face packing."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from tinygrad.dtype import dtypes
from tinybh.runtime.buffer import _pack_bfp, _unpack_bfp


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
  """Pack float faces `(..., 16, 16)` (or dense matrices with `tilize=True`) into Blackhole BFP8 uint8 `(..., 17, 16)`."""
  return _pack(arr, dt=dtypes.bfp8, group=group, tilize=tilize, transpose=transpose)


def pack_bfp4(arr: np.ndarray, *, group: int = 1, tilize: bool = False, transpose: bool = False) -> np.ndarray:
  """Pack float faces `(..., 16, 16)` (or dense matrices with `tilize=True`) into Blackhole BFP4 uint8 `(..., 9, 16)`."""
  return _pack(arr, dt=dtypes.bfp4, group=group, tilize=tilize, transpose=transpose)


def unpack_bfp8(raw: np.ndarray, *, group: int = 1, transpose: bool = False) -> np.ndarray:
  """Unpack Blackhole BFP8 uint8 `(..., 17, 16)` storage back into float32 `(..., 16, 16)` faces."""
  return _unpack(raw, dt=dtypes.bfp8, group=group, transpose=transpose)


def unpack_bfp4(raw: np.ndarray, *, group: int = 1, transpose: bool = False) -> np.ndarray:
  """Unpack Blackhole BFP4 uint8 `(..., 9, 16)` storage back into float32 `(..., 16, 16)` faces."""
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
