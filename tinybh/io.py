"""Weights: safetensors files and the card's number formats, in numpy alone. numpy has no bfloat16, so here it's uint16, the upper half of a float32"""
from __future__ import annotations
import json, mmap, pathlib
from typing import Iterator, TYPE_CHECKING
import numpy as np
from tinybh.dtype import DType, dtypes
if TYPE_CHECKING: from tinybh.tensor import Tensor

# safetensors' name of a dtype -> (as numpy reads it, what it is)
DTYPES:dict[str, tuple[type, DType]] = {
  "F64": (np.float64, dtypes.float64), "F32": (np.float32, dtypes.float32), "F16": (np.float16, dtypes.float16), "BF16": (np.uint16, dtypes.bfloat16),
  "F8_E4M3": (np.uint8, dtypes.fp8e4m3), "F8_E5M2": (np.uint8, dtypes.fp8e5m2), "BOOL": (np.bool_, dtypes.bool),
  **{f"{k}{n}": (getattr(np, f"{name}{n}"), getattr(dtypes, f"{name}{n}")) for k,name in (("I", "int"), ("U", "uint")) for n in (8, 16, 32, 64)}}

# ***** formats *****

def to_bf16(x:np.ndarray) -> np.ndarray:
  """The nearest bfloat16, ties to even, as uint16. A NaN is 0x7fc0"""
  u = (x:=np.asarray(x, np.float32)).view(np.uint32)
  return np.where(np.isnan(x), np.uint32(0x7fc0), (u >> 16) + ((u & 0xffff) + (u >> 16 & 1) > 0x8000)).astype(np.uint16)
def from_bf16(x:np.ndarray) -> np.ndarray:
  if x.dtype != np.uint16: raise TypeError(f"bfloat16 is held as uint16, not {x.dtype}")
  return (x.astype(np.uint32) << 16).view(np.float32)
def repack_bf16(w:np.ndarray, faces:int=4) -> np.ndarray:
  """W[n, k] in bfloat16 for y = W @ x as mvmul reads it: [blocks, k/16, faces, 16 of k, 16 of n], a block being 16*faces rows, the last one padded"""
  if w.dtype != np.uint16 or w.ndim != 2 or w.shape[1] % 16: raise ValueError(f"W is [n, a multiple of 16] uint16, not {w.shape} {w.dtype}")
  w = np.pad(w, ((0, -w.shape[0] % (16*faces)), (0, 0)))
  return np.ascontiguousarray(w.reshape(-1, faces, 16, w.shape[1]//16, 16).transpose(0, 3, 1, 4, 2))

def pack_bfp(x:np.ndarray, bits:int) -> np.ndarray:
  """x[..., faces, 16, 16] as the 8 or 4 bit block floats that bfp() reads, uint8 [..., faces*(1 + 2*bits), 16]: an exponent for each row of 16, all
  the exponents first, then sign and magnitude, for 4 bits the low nibble first. Rounds to nearest, up to the row's largest magnitude"""
  if bits not in (4, 8) or x.ndim < 3 or x.shape[-2:] != (16, 16): raise ValueError(f"BFP4 or BFP8 of [..., faces, 16, 16], not {bits} bits of {x.shape}")
  if not np.isfinite(x).all(): raise ValueError("block floats have no inf or NaN")
  mag, lead = np.abs(x), x.shape[:-3]
  e = np.clip(np.frexp(mag.max(-1, keepdims=True))[1] + 126, 0, 254)  # so that the largest is in [1, 2) times 2**(e - 127)
  m = np.minimum(np.round(np.ldexp(mag, 127 - e + bits - 2)), 2**(bits-1) - 1).astype(np.uint8)
  d = (m | ((x < 0) & (m > 0)).astype(np.uint8) << bits-1).reshape(*lead, -1)  # a negative zero would read as -inf
  if bits == 4: d = d[..., ::2] | d[..., 1::2] << 4
  return np.concatenate([e.astype(np.uint8).reshape(*lead, -1), d], -1).reshape(*lead, -1, 16)
def unpack_bfp(b:np.ndarray, bits:int) -> np.ndarray:
  """pack_bfp's inverse, float32 [..., faces, 16, 16]"""
  lead, faces, b = b.shape[:-2], b.shape[-2] // (1 + 2*bits), b.reshape(*b.shape[:-2], -1)
  e, d = b[..., :16*faces].astype(np.int32), b[..., 16*faces:]
  if bits == 4: d = np.stack([d & 15, d >> 4], -1)
  d = d.reshape(*lead, faces, 16, 16)
  m = np.ldexp((d & 2**(bits-1) - 1).astype(np.float32), e.reshape(*lead, faces, 16, 1) - 127 - (bits-2))
  return np.where(d >> bits-1, -m, m)

# ***** files *****

class SafeTensors:
  """A mapped file. Nothing is read before it's used: slice(name)[rows] only reads those rows"""
  def __init__(self, path:str|pathlib.Path):
    with open(path, "rb") as f: self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    self.start = 8 + int.from_bytes(self.data[:8], "little")
    self.info:dict[str, dict] = json.loads(self.data[8:self.start])
    self.metadata:dict[str, str] = self.info.pop("__metadata__", {})
  def __iter__(self) -> Iterator[str]: return iter(self.info)
  def __len__(self) -> int: return len(self.info)
  def __contains__(self, name:str) -> bool: return name in self.info
  def dtype(self, name:str) -> DType: return DTYPES[self.info[name]["dtype"]][1]
  def shape(self, name:str) -> tuple[int, ...]: return tuple(self.info[name]["shape"])
  def slice(self, name:str) -> np.ndarray:
    """A read only view of the file, bfloat16 as uint16 and the fp8s as uint8"""
    (at, end), dt = self.info[name]["data_offsets"], DTYPES[self.info[name]["dtype"]][0]
    return np.frombuffer(self.data, dt, (end - at) // np.dtype(dt).itemsize, self.start + at).reshape(self.shape(name))
  __getitem__ = slice
  def f32(self, name:str) -> np.ndarray:
    return from_bf16(self[name]) if self.dtype(name) is dtypes.bfloat16 else self[name].astype(np.float32)
  def bf16(self, name:str) -> np.ndarray:
    return self[name] if self.dtype(name) is dtypes.bfloat16 else to_bf16(self[name])

def to_device(x:np.ndarray, dtype:DType|None=None, device:str="TT") -> Tensor:
  """x in a buffer of its own on the device. dtype is what its bytes are, if that isn't x.dtype: bfloat16 for a uint16 x"""
  from tinybh.tensor import Tensor, _fromnp
  return Tensor(_fromnp(np.ascontiguousarray(x), dtype), device=device).realize()
def load_safetensors(path:str|pathlib.Path, *names:str, device:str="TT") -> dict[str, Tensor]:
  """These tensors of the file, or all of them, as they are"""
  f = SafeTensors(path)
  return {n: to_device(f[n], f.dtype(n), device) for n in names or f}
