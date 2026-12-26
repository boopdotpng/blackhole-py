"""Minimal Blackhole storage dtypes and address spaces."""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import Final

class AddrSpace(IntEnum):
  GLOBAL = auto(); LOCAL = auto(); REG = auto()  # noqa: E702
  def __str__(self): return repr(self)
  def __repr__(self): return f"{self.__class__.__name__}.{self.name}"

@dataclass(frozen=True, slots=True)
class BoundedDType:
  """Integer scalar dtype with half-open host-checked bounds [lo, hi) (ints or symbolic dim names)."""
  dtype: DType
  lo: int | str
  hi: int | str
  def __repr__(self) -> str: return f"{self.dtype.name}[{self.lo}:{self.hi}]"

@dataclass(frozen=True, slots=True)
class DType:
  bitsize: int
  name: str
  fmt: str|None = None
  @property
  def itemsize(self) -> int: return (self.bitsize + 7) // 8
  def __repr__(self) -> str: return f"dtypes.{self.name}"
  def __getitem__(self, key:slice) -> BoundedDType:
    if not isinstance(key, slice) or key.step is not None or key.stop is None or self.name not in ("i32", "u32"):
      raise TypeError("bounded scalar syntax is i32[lo:hi] or u32[lo:hi]")
    return BoundedDType(self, 0 if key.start is None else key.start, key.stop)
  def __or__(self, other:DType):
    if not isinstance(other,DType): return NotImplemented
    return DTypeUnion(frozenset((self,other)))

@dataclass(frozen=True, slots=True)
class DTypeUnion:
  """An annotation constraint, specialized to a concrete dtype before tracing."""
  choices: frozenset[DType]
  def __or__(self, other:DType):
    if not isinstance(other,DType): return NotImplemented
    return DTypeUnion(self.choices | {other})
  def __repr__(self): return " | ".join(sorted(dt.name for dt in self.choices))


class DTypes:
  bool: Final[DType] = DType(1, "bool", "?")
  i8: Final[DType] = DType(8, "i8", "b")
  u8: Final[DType] = DType(8, "u8", "B")
  i16: Final[DType] = DType(16, "i16", "h")
  u16: Final[DType] = DType(16, "u16", "H")
  i32: Final[DType] = DType(32, "i32", "i")
  u32: Final[DType] = DType(32, "u32", "I")
  i64: Final[DType] = DType(64, "i64", "q")
  u64: Final[DType] = DType(64, "u64", "Q")
  fp8e4m3: Final[DType] = DType(8, "fp8e4m3")
  fp8e5m2: Final[DType] = DType(8, "fp8e5m2")
  f16: Final[DType] = DType(16, "f16", "e")
  bf16: Final[DType] = DType(16, "bf16")
  tf32: Final[DType] = DType(32, "tf32")
  f32: Final[DType] = DType(32, "f32", "f")
  f64: Final[DType] = DType(64, "f64", "d")
  bfp8: Final[DType] = DType(8, "bfp8", "B")
  bfp4: Final[DType] = DType(8, "bfp4", "B")

  float16 = half = f16; bfloat16 = bf16; float32 = float = f32; float64 = double = f64  # noqa: E702
  uint8 = uchar = u8; uint16 = ushort = u16; uint32 = uint = u32; uint64 = ulong = u64  # noqa: E702
  int8 = char = i8; int16 = short = i16; int32 = int = i32; int64 = long = i64  # noqa: E702

  fp8s = (fp8e4m3, fp8e5m2)
  bfps = (bfp8, bfp4)
  floats = bfps + fp8s + (f16, bf16, tf32, f32, f64)
  uints = (u8, u16, u32, u64)
  sints = (i8, i16, i32, i64)
  ints = uints + sints

  @staticmethod
  def is_float(x:DType) -> bool: return x in dtypes.floats
  @staticmethod
  def is_int(x:DType) -> bool: return x in dtypes.ints
  @staticmethod
  def is_unsigned(x:DType) -> bool: return x in dtypes.uints
  @staticmethod
  def is_bool(x:DType) -> bool: return x is dtypes.bool

dtypes = DTypes()
