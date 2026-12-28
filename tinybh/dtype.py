"""Data types (`dtypes.f32`, `dtypes.bf16`, `dtypes.bfp8`, ...) and memory address spaces (`AddrSpace`)."""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum

class AddrSpace(IntEnum):
  """Memory address space of a buffer or value (`GLOBAL` DRAM, `LOCAL` worker L1, `REG` Tensix Dst)."""
  GLOBAL, LOCAL, REG = 1, 2, 3
  def __str__(self): return repr(self)
  def __repr__(self): return f"{self.__class__.__name__}.{self.name}"

@dataclass(frozen=True, slots=True)
class DType:
  """Concrete numeric element type (`bitsize`, `name`, and optional NumPy/struct format `fmt`)."""
  bitsize: int
  name: str
  fmt: str|None = None
  @property
  def itemsize(self) -> int:
    """Storage width per element in bytes (`ceil(bitsize / 8)`)."""
    return (self.bitsize + 7) // 8
  def __repr__(self) -> str: return f"dtypes.{self.name}"

class DTypes:
  """Namespace of Blackhole scalar/tensor dtypes (`dtypes.bf16`, `dtypes.f32`, `dtypes.bfp8`, `dtypes.i32`, ...)."""
  bool = DType(1, "bool", "?")
  i8, u8, i16, u16 = DType(8, "i8", "b"), DType(8, "u8", "B"), DType(16, "i16", "h"), DType(16, "u16", "H")
  i32, u32, i64, u64 = DType(32, "i32", "i"), DType(32, "u32", "I"), DType(64, "i64", "q"), DType(64, "u64", "Q")
  fp8e4m3, fp8e5m2, bf16, tf32 = DType(8, "fp8e4m3"), DType(8, "fp8e5m2"), DType(16, "bf16"), DType(32, "tf32")
  f16, f32, f64, bfp8, bfp4 = DType(16, "f16", "e"), DType(32, "f32", "f"), DType(64, "f64", "d"), DType(8, "bfp8", "B"), DType(8, "bfp4", "B")
  float16, half, bfloat16, float32, float, float64, double = f16, f16, bf16, f32, f32, f64, f64
  uint8, uchar, uint16, ushort, uint32, uint, uint64, ulong = u8, u8, u16, u16, u32, u32, u64, u64
  int8, char, int16, short, int32, int, int64, long = i8, i8, i16, i16, i32, i32, i64, i64
  fp8s, bfps = (fp8e4m3, fp8e5m2), (bfp8, bfp4)
  floats, uints, sints = bfps + fp8s + (f16, bf16, tf32, f32, f64), (u8, u16, u32, u64), (i8, i16, i32, i64)
  ints = uints + sints
  @staticmethod
  def is_float(x:DType) -> bool:
    """Return True if `x` is a floating-point or block-floating-point (`bfp8`/`bfp4`/`fp8`/`f16`/`bf16`/`tf32`/`f32`/`f64`) dtype."""
    return x in dtypes.floats
  @staticmethod
  def is_int(x:DType) -> bool:
    """Return True if `x` is a signed or unsigned integer dtype."""
    return x in dtypes.ints
  @staticmethod
  def is_unsigned(x:DType) -> bool:
    """Return True if `x` is an unsigned integer dtype."""
    return x in dtypes.uints
  @staticmethod
  def is_bool(x:DType) -> bool:
    """Return True if `x` is `dtypes.bool`."""
    return x is dtypes.bool

dtypes = DTypes()
