from __future__ import annotations
from enum import Enum

class DType(Enum):
  bool = ("bool", 1)
  u8   = ("u8",   8)
  i32  = ("i32",  32)
  u32  = ("u32",  32)
  u64  = ("u64",  64)
  fp16 = ("fp16", 16)
  bf16 = ("bf16", 16)
  fp32 = ("fp32", 32)
  bfp8 = ("bfp8", 8)
  bfp4 = ("bfp4", 4)
  e4m3 = ("e4m3", 8)

  def __init__(self, label: str, bits: int):
    self.label = label
    self.bits = bits

  @property
  def itemsize(self) -> int: return max(1, self.bits // 8)
  @property
  def tile_bytes(self) -> int:
    return 128 * self.bits + (64 if self in (DType.bfp4, DType.bfp8) else 0)
  def __repr__(self) -> str: return f"dtypes.{self.name}"
  def __str__(self) -> str: return self.label

  @classmethod
  def from_name(cls, name: str | DType) -> DType:
    if isinstance(name, DType): return name
    aliases = {"float32": cls.fp32, "float16": cls.fp16, "bfloat16": cls.bf16,
               "int32": cls.i32, "uint32": cls.u32, "uint64": cls.u64, "uint8": cls.u8}
    if name in aliases: return aliases[name]
    try: return cls[name]
    except KeyError: raise ValueError(f"unknown dtype {name!r}") from None

dtypes = DType
