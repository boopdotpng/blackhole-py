from dataclasses import dataclass

@dataclass(frozen=True)
class DType:
  name: str
  bits: int
  is_float: bool = False
  is_signed: bool = False
  @property
  def itemsize(self) -> int: return self.bits // 8
  def __repr__(self) -> str: return f"dtypes.{self.name}"

class dtypes:
  bool = DType("bool", 1)
  u8   = DType("u8",   8)
  i32  = DType("i32",  32, is_signed=True)
  u32  = DType("u32",  32)
  u64  = DType("u64",  64)
  bf16 = DType("bf16", 16, is_float=True, is_signed=True)
  fp32 = DType("fp32", 32, is_float=True, is_signed=True)
  bfp8 = DType("bfp8", 8,  is_float=True, is_signed=True)
  bfp4 = DType("bfp4", 4,  is_float=True, is_signed=True)
  e4m3 = DType("e4m3", 8,  is_float=True, is_signed=True)

  _by_name = {d.name: d for d in (bool, u8, i32, u32, u64, bf16, fp32, bfp8, bfp4, e4m3)} | {
    "float32": fp32, "bfloat16": bf16, "int32": i32, "uint32": u32, "uint64": u64, "uint8": u8}

  @classmethod
  def from_name(cls, name: "str | DType") -> DType:
    if isinstance(name, DType): return name
    if name in cls._by_name: return cls._by_name[name]
    raise ValueError(f"unknown dtype {name!r}")
