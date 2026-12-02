"""Tinygrad-style symbolic variables and buffer placeholders for zero-overhead Graph argument patching."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from .dtype import DType

if TYPE_CHECKING:
  from .device import Buffer

class SymInt:
  """Symbolic integer expression evaluated at graph replay time to patch pinned kernargs."""
  def eval(self, bindings: dict[str, Any]) -> int: raise NotImplementedError
  def vars(self) -> set[Variable]: raise NotImplementedError

  def _bin(self, op: str, other: SymInt | int) -> SymInt:
    return SymBin(op, self, other)
  def __add__(self, o: SymInt | int) -> SymInt: return self._bin("+", o)
  def __radd__(self, o: int) -> SymInt: return SymBin("+", o, self)
  def __sub__(self, o: SymInt | int) -> SymInt: return self._bin("-", o)
  def __rsub__(self, o: int) -> SymInt: return SymBin("-", o, self)
  def __mul__(self, o: SymInt | int) -> SymInt: return self._bin("*", o)
  def __rmul__(self, o: int) -> SymInt: return SymBin("*", o, self)
  def __floordiv__(self, o: SymInt | int) -> SymInt: return self._bin("//", o)
  def __mod__(self, o: SymInt | int) -> SymInt: return self._bin("%", o)
  def __and__(self, o: SymInt | int) -> SymInt: return self._bin("&", o)
  def __or__(self, o: SymInt | int) -> SymInt: return self._bin("|", o)
  def __lshift__(self, o: SymInt | int) -> SymInt: return self._bin("<<", o)
  def __rshift__(self, o: SymInt | int) -> SymInt: return self._bin(">>", o)

class Variable(SymInt):
  """Bounded symbolic integer (like tinygrad Variable) patched into kernargs on Graph replay."""
  def __init__(self, name: str, vmin: int = 0, vmax: int = 0xFFFFFFFF):
    if vmin > vmax: raise ValueError(f"Variable {name!r}: vmin ({vmin}) > vmax ({vmax})")
    self.name, self.vmin, self.vmax = name, vmin, vmax

  def eval(self, bindings: dict[str, Any]) -> int:
    if self.name not in bindings: raise KeyError(f"missing graph variable {self.name!r}")
    val = int(bindings[self.name])
    if not self.vmin <= val <= self.vmax:
      raise ValueError(f"Variable {self.name!r}={val} outside [{self.vmin}, {self.vmax}]")
    return val

  def vars(self) -> set[Variable]: return {self}
  def __repr__(self) -> str: return f"Variable({self.name!r}, {self.vmin}, {self.vmax})"
  def __hash__(self) -> int: return hash((self.name, self.vmin, self.vmax))
  def __eq__(self, other: object) -> bool:
    return isinstance(other, Variable) and (self.name, self.vmin, self.vmax) == (other.name, other.vmin, other.vmax)

_SYM_OPS = {
  "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
  "//": lambda a, b: a // b, "%": lambda a, b: a % b, "&": lambda a, b: a & b,
  "|": lambda a, b: a | b, "<<": lambda a, b: a << b, ">>": lambda a, b: a >> b,
}

class SymBin(SymInt):
  def __init__(self, op: str, a: SymInt | int, b: SymInt | int):
    self.op, self.a, self.b = op, a, b

  def eval(self, bindings: dict[str, Any]) -> int:
    va = self.a.eval(bindings) if isinstance(self.a, SymInt) else self.a
    vb = self.b.eval(bindings) if isinstance(self.b, SymInt) else self.b
    return _SYM_OPS[self.op](va, vb)

  def vars(self) -> set[Variable]:
    out: set[Variable] = set()
    if isinstance(self.a, SymInt): out |= self.a.vars()
    if isinstance(self.b, SymInt): out |= self.b.vars()
    return out

  def __repr__(self) -> str: return f"({self.a} {self.op} {self.b})"

class BufVar:
  """Symbolic DRAM/host buffer placeholder patched to `buf.addr + offset` on Graph replay (e.g. KV slot retargeting)."""
  def __init__(self, name: str, dtype: DType | None = None, *, host: bool = False, byte_offset: SymInt | int = 0):
    self.name, self.dtype, self.host, self.byte_offset = name, dtype, host, byte_offset

  def offset(self, nbytes: SymInt | int) -> BufVar:
    off = self.byte_offset + nbytes if isinstance(self.byte_offset, SymInt) or isinstance(nbytes, SymInt) else self.byte_offset + nbytes
    return BufVar(self.name, self.dtype, host=self.host, byte_offset=off)

  def __add__(self, nbytes: SymInt | int) -> BufVar: return self.offset(nbytes)

  def eval(self, bindings: dict[str, Any]) -> int:
    if self.name not in bindings: raise KeyError(f"missing graph buffer {self.name!r}")
    buf: Buffer = bindings[self.name]
    if getattr(buf, "host", None) is None or not hasattr(buf, "addr"):
      raise TypeError(f"BufVar {self.name!r} expects a Buffer, got {type(buf).__name__}")
    if buf.host != self.host:
      raise TypeError(f"BufVar {self.name!r} expects a {'host' if self.host else 'DRAM'} Buffer")
    if self.dtype is not None and buf.dtype is not self.dtype:
      raise TypeError(f"BufVar {self.name!r} expects dtype {self.dtype}, got {buf.dtype}")
    off = self.byte_offset.eval(bindings) if isinstance(self.byte_offset, SymInt) else self.byte_offset
    return buf.addr + off

  def vars(self) -> set[Variable | BufVar]:
    out: set[Variable | BufVar] = {BufVar(self.name, self.dtype, host=self.host)}
    if isinstance(self.byte_offset, SymInt): out |= self.byte_offset.vars()
    return out

  def __repr__(self) -> str:
    extra = f", {self.dtype}" if self.dtype is not None else ""
    if self.host: extra += ", host=True"
    return f"BufVar({self.name!r}{extra})"
  def __hash__(self) -> int: return hash((self.name, self.dtype, self.host))
  def __eq__(self, other: object) -> bool:
    return isinstance(other, BufVar) and (self.name, self.dtype, self.host) == (other.name, other.dtype, other.host)
