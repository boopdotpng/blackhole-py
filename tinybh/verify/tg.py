"""Symbolic tinygrad NULL-device parameter helpers for reference specifications."""
from __future__ import annotations

from tinygrad import Tensor as Tensor, UOp as UOp, dtypes as tg_dtypes, function as function, nn as nn
from tinygrad.dtype import DType


def _spec_dtype(dt: DType | None) -> DType:
  if dt is None: return tg_dtypes.float32
  if dt is tg_dtypes.bool: return tg_dtypes.bool
  return tg_dtypes.int32 if tg_dtypes.is_int(dt) else tg_dtypes.float32


def param(slot: int, shape: tuple[int, ...], dtype: DType | None = None) -> Tensor:
  """Create a symbolic NULL-device input `Tensor` parameter bound to `slot`."""
  # Distinguish outer inputs from the unnamed local slots introduced by @function.
  return Tensor(UOp.param(slot, _spec_dtype(dtype), shape, device="NULL", name=f"input{slot}"))


def from_spec(buf, slot: int) -> Tensor:
  """Create a symbolic input `Tensor` parameter matching `buf.shape` and `buf.dtype` at `slot`."""
  return param(slot, buf.shape, buf.dtype)


def bind_params(obj, *, start: int = 0) -> dict[str, Tensor]:
  """Replace all parameter tensors in `obj`'s state dict in-place with symbolic `PARAM` UOps starting at `start`."""
  sd, bound, slot = nn.state.get_state_dict(obj), {}, start
  for t in sd.values():
    if (p := bound.get(t.uop)) is None:
      p = bound[t.uop] = param(slot, t.shape, t.dtype).uop
      slot += 1
    t.uop = p
  return sd
