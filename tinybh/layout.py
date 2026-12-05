"""Tensor layouts: how a [..., R, C] tensor is cut into tiles and laid out in memory.

A Layout is a tile shape (rows x cols). Every hardware unit moves rows of 16 values, so cols is 16, except the
legacy 32x32 tile (four 16x16 faces, face-major). Tiles are stored band by band: all tiles of rows 0..r-1 from left
to right, then the next band. Inside a tile the values are row-major (32x32: face by face, each face row-major).

  T(8)       8 x 16   activations: one 8x16 block feeds one MVMUL / ELW / SFPU face
  T(16)     16 x 16   matrix-multiply right operand (SrcA face)
  T(1)       1 x 16   row-major (padded to 16 columns): tables gathered by row, per-token results read by RISC-V
  TILE32    32 x 32   legacy tile of four 16x16 faces

Padding is part of the layout: columns pad to 16 with zeros, rows pad to the tile height (pad rows are don't-care,
filled with zeros on upload)."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class Layout:
  rows: int
  cols: int = 16

  def __post_init__(self):
    if (self.rows, self.cols) != (32, 32) and (self.cols != 16 or self.rows not in (1, 2, 4, 8, 16, 32)):
      raise ValueError(f"unsupported layout T({self.rows},{self.cols}): T(r,16) for r in 1,2,4,8,16,32, or T(32,32)")

  def __repr__(self) -> str: return f"T({self.rows},{self.cols})"
  @property
  def elems(self) -> int: return self.rows * self.cols
  def stored(self, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Padded [..., R, C] as laid out in memory (a 1-D shape is one row)."""
    *b, r, c = (1, *shape) if len(shape) == 1 else tuple(shape)
    return (*b, -(-r // self.rows) * self.rows, -(-c // self.cols) * self.cols)
  def tiles(self, shape: tuple[int, ...]) -> tuple[int, int]:
    """(row tiles, column tiles); leading dims fold into the rows (bands are stored one after another)."""
    *b, r, c = self.stored(shape)
    return math.prod(b) * r // self.rows, c // self.cols

  def tilize(self, x: np.ndarray) -> np.ndarray:
    """[..., R, C] (already padded to stored()) -> [..., R/r, C/c, r*c] in storage order."""
    *b, r, c = x.shape
    t = x.reshape(*b, r // self.rows, self.rows, c // self.cols, self.cols)
    t = np.swapaxes(t, -3, -2)
    if self.cols == 32:   # four 16x16 faces, face-major
      t = t.reshape(*t.shape[:-2], 2, 16, 2, 16)
      t = np.swapaxes(t, -3, -2)
    return np.ascontiguousarray(t.reshape(*b, r // self.rows, c // self.cols, self.elems))

  def untilize(self, t: np.ndarray, stored: tuple[int, ...]) -> np.ndarray:
    *b, r, c = stored
    t = t.reshape(*b, r // self.rows, c // self.cols, self.rows, self.cols) if self.cols == 16 else \
        np.swapaxes(t.reshape(*b, r // 32, c // 32, 2, 2, 16, 16), -3, -2).reshape(*b, r // 32, c // 32, 32, 32)
    return np.ascontiguousarray(np.swapaxes(t, -3, -2).reshape(*b, r, c))

def T(rows: int, cols: int = 16) -> Layout: return Layout(rows, cols)

@dataclass(frozen=True)
class Linear:
  """Row-major and unpadded: how every other tinygrad device stores a buffer (and so what tinygrad's TT device stores,
  until layout assignment). A kernel reads and writes its tiles a row of 16 values at a time: the data movers tile on
  the way into L1 and untile on the way out, zero-filling the parts of a tile past the tensor's edges."""
  def __repr__(self) -> str: return "linear"

LINEAR = Linear()

TILE32 = Layout(32, 32)
DEFAULT = Layout(8)
