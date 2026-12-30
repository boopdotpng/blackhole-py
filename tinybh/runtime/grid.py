"""Blackhole Tensix worker grid geometries (`Grid`, `P150`, `P100A`, `P100`) and NoC coordinate mapping."""
from __future__ import annotations
from dataclasses import dataclass
from tinybh.runtime.abi import GRID_COLS, GRID_ROWS

MAX_COLS, MAX_ROWS, MAX_BANKS, DRAM_BANK_SIZE = GRID_COLS, GRID_ROWS, 8, 0xfe000000

@dataclass(frozen=True, slots=True)
class Grid:
  """Blackhole Tensix worker grid geometry (columns, rows, and GDDR banks)."""
  cols: int = MAX_COLS
  rows: int = MAX_ROWS
  banks: int = MAX_BANKS

  def __post_init__(self):
    if not (1 <= self.cols <= MAX_COLS and 1 <= self.rows <= MAX_ROWS and 1 <= self.banks <= MAX_BANKS):
      raise ValueError(f"invalid Grid({self.cols}, {self.rows}, banks={self.banks})")

  @property
  def workers(self) -> int: return self.cols * self.rows
  @property
  def shape(self) -> tuple[int, int]: return self.cols, self.rows

  def core_coord(self, cid: int) -> tuple[int, int]:
    if not 0 <= cid < self.workers: raise IndexError(f"core_id {cid} out of range 0..{self.workers - 1}")
    x, y = divmod(cid, self.rows)
    return x + (1 if x < 7 else 3), y + 2
  def core_noc(self, cid: int) -> int:
    x, y = self.core_coord(cid)
    return (y << 6) | x
  def worker_coords(self) -> tuple[tuple[int, int], ...]: return tuple(self.core_coord(i) for i in range(self.workers))
  def all_tiles_rect(self) -> tuple[int, int, int, int]: return (*self.core_coord(0), *self.core_coord(self.workers - 1))

  @classmethod
  def from_telemetry(cls, cols_mask: int, banks_mask: int, *_a, **_kw) -> Grid:
    return cls((cols_mask & ((1 << MAX_COLS) - 1)).bit_count(), MAX_ROWS, (banks_mask & ((1 << MAX_BANKS) - 1)).bit_count())

P150, P100, P100A = Grid(), Grid(12, MAX_ROWS, 8), Grid(12, MAX_ROWS, 7)

def launch_config(grid: Grid | None, cores) -> tuple[Grid, int]:
  from tinybh.runtime.card import Workers
  if isinstance(cores, Workers):
    if grid is not None and grid != cores.card.grid: raise ValueError("grid does not match the selected device")
    grid, cores = cores.card.grid, len(cores)
  grid = grid or P150
  n = grid.workers if cores is None else cores
  if type(n) is not int or not 1 <= n <= grid.workers: raise ValueError(f"invalid worker count {n} for {grid}")
  return grid, n
