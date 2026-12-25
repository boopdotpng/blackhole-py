"""Blackhole Tensix grid topology, SKU presets, harvested column/bank detection, and coordinate mapping."""
from __future__ import annotations
from dataclasses import dataclass
from tinybh.arch import GRID_COLS, GRID_ROWS
from tinybh.helpers import TT_GRID
from tinybh.runtime.sys import probe_sysfs, visible_cards

MAX_COLS, MAX_ROWS, MAX_BANKS, DRAM_BANK_SIZE = GRID_COLS, GRID_ROWS, 8, 0xff000000

def worker_x(x:int) -> int: return x + (1 if x < 7 else 3)
def worker_y(y:int) -> int: return y + 2
def tile(x:int, y:int) -> tuple[int, int]: return worker_x(x), worker_y(y)

@dataclass(frozen=True, slots=True)
class Grid:
  """One Blackhole ASIC's active Tensix grid and GDDR banks."""
  cols: int = MAX_COLS
  rows: int = MAX_ROWS
  banks: int = MAX_BANKS
  reserved: int = 2
  eth_mask: int = 0x3fff
  sku: str = ""

  def __post_init__(self):
    if not (1 <= self.cols <= MAX_COLS): raise ValueError(f"invalid Tensix column count {self.cols}")
    if not (1 <= self.rows <= MAX_ROWS): raise ValueError(f"invalid Tensix row count {self.rows}")
    if not (1 <= self.banks <= MAX_BANKS): raise ValueError(f"invalid GDDR bank count {self.banks}")
    if not (0 <= self.reserved < self.cols * self.rows): raise ValueError(f"invalid reserved tile count {self.reserved}")

  @property
  def tiles(self) -> int: return self.cols * self.rows
  @property
  def workers(self) -> int: return self.tiles - self.reserved
  @property
  def shape(self) -> tuple[int, int]: return self.cols, self.rows
  @property
  def dram_bytes(self) -> int: return self.banks * DRAM_BANK_SIZE
  @property
  def label(self) -> str:
    tag = self.sku or ("p150" if (self.cols, self.banks) == (14, 8) else "p100a" if (self.cols, self.banks) == (12, 7) else f"bh-{self.cols}x{self.rows}")
    return f"{tag} ({self.cols}x{self.rows}={self.tiles} tiles, {self.workers} workers, {self.banks} banks)"

  def all_coords(self) -> tuple[tuple[int, int], ...]: return tuple(tile(x, y) for x in range(self.cols) for y in range(self.rows))
  def worker_coords(self) -> tuple[tuple[int, int], ...]: return self.all_coords()[:self.workers]

  @property
  def cp_coord(self) -> tuple[int, int]:
    if self.reserved < 2: raise ValueError("grid has no reserved CP tile")
    return self.all_coords()[-2]

  @property
  def dma_coord(self) -> tuple[int, int]:
    if self.reserved < 1: raise ValueError("grid has no reserved DMA tile")
    return self.all_coords()[-1]

  def all_tiles_rect(self) -> tuple[int, int, int, int]: return (*tile(0, 0), *tile(self.cols - 1, self.rows - 1))

  def worker_rects(self) -> tuple[tuple[int, int, int, int], ...]:
    cols, rows = divmod(self.workers, self.rows)
    full = ((*tile(0, 0), *tile(cols - 1, self.rows - 1)),) if cols else ()
    return full + ((*tile(cols, 0), *tile(cols, rows - 1)),) if rows else full

  def core_coord(self, cid:int) -> tuple[int, int]:
    if not (0 <= cid < self.tiles): raise IndexError(f"core_id {cid} out of range 0..{self.tiles - 1}")
    return tile(cid // self.rows, cid % self.rows)

  def core_noc(self, cid:int) -> int:
    x, y = self.core_coord(cid)
    return (y << 6) | x

  def fmt_mask(self, mask:int) -> str:
    n_workers = self.workers
    ids = [i for i in range(n_workers) if (mask >> i) & 1]
    n = len(ids)
    if n == n_workers: return f"all {n_workers}c"
    if not n: return "0c"
    x, y = divmod(ids[0], self.rows)
    if n == 1: return f"core({x},{y})"
    if ids == list(range(x * self.rows, min(n_workers, (x + 1) * self.rows))): return f"cx=={x} ({n}c)"
    if ids == list(range(y, n_workers, self.rows)): return f"cy=={y} ({n}c)"
    return f"{n}/{n_workers}c"

  @classmethod
  def from_telemetry(cls, cols_mask:int, banks_mask:int, eth_mask:int=0x3fff, *, sku:str="", reserved:int=2) -> Grid:
    return cls((cols_mask & ((1 << MAX_COLS) - 1)).bit_count(), MAX_ROWS, (banks_mask & ((1 << MAX_BANKS) - 1)).bit_count(),
               reserved, eth_mask & 0x3fff, sku.lower())

  @classmethod
  def from_sku(cls, name:str) -> Grid:
    s = name.strip().lower()
    if s in SKUS: return SKUS[s]
    for pfx, cols, banks in (("p150", 14, 8), ("p100a", 12, 7), ("p100", 12, 8), ("p300", 12, 8)):
      if s.startswith(pfx): return Grid(cols, 10, banks, sku=s)
    raise ValueError(f"unknown Blackhole SKU {name!r}")

  @classmethod
  def parse(cls, spec:str) -> Grid:
    s = spec.strip().lower()
    if not s: return P150
    if s[0].isalpha(): return cls.from_sku(s)
    if "," in s:
      head, bank_s = s.split(",", 1)
      cols, rows = map(int, head.split("x", 1)) if "x" in head else (int(head), MAX_ROWS)
      return cls(cols, rows, int(bank_s))
    if "x" in s:
      cols, rows = map(int, s.split("x", 1))
      return cls(cols, rows, 7 if cols <= 12 else 8)
    n = int(s)
    if n in (138, 140): return P150
    if n in (118, 120): return P100A
    for k in (n, n + 2):
      if k % MAX_ROWS == 0 and 1 <= k // MAX_ROWS <= MAX_COLS:
        return cls(k // MAX_ROWS, MAX_ROWS, 7 if k // MAX_ROWS <= 12 else 8)
    raise ValueError(f"invalid TT_GRID={spec!r}")

P150 = Grid(14, 10, 8, sku="p150")
P100A = Grid(12, 10, 7, sku="p100a")
P100 = Grid(12, 10, 8, sku="p100")
P300 = Grid(12, 10, 8, sku="p300")
SKUS: dict[str, Grid] = {
  "p150": P150, "p100a": P100A, "p100": P100, "p300": P300,
  **{f"p150{c}": Grid(14, 10, 8, sku=f"p150{c}") for c in "abc"},
  **{f"p300{c}": Grid(12, 10, 8, sku=f"p300{c}") for c in "abc"},
}

def detect_grid(index:int=0) -> Grid:
  if TT_GRID: return Grid.parse(TT_GRID.value)
  nodes = visible_cards()
  if index < len(nodes) and (sku := probe_sysfs(nodes[index]).card_type):
    try: return Grid.from_sku(sku)
    except ValueError: pass
  return P150
