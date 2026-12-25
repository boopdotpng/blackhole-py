"""Blackhole Tensix grid topology, SKU presets, harvested column/bank detection, and coordinate mapping.

Blackhole silicon exposes up to 14 Tensix columns x 10 rows (140 tiles) in translated NoC0 space:
  - P150 (p150a/b/c): 14x10 = 140 tiles (138 workers + CP + DMA), 8 GDDR banks (32 GiB)
  - P100A (p100a):    12x10 = 120 tiles (118 workers + CP + DMA), 7 GDDR banks (28 GiB)
  - P100 / P300 ASIC: 12x10 = 120 tiles (118 workers + CP + DMA), 8 GDDR banks
  - Arbitrary harvested grids (cols in 1..14, banks in 1..8) are derived directly from ARC telemetry.
"""
from __future__ import annotations
from dataclasses import dataclass
from tinybh.arch import GRID_COLS, GRID_ROWS
from tinybh.helpers import TT_GRID
from tinybh.runtime.sys import probe_sysfs, visible_cards

MAX_COLS, MAX_ROWS, MAX_BANKS = GRID_COLS, GRID_ROWS, 8
DRAM_BANK_SIZE = 0xff000000

def worker_x(x:int) -> int:
  """Logical Tensix column (0..13) -> translated NoC0 X (columns 8 and 9 are non-Tensix)."""
  return x + (1 if x < 7 else 3)

def worker_y(y:int) -> int:
  """Logical Tensix row (0..9) -> translated NoC0 Y (rows 0 and 1 are ARC/Ethernet/DRAM)."""
  return y + 2

def tile(x:int, y:int) -> tuple[int, int]:
  """Logical worker (x, y) -> translated NoC0 (x, y) coordinates."""
  return worker_x(x), worker_y(y)

@dataclass(frozen=True, slots=True)
class Grid:
  """One Blackhole ASIC's active Tensix grid and GDDR banks."""
  cols: int = MAX_COLS
  rows: int = MAX_ROWS
  banks: int = MAX_BANKS
  reserved: int = 2      # CP + DMA tiles in the last column (0 for raw unreserved array)
  eth_mask: int = 0x3fff
  sku: str = ""

  def __post_init__(self):
    if not (1 <= self.cols <= MAX_COLS): raise ValueError(f"invalid Tensix column count {self.cols} (expected 1..{MAX_COLS})")
    if not (1 <= self.rows <= MAX_ROWS): raise ValueError(f"invalid Tensix row count {self.rows} (expected 1..{MAX_ROWS})")
    if not (1 <= self.banks <= MAX_BANKS): raise ValueError(f"invalid GDDR bank count {self.banks} (expected 1..{MAX_BANKS})")
    if not (0 <= self.reserved < self.cols * self.rows): raise ValueError(f"invalid reserved tile count {self.reserved}")

  @property
  def tiles(self) -> int:
    """Total active Tensix tiles on the ASIC (e.g. 140 on P150, 120 on P100A)."""
    return self.cols * self.rows

  @property
  def workers(self) -> int:
    """Usable compute worker tiles after reserving CP & DMA (e.g. 138 on P150, 118 on P100A)."""
    return self.tiles - self.reserved

  @property
  def shape(self) -> tuple[int, int]: return self.cols, self.rows

  @property
  def dram_bytes(self) -> int: return self.banks * DRAM_BANK_SIZE

  @property
  def label(self) -> str:
    tag = self.sku or ("p150" if (self.cols, self.banks) == (14, 8) else "p100a" if (self.cols, self.banks) == (12, 7) else f"bh-{self.cols}x{self.rows}")
    return f"{tag} ({self.cols}x{self.rows}={self.tiles} tiles, {self.workers} workers, {self.banks} banks)"

  def all_coords(self) -> tuple[tuple[int, int], ...]:
    """All active Tensix translated NoC0 coordinates in column-major order."""
    return tuple(tile(x, y) for x in range(self.cols) for y in range(self.rows))

  def worker_coords(self) -> tuple[tuple[int, int], ...]:
    return self.all_coords()[:self.workers]

  @property
  def cp_coord(self) -> tuple[int, int]:
    if self.reserved < 2: raise ValueError("grid has no reserved CP tile")
    return self.all_coords()[-2]

  @property
  def dma_coord(self) -> tuple[int, int]:
    if self.reserved < 1: raise ValueError("grid has no reserved DMA tile")
    return self.all_coords()[-1]

  def all_tiles_rect(self) -> tuple[int, int, int, int]:
    """Single broadcast rectangle covering all active Tensix tiles (workers + CP + DMA)."""
    x0, y0 = tile(0, 0)
    x1, y1 = tile(self.cols - 1, self.rows - 1)
    return (x0, y0, x1, y1)

  def worker_rects(self) -> tuple[tuple[int, int, int, int], ...]:
    """1 or 2 disjoint broadcast rectangles covering all worker tiles (excluding reserved CP/DMA)."""
    ws = self.worker_coords()
    x0, y0 = ws[0]
    if self.reserved == 0 or self.cols == 1:
      return ((x0, y0, ws[-1][0], ws[-1][1]),)
    last_x = tile(self.cols - 1, 0)[0]
    full_cols = (x0, y0, tile(self.cols - 2, 0)[0], tile(0, self.rows - 1)[1])
    rem = self.workers - (self.cols - 1) * self.rows
    if rem <= 0: return (full_cols,)
    return (full_cols, (last_x, y0, last_x, tile(0, rem - 1)[1]))

  def core_coord(self, cid:int) -> tuple[int, int]:
    if not (0 <= cid < self.tiles): raise IndexError(f"core_id {cid} out of range 0..{self.tiles - 1}")
    return tile(cid // self.rows, cid % self.rows)

  def core_noc(self, cid:int) -> int:
    x, y = self.core_coord(cid)
    return (y << 6) | x

  def fmt_mask(self, mask:int) -> str:
    """Human-readable summary of a worker bitmask."""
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
    """Construct exact harvested Grid from Blackhole ARC telemetry bitmasks."""
    cols = (cols_mask & ((1 << MAX_COLS) - 1)).bit_count()
    banks = (banks_mask & ((1 << MAX_BANKS) - 1)).bit_count()
    return cls(cols=cols, rows=MAX_ROWS, banks=banks, reserved=reserved, eth_mask=eth_mask & 0x3fff, sku=sku.lower())

  @classmethod
  def from_sku(cls, name:str) -> Grid:
    s = name.strip().lower()
    if s in SKUS: return SKUS[s]
    if s.startswith("p150"): return Grid(14, 10, 8, sku=s)
    if s.startswith("p100a"): return Grid(12, 10, 7, sku=s)
    if s.startswith("p100"): return Grid(12, 10, 8, sku=s)
    if s.startswith("p300"): return Grid(12, 10, 8, sku=s)
    raise ValueError(f"unknown Blackhole SKU {name!r} (known: {', '.join(sorted(SKUS))})")

  @classmethod
  def parse(cls, spec:str) -> Grid:
    """Parse TT_GRID strings: 'p150', 'p100a', '12,7', '14x10', '12x10,7', '138', '118', '140', '120'."""
    s = spec.strip().lower()
    if not s: return P150
    if s[0].isalpha(): return cls.from_sku(s)
    if "," in s:
      head, bank_s = s.split(",", 1)
      banks = int(bank_s)
      cols, rows = (map(int, head.split("x", 1))) if "x" in head else (int(head), MAX_ROWS)
      return cls(cols=cols, rows=rows, banks=banks)
    if "x" in s:
      cols, rows = map(int, s.split("x", 1))
      banks = 7 if cols <= 12 else 8
      return cls(cols=cols, rows=rows, banks=banks)
    n = int(s)
    if n in (138, 140): return P150
    if n in (118, 120): return P100A
    if n % MAX_ROWS == 0 and 1 <= n // MAX_ROWS <= MAX_COLS:
      cols = n // MAX_ROWS
      return cls(cols=cols, rows=MAX_ROWS, banks=7 if cols <= 12 else 8)
    if (n + 2) % MAX_ROWS == 0 and 1 <= (n + 2) // MAX_ROWS <= MAX_COLS:
      cols = (n + 2) // MAX_ROWS
      return cls(cols=cols, rows=MAX_ROWS, banks=7 if cols <= 12 else 8)
    raise ValueError(f"invalid TT_GRID={spec!r}")

# Named Blackhole SKU presets
P150 = Grid(14, 10, 8, sku="p150")     # 140 tiles / 138 workers / 8 GDDR banks
P100A = Grid(12, 10, 7, sku="p100a")   # 120 tiles / 118 workers / 7 GDDR banks
P100 = Grid(12, 10, 8, sku="p100")     # 120 tiles / 118 workers / 8 GDDR banks
P300 = Grid(12, 10, 8, sku="p300")     # per-ASIC 120 tiles / 118 workers / 8 GDDR banks

SKUS: dict[str, Grid] = {
  "p150": P150, "p150a": Grid(14, 10, 8, sku="p150a"),
  "p150b": Grid(14, 10, 8, sku="p150b"), "p150c": Grid(14, 10, 8, sku="p150c"),
  "p100a": P100A, "p100": P100, "p300": P300,
  "p300a": Grid(12, 10, 8, sku="p300a"), "p300b": Grid(12, 10, 8, sku="p300b"), "p300c": Grid(12, 10, 8, sku="p300c"),
}

def detect_grid(index:int=0) -> Grid:
  """Resolve target Grid: TT_GRID override -> local sysfs card SKU (non-intrusive) -> P150 default."""
  if TT_GRID: return Grid.parse(TT_GRID.value)
  nodes = visible_cards()
  if index < len(nodes):
    info = probe_sysfs(nodes[index])
    if info.card_type:
      try: return Grid.from_sku(info.card_type)
      except ValueError: pass
  return P150
