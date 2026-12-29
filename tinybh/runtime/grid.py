"""Blackhole Tensix worker grid geometries (`Grid`, `P150`, `P100A`, `P100`, `P300`) and NoC coordinate mapping."""
from __future__ import annotations
from dataclasses import dataclass
from tinybh.runtime.abi import GRID_COLS, GRID_ROWS
from tinybh.helpers import TT_GRID
from tinybh.runtime.sys import probe_sysfs, visible_cards

MAX_COLS, MAX_ROWS, MAX_BANKS, DRAM_BANK_SIZE = GRID_COLS, GRID_ROWS, 8, 0xfe000000
_SKU_SPECS = {"p150": (14, 8), "p100a": (12, 7), "p100": (12, 8), "p300": (12, 8)}

def worker_x(x:int) -> int:
  """Map logical worker column `x` to physical Blackhole NoC X coordinate."""
  return x + (1 if x < 7 else 3)
def worker_y(y:int) -> int:
  """Map logical worker row `y` to physical Blackhole NoC Y coordinate."""
  return y + 2
def tile(x:int, y:int) -> tuple[int, int]:
  """Map logical worker coordinates `(x, y)` to physical Blackhole NoC `(nx, ny)`."""
  return worker_x(x), worker_y(y)

@dataclass(frozen=True, slots=True)
class Grid:
  """Blackhole Tensix worker grid geometry (columns, rows, GDDR banks, and SKU)."""
  cols: int = MAX_COLS
  rows: int = MAX_ROWS
  banks: int = MAX_BANKS
  eth_mask: int = 0x3fff
  sku: str = ""

  def __post_init__(self):
    for name, v, lo, hi in (("Tensix column", self.cols, 1, MAX_COLS), ("Tensix row", self.rows, 1, MAX_ROWS),
                            ("GDDR bank", self.banks, 1, MAX_BANKS)):
      if not lo <= v <= hi: raise ValueError(f"invalid {name} count {v}")

  @property
  def workers(self) -> int:
    """Every Tensix tile is a worker."""
    return self.cols * self.rows
  @property
  def tiles(self) -> int:
    """Total number of Tensix tiles."""
    return self.workers
  @property
  def shape(self) -> tuple[int, int]:
    """Grid dimensions `(cols, rows)`."""
    return self.cols, self.rows
  @property
  def label(self) -> str:
    """Human-readable SKU and worker/bank summary."""
    tag = self.sku or next((k for k, v in _SKU_SPECS.items() if v == (self.cols, self.banks)), f"bh-{self.cols}x{self.rows}")
    return f"{tag} ({self.cols}x{self.rows}={self.workers} workers, {self.banks} banks)"

  def worker_coords(self) -> tuple[tuple[int, int], ...]:
    """Tuple of physical NoC `(x, y)` coordinates for all active workers."""
    return tuple(self.core_coord(i) for i in range(self.workers))
  def all_tiles_rect(self) -> tuple[int, int, int, int]:
    """Bounding physical NoC rectangle `(x0, y0, x1, y1)` covering every Tensix tile."""
    return (*tile(0, 0), *tile(self.cols - 1, self.rows - 1))
  def core_coord(self, cid:int) -> tuple[int, int]:
    """Physical NoC `(x, y)` coordinate for logical core ID `cid`."""
    if not 0 <= cid < self.workers: raise IndexError(f"core_id {cid} out of range 0..{self.workers - 1}")
    return tile(cid // self.rows, cid % self.rows)
  def core_noc(self, cid:int) -> int:
    """Packed 12-bit physical NoC coordinate `(y << 6) | x` for logical core ID `cid`."""
    x, y = self.core_coord(cid)
    return (y << 6) | x
  def fmt_mask(self, mask:int) -> str:
    """Format a worker bitmask as a concise string (e.g. `'all 140c'`, `'core(0,0)'`, `'cx==0 (10c)'`)."""
    nw, ids = self.workers, [i for i in range(self.workers) if (mask >> i) & 1]
    if not (n := len(ids)) or n == nw: return f"all {nw}c" if n else "0c"
    x, y = divmod(ids[0], self.rows)
    if n == 1: return f"core({x},{y})"
    if ids == list(range(x * self.rows, min(nw, (x + 1) * self.rows))): return f"cx=={x} ({n}c)"
    if ids == list(range(y, nw, self.rows)): return f"cy=={y} ({n}c)"
    return f"{n}/{nw}c"

  @classmethod
  def from_telemetry(cls, cols_mask:int, banks_mask:int, eth_mask:int=0x3fff, *, sku:str="") -> Grid:
    """Construct a `Grid` from ARC telemetry harvesting masks."""
    return cls((cols_mask & ((1 << MAX_COLS) - 1)).bit_count(), MAX_ROWS, (banks_mask & ((1 << MAX_BANKS) - 1)).bit_count(),
               eth_mask & 0x3fff, sku.lower())
  @classmethod
  def from_sku(cls, name:str) -> Grid:
    """Look up a `Grid` by Blackhole SKU name (`'p150'`, `'p100a'`, `'p100'`, `'p300'`, ...)."""
    if (s := name.strip().lower()) in SKUS: return SKUS[s]
    for pfx, (cols, banks) in _SKU_SPECS.items():
      if s.startswith(pfx): return cls(cols, MAX_ROWS, banks, sku=s)
    raise ValueError(f"unknown Blackhole SKU {name!r}")
  @classmethod
  def parse(cls, spec:str) -> Grid:
    """Parse a `TT_GRID` specification (SKU name, `'colsxrows[,banks]'`, or worker count)."""
    if not (s := spec.strip().lower()): return P150
    if s[0].isalpha(): return cls.from_sku(s)
    if "," in s or "x" in s:
      head, *rest = s.split(",", 1)
      cols, rows = map(int, head.split("x", 1)) if "x" in head else (int(head), MAX_ROWS)
      return cls(cols, rows, int(rest[0]) if rest else (7 if cols <= 12 else 8))
    n = int(s)
    if n == P150.workers: return P150
    if n == P100A.workers: return P100A
    if n % MAX_ROWS == 0: return cls(n // MAX_ROWS, MAX_ROWS, 7 if n <= P100A.workers else 8)
    raise ValueError(f"invalid TT_GRID={spec!r}")

SKUS: dict[str, Grid] = {
  **{k: Grid(c, MAX_ROWS, b, sku=k) for k, (c, b) in _SKU_SPECS.items()},
  **{f"{k}{s}": Grid(c, MAX_ROWS, b, sku=f"{k}{s}") for k in ("p150", "p300") for c, b in (_SKU_SPECS[k],) for s in "abc"},
}
P150, P100A, P100, P300 = SKUS["p150"], SKUS["p100a"], SKUS["p100"], SKUS["p300"]

def detect_grid(index:int=0) -> Grid:
  """Detect the active `Grid` from `TT_GRID`, sysfs card telemetry, or fallback `P150`."""
  if TT_GRID: return Grid.parse(TT_GRID.value)
  nodes = visible_cards()
  if index < len(nodes) and (sku := probe_sysfs(nodes[index]).card_type):
    try: return Grid.from_sku(sku)
    except ValueError: pass
  return P150

def launch_config(grid: Grid | None, cores) -> tuple[Grid, int]:
  """Resolve `(grid, active_worker_count)` from an optional `Grid` and `cores` (`None`, `int`, or `Workers`)."""
  from tinybh.runtime.card import Workers
  if isinstance(cores, Workers):
    if grid is not None and grid != cores.card.grid: raise ValueError("grid does not match the selected device")
    grid, cores = cores.card.grid, len(cores)
  grid = grid or P150
  n = grid.workers if cores is None else cores
  if type(n) is not int or not 1 <= n <= grid.workers: raise ValueError(f"invalid worker count {n} for {grid.label}")
  return grid, n
