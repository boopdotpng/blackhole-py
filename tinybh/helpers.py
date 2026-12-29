"""Shared utilities and environment-backed `ContextVar` flags (`DEBUG`, `NULL`, `TT_GRID`, `VIZ`, `CACHE_DIR`)."""
from typing import Any
from tinygrad.helpers import (
  Context as Context, ContextVar as ContextVar, DEBUG as DEBUG,
  cache_dir as CACHE_DIR, colored as colored, getenv as getenv, prod as prod, round_up as round_up, to_mv as to_mv,
)

NULL = ContextVar("NULL", 0)
"""Run without Blackhole hardware (`NULL=1`): uses `NullCard` with real DRAM/L1 heaps, `Queue`, `DEBUG`, `VIZ`, precision, sim, and verify."""

TT_GRID = ContextVar("TT_GRID", "")
"""Override the detected Blackhole SKU/grid geometry (e.g. `'p150'`, `'p100a'`, `'12x10,7'`, or `'120'`)."""

VIZ = ContextVar("VIZ", 0)
"""Record all 5 compiler IR stages, precision audit, 5-RISC disasm, and hardware OOB profile (`1` = save & serve UI, `-1` = save only)."""


def set_context(**kwargs: Any) -> None:
  """Set one or more `ContextVar` flags globally for the process without modifying `os.environ`.

  Args:
    **kwargs: Case-insensitive flag names mapped to values (e.g. `debug=2`, `null=1`, `viz=-1`).

  ```python exec="true" source="above" result="python"
  import tinybh as bh
  bh.set_context(null=1)
  print("NULL =", bh.NULL.value, "DEBUG =", bh.DEBUG.value)
  bh.set_context(null=0)
  ```
  """
  for k, v in kwargs.items():
    ContextVar._cache[k.upper()].value = v
