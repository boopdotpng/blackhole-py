"""Shared utilities and environment-backed `ContextVar` flags (`DEBUG`, `NULL`, `TT_GRID`, `VIZ`, `CACHE_DIR`)."""
from tinygrad.helpers import (
  Context as Context, ContextVar as ContextVar, DEBUG as DEBUG,
  cache_dir as CACHE_DIR, getenv as getenv, prod as prod, round_up as round_up, to_mv as to_mv,
)

NULL, TT_GRID, VIZ = ContextVar("NULL", 0), ContextVar("TT_GRID", ""), ContextVar("VIZ", 0)
