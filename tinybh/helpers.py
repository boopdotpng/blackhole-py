"""Shared utilities and environment-backed `ContextVar` flags (`DEBUG`, `NULL`, `VIZ`, `CACHE_DIR`)."""
from tinygrad.helpers import (
  Context as Context, ContextVar as ContextVar, DEBUG as DEBUG,
  cache_dir as CACHE_DIR, colored as colored, getenv as getenv, prod as prod, round_up as round_up, to_mv as to_mv,
)

NULL = ContextVar("NULL", 0)
VIZ = ContextVar("VIZ", 0)
