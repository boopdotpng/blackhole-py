"""Tenstorrent Blackhole kernel DSL, 5-RISC compiler, runtime, Lean 4 verifier, precision auditor, and profiler."""
import importlib as _importlib
from tinygrad.dtype import dtypes as dtypes
from tinygrad.uop.ops import UOp as _UOp
from tinybh.compiler.dsl import (
  DRAM as DRAM, Graph as Graph, L1 as L1, Math as Math, Tile as Tile,
  cols as cols, full as full, kernel as kernel, lane_col as lane_col, lane_row as lane_row,
  rows as rows, sfpu_ops as sfpu, splat as splat, stack as stack, zeros as zeros,
)
from tinybh.helpers import Context as Context, DEBUG as DEBUG, NULL as NULL, VIZ as VIZ
from tinybh.runtime.buffer import ROW_MAJOR as ROW_MAJOR, TILED as TILED, Buffer as Buffer
from tinybh.runtime.card import Cluster as Cluster
from tinybh.runtime.graph import Queue as Queue, jit as jit

Variable = _UOp.variable

def __getattr__(name: str):
  if name in ("sim", "tools", "verify"):
    globals()[name] = mod = _importlib.import_module(f"tinybh.{name}")
    return mod
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
