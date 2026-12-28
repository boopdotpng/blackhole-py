"""Tenstorrent Blackhole kernel DSL, compiler, runtime, verifier, precision auditor, and profiler."""
import importlib as _importlib, sys as _sys
from typing import TYPE_CHECKING
from tinybh.dtype import AddrSpace as AddrSpace, DType as DType, dtypes as dtypes
from tinybh.helpers import Context as Context
from tinybh.runtime.cluster import Cluster as Cluster
from tinybh.runtime.graph import CompiledQueue as CompiledQueue, Queue as Queue, Variable as Variable, jit as jit

if TYPE_CHECKING:
  import tinybh as bh
  from tinybh import autogen as autogen, precision as precision, runtime as runtime, sim as sim, tools as tools, verify as verify
  from tinybh.compiler.authored import (
    BuiltKernel as BuiltKernel, Carry as Carry, Channel as Channel, DRAM as DRAM, Graph as Graph, Kernel as Kernel, L1 as L1,
    Math as Math, MathOps as MathOps, Memory as Memory, Span as Span, cols as cols, full as full, kernel as kernel,
    lane_col as lane_col, lane_row as lane_row, rows as rows, sfpu_ops as sfpu, splat as splat, stack as stack, zeros as zeros,
  )
  from tinybh.compiler.emit import RawKernel as RawKernel, RawStreams as RawStreams, Stream as Stream, raw_kernel as raw_kernel
  from tinybh.compiler.ir import KernelProgram as KernelProgram, Val as Val
  from tinybh.runtime.buffer import ROW_MAJOR as ROW_MAJOR, TILED as TILED, Buffer as Buffer, Layout as Layout
else:
  bh = _sys.modules[__name__]

_LAZY = {
  "verify": ("tinybh.verify", None),
  "sfpu": ("tinybh.compiler.authored", "sfpu_ops"),
  "Val": ("tinybh.compiler.ir", "Val"),
  "KernelProgram": ("tinybh.compiler.ir", "KernelProgram"),
  **{n: ("tinybh.compiler.emit", n) for n in ("raw_kernel", "RawKernel", "RawStreams", "Stream")},
  **{n: ("tinybh.compiler.authored", n) for n in (
    "kernel", "zeros", "full", "splat", "stack", "lane_row", "lane_col", "rows", "cols",
    "Graph", "Kernel", "BuiltKernel", "DRAM", "L1", "Math", "MathOps", "Memory", "Span", "Channel", "Carry")},
  **{n: ("tinybh.runtime.buffer", n) for n in ("Buffer", "Layout", "ROW_MAJOR", "TILED")},
}
_LAZY_SUBMODULES = {n: f"tinybh.{n}" for n in ("autogen", "precision", "runtime", "sim", "tools", "x280")}

__all__ = [
  "AddrSpace", "Buffer", "BuiltKernel", "Carry", "Channel", "Cluster", "CompiledQueue", "Context", "DRAM", "DType",
  "Graph", "Kernel", "KernelProgram", "L1", "Layout", "Math", "MathOps", "Memory", "Queue", "ROW_MAJOR", "RawKernel",
  "RawStreams", "Span", "Stream", "TILED", "Val", "Variable", "autogen", "bh", "cols", "dtypes", "full", "jit",
  "kernel", "lane_col", "lane_row", "precision", "raw_kernel", "rows", "runtime", "sfpu", "sim", "splat", "stack",
  "tools", "verify", "x280", "zeros",
]

def __dir__(): return __all__

def __getattr__(name:str):
  if name in _LAZY:
    mod_name, attr = _LAZY[name]
    mod = _importlib.import_module(mod_name)
    globals()[name] = val = mod if attr is None else getattr(mod, attr)
    return val
  if name in _LAZY_SUBMODULES:
    mod = _importlib.import_module(_LAZY_SUBMODULES[name])
    globals()[name] = mod
    return mod
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
