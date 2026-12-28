"""Runtime device, memory, grid, cluster, and replayable command queue package."""
import os as _os
from tinybh.runtime import abi as abi
from tinybh.runtime.abi import DATA_BASE, FW_ABI_VERSION, L1_END, L1Overflow, PROG_MAX_BYTES, Program
from tinybh.runtime.card import Card, Mem, NullCard, RingQueue, Workers
from tinybh.runtime.cluster import Cluster, EthLink, SharedRing, get_card, get_cluster
from tinybh.runtime.graph import CompiledQueue, Param, Queue, Variable, jit
from tinybh.runtime.grid import Grid, P100, P100A, P150, P300, SKUS, detect_grid, tile, worker_x, worker_y
from tinybh.runtime.sys import Allocator, FileIOInterface, MMIOInterface, probe_sysfs, visible_cards

__all__ = [
  "abi", "DATA_BASE", "FW_ABI_VERSION", "L1_END", "L1Overflow", "PROG_MAX_BYTES", "Program",
  "Card", "Mem", "NullCard", "RingQueue", "Workers",
  "Cluster", "EthLink", "SharedRing", "get_card", "get_cluster",
  "CompiledQueue", "Param", "Queue", "Variable", "jit",
  "Grid", "P100", "P100A", "P150", "P300", "SKUS", "detect_grid", "tile", "worker_x", "worker_y",
  "Allocator", "FileIOInterface", "MMIOInterface", "probe_sysfs", "visible_cards",
]

if _os.getenv("TTSIM"):
  from extra.ttsim import install as _install_ttsim
  _install_ttsim()
