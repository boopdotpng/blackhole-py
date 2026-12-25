"""Blackhole inspection, profiling, disassembly, and hang-diagnostic tooling."""
from importlib import import_module

__all__ = ["debug", "disasm", "pmc", "viz"]

def __getattr__(name:str):
  if name in __all__: return import_module(f"tinybh.tools.{name}")
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
