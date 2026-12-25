"""Blackhole inspection, profiling, and disassembly tooling."""
from importlib import import_module

__all__ = ["disasm", "pmc", "viz"]

def __getattr__(name:str):
  if name in __all__: return import_module(f"tinybh.tools.{name}")
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
