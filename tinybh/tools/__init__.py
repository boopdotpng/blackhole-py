"""Offline and hardware profiling tools (`disasm`, `viz`)."""
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from tinybh.tools import disasm as disasm, viz as viz

__all__ = ["disasm", "viz"]

def __getattr__(name:str):
  if name in __all__: return import_module(f"tinybh.tools.{name}")
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
