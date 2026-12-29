"""Offline and hardware profiling tools (`disasm`, `oob`, `viz`)."""
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from tinybh.tools import disasm as disasm, oob as oob, viz as viz

__all__ = ["disasm", "oob", "viz"]

def __getattr__(name:str):
  if name in __all__: return import_module(f"tinybh.tools.{name}")
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
