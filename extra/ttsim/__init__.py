"""Tenstorrent `libttsim.so` backend for tinybh (`TTSIM=/path/to/libttsim.so`)."""
from __future__ import annotations


def install(path: str | None = None):
  from extra.ttsim.driver import install as _install
  return _install(path)
