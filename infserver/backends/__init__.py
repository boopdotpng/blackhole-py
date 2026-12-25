"""Model backend registry. Add one entry here when bringing up a new Blackhole model."""
from __future__ import annotations
from typing import Any
from infserver.backend import ModelBackend


def load_backend(name: str, **kwargs: Any) -> ModelBackend:
  key = name.strip().lower()
  if key in ("qwen38", "qwen3.8", "qwen3.8-27b", "qwen"):
    from infserver.backends.qwen38 import Qwen38Backend
    return Qwen38Backend(**kwargs)
  if key in ("inkling", "inkling2", "inkling-2-mini"):
    from infserver.backends.inkling import InklingBackend
    return InklingBackend(**kwargs)
  if key == "mock":
    from infserver.backends.mock import MockBackend
    return MockBackend(**kwargs)
  raise ValueError(f"Unknown model backend {name!r}. Available: qwen38, inkling, mock")
