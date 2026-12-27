"""Model backend registry. Add one entry here when bringing up a new Blackhole model."""
from __future__ import annotations
from typing import Any
from infserver.backend import ModelBackend


def load_backend(name: str, **kwargs: Any) -> ModelBackend:
  key = name.strip().lower()
  if key in ("qwen3.8-27b", "qwen3_8_27b", "qwen3.8", "qwen38", "qwen"):
    from infserver.models.qwen3_8_27b import Qwen3_8_27BBackend
    return Qwen3_8_27BBackend(**kwargs)
  if key in ("inkling-2-mini", "inkling", "inkling2"):
    from infserver.models.inkling import InklingBackend
    return InklingBackend(**kwargs)
  if key == "mock":
    from infserver.models.mock import MockBackend
    return MockBackend(**kwargs)
  raise ValueError(f"Unknown model backend {name!r}. Available: qwen3.8-27b, inkling-2-mini, mock")
