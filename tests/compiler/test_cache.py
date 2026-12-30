"""Kernel memory and disk cache tests."""
from __future__ import annotations

from unittest.mock import patch

import pytest

import tinybh as bh
from tinybh import compiler
from tinybh.compiler import lower as select
from tinybh.helpers import Context
from tinybh.runtime import P100


def _cache_factory(scale):
  @bh.kernel(cores=1)
  def scaled(g, x): return (x * scale).pack()
  return scaled.build(bh.Buffer((1, 16, 16), l1=True))


class TestKernelCache:
  @pytest.fixture(autouse=True)
  def _isolated_cache(self, tmp_path, monkeypatch):
    monkeypatch.setattr(compiler, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(compiler, "_images", {})
    self.folder = tmp_path
    with Context(TT_KERNEL_CACHE=1, VIZ=0): yield

  def test_identical_trace(self):
    @bh.kernel(cores=1)
    def renamed(g, x): return (x * 2.0).pack()
    first = _cache_factory(2.0).lower()
    with patch.object(select, "select", side_effect=AssertionError):
      assert _cache_factory(2.0).compile().image == first.binary.image
      prog = renamed.compile(bh.Buffer((1, 16, 16), l1=True))
      assert (prog.name, prog.image) == ("renamed", first.binary.image)
    second = renamed.lower(bh.Buffer((1, 16, 16), l1=True))
    assert first.ops[0].origin != second.ops[0].origin
    assert (second.assembly, repr(second.ops)) == (first.assembly, repr(first.ops))

  def test_incremental(self):
    factor = 2.0
    def helper(x): return x * factor
    @bh.kernel(cores=1)
    def scaled(g, x): return helper(x).pack()
    stable = _cache_factory(7.0)
    with patch.object(select, "select", wraps=select.select) as lower:
      a, b = scaled.compile(bh.Buffer((1, 16, 16), l1=True)), stable.compile()
      factor = 3.0
      assert scaled.compile(bh.Buffer((1, 16, 16), l1=True)).image != a.image
      assert stable.compile().image == b.image
      factor = 2.0
      assert scaled.compile(bh.Buffer((1, 16, 16), l1=True)).image == a.image
      assert lower.call_count == 3
      with Context(TT_KERNEL_CACHE=0):
        stable.compile()
        stable.compile()
      assert lower.call_count == 5

  def test_specialization(self):
    @bh.kernel(cores=1)
    def indexed(g, x):
      out = g.dram((1, 16, 16))
      out[0] = x[g.param("pos", 0, 8)].read()
      return out
    with patch.object(select, "select", wraps=select.select) as lower:
      first = indexed.lower(bh.Buffer((8, 16, 16)), pos=1)
      assert first is indexed.lower(bh.Buffer((8, 16, 16)), pos=6)
      indexed.lower(bh.Buffer((8, 16, 16)), pos=bh.Variable("pos", 0, 3))
      indexed.lower(bh.Buffer((8, 16, 16)), pos=1, grid=P100)
      assert lower.call_count == 3

  def test_unwritable_cache(self):
    from pathlib import Path
    with patch.object(Path, "write_bytes", side_effect=PermissionError):
      image = _cache_factory(2.0).compile().image
    assert image == _cache_factory(2.0).compile().image

  def test_disk_and_corruption(self):
    image = _cache_factory(3.0).compile().image
    compiler._images.clear()
    with patch.object(select, "select", side_effect=AssertionError):
      assert _cache_factory(3.0).compile().image == image
    compiler._images.clear()
    path, = (self.folder / "kernels").iterdir()
    path.write_bytes(b"short")
    assert _cache_factory(3.0).compile().image == image
    assert path.stat().st_size > len(image)
