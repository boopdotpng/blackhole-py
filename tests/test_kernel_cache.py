import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
from tinybh import compiler
from tinybh.compiler import lower as select


def factory(scale):
  @dsl.kernel(cores=1)
  def scaled(x: bh.l1((1, 16, 16), dtypes.f32)):
    return (x.unpack_dst() * scale).pack()

  return scaled


class TestKernelCache(unittest.TestCase):
  def setUp(self):
    self.folder = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(compiler, "CACHE_DIR", self.folder))
    self.enterContext(patch.object(compiler, "_images", {}))
    self.enterContext(bh.Context(TT_KERNEL_CACHE=1, VIZ=0))

  def test_identical_trace(self):
    @dsl.kernel(cores=1)
    def renamed(x: bh.l1((1, 16, 16), dtypes.f32)):
      return (x.unpack_dst() * 2.0).pack()

    first = factory(2.0).lower()
    with patch.object(select, "select", side_effect=AssertionError):
      self.assertEqual(factory(2.0).compile().image, first.binary.image)
      second = renamed.lower()
      self.assertEqual(second.binary.name, "renamed")
      self.assertEqual(second.binary.image, first.binary.image)
      self.assertEqual(second.outputs[0].signature, first.outputs[0].signature)
    with patch("tinybh.compiler.emit.emit", side_effect=AssertionError):
      self.assertNotEqual(first.ops[0].origin, second.ops[0].origin)
    self.assertEqual(second.assembly, first.assembly)
    self.assertEqual(repr(second.ops), repr(first.ops))

  def test_incremental(self):
    factor = 2.0

    def helper(x):
      return x * factor

    @dsl.kernel(cores=1)
    def scaled(x: bh.l1((1, 16, 16), dtypes.f32)):
      return helper(x.unpack_dst()).pack()

    stable = factory(7.0)
    with patch.object(select, "select", wraps=select.select) as lower:
      a, b = scaled.compile(), stable.compile()
      factor = 3.0
      self.assertNotEqual(scaled.compile().image, a.image)
      self.assertEqual(stable.compile().image, b.image)
      factor = 2.0
      self.assertEqual(scaled.compile().image, a.image)
      self.assertEqual(lower.call_count, 3)
      with bh.Context(TT_KERNEL_CACHE=0):
        stable.compile()
        stable.compile()
      self.assertEqual(lower.call_count, 5)

  def test_specialization(self):
    @dsl.kernel(cores=1)
    def indexed(x: bh.dram((8, 16, 16), dtypes.f32), pos: dtypes.i32[0:8]):
      out = bh.dram.empty((1, 16, 16))
      out[0] = x[pos].read()
      return out

    with patch.object(select, "select", wraps=select.select) as lower:
      first = indexed.lower(pos=1)
      self.assertIs(first, indexed.lower(pos=6))
      indexed.lower(pos=bh.Param("pos", "i", bounds=(0, 3)))
      indexed.lower(pos=1, grid=bh.P100)
      self.assertEqual(lower.call_count, 3)

  def test_unwritable_cache(self):
    with patch.object(compiler, "_write", side_effect=PermissionError):
      image = factory(2.0).compile().image
    self.assertEqual(image, factory(2.0).compile().image)

  def test_disk_and_corruption(self):
    image = factory(3.0).compile().image
    compiler._images.clear()
    with patch.object(select, "select", side_effect=AssertionError):
      self.assertEqual(factory(3.0).compile().image, image)
    compiler._images.clear()
    path, = (Path(self.folder) / "kernels").iterdir()
    path.write_bytes(b"short")
    self.assertEqual(factory(3.0).compile().image, image)
    self.assertGreater(path.stat().st_size, len(image))

  def test_new_process(self):
    code = """
import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
from tinybh.compiler import lower as select
import sys
@dsl.kernel(cores=1)
def run(x: bh.l1((1, 16, 16), dtypes.f32)):
  return (x.unpack_dst() * 3.0).pack()
if len(sys.argv) > 1:
  def miss(*args): raise AssertionError("unexpected cache miss")
  select.select = miss
print(run.compile().pid)
"""
    env = dict(os.environ, XDG_CACHE_HOME=self.folder, VIZ="0", TT_KERNEL_CACHE="1")
    cmd = [sys.executable, "-c", code]
    self.assertEqual(subprocess.check_output(cmd, env=env), subprocess.check_output([*cmd, "hit"], env=env))
