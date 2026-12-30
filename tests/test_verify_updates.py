"""Proof obligations for mutable Stage 4 inputs, scratch and carried writes."""
from pathlib import Path
import pytest
import tinybh as bh
from examples.proofs import prefix


def test_disjoint_update():
  @bh.kernel(cores=2)
  def scale(g, x):
    for i in g.shard(x.shape[0]): x[i] = x[i].read() * 2
    return x

  x = bh.Buffer((5, 2, 16, 16))
  assert bh.verify.check(scale, lambda a: a * 2, x)
  with pytest.raises(ValueError, match="LEAN_EQUIV"):
    bh.verify.check(scale, lambda a: a, x)


def test_partial_update_preserves_untouched_faces():
  @bh.kernel(cores=1)
  def insert(g, cache, x):
    cache[1] = x.read()
    return cache

  cache, x = bh.Buffer((3, 16, 16)), bh.Buffer((1, 16, 16))
  assert bh.verify.check(insert, lambda c, a: c[:1].cat(a, c[2:]), cache, x)
  with pytest.raises(ValueError, match="LEAN_EQUIV"):
    bh.verify.check(insert, lambda c, a: c[:1].cat(a, a), cache, x)


def test_parameterized_update():
  @bh.kernel(cores=1)
  def identity(g, x):
    pos = g.param("pos", 0, x.shape[0])
    x[pos] = x[pos].read() + 0.
    return x

  assert bh.verify.check(identity, lambda a, pos: a, bh.Buffer((4, 16, 16)))


def test_no_cross_worker_reads_or_read_after_write():
  @bh.kernel(cores=2)
  def rotate(g, x):
    x[g.core.id] = x[(g.core.id + 1) % 2].read()
    return x

  @bh.kernel(cores=1)
  def read_after(g, x):
    x[0] = x[0].read() + 1.
    return x, x[0].read().dram(bh.dtypes.f32)

  x = bh.Buffer((2, 16, 16))
  with pytest.raises(NotImplementedError, match="in-place reads"):
    bh.verify.check(rotate, lambda a: a.flip(0), x)
  with pytest.raises(NotImplementedError, match="in-place reads"):
    bh.verify.check(read_after, lambda a: (a, a[0]), x)


def test_colliding_update_rejected():
  @bh.kernel(cores=4)
  def overlap(g, x):
    x[g.core.id % 2] = bh.zeros((16, 16))
    return x

  with pytest.raises(ValueError, match="LEAN_EQUIV"):
    bh.verify.check(overlap, lambda a: a * 0, bh.Buffer((2, 16, 16)))


def test_partial_scratch_with_dram_multicast():
  @bh.kernel(cores=2)
  def fill(g, x):
    buf = g.l1(x)
    for i in g.loop(x.shape[0]): buf[i] = x[i].mcast() + 1.
    out = g.dram(2, *x.shape)
    out[g.core.id] = buf
    return out

  assert bh.verify.check(fill, lambda a: (a + 1).expand(2, *a.shape), bh.Buffer((3, 16, 16)))


def test_carried_loop_stores_are_prefixes():
  assert prefix.task().check(Path(prefix.__file__).with_suffix(".lean"))


def test_no_reinterpreting_face_height():
  @bh.kernel(cores=1)
  def reinterpret(g, x):
    out = g.dram((16, 1, 16))
    out[...] = x.view(16, 1, 16).read()
    return out

  with pytest.raises(NotImplementedError, match="face height"):
    bh.verify.check(reinterpret, lambda a: a.reshape(16, 1, 16), bh.Buffer((16, 16)))
