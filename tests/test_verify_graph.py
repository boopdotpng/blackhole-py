"""Queue equivalence must bind the same storage versions as the captured calls."""
import pytest
import tinybh as bh
from tinybh.verify.graph import _graph


@bh.kernel(cores=1)
def inc(g, x):
  return (x.read() + 1).dram(bh.dtypes.f32)


@bh.kernel(cores=1)
def update(g, x):
  x[...] = x.read() + 1
  return x


def test_offline_views_are_not_fresh_inputs():
  def step(x):
    y = inc(x).view(1, 1, 16, 16).view(1, 16, 16)
    return inc(y).view(16, 16)
  x = bh.Buffer((16, 16))
  q = bh.Queue.capture(step, x)
  inputs, nodes, results = _graph(q)
  assert inputs == [x]
  assert nodes[1][1] == nodes[0][2]
  assert results == [("k1o0", (16, 16))]
  assert bh.verify.check(q, lambda t: t + 1 + 1)
  with pytest.raises(ValueError, match="LEAN_EQUIV FAILED"):
    bh.verify.check(q, lambda t: t + 1)


def test_read_versions_before_and_after_update():
  def step(x):
    before = inc(x)
    update(x.view(1, 16, 16))
    update(x)
    return before, x
  q = bh.Queue.capture(step, bh.Buffer((16, 16)))
  _, nodes, results = _graph(q)
  assert nodes[1][1] == nodes[0][1] == [(0, (16, 16))]
  assert nodes[2][1] == nodes[1][2]
  assert results == [("k0o0", (16, 16)), ("k2o0", (16, 16))]
  assert bh.verify.check(q, lambda t: (t + 1, t + 1 + 1))


def test_hidden_state_and_ambiguous_aliases_rejected():
  @bh.kernel(cores=1)
  def add_to(g, x, y):
    x[...] = x.read() + y.read()
    return x

  def missing_state(x):
    update(x)
    return inc(x)
  x = bh.Buffer((16, 16))
  with pytest.raises(ValueError, match="mutated"):
    _graph(bh.Queue.capture(missing_state, x))
  with pytest.raises(ValueError, match="unbound"):
    _graph(bh.Queue.capture(lambda t: inc(x), bh.Buffer((16, 16))))
  with pytest.raises(NotImplementedError, match="aliased queue inputs"):
    _graph(bh.Queue.capture(lambda t, u: inc(t), x, x.view(1, 16, 16)))
  with pytest.raises(NotImplementedError, match="ambiguous queue update"):
    _graph(bh.Queue.capture(lambda t: add_to(t, t), x))
  with pytest.raises(NotImplementedError, match="multi-worker L1"):
    _graph(bh.Queue.capture(lambda t, u: inc(t), x, bh.Buffer((16, 16), l1=True, cores=2)))


def test_reinterpreted_or_reordered_view_rejected():
  x = bh.Buffer((2, 16, 16))
  # A 16x32 row is split across two faces; a flat reshape would give the wrong semantics.
  with pytest.raises(NotImplementedError, match="physical element order"):
    _graph(bh.Queue.capture(lambda t: inc(t).view(16, 32), x))
  with pytest.raises(NotImplementedError, match="dtype"):
    _graph(bh.Queue.capture(lambda t: inc(t).view(2, 16, 16, dtype=bh.dtypes.i32), x))
  with bh.Context(NULL=1):
    root = bh.Buffer.empty((2, 16, 16))
    assert root.mem is not None
    part = bh.Buffer((16, 16), mem=root.mem.view(1024, 1024))
    with pytest.raises(NotImplementedError, match="partial queue storage"):
      _graph(bh.Queue.capture(lambda t: inc(t), part))
