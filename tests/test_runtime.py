"""Runtime grid, layouts, safetensors, sharding, JIT patching, DRAM liveness, and NULL-device tests."""
from __future__ import annotations

import struct
from unittest.mock import patch

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

import tinybh
from extra.bfp import pack_bfp4, pack_bfp8, unpack_bfp4, unpack_bfp8
from tinybh.dtype import dtypes
from tinybh.runtime import Allocator, Card, Grid, Mem, P100, P100A, P150, Program, Queue, worker_x, worker_y
from tinybh.runtime.abi import L1_END
from tinybh.runtime.buffer import Buffer, ROW_MAJOR, ShardPlan, TILED
from tinybh.runtime.graph import _capture


class _FakeHost:
  def __init__(self, n: int):
    self.buf = bytearray(n)
    self.mv = memoryview(self.buf)
  def __setitem__(self, k, v): self.buf[k] = v
  def view(self, off: int = 0, sz: int | None = None, fmt: str = "B"):
    v = _FakeHost(0)
    v.mv = self.mv[off:None if sz is None else off + sz].cast(fmt)
    return v


class _FakeCard(Card):
  name, grid, workers, l1_limits, exchange_peer, _closed = "TT", P150, P150.worker_coords(), (L1_END,) * P150.workers, None, False
  def __init__(self, dram_size: int = 1 << 24, dram_base: int = 0x1000000):
    self.tl, self.cp_sync, self.dma_sync, self.l1_allocs, self._l1_limits, self._next = [0, 0], 0, 0, {}, None, 0x10000
    self.timeline = Mem(self, 0x9000, 16, "host", _FakeHost(16))
    self.compute = self.copy_q = self
    self.dram_heap = Allocator(dram_size, base=dram_base, block_size=4096)
  def alloc_host(self, n: int):
    addr, self._next = self._next, self._next + ((n + 63) & ~63)
    return Mem(self, addr, n, "host", _FakeHost(n))
  def alloc_dram(self, n: int): return Mem(self, self.dram_heap.alloc(n), n, "dram", None, self.dram_heap)
  def alloc_l1(self, n: int, mask=None): return Mem(self, 0, n, "l1")
  def _free_mem(self, m: Mem):
    if m._heap is not None: m._heap.free(m.addr)
  def submit(self, addr: int, nbytes: int): pass
  def check_l1(self, ends, name: str = ""): pass
  def wait_signal(self, mv, val: int, idx: int = 0): pass
  def sync(self): self.tl[0] = self.tl[1]


@pytest.mark.parametrize("grid", [
  P150, P100A, Grid(1, 10, 7), Grid(7, 10, 8), Grid(13, 10, 8), Grid(4, 3, reserved=4), Grid(3, 4, reserved=0),
])
def test_worker_rects_cover_exact_workers(grid):
  covered = [(worker_x(x), worker_y(y)) for x0, y0, x1, y1 in grid.worker_rects()
             for x in range(grid.cols) if x0 <= worker_x(x) <= x1 for y in range(grid.rows) if y0 <= worker_y(y) <= y1]
  assert (set(covered), len(covered)) == (set(grid.worker_coords()), grid.workers)
  if grid.reserved >= 2: assert grid.cp_coord not in covered
  if grid.reserved: assert grid.dma_coord not in covered


def test_layouts_safetensors_shard_plan_and_bfp(tmp_path):
  a = np.arange(2 * 37 * 19, dtype=np.float32).reshape(2, 37, 19).swapaxes(-1, -2)
  row, spec = Buffer.pack_numpy(a, layout=ROW_MAJOR)
  assert (spec.layout, row.tobytes()) == (ROW_MAJOR, a.tobytes())
  faces, spec = Buffer.pack_numpy(a, tilize=True)
  assert (spec.layout, spec.tiles, spec.face, spec.valid, faces.shape) == (TILED, (2, 2, 3), (16, 16), (19, 37), (2, 2, 3, 16, 16))
  padded = np.pad(a, ((0, 0), (0, 13), (0, 11)))
  for i, j in np.ndindex(2, 3): np.testing.assert_array_equal(faces[:, i, j], padded[:, 16 * i:16 * i + 16, 16 * j:16 * j + 16])
  np.testing.assert_array_equal(spec.unpack(faces), a)
  np.testing.assert_array_equal(Buffer.pack_numpy(faces, layout=TILED)[0], faces)

  f8, s8 = Buffer.pack_numpy(a, tilize=True, face=8)
  assert (s8.tiles, s8.face, s8.valid, f8.shape) == ((2, 3, 3), (8, 16), (19, 37), (2, 3, 3, 8, 16))
  np.testing.assert_array_equal(s8.unpack(f8), a)

  exact = np.arange(32 * 48, dtype=np.float32).reshape(32, 48)
  f_ex, s_ex = Buffer.pack_numpy(exact, tilize=True)
  assert (s_ex.tiles, s_ex.valid, s_ex.shape) == ((2, 3), None, (32, 48))
  np.testing.assert_array_equal(s_ex.unpack(f_ex), exact)

  with pytest.raises(ValueError): Buffer.pack_numpy(a, layout=ROW_MAJOR, tilize=True)
  with pytest.raises(ValueError): Buffer((2, 2, 8, 16), dtypes.bfp8)
  with pytest.raises(ValueError): Buffer((2, 2, 3, 16), dtypes.bf16)
  with pytest.raises(TypeError): Buffer.pack_numpy(a, dtypes.i32)

  w = np.array([[1.0, -2.5], [0.5, 4.25]], np.float32)
  bits, bspec = Buffer.pack_numpy(w, dtypes.bf16)
  np.testing.assert_array_equal(bits, [[0x3F80, 0xC020], [0x3F00, 0x4088]])
  assert bspec.dtype == dtypes.bf16

  path = str(tmp_path / "model.safetensors")
  save_file({"w": w.astype(ml_dtypes.bfloat16)}, path)
  with patch.object(Buffer, "from_numpy", side_effect=Buffer.pack_numpy):
    st_row, st_spec = Buffer.from_safetensors(path, "w", index=1, layout=ROW_MAJOR)
  np.testing.assert_array_equal(st_row, bits[1])
  assert st_spec.dtype == dtypes.bf16

  p0 = ShardPlan.build(P100, 0, lambda r, x, y: (r, x) if x % 2 else None)
  p1 = ShardPlan.build(P150, 1, lambda r, x, y: (r, x) if x % 2 else None)
  assert (p0.mask.bit_count(), p1.mask.bit_count()) == (60, 70)
  assert p1.groups[-1] == ((1, 13), tuple(range(130, 140)))
  assert p0.local_shape((2, 14, 19, 37)) == (19, 37)
  with pytest.raises(ValueError): ShardPlan.build(P150, 0, lambda r, x, y: -1)
  with pytest.raises(ValueError): ShardPlan.build(P150, 0, lambda r, x, y: () if y else 0).local_shape((14, 19, 37))

  x = np.random.default_rng(7).normal(size=(2, 4, 16, 16)).astype(np.float32)
  for pack, unpack, dt, rows, tol in ((pack_bfp8, unpack_bfp8, dtypes.bfp8, 17, 0.05), (pack_bfp4, unpack_bfp4, dtypes.bfp4, 9, 0.35)):
    packed = pack(x, group=4)
    assert packed.shape == (2, 4, rows, 16)
    np.testing.assert_allclose(unpack(packed, group=4), x, rtol=tol, atol=tol)
    raw, pspec = Buffer.pack_numpy(packed, dt, layout=TILED)
    assert (raw.shape, pspec.dtype) == ((2, 4, rows, 16), dt)

  card, g, arr = _FakeCard(), Queue(), np.zeros((4, 16, 16), dtype=np.float32)
  l1_sharded = g.shard_l1(arr, card, tilize=True)
  assert (l1_sharded.shape, l1_sharded.core_mask) == ((16, 16), 0xF)
  l1_rep = g._from_numpy(arr[0], tilize=True, device=card, l1=True, cores=3)
  assert (l1_rep.shape, l1_rep.core_mask) == ((16, 16), 0x7)
  dram_tmp = g._from_numpy(arr[0], tilize=True, device=card)
  assert (dram_tmp.shape, dram_tmp.mem.space) == ((16, 16), "pending")


def test_jit_auto_param_patching():
  card, prog, traces = _FakeCard(), Program(bytes(64), "dummy"), 0

  @tinybh.jit
  def step(x, pos):
    nonlocal traces
    traces += 1
    _capture.get().exec(card, prog, [x.mem, pos])
    return x

  pos = tinybh.Variable("pos", 0, 100)
  t1 = Buffer((1, 16, 16), dtypes.bf16, mem=Mem(card, 0x100000, 512, "dram"))
  t2 = Buffer((1, 16, 16), dtypes.bf16, mem=Mem(card, 0x200000, 512, "dram"))
  assert step(t1, pos.bind(10)) is t1
  stream = step.compiled.streams[card, "compute"]
  assert struct.unpack_from("<Qi", stream.mv, 72) == (0x100000, 10)
  assert step(t2, pos.bind(42)) is t2
  assert (traces, len(step.cache)) == (1, 1)
  assert struct.unpack_from("<Qi", stream.mv, 72) == (0x200000, 42)
  t2.mem._freed = True
  step(t1, pos.bind(7))
  assert struct.unpack_from("<Qi", stream.mv, 72) == (0x100000, 7)
  with pytest.raises(ValueError): step(t2, pos.bind(9))
  with pytest.raises(ValueError): pos.bind(101)
  with pytest.raises(ValueError): step(t1, pos)


def test_jit_method_per_instance():
  card, prog = _FakeCard(), Program(bytes(64), "dummy")

  class Model:
    def __init__(self): self.traces = 0
    @tinybh.jit
    def step(self, x, pos):
      self.traces += 1
      _capture.get().exec(card, prog, [x.mem, pos])
      return x

  m1, m2 = Model(), Model()
  pos = tinybh.Variable("pos", 0, 100)
  t1 = Buffer((1, 16, 16), dtypes.bf16, mem=Mem(card, 0x100000, 512, "dram"))
  assert m1.step(t1, pos.bind(3)) is t1
  assert m1.step(t1, pos.bind(5)) is t1
  assert m2.step(t1, pos.bind(7)) is t1
  assert (m1.traces, m2.traces) == (1, 1)
  assert m1.step.queue is not m2.step.queue


def test_liveness_dram_reuse():
  card, prog, g = _FakeCard(), Program(bytes(64), "dummy"), Queue()
  x_in = Buffer((16, 16, 16), dtypes.f32, mem=card.alloc_dram(16 * 1024))
  a, b, c, d = (g._empty((n, 16, 16), dtypes.f32, device=card) for n in (16, 32, 16, 16))
  c_hi = c.mem.view(8192, 8192)
  assert a.mem.space == "pending"
  with pytest.raises(ValueError): a.mem.check()
  with pytest.raises(ValueError): Queue().exec(card, prog, [a.mem])
  for r, w in ((x_in.mem, a.mem), (a.mem, b.mem), (b.mem, c.mem), (c_hi, d.mem)):
    g.exec(card, prog, [r, w], reads=[r], writes=[w])
  cg = g.compile()  # outputs=None: d is unread leaf -> auto-pinned; a, b, c recycled in one arena
  assert [m.space for m in (a.mem, b.mem, c.mem, d.mem, c_hi)] == ["dram"] * 5
  assert (c_hi.addr, cg.arena_bytes[card], a.mem.addr) == (c.mem.addr + 8192, 48 * 1024, c.mem.addr)
  assert a.mem.addr + a.nbytes <= b.mem.addr or b.mem.addr + b.nbytes <= a.mem.addr
  assert b.mem.addr + b.nbytes <= c.mem.addr or c.mem.addr + c.nbytes <= b.mem.addr
  assert d.mem.root is not a.mem.root
  assert a.mem.root is b.mem.root is c.mem.root
  a.free()
  assert not a.mem.root._freed
  d.free()
  assert d.mem._freed


def test_liveness_dram_bank_staggering():
  def bank8(addr: int) -> int:
    p = addr >> 12
    return (p ^ (p >> 5) ^ (p >> 9)) & 7

  card, prog, g = _FakeCard(1 << 32, 0x10000000), Program(bytes(64), "dummy"), Queue()
  bufs = [g._empty((4096, 16, 16), dtypes.f32, device=card) for _ in range(6)]
  out = g._empty((16, 16, 16), dtypes.f32, device=card)
  for b in bufs[:3]: g.exec(card, prog, [b.mem], writes=[b.mem])
  g.exec(card, prog, [b.mem for b in bufs], reads=[b.mem for b in bufs[:3]], writes=[b.mem for b in bufs[3:]])
  g.exec(card, prog, [b.mem for b in bufs[3:]] + [out.mem], reads=[b.mem for b in bufs[3:]], writes=[out.mem])
  cg = g.compile()
  assert len({bank8(b.mem.addr) for b in bufs}) == 6
  assert cg.arena_bytes[card] - 6 * (16 << 20) < 2 << 20


def test_null_device_mode():
  with tinybh.Context(NULL=1):
    x = Buffer.from_numpy(np.ones((16, 16), np.float32), dtypes.bf16, tilize=True)
    assert x.card.name == "NULL"
    with pytest.raises(RuntimeError, match="no copyout on NULL"): x.numpy()
    cl = tinybh.Cluster(2)
    assert [c.name for c in cl] == ["NULL", "NULL:1"]
    y = x.to(cl[1])
    assert y.card is cl[1]


def test_buffer_factories_and_dtypes():
  from tinybh import bh, dtypes as dt
  assert bh is tinybh and dt is dtypes

  class _MemCard(_FakeCard):
    def __init__(self):
      super().__init__()
      self.store: dict[int, bytes] = {}
    def copy_host(self, cin, addr, buf, nbytes=None):
      mv = memoryview(buf).cast("B")
      if cin: self.store[addr] = bytes(mv[:nbytes])
      else: mv[:] = self.store[addr]

  card = _MemCard()
  for fmt, tol in ((dtypes.f32, 0.0), (dtypes.f16, 1e-2), (dtypes.bf16, 2e-2), (dtypes.fp8e4m3, 0.15), (dtypes.bfp8, 0.05), (dtypes.bfp4, 0.4)):
    x = bh.Buffer.randn((2, 32, 32), fmt, device=card, seed=0)
    assert (x.shape, x.dtype, x.layout) == ((2, 32, 32), fmt, TILED)
    got, raw = x.numpy(), x.numpy(raw=True)
    assert got.shape == (2, 32, 32) and raw.shape == x.storage_shape
    if fmt in (dtypes.bf16, dtypes.fp8e4m3, dtypes.bfp8, dtypes.bfp4): assert got.dtype == np.float32
    ref = np.random.default_rng(0).standard_normal((2, 32, 32), dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

  a = bh.Buffer.arange((32, 32), dtypes.bf16, device=card)
  np.testing.assert_allclose(a.numpy(), np.arange(1024, dtype=np.float32).reshape(32, 32), rtol=1e-2)
  o = bh.Buffer.ones((19, 25), dtypes.bfp8, device=card)
  assert o.valid == (19, 25)
  np.testing.assert_allclose(o.numpy(), np.ones((19, 25), dtype=np.float32), atol=1e-3)
  f = bh.Buffer.full((32, 32), 2.5, dtypes.bfp4, device=card)
  np.testing.assert_allclose(f.numpy(), np.full((32, 32), 2.5, dtype=np.float32), atol=0.3)

  with bh.Context(NULL=1):
    l1_bfp8 = bh.Buffer.randn((32, 32), dtypes.bfp8, l1=True, cores=1)
    assert (l1_bfp8.shape, l1_bfp8.dtype, l1_bfp8.nbytes) == ((32, 32), dtypes.bfp8, 4 * 272)
