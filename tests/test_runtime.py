"""X280 dispatch, DMA, sampling, profiling, runtime grid, layouts, safetensors, sharding, JIT patching, DRAM liveness, and NULL-device tests."""
from __future__ import annotations

import os
import struct
from types import SimpleNamespace
from unittest.mock import patch

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

import tinybh
from extra.bfp import pack_bfp4, pack_bfp8, unpack_bfp4, unpack_bfp8
from tinygrad.dtype import dtypes
from tinybh.runtime import Card, Cluster, Grid, P100, P100A, P150, Param, Queue, abi, get_cluster
from tinybh.runtime.abi import L1_END, Program
from tinybh.runtime.card import Mem, RingQueue
from tinybh.runtime.grid import worker_x, worker_y
from tinybh.runtime.sys import Allocator, visible_cards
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
    self.tl, self.l1_allocs, self._l1_limits, self._next = [0, 0], {}, None, 0x10000
    self.submissions = []
    self.dram_heap = Allocator(dram_size, base=dram_base, block_size=4096)
  def alloc_host(self, n: int):
    addr, self._next = self._next, self._next + ((n + 63) & ~63)
    return Mem(self, addr, n, "host", _FakeHost(n))
  def alloc_dram(self, n: int): return Mem(self, self.dram_heap.alloc(n), n, "dram", None, self.dram_heap)
  def alloc_l1(self, n: int, mask=None): return Mem(self, 0, n, "l1")
  def _free_mem(self, m: Mem):
    if m._heap is not None: m._heap.free(m.addr)
  def submit(self, addr: int, cmd: memoryview):
    self.submissions.append(bytes(cmd))
    self.tl[1] += 1
    return self.tl[1]
  def check_l1(self, ends, name: str = ""): pass
  def wait_signal(self, mv, val: int, idx: int = 0): pass
  def sync(self): self.tl[0] = self.tl[1]


@pytest.mark.parametrize("grid", [P150, P100A, Grid(1, 10, 7), Grid(7, 10, 8), Grid(13, 10, 8), Grid(4, 3)])
def test_full_worker_grid(grid):
  assert grid.tiles == grid.workers == grid.cols * grid.rows
  assert grid.worker_coords() == tuple((worker_x(x), worker_y(y)) for x in range(grid.cols) for y in range(grid.rows))
  assert grid.all_tiles_rect() == (*grid.core_coord(0), *grid.core_coord(grid.workers - 1))
  assert abi.X280_TILE not in grid.worker_coords()


def test_layouts_safetensors_and_shard_plan(tmp_path):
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

  card, g, arr = _FakeCard(), Queue(), np.zeros((4, 16, 16), dtype=np.float32)
  l1_sharded = g.shard_l1(arr, card, tilize=True)
  assert (l1_sharded.shape, l1_sharded.core_mask) == ((16, 16), 0xF)
  l1_rep = g._with_capture(lambda: Buffer.from_numpy(arr[0], tilize=True, device=card, l1=True, cores=3))
  assert (l1_rep.shape, l1_rep.core_mask) == ((16, 16), 0x7)
  dram_tmp = g._with_capture(lambda: Buffer.from_numpy(arr[0], tilize=True, device=card))
  assert (dram_tmp.shape, dram_tmp.mem.space) == ((16, 16), "pending")


def test_one_ordered_stream_per_card():
  c, q = _FakeCard(), Queue()
  h, d = c.alloc_host(64), c.alloc_dram(64)
  q.copy(d, h)
  q.exec(c, Program(bytes(64)), [d])
  q.cpu_call(c, abi.CPU_OP_NOP, [d, Param("pos", "i", bounds=(0, 15))])
  q.copy(h, d)
  cg = q.compile()
  cg.run({"pos": 15}, wait=True)
  assert cg.streams[c].mem is None
  cmd, = c.submissions
  assert len(cmd) == 192
  assert [cmd[i] for i in (0, 32, 96, 160)] == [abi.PKT_COPY, abi.PKT_EXEC, abi.PKT_CPU_CALL, abi.PKT_COPY]
  assert struct.unpack_from("<Qi", cmd, 128) == (d.addr, 15)
  for bad in (16, -1):
    with pytest.raises(ValueError, match="outside"): cg.run({"pos": bad})
  assert len(c.submissions) == 1
  q = Queue()
  q.cpu_call(c, abi.CPU_OP_NOP, bytes(abi.CMD_STAGE_SIZE - abi.PKT_SIZE + 1))
  with pytest.raises(ValueError, match="staging window"): q.compile()


def test_x280_ring_wrap_and_backpressure():
  win, addr = _FakeHost(2 << 20), 0x1234567800
  ring = RingQueue(SimpleNamespace(_x280_win=win, timeline=SimpleNamespace(addr=addr), timeout_s=0, on_hang=None))
  assert struct.unpack_from("<Q", win.mv, abi.X280_CTRL_OFF) == (0,)
  assert struct.unpack_from("<Q", win.mv, abi.X280_CTRL_OFF + 8) == (addr,)
  inline = memoryview(bytes(range(256)) * (abi.INLINE_BYTES // 256))
  pinned = memoryview(bytes(abi.INLINE_BYTES + abi.PKT_SIZE))
  ring.ptrs[1] = 0xffffffff
  ring.submit(addr, inline, 0)
  assert ring.ptrs[0] == 0
  assert struct.unpack_from("<QI", win.mv, abi.X280_RING_OFF) == (1 << 63 | abi.X280_INLINE_OFF, len(inline))
  assert win.mv[abi.X280_INLINE_OFF:abi.X280_INLINE_OFF + len(inline)] == inline
  with pytest.raises(RuntimeError, match="ring slot"): ring.submit(addr, inline, abi.INLINE_SLOTS)
  ring.submit(addr, pinned, abi.RING_DEPTH - 1)
  assert struct.unpack_from("<QI", win.mv, abi.X280_RING_OFF + (abi.RING_DEPTH - 1) * 16) == (addr, len(pinned))
  with pytest.raises(RuntimeError, match="ring slot"): ring.submit(addr, pinned, abi.RING_DEPTH)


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
  stream = step.compiled.streams[card]
  assert struct.unpack_from("<Qi", stream.mv, abi.PKT_SIZE) == (0x100000, 10)
  assert step(t2, pos.bind(42)) is t2
  assert (traces, len(step.cache)) == (1, 1)
  assert struct.unpack_from("<Qi", stream.mv, abi.PKT_SIZE) == (0x200000, 42)
  t2.mem._freed = True
  step(t1, pos.bind(7))
  assert struct.unpack_from("<Qi", stream.mv, abi.PKT_SIZE) == (0x100000, 7)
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
  from tinybh import dtypes as dt
  assert dt is dtypes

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
    x = Buffer.randn((2, 32, 32), fmt, device=card, seed=0)
    assert (x.shape, x.dtype, x.layout) == ((2, 32, 32), fmt, TILED)
    got, raw = x.numpy(), x.numpy(raw=True)
    assert got.shape == (2, 32, 32) and raw.shape == x.storage_shape
    if fmt in (dtypes.bf16, dtypes.fp8e4m3, dtypes.bfp8, dtypes.bfp4): assert got.dtype == np.float32
    ref = np.random.default_rng(0).standard_normal((2, 32, 32), dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

  a = Buffer.arange((32, 32), dtypes.bf16, device=card)
  np.testing.assert_allclose(a.numpy(), np.arange(1024, dtype=np.float32).reshape(32, 32), rtol=1e-2)
  o = Buffer.ones((19, 25), dtypes.bfp8, device=card)
  assert o.valid == (19, 25)
  np.testing.assert_allclose(o.numpy(), np.ones((19, 25), dtype=np.float32), atol=1e-3)
  f = Buffer.full((32, 32), 2.5, dtypes.bfp4, device=card)
  np.testing.assert_allclose(f.numpy(), np.full((32, 32), 2.5, dtype=np.float32), atol=0.3)

  with tinybh.Context(NULL=1):
    l1_bfp8 = Buffer.randn((32, 32), dtypes.bfp8, l1=True, cores=1)
    assert (l1_bfp8.shape, l1_bfp8.dtype, l1_bfp8.nbytes) == ((32, 32), dtypes.bfp8, 4 * 272)
    z_l1 = Buffer.zeros((16, 16), dtypes.bf16, l1=True, cores=4)
    assert z_l1.core_mask == 0xF
    b_cnt = Buffer((16, 16), dtypes.f32, l1=True, cores=4)
    assert b_cnt.core_mask == 0xF
    with pytest.raises(ValueError, match="either cores or core_mask"):
      Buffer((16, 16), dtypes.f32, l1=True, cores=4, core_mask=0xF)


def test_public_api_surface_and_tinygrad_unification():
  import tinygrad
  from dataclasses import fields as dc_fields
  # Unified dtypes, Context, and Variable with tinygrad
  assert tinybh.dtypes.bf16 is tinygrad.dtypes.bf16
  assert tinybh.dtypes.bfp8 is tinygrad.dtypes.bfp8
  assert tinybh.Context is tinygrad.Context
  assert tinybh.Variable is tinygrad.Variable
  # Nothing at or below raw_kernel is exported at top-level tinybh
  for hidden in ("raw_kernel", "RawKernel", "RawStreams", "Stream", "precision", "bh", "Val", "KernelProgram"):
    assert hidden not in tinybh.__all__ and hidden not in dir(tinybh) and not hasattr(tinybh, hidden)
  for sub in ("autogen", "asm", "raw", "runtime", "x280"):
    assert sub not in tinybh.__all__ and sub not in dir(tinybh)
  # Fresh import never eagerly exposes autogen/raw/asm on tinybh
  import subprocess, sys
  proc = subprocess.run([sys.executable, "-c",
    "import tinybh as bh; assert not any(hasattr(bh, n) for n in ('raw_kernel', 'autogen', 'asm', 'precision', 'raw', 'x280'))"],
    capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  # Raw kernel escape hatch lives explicitly in tinybh.raw
  from tinybh.raw import RawKernel, RawStreams, Stream, raw_kernel
  assert callable(raw_kernel) and RawKernel and RawStreams and Stream
  # Allowlisted bh.sfpu hides internal compiler helpers
  assert not hasattr(tinybh.sfpu, "compile_sfpu")
  assert not hasattr(tinybh.sfpu, "loadi")
  assert not hasattr(tinybh.sfpu, "interleave2")
  assert hasattr(tinybh.sfpu, "lut6") and hasattr(tinybh.sfpu, "exexp")
  # Program declares computed fields cleanly (no undeclared setattr)
  assert {"entries", "ctrl", "cores", "flags", "l1_end", "exchange", "pid"} <= {f.name for f in dc_fields(Program)}
  # _Stream.patch rejects missing runtime patches even when values is empty/None
  c, q = _FakeCard(), Queue()
  q.exec(c, Program(bytes(64)), [tinybh.runtime.Param("pos", "i", bounds=(0, 7))])
  cg = q.compile()
  with pytest.raises(KeyError, match="missing runtime patch"): cg.run()
  with pytest.raises(KeyError, match="missing runtime patch"): cg.run({})


@pytest.fixture(scope="module")
def card():
  if not (int(os.getenv("TT_TEST_DEVICE") or 0) or os.getenv("TT_DEVICES")): pytest.skip("requires a locked Blackhole card")
  return Cluster([0], eth=False)[0]


@pytest.fixture(scope="module")
def cluster():
  if not (int(os.getenv("TT_TEST_DEVICE") or 0) or os.getenv("TT_DEVICES")): pytest.skip("requires locked Blackhole cards")
  if len(visible_cards()) < 2: pytest.skip("requires 2 Blackhole cards")
  return get_cluster()


@pytest.mark.parametrize("cores", [1, 73, -1, 0])
def test_x280_ordered_replay(card, cores):
  nw = cores if cores > 0 else len(card.workers) + cores

  @tinybh.kernel(cores=nw)
  def inc(g, x):
    out = g.dram(x)
    out[g.core.id] = x[g.core.id].read() + 1
    return out

  q, src = Queue(), np.arange(nw * 16, dtype=np.float32)
  dst = np.empty_like(src)
  x = Buffer.empty((nw, 1, 16), dtypes.f32, device=card, layout=TILED)
  q.copy(x.mem, memoryview(src))
  y = inc.enqueue(q, x)
  q.cpu_call(card, abi.CPU_OP_NOP)
  q.copy(memoryview(dst), y.mem)
  cg = q.compile()
  try:
    for _ in range(3):
      seq = card.tl[1]
      src += 2
      cg.run(wait=True)
      assert card.tl[0] == card.tl[1] == (seq + 1) & 0xffffffff
      np.testing.assert_array_equal(dst, src + 1)
  finally:
    x.free(); y.free()


def test_x280_program_cache_eviction(card):
  from tinybh.asm import assemble_rv32
  # Give the same return instruction distinct image IDs using the reserved header words.
  ret = assemble_rv32([])[0]
  image = Program.pack((ret,) * 5, active=1, flags=abi.PROG_DMA_ONLY).image
  programs = [Program(image[:40] + struct.pack("<I", i) + image[44:]) for i in range(1, 258)]
  q = Queue()
  for prog in [*programs, programs[-1], programs[0]]: q.exec(card, prog, [])
  before = tinybh.x280.stats(card)
  q.run()
  after = tinybh.x280.stats(card)
  assert after["cp_exec_count"] - before["cp_exec_count"] == 259
  assert after["cp_prog_count"] - before["cp_prog_count"] == 258  # One hit, then reload the evicted first image.


def test_x280_pinned_stream_boundary(card):
  q = Queue()
  # The second packet has only its header in the first staging window.
  q.cpu_call(card, abi.CPU_OP_NOP, bytes(abi.CMD_STAGE_SIZE - 2 * abi.PKT_SIZE))
  q.cpu_call(card, abi.CPU_OP_NOP, bytes(abi.PKT_SIZE))
  before = tinybh.x280.stats(card)["cpu_call_count"]
  cg = q.compile()
  assert cg.streams[card].mem is not None
  cg.run(wait=True)
  assert tinybh.x280.stats(card)["cpu_call_count"] == before + 2


def test_x280_staged_peer_replay(card):
  from tinybh.runtime.sys import visible_cards
  if len(visible_cards()) < 2: pytest.skip("requires two cards")
  cl = Cluster([card, 1], eth=False)
  n = abi.STAGE_CHUNK * abi.STAGE_SLOTS + 64
  a, b = (c.alloc_dram(n) for c in cl)
  src, dst, q = bytearray(n), bytearray(n), Queue(cl)
  try:
    q.copy(a, bytearray(64), nbytes=64)
    q.copy(b, src)
    q.copy(a, b, via="pcie")
    q.copy(dst, a)
    cg = q.compile()
    for i in range(2):
      src[:] = np.random.default_rng(i).bytes(n)
      cg.run(wait=True)
      assert dst == src
  finally:
    cl.close()
    a.free(); b.free()


def test_x280_padded_logits(card):
  logits = np.zeros((1, 65539), np.float32)  # 16x16 faces span multiple sampler staging windows.
  logits[0, -1] = 10
  x = Buffer.from_numpy(logits, device=card, tilize=True, face=16)
  try:
    with pytest.warns(UserWarning, match="padded 16x16"):
      assert tinybh.x280.sample(x) == logits.size - 1
    with pytest.raises(ValueError), pytest.warns(UserWarning, match="padded 16x16"):
      tinybh.x280.sample(x, vocab_size=logits.size + 1)
  finally:
    x.free()


def test_1d_vector_defaults_to_1x16_faces():
  v = Buffer(64, dtypes.bf16)
  assert (v.shape, v.face) == ((1, 64), (1, 16))
  arr, s = Buffer.pack_numpy(np.zeros(50, np.float32), dtypes.bf16, tilize=True)
  assert (s.shape, s.face, s.valid) == ((1, 50), (1, 16), (1, 50))
  assert arr.shape == (1, 4, 1, 16)


def test_x280_full_grid_and_stats(card):
  assert len(card.workers) == card.grid.cols * card.grid.rows
  assert isinstance(card.ring, RingQueue)
  st = tinybh.x280.stats(card)
  assert st["khz"] > 1_500_000  # 1750 MHz PLL4
  assert st["n_workers"] == len(card.workers)
  assert all(t == (0, 0, 0) for t in st["traps"])


@pytest.mark.parametrize("dtype_name", ["bf16", "f32"])
def test_x280_sampler_parity(card, dtype_name):
  from infserver.backend import SamplingParams
  from infserver.sampler import sample_token
  V = 32768
  rng = np.random.default_rng(123)
  logits_f32 = rng.standard_normal(V).astype(np.float32) * 3.0
  logits_f32[17] = np.nan
  logits_f32[100] = logits_f32[200] = 12.5  # exact tie test (must pick lowest idx 100)
  if dtype_name == "bf16":
    raw_u16 = (logits_f32.view(np.uint32) >> 16).astype(np.uint16)
    ref_logits = (raw_u16.astype(np.uint32) << 16).view(np.float32)
    raw_bytes = raw_u16.tobytes()
    dt = dtypes.bf16
  else:
    ref_logits = logits_f32.copy()
    raw_bytes = logits_f32.tobytes()
    dt = dtypes.f32

  mem = card.alloc_dram(len(raw_bytes))
  card.copy_host(True, mem.addr, raw_bytes)
  buf = SimpleNamespace(mem=mem, shape=(V,), dtype=dt, face=None, valid=None)
  sampler = tinybh.x280.X280Sampler(card)
  try:
    cases = [
      (SamplingParams(temperature=0.0), []),
      (SamplingParams(temperature=0.0, repetition_penalty=1.3), [100, 100, 200, 5]),
      (SamplingParams(temperature=0.0, presence_penalty=0.5, frequency_penalty=0.2), [100, 100, 200]),
      (SamplingParams(temperature=0.0, logit_bias={100: -20.0, 200: -20.0, 777: 25.0}), []),
      (SamplingParams(temperature=0.8, top_k=50, top_p=0.9), []),
      (SamplingParams(temperature=0.7, top_k=0, top_p=0.9), []),
      (SamplingParams(temperature=0.9, top_k=0, top_p=1.0, min_p=0.05), []),
      (SamplingParams(temperature=0.85, top_k=0, top_p=0.9, min_p=0.02, repetition_penalty=1.15), [100, 200, 300]),
    ]
    for params, hist in cases:
      ref_tok = sample_token(ref_logits, params, hist, np.random.default_rng(999))
      got_tok = sampler.sample_buffer(buf, params, hist, np.random.default_rng(999))
      assert got_tok == ref_tok, f"{dtype_name} {params}: got {got_tok} != ref {ref_tok}"
  finally:
    sampler.close()
    mem.free()


def test_x280_jit_fused_kernel_and_sample(card):
  nw = len(card.workers)

  @tinybh.kernel(cores=nw)
  def add_bias(g, x, b):
    out = g.dram(x)
    out[g.core.id] = (x[g.core.id].read() + b[g.core.id].read()).pack()
    return out

  @tinybh.kernel(cores=1)
  def lookup_tok(g, table, tok_buf):
    tok = tok_buf.read().scalar(0)
    out = g.dram((1, 16), dtypes.f32)
    out[...] = table[tok].read()
    return out

  rng = np.random.default_rng(7)
  x_np = rng.standard_normal((nw, 1, 16)).astype(np.float32)
  b_np = rng.standard_normal((nw, 1, 16)).astype(np.float32)
  tab_np = np.arange(nw * 16 * 16, dtype=np.float32).reshape(nw * 16, 1, 16)
  bx = tinybh.Buffer.from_numpy(x_np, layout=tinybh.TILED, device=card)
  bb = tinybh.Buffer.from_numpy(b_np, layout=tinybh.TILED, device=card)
  btab = tinybh.Buffer.from_numpy(tab_np, layout=tinybh.TILED, device=card)
  try:
    @tinybh.jit
    def fused(x, b, tab):
      y = add_bias(x, b)
      tok_buf = tinybh.x280.sample(y, temperature=0.0, out="dram", timed=True)
      return y, tok_buf, lookup_tok(tab, tok_buf)

    y, tok_buf, row = fused(bx, bb, btab)
    ref_tok = int(np.argmax((x_np + b_np).ravel()))
    assert int(tok_buf.numpy(raw=True).ravel()[0]) == ref_tok
    np.testing.assert_allclose(row.numpy(raw=True).ravel(), tab_np[ref_tok].ravel())
    prof = tinybh.x280.profile(card, limit=16)
    assert any(ev["opcode"] == abi.PKT_CPU_CALL for ev in prof)
    row.free(); tok_buf.free(); y.free()
  finally:
    bx.free(); bb.free(); btab.free()


@pytest.mark.parametrize("dtype_name", ["bf16", "f32"])
def test_x280_two_card_sampler_parity(cluster, dtype_name):
  from infserver.backend import SamplingParams
  from infserver.sampler import sample_token
  c0, c1 = cluster[0], cluster[1]
  V = 32768
  half = V // 2
  rng = np.random.default_rng(321)
  logits_f32 = rng.standard_normal(V).astype(np.float32) * 3.0
  logits_f32[17] = np.nan
  logits_f32[half + 55] = np.nan
  logits_f32[100] = logits_f32[half + 200] = 12.5  # cross-card exact tie (must pick 100)
  if dtype_name == "bf16":
    raw_u16 = (logits_f32.view(np.uint32) >> 16).astype(np.uint16)
    ref_logits = (raw_u16.astype(np.uint32) << 16).view(np.float32)
    dt = dtypes.bf16
  else:
    ref_logits = logits_f32.copy()
    dt = dtypes.f32
  b0 = Buffer.from_numpy(ref_logits[:half], dt, device=c0, tilize=True)
  b1 = Buffer.from_numpy(ref_logits[half:], dt, device=c1, tilize=True)
  sampler = tinybh.x280.X280Sampler(c0)
  try:
    # Direct eager 2-card greedy sample
    assert tinybh.x280.sample([b0, b1]) == sample_token(ref_logits, SamplingParams(temperature=0.0))
    # Full parity suite across 2 cards via X280Sampler
    cases = [
      (SamplingParams(temperature=0.0), []),
      (SamplingParams(temperature=0.0, repetition_penalty=1.3), [100, 100, half + 200, 5]),
      (SamplingParams(temperature=0.0, logit_bias={100: -20.0, half + 200: 25.0}), []),
      (SamplingParams(temperature=0.8, top_k=50, top_p=0.9), []),
      (SamplingParams(temperature=0.7, top_k=0, top_p=0.9), []),
      (SamplingParams(temperature=0.9, top_k=0, top_p=1.0, min_p=0.05), []),
      (SamplingParams(temperature=0.85, top_k=0, top_p=0.9, min_p=0.02, repetition_penalty=1.15), [100, half + 200]),
    ]
    for params, hist in cases:
      ref_tok = sample_token(ref_logits, params, hist, np.random.default_rng(999))
      got_tok = sampler.sample_buffer([b0, b1], params, hist, np.random.default_rng(999))
      assert got_tok == ref_tok, f"2-card {dtype_name} {params}: got {got_tok} != ref {ref_tok}"
  finally:
    sampler.close()
    b0.free(); b1.free()


def test_x280_oob_ring_wrap(card):
  import time
  from tinybh.x280 import OobProfiler, _OOB_RING_CAP
  prof = OobProfiler(card, tiles=[0], mode="pc")
  if not prof._clusters: pytest.skip("requires an auxiliary X280 cluster")
  prof.start()
  time.sleep(0.05)
  tr = prof.stop()
  assert tr.total_captured > _OOB_RING_CAP
  assert len(tr.samples) == _OOB_RING_CAP
  assert np.all(tr.samples["tile_id"] == 0)
  assert np.all(tr.samples["mtime"] > 0)


def test_x280_oob_profiler_and_symbolization(card):
  if len(card._x280_clusters) < 4: pytest.skip("profiling throughput requires all three auxiliary clusters")
  from examples.matmul_peak import CONFIGS, RM, RN, KT
  cols, rows = card.grid.shape
  cfg = CONFIGS[0]  # fp16 HiFi4
  a = tinybh.Buffer.empty((rows, RM, KT, 64, 16), cfg.in_dtype, device=card, layout=tinybh.TILED)
  b = tinybh.Buffer.empty((cols, RN, KT, 16, 64), cfg.in_dtype, device=card, layout=tinybh.TILED)
  g = Queue()
  out = cfg.kernel().enqueue(g, a, b, timed=True)
  cg = g.compile()
  try:
    cg.run(wait=True)
    with tinybh.x280.oob_profile(card, mode="full", n_harts=3) as prof:
      cg.run(wait=True)
    tr = prof.trace
    assert tr is not None
    sm = tr.summary()
    assert sm["samples_total"] > 1000
    assert sm["rate_khz"] > 5000.0  # > 5M samples/s across all 140 tiles
    assert sm["fpu_pct"] > 90.0
    assert sm["unpack_pct"] > 50.0
    assert "pack_pct" in sm and "sfpu_pct" in sm
    assert sm["noc0_rd_kib"] > 10000.0
    assert sm["noc1_wr_kib"] > 10000.0
    prog = g.launches[0][1]
    hs = tr.pc_hotspots(prog=prog)
    assert hs["TRISC1"] and any("0x" in h["asm"] and len(h["asm"]) > 8 for h in hs["TRISC1"])
    pp = tr.pc_profile(prog=prog)
    assert pp["TRISC1"]["cats"].get("compute", 0.0) > 80.0
    assert pp["TRISC1"]["pcs"] and pp["TRISC1"]["loops"]
    assert any(f["sym"] == "fw_wait" for f in pp["BRISC"]["fw"])
    ts = tr.timeseries(tile_id=0, buckets=4)
    assert len(ts) >= 2 and any(row["fpu_pct"] > 90.0 for row in ts)
  finally:
    out.free(); a.free(); b.free()
