from __future__ import annotations
import os, struct, tempfile, unittest
from unittest.mock import patch
import ml_dtypes
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import tinybh
from tinybh.autogen import cfg, rv32, tensix as tt
from tinybh.dtype import dtypes
from tinybh.asm import A0, RInst, RV32Builder, assemble_rv32
from tinybh.runtime import (Allocator, Card, CommandGraph, Grid, Mem, P100, P100A, P150, P300, Program, worker_x, worker_y)
from tinybh.runtime.abi import KERNEL_CTRL, L1_END, PROG_DMA_ONLY
from tinybh.runtime.graph import _capture
from tinybh.runtime.buffer import Buffer, ROW_MAJOR, ShardPlan, TILED
from tinybh.tools import disasm, pmc, viz

class TestAutogen(unittest.TestCase):
  def test_tensix_roundtrip_and_effects(self):
    m = tt.MVMUL(dst=64, addr_mod=2, release=3)
    self.assertEqual(tt.decode(int(m)), m)
    self.assertEqual(m.bank_effects, (0, 3, 3))
    self.assertEqual(m.replace(dst=128, release=1).dst, 128)
    self.assertEqual(m.replace(dst=128, release=1).release, 1)

    self.assertEqual(tt.UNPACR(unpacker=0, set_dvalid=1, last=1).bank_effects, (1, 0, 0))
    self.assertEqual(tt.UNPACR(unpacker=1, set_dvalid=1, last=1).bank_effects, (2, 0, 0))
    self.assertEqual(tt.TRNSPSRCB().bank_effects, (0, 2, 0))
    self.assertEqual(tt.CLEARDVALID(release=2).bank_effects, (0, 2, 2))
    self.assertEqual(tt.SEMPOST(sems=1 << 5).sem_mask, 1 << 5)

    mad = tt.SFPMAD(a=1, b=2, c=3, dest=4)
    self.assertEqual(mad.lreg_writes, 1 << 4)
    self.assertEqual(mad.lreg_reads, (1 << 1) | (1 << 2) | (1 << 3))
    self.assertEqual(mad.lreg_late_writes, 1 << 4)
    self.assertIsNotNone(tt.PACR(flush=1).check_hw())

  def test_cfg_and_rv32(self):
    self.assertIn((cfg.Space.THREAD, 1), cfg.CFG_FIELDS)
    self.assertIn((cfg.Space.CONFIG, 1), cfg.CFG_FIELDS)
    self.assertEqual(cfg.fidelity_plan("half", "half"), (4, 1))
    self.assertEqual(cfg.fidelity_plan("bfloat16", "bfloat16"), (3, 1))
    self.assertEqual(cfg.bfp_bytes(256, "bfp8"), 272)

    w = rv32.enc_i(0x13, 0, 10, 0, 42)
    name, info = rv32.rv_decode(w)
    self.assertEqual((name, info.rd, info.rs1, info.imm), ("addi", 10, 0, 42))

class TestGridAndSKUDetection(unittest.TestCase):
  def test_sku_presets(self):
    self.assertEqual((P150.cols, P150.rows, P150.tiles, P150.workers, P150.banks), (14, 10, 140, 138, 8))
    self.assertEqual((P100A.cols, P100A.rows, P100A.tiles, P100A.workers, P100A.banks), (12, 10, 120, 118, 7))
    self.assertEqual((P100.cols, P100.rows, P100.tiles, P100.workers, P100.banks), (12, 10, 120, 118, 8))
    self.assertEqual((P300.cols, P300.rows, P300.tiles, P300.workers, P300.banks), (12, 10, 120, 118, 8))
    self.assertEqual((P150.cp_coord, P150.dma_coord), ((16, 10), (16, 11)))
    self.assertEqual((P100A.cp_coord, P100A.dma_coord), ((14, 10), (14, 11)))

  def test_worker_rects_cover_exact_workers(self):
    for g in (P150, P100A, Grid(1, 10, 7), Grid(7, 10, 8), Grid(13, 10, 8), Grid(4, 3, reserved=4), Grid(3, 4, reserved=0)):
      covered = []
      for x0, y0, x1, y1 in g.worker_rects():
        for x in range(g.cols):
          tx = worker_x(x)
          if x0 <= tx <= x1:
            for y in range(g.rows):
              ty = worker_y(y)
              if y0 <= ty <= y1: covered.append((tx, ty))
      self.assertEqual(set(covered), set(g.worker_coords()))
      self.assertEqual(len(covered), g.workers)
      if g.reserved >= 2: self.assertNotIn(g.cp_coord, covered)
      if g.reserved: self.assertNotIn(g.dma_coord, covered)

  def test_telemetry_and_parse(self):
    g13 = Grid.from_telemetry(0x1fff, 0x7f, 0x0ff0, sku="p150-harvested")
    self.assertEqual((g13.cols, g13.tiles, g13.workers, g13.banks), (13, 130, 128, 7))
    for spec, want in (("p150", P150), ("p100a", P100A), ("12,7", Grid(12, 10, 7)), ("14x10", Grid(14, 10, 8)),
                       ("118", P100A), ("120", P100A), ("138", P150), ("140", P150)):
      self.assertEqual(Grid.parse(spec), want)
    self.assertEqual(P100A.fmt_mask((1 << 118) - 1), "all 118c")
    self.assertEqual(P150.fmt_mask(1 << 0), "core(0,0)")

class TestWeights(unittest.TestCase):
  def test_layouts(self):
    a = np.arange(2 * 37 * 19, dtype=np.float32).reshape(2, 37, 19).swapaxes(-1, -2)
    row, spec = Buffer.pack_numpy(a, layout=ROW_MAJOR)
    self.assertEqual((spec.layout, row.tobytes()), (ROW_MAJOR, a.tobytes()))
    faces, spec = Buffer.pack_numpy(a, tilize=True)
    self.assertEqual((spec.layout, spec.tiles, spec.face, spec.valid, faces.shape), (TILED, (2, 2, 3), (16, 16), (19, 37), (2, 2, 3, 16, 16)))
    padded = np.pad(a, ((0, 0), (0, 13), (0, 11)))
    for i, j in np.ndindex(2, 3):
      np.testing.assert_array_equal(faces[:, i, j], padded[:, 16 * i:16 * i + 16, 16 * j:16 * j + 16])
    np.testing.assert_array_equal(spec.unpack(faces), a)
    np.testing.assert_array_equal(Buffer.pack_numpy(faces, layout=TILED)[0], faces)
    # Custom face heights (1, 8, 16) and unpadded exact-multiple untiling
    f8, s8 = Buffer.pack_numpy(a, tilize=True, face=8)
    self.assertEqual((s8.tiles, s8.face, s8.valid, f8.shape), ((2, 3, 3), (8, 16), (19, 37), (2, 3, 3, 8, 16)))
    np.testing.assert_array_equal(s8.unpack(f8), a)
    exact = np.arange(32 * 48, dtype=np.float32).reshape(32, 48)
    f_ex, s_ex = Buffer.pack_numpy(exact, tilize=True)
    self.assertEqual((s_ex.tiles, s_ex.valid, s_ex.shape), ((2, 3), None, (32, 48)))
    np.testing.assert_array_equal(s_ex.unpack(f_ex), exact)
    with self.assertRaises(ValueError): Buffer.pack_numpy(a, layout=ROW_MAJOR, tilize=True)
    with self.assertRaises(ValueError): Buffer((2, 2, 8, 16), dtypes.bfp8)
    with self.assertRaises(ValueError): Buffer((2, 2, 3, 16), dtypes.bf16)
    with self.assertRaises(TypeError): Buffer.pack_numpy(a, dtypes.i32)

  def test_safetensors_and_shard_plan(self):
    a = np.array([[1.0, -2.5], [0.5, 4.25]], np.float32)
    bits, spec = Buffer.pack_numpy(a, dtypes.bf16)
    np.testing.assert_array_equal(bits, [[0x3f80, 0xc020], [0x3f00, 0x4088]])
    self.assertEqual(spec.dtype, dtypes.bf16)
    np.testing.assert_array_equal(Buffer.pack_numpy(bits, dtypes.bf16)[0], bits)
    with tempfile.TemporaryDirectory() as tmp:
      path = tmp + "/model.safetensors"
      save_file({"w": a.astype(ml_dtypes.bfloat16)}, path)
      with patch.object(Buffer, "from_numpy", side_effect=Buffer.pack_numpy):
        row, spec = Buffer.from_safetensors(path, "w", index=1, layout=ROW_MAJOR)
      np.testing.assert_array_equal(row, bits[1])
      self.assertEqual(spec.dtype, dtypes.bf16)

    p0 = ShardPlan.build(P100, 0, lambda r, x, y: (r, x) if x % 2 else None)
    p1 = ShardPlan.build(P150, 1, lambda r, x, y: (r, x) if x % 2 else None)
    self.assertEqual((p0.mask.bit_count(), p1.mask.bit_count()), (58, 68))
    self.assertEqual(p1.groups[-1], ((1, 13), tuple(range(130, 138))))
    self.assertEqual(p0.local_shape((2, 14, 19, 37)), (19, 37))
    with self.assertRaises(ValueError): ShardPlan.build(P150, 0, lambda r, x, y: -1)
    with self.assertRaises(ValueError): ShardPlan.build(P150, 0, lambda r, x, y: () if y else 0).local_shape((14, 19, 37))

  def test_bfp_packer_and_simplified_l1_api(self):
    from extra.bfp import pack_bfp4, pack_bfp8, unpack_bfp4, unpack_bfp8

    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 4, 16, 16)).astype(np.float32)
    p8 = pack_bfp8(x, group=4)
    self.assertEqual(p8.shape, (2, 4, 17, 16))
    np.testing.assert_allclose(unpack_bfp8(p8, group=4), x, rtol=0.05, atol=0.05)
    raw8, spec8 = Buffer.pack_numpy(p8, dtypes.bfp8, layout=TILED)
    self.assertEqual((raw8.shape, spec8.dtype), ((2, 4, 17, 16), dtypes.bfp8))

    p4 = pack_bfp4(x, group=4)
    self.assertEqual(p4.shape, (2, 4, 9, 16))
    np.testing.assert_allclose(unpack_bfp4(p4, group=4), x, rtol=0.35, atol=0.35)
    raw4, spec4 = Buffer.pack_numpy(p4, dtypes.bfp4, layout=TILED)
    self.assertEqual((raw4.shape, spec4.dtype), ((2, 4, 9, 16), dtypes.bfp4))

    # Offline mock card check for single-card shard_l1 shorthand, default axis-0 shard, replicate, and g.from_numpy
    card = object.__new__(tinybh.Card)
    card.grid, card.name, card.workers = P150, "mock0", tuple(range(P150.workers))
    card.l1_allocs, card._l1_limits = {}, None
    card.alloc_host = lambda nb: tinybh.Mem(card, 0, nb, "host", host=type("H", (), {"__setitem__": lambda self, k, v: None})())
    card.alloc_l1 = lambda nb, mask=None: tinybh.Mem(card, 0, nb, "l1")
    g = CommandGraph()
    arr = np.zeros((4, 16, 16), dtype=np.float32)
    l1_sharded = g.shard_l1(arr, card, tilize=True)
    self.assertIsInstance(l1_sharded, Buffer)
    self.assertEqual((l1_sharded.shape, l1_sharded.core_mask), ((16, 16), 0xF))
    l1_rep = g.from_numpy(arr[0], tilize=True, device=card, l1=True, cores=3)
    self.assertIsInstance(l1_rep, Buffer)
    self.assertEqual((l1_rep.shape, l1_rep.core_mask), ((16, 16), 0x7))
    dram_tmp = g.from_numpy(arr[0], tilize=True, device=card)
    self.assertEqual((dram_tmp.shape, dram_tmp.mem.space), ((16, 16), "pending"))

  @unittest.skipUnless(os.getenv("TT_TEST_DEVICE") == "2", "requires two Blackhole cards")
  def test_two_cards(self):
    a = np.arange(2 * 12 * 19 * 37, dtype=np.float32).reshape(2, 12, 19, 37)
    cards = [tinybh.get_card(i) for i in range(2)]
    g = CommandGraph()
    with tempfile.TemporaryDirectory() as tmp, tinybh.l1_scope():
      save_file({"w": a}, tmp + "/w.safetensors")
      with safe_open(tmp + "/w.safetensors", framework="np") as f:
        parts = g.shard_l1(f.get_slice("w"), cards, lambda r, x, y: (r, x) if x < 12 else None, tilize=True)
      copies = []
      for i in range(6):
        src = Buffer.from_numpy(a[0, i], device=cards[0], layout=ROW_MAJOR)
        dst = Buffer.empty(src, device=cards[1])
        g.copy(dst.mem, src.mem, via="pcie")
        copies.append(dst)
      cg = g.compile()
      for _ in range(2):
        cg.run(wait=True)
        for r, t in enumerate(parts):
          for cid in range(len(cards[r].workers)):
            if t.core_mask >> cid & 1: np.testing.assert_array_equal(t.numpy(worker=cid), a[r, cid // 10])
        for i, t in enumerate(copies): np.testing.assert_array_equal(t.numpy(), a[0, i])

  @unittest.skipUnless(os.getenv("TT_TEST_DEVICE") in ("1", "2"), "requires a Blackhole card")
  def test_upload_replay(self):
    a = np.arange(2 * 19 * 37, dtype=np.float32).reshape(2, 19, 37)
    @tinybh.jit
    def step():
      w = Buffer.from_numpy(a, tilize=True)
      return Buffer.shard_l1(w, [0], lambda r, x, y: x if x < 2 else None)
    with tinybh.l1_scope():
      t, = step()
      expected = a.copy()
      a.fill(0)
      step()
      for i in range(2): np.testing.assert_array_equal(t.numpy(worker=10 * i), expected[i])
      with self.assertRaises(ValueError): t.numpy(worker=20)

  @unittest.skipUnless(os.getenv("TT_TEST_DEVICE") in ("1", "2"), "requires a Blackhole card")
  def test_replay(self):
    b = RV32Builder()
    src_r, dst_r = b.ld(A0, 0), b.ld(A0, 8)
    b.st(dst_r, b.ld(src_r, 0), 0)
    b.emit(RInst("fence"))
    entry, ret = assemble_rv32(b.insts)[0], assemble_rv32([])[0]
    prog = Program.pack((entry, ret, ret, ret, ret), active=1, flags=PROG_DMA_ONLY, name="copy_word")
    card, g = tinybh.get_card(), CommandGraph()
    with tinybh.l1_scope():
      out = [Buffer.l1((1, 16), dtypes.i32, card, layout=ROW_MAJOR, cores=1) for _ in range(2)]
      for i in range(2):
        src, = g.shard_l1(np.full((1, 16), 12345 + i, np.int32), [card], lambda r, x, y: () if x == y == 0 else None)
        g.exec(card, prog, [src.mem, out[i].mem], reads=[src.mem], writes=[out[i].mem])
      cg = g.compile()
      for _ in range(10):
        cg.run(wait=True)
        for i in range(2): self.assertEqual(out[i].numpy(worker=0)[0, 0], 12345 + i)

class TestRuntimeAndTools(unittest.TestCase):
  def test_allocator_and_spec(self):
    heap = Allocator(4096, base=0x1000, block_size=64)
    a = heap.alloc(128)
    b = heap.alloc(256)
    self.assertFalse(heap.empty)
    heap.free(a); heap.free(b)
    self.assertTrue(heap.empty)
    self.assertEqual(heap.free_blocks, [(0, 4096)])

    s = Buffer((4, 16, 16), dtypes.bf16)
    self.assertEqual((s.face, s.nbytes, s.storage_shape), ((16, 16), 4 * 256 * 2, (4, 16, 16)))
    self.assertEqual(s.view(32, 32).tiles, (2, 2))
    self.assertEqual(s.view(32, 32).shape, (32, 32))
    self.assertEqual(s.view(32, 32).to_tensor(0).shape, (32, 32))
    v1 = Buffer((1, 128), dtypes.f32)
    self.assertEqual((v1.face, v1.shape, v1.nbytes), ((1, 16), (1, 128), 128 * 4))
    b8 = Buffer((2, 3, 16, 16), dtypes.bfp8)
    self.assertEqual((b8.storage_shape, b8.nbytes), ((2, 3, 17, 16), 6 * 272))

  def test_image_assemble_and_disasm(self):
    codes = []
    for role in range(5):
      b = RV32Builder()
      if role == 0: b.fw.wait(KERNEL_CTRL, 1)
      elif role == 3: b.words(tt.inline(int(tt.MVMUL(dst=0, addr_mod=2, release=3))))
      codes.append(assemble_rv32(b.insts, gp_base=KERNEL_CTRL + 0x800)[0])
    prog = Program.pack(tuple(codes), ctrl=64, active=118, name="smoke")
    self.assertEqual(prog.cores, 118)
    tabs = disasm.disassemble(prog.image)
    by_name = {t["name"].split()[0]: t["src"] for t in tabs}
    self.assertEqual(len(tabs), 6)
    self.assertIn("FW_WAIT", by_name["BRISC"])
    self.assertIn("MVMUL", by_name["TRISC1"])

  def test_pmc_and_debug_and_viz(self):
    names, table = pmc.selection(0, "")
    self.assertTrue(len(names) > 0 and len(table) > 4)
    class MockIface:
      cp = (14, 10); dma = (14, 11); workers = [(1, 2)]
      def read32(self, core, addr): return {0x34: 1, 0x3c: 1, 0xa0: 1}.get(addr, 0)
    self.assertIn("1 idle, 0 stuck", Card.hang_report(MockIface()))
    self.assertEqual(viz.render_overview([]), "VIZ trace is empty")

  def test_jit_auto_param_patching(self):
    class FakeHost:
      def __init__(self, n): self.buf = bytearray(n); self.mv = memoryview(self.buf)
      def __setitem__(self, k, v): self.buf[k] = v
      def view(self, off=0, sz=None, fmt="B"):
        v = FakeHost(0); v.mv = self.mv[off:None if sz is None else off + sz].cast(fmt); return v
    class FakeQ:
      def __init__(self): self.submits = []
      def submit(self, addr, nbytes): self.submits.append((addr, nbytes))
    class FakeCard:
      name, grid, workers, l1_limits, l1_allocs = "TT", P150, P150.worker_coords(), (L1_END,) * 138, {}
      exchange_peer, _closed = None, False
      def __init__(self):
        self.tl = [0, 0]
        self.timeline = Mem(self, 0x9000, 16, "host", FakeHost(16))
        self.compute, self.copy_q = FakeQ(), FakeQ()
        self._next = 0x10000
      def alloc_host(self, n):
        addr = self._next; self._next += (n + 63) & ~63
        return Mem(self, addr, n, "host", FakeHost(n))
      def check_l1(self, ends, name=""): pass
      def wait_signal(self, mv, val, idx=0): pass
      def sync(self): self.tl[0] = self.tl[1]
    card, prog, traces = FakeCard(), Program(bytes(64), "dummy"), 0
    @tinybh.jit(dynamic=("pos",))
    def step(x, pos):
      nonlocal traces
      traces += 1
      _capture.get().exec(card, prog, [x.mem, pos])
      return x
    t1 = Buffer((1, 16, 16), dtypes.bf16, mem=Mem(card, 0x100000, 512, "dram"))
    t2 = Buffer((1, 16, 16), dtypes.bf16, mem=Mem(card, 0x200000, 512, "dram"))
    self.assertIs(step(t1, 10), t1)
    stream = step.compiled.streams[card, "compute"]
    self.assertEqual(struct.unpack_from("<Qi", stream.mv, 96), (0x100000, 10))
    self.assertIs(step(t2, 42), t2)
    self.assertEqual((traces, len(step.cache)), (1, 1))
    self.assertEqual(struct.unpack_from("<Qi", stream.mv, 96), (0x200000, 42))
    t2.mem._freed = True
    step(t1, 7)
    self.assertEqual(struct.unpack_from("<Qi", stream.mv, 96), (0x100000, 7))
    with self.assertRaises(ValueError): step(t2, 9)

  def test_liveness_dram_reuse(self):
    class FakeHost:
      def __init__(self, n): self.buf = bytearray(n); self.mv = memoryview(self.buf)
      def __setitem__(self, k, v): self.buf[k] = v
      def view(self, off=0, sz=None, fmt="B"):
        v = FakeHost(0); v.mv = self.mv[off:None if sz is None else off + sz].cast(fmt); return v
    class FakeQ:
      def submit(self, addr, nbytes): pass
    class FakeCard:
      name, grid, workers, l1_limits, l1_allocs = "TT", P150, P150.worker_coords(), (L1_END,) * 138, {}
      exchange_peer, _closed = None, False
      def __init__(self):
        self.tl = [0, 0]
        self.timeline = Mem(self, 0x9000, 16, "host", FakeHost(16))
        self.compute, self.copy_q = FakeQ(), FakeQ()
        self.dram_heap = Allocator(1 << 24, base=0x1000000, block_size=4096)
        self._next = 0x10000
        self.dram_allocs: list[int] = []
      def alloc_host(self, n):
        addr = self._next; self._next += (n + 63) & ~63
        return Mem(self, addr, n, "host", FakeHost(n))
      def alloc_dram(self, n):
        self.dram_allocs.append(n)
        return Mem(self, self.dram_heap.alloc(n), n, "dram", None, self.dram_heap)
      def _free_mem(self, m):
        if m._heap is not None: m._heap.free(m.addr)
      def check_l1(self, ends, name=""): pass
      def wait_signal(self, mv, val, idx=0): pass
      def sync(self): self.tl[0] = self.tl[1]

    card, prog = FakeCard(), Program(bytes(64), "dummy")
    g = CommandGraph()
    x_in = Buffer((16, 16, 16), dtypes.f32, mem=card.alloc_dram(16 * 1024))
    # Chain: x_in -> a (16 KiB) -> b (32 KiB) -> c (16 KiB, can reuse a!) -> d (16 KiB, leaf output)
    # Also e (16 KiB) lives alongside b and dies at op 2, then f (16 KiB) uses a view of c.
    a = g.empty((16, 16, 16), dtypes.f32, device=card)
    b = g.empty((32, 16, 16), dtypes.f32, device=card)
    c = g.empty((16, 16, 16), dtypes.f32, device=card)
    c_hi = c.mem.view(8192, 8192)
    d = g.empty((16, 16, 16), dtypes.f32, device=card)
    self.assertEqual(a.mem.space, "pending")
    with self.assertRaises(ValueError): a.mem.check()
    with self.assertRaises(ValueError): CommandGraph().exec(card, prog, [a.mem])

    g.exec(card, prog, [x_in.mem, a.mem], reads=[x_in.mem], writes=[a.mem])
    g.exec(card, prog, [a.mem, b.mem], reads=[a.mem], writes=[b.mem])
    g.exec(card, prog, [b.mem, c.mem], reads=[b.mem], writes=[c.mem])
    g.exec(card, prog, [c_hi, d.mem], reads=[c_hi], writes=[d.mem])
    cg = g.compile()  # outputs=None: d is unread leaf -> auto-pinned; a, b, c recycled in one arena!

    self.assertEqual(a.mem.space, "dram")
    self.assertEqual(b.mem.space, "dram")
    self.assertEqual(c.mem.space, "dram")
    self.assertEqual(d.mem.space, "dram")
    self.assertEqual(c_hi.space, "dram")
    self.assertEqual(c_hi.addr, c.mem.addr + 8192)
    # Peak simultaneous live recycled temps is max(a+b=48KiB, b+c=48KiB) = 48 KiB (not 64 KiB!)
    self.assertEqual(cg.arena_bytes[card], 48 * 1024)
    # a and c have disjoint lifetimes ([0,1] vs [2,3]), so they share the exact same address!
    self.assertEqual(a.mem.addr, c.mem.addr)
    # Overlapping pairs must never alias
    self.assertTrue(a.mem.addr + a.nbytes <= b.mem.addr or b.mem.addr + b.nbytes <= a.mem.addr)
    self.assertTrue(b.mem.addr + b.nbytes <= c.mem.addr or c.mem.addr + c.nbytes <= b.mem.addr)
    # d is pinned outside the shared arena
    self.assertIsNot(d.mem.root, a.mem.root)
    self.assertIs(a.mem.root, b.mem.root)
    self.assertIs(b.mem.root, c.mem.root)
    # Freeing an arena-backed temp is a safe no-op; freeing pinned d works cleanly
    a.free()
    self.assertFalse(a.mem.root._freed)
    d.free()
    self.assertTrue(d.mem._freed)

  def test_liveness_dram_bank_staggering(self):
    class FakeHost:
      def __init__(self, n): self.buf = bytearray(n); self.mv = memoryview(self.buf)
      def __setitem__(self, k, v): self.buf[k] = v
      def view(self, off=0, sz=None, fmt="B"):
        v = FakeHost(0); v.mv = self.mv[off:None if sz is None else off + sz].cast(fmt); return v
    class FakeQ:
      def submit(self, addr, nbytes): pass
    class FakeCard:
      name, grid, workers, l1_limits, l1_allocs = "TT", P150, P150.worker_coords(), (L1_END,) * 138, {}
      exchange_peer, _closed = None, False
      def __init__(self):
        self.tl = [0, 0]
        self.timeline = Mem(self, 0x9000, 16, "host", FakeHost(16))
        self.compute, self.copy_q = FakeQ(), FakeQ()
        self.dram_heap = Allocator(1 << 32, base=0x10000000, block_size=4096)
        self._next = 0x10000
      def alloc_host(self, n):
        addr = self._next; self._next += (n + 63) & ~63
        return Mem(self, addr, n, "host", FakeHost(n))
      def alloc_dram(self, n):
        return Mem(self, self.dram_heap.alloc(n), n, "dram", None, self.dram_heap)
      def _free_mem(self, m):
        if m._heap is not None: m._heap.free(m.addr)
      def check_l1(self, ends, name=""): pass
      def wait_signal(self, mv, val, idx=0): pass
      def sync(self): self.tl[0] = self.tl[1]

    def bank8(addr):
      p = addr >> 12
      return (p ^ (p >> 5) ^ (p >> 9)) & 7

    card, prog = FakeCard(), Program(bytes(64), "dummy")
    g = CommandGraph()
    # Six 16 MiB power-of-2 buffers co-accessed in one op (like SwiGLU bwd); without staggering all hit bank 0.
    bufs = [g.empty((4096, 16, 16), dtypes.f32, device=card) for _ in range(6)]
    out = g.empty((16, 16, 16), dtypes.f32, device=card)
    for b in bufs[:3]: g.exec(card, prog, [b.mem], writes=[b.mem])
    g.exec(card, prog, [b.mem for b in bufs], reads=[b.mem for b in bufs[:3]], writes=[b.mem for b in bufs[3:]])
    g.exec(card, prog, [b.mem for b in bufs[3:]] + [out.mem], reads=[b.mem for b in bufs[3:]], writes=[out.mem])
    cg = g.compile()
    banks = [bank8(b.mem.addr) for b in bufs]
    self.assertEqual(len(set(banks)), 6)
    # Staggering overhead should stay tiny (~1 MiB on 96 MiB total)
    self.assertLess(cg.arena_bytes[card] - 6 * (16 << 20), 2 << 20)

if __name__ == "__main__":
  unittest.main()
