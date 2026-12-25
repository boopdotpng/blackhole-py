"""Unit tests for tinybh.autogen, tinybh.runtime (grid/SKU detection, ABI, graph, tensor), and tinybh.tools."""
from __future__ import annotations
import os, tempfile, unittest
from unittest.mock import patch
import ml_dtypes
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import tinybh
from tinybh.autogen import cfg, rv32, tensix as tt
from tinybh.dtype import AddrSpace, dtypes
from tinybh.kernel.asm import A0, RInst, RV32Builder, assemble_rv32
from tinybh.runtime import (CommandGraph, Grid, L1Overflow, P100, P100A, P150, P300, Program, TLSFAllocator,
                            tile, worker_x, worker_y)
from tinybh.runtime.abi import FW_WAIT, KERNEL_CTRL, L1_END, PROG_DMA_ONLY
from tinybh.runtime.tensor import ROW_MAJOR, TILED, Tensor
from tinybh.tools import debug, disasm, pmc, viz

class TestAutogen(unittest.TestCase):
  def test_tensix_roundtrip_and_effects(self):
    m = tt.MVMUL(dst=64, addr_mod=2, release=3)
    self.assertEqual(tt.decode(int(m)), m)
    self.assertEqual(m.bank_effects, (0, 3, 3))
    self.assertEqual(m.replace(dst=128, release=1).dst, 128)
    self.assertEqual(m.replace(dst=128, release=1).release, 1)

    u0 = tt.UNPACR(unpacker=0, set_dvalid=1, last=1)
    u1 = tt.UNPACR(unpacker=1, set_dvalid=1, last=1)
    self.assertEqual(u0.bank_effects, (1, 0, 0))
    self.assertEqual(u1.bank_effects, (2, 0, 0))
    self.assertEqual(tt.TRNSPSRCB().bank_effects, (0, 2, 0))
    self.assertEqual(tt.CLEARDVALID(release=2).bank_effects, (0, 2, 2))

    s = tt.SEMPOST(sems=1 << 5)
    self.assertEqual(s.sem_mask, 1 << 5)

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

    self.assertEqual(P150.cp_coord, (16, 10))
    self.assertEqual(P150.dma_coord, (16, 11))
    self.assertEqual(P100A.cp_coord, (14, 10))
    self.assertEqual(P100A.dma_coord, (14, 11))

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
    self.assertEqual(Grid.parse("p150"), P150)
    self.assertEqual(Grid.parse("p100a"), P100A)
    self.assertEqual(Grid.parse("12,7"), Grid(12, 10, 7))
    self.assertEqual(Grid.parse("14x10"), Grid(14, 10, 8))
    self.assertEqual(Grid.parse("118"), P100A)
    self.assertEqual(Grid.parse("120"), P100A)
    self.assertEqual(Grid.parse("138"), P150)
    self.assertEqual(Grid.parse("140"), P150)
    self.assertEqual(P100A.fmt_mask((1 << 118) - 1), "all 118c")
    self.assertEqual(P150.fmt_mask(1 << 0), "core(0,0)")

class TestWeights(unittest.TestCase):
  def test_layouts(self):
    a = np.arange(2*37*19, dtype=np.float32).reshape(2,37,19).swapaxes(-1,-2)
    row, spec = Tensor.pack_numpy(a, layout=ROW_MAJOR)
    self.assertEqual((spec.layout, row.tobytes()), (ROW_MAJOR, a.tobytes()))
    faces, spec = Tensor.pack_numpy(a, tilize=True)
    self.assertEqual((spec.layout, faces.shape), (TILED, (2,2,3,16,16)))
    padded = np.pad(a, ((0,0),(0,13),(0,11)))
    for i,j in np.ndindex(2,3):
      np.testing.assert_array_equal(faces[:,i,j], padded[:,16*i:16*i+16,16*j:16*j+16])
    np.testing.assert_array_equal(spec.unpack(faces), a)
    np.testing.assert_array_equal(Tensor.pack_numpy(faces, layout=TILED)[0], faces)
    with self.assertRaises(ValueError): Tensor.pack_numpy(a, layout=ROW_MAJOR, tilize=True)
    with self.assertRaises(TypeError): Tensor.pack_numpy(a, dtypes.i32)

  def test_safetensors(self):
    a = np.array([[1.0, -2.5], [0.5, 4.25]], np.float32)
    bits, spec = Tensor.pack_numpy(a, dtypes.bf16)
    np.testing.assert_array_equal(bits, [[0x3f80, 0xc020], [0x3f00, 0x4088]])
    self.assertEqual(spec.dtype, dtypes.bf16)
    np.testing.assert_array_equal(Tensor.pack_numpy(bits, dtypes.bf16)[0], bits)
    with tempfile.TemporaryDirectory() as tmp:
      path = tmp + "/model.safetensors"
      save_file({"w":a.astype(ml_dtypes.bfloat16)}, path)
      with patch.object(Tensor, "from_numpy", side_effect=Tensor.pack_numpy):
        row, spec = Tensor.from_safetensors(path, "w", index=1, layout=ROW_MAJOR)
      np.testing.assert_array_equal(row, bits[1])
      self.assertEqual(spec.dtype, dtypes.bf16)
      with safe_open(path, framework="np") as f:
        t, = Tensor.shard_l1(f.get_slice("w"), [P100], lambda r,x,y: (), tilize=True)
      self.assertEqual((t.dtype, t.logical_shape), (dtypes.bf16, a.shape))

  def test_placement(self):
    g = CommandGraph(grid=P100, compile_kernels=False)
    a = np.zeros((2,14,19,37), np.float16)
    t,u,v = g.shard_l1(a, [P100,P150,P150], lambda r,x,y: (r,x) if r < 2 and x%2 else None, tilize=True)
    self.assertIsNone(v)
    self.assertEqual((t.logical_shape, t.core_mask.bit_count(), u.core_mask.bit_count()), ((19,37), 58, 68))
    self.assertEqual(g.launches[1].kernel.groups[-1], ((1,13), tuple(range(130,138))))
    self.assertEqual(g._temps[id(t.storage)].addr, g._temps[id(u.storage)].addr)
    with self.assertRaises(ValueError): g.launch(None, t, u)
    for select in (lambda r,x,y: -1, lambda r,x,y: x, lambda r,x,y: () if y else 0):
      with self.assertRaises(ValueError): g.shard_l1(a, [P150], select)

  def test_lifetimes(self):
    class Reader:
      name, params, outputs = "read", (0,), ()
      def trace(self, spec): return self
      def build(self, spec, l1_limit): return self, Program(bytes(64), self.name, (L1_END,))
    g = CommandGraph(grid=P150, compile_kernels=False)
    src = Tensor.abstract((12,16,16), dtypes.bf16)
    def load(x): return g.shard_l1(src, [P150], lambda r,i,j: i if i == x else None)[0]
    a, b, c = load(0), load(1), load(0)
    reader = g.launch(Reader(), a.view(1,16,16))
    d = load(0)
    self.assertEqual(reader.inputs, g.launches[0].outputs)
    addr = lambda t: g._temps[id(t.storage)].addr
    self.assertEqual(addr(a), addr(b))
    self.assertNotEqual(addr(a), addr(c))
    self.assertEqual(addr(a), addr(d))
    g._plan(outputs=(a,))
    self.assertNotEqual(addr(a), addr(d))
    g.compile_kernels = True
    g.launch(Reader(), d)
    with self.assertRaises(L1Overflow): g._plan()

  @unittest.skipUnless(os.getenv("TT_TEST_DEVICE") == "2", "requires two Blackhole cards")
  def test_two_cards(self):
    a = np.arange(2*12*19*37, dtype=np.float32).reshape(2,12,19,37)
    cards = [tinybh.get_card(i) for i in range(2)]
    g = CommandGraph()
    with tempfile.TemporaryDirectory() as tmp, tinybh.l1_scope():
      save_file({"w":a}, tmp+"/w.safetensors")
      with safe_open(tmp+"/w.safetensors", framework="np") as f:
        parts = g.shard_l1(f.get_slice("w"), cards, lambda r,x,y: (r,x) if x < 12 else None, tilize=True)
      # More transfers than the four slots in the shared PCIe ring.
      copies = []
      for i in range(6):
        src = Tensor.from_numpy(a[0,i], device=cards[0], layout=ROW_MAJOR)
        dst = Tensor.empty(src.arg_spec(), device=cards[1])
        g.copy(dst.mem, src.mem, via="pcie")
        copies.append(dst)
      cg = g.compile(outputs=parts)
      for _ in range(2):
        cg.run(wait=True)
        for r,t in enumerate(parts):
          for cid in range(len(cards[r].workers)):
            if t.core_mask >> cid & 1: np.testing.assert_array_equal(t.numpy(worker=cid), a[r,cid//10])
        for i,t in enumerate(copies): np.testing.assert_array_equal(t.numpy(), a[0,i])

  @unittest.skipUnless(os.getenv("TT_TEST_DEVICE") in ("1","2"), "requires a Blackhole card")
  def test_upload_replay(self):
    a = np.arange(2*19*37, dtype=np.float32).reshape(2,19,37)
    @tinybh.jit
    def step():
      w = Tensor.from_numpy(a, tilize=True)
      return Tensor.shard_l1(w, [0], lambda r,x,y: x if x < 2 else None)
    with tinybh.l1_scope():
      t, = step()
      expected = a.copy()
      a.fill(0)
      step()
      self.assertEqual(step.graph.launches[0].outputs, step.graph.launches[1].inputs)
      for i in range(2): np.testing.assert_array_equal(t.numpy(worker=10*i), expected[i])
      with self.assertRaises(ValueError): t.numpy(worker=20)

  @unittest.skipUnless(os.getenv("TT_TEST_DEVICE") in ("1","2"), "requires a Blackhole card")
  def test_replay(self):
    class CopyWord:
      name, params, outputs = "copy_word", (0,1), ()
      def written_param_slots(self): return (1,)
      def build(self, *specs, l1_limit):
        b = RV32Builder()
        src, dst = b.ld(A0,0), b.ld(A0,8)
        b.st(dst, b.ld(src,0), 0)
        b.emit(RInst("fence"))
        entry, ret = assemble_rv32(b.insts)[0], assemble_rv32([])[0]
        return self, Program.pack((entry, ret, ret, ret, ret), active=1, flags=PROG_DMA_ONLY, name=self.name)
    card, g = tinybh.get_card(), CommandGraph()
    with tinybh.l1_scope():
      out = [Tensor.l1((1,16), tinybh.i32, card, cores=1) for _ in range(2)]
      for i in range(2):
        src, = g.shard_l1(np.full((1,16), 12345+i, np.int32), [card], lambda r,x,y: () if x==y==0 else None)
        g.launch(CopyWord(), src, out[i])
      cg = g.compile()
      self.assertEqual(len({t.addr for t in g._temps.values()}), 1)
      for _ in range(10):
        cg.run(wait=True)
        for i in range(2): self.assertEqual(out[i].numpy(worker=0)[0,0], 12345+i)
      Tensor.l1((1,16), tinybh.i32, card, cores=1)
      with self.assertRaises(L1Overflow): cg.run(wait=True)

class TestRuntimeAndTools(unittest.TestCase):
  def test_tlsf_and_tensor_abstract(self):
    heap = TLSFAllocator(4096, base=0x1000, block_size=64)
    a = heap.alloc(128)
    b = heap.alloc(256)
    heap.free(a); heap.free(b)
    self.assertEqual(len(heap.blocks), 1)

    t = Tensor.abstract((4, 16, 16), dtypes.bf16)
    self.assertTrue(t.is_abstract)
    self.assertEqual(t.nbytes, 4 * 256 * 2)
    v = t.view(2, 2, 16, 16)
    self.assertEqual(v.shape, (2, 2, 16, 16))

  def test_image_assemble_and_disasm(self):
    codes = []
    for role in range(5):
      b = RV32Builder()
      if role == 0:
        b.call(FW_WAIT, b.li(KERNEL_CTRL), b.li(1))
      elif role == 3:
        b.words(tt.inline(int(tt.MVMUL(dst=0, addr_mod=2, release=3))))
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
      def read32(self, core, addr):
        return {0x34: 1, 0x3c: 1, 0xa0: 1}.get(addr, 0)
    report = debug.collect_hang_report(MockIface())
    self.assertIn("1 idle, 0 stuck", report)
    self.assertEqual(viz.render_graph([]), "No graph temporaries recorded")

  def test_jit_auto_param_patching(self):
    import struct
    from tinybh.runtime.card import Mem
    from tinybh.runtime.graph import _capture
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
    card = FakeCard()
    traces = 0
    class DummyKernel:
      name, params, outputs = "dummy", (0, 1), ()
      def build(self, *specs, l1_limit): return self, Program(bytes(64), self.name)
    @tinybh.jit(dynamic=("pos",))
    def step(x, pos):
      nonlocal traces
      traces += 1
      _capture.get().launch(DummyKernel(), x, pos)
      return x
    t1 = Tensor(Mem(card, 0x100000, 512, "dram"), (1, 16, 16), dtypes.bf16)
    t2 = Tensor(Mem(card, 0x200000, 512, "dram"), (1, 16, 16), dtypes.bf16)
    r1 = step(t1, 10)
    self.assertIs(r1, t1)
    stream = step.compiled.streams[card, "compute"]
    # PKT_WAIT (64B) then PKT_EXEC (header 32B + inline kernargs: u64 addr @ +96, i32 pos @ +104)
    self.assertEqual(struct.unpack_from("<Qi", stream.mv, 96), (0x100000, 10))
    r2 = step(t2, 42)
    self.assertIs(r2, t2)
    self.assertEqual(traces, 1)
    self.assertEqual(len(step.cache), 1)
    self.assertEqual(struct.unpack_from("<Qi", stream.mv, 96), (0x200000, 42))
    t2.mem._freed = True
    step(t1, 7)
    self.assertEqual(struct.unpack_from("<Qi", stream.mv, 96), (0x100000, 7))
    with self.assertRaises(ValueError): step(t2, 9)

if __name__ == "__main__":
  unittest.main()
