"""Kernels written in TT UOps: what the compiler makes of them, and that the card computes the right thing."""
import unittest
import numpy as np
from tinybh import Device, Tensor, dtypes, grid
from tinybh.compiler import rv32
from tinybh.compiler import MATH, PACK, UNPACK, lower, tensix as B
from tinybh.hw import tensix as tt
from tinybh.ir.ops import Ops, UOp
from examples.gemv import gemv

def bf16(a:np.ndarray) -> np.ndarray: return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
def f32(a:np.ndarray) -> np.ndarray: return (a.astype(np.uint32) << 16).view(np.float32)
card = unittest.skipUnless(Device.DEFAULT.startswith("TT"), "needs the card")

def sink(cores, blocks, k, **kw) -> UOp:
  return gemv(cores, blocks, k, **kw)(UOp.param(0, dtypes.float32, cores*blocks*64), UOp.param(1, dtypes.uint16, cores*blocks*k*1024),
                                      UOp.param(2, dtypes.uint16, k*16))
def lowered(s:UOp) -> lower.Lower: return lower.Lower(s, tuple(u for u in s.toposort() if u.op is Ops.PARAM))
def machine(k:lower.Lower, t:int) -> list[UOp]:
  out:list = []
  B.lower_trisc(k.risc(t), t, 0, lambda what, stream: out.extend(stream) if what == "machine" else None)
  return out
def count(stream:list[UOp], op:tt.TensixOp) -> int: return sum(isinstance(c:=B.code(u), tt.Tensix) and c.op is op for u in stream)

def run(cores, blocks, k, launches=1, **kw) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(0)
  W, x = bf16(rng.standard_normal((cores*blocks, k, 4, 16, 16), dtype=np.float32)), bf16(rng.standard_normal((k, 16), dtype=np.float32))
  ref = np.einsum("bknij,ki->bnj", f32(W), f32(x), optimize=True).reshape(-1)
  if kw.get("act", "pack"): ref = np.maximum(ref, 0)
  if (cols:=kw.get("cols", 16)) < 16: ref = np.where(np.arange(ref.size) % 16 < cols, ref, kw.get("fill", 0.0)).astype(np.float32)
  tw, tx, fxn = Tensor(W.reshape(-1)).realize(), Tensor(x.reshape(-1)).realize(), gemv(cores, blocks, k, **kw)
  for _ in range(launches): y = Tensor.custom_kernel(Tensor.empty(ref.size, dtype=dtypes.float32), tw, tx, fxn=fxn)[0].realize()
  return y.numpy(), ref

class TestLower(unittest.TestCase):
  def test_small(self):
    # the graph has a node per tile op, not per element, whatever the size
    self.assertLess(len(sink(138, 16, 1024).toposort()), 150)
    self.assertLess(len(lower.compile_kernel(sink(138, 16, 1024))), 2048)
  def test_edges(self):
    # x in, w and y and Dst both ways
    self.assertEqual(len(lowered(sink(4, 5, 64)).es), 7)
  def test_one_mop(self):
    k = lowered(sink(4, 5, 64))
    for t in (UNPACK, MATH): self.assertEqual(count(machine(k, t), tt.TensixOp.MOP), 1)
  def test_config_leaves_the_loop(self):
    # one config, before the first loop: after it only what a tile needs
    k = lowered(sink(4, 5, 64))
    for t in (UNPACK, MATH, PACK):
      depth, inner = 0, []
      for u in machine(k, t):
        depth += (u.op is Ops.RANGE) - (u.op in (Ops.END, Ops.BACKEDGE))
        if depth and isinstance(c:=B.code(u), tt.Tensix) and c.writes_shared_cfg: inner.append(c)
      self.assertEqual(inner, [])
  def test_replay_words_dont_fuse(self):
    code = B.encode([UOp.ins(B.Record(0, (tt.MVMUL(),)*5), (), dtypes.void)])[0].body.arg.code.words
    for a,b in zip(code, code[1:]): self.assertTrue(rv32._i(0x13, 0) in (a, b))
  def test_same_program_twice(self):
    self.assertEqual(lower.compile_kernel(sink(4, 5, 64, act="sfpu")), lower.compile_kernel(sink(4, 5, 64, act="sfpu")))
  def test_overflow(self):
    with self.assertRaisesRegex(lower.L1Overflow, "buffers fit at once"): lowered(sink(1, 8, 256, reps=1))

@card
class TestGemv(unittest.TestCase):
  def check(self, *a, **kw):
    got, ref = run(*a, **kw)
    fin = np.isfinite(ref)
    np.testing.assert_array_equal(got[~fin], ref[~fin])
    np.testing.assert_allclose(got[fin], ref[fin], atol=1e-3*np.abs(ref[fin]).max())
  def test_streamed(self): self.check(2, 3, 32)
  def test_resident(self): self.check(2, 2, 32, reps=3)
  def test_sfpu_math(self): self.check(2, 3, 32, act="sfpu", sfpu_thread=MATH)
  def test_sfpu_pack(self): self.check(2, 3, 32, act="sfpu", sfpu_thread=PACK)
  def test_pack_fill(self):
    self.check(2, 3, 32, cols=7)
    self.check(2, 3, 32, act=None, cols=3, fill=float("-inf"))
  def test_relaunch(self):
    # a corrupted replay load hangs a later launch, a DMA post held back a long one
    self.check(grid().workers, 2, 64, launches=25, reps=300)
    self.check(grid().workers, 3, 32, launches=25)

if __name__ == "__main__": unittest.main()
