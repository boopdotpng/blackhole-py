"""Offline contract tests. Use check_dst.py for the corresponding silicon checks."""
from dataclasses import replace
import unittest
from tinybh import (A, B, D, BF16, I32, PACK, ROW_MAJOR, ArgSpec, CommandGraph, Gather, Send, Tensor,
                    all_cores, coord, copy, core, empty, gmpool, kernel, l1, loop, mm, on, output, pack, sfpmacro)
from tinybh.hw import tensix as tt
from tinybh.hw.disasm import disassemble
from tinybh.hw.program import DATA_BASE, L1_END, L1Overflow
from tinybh.kernel import CompileError, TileEmitter, verify_sfpu_overlap, write_port_edges
from tinybh.kernel.ir import SRCA, BOTH, effect

FACE, ROW = (1, 16, 16), (1, 1, 16)
X = ArgSpec(FACE)

def assembly(k, *args, **kw):
  return '\n'.join(tab['src'] for tab in disassemble(k.compile(*args, **kw).image))

class Schedule(unittest.TestCase):
  def test_worker_code(self):
    @kernel(cores=2)
    def stage(x):
      with on(core.id.eq(0)):
        for i in loop(8): pack(D(copy(x[i])))
    x = ArgSpec((8, *FACE))
    full = stage.compile(x)
    # Worker 1 pins data above its floor. Both workers need code at the same address.
    tight = stage.compile(x, l1_limit=(L1_END, full.l1_end))
    self.assertEqual(tight.scratch[1], DATA_BASE)
    self.assertLessEqual(max(tight.scratch) + tight.span, full.l1_end)
    with self.assertRaises(L1Overflow): stage.compile(x, l1_limit=(L1_END, DATA_BASE + full.span))

  def test_code_warnings(self):
    @kernel(cores=1)
    def unrolled(x):
      b = l1(x.shape)
      for _ in range(12): copy(x, b)
      sfpmacro(D(b), [tt.SFPLOAD(), *(tt.SFPLOADI(lreg=1, imm=i) for i in range(8260)), tt.SFPSTORE()])
    e = TileEmitter(unrolled.trace(X))
    e.compile()
    self.assertTrue(any('12+ times' in w for w in e.warnings))
    self.assertTrue(any('exceeds 32 KiB' in w and 'TRISC1' in w for w in e.warnings))

  def test_gemm_tails(self):
    from examples.train_llama3 import gemm_4x4
    a = ArgSpec((128, 128, 4, 16, 16), BF16)
    c = ArgSpec((128, 4, 128, 4, 16, 16))
    ir = gemm_4x4.trace(a, a, c, mb=128, nb=128, kt=128, rm=4, rn=4, slab=16,
                        add_out=False, tilized_out=False, phases=3)
    e = TileEmitter(ir)
    slabs = [p.at for p in e.bufs.values() if p.l1 and not p.is_param and p.buf.dtype is c.dtype]
    self.assertEqual(len(slabs), 4)
    self.assertEqual(len(set(slabs)), 1)

  def test_versions_and_releases(self):
    @kernel(cores=1)
    def reuse(x):
      y, d = output(FACE), empty(FACE)
      for i in loop(x.shape[0]):
        tile = copy(x[i], d=3)
        b = B(tile)
        d = mm(d, A(tile), b)
        d = mm(d, A(tile), b)
      copy(pack(d), y)
      return y
    k, _ = reuse.build(ArgSpec((2,*FACE), BF16))
    _, region, packed, store = k.body
    stage, b, _, first, _, second = region.body
    self.assertEqual((first.op.release, second.op.release), (SRCA, BOTH))
    self.assertIn(b.outputs[0], first.inputs)
    self.assertIn(b.outputs[0], second.inputs)
    self.assertIn(stage.outputs[0], b.inputs)
    self.assertIn(first.outputs[0], second.inputs)
    self.assertIn(second.outputs[0], region.yields)
    self.assertTrue(set(region.outputs).intersection(packed.inputs))
    self.assertIn(packed.outputs[0], store.inputs)
    with self.assertRaisesRegex(ValueError, 'stale'):
      replace(k, body=(*k.body[:-1], replace(store, inputs=()))).schedule()

  def test_scope(self):
    @kernel(cores=2)
    def bad(x, *, mode):
      tile, d = copy(x), empty(FACE)
      if mode == 'stale':
        old = d
        d = mm(d, A(tile), B(tile))
        pack(old)
      if mode == 'carry':
        for _ in loop(2): mm(d, A(tile), B(tile))
      if mode == 'local':
        for _ in loop(2): t = D(tile)
        pack(t)
      if mode == 'mask':
        with on(core.id.eq(0)): pack(d)
      if mode == 'bank':
        b = B(tile)
        B(tile)
        D(b)
      if mode == 'bool': copy(x, where=True)
    for m in ('stale', 'carry', 'local', 'mask', 'bank', 'bool'):
      with self.subTest(m), self.assertRaisesRegex((ValueError, TypeError), 'stale|block-local|predicate'):
        bad.compile(X, mode=m)

  def test_instructions(self):
    @kernel(cores=1)
    def ops(x):
      v = copy(x)
      pack(D(B(v)))
      b = B(v).T()
      p = gmpool(empty(ROW), A(b), b)
      pack(D(p.stoch_round(BF16)))
      pack(mm(empty((1, 4, 16)), A(v), B(v[:, :4])))
      pack(mm(empty(ROW), A(v), B(v[:, :1]), bcast=True))
      b = B(v)
      for _ in loop(2): pack(D(b))
    asm = assembly(ops, X)
    for word in ('MOVB2D', 'MOVB2A', 'TRNSPSRCB', 'GMPOOL', 'GAPOOL', 'SFP_STOCH_RND', 'single_row=1', 'CLEARDVALID'):
      self.assertIn(word, asm)
    self.assertNotIn('MOVA2D', asm)
    pool = next(b.op for b in ops.trace(X).body if getattr(b.op, 'pool', False))
    self.assertEqual(effect(pool).rows, 4)

  def test_pack_mask(self):
    @kernel(cores=1)
    def edge(x, *, r, c=16): pack(D(copy(x)), mask=(r, c))
    self.assertNotEqual(edge.compile(X, r=1).image, edge.compile(X, r=16).image)
    for r,c in [(0,16),(17,1),(2,-1),(16,17)]:
      with self.assertRaisesRegex(ValueError, 'mask'): edge.compile(X, r=r, c=c)

  def test_memory(self):
    @kernel(cores=2)
    def bad(x, *, mode):
      s, y = l1(FACE), output((2,*FACE))
      if mode == 'view': x.reshape(2,*FACE)
      if mode == 'layout': copy(x, l1(FACE, layout=ROW_MAJOR))
      if mode == 'extent': copy(x, l1((2,*FACE)))
      if mode == 'bounds': copy(copy(x), y[core.id+1])
      if mode == 'partial':
        with on(core.id.eq(0)): copy(x, s)
      elif mode == 'zero':
        for _ in loop(3,1): copy(x, s)
      else: copy(x,s)
      if mode != 'missing': copy(s, y[0 if mode == 'overlap' else core.id])
      return y
    for mode, pattern in [('view','element count'), ('layout','layout'), ('extent','size mismatch'), ('bounds','bounds'),
                          ('partial','uninitialized'), ('zero','uninitialized'), ('missing','incomplete'), ('overlap','overlap')]:
      with self.subTest(mode), self.assertRaisesRegex((IndexError, ValueError, CompileError), pattern):
        bad.compile(X, mode=mode)

  def test_indirection(self):
    @kernel(cores=1)
    def lookup(x, i): pack(D(copy(x[copy(i)[0]])))
    x = ArgSpec((7,*FACE))
    lookup.compile(x, ArgSpec((16,), I32, value_range=(0,7)))
    with self.assertRaisesRegex(CompileError, 'bounds'): lookup.compile(x, ArgSpec((16,), I32))

  def test_collectives(self):
    @kernel(cores=2)
    def exchange(x, *, mode):
      a, b = copy(x), l1((2,*FACE))
      if mode == 'send': copy(a, b[0], Send(coord(0,1), coord(0,0)))
      elif mode == 'group':
        for _ in loop(core.id+1): copy(x, route=all_cores())
      else: copy(a, b[0 if mode == 'overlap' else core.id], Gather(coord(0,0)))
    count, = TileEmitter(exchange.trace(X, mode='ok')).arrivals.values()
    self.assertEqual([count.eval(dict(core_id=c)) for c in range(2)], [2,0])
    for m, pat in [('send','unmatched'), ('group','group|leader'), ('overlap','overlap')]:
      with self.subTest(m), self.assertRaisesRegex(CompileError, pat): exchange.compile(X, mode=m)

  def test_dst(self):
    @kernel(cores=1)
    def bad(*, mode):
      if mode == 'zero': D(empty(FACE)+1.)
      a = D(1., FACE, at=0)
      if mode == 'overlap':
        D(2., FACE, BF16, at=2)
        pack(a)
      if mode == 'read': pack(a.read(BF16)[:1])
      if mode == 'escape': sfpmacro(a, [tt.SFPLOAD(addr=16), tt.SFPSTORE()])
      if mode == 'control': sfpmacro(a, [tt.SEMGET(sems=1), tt.SFPSTORE()])
    for m, pat in [('zero','ZEROACC'), ('overlap','overlap'), ('escape','escapes'), ('control','SFPU'), ('read','escapes')]:
      with self.subTest(m), self.assertRaisesRegex(CompileError, pat): bad.compile(mode=m)

  def test_sfpu_backedge(self):
    @kernel(cores=1)
    def shared():
      for _ in loop(2):
        D(1., FACE)
        with on(PACK): D(2., FACE)
    root = TileEmitter(shared.trace()).root
    es = write_port_edges(root, [])
    verify_sfpu_overlap(root, es)
    with self.assertRaisesRegex(CompileError, 'unordered'): verify_sfpu_overlap(root, [e for e in es if not e.lag])

  def test_launch_alias(self):
    @kernel(cores=1)
    def update(x): copy(pack(D(1., FACE)), x)
    g, t = CommandGraph(), Tensor.abstract(FACE)
    a, b = g.launch(update, t), g.launch(update, t.view(*FACE))
    self.assertEqual(a.outputs, b.inputs)
    self.assertEqual(b.outputs[0].version, 2)

if __name__ == '__main__': unittest.main()
