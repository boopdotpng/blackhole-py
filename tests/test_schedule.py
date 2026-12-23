"""Offline contract tests. Use check_dst.py for the corresponding silicon checks."""
from dataclasses import replace
import unittest
from tinybh import (PACK, CommandGraph, Gather, Row, RowMajor, Send, Tensor, Tile, all_cores, bf16, coord, copy, core,
                    f32, full, gmpool, i32, kernel, load, loop, mm, on, output, pack, reg, sfpmacro, src_a, src_b, sram)
from tinybh.hw import tensix as tt
from tinybh.hw.disasm import disassemble
from tinybh.hw.program import DATA_BASE, L1_END, L1Overflow
from tinybh.kernel import CompileError, TileEmitter, verify_order, write_port_edges
from tinybh.kernel.ir import SRCA, BOTH, effect

X = Tile[f32,1]

def assembly(k, *args, **kw):
  return '\n'.join(tab['src'] for tab in disassemble(k.compile(*args, **kw).image))

class Schedule(unittest.TestCase):
  def test_worker_code(self):
    @kernel(cores=2)
    def stage(x:Tile[f32,8,1]):
      with on(core.id == 0):
        for i in loop(8): pack(reg(load(x[i])))
    x = Tile[f32,8,1]
    full = stage.compile(x)
    # Code occupies static 2x32 KiB slots below DATA_BASE, so per-worker scratch only checks its own limit.
    tight = stage.compile(x, l1_limit=(L1_END, DATA_BASE))
    self.assertEqual(tight.scratch[1], DATA_BASE)
    self.assertEqual(tight.scratch[0], full.scratch[0])
    with self.assertRaises(L1Overflow): stage.compile(x, l1_limit=(DATA_BASE + 64, L1_END))

  def test_code_warnings(self):
    @kernel(cores=1)
    def unrolled(x:X):
      b = sram(x.spec)
      for _ in range(12): b[...] = x
    e = TileEmitter(unrolled.trace(X))
    e.compile()
    self.assertTrue(any('12+ times' in w for w in e.warnings))

    @kernel(cores=1)
    def oversized(x:X):
      b = load(x)
      sfpmacro(reg(b), [tt.SFPLOAD(), *(tt.SFPLOADI(lreg=1, imm=i) for i in range(8260)), tt.SFPSTORE()])
    with self.assertRaisesRegex(L1Overflow, '32 KiB'): oversized.compile(X)

  def test_gemm_tails(self):
    from examples.train_llama3 import gemm_4x4
    a = Tile[bf16,128,128,4]
    c = Tile[f32,128,4,128,4]
    ir = gemm_4x4.trace(a, a, c, mb=128, nb=128, kt=128, rm=4, rn=4, slab=16,
                        add_out=False, tilized_out=False, phases=3)
    e = TileEmitter(ir)
    slabs = [p.at for p in e.bufs.values() if p.l1 and not p.is_param and p.buf.dtype is c.dtype]
    self.assertEqual(len(slabs), 4)
    self.assertEqual(len(set(slabs)), 1)

  def test_versions_and_releases(self):
    @kernel(cores=1)
    def reuse(x:Tile[bf16,2,1]):
      y, d = output(X), full(X,0.)
      for i in loop(x.tiles[0]):
        tile = load(x[i], stages=3)
        d += mm(tile, tile)
        d += mm(tile, tile)
      y[...] = d
      return y
    k, _ = reuse.build()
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
    def bad(x:X, *, mode):
      tile, d = load(x), full(X,0.)
      if mode == 'stale':
        old = d + 1
        d += mm(tile, tile)
        pack(old)
      if mode == 'carry':
        old = d + 1
        for _ in loop(2):
          pack(old)
          d += mm(tile, tile)
      if mode == 'local':
        for _ in loop(2): t = reg(tile)
        pack(t)
      if mode == 'mask':
        with on(core.id == 0): pack(d)
      if mode == 'bank':
        b = src_b(tile)
        src_b(tile)
        reg(b)
      if mode == 'bool': copy(x, tile, where=True)
    for m in ('stale', 'carry', 'local', 'mask', 'bank', 'bool'):
      with self.subTest(m), self.assertRaisesRegex((ValueError, TypeError), 'stale|block-local|predicate'):
        bad.compile(X, mode=m)

  def test_instructions(self):
    @kernel(cores=1)
    def ops(x:X):
      v = load(x)
      pack(reg(src_b(v)))
      b = src_b(v).T
      p = gmpool(src_a(b), b)
      pack(p.stoch_round(bf16))
      pack(mm(v[:, :4], v))
      pack(mm(v[:, :1], v, bcast=True))
      b = src_b(v)
      for _ in loop(2): pack(reg(b))
    asm = assembly(ops, X)
    for word in ('MOVB2D', 'MOVB2A', 'TRNSPSRCB', 'GMPOOL', 'GAPOOL', 'SFP_STOCH_RND', 'single_row=1', 'CLEARDVALID'):
      self.assertIn(word, asm)
    self.assertNotIn('MOVA2D', asm)
    pool = next(b.op for b in ops.trace(X).body if getattr(b.op, 'pool', False))
    self.assertEqual(effect(pool).rows, 4)

  def test_pack_mask(self):
    @kernel(cores=1)
    def edge(x:X, *, r, c=16): pack(reg(load(x)), mask=(r, c))
    self.assertNotEqual(edge.compile(X, r=1).image, edge.compile(X, r=16).image)
    for r,c in [(0,16),(17,1),(2,-1),(16,17)]:
      with self.assertRaisesRegex(ValueError, 'mask'): edge.compile(X, r=r, c=c)

  def test_memory(self):
    @kernel(cores=2)
    def bad(x:X, *, mode):
      s, y = sram(X), output(Tile[f32,2,1])
      if mode == 'view': x.reshape(Tile[f32,2,1])
      if mode == 'layout': sram(RowMajor[f32,1,16,16])[...] = x
      if mode == 'extent': sram(Tile[f32,2,1])[...] = x
      if mode == 'bounds': y[core.id+1] = load(x)
      if mode == 'partial':
        with on(core.id == 0): s[...] = x
      elif mode == 'zero':
        for _ in loop(3,1): s[...] = x
      else: s[...] = x
      if mode != 'missing': y[0 if mode == 'overlap' else core.id] = s
      return y
    for mode, pattern in [('view','element count'), ('layout','layout'), ('extent','size mismatch'), ('bounds','bounds'),
                          ('partial','uninitialized'), ('zero','uninitialized'), ('missing','incomplete'), ('overlap','overlap')]:
      with self.subTest(mode), self.assertRaisesRegex((IndexError, ValueError, CompileError), pattern):
        bad.compile(X, mode=mode)

  def test_indirection(self):
    @kernel(cores=1)
    def lookup(x:Tile[f32,7,1], i:Row[i32]): pack(reg(load(x[load(i)[0,0]])))
    x = Tile[f32,7,1]
    lookup.compile(x, replace(Row[i32], value_range=(0,7)))
    with self.assertRaisesRegex(CompileError, 'bounds'): lookup.compile(x, Row[i32])

  def test_collectives(self):
    @kernel(cores=2)
    def exchange(x:X, *, mode):
      a, b = load(x), sram(Tile[f32,2,1])
      if mode == 'send': copy(a, b[0], route=Send(coord(0,1), coord(0,0)))
      elif mode == 'group':
        for _ in loop(core.id+1): load(x, route=all_cores())
      else: copy(a, b[0 if mode == 'overlap' else core.id], route=Gather(coord(0,0)))
    count, = TileEmitter(exchange.trace(X, mode='ok')).arrivals.values()
    self.assertEqual([count.eval(dict(core_id=c)) for c in range(2)], [2,0])
    for m, pat in [('send','unmatched'), ('group','group|leader'), ('overlap','overlap')]:
      with self.subTest(m), self.assertRaisesRegex(CompileError, pat): exchange.compile(X, mode=m)

  def test_dst(self):
    @kernel(cores=1)
    def bad(*, mode):
      a = full(X,1.,at=0)
      if mode == 'overlap':
        pack(full(Tile[bf16,1],2.,at=2))
        pack(a)
      if mode == 'read': pack(a.read(bf16)[:1])
      if mode == 'escape': sfpmacro(a, [tt.SFPLOAD(addr=16), tt.SFPSTORE()])
      if mode == 'control': sfpmacro(a, [tt.SEMGET(sems=1), tt.SFPSTORE()])
    for m, pat in [('overlap','overlap'), ('escape','escapes'), ('control','SFPU'), ('read','escapes')]:
      with self.subTest(m), self.assertRaisesRegex(CompileError, pat): bad.compile(mode=m)

  def test_sfpu_backedge(self):
    @kernel(cores=1)
    def shared():
      for _ in loop(2):
        a = full(X,1.)
        with on(PACK): b = full(X,2.)
        pack(a)
        pack(b)
    k = TileEmitter(shared.trace())
    es = write_port_edges(k.root, [], k.bufs)
    verify_order(k.root, k.bufs, es)
    with self.assertRaisesRegex(CompileError, 'race'): verify_order(k.root, k.bufs, [e for e in es if not e.lag])

  def test_launch_alias(self):
    @kernel(cores=1)
    def update(x:X): x[...] = full(X,1.)
    g, t = CommandGraph(), Tensor.abstract(X.shape)
    a, b = g.launch(update, t), g.launch(update, t.view(*X.shape))
    self.assertEqual(a.outputs, b.inputs)
    self.assertEqual(b.outputs[0].version, 2)

if __name__ == '__main__': unittest.main()
