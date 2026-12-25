"""Offline contract tests. Use check_dst.py for the corresponding silicon checks."""
from dataclasses import replace
import unittest
from tinybh import (PACK, CommandGraph, Mut, Row, RowMajor, Tensor, Tile, all_cores, bf16, coord, core, dram,
                    dst, f32, fpu, i32, kernel, l1, loop, noc, on, pack, scalar, sfpu, unpack)
from tinybh.hw import tensix as tt
from tinybh.hw.disasm import disassemble
from tinybh.hw.program import DATA_BASE, L1_END, L1Overflow
from tinybh.kernel import CompileError, emit_program, lower_kernel, verify_order, handoffs
from tinybh.kernel.ir import SRCA, BOTH, effect

X = Tile[f32,1]

def assembly(k, *args, **kw):
  return '\n'.join(tab['src'] for tab in disassemble(k.compile(*args, **kw).image))

class Schedule(unittest.TestCase):
  def test_worker_code(self):
    @kernel(cores=2)
    def stage(x:Tile[f32,8,1]):
      with on(core.id == 0):
        for i in loop(8): pack(unpack.dst(noc.read(x[i])))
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
      b = l1.alloc(x.spec)
      for _ in range(12): noc.read(x,to=b)
    e = lower_kernel(unrolled.trace(X))
    emit_program(e)
    self.assertTrue(any('12+ times' in w for w in e.warnings))

    @kernel(cores=1)
    def sliced(x:Tile[f32,12]):
      v = unpack.dst(noc.read(x))
      for i in range(12): pack(v[i])
    p = lower_kernel(sliced.trace())
    emit_program(p)
    self.assertFalse(any("Use loop(" in w for w in p.warnings))

    @kernel(cores=1)
    def oversized(x:X):
      b = noc.read(x)
      sfpu.macro(unpack.dst(b), [tt.SFPLOAD(), *(tt.SFPLOADI(lreg=1, imm=i) for i in range(8260)), tt.SFPSTORE()])
    with self.assertRaisesRegex(L1Overflow, "32 KiB") as failure: oversized.compile(X)
    for risc in ("BRISC","NCRISC","TRISC0","TRISC1","TRISC2"):
      self.assertRegex(str(failure.exception),rf"\b{risc} [0-9]+ B")

  def test_gemm_tails(self):
    from examples.train_llama3 import gemm_4x4
    a = Tile[bf16,128,128,4]
    c = Tile[f32,128,4,128,4]
    ir = gemm_4x4.trace(a, a, c, mb=128, nb=128, kt=128, rm=4, rn=4, slab=16,
                        add_out=False, tilized_out=False, phases=3)
    e = lower_kernel(ir)
    slabs = [p.at for p in e.bufs.values() if p.l1 and not p.is_param and p.buf.dtype is c.dtype]
    self.assertEqual(len(slabs), 4)
    self.assertEqual(len(set(slabs)), 1)

  def test_provenance_and_releases(self):
    @kernel(cores=1)
    def reuse(x:Tile[bf16,2,1]):
      y, d = dram.alloc(X), dst.alloc(X,0.)
      for i in loop(x.tiles[0]):
        tile = noc.read(x[i], stages=3)
        b = unpack.b(tile)
        fpu.mvmul(d, b, unpack.a(tile))
        fpu.mvmul(d, b, unpack.a(tile))
      noc.write(pack(d),to=y)
      return y
    prog = lower_kernel(reuse.trace())
    _, region, packed, store = prog.lowered.body
    stage, b, _, first, _, second = region.body
    self.assertEqual((first.release, second.release), (SRCA, BOTH))
    prov = prog.provenance
    self.assertIn(prov.writes[b][0], prov.reads[first])
    self.assertIn(prov.writes[b][0], prov.reads[second])
    self.assertIn(prov.writes[stage][0], prov.reads[b])
    self.assertIn(prov.writes[first][0], prov.reads[second])
    self.assertIn(prov.writes[packed][0], prov.reads[store])

  def test_scope(self):
    @kernel(cores=2)
    def bad(x:X, *, mode):
      tile, d = noc.read(x), dst.alloc(X,0.)
      if mode == 'stale':
        old = d + 1
        fpu.mvmul(d, unpack.b(tile), unpack.a(tile))
        pack(old)
      if mode == 'carry':
        old = d + 1
        for _ in loop(2):
          pack(old)
          fpu.mvmul(d, unpack.b(tile), unpack.a(tile))
      if mode == 'local':
        for _ in loop(2): t = unpack.dst(tile)
        pack(t)
      if mode == 'mask':
        with on(core.id == 0): pack(d)
      if mode == 'bank':
        b = unpack.b(tile)
        unpack.b(tile)
        unpack.dst(b)
      if mode == 'bool': noc.read(x, to=tile, where=True)
    for m in ('stale', 'carry', 'mask'): bad.compile(X, mode=m)
    for m in ('local', 'bank', 'bool'):
      with self.subTest(m), self.assertRaisesRegex((ValueError, TypeError), 'stale|block-local|predicate'):
        bad.compile(X, mode=m)

  def test_instructions(self):
    @kernel(cores=1)
    def ops(x:X):
      v = noc.read(x)
      pack(unpack.dst(unpack.b(v)))
      b = unpack.b(v).T
      p = dst.alloc(Row[f32], -float("inf"))
      fpu.gmpool(p, unpack.a(b), b)
      pack(p.stoch_round(bf16))
      d = dst.alloc(Tile[f32](rows=4))
      fpu.mvmul(d, unpack.b(v.row[:4]), unpack.a(v))
      pack(d)
      d = dst.alloc(Row[f32])
      fpu.mvmul(d, unpack.b(v.row[0]), unpack.a(v), bcast=True)
      pack(d)
      b = unpack.b(v)
      for _ in loop(2): pack(unpack.dst(b))
    asm = assembly(ops, X)
    for word in ('MOVB2D', 'MOVB2A', 'TRNSPSRCB', 'GMPOOL', 'GAPOOL', 'SFP_STOCH_RND', 'single_row=1', 'CLEARDVALID'):
      self.assertIn(word, asm)
    self.assertNotIn('MOVA2D', asm)
    pool = next(op for op in ops.trace(X).body if getattr(op, 'pool', False))
    self.assertEqual(effect(pool).rows, 4)

  def test_pack_mask(self):
    @kernel(cores=1)
    def edge(x:X, *, r, c=16): pack(unpack.dst(noc.read(x)), mask=(r, c))
    self.assertNotEqual(edge.compile(X, r=1).image, edge.compile(X, r=16).image)
    for r,c in [(0,16),(17,1),(2,-1),(16,17)]:
      with self.assertRaisesRegex(ValueError, 'mask'): edge.compile(X, r=r, c=c)

  def test_memory(self):
    @kernel(cores=2)
    def bad(x:X, *, mode):
      s, y = l1.alloc(X), dram.alloc(Tile[f32,2,1])
      if mode == 'view': x.chunk(2)
      if mode == 'layout': noc.read(x,to=l1.alloc(RowMajor[f32,16,16]))
      if mode == 'extent': noc.read(x,to=l1.alloc(Tile[f32,2,1]))
      if mode == 'bounds': noc.write(noc.read(x),to=y[core.id+1])
      if mode == 'partial':
        with on(core.id == 0): noc.read(x,to=s)
      elif mode == 'zero':
        for _ in loop(3,1): noc.read(x,to=s)
      else: noc.read(x,to=s)
      if mode != 'missing': noc.write(s,to=y[0 if mode == 'overlap' else core.id])
      return y
    for mode, pattern in [('view','cannot split'), ('layout','layout'), ('extent','size mismatch'), ('bounds','bounds'),
                          ('partial','uninitialized'), ('zero','uninitialized'), ('missing','incomplete'), ('overlap','overlap')]:
      with self.subTest(mode), self.assertRaisesRegex((IndexError, ValueError, CompileError), pattern):
        bad.compile(X, mode=mode)

  def test_indirection(self):
    @kernel(cores=1)
    def lookup(x:Tile[f32,7,1], i:Row[i32]): pack(unpack.dst(noc.read(x[scalar(noc.read(i).elem[0])])))
    x = Tile[f32,7,1]
    lookup.compile(x, replace(Row[i32], value_range=(0,7)))
    with self.assertRaisesRegex(CompileError, 'bounds'): lookup.compile(x, Row[i32])

  def test_collectives(self):
    @kernel(cores=2)
    def exchange(x:X, *, mode):
      a, b = noc.read(x), l1.alloc(Tile[f32,2,1])
      if mode == 'send': noc.send(a,to=b[0],peer=coord(0,1))
      elif mode == 'group':
        for _ in loop(core.id+1): noc.read(x, multicast=all_cores())
      else: noc.gather(a,to=b[0 if mode == 'overlap' else core.id],root=coord(0,0))
    count, = lower_kernel(exchange.trace(X, mode='ok')).arrivals.values()
    self.assertEqual([count.eval(dict(core_id=c)) for c in range(2)], [2,0])
    for m, pat in [('send','unmatched'), ('group','group|leader'), ('overlap','overlap')]:
      with self.subTest(m), self.assertRaisesRegex(CompileError, pat): exchange.compile(X, mode=m)

  def test_dst(self):
    @kernel(cores=1)
    def bad(*, mode):
      a = dst.alloc(X,1.,at=0)
      if mode == 'overlap':
        pack(dst.alloc(Tile[bf16,1],2.,at=2))
        pack(a)
      if mode == 'read': pack(a.read(bf16)[:1])
      if mode == 'escape': sfpu.macro(a, [tt.SFPLOAD(addr=16), tt.SFPSTORE()])
      if mode == 'control': sfpu.macro(a, [tt.SEMGET(sems=1), tt.SFPSTORE()])
    for m, pat in [('overlap','overlap'), ('escape','escapes'), ('control','SFPU'), ('read','escapes')]:
      with self.subTest(m), self.assertRaisesRegex(CompileError, pat): bad.compile(mode=m)

  def test_sfpu_backedge(self):
    @kernel(cores=1)
    def shared():
      for _ in loop(2):
        a = dst.alloc(X,1.)
        b = dst.alloc(X,2.,thread=PACK)
        pack(a)
        pack(b)
    k = lower_kernel(shared.trace())
    es = handoffs(k.lowered, k.bufs)
    verify_order(k.lowered, k.bufs, es)
    with self.assertRaisesRegex(CompileError, 'race'): verify_order(k.lowered, k.bufs, [e for e in es if not e.lag])

  def test_launch_alias(self):
    @kernel(cores=1)
    def update(x:Mut[X]): noc.write(pack(dst.alloc(X,1.)),to=x)
    g, t = CommandGraph(), Tensor.abstract(X.shape)
    a, b = g.launch(update, t), g.launch(update, t.view(*X.shape))
    self.assertEqual(a.outputs, b.inputs)
    self.assertEqual(b.outputs[0].version, 2)

  def test_multicast_loop_alias(self):
    @kernel(cores=4)
    def loop_alias(x:Tile[bf16, 4, 4], out:Mut[Tile[bf16, 4, 2, 4]]):
      for i in loop(4):
        acc = l1.alloc(Tile[f32, 2])
        for k in loop(4):
          xs = noc.read(x[i, k], multicast=all_cores(), stages=2)
          for j in loop(2): pack(unpack.dst(xs), to=acc[j], add=k > 0)
        ob = l1.alloc(Tile[bf16, 1])
        for j in loop(2):
          pack(unpack.dst(acc[j]), to=ob)
          noc.write(ob, to=out[i, j, core.id])
    ir = loop_alias.trace(Tile[bf16, 4, 4], Tile[bf16, 4, 2, 4])
    e = lower_kernel(ir)
    mcast = next(iter(e.shares.values()))
    self.assertTrue(mcast.reused)
    self.assertIsNotNone(mcast.ready)
    self.assertTrue(mcast.ready_repeats)
    self.assertTrue(any(st.share is mcast for sts in e.dma_streams.values() for st in sts))

  def test_param_uniform_peer_loop(self):
    @kernel(cores=4)
    def ok(x:Tile[bf16, 16], out:Mut[Tile[f32, 4]], n:int):
      acc = dst.alloc(Tile[f32])
      for k in loop(n.clamp(1, 16)):
        acc += unpack.dst(noc.read(x[k], multicast=all_cores(), stages=2))
      noc.write(pack(acc), to=out[core.id])
    lower_kernel(ok.trace(Tile[bf16, 16], Tile[f32, 4], 8))

    @kernel(cores=4)
    def bad_nonuniform(x:Tile[bf16, 16], out:Mut[Tile[f32, 4]], n:int):
      acc = dst.alloc(Tile[f32])
      for k in loop((n + core.id).clamp(1, 16)):
        acc += unpack.dst(noc.read(x[k], multicast=all_cores(), stages=2))
      noc.write(pack(acc), to=out[core.id])
    with self.assertRaisesRegex(CompileError, 'nonuniform'):
      lower_kernel(bad_nonuniform.trace(Tile[bf16, 16], Tile[f32, 4], 8))

if __name__ == '__main__': unittest.main()
