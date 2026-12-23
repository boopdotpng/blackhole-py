"""Trace contracts and instruction selection for the public kernel language."""
import unittest
import numpy as np
import tinybh
from tinybh import (CommandGraph, Row, RowMajor, SRAM, Tensor, Tile, bf16, bfp4, bfp8, copy, core, exp, f32, fpu,
                    full, gmpool, i32, kernel, load, log, loop, maximum, minimum, mm, on, output, pack, reg, shard,
                    sram, tile_idx, where)
from tinybh.kernel import (CompileError, Fill, LConst, Mov, Pack, Sfpu, Unpack, ZeroDst, emit_program, iter_stmts,
                           lower_kernel)

class Language(unittest.TestCase):
  def test_annotation_unification(self):
    @kernel(cores=1)
    def grouped(x:Tile[bf16,"batch","seq","heads",2,"half"], w:Tile[f32,"seq","half"]):
      y = output(x.spec)
      y[...] = load(x)
      return y
    shape = (2,4,3,2,1,16,16)
    a = grouped.trace(Tile[bf16,8,6],Tile[f32,4,1])
    self.assertEqual(a.params[0].shape,shape)
    self.assertIs(a,grouped.trace(batch=2,seq=4,heads=3,half=1))
    grouped.compile(batch=2,seq=4,heads=3,half=1)
    with self.assertRaisesRegex(ValueError,"under-constrained"):
      grouped.compile(Tile[bf16,8,32],Tile[f32,4,2])
    grouped.compile(Tile[bf16,8,32],Tile[f32,4,2],batch=2)
    with self.assertRaisesRegex(ValueError,"does not match"):
      grouped.compile(Tile[bf16,2,4,3,2,1],Tile[f32,5,1])
    with self.assertRaisesRegex(ValueError,"unbound"): grouped.compile(seq=4)

  def test_host_specs(self):
    self.assertEqual(Tile[bfp4,3].shape,(3,9,16))
    self.assertEqual(Tile[bfp8,3].shape,(3,17,16))
    for spec in (Tile[f32,3](rows=4), Tile[f32](pad=(11,13)), RowMajor[f32,16,32], SRAM[Row[i32]]):
      x = Tensor.abstract(spec)
      self.assertEqual(x.arg_spec(),spec)
      self.assertEqual(x.logical_shape,spec.logical_shape)
    with self.assertRaisesRegex(ValueError,"logical array"):
      Tensor.from_numpy(np.zeros((16,16),'f'),shape=Tile[f32](pad=(11,13)))
    with self.assertRaisesRegex(ValueError,"conflicts"): Tensor.abstract(Tile[bf16],f32)

  def test_boundary(self):
    @kernel(cores=1)
    def typed(x:SRAM[Row[f32]], i:int):
      y = output(x.spec)
      y[...] = x + i
      return y
    for spec,exc in ((Row[f32],"space"), (SRAM[Row[i32]],"dtype"), (SRAM[RowMajor[f32,1,16]],"layout")):
      with self.subTest(spec=spec), self.assertRaisesRegex(TypeError,exc): typed.trace(spec,1)
    with self.assertRaisesRegex(TypeError,"signed 32-bit"): typed.trace(SRAM[Row[f32]],2**31)
    with self.assertRaisesRegex(TypeError,"missing kernel arguments"): CommandGraph().launch(typed)
    with self.assertRaisesRegex(TypeError,"expects tensors"): CommandGraph().launch(typed,SRAM[Row[f32]],1)
    self.assertEqual(CommandGraph()(typed,Tensor.abstract(SRAM[Row[f32]]),1).core_mask,1)
    self.assertIs(typed.trace(SRAM[Row[f32]],1),typed.trace(SRAM[Row[f32]],-9))
    with self.assertRaisesRegex(TypeError,"annotate"): kernel(cores=1)(lambda x: load(x))

  def test_initializer_selection(self):
    @kernel(cores=1)
    def init(x:Tile[f32], n:int, *, mode):
      a = load(x)
      z = full(Row[f32] if mode == "pool" else Tile[f32], -float("inf") if mode == "pool" else 0.)
      if mode == "mm": z += mm(a,a)
      elif mode == "lane": z += a
      elif mode == "dead": z[...] = 3.
      elif mode == "skip":
        for _ in loop(n.clamp(0,2)): z[...] = 1.
        z += 1.
      elif mode == "pool": z += gmpool(a,a[:1])
      pack(z)
    for mode,zero,values in [('pack',1,[]), ('mm',1,[]), ('pool',1,[]), ('lane',0,[0.]), ('dead',0,[3.]), ('skip',0,[0.,1.])]:
      with self.subTest(mode):
        e = lower_kernel(init.trace(mode=mode))
        ops = iter_stmts(e.lowered.body)
        self.assertFalse(any(isinstance(s,Fill) for s in ops))
        self.assertEqual(sum(isinstance(s,ZeroDst) for s in ops),zero)
        self.assertEqual([s.expr.val for s in ops if isinstance(s,Sfpu) and isinstance(s.expr,LConst)],values)
        emit_program(e)

  def test_layout_and_broadcast(self):
    @kernel(cores=1)
    def calibrate(x:RowMajor[f32,16,32], bias:Row[f32,2]):
      y = output(x.spec)
      y[...] = load(x) + load(bias)
      return y
    ops = calibrate.trace().verify()
    self.assertTrue(any(isinstance(s,Unpack) and s.tileize for s in ops))
    self.assertTrue(any(isinstance(s,Mov) and s.bcast for s in ops))
    self.assertTrue(any(isinstance(s,Pack) and s.untileize for s in ops))
    calibrate.compile()

  def test_slices_and_signed_axes(self):
    @kernel(cores=1)
    def folded(x:Tile[f32,2,3], *, axis):
      v = reg(load(x))
      v[0] *= 2.
      v[1] -= v[0]
      v[1] /= 4.
      y = v.sum(axis)
      z = output(y.spec)
      z[...] = y
      return z
    for axis,shape in ((0,(1,3,16,16)), (-3,(2,1,16,16)), ((-3,-2),(2,1,1,16)), (None,(1,1,1,16))):
      self.assertEqual(folded.build(axis=axis)[0].outputs[0].shape,shape)
    for axis in (4,-5,(1,-3),()):
      with self.assertRaisesRegex(ValueError,"axes"): folded.compile(axis=axis)

  def test_padding_identity(self):
    @kernel(cores=1)
    def fold(x:Tile[f32](pad=(11,13)), *, op):
      v = reg(load(x))
      if op == "exp": pack(exp(v).sum())
      elif op == "max": pack(v.max())
      elif op == "repack": pack(reg(pack(v+1.)).max())
      else: pack(v.sum())
    fold.compile(op="sum")
    fold.compile(op="repack")
    for op in ("exp","max"):
      with self.assertRaisesRegex(ValueError,"padding"): fold.compile(op=op)

  def test_lazy_snapshots(self):
    @kernel(cores=1)
    def update(x:Tile[f32], *, mode):
      a, b = load(x), load(x)
      d = full(Tile[f32],0.)
      old = mm(a,b) if mode == "cached" else a + b
      d += mm(a,b)
      a[...] = x
      d += old
      pack(d)
    for mode in ("cached","lane"):
      with self.assertRaisesRegex(ValueError,"stale memory"): update.compile(mode=mode)

  def test_predicates_and_lane_math(self):
    @kernel(cores=2)
    def affine(x:Tile[f32,2]):
      y = output(x.spec)
      row, col = tile_idx()
      for i in shard(2):
        z = reg(load(x[i]))
        v = where((row == col) & (i != 0),maximum(z,1.),minimum(abs(z),2.))
        y[i] = log(1. + v) / (1. + v)
      return y
    affine.compile()
    @kernel(cores=2)
    def bad(*, mode):
      x = full(Tile[f32],0.)
      if mode == "mask":
        with on(True): pack(x)
      elif mode == "where": pack(where(True,x,0.))
      elif mode == "index": bool(core.id == 0)
      else: bool(x == x)
    for m in ("mask","where","index","lane"):
      with self.assertRaises(TypeError): bad.trace(mode=m)

  def test_one_spelling(self):
    for name in ("A","B","D","empty","zeros","recip","ArgSpec","unpack","release"):
      self.assertFalse(hasattr(tinybh,name))
    @kernel(cores=1)
    def bad(x:Tile[f32], *, mode):
      a = sram(x.spec)
      if mode == "copy": copy(x,a)
      elif mode == "pack": pack(full(x.spec,0.),a)
      elif mode == "matmul": a @ a
      elif mode == "phases": mm(a,a,phases=0)
      elif mode == "stage": load(x,stages=9)
      else: fpu("minus",a,a)
    for mode in ("copy","pack","matmul","phases","stage","op"):
      with self.subTest(mode), self.assertRaises((TypeError,ValueError)): bad.trace(mode=mode)

if __name__ == '__main__': unittest.main()
