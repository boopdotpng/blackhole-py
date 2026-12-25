"""Trace contracts and instruction selection for the public kernel language."""
import unittest
import numpy as np
import tinybh
from tinybh import (CommandGraph, L1, ROW_MAJOR, Row, RowMajor, Tensor, Tile, bf16, bfp4, bfp8, core, dram, dst, exp, f32,
                    fpu, i32, kernel, l1, log, loop, maximum, minimum, noc, on, pack, rows, sfpu, shard, tile_idx, unpack, where)
from tinybh.kernel import (Fill, LConst, Mov, Pack, Sfpu, Unpack, ZeroDst, emit_program, iter_stmts,
                           lower_kernel)

class Language(unittest.TestCase):
  def test_annotation_unification(self):
    @kernel(cores=1)
    def grouped(x:Tile[bf16,"batch","seq","heads",2,"half"], w:Tile[f32,"seq","half"]):
      y = dram.alloc(x.spec)
      noc.write(noc.read(x),to=y)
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

    @kernel(cores=1)
    def single(x:Tile[f32]): noc.read(x)
    single.compile(Tile[f32,1])
    for spec in (Row[f32,16], Tile[f32,2](rows=8)):
      with self.assertRaisesRegex(ValueError,"face"): single.trace(spec)

  def test_host_specs(self):
    self.assertEqual(Tile[bfp4,3].shape,(3,16,16))
    self.assertEqual(Tile[bfp8,3].shape,(3,16,16))
    for spec in (Tile[f32,3](rows=4), Tile[f32](valid=(11,13)), RowMajor[f32,16,32], L1[Row[i32]]):
      x = Tensor.abstract(spec)
      self.assertEqual(x.arg_spec(),spec)
      self.assertEqual(x.logical_shape,spec.logical_shape)
    with self.assertRaisesRegex(ValueError,"logical array"):
      Tensor.from_numpy(np.zeros((16,16),'f'),shape=Tile[f32](valid=(11,13)))
    with self.assertRaisesRegex(ValueError,"conflicts"): Tensor.abstract(Tile[bf16],f32)

  def test_boundary(self):
    @kernel(cores=1)
    def typed(x:L1[Row[f32]], i:int):
      y = l1.alloc(x.spec)
      pack(unpack.dst(x) + i, to=y)
      return y
    for spec,exc in ((Row[f32],"space"), (L1[Row[i32]],"dtype"), (L1[RowMajor[f32,1,16]],"layout")):
      with self.subTest(spec=spec), self.assertRaisesRegex(TypeError,exc): typed.trace(spec,1)
    with self.assertRaisesRegex(TypeError,"signed 32-bit"): typed.trace(L1[Row[f32]],2**31)
    with self.assertRaisesRegex(TypeError,"missing kernel arguments"): CommandGraph().launch(typed)
    with self.assertRaisesRegex(TypeError,"expects tensors"): CommandGraph().launch(typed,L1[Row[f32]],1)
    self.assertEqual(CommandGraph()(typed,Tensor.abstract(L1[Row[f32]]),1).core_mask,1)
    self.assertIs(typed.trace(L1[Row[f32]],1),typed.trace(L1[Row[f32]],-9))
    with self.assertRaisesRegex(TypeError,"annotate"): kernel(cores=1)(lambda x: noc.read(x))

  def test_initializer_selection(self):
    @kernel(cores=1)
    def init(x:Tile[f32], n:int, *, mode):
      a = noc.read(x)
      z = dst.alloc(Row[f32] if mode == "pool" else Tile[f32], -float("inf") if mode == "pool" else 0.)
      if mode == "mm": fpu.mvmul(z,unpack.b(a),unpack.a(a))
      elif mode == "lane": z += unpack.dst(a)
      elif mode == "dead": z.set(3.)
      elif mode == "skip":
        for _ in loop(n.clamp(0,2)): z.set(1.)
        z += 1.
      elif mode == "pool": fpu.gmpool(z,unpack.a(a),unpack.b(a.row[0]))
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
      y = dram.alloc(x.spec)
      v = unpack.dst(noc.read(x)) + unpack.dst(noc.read(bias))
      noc.write(pack(v,layout=ROW_MAJOR),to=y)
      return y
    ops = calibrate.trace().verify()
    self.assertTrue(any(isinstance(s,Unpack) and s.tileize for s in ops))
    self.assertTrue(any(isinstance(s,Mov) and s.bcast for s in ops))
    self.assertTrue(any(isinstance(s,Pack) and s.untileize for s in ops))
    calibrate.compile()

  def test_slices_and_signed_axes(self):
    @kernel(cores=1)
    def folded(x:Tile[f32,2,3], *, axis):
      v = unpack.dst(noc.read(x))
      v[0] *= 2.
      v[1] -= v[0]
      v[1] /= 4.
      y = sfpu.sum(v,over=axis)
      z = dram.alloc(y.spec)
      noc.write(pack(y),to=z)
      return z
    for axis,shape in ((0,(3,16,16)), (-1,(2,16,16)), ((-1,rows),(2,1,16)), (all,(1,16))):
      self.assertEqual(folded.build(axis=axis)[0].outputs[0].shape,shape)
    for axis in (2,-3,(1,-1),()):
      with self.assertRaisesRegex(ValueError,"axes"): folded.compile(axis=axis)

  def test_padding_identity(self):
    @kernel(cores=1)
    def fold(x:Tile[f32](valid=(11,13)), *, op):
      v = unpack.dst(noc.read(x))
      if op == "exp": pack(sfpu.sum(exp(v),over=all))
      elif op == "max": pack(sfpu.max(v,over=all))
      elif op == "repack": pack(sfpu.max(unpack.dst(pack(v+1.)),over=all))
      else: pack(sfpu.sum(v,over=all))
    fold.compile(op="sum")
    fold.compile(op="repack")
    for op in ("exp","max"):
      fold.compile(op=op)

  def test_value_snapshots(self):
    @kernel(cores=1)
    def update(x:Tile[f32], *, change):
      d = unpack.dst(noc.read(x))
      old = d * 2.
      if change: d.set(0.)
      d += old
      pack(d)
    for change in (True,False):
      prog = lower_kernel(update.trace(change=change))
      ops = iter_stmts(prog.lowered.body)
      # The multiply must finish before the overwrite, or fuse into the only consumer if there is no overwrite.
      self.assertEqual(sum(isinstance(s,Sfpu) for s in ops),3 if change else 1)
      emit_program(prog)

  def test_predicates_and_lane_math(self):
    @kernel(cores=2)
    def affine(x:Tile[f32,2]):
      y = dram.alloc(x.spec)
      row, col = tile_idx()
      for i in shard(2):
        z = unpack.dst(noc.read(x[i]))
        v = where((row == col) & (i != 0),maximum(z,1.),minimum(abs(z),2.))
        noc.write(pack(log(1. + v) / (1. + v)),to=y[i])
      return y
    affine.compile()
    @kernel(cores=2)
    def bad(*, mode):
      x = dst.alloc(Tile[f32],0.)
      if mode == "mask":
        with on(True): pack(x)
      elif mode == "where": pack(where(True,x,0.))
      elif mode == "index": bool(core.id == 0)
      else: bool(x == x)
    for m in ("mask","where","index","lane"):
      with self.assertRaises(TypeError): bad.trace(mode=m)

  def test_one_spelling(self):
    for name in ("reg","mm","load","src_a","src_b","full","output","sram","SRAM","copy","barrier","Send","Gather","release"):
      self.assertFalse(hasattr(tinybh,name))
    @kernel(cores=1)
    def bad(x:Tile[f32], *, mode):
      a = l1.alloc(x.spec)
      if mode == "copy": noc.read(x,a)
      elif mode == "pack": pack(dst.alloc(x.spec),a)
      elif mode == "matmul": a @ a
      elif mode == "phases": fpu.mvmul(dst.alloc(x.spec),unpack.b(a),unpack.a(a),fidelity=0)
      elif mode == "stage": noc.read(x,stages=9)
      elif mode == "implicit": a[...] = x
      else: a + x
    for mode in ("copy","pack","matmul","phases","stage","implicit","op"):
      with self.subTest(mode), self.assertRaises((TypeError,ValueError)): bad.trace(mode=mode)

if __name__ == '__main__': unittest.main()
