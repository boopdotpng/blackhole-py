"""Public authoring contracts, including the hardware inserted by lowering."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

from tinybh import (CommandGraph, L1, Mut, Row, RowMajor, Tensor, Tile, bf16, bfp4, bfp8, blocks,
                    cols, core, dram, dst, exp, exp_fast, f32, fpu, i32, jit, kernel, l1, loop, noc, on, pack,
                    ror8, rows, scalar, sfpu, shard, unpack, zip_tiles)
from tinybh import arch
from tinybh.hw.program import worker_x, worker_y
from tinybh.kernel import (CompileError, Copy, LINK, LWhere, Mov, Pack, Scope, Sfpu, Unpack, emit_program,
                           iter_stmts, lower_kernel, lreg)
from tinybh.kernel.explain import render_explanation, stats

def emitted(k, *specs, **cfg):
  p = lower_kernel(k.trace(*specs,**cfg))
  emit_program(p)
  return p

class Authoring(unittest.TestCase):
  def test_geometry_and_bfp_storage(self):
    self.assertEqual((arch.FACE_COLS,arch.FACE_ROWS),(16,(1,2,4,8,16)))
    self.assertEqual((arch.SRCA_MAX_FACES,arch.SRCB_MAX_FACES),(4,4))
    self.assertEqual((arch.DST_F32_FACES,arch.DST_BF16_FACES),(16,32))
    self.assertEqual((arch.SFPU_LREGS,arch.SFPU_LANE_WIDTH),(8,32))
    self.assertEqual((arch.GRID_COLS,arch.GRID_ROWS),(14,10))

    @kernel(cores=1)
    def read(x:Tile[bfp4 | bfp8,"k",2]):
      y = dram.alloc(Tile[f32,*x.tiles])
      self.assertEqual((x.tiles,x.face),((3,2),(16,16)))
      for k in loop(x.tiles[0]):
        noc.write(pack(unpack.dst(noc.read(x[k]),T=True)),to=y[k])
      return y
    for dt,size in ((bfp4,144),(bfp8,272)):
      spec = Tile[dt,3,2]
      self.assertEqual(spec.nbytes,6*size)
      self.assertEqual(Tensor.abstract(spec).view(6,16,16).nbytes,6*size)
      ir = read.trace(spec)
      self.assertEqual(ir.params[0].slot_bytes,6*size)
      self.assertTrue(any(isinstance(s,Unpack) and s.transpose for s in iter_stmts(ir.body)))
      read.compile(spec)
    with self.assertRaisesRegex(TypeError,"dtype"): read.trace(Tile[bf16,3,2])
    with self.assertRaisesRegex(TypeError,"concrete"): read.trace(k=3)
    with self.assertRaisesRegex(ValueError,"full tiles"): Tile[bfp4 | bfp8,2](rows=4)

  def test_declared_axes_and_whole_returns(self):
    @kernel(cores=2)
    def reshape(x:Tile[f32,6]):
      y = dram.alloc(x.spec)
      self.assertEqual(x.axes(2,-1).tiles,(2,3))
      self.assertEqual(x.chunk(3).flatten().face,(16,16))
      src = x.axes(2,3)[core.id]
      noc.write(noc.read(src),to=y.axes(2,3)[core.id])
      return y.axes(3,2)
    self.assertEqual(reshape(Tensor.abstract(Tile[f32,6])).tiles,(3,2))
    @kernel(cores=2)
    def persistent(x:Tile[f32,6]):
      y = l1.alloc(x.spec)
      with on(core.id == 1): noc.read(x,to=y)
      return y.axes(3,2)
    y = CommandGraph()(persistent,Tensor.abstract(Tile[f32,6]))
    self.assertEqual((y.tiles,y.core_mask),((3,2),2))
    @kernel(cores=1)
    def bad(x:Tile[f32,2], *, mode):
      if mode == "index": return x[0,0]
      if mode == "size": return x.axes(2,2)
      y = dram.alloc(x.spec)
      noc.write(noc.read(x),to=y)
      if mode == "partial": return y[0]
      if mode == "alias": return y,y
    for mode in ("index","size","partial","alias","missing"):
      with self.subTest(mode), self.assertRaises((IndexError,ValueError)): bad.trace(mode=mode)

  def test_row_major_regroup(self):
    @kernel(cores=1)
    def typed(x:RowMajor[f32,16,64]):
      t = x.chunk(16,axis=-1)
      self.assertEqual(t.tiles,(16,4,16))
      self.assertIsNone(t.face)
      self.assertEqual(t[:,1].shape,(16,16))
      self.assertEqual(x.as_rows().tiles,(16,4))
      pack(unpack.dst(noc.read(t[:,1])))
    typed.compile()

    @kernel(cores=1)
    def contiguous(x:RowMajor[f32,4,16,16]):
      self.assertEqual(x.as_faces().tiles,(4,))
      self.assertEqual(x[2].as_faces().tiles,())
      self.assertEqual(x[1:3,:8].as_faces(rows=8).tiles,(2,))
      self.assertEqual(x[1:3,:8].as_faces(rows=8).face,(8,16))
      with self.assertRaisesRegex(ValueError,"contiguous"): x[0,::2].as_faces(rows=8)
      pack(unpack.dst(noc.read(x[2].as_faces())))
      y = dram.alloc(x.spec)
      noc.write(noc.read(x),to=y)
      return y.as_faces()
    result = contiguous(Tensor.abstract(RowMajor[f32,4,16,16]))
    self.assertEqual(result.arg_spec(),Tile[f32,4])

  def test_in_place_reset(self):
    @jit
    def reset(x): return x.zero_()
    for spec,mask in ((Tile[bf16,8],None),(RowMajor[i32,3,16],None),(L1[Tile[f32]],5)):
      x = Tensor.abstract(spec,cores=mask)
      self.assertIs(reset(x),x)
      self.assertIs(reset(x),x)
      rec, = reset.graph.launches
      self.assertIs(rec.args[0].storage,x.storage)
      self.assertEqual(rec.args[0].nbytes,x.nbytes)
      self.assertTrue(rec.outputs)
    with self.assertRaisesRegex(ValueError,"value_range"): Tensor.abstract(Row[i32],value_range=(1,4)).zero_()

  def test_mutability_is_owned_by_the_signature(self):
    @kernel(cores=1)
    def readonly(x:Tile[f32]):
      noc.write(noc.read(x),to=x)
    @kernel(cores=1)
    def inplace(x:Mut[Tile[f32]]):
      noc.write(pack(unpack.dst(noc.read(x))+1),to=x)
    with self.assertRaisesRegex(CompileError,"read-only|Mut"): readonly.compile(Mut[Tile[f32]])
    inplace.compile(Tile[f32])

  def test_blocks_and_zip(self):
    @kernel(cores=1)
    def copy_blocks(x:Row[f32,144]):
      y = dram.alloc(x.spec)
      for span in blocks(144,10):
        tmp = noc.read(x[span])
        noc.write(tmp,to=y[span])
      return y
    whole,tail_read,tail_write = copy_blocks.trace().body
    self.assertIsInstance(whole,Scope)
    self.assertEqual((whole.trips,whole.body[0].src.faces,tail_read.src.faces,tail_write.src.faces),(14,10,4,4))
    copy_blocks.compile()
    @kernel(cores=1)
    def zipped(x:L1[Tile[bf16,2]], y:L1[Tile[bf16,"n"]]):
      acc = dst.alloc(Tile[f32])
      for a,b in zip_tiles(x,y): fpu.mvmul(acc,unpack.b(b),unpack.a(a))
      pack(acc)
    zipped.compile(n=2)
    with self.assertRaisesRegex(ValueError,"equal leading"): zipped.compile(n=3)

  def test_lifetimes_and_static_dst_indices(self):
    @kernel(cores=1)
    def invalid(x:L1[Tile[f32,2]], *, mode):
      v = unpack.dst(x)
      if mode == "index":
        for i in loop(2): pack(v[i])
      elif mode == "guard":
        with on(core.id == 0): z = v+1
        pack(z)
      elif mode == "bank":
        a = unpack.a(x)
        unpack.a(x)
        pack(unpack.dst(a))
      elif mode == "immutable": (v+1).set(0)
      elif mode == "limit": unpack.b(dst.alloc(Tile[f32,5]))
      elif mode == "scalar": scalar(x[0].elem[0])
    for mode,msg in (("index","static"),("guard","block-local"),("bank","stale"),("immutable","set"),("limit","capacity"),("scalar","integer")):
      with self.subTest(mode), self.assertRaisesRegex((ValueError,AttributeError,TypeError),msg): invalid.trace(mode=mode)

  def test_capture_cse_and_physical_row_moves(self):
    @kernel(cores=1)
    def snapshot(x:L1[Tile[f32]]):
      v = unpack.dst(x)
      self.assertIs(v*2,v*2)
      old = ror8(v)
      self.assertIs(old,ror8(v))
      v.set(2.)
      self.assertIsNot(old,ror8(v))
      v.row[3].set(old.row[8])
      pack(v)
    p = emitted(snapshot)
    self.assertEqual(sum(isinstance(s,Mov) and s.regroup for s in p.path),2)
    self.assertIn("regroup 1 rows",render_explanation(p))

  def test_fusion_splits_and_register_pressure(self):
    @kernel(cores=1)
    def pressure(x:Tile[f32], w:L1[Row[f32]]):
      v = unpack.dst(noc.read(x))
      pack(sum(exp(v+w.elem[i]) for i in range(8)))
    p = emitted(pressure)
    self.assertTrue(any("open LRegs" in reason for reason in p.splits))
    self.assertTrue(all("test_authoring.py:" in reason for reason in p.splits))
    self.assertIn("split across Dst temp",render_explanation(p))
    self.assertEqual(stats(p)["splits"],len(p.splits))
    self.assertTrue(0 < stats(p)["peak_lregs"] <= 8)
    @kernel(cores=1)
    def overflow(x:L1[Tile[f32,17]]):
      d = unpack.dst(x,stages=2)
      pack(d)
    with self.assertRaisesRegex(CompileError,"test_authoring.py:.*unpack.dst.*Live values"): overflow.compile()

  def test_peak_pressure_inside_lifetime(self):
    @kernel(cores=1)
    def overflow(x:L1[Tile[f32,16]]):
      small = dst.alloc(Tile[f32],1.)
      a = unpack.dst(x)
      b = unpack.dst(x)
      pack(a)
      pack(b)
      pack(small)
    with self.assertRaisesRegex(CompileError,"Peak pressure 33 .*test_authoring.py:") as exc:
      overflow.compile()
    live = str(exc.exception).split("Live values: ")[1]
    self.assertIn("small = dst.alloc",live)
    self.assertEqual(live.count("16 f32 tiles"),2)

  def test_indivisible_body_reports_the_user_expression(self):
    @kernel(cores=1)
    def atomic(x:L1[Tile[f32]]):
      v = unpack.dst(x)
      pack(v + sum(lreg(i) for i in range(8)))
    with self.assertRaisesRegex(CompileError,"test_authoring.py:.*pack.*lreg.*live at once.*inputs.*unpack.dst"):
      atomic.compile()

  def test_explain_reports_emitted_instructions(self):
    @kernel(cores=1)
    def fast(x:Tile[f32]):
      v = unpack.dst(noc.read(x))
      v.set(exp_fast(v))
      pack(v)
    with redirect_stdout(StringIO()) as out: report = fast.explain()
    self.assertEqual(out.getvalue(),report+"\n")
    for text in ("Peak L1","Peak Dst","SFPLOADMACRO 1","v.set(exp_fast(v))","test_authoring.py:","→ L1","TRISC1"):
      self.assertIn(text,report)
    @kernel(cores=1)
    def dot(x:L1[Tile[f32,2]]):
      acc = dst.alloc(Tile[f32])
      for i in loop(2): acc += unpack.dst(x[i])*unpack.dst(x[1-i])
      pack(acc)
    self.assertGreater(stats(emitted(dot))["interleave2"],0)

class Validity(unittest.TestCase):
  def test_static_vector_and_rectangular_edges(self):
    vector = Row[f32,7](valid=100)
    self.assertEqual((vector.logical_shape,vector.nbytes),((100,),448))
    self.assertEqual([int(vector.valid.at(i)[1]) for i in range(7)],[16]*6+[4])
    matrix = Tile[f32,3,2,3](valid=(29,43))
    self.assertEqual(matrix.logical_shape,(3,29,43))
    self.assertEqual([tuple(map(int,matrix.valid.at(i))) for i in (0,2,3,5,11)],[(16,16),(16,11),(13,16),(13,11),(13,11)])
    self.assertEqual(Row[f32,1000000](valid=15999999).logical_shape,(15999999,))
    for n in (0,96,113,(1,4),4.5,False):
      with self.subTest(n), self.assertRaisesRegex(ValueError,"extent|tile grid"): Row[f32,7](valid=n)

  def test_validity_after_arithmetic_and_slice(self):
    @kernel(cores=1)
    def stats(x:Row[f32,7](valid=100)):
      v = unpack.dst(noc.read(x))
      self.assertEqual(v[-1].logical_shape,(4,))
      self.assertEqual(v[0].logical_shape,(1,16))
      y = dram.alloc(x.spec)
      noc.write(pack(v+1),to=y)
      pack(sfpu.sum(exp(v),over=all))
      pack(sfpu.max(v,over=all))
      return y
    ops = iter_stmts(stats.trace().body)
    masks = [s.expr.f.val for s in ops if isinstance(s,Sfpu) and isinstance(s.expr,LWhere)]
    self.assertEqual(masks,[0,0,float("-inf")])
    stats.compile()
    @kernel(cores=1)
    def projected(x:Tile[f32,2,3](valid=(29,43))):
      a = unpack.dst(noc.read(x))
      v = sfpu.max(a,over=(0,rows))
      self.assertEqual(v.logical_shape,(43,))
      out = dram.alloc(v.spec)
      noc.write(pack(v),to=out)
      return out
    projected.compile()

  def test_vertical_strips_and_intra_face_projection(self):
    @kernel(cores=1)
    def strips(x:Tile[f32,2,3](valid=(29,43))):
      a = unpack.dst(noc.read(x))
      self.assertEqual(a[:,2].logical_shape,(29,11))
      self.assertEqual(a[1,2].row[12].logical_shape,(11,))
      self.assertEqual(a[1,2].row[8:].logical_shape,(5,11))
      self.assertEqual(a[0,0].as_rows().shape,(16,1,16))
      with self.assertRaises(IndexError): a[1,2].row[-17]
      with self.assertRaisesRegex(ValueError,"inactive"): pack(a[1,2].row[13])
      v = sfpu.sum(a,over=(1,cols))
      self.assertEqual(v.logical_shape,(29,16))
      y = dram.alloc(v.spec)
      noc.write(pack(v),to=y)
      return y
    strips.compile()
    @kernel(cores=1)
    def partial(x:L1[Row[i32,7](valid=100)]):
      with self.assertRaisesRegex(IndexError,"inactive"): scalar(x.elem[100])
      with self.assertRaisesRegex(IndexError,"inactive"): scalar(x[6].elem[0,4])
      pack(dst.alloc(Row[i32]) + scalar(x.elem[99]))
    partial.compile()

  def test_packed_projection(self):
    @kernel(cores=1)
    def partial(x:Tile[bfp4 | bfp8,2,3](valid=(29,43))):
      self.assertEqual(x[1,2].face,(16,16))
      self.assertEqual(x[1,2].logical_shape,(13,11))
      self.assertEqual(x[1,0].logical_shape,(13,16))
      self.assertEqual(x[0,2].logical_shape,(16,11))
      pack(sfpu.max(unpack.dst(noc.read(x[1,2])),over=all))
    for dt in (bfp4,bfp8): partial.compile(Tile[dt,2,3](valid=(29,43)))

  def test_dynamic_projection_and_native_pack_mask(self):
    @kernel(cores=1)
    def dynamic(x:Row[i32,7](valid=100)):
      for i in loop(7):
        v = unpack.dst(noc.read(x[i]))
        pack(sfpu.max(v,over=all))
    p = emitted(dynamic)
    self.assertTrue(any(isinstance(s,Sfpu) and any(getattr(a,"vars",lambda:())() for a in s.args) for s in p.path))
    @kernel(cores=1)
    def packed(x:Tile[bf16](valid=(11,9))):
      pack(unpack.dst(noc.read(x))+1)
    ops = iter_stmts(packed.trace().body)
    self.assertIsInstance(ops[-1],Pack)
    self.assertEqual((ops[-1].rows,ops[-1].cols,ops[-1].fill),(11,9,0.))
    packed.compile()

  def test_inconsistent_edges(self):
    @kernel(cores=1)
    def mismatch(x:Tile[f32](valid=(9,7)), y:Tile[f32](valid=(8,11)), *, mode):
      if mode == "k":
        fpu.mvmul(dst.alloc(Tile[f32](valid=(9,11))),unpack.b(noc.read(x)),unpack.a(noc.read(y)))
      elif mode == "copy": noc.read(x,to=l1.alloc(y.spec))
      else: pack(unpack.dst(noc.read(x))+unpack.dst(noc.read(y)))
    for mode in ("k","copy","add"):
      with self.subTest(mode), self.assertRaisesRegex(ValueError,"logical"): mismatch.trace(mode=mode)

class Topology(unittest.TestCase):
  def test_wrapping_and_inverse_peers(self):
    def ring(n):
      @kernel(cores=n)
      def run(x:L1[Row[f32]], y:Mut[L1[Row[f32]]]):
        noc.send(x,to=y,peer=core.offset(dx=-2,wrap=True))
      return run
    run = ring(120)
    send, = run.trace().body
    def addr(x,y): return worker_y(y)*64 + worker_x(x)
    for i in range(120):
      x,y = divmod(i,10)
      env = dict(core_id=i,core_x=x,core_y=y)
      self.assertEqual(send.route.to.eval(env),addr((x-2)%12,y))
      self.assertEqual(send.route.frm.eval(env),addr((x+2)%12,y))
    run.compile()
    with self.assertRaisesRegex(CompileError,"inactive"): ring(138).compile()

  def test_workers_and_active_targets(self):
    @kernel(cores=138)
    def heads(x:L1[Row[f32]]):
      workers = core.map(split=5,head=24)
      y = l1.alloc(Row[f32,5])
      noc.gather(x,to=y[workers.split],root=workers.at(split=0),where=workers.active)
      return y
    ir = heads.trace()
    self.assertEqual(ir.outputs[0].core_mask,(1<<24)-1)
    for i in range(138):
      env = dict(core_id=i,core_x=i//10,core_y=i%10)
      addr = worker_y(i%24%10)*64 + worker_x(i%24//10)
      self.assertEqual(ir.body[0].route.to.eval(env),addr if i < 120 else 0)
    heads.compile()

  def test_partial_rectangle(self):
    @kernel(cores=(3,4))
    def ring(x:L1[Row[f32]], y:Mut[L1[Row[f32]]]):
      noc.send(x,to=y,peer=core.offset(dy=-1,wrap=True))
    p = emitted(ring)
    s, = p.sends
    self.assertEqual(s.route.to.eval(dict(core_id=20,core_x=2,core_y=0)),worker_x(2)+64*worker_y(3))

  def test_remote_uniform_shard(self):
    @kernel(cores=3)
    def exchange(x:Row[f32,8]):
      y = dram.alloc(x.spec)
      for i in shard(8,uniform=True):
        peer = l1.alloc(Row[f32])
        noc.send(noc.read(x[i]),to=peer,peer=core.remote(device=1))
        noc.write(peer,to=y[i],where=i.active)
      return y
    ir = exchange.trace()
    link, = [s for s in iter_stmts(ir.body) if isinstance(s,Copy) and s.route is LINK]
    self.assertEqual((link.device,ir.body[0].trips),(1,3))
    exchange.compile()

  def test_uniform_writes_require_active_mask(self):
    @kernel(cores=3)
    def striped(x:Row[f32,2,4], *, guard):
      y = dram.alloc(x.spec)
      for i,j in shard(2,4,uniform=True):
        noc.write(noc.read(x[i,j]),to=y[i,j],where=j.active if guard else None)
      return y
    striped.compile(guard=True)
    with self.assertRaisesRegex(CompileError,"overlap"): striped.compile(guard=False)

if __name__ == "__main__": unittest.main()
