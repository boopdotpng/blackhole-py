"""Offline checks for stream lowering, address proofs and the Llama layouts."""
import unittest
from dataclasses import replace
from tinybh import (A, B, D, BF16, F16, F32, MATH, PACK, ArgSpec, Tensor, all_cores, copy, core, empty, kernel, l1, loop, mm, on,
                    output, pack, shard)
from tinybh.hw import cfg, tensix as tt
from tinybh.kernel import BRISC, NCRISC, CompileError, Loop, Pack, TileEmitter, TxConfigDyn, TxWord, Var
from tinybh.kernel.place import _happens_before
from tinybh.kernel.stream import stream_steps
from tinybh.viz import VizKernel, _group_rows, render_overview

class Lowering(unittest.TestCase):
  def test_odometer(self):
    v, base = Var("i",0,99,"loop"), Var("start",0,100,"param")
    job = v + base
    for offset in (job%7*256 + job//7*32, (job//4)%5*128 + job%4*16 + job//20*8, job//3*16 + job*64):
      rem, dims, phase = stream_steps(offset, [Loop(v,100)])
      for start in (0,1,6,7,11,19,20,53):
        env = {base:start}
        pos, addr = phase.eval(env), rem.eval(env)
        # Firmware advances one digit at a time, correcting the address on each wrap.
        counters = []
        for count, step in dims:
          pos, digit = divmod(pos, count.eval(env))
          counters.append(digit)
        for i in range(100):
          self.assertEqual(addr, offset.eval({**env, v:i}))
          for j,(count,step) in enumerate(dims):
            addr += step
            counters[j] += 1
            if counters[j] < count.val or j == len(dims)-1: break
            counters[j] = 0
            addr -= step * count.val
    for offset in (job%5 + job//3, job%4 + (job+1)//4, v*v):
      self.assertIsNone(stream_steps(offset, [Loop(v,100)]))

  def test_static_coverage(self):
    @kernel(cores=3)
    def scatter(x, *, count, pitch):
      y = output((count,16,16))
      for i in loop(37):
        j = core.id*37 + i
        copy(copy(x[j]), y[(j%3)*pitch + j//3])
      return y
    x = ArgSpec((111,16,16))
    e = TileEmitter(scatter.trace(x, count=111, pitch=37))
    self.assertTrue(any(s.phase.vmax for (_,t),ss in e.streams.items() if t == NCRISC for s in ss))
    for n,p,err in ((111,36,"overlap"), (112,37,"incomplete"), (110,37,"bounds")):
      with self.assertRaisesRegex(CompileError, err): scatter.compile(x, count=n, pitch=p)

  def test_nested_carries(self):
    visits = []
    @kernel(cores=1)
    def nested(x, *, stale):
      a, d = copy(x), empty((1,16,16))
      for _ in loop(2):
        for _ in loop(3):
          for _ in loop(4):
            visits.append(None)
            updated = mm(d,A(a),B(a))
            if not stale: d = updated
      pack(d)
    x = ArgSpec((1,16,16),BF16)
    nested.compile(x,stale=False)
    self.assertEqual(len(visits),4)  # one validation per nesting level and one final body
    with self.assertRaisesRegex(ValueError, "stale"): nested.compile(x,stale=True)

  def test_optional_handoff(self):
    # A write to DRAM can order a later NCRISC transfer after a BRISC
    # read, but only if that intermediate write is guaranteed to run.
    from tinybh.kernel.ir import When
    @kernel(cores=2)
    def transfer(x, y):
      b, a = copy(x), copy(x)
      copy(a,y)
      copy(b,y)
    x = ArgSpec((1,16,16))
    init, read, handoff, write = transfer.trace(x,x).schedule()
    iv = Var("i",0,0,"loop")
    root = Loop(iv,1,[init,read,handoff,write])
    self.assertTrue(_happens_before(root)[-1] & (1 << 1))
    for optional in (When(Var("core_id",0,1,"special").eq(0), [handoff]), Loop(iv,0,[handoff])):
      root.body[2] = optional
      self.assertFalse(_happens_before(root)[-1] & (1 << 1))

  def test_skipped_loop_handoff(self):
    # If the inner loop runs zero times, whatever surrounds it must still be ordered.
    def nest(a, b, *, where, trips, inner=1):
      a()
      for i in loop(2):
        if where == "last": a()
        for _ in loop(inner):
          for _ in loop(trips(i)):
            a()
            b()
        if where == "first": b()
      if where == "last": b()
    @kernel(cores=1)
    def buffer(x, y, **kw):
      s = l1(x.shape)
      nest(lambda: copy(x, s), lambda: copy(s, y), **kw)
    @kernel(cores=1)
    def sfpu(x, y, **kw):
      def on_pack():
        with on(PACK): D(2., x.shape)
      nest(lambda: D(1., x.shape), on_pack, **kw)
    x = ArgSpec((1,16,16))
    for k, p, c in ((buffer,BRISC,NCRISC), (sfpu,MATH,PACK)):
      for where, skips, runs in (("first", lambda i: i, lambda i: i+1), ("last", lambda i: 1-i, lambda i: 2-i)):
        for inner in (1,2):
          with self.subTest(kernel=k.fxn.__name__, where=where, inner=inner):
            def handoff(trips):
              es = TileEmitter(k.trace(x,x,where=where,trips=trips,inner=inner)).es
              return any((e.p,e.c,e.lag,len(e.path)) == (p,c,0,1) for e in es)
            self.assertTrue(handoff(skips))
            self.assertFalse(handoff(runs))  # the inner loop already orders them
    @kernel(cores=1)
    def around(x, y, *, relay):
      s = l1(x.shape)
      for i in loop(3):
        copy(x, s)
        for j in loop(i):
          for _ in loop(j):
            copy(x, s)
            copy(s, y)
          if relay: copy(s, y)
        copy(s, y)
    # NCRISC waits at the skippable loop only if it is sure to hand over from there.
    for relay, at in ((False,2), (True,1)):
      es = TileEmitter(around.trace(x,x,relay=relay)).es
      self.assertEqual([e.at_c for e in es if (e.p,e.c,e.at_p,len(e.path)) == (BRISC,NCRISC,0,2)], [at])

  def test_scope_and_first_write(self):
    @kernel(cores=1)
    def bad(x):
      for i in loop(4): copy(x[i])
      copy(x[i])
    with self.assertRaisesRegex((ValueError, CompileError), "escaped"): bad.compile(ArgSpec((4,16,16)))
    @kernel(cores=1)
    def accum(*, add_first):
      buf = l1((1,16,16))
      for i in loop(8192): pack(empty(buf.shape), buf, add=i.eq(0) if add_first else i > 0)
    accum.compile(add_first=False)
    with self.assertRaisesRegex(CompileError, "uninitialized"): accum.compile(add_first=True)

  def test_multicast(self):
    @kernel(cores=4)
    def stage(x, *, noc, wrong=False):
      g = all_cores(noc)
      for i in loop(16):
        pack(D(copy(x[i], route=replace(g,noc=1-noc) if wrong else g)))
    x = ArgSpec((16,1,16,16))
    for noc,t in enumerate((BRISC,NCRISC)):
      e = TileEmitter(stage.trace(x,noc=noc))
      self.assertEqual({s.risc for s in e.credits}, {t})
      self.assertEqual({r for _,r in e.streams}, {t})
      e.compile()
    with self.assertRaisesRegex(CompileError,"multicast NoC"): stage.compile(x,noc=0,wrong=True)

  def test_strided_faces(self):
    @kernel(cores=1)
    def product(x):
      slab = copy(x, d=1)
      d = empty((4,4,16,16))
      for i in loop(4): d = mm(d,A(slab[:,i], T=True), B(slab[:,i]))
      pack(d)
    product.compile(ArgSpec((4,16,16,16),BF16))
    with self.assertRaisesRegex(CompileError, "face stride"): product.compile(ArgSpec((4,256,16,16),BF16))

  def test_pack_boundary(self):
    @kernel(cores=1)
    def store(*, count):
      buf = l1((count,4,4,16,16))
      for i in loop(count): pack(empty((4,4,16,16)),buf[i])
    for n in (16,17):
      e = TileEmitter(store.trace(count=n))
      e.compile()
      words = e._emit_pack(next(s for s in e.path if isinstance(s,Pack)))
      dynamic_base = any(isinstance(w,TxConfigDyn) and w.field == cfg.PACK.ctx[0].l1_dest_addr for w in words)
      dynamic_w = any(isinstance(w,TxWord) and w.word.op == tt.TensixOp.SETADC and w.word.channel == 1 and w.dyn is not None for w in words)
      self.assertEqual((dynamic_base,dynamic_w),(n>16,n==16))

  def test_cast(self):
    x = Tensor.abstract((32,16,16), F32)
    self.assertEqual(x.cast(BF16).cast(F32).shape, x.shape)
    @kernel(cores=1)
    def unsupported(x): pack(D(copy(x)), dtype=F16)
    with self.assertRaisesRegex(ValueError,"Widen"): unsupported.compile(ArgSpec((1,16,16),BF16))

  def test_offline_viz(self):
    k = VizKernel(1,"demo",4,0x6000,0,b"","",(),())
    data = dict(kernels={1:k},events=[],offline=True)
    row, = _group_rows(data,target="demo")
    self.assertIsNone(row["avg_us"])
    self.assertIn("Offline build",render_overview([row]))
    self.assertFalse(_group_rows({**data, "offline":False}))

  def test_shard(self):
    @kernel(cores=20)
    def copy_3d(x):
      y = output(x.shape, x.dtype)
      for a, b, c in shard(*x.shape[:3]):
        copy(copy(x[a, b, c]), y[a, b, c])
      return y
    @kernel(cores=20)
    def copy_skew(x):
      y = output(x.shape, x.dtype)
      for i in shard(x.shape[0], skew=(2,)*10):
        copy(copy(x[i]), y[i])
      return y
    copy_3d.compile(ArgSpec((2, 3, 5, 16, 16), BF16))
    copy_skew.compile(ArgSpec((20, 16, 16), BF16))
    with self.assertRaises(ValueError):
      @kernel(cores=20)
      def bad(x):
        for i in shard(): pass
      bad.trace(ArgSpec((16, 16), BF16))
