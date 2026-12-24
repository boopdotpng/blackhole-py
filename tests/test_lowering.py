"""Offline checks for stream lowering, address proofs and the Llama layouts."""
import unittest
from dataclasses import replace
from tinybh import Tensor, Tile, all_cores, bf16, core, f16, f32, full, kernel, load, loop, mm, output, pack, reg, shard, sram
from tinybh.hw import cfg, tensix as tt
from tinybh.kernel import (BRISC, NCRISC, CompileError, Pack, ProgramEmitter, Scope, TxConfigDyn, TxWord, Var,
                           emit_program, lower_kernel)
from tinybh.kernel.place import _happens_before
from tinybh.kernel.noc import stream_steps
from tinybh.viz import VizKernel, _group_rows, render_overview

class Lowering(unittest.TestCase):
  def test_counted_branches(self):
    from tinybh.kernel import RV32Builder
    n = Var("n",0,4,"param",slot=0)
    for bound,expected in [(0,[]),(1,[]),(4,["blt"]),(n,["bge","blt"])]:
      b = RV32Builder(kernargs={0:0})
      b.loop(Var("i",0,3,"loop"),bound,lambda i: b.call(0x200,i))
      self.assertEqual([i.op for i in b.insts if i.label and i.op != "label"],expected)
      self.assertEqual(sum(i.op=="call" for i in b.insts),int(bound != 0))
    b = RV32Builder(kernargs={0:0})
    b.gate(n.eq(0),lambda: b.call(0x200))
    self.assertEqual([i.op for i in b.insts],["lw","bne","call","label"])

  def test_relaxation(self):
    from struct import unpack
    from tinybh.kernel import asm as rv
    R, z, t = rv.RInst, rv.ZERO, rv.T1
    code = [R("label",label="top"), R("beq",rs1=z,rs2=z,label="end"), R("words",words=(0x13,)*1024),
            R("blt",rs1=z,rs2=z,label="top"), R("label",label="end"), R("rodata",t,data=b"abc")]
    # Expanding both branches moves the image base. Relocate against the final PC.
    data = []
    blob,_ = rv.assemble_rv32(code, base=lambda size: 0x10000-size, put_rodata=lambda b: data.append(b) or 0x10000)
    self.assertEqual(data,[b"abc"])
    self.assertEqual(unpack("<2I",blob[:8]),(rv._b(1,0,0,8),rv.jal(0,4108)))
    self.assertEqual(unpack("<5I",blob[-20:]),(rv._b(5,0,0,8),rv.jal(0,-4108),rv.auipc(t.idx),
                                              rv._i(0x13,0,t.idx,t.idx,12),rv.jalr(0,rv.RA.idx)))

  def test_literal_reuse(self):
    from tinybh.kernel import RInst, RV32Builder, ZERO, assemble_rv32
    b = RV32Builder()
    b.st(ZERO,b.li(42),4)
    b.st(ZERO,b.li(42),8)
    mutable = b.li(42)
    b.emit(RInst("addi",mutable,mutable,imm=1))
    b.call(0x200,mutable)
    b.st(ZERO,b.li(42),12)
    _,code = assemble_rv32(b.insts)
    # A call ends a basic block, and a register that is reassigned cannot alias a literal.
    self.assertEqual(sum(i.op=="li" and i.imm==42 for i in code),3)

  def test_descriptor_reuse_and_return_drain(self):
    from tinybh.kernel import ZERO
    @kernel(cores=1)
    def twice(x:Tile[f32,2]):
      load(x[1])
      load(x[0])
    e = lower_kernel(twice.trace())
    code = emit_program(e)[1][BRISC]
    # The second launch must clear the first offset. The stride stays zero throughout.
    base = e.stream_args[BRISC]
    stores = [i.rs2 for i in code if i.op=="sw" and i.imm==base+4]
    self.assertEqual(len(stores),2)
    self.assertNotEqual(stores[0],ZERO)
    self.assertEqual(stores[1],ZERO)
    self.assertFalse(any(i.op=="sw" and i.imm==base+8 for i in code))
    calls = [i.imm for i in code if i.op=="call"]
    self.assertIn(cfg.FW_WAIT,calls)
    self.assertEqual(calls[-1],cfg.FW_STREAM)

  def test_odometer(self):
    v, base = Var("i",0,99,"loop"), Var("start",0,100,"param")
    job = v + base
    for offset in (job%7*256 + job//7*32, (job//4)%5*128 + job%4*16 + job//20*8, job//3*16 + job*64):
      rem, dims, phase = stream_steps(offset, (Scope.loop(v,100),))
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
      self.assertIsNone(stream_steps(offset, (Scope.loop(v,100),)))

  def test_static_coverage(self):
    @kernel(cores=3)
    def scatter(x:Tile[f32,111], *, count, pitch):
      y = output(Tile[f32,count])
      for i in loop(37):
        j = core.id*37 + i
        y[(j%3)*pitch + j//3] = load(x[j])
      return y
    x = Tile[f32,111]
    e = lower_kernel(scatter.trace(x, count=111, pitch=37))
    self.assertTrue(any(s.phase.vmax for (_,t),ss in e.dma_streams.items() if t == NCRISC for s in ss))
    for n,p,err in ((111,36,"overlap"), (112,37,"incomplete"), (110,37,"bounds")):
      with self.assertRaisesRegex(CompileError, err): scatter.compile(x, count=n, pitch=p)

  def test_nested_carries(self):
    visits = []
    @kernel(cores=1)
    def nested(x:Tile[bf16,1], *, stale):
      a, d = load(x), full(Tile[f32,1],0.)
      for _ in loop(2):
        for _ in loop(3):
          for _ in loop(4):
            visits.append(None)
            before = d + 1
            d += mm(a,a)
            if stale: pack(before)
      pack(d)
    x = Tile[bf16,1]
    nested.compile(x,stale=False)
    self.assertEqual(len(visits),4)  # one validation per nesting level and one final body
    with self.assertRaisesRegex(ValueError, "stale"): nested.compile(x,stale=True)

  def test_optional_handoff(self):
    # A write to DRAM can order a later NCRISC transfer after a BRISC
    # read, but only if that intermediate write is guaranteed to run.
    @kernel(cores=2)
    def transfer(x:Tile[f32,1], y:Tile[f32,1]):
      b, a = load(x), load(x)
      y[...] = a
      y[...] = b
    x = Tile[f32,1]
    init, read, handoff, write = transfer.trace(x,x).verify()
    iv = Var("i",0,0,"loop")
    root = Scope.loop(iv,1,(init,read,handoff,write))
    self.assertTrue(_happens_before(root)[-1] & (1 << 1))
    for optional in (Scope.guard(Var("core_id",0,1,"special").eq(0), (handoff,)), Scope.loop(iv,0,(handoff,))):
      self.assertFalse(_happens_before(Scope.loop(iv,1,(init,read,optional,write)))[-1] & (1 << 1))

  def test_scope_and_first_write(self):
    @kernel(cores=1)
    def bad(x:Tile[f32,4]):
      for i in loop(4): load(x[i])
      load(x[i])
    with self.assertRaisesRegex((ValueError, CompileError), "escaped"): bad.compile(Tile[f32,4])
    @kernel(cores=1)
    def accum(*, add_first):
      buf = sram(Tile[f32,1])
      for i in loop(8192): pack(full(buf.spec,0.), buf, add=i == 0 if add_first else i > 0)
    accum.compile(add_first=False)
    with self.assertRaisesRegex(CompileError, "uninitialized"): accum.compile(add_first=True)

  def test_multicast(self):
    @kernel(cores=4)
    def stage(x:Tile[f32,16,1], *, noc, wrong=False):
      g = all_cores(noc)
      for i in loop(16):
        pack(reg(load(x[i], route=replace(g,noc=1-noc) if wrong else g)))
    x = Tile[f32,16,1]
    for noc,t in enumerate((BRISC,NCRISC)):
      e = lower_kernel(stage.trace(x,noc=noc))
      self.assertEqual({s.risc for s in e.shares}, {t})
      self.assertEqual({r for _,r in e.dma_streams}, {t})
      emit_program(e)
    with self.assertRaisesRegex(CompileError,"multicast NoC"): stage.compile(x,noc=0,wrong=True)

  def test_strided_faces(self):
    @kernel(cores=1)
    def product(x:Tile[bf16,4,'n']):
      slab = load(x, stages=1)
      d = full(Tile[f32,4,4],0.)
      for i in loop(4): d += mm(slab[:,i],slab[:,i].T)
      pack(d)
    product.compile(n=16)
    with self.assertRaisesRegex(CompileError, "face stride"): product.compile(n=256)

  def test_pack_boundary(self):
    @kernel(cores=1)
    def store(*, count):
      buf = sram(Tile[f32,count,4,4])
      for i in loop(count): buf[i] = full(Tile[f32,4,4],0.)
    for n in (16,17):
      e = lower_kernel(store.trace(count=n))
      em = ProgramEmitter(e)
      em.compile()
      words = em._emit_pack(next(s for s in e.path if isinstance(s,Pack)))
      dynamic_base = any(isinstance(w,TxConfigDyn) and w.field == cfg.PACK.ctx[0].l1_dest_addr for w in words)
      dynamic_w = any(isinstance(w,TxWord) and w.word.op == tt.TensixOp.SETADC and w.word.channel == 1 and w.dyn is not None for w in words)
      self.assertEqual((dynamic_base,dynamic_w),(n>16,n==16))

  def test_cast(self):
    x = Tensor.abstract((32,16,16), f32)
    self.assertEqual(x.cast(bf16).cast(f32).shape, x.shape)
    @kernel(cores=1)
    def unsupported(x:Tile[bf16,1]): pack(reg(load(x)), dtype=f16)
    with self.assertRaisesRegex(ValueError,"Widen"): unsupported.compile(Tile[bf16,1])

  def test_offline_viz(self):
    k = VizKernel(1,"demo",4,0x6000,0,b"","",(),())
    data = dict(kernels={1:k},events=[],offline=True)
    row, = _group_rows(data,target="demo")
    self.assertIsNone(row["avg_us"])
    self.assertIn("Offline build",render_overview([row]))
    self.assertFalse(_group_rows({**data, "offline":False}))

  def test_shard(self):
    @kernel(cores=20)
    def copy_3d(x:Tile[bf16,'a','b','c']):
      y = output(x.spec)
      for a, b, c in shard(*x.tiles):
        y[a, b, c] = load(x[a, b, c])
      return y
    @kernel(cores=20)
    def copy_skew(x:Tile[bf16,'n']):
      y = output(x.spec)
      for i in shard(x.shape[0], skew=(2,)*10):
        y[i] = load(x[i])
      return y
    copy_3d.compile(a=2, b=3, c=5)
    copy_skew.compile(n=20)
    with self.assertRaises(ValueError):
      @kernel(cores=20)
      def bad(x:Tile[bf16]):
        for i in shard(): pass
      bad.trace()

  def test_large_dram_verify_no_cliff(self):
    # >2M total (core, t, i) iterations (e.g. ct=256, vt=8016 1-tile CE) must coalesce instead of falling back to Python.
    @kernel(cores=138)
    def huge_ce(x:Tile[f32,'ct','vt']):
      ct, vt = x.tiles
      out = output(Tile[bf16,ct,vt])
      for t in shard(ct):
        for i in loop(vt):
          out[t, i] = reg(load(x[t, i]))
      return out
    huge_ce.compile(ct=256, vt=8016)
    @kernel(cores=138)
    def huge_gap(x:Tile[f32,'ct','vt']):
      ct, vt = x.tiles
      out = output(Tile[bf16,ct,vt])
      for t in shard(ct):
        for i in loop(vt - 1):
          out[t, i] = reg(load(x[t, i]))
      return out
    with self.assertRaisesRegex(CompileError, "incomplete output coverage"):
      huge_gap.compile(ct=256, vt=8016)
    @kernel(cores=138)
    def huge_overlap(x:Tile[f32,'ct','vt']):
      ct, vt = x.tiles
      out = output(Tile[bf16,ct,vt])
      for t in shard(ct):
        for i in loop(vt):
          out[t, 0] = reg(load(x[t, i]))
      return out
    with self.assertRaisesRegex(CompileError, "overlapping output stores"):
      huge_overlap.compile(ct=256, vt=8016)
