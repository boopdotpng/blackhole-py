"""Offline checks for stream lowering, address proofs and the Llama layouts."""
import unittest
from dataclasses import replace
from tinybh import Mut, Tensor, Tile, all_cores, bf16, core, dram, dst, f16, f32, fpu, kernel, l1, loop, noc, on, pack, shard, unpack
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
    b.emit(RInst("label",label="after_call"))
    b.st(ZERO,b.li(42),16)
    _,code = assemble_rv32(b.insts)
    # CALL_SAFE preserves the first li across call; a reassigned reg never aliases, and a label resets tracking.
    self.assertEqual(sum(i.op=="li" and i.imm==42 for i in code),3)

  def test_descriptor_reuse_and_return_drain(self):
    from tinybh.kernel import ZERO
    @kernel(cores=1)
    def twice(x:Tile[f32,2]):
      noc.read(x[1])
      noc.read(x[0])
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
      y = dram.alloc(Tile[f32,count])
      for i in loop(37):
        j = core.id*37 + i
        noc.write(noc.read(x[j]), to=y[(j%3)*pitch + j//3])
      return y
    x = Tile[f32,111]
    e = lower_kernel(scatter.trace(x, count=111, pitch=37))
    self.assertTrue(any(s.phase.vmax for (_,t),ss in e.dma_streams.items() if t == NCRISC for s in ss))
    for n,p,err in ((111,36,"overlap"), (112,37,"incomplete"), (110,37,"bounds")):
      with self.assertRaisesRegex(CompileError, err): scatter.compile(x, count=n, pitch=p)

  def test_nested_carries(self):
    visits = []
    @kernel(cores=1)
    def nested(x:Tile[bf16,1], *, snapshot):
      a, d = noc.read(x), dst.alloc(Tile[f32,1],0.)
      for _ in loop(2):
        for _ in loop(3):
          for _ in loop(4):
            visits.append(None)
            before = d + 1
            fpu.mvmul(d,unpack.b(a),unpack.a(a))
            if snapshot: pack(before)
      pack(d)
    x = Tile[bf16,1]
    nested.compile(x,snapshot=False)
    self.assertEqual(len(visits),4)  # one validation per nesting level and one final body
    nested.compile(x,snapshot=True)

  def test_optional_handoff(self):
    # A write to DRAM can order a later NCRISC transfer after a BRISC
    # read, but only if that intermediate write is guaranteed to run.
    @kernel(cores=2)
    def transfer(x:Tile[f32,1], y:Mut[Tile[f32,1]]):
      b, a = noc.read(x), noc.read(x)
      noc.write(a,to=y)
      noc.write(b,to=y)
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
      for i in loop(4): noc.read(x[i])
      noc.read(x[i])
    with self.assertRaisesRegex((ValueError, CompileError), "escaped"): bad.compile(Tile[f32,4])
    @kernel(cores=1)
    def accum(*, add_first):
      buf = l1.alloc(Tile[f32,1])
      for i in loop(8192): pack(dst.alloc(buf.spec,0.), to=buf, add=i == 0 if add_first else i > 0)
    accum.compile(add_first=False)
    with self.assertRaisesRegex(CompileError, "uninitialized"): accum.compile(add_first=True)

  def test_multicast(self):
    @kernel(cores=4)
    def stage(x:Tile[f32,16,1], *, port, wrong=False):
      g = all_cores(port)
      for i in loop(16):
        pack(unpack.dst(noc.read(x[i], multicast=replace(g,noc=1-port) if wrong else g)))
    x = Tile[f32,16,1]
    for port,t in enumerate((BRISC,NCRISC)):
      e = lower_kernel(stage.trace(x,port=port))
      self.assertEqual({s.risc for s in e.shares}, {t})
      self.assertEqual({r for _,r in e.dma_streams}, {t})
      emit_program(e)
    with self.assertRaisesRegex(CompileError,"multicast NoC"): stage.compile(x,port=0,wrong=True)

  def test_strided_faces(self):
    @kernel(cores=1)
    def product(x:Tile[bf16,4,'n']):
      slab = noc.read(x, stages=1)
      d = dst.alloc(Tile[f32,4,4],0.)
      for i in loop(4): fpu.mvmul(d,unpack.b(slab[:,i]),unpack.a(slab[:,i],T=True))
      pack(d)
    product.compile(n=16)
    with self.assertRaisesRegex(CompileError, "face stride"): product.compile(n=256)

  def test_pack_boundary(self):
    @kernel(cores=1)
    def store(*, count):
      buf = l1.alloc(Tile[f32,count,4,4])
      for i in loop(count): pack(dst.alloc(Tile[f32,4,4],0.),to=buf[i])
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
    def unsupported(x:Tile[bf16,1]): pack(unpack.dst(noc.read(x)), dtype=f16)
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
      y = dram.alloc(x.spec)
      for a, b, c in shard(*x.tiles):
        noc.write(noc.read(x[a, b, c]), to=y[a, b, c])
      return y
    @kernel(cores=20)
    def copy_skew(x:Tile[bf16,'n']):
      y = dram.alloc(x.spec)
      for i in shard(x.tiles[0], per_row=(2,)*10):
        noc.write(noc.read(x[i]), to=y[i])
      return y
    copy_3d.compile(a=2, b=3, c=5)
    copy_skew.compile(n=20)
    with self.assertRaises(ValueError):
      @kernel(cores=20)
      def bad(x:Tile[bf16]):
        for i in shard(): pass
      bad.trace()

  def test_runtime_split_bounds(self):
    @kernel(cores=138)
    def attend(x:Tile[f32,16], n:int, *, splits, limit=16):
      workers = core.map(split=splits,head=8)
      with on(workers.active):
        for i in loop(workers.split,n.clamp(0,limit),splits):
          pack(unpack.dst(noc.read(x[i])))
    # With 17 splits, the last group can never enter the loop. With
    # 13 splits, only the first three groups can run a second iteration.
    for splits in (17,13):
      attend.compile(splits=splits)
      with self.assertRaisesRegex(CompileError,"bounds"): attend.compile(splits=splits,limit=17)

  def test_underflow_before_clamp(self):
    from tinybh.kernel import RV32Builder
    p = Var("param",-2**31,2**31-1,"param",slot=0)
    b = RV32Builder(kernargs={0:0})
    with self.assertRaisesRegex(ValueError,r"overflows RV32.*param\.clamp\(1, hi \+ 1\) - 1"):
      b.eval_sym((p-1).clamp(0,15))
    b.eval_sym(p.clamp(1,16)-1)

  def test_repeated_store_does_not_expand_a_billion_visits(self):
    @kernel(cores=1)
    def repeated(x:Tile[f32]):
      out = dram.alloc(Tile[f32,2])
      for i in loop(10**9): noc.write(noc.read(x),to=out[i%2])
      return out
    with self.assertRaisesRegex(CompileError,"overlapping output stores"): repeated.compile()

  def test_large_dram_verify_no_cliff(self):
    # >2M total (core, t, i) iterations (e.g. ct=256, vt=8016 1-tile CE) must coalesce instead of falling back to Python.
    @kernel(cores=138)
    def huge_ce(x:Tile[f32,'ct','vt']):
      ct, vt = x.tiles
      out = dram.alloc(Tile[bf16,ct,vt])
      for t in shard(ct):
        for i in loop(vt):
          noc.write(pack(unpack.dst(noc.read(x[t, i])),dtype=bf16),to=out[t, i])
      return out
    huge_ce.compile(ct=256, vt=8016)
    @kernel(cores=138)
    def huge_gap(x:Tile[f32,'ct','vt']):
      ct, vt = x.tiles
      out = dram.alloc(Tile[bf16,ct,vt])
      for t in shard(ct):
        for i in loop(vt - 1):
          noc.write(pack(unpack.dst(noc.read(x[t, i])),dtype=bf16),to=out[t, i])
      return out
    with self.assertRaisesRegex(CompileError, "incomplete output coverage"):
      huge_gap.compile(ct=256, vt=8016)
    @kernel(cores=138)
    def huge_overlap(x:Tile[f32,'ct','vt']):
      ct, vt = x.tiles
      out = dram.alloc(Tile[bf16,ct,vt])
      for t in shard(ct):
        for i in loop(vt):
          noc.write(pack(unpack.dst(noc.read(x[t, i])),dtype=bf16),to=out[t, 0])
      return out
    with self.assertRaisesRegex(CompileError, "overlapping output stores"):
      huge_overlap.compile(ct=256, vt=8016)

  def test_bfp_unpack_cfgshiftmask_mop(self):
    from tinybh import bfp4, bfp8
    from tinybh.kernel.ir import UNPACK
    from tinybh.kernel.tensix import hoist, TxConfig, TxLoop, TxWord
    for dt, step16 in ((bfp4, 4 * 144 // 16), (bfp8, 4 * 272 // 16)):
      @kernel(cores=1)
      def bfp_dot(a: Tile[dt, 8, 4], b: Tile[dt, 2, 8, 4]):
        la, lb = noc.read(a), noc.read(b)
        out = dram.alloc(Tile[bf16, 2, 4, 4])
        for j in loop(2):
          acc = dst.alloc(Tile[f32, 4, 4], stages=2)
          for k in loop(8):
            fpu.mvmul(acc, unpack.b(la[k]), unpack.a(lb[j, k]), fidelity=1)
          noc.write(pack(acc, dtype=bf16), to=out[j])
        return out
      e = lower_kernel(bfp_dot.trace())
      # Inner k-loop uses CFGSHIFTMASK to step unpacker base_addr in-stream (MOP/REPLAY).
      # Outer j-loop must NOT hoist unpack[1].base_addr[0] past the CFGSHIFTMASK mutation.
      tx = ProgramEmitter(e)._build_trisc(UNPACK)
      hoisted = hoist(tx)
      outer = next(x for x in hoisted if isinstance(x, TxLoop))
      self.assertTrue(any(isinstance(x, TxConfig) and any(s.field == cfg.UNPACK[1].base_addr[0] for s in x.sets)
                          for x in outer.body))
      self.assertTrue(any(isinstance(x, TxConfig) and any(s.field == cfg.SCRATCH[0] and s.value == step16 for s in x.sets)
                          for x in hoisted if not isinstance(x, TxLoop)))
      inner = next(x for x in outer.body if isinstance(x, TxLoop))
      ops = [x.word.op for x in inner.body if isinstance(x, TxWord)]
      self.assertEqual(ops.count(tt.TensixOp.CFGSHIFTMASK), 2)
      self.assertEqual(ops.count(tt.TensixOp.UNPACR), 2)
      emit_program(e)

  def test_bfp_cfgshiftmask_invalidates_config_for_second_consumer(self):
    """BUG-07 regression: CFGSHIFTMASK mutating UNPACK base_addr must invalidate ConfigState/held for sibling loops."""
    from tinybh import bfp4
    from tinybh.kernel.ir import UNPACK
    from tinybh.kernel.tensix import hoist, finish, State, TxLoop, TxWord
    @kernel(cores=1)
    def multi_consumer(W: Tile[bfp4, 4, 8], X: Tile[bf16, 4, 2, 8]):
      out = dram.alloc(Tile[bf16, 4, 2])
      for j in loop(4):
        w = noc.read(W[j], stages=2)
        for sb in range(2):
          acc = dst.alloc(Tile[f32])
          for k in loop(8):
            fpu.mvmul(acc, unpack.b(noc.read(X[j, sb, k])), unpack.a(w[k], T=True), fidelity=1)
          noc.write(pack(acc, dtype=bf16), to=out[j, sb])
      return out
    e = lower_kernel(multi_consumer.trace())
    done = finish(hoist(ProgramEmitter(e)._build_trisc(UNPACK)), State(cfg.ConfigState()))
    outer = next(x for x in done if isinstance(x, TxLoop))
    # Both inner consumer loops must be preceded by a WRCFG writing UNPACK[0].base_addr[0] (word 76).
    wrcfgs = [x for x in outer.body if isinstance(x, TxWord) and x.word.op is tt.TensixOp.WRCFG
              and x.word.word == cfg.UNPACK[0].base_addr[0].word]
    self.assertEqual(len(wrcfgs), 2)
    emit_program(e)

  def test_rv32_gate_hoists_invariant_loads_before_branch(self):
    """RV32Builder.gate() must hoist loop-invariant kernarg loads before the loop and before the branch."""
    from tinybh.kernel import RV32Builder
    n = Var("n", 0, 8, "param", slot=0)
    k = Var("k", 0, 8, "param", slot=1)
    b = RV32Builder(kernargs={0: 0, 1: 4})
    iv = Var("i", 0, 7, "loop")
    def body(_):
      b.gate(iv < n, lambda: b.call(0x200, b.eval_sym(k * 4)))
    b.loop(iv, 8, body)
    ops = [ins.op for ins in b.insts]
    loop_pos = next(idx for idx, ins in enumerate(b.insts) if ins.op == "label" and ins.label.startswith("loop_"))
    lw_k = [idx for idx, ins in enumerate(b.insts) if ins.op == "lw" and ins.imm == 4]
    self.assertEqual(len(lw_k), 1)
    self.assertLess(lw_k[0], loop_pos)
