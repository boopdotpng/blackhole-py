"""What the TT kernel compiler refuses, and what it decides. No card needed."""
import math, unittest
from tinybh import Tensor, Variable, dtypes
from tinybh.dtype import AddrSpace
from tinybh.compiler import rv32
from tinybh.compiler.rv32 import fw_call, mem_ld, mem_st
from tinybh.compiler import (accumulate, addr, bfp, Broadcast, config, coord, core_id, core_x, core_y, dst, dst_bcast, dst_bitcast, dst_reduce,
                                  place as D, dyn, elwadd, elwmul, kernel, kernel_5risc, l1, load_lreg, load_uir, lower, lregs as L, MATH, mcast_row, mcast_rows,
                                  mvmul, PACK, put, raw_rv32, raw_tensix, relu, run_kernel, scalar, send, Seq, sfpmacro, sfpu, SfpuFormat, share,
                                  tensix as B, tileize, tiles, transpose, tx, UNPACK, when)
from tinybh.compiler.lower import BRISC, L1Overflow, Lower, NCRISC, Unsupported
from tinybh.compiler import math as M
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import DATA_BASE, L1_END, kernarg_offsets
from tinybh.ir.ops import Ops, ProgramInfo, UOp
from tinybh.ir.uir import render_uir
from examples.gemv import gemv
from examples.matmul import Plan, matmul

F32, BF16 = dtypes.float32, dtypes.bfloat16
def build(fxn, *shapes, cores=1) -> UOp:
  ps = [UOp.param(i, F32, math.prod(s)) for i,s in enumerate(shapes)]
  return kernel("t", lambda *ps: fxn(*(tiles(p, *s[:-2], rows=s[-2]) for p,s in zip(ps, shapes))), cores)(*ps)
T = (1, 16, 16)
def one(op): return build(lambda y, x: y.store(put(l1(1, dtype=F32), op(put(l1(1, dtype=F32), x)))), T, T)

class TestChecks(unittest.TestCase):
  def refuses(self, msg:str, sink, err=Unsupported):
    with self.assertRaisesRegex(err, msg): lower.compile_kernel(sink)
  def test_width(self):
    # the same rows, written as 32 bit and read as 16
    def op(x):
      d = put(dst(1, depth=1), x)
      return dst(1, at=0, dtype=BF16, depth=1).after(d)
    self.refuses("the widths have different layouts", one(op))
  def test_format(self):
    def op(x):
      d = put(dst(1, depth=1), x)
      return put(e:=dst(1, at=4, dtype=F32, depth=1), sfpu(lambda v: v.cast(F32), dst(1, dtype=dtypes.int32, depth=1).after(d, e)))
    self.refuses("use dst_bitcast", one(op))
  def test_bitcast(self):
    def op(x):
      i = put(dst(1, at=1, dtype=dtypes.int32, depth=1), sfpu(lambda v: v + 1, dst_bitcast(put(dst(1, depth=1), x), dtypes.int32)))
      return dst_bitcast(i, F32)
    lower.compile_kernel(one(op))
  def test_never_written(self): self.refuses("nothing wrote", one(lambda x: put(d:=dst(1, depth=1), relu(d))))
  def test_sfpu_of_zeroed(self):
    # ZEROACC only marks rows as 0, which the SFPU doesn't see: what it reads is filled instead, what the FPU or the packer does is not
    def kinds(op):
      s = one(op)
      lower.compile_kernel(s)
      return [o.kind for o in lower.ops(Lower(s, tuple(u for u in s.toposort() if u.op is Ops.PARAM)).root) if o.risc == MATH]
    def zeroed(d): return d.after(d.store(UOp.const(0.0, F32).expand(d.shape)))
    self.assertEqual(kinds(lambda x: put(d:=dst(1, depth=1), relu(zeroed(d)))), ["sfpu", "sfpu"])
    self.assertEqual(kinds(lambda x: put(d:=dst(1, depth=1), elwmul(x, x, zeroed(d)))), ["zero", "elw"])
  def test_dst_size(self):
    self.refuses("16 fit at depth 2", one(lambda x: put(dst(1, at=16), x)))
    self.refuses("32 fit at depth 2", one(lambda x: put(dst(1, at=32, dtype=BF16), x)))
    lower.compile_kernel(one(lambda x: put(dst(1, at=31, depth=1), x)))
  def test_unpack_to_dst_beside_the_fpu(self):
    # both write Dst through one port, so whatever rows they write the later waits for the earlier, in a loop also for the last time around
    def kern(y, x):
      i, a = UOp.range(4, 0), put(l1(1, dtype=F32), x)
      f = dst(1, depth=1)
      f = put(f, elwadd(a, a, f.after(i)))
      return y.store(put(l1(1, dtype=F32), put(dst(1, at=8, depth=1), a.after(f)))).end(i)
    s = build(kern, T, T)
    es = [(e.p, e.c, e.lag) for e in Lower(s, tuple(u for u in s.toposort() if u.op is Ops.PARAM)).es if e.name == "Dst's write port"]
    self.assertEqual(es, [(MATH, UNPACK, 0), (UNPACK, MATH, 1)])
  def test_dst_in_loops_and_whens(self):
    X = (4, 16, 16)
    def kern(body): return build(lambda y, x: body(y, put(l1(1, dtype=F32), x[0].reshape(T)), core_id(4)), T, X, cores=4)
    def done(y, d): return y.store(put(l1(1, dtype=F32), d))
    def when_one(y, a, c):
      d = dst(1, depth=1)
      return done(y, d.after(when(c < 2, d.store(a))))
    self.refuses("nothing wrote, if the loop or when", kern(when_one))
    def same_when(y, a, c, other=lambda c: c < 2):
      d, g = dst(1, depth=1), when(other(c))
      return y.after(g).store(put(l1(1, dtype=F32).after(g), d.after(when(c < 2, d.store(a))))).end(g)
    lower.compile_kernel(kern(same_when))
    self.refuses("nothing wrote, if the loop or when", kern(lambda y, a, c: same_when(y, a, c, lambda c: c < 3)))
    def loop_of(n):
      def body(y, a, c):
        i, d = UOp.range(n(c), 0), dst(1, depth=1)
        return done(y, d.after(d.after(i).store(a).end(i)))
      return kern(body)
    self.refuses("nothing wrote, if the loop or when", loop_of(lambda c: c))
    lower.compile_kernel(loop_of(lambda c: c + 1))
    # fine the first time around, but by the next a later op of the loop has written the rows as bf16
    def wraps(y, a, c):
      i, d, e = UOp.range(3, 0), put(dst(1, depth=1), a), dst(1, dtype=BF16, depth=1)
      o = l1(1, dtype=F32)
      packed = o.store(dst(1, depth=1).after(d, i))
      return y.store(o.after(e.store(put(l1(1, dtype=BF16), d).after(packed)).end(i)))
    self.refuses("the widths have different layouts", kern(wraps))
  def test_too_many_lregs(self):
    def nine(v):
      ps = [v]
      for _ in range(8): ps.append(ps[-1]*v)
      return sum(ps[::-1][1:], ps[-1]*ps[0])
    self.refuses("9 values live at once", one(lambda x: put(d:=put(dst(1, depth=1), x), sfpu(nine, d))))
  def test_macro(self):
    mad, ld = tt.SFPMAD(a=10, b=0, c=10), tt.SFPLOADMACRO(lreg=0, format=tt.SfpuFormat.FP32)
    def go(seq, words=(ld,)): return one(lambda x: put(d:=put(dst(1, depth=1), x), sfpmacro(d, words, (mad,), (seq,))))
    self.refuses("doesn't run on SIMPLE", go(Seq(simple=(0, 0))))
    self.refuses("delay is at most 4", go(Seq(mad=(0, 0, 0xc0), store=(5, 0x40))))
    self.refuses("the last word", go(Seq(), (ld, tt.SFPNOP())))
  def test_raw_config(self):
    self.refuses("config goes in config=", one(lambda x: put(d:=put(dst(1, depth=1), x),
                                                             raw_tensix(d, MATH, (tt.RMWCIB0(mask=1, data=1, word=2),), d))))
  def test_raw_dyn_config(self):
    self.refuses("config goes in config=", one(lambda x: put(d:=put(dst(1, depth=1), x),
                                                             raw_tensix(d, MATH, (dyn(tt.RMWCIB0(mask=1, word=2), core_id()),), d))))
  def test_lreg(self):
    def fill(n, d): return put(d, raw_tensix(d, MATH, load_lreg(n, core_id()), d))
    def fill_const(n, d): return put(d, raw_tensix(d, MATH, (*load_lreg(0, core_id()), tt.SFPCONFIG(target=n)), d))
    def use(n, d, f=lambda x: x): return put(d, sfpu(lambda x: f(x) + L.lreg(n), d))
    def go(*steps, unpack=lambda x: put(dst(1, depth=1), x)):
      def op(x):
        d = unpack(x)
        for s in steps: d = s(d)
        return d
      return one(op)
    for n in (0, 5, 7, 12, 14):
      lower.compile_kernel(go(lambda d: (fill if n < 8 else fill_const)(n, d), lambda d: use(n, d), lambda d: use(n, d)))
    lower.compile_kernel(go(lambda d: use(8, d), lambda d: use(11, d)))
    self.refuses("reads LReg 7, which nothing wrote", go(lambda d: use(7, d)))
    self.refuses("reads LReg 7, which nothing wrote", go(lambda d: d.after(when(core_id() < 1, fill(7, d).src[1])), lambda d: use(7, d)))
    # another op's LRegs, its constants through LReg 0 and in 12 to 14, a scalar's LReg, and a loop's own body in its next iteration
    self.refuses("reads LReg 0, but the sfpu op", go(lambda d: fill(0, d), lambda d: put(d, relu(d)), lambda d: use(0, d)))
    self.refuses("reads LReg 12, but the sfpu op", go(lambda d: fill_const(12, d), lambda d: put(d, sfpu(lambda v: v*3.0, d)),
                                                      lambda d: use(12, d)))
    self.refuses("reads LReg 7, but the sfpu op", go(lambda d: fill(7, d), lambda d: put(d, sfpu(lambda v, s: v*s.cast(F32), d, core_id())),
                                                     lambda d: use(7, d)))
    def looped(d):
      d = fill(0, d)
      i = UOp.range(4, 0)
      return d.after(use(0, d.after(i), lambda x: x*3.0 + 0.7).src[1].end(i))
    lower.compile_kernel(go(looped))
    def loop_bad(d):
      d = fill(0, d)
      i = UOp.range(4, 0)
      e = use(0, d.after(i))
      return d.after(put(e, relu(e)).src[1].end(i))
    self.refuses("reads LReg 0, but the sfpu op", go(loop_bad))
    self.refuses("also LReg 7, which this expression names",
                 go(lambda d: fill(7, d), lambda d: use(7, d, lambda v: L.transpose4(v, v+1.0, v+2.0, v+3.0)[0])))
    self.refuses("two threads use the SFPU", go(lambda d: fill(7, d), lambda d: use(7, d), lambda d: put(d, relu(d, thread=PACK))))
    def full(x):
      ps = [x]
      for _ in range(8): ps.append(ps[-1]*x)
      return sum(ps[::-1][1:], ps[-1])
    self.refuses("8 values live at once in 7 LRegs", go(lambda d: fill(7, d), lambda d: use(7, d, full)))
  def test_lut(self):
    def go(f): return one(lambda x: put(d:=put(dst(1, depth=1), x), sfpu(f, d)))
    lower.compile_kernel(go(lambda v: M.tanh_fast(v) + M.tanh_fast(v*2.0)))
    self.refuses("two lut6 tables", go(lambda v: M.tanh_fast(v) + L.lut6(v, (1.0,)*6, (0.5,)*6)))
    self.refuses("transpose writes all of LReg 0 to 7, also LReg 0", go(lambda v: L.fold_rows(M.tanh_fast(v), Ops.ADD)))
    self.refuses("a lut6 table needs LReg 4", one(lambda x: put(d:=put(dst(1, depth=1), x), sfpu(
      lambda v: M.tanh_fast(v) + L.lreg(4), put(d, raw_tensix(d, MATH, load_lreg(4, core_id()), d))))))
    self.refuses("values live at once in 2 LRegs", go(lambda v: M.tanh_fast(v)*v*M.exp(v)))
    with self.assertRaisesRegex(L.SFPUError, "lut6 has no 1e-05"): go(lambda v: L.lut6(v, (1e-5,)*6, (0.5,)*6))
  def test_within_dst(self):
    def go(f, rows=16, n=1): return one(lambda x: put(e:=dst(1, at=4, depth=1), f(dst(n, depth=1, rows=rows).after(put(dst(1, depth=1), x)), e)))
    lower.compile_kernel(go(lambda d, e: sfpu(lambda v: v + L.at(v, row=12, odd=True), d, like=e, span=0)))
    self.refuses("reads operand 0, .* past its end", go(lambda d, e: sfpu(lambda v: v + L.at(v, row=4), d, like=e)))
    self.refuses("reads operand 0, .* past its end", go(lambda d, e: sfpu(lambda v: L.at(v, tile=1), d, like=e, span=0)))
    self.refuses("reads operand 0, .* past its end", go(lambda d, e: sfpu(lambda v: v, d, like=e), rows=4))
    self.refuses("span is 1, 2, 8", go(lambda d, e: sfpu(lambda v: v, d, like=e, span=4)))
    self.refuses("this op's results go to more", go(lambda d, e: sfpu(lambda v: v + L.lane().cast(F32), d, like=e, span=2)))
    self.refuses("a column of 8 rows to 16", go(lambda d, e: dst_bcast(d, Broadcast.COLUMN, e), rows=8))
    self.refuses("can't broadcast ROW 9", go(lambda d, e: dst_bcast(d, Broadcast.ROW, e, row=9), rows=8))
    with self.assertRaisesRegex(NotImplementedError, "reduce both"): go(lambda d, e: dst_reduce(d, Ops.ADD, e, (1,)))
    self.refuses("takes floats from Dst", go(lambda d, e: elwadd(dst_bitcast(d, dtypes.int32), d, e)))
    self.refuses("transposed on the way, from L1", go(lambda d, e: elwadd(transpose(d), d, e)))
  def test_sfpu_no_instruction(self):
    def go(f): return one(lambda x: put(d:=put(dst(1, depth=1), x), sfpu(f, d)))
    self.refuses("no SFPU instruction for Ops.MUL of", go(lambda v: (v.bitcast(dtypes.int32)*3).cast(F32)))
    self.refuses("no SFPU instruction for Ops.SHL of", go(lambda v: (L.lane() << L.lane()).cast(F32)))
  def test_scalar_dtype(self):
    self.refuses("no float instructions", one(lambda x: put(d:=put(dst(1, depth=1), x), sfpu(lambda v, s: v*s, d, core_id().cast(F32)))))
    self.refuses("is an int32 or a float32", one(lambda x: put(d:=put(dst(1, depth=1), x), sfpu(lambda v, s: v, d, core_id().cast(dtypes.uint8)))))
  def test_exponents(self):
    def kern(y, x):
      d = dst(1)
      return y.store(put(l1(1, dtype=F32), put(d, elwadd(put(l1(1, dtype=F32), x), l1(1, dtype=dtypes.float16), d))))
    self.refuses("exponents differ", build(kern, T, T))
  def test_bfp(self):
    def u8(rows): return l1(rows=rows, dtype=dtypes.uint8)
    with self.assertRaisesRegex(ValueError, "bfp4 faces are 144 uint8"): bfp(u8(35), 4)
    def fpu(srca, srcb): return build(lambda y, x: y.store(put(l1(1, dtype=F32), put(d:=dst(1), elwadd(srca, srcb, d)))), T, T)
    self.refuses("exponents differ", fpu(bfp(u8(9), 4), l1(1, dtype=dtypes.float16)))
    self.refuses("only SrcA", fpu(l1(1, dtype=BF16), transpose(bfp(u8(9), 4))))
    with self.assertRaisesRegex(ValueError, "cannot broadcast"): put(dst(1), bfp(u8(18), 4))
    # the dtype says the same as bfp() on bytes, and a tile's rows are then those of its datums
    self.assertEqual(l1(3, rows=64, dtype=dtypes.bfp4).shape, (3, 36, 16))
    self.assertEqual(l1(3, rows=64, dtype=dtypes.bfp8).shape, (3, 68, 16))
    with self.assertRaisesRegex(ValueError, "whole faces of 16 rows"): l1(rows=8, dtype=dtypes.bfp8)
    def go(w, bits):
      def kern(y, x, w_):
        a = put(l1(rows=w[0], dtype=w[1]), tiles(w_, rows=w[0], dtype=w[1]))
        d = dst(4, rows=1)
        d = d.after(d.store(UOp.const(0.0, F32).expand(d.shape)))
        return y.store(put(l1(4, rows=1, dtype=F32), put(d, mvmul(transpose(bfp(a, bits) if bits else a), put(l1(rows=1, dtype=BF16), x), d))))
      return lower.compile_kernel(kernel("t", lambda y, x, w: kern(tiles(y, 4, rows=1), tiles(x, rows=1, dtype=BF16), w), 1)(
        UOp.param(0, F32, 64), UOp.param(1, dtypes.uint16, 16), UOp.param(2, dtypes.uint8, 576)))
    self.assertEqual(go((36, dtypes.uint8), 4), go((64, dtypes.bfp4), 0))
  def test_large_buffers_at_the_top(self):
    # small rings stay together from DATA_BASE on; large (>256 KiB) buffers go after them, leaving top L1 free for persistent L1 tensors
    def kern(y, x):
      i = UOp.range(300, 0)
      w, extra = put(l1(300, dtype=F32), x), put(l1(270, dtype=F32), x[:270])
      a, b = (put(l1(1, dtype=F32, depth=4), x[i].reshape(T)) for _ in range(2))
      d = dst(1)
      d = put(d, elwadd(a, b, d))
      d = put(d, elwadd(w[i].reshape(T), extra[i % 270].reshape(T), d, add=True))
      return y[i].reshape(T).store(put(l1(1, dtype=F32, depth=2), d)).end(i)
    s = build(kern, (300, 16, 16), (300, 16, 16))
    low = Lower(s, tuple(u for u in s.toposort() if u.op is Ops.PARAM))
    at = {(b.depth, b.shape[0]):(b.at, b.size) for b in low.bufs.values() if b.l1}
    self.assertLessEqual(max(sum(v) for k,v in at.items() if k[1] == 1), min(at[1, 300][0], at[1, 270][0]))
    self.assertLess(max(sum(v) for k,v in at.items() if k[1] == 1), DATA_BASE + (1 << 18))
    self.assertLess(low.l1_end, L1_END)

  def test_share_inside_core_varying_when(self):
    from tinybh.dsl import kernel as dsl_kernel, l1 as dsl_l1, mcast_rows as dsl_mcast, core_id as dsl_cid, when as dsl_when
    @dsl_kernel(cores=20)
    def bad(x, y):
      c = dsl_cid()
      with dsl_when(c < 15):
        a = dsl_l1(dsl_mcast(tiles(x, 1)))
        tiles(y, 20, 1)[c] = a
    self.refuses("varies across cores of its multicast group", bad(UOp.param(0, F32, 256), UOp.param(1, F32, 20*256)))

  def test_l1_param_compile(self):
    from tinybh.dsl import dst as dsl_dst, kernel as dsl_kernel, core_id as dsl_cid, scalar as dsl_scalar
    @dsl_kernel(cores=4)
    def l1_only(a_l1, s_l1, b_l1):
      c = dsl_cid()
      A, S, B_ = tiles(a_l1, 2), tiles(s_l1, 1, rows=1), tiles(b_l1, 2)
      d = dsl_dst(A)
      d[:] = d * dsl_scalar(S, 0) + c.cast(F32)
      B_[:] = d
    sink = l1_only(UOp.param(0, F32, 512, addrspace=AddrSpace.LOCAL),
                   UOp.param(1, F32, 16, addrspace=AddrSpace.LOCAL),
                   UOp.param(2, F32, 512, addrspace=AddrSpace.LOCAL))
    img = lower.compile_kernel(sink)
    self.assertGreater(len(img), 64)

  def test_pack_dst_row_reshape_refused(self):
    from tinybh.dsl import dst as dsl_dst, kernel as dsl_kernel
    @dsl_kernel(cores=1)
    def bad(y):
      d = dsl_dst(1)
      d[:] = 1.0
      tiles(y, 4, rows=4)[:] = d.reshape(4, 4, 16)
    self.refuses("reshape the L1 view instead of Dst tile rows", bad(UOp.param(0, F32, 256)))
  def test_scalar(self):
    I32 = dtypes.int32
    def ids(x): return put(l1(1, dtype=I32), x.bitcast(I32))
    with self.assertRaisesRegex(ValueError, "one int32 or float32 element"): scalar(l1(1, dtype=BF16)[0, 0, 0])
    with self.assertRaisesRegex(ValueError, "one int32 or float32 element"): scalar(l1(1, dtype=I32)[0, 0])
    X = (8, 16, 16)
    def copy(y, x, i, *after): return y.store(put(l1(1, dtype=F32), x[i].reshape(T).after(*after)))
    self.refuses("nothing wrote L1 buffer", build(lambda y, x: copy(y, x, scalar(l1(1, dtype=I32)[0, 0, 0])), T, X))
    def overwritten(y, x):
      buf = ids(x[0].reshape(T))
      s, again = scalar(buf[0, 0, 0]), buf.store(x[1].reshape(T).bitcast(I32))
      return copy(y, x, s, again)
    self.refuses("used after it has been overwritten", build(overwritten, T, X))
  def test_short_tiles(self):
    def fpu(op): return build(lambda y, x: y.store(put(l1(1, dtype=F32), put(d:=dst(1), op(put(l1(1, dtype=F32), x), d)))), T, T)
    self.refuses("4 tiles at most, of 1, 2, 4, 8 or 16 rows", fpu(lambda a, d: elwadd(l1(16, rows=1, dtype=F32), a, d)))
    self.refuses("MVMUL makes as many rows as SrcB", fpu(lambda a, d: mvmul(a, l1(4, rows=4, dtype=F32), d)))
  def test_rows(self):
    def rows(a): return build(lambda y, x: y.store(put(l1(1, dtype=F32), put(dst(1), a))), T, T)
    self.refuses("up to 4080 wide", rows(tileize(l1(16, 256, rows=1, dtype=F32)[:, :1])))
    # an unpack needs its elements next to each other, a DRAM transfer rows with one pitch
    self.refuses("must be contiguous here", rows(l1(16, 2, rows=1, dtype=F32)[:, :1].reshape(T)))
    self.refuses("rows of one size, a pitch apart", build(lambda y, x: y.store(put(l1(2, 4, 2, rows=1, dtype=F32), x[:2, :4, :2]).reshape(T)),
                                                          T, (4, 8, 4, 1, 16)))
  def test_send_multi_write(self):
    def twice(y, x):
      here = coord(core_x(), core_y())
      a, b = put(l1(1, dtype=F32), x), l1(2, dtype=F32)
      b = b.after(b[0:1].store(send(a, here, here)), b[1:2].store(send(a, here, here)))
      return y.store(b[0:1])
    lower.compile_kernel(build(twice, T, T))
  def test_raw_addr(self):
    def kern(y, x):
      a, o = put(l1(1, dtype=F32), x), l1(1, dtype=F32)
      return y.store(put(o, raw_rv32(o, MATH, (mem_st(addr(o), mem_ld(addr(a))),))))
    self.refuses("is given the buffers whose addr", build(kern, T, T))
  def test_l1_overflow_says_why(self):
    def kern(y, x):
      a, b = put(l1(800, dtype=F32), x[0]), put(l1(800, dtype=F32), x[1])
      i = UOp.range(800, 0)
      d = dst(1)
      return y[i].reshape(T).store(put(l1(1, dtype=F32), put(d, elwadd(a[i].reshape(T), b[i].reshape(T), d)))).end(i)
    self.refuses(r"steps 0 to 2: L1 buffer at test_checks.py:\d+ \(", build(kern, (800, 16, 16), (2, 800, 16, 16)), L1Overflow)

  def test_when_is_a_gate_however_its_condition_is_written(self):
    X = (8, 16, 16)
    def gates(cond, trisc=PACK):
      c = core_id(8)
      s = build(lambda y, x: when(cond(c), y[c].reshape(T).store(put(l1(1, dtype=F32), x[c].reshape(T)))), X, X, cores=8)
      rs = [u for u in Lower(s, tuple(u for u in s.toposort() if u.op is Ops.PARAM)).risc(NCRISC) if u.op is Ops.RANGE and u.dtype is not dtypes.void]
      lower.compile_kernel(s)
      return [rv32.is_gate(r) for r in rs]
    # tinygrad writes c >= 2 as (c < 2) != True, and a WHERE of that with its branches swapped
    for f in (lambda c: c >= 2, lambda c: c < 2, lambda c: c.ne(3), lambda c: (c // 2) >= 1, lambda c: (c < 2).where(0, 1)): self.assertEqual(gates(f), [True])
    self.assertEqual((gates(lambda c: c >= 0), gates(lambda c: c > 8)), ([], []))
  def test_complementary_whens_write_all_of_it(self):
    X = (4, 16, 16)
    def kern(y, x):
      c, a, d = core_id(4), put(l1(1, dtype=F32), x[0].reshape(T)), dst(1, depth=1)
      d = d.after(when(c < 2, d.store(a)))
      d = d.after(when(c >= 2, d.store(a)))
      return y[c].reshape(T).store(put(l1(1, dtype=F32), d))
    lower.compile_kernel(build(kern, X, X, cores=4))
  def test_only_in_its_place(self):
    self.refuses("transpose\\(\\) is how mvmul and elw", one(lambda x: put(dst(1, depth=1), transpose(x))))
    self.refuses("store this value to one first", one(lambda x: put(d:=dst(1, depth=1), elwadd(relu(d), x, d))))
    self.refuses("give them that buffer as acc", one(lambda x: put(dst(1, depth=1), elwmul(x, x))))
    lower.compile_kernel(one(lambda x: put(dst(1, depth=1), elwadd(x, x))))
    with self.assertRaises(TypeError): elwmul(l1(1, dtype=F32), l1(1, dtype=F32), dst(1), add=False)
    self.refuses("doesn't go to", one(lambda x: put(dst(1, depth=1, dtype=dtypes.int32), sfpu(lambda: 0.5))))
  def test_cores_agree(self):
    with self.assertRaisesRegex(ValueError, "runs on 4 cores, but has a core_id\\(2\\)"):
      build(lambda y, x: y[core_id(2)].reshape(T).store(put(l1(1, dtype=F32), x[0].reshape(T))), (4, 16, 16), T, cores=4)
    # a multicast to cores that aren't in the launch would hang
    def shared(g, cores): return build(lambda y, x: y[core_id(cores)].reshape(T).store(put(l1(1, dtype=F32), share(x, g))), (cores, 16, 16), T, cores=cores)
    self.refuses("groups of 14 cores, but only 13", shared(mcast_row(14), 138))
    self.refuses("groups of 3 cores, but only 2", shared(mcast_row(3), 24))
    for n in (1, 7, 10, 24, 130, 138): lower.compile_kernel(shared(mcast_rows(n), n))
  def test_order_nobody_wrote(self):
    def pairs(tie):
      def kern(y, x):
        a, b = put(l1(1, dtype=F32), x[0].reshape(T)), l1(1, dtype=F32)
        b = put(b.after(a) if tie else b, x[1].reshape(T))
        return y.store(put(l1(1, dtype=F32), put(d:=dst(1), elwadd(a, b, d))))
      k = Lower(s:=build(kern, T, (2, 16, 16)), tuple(u for u in s.toposort() if u.op is Ops.PARAM))
      return [(a.kind, b.kind) for a,b in lower.unordered(k.root, k.stores)]
    self.assertEqual((pairs(False), pairs(True)), ([("read", "read")], []))
  def test_buffers_are_numbered_by_kernel(self):
    def kern(y, x): return y.store(put(l1(1, dtype=F32), x))
    a = build(kern, T, T)
    l1(1, dtype=F32)
    self.assertIs(a, build(kern, T, T))
  def test_errors_name_the_line(self):
    from tinybh import dsl
    @dsl.kernel
    def bad(y, x):
      dsl.cores(1)
      d = dsl.dst(1)
      for _ in dsl.loop(3):
        d[:] = d * 2.0
      tiles(y, 1)[:] = dsl.l1(d)
    with self.assertRaises(Unsupported) as e: lower.compile_kernel(bad(UOp.param(0, F32, 256), UOp.param(1, F32, 256)))
    self.assertRegex(str(e.exception), r"(?s)Dst buffer d at test_checks.py:\d+ .*in kernel bad at test_checks.py:\d+: d\[:\] = d \* 2.0")

class TestDst(unittest.TestCase):
  def test_rows(self):
    # tiles don't share rows, whatever the width, and fill each half exactly
    for dt in (F32, BF16):
      n = D.tiles_per_half(dt)
      rows = [D.physical(t, 1, 16, dt) for t in range(n)]
      self.assertEqual(sum(map(len, rows)), D.HALF)
      self.assertEqual(frozenset().union(*rows), frozenset(range(D.HALF)))

class TestLregs(unittest.TestCase):
  def words(self, f):
    c = L.compile_sfpu(f(UOp.param(0, F32, ())), [0], [tt.SfpuFormat.FP32], [0], tt.SfpuFormat.FP32)
    return c.setup, c.body
  def test_no_needless_instructions(self):
    for f,setup,body in ((lambda v: v.maximum(0.0), 0, 3), (lambda v: v*v + 1.0, 0, 3), (lambda v: 1.0 - v*v, 0, 3), (lambda v: v*0.5, 3, 3),
                         (lambda v: v*2.5*v - v*0.75, 5, 5)):
      s, b = self.words(f)
      self.assertEqual((len(s), len(b)), (setup, body), [str(x) for x in (*s, *b)])

class TestPasses(unittest.TestCase):
  def test_config_follows_the_value(self):
    # a field two loops disagree on is written once in front of each, one that never changes once in all
    a, b, f, g = UOp.range(4, 0, dtype=dtypes.int), UOp.range(4, 1, dtype=dtypes.int), cfg.PACK.read_32b, cfg.PACK.round_10b
    def body(r, v): return [r, B.config(f(v), g(1)), *B.tx(tt.PACR(last=1), tt.SETADCXY(counters=4, mask=11)), UOp(Ops.NOOP).end(r)]
    out:list = []
    B.lower_trisc([*body(a, 0), *body(b, 1)], 2, 0, lambda _, s: out.extend(s))
    ws = [c for u in out if isinstance(c:=B.code(u), tt.Tensix)]
    self.assertEqual([w.op.name for w in ws], ["RMWCIB0", "RMWCIB0", "MOP", "STALLWAIT", "RMWCIB0", "MOP"])
  def test_stall_between_units(self):
    out:list = []
    B.lower_trisc(B.tx(tt.MVMUL(), tt.SFPLOAD(lreg=0), tt.SFPLOAD(lreg=1), tt.SEMPOST(sems=1)), 1, 0, lambda _, s: out.extend(s))
    self.assertEqual([B.code(u).op.name for u in out], ["MVMUL", "STALLWAIT", "SFPLOAD", "SFPLOAD", "STALLWAIT", "SEMPOST"])
    self.assertEqual(B.code(out[4]).wait, tt.Wait.SFPU)
  def test_stream_calls(self):
    def kern(y, x):
      i = UOp.range(9, 0)
      return y[i].reshape(T).store(put(l1(1, dtype=F32, depth=4), share(x[core_y(), i].reshape(T), mcast_row(13)))).end(i)
    s = build(kern, (9, 16, 16), (10, 9, 16, 16), cores=130)
    k = Lower(s, tuple(u for u in s.toposort() if u.op is Ops.PARAM))
    for t in (BRISC, NCRISC):
      calls = [rv32._imm_val(u.src_without_body[-1]) for u in k.risc(t) if u.op is Ops.CALL and u.body.arg.code is lower.RVOps.CALL]
      self.assertEqual(calls.count(lower.FW_STREAM), 1)
  def test_matmul_is_small(self):
    p = Plan()
    s = matmul(p)(*[UOp.param(i, dtypes.uint16, math.prod(v)*256) for i,v in enumerate(p.shapes.values())])
    self.assertLess(len(s.toposort()), 320)
    self.assertLess(len(lower.compile_kernel(s)), 6000)

class TestIntegration(unittest.TestCase):
  def check_uir(self, sink:UOp):
    reloaded = load_uir(render_uir(sink, color=False))
    self.assertIs(reloaded, sink)
    self.assertEqual(lower.compile_kernel(reloaded), lower.compile_kernel(sink))

  def test_scalar_is_a_raw_load(self):
    # the scalar form of sfpu makes the machine words of raw_tensix + lreg, in a loop too
    def go(easy):
      def kern(y, x, f, n):
        i = UOp.range(5, 0)
        d = put(dst(1, depth=1), put(l1(1, dtype=F32, depth=2), tiles(x, 5, 1)[i]))
        def fxn(v, a, b): return v*a + (b.cast(F32) + 0.7)*v.maximum(2.5)
        if easy: d = put(d, sfpu(fxn, d, f, i*n + 3))
        else:
          d = put(d, raw_tensix(d, MATH, (*load_lreg(7, f), *load_lreg(6, i*n + 3)), d))
          d = put(d, sfpu(lambda v: fxn(v, L.lreg(7), L.lreg(6, dtypes.int32)), d))
        return tiles(y, 5, 1)[i].store(put(l1(1, dtype=F32, depth=2), d)).end(i)
      return kernel("s", kern, 1)(UOp.param(0, F32, 5*256), UOp.param(1, F32, 5*256), UOp.param(2, F32, (), addrspace=AddrSpace.ALU),
                                  UOp.param(3, dtypes.int, (), vmin_vmax=(1, 9), addrspace=AddrSpace.ALU))
    a, b = go(True), go(False)
    self.assertIsNot(a, b)
    self.assertEqual(lower.compile_kernel(a), lower.compile_kernel(b))
    self.check_uir(a)
    self.check_uir(b)

  def test_uir_roundtrip_dst(self):
    def kern(y, x):
      d, e = put(dst(1, depth=1), put(l1(1, dtype=F32), tiles(x, 1))), dst(1, at=1, depth=1)
      e = put(e, dst_reduce(d, Ops.ADD, e))
      d = put(d, dst_bcast(e, Broadcast.SCALAR, d))
      d = put(d, elwadd(d, d, d, bcast=Broadcast.ROW))
      d = put(d, sfpu(lambda v, i: M.recip(v) + (L.lane() + i).cast(F32), put(d, sfpu(M.sigmoid_fast, d)), core_id()))
      return tiles(y, 1).store(put(l1(1, dtype=F32), d))
    self.check_uir(kernel("dst", kern, 1)(UOp.param(0, F32, 256), UOp.param(1, F32, 256)))
  def test_uir_roundtrip_layer1(self):
    self.check_uir(gemv(4, 2, 32)(UOp.param(0, F32, 4*2*64), UOp.param(1, dtypes.uint16, 4*2*32*1024), UOp.param(2, dtypes.uint16, 32*16)))
    p = Plan()
    self.check_uir(matmul(p)(*[UOp.param(i, dtypes.uint16, math.prod(v)*256) for i,v in enumerate(p.shapes.values())]))
    def full(y, x, a, pos):
      lx = put(l1(1, dtype=F32), tiles(x, 16, 1)[pos])
      la = put(l1(1, dtype=BF16), tiles(a, 1, dtype=BF16))
      d = put(dst(1, depth=1), lx)
      d = put(d, sfpu(lambda v: M.exp(v.maximum(0.0)), d))
      mad, ld = tt.SFPMAD(a=10, b=0, c=10), tt.SFPLOADMACRO(lreg=0, format=SfpuFormat.FP32)
      d = put(d, sfpmacro(d, (ld,), (mad,), (Seq(mad=(0, 0, 0xc0), store=(1, 0x40)),), store_format=SfpuFormat.FP32))
      d = put(d, raw_tensix(d, MATH, (tt.NOP(),), d, config=(cfg.MATH.relu_mode(0),)))
      d2 = dst(1, at=4, depth=1)
      d2 = put(d2, elwadd(transpose(la), la, d2, bcast=Broadcast.SCALAR))
      return tiles(y, 16, 1)[pos].store(put(l1(1, dtype=F32), d.after(d2)))
    s = kernel("full", full, 1)(UOp.param(0, F32, 16*256), UOp.param(1, F32, 16*256), UOp.param(2, dtypes.uint16, 256),
                                UOp.param(3, dtypes.int, (), addrspace=AddrSpace.ALU))
    self.check_uir(s)
    pi = ProgramInfo.from_sink(s)
    self.assertEqual([(q.arg.slot, q.addrspace) for q in pi.params],
                     [(0, AddrSpace.GLOBAL), (1, AddrSpace.GLOBAL), (2, AddrSpace.GLOBAL), (3, AddrSpace.ALU)])

  def test_uir_roundtrip_scalar_and_raw(self):
    def kern(y, x, w):
      ids = put(l1(rows=1, dtype=dtypes.int32), x[0][0:1].bitcast(dtypes.int32))
      i, j = UOp.range(scalar(ids[0, 0]), 0), UOp.range(4, 1, dtype=dtypes.int)
      a, o = put(l1(1, dtype=F32, depth=2), x[scalar(ids[0, 1]) + i].reshape(T)), l1(1, dtype=F32, depth=2)
      o = put(o, raw_rv32(o, PACK, (j, mem_st(addr(o) + j*4, mem_ld(addr(a) + j*4)), UOp(Ops.NOOP).end(j)), a))
      acc = accumulate(dst(4, rows=1), (i,), lambda acc: mvmul(transpose(bfp(put(l1(rows=36, dtype=dtypes.uint8), w), 4)), o[0, 0:1], acc))
      return y.store(put(l1(4, rows=1, dtype=F32), acc))
    ps = UOp.param(0, F32, 64), UOp.param(1, F32, 8*256), UOp.param(2, dtypes.uint8, 576)
    self.check_uir(kernel("t", lambda y, x, w: kern(tiles(y, 4, rows=1), tiles(x, 8), tiles(w, rows=36)), 1)(*ps))
  def test_layer2_kernel_5risc_and_uir(self):
    def l2_copy(y, x, pos):
      off = (pos * 1024).cast(dtypes.int32)
      return {
        BRISC: [fw_call(cfg.FW_DMA, x, off, 0x20000, 1024, 0x5000, 1), fw_call(cfg.FW_WAIT, 0, 0)],
        NCRISC: [fw_call(cfg.FW_WAIT, 0x5000, 1), fw_call(cfg.FW_DMA, y, off, 0x20000, 1024, 0, 0), fw_call(cfg.FW_WAIT, 0, 0)],
        MATH: [config(cfg.MATH.fp32_dst_acc(1)), *tx(tt.NOP())],
      }
    s = kernel_5risc("l2_copy", l2_copy, cores=1, ctrl=64)(UOp.param(0, F32, 16*256), UOp.param(1, F32, 16*256),
                                                            UOp.param(2, dtypes.int, (), addrspace=AddrSpace.ALU))
    self.check_uir(s)
    pi = ProgramInfo.from_sink(s)
    self.assertEqual([(q.arg.slot, q.addrspace) for q in pi.params], [(0, AddrSpace.GLOBAL), (1, AddrSpace.GLOBAL), (2, AddrSpace.ALU)])
    self.assertEqual((pi.globals, pi.outs), ((0, 1), (0, 1)))

  def test_run_kernel_with_variable_and_uir(self):
    def copy_slice(y, x, pos):
      d = put(dst(1, depth=1), put(l1(1, dtype=F32), tiles(x, 16, 1)[pos]))
      return tiles(y, 16, 1)[pos].store(put(l1(1, dtype=F32), put(d, relu(d))))
    pos = Variable("pos", 0, 15).bind(3)
    y, x = Tensor.empty(16*256, dtype=F32), Tensor.empty(16*256, dtype=F32)
    out = run_kernel(kernel("copy_slice", copy_slice, 1), y, x, pos)[0]
    sink = out.uop.src[-1].body
    out_uir = run_kernel(load_uir(render_uir(sink, color=False)), y, x, pos)[0]
    self.assertIs(out_uir.uop.src[-1].body, sink)

  def test_symbolic_loop_when_and_cores(self):
    # symbolic KV-style accumulation loop + per-core when() gate + symbolic active cores launch param
    def kv_dot(y, x, kv, kv_len, n_cores):
      g = when(core_id(16) < n_cores, slot=1)
      k = UOp.range(kv_len, 0)
      lx = put(l1(1, dtype=BF16).after(g), tiles(x, 16, 1, dtype=BF16)[core_id(16)])
      lk = put(l1(1, dtype=BF16, depth=2).after(g), tiles(kv, 32, 1, dtype=BF16)[k])
      acc = accumulate(dst(1, 1), (k,), lambda d: mvmul(lk, lx, d), outer=(g,))
      return tiles(y, 16, 1)[core_id(16)].after(g).store(put(l1(1, dtype=F32), acc)).end(g)
    kern = kernel("kv_dot", kv_dot, cores=lambda _y, _x, _kv, _len, nc: nc)
    s = kern(
      UOp.param(0, F32, 16*256), UOp.param(1, dtypes.uint16, 16*256), UOp.param(2, dtypes.uint16, 32*256),
      UOp.param(3, dtypes.int, (), vmin_vmax=(1, 32), addrspace=AddrSpace.ALU),
      UOp.param(4, dtypes.int, (), vmin_vmax=(1, 16), addrspace=AddrSpace.ALU),
    )
    self.check_uir(s)
    k = Lower(s, tuple(u for u in s.toposort() if u.op is Ops.PARAM))
    # symbolic loop must NOT be folded into a constant MOP on TRISC1, and BRISC FW_STREAM must fire inside when() with symbolic total
    trisc1 = B.lower_trisc(k.risc(MATH), MATH)
    self.assertTrue(any(u.op is Ops.RANGE and u.dtype is not dtypes.void and not rv32.is_gate(u) for u in trisc1))
    brisc_calls = [rv32._imm_val(u.src_without_body[-1]) for u in k.risc(BRISC) if u.op is Ops.CALL and u.body.arg.code is lower.RVOps.CALL]
    self.assertEqual(brisc_calls.count(lower.FW_STREAM), 1)
    self.assertEqual(k.cores, 16)
    # single-store when(cond, store) lowers to a single RV32 GATE (no loop), and forgetting .after(g) is caught
    def gated_write(y, x, n_cores):
      d = put(dst(1, depth=1), put(l1(1, dtype=F32), tiles(x, 16, 1)[core_id(16)]))
      return when(core_id(16) < n_cores, tiles(y, 16, 1)[core_id(16)].store(put(l1(1, dtype=F32), put(d, relu(d)))))
    sg = kernel("gated_write", gated_write, 16)(UOp.param(0, F32, 16*256), UOp.param(1, F32, 16*256),
                                                UOp.param(2, dtypes.int, (), vmin_vmax=(1, 16), addrspace=AddrSpace.ALU))
    kg = Lower(sg, tuple(u for u in sg.toposort() if u.op is Ops.PARAM))
    self.assertTrue(any(rv32.is_gate(u) for u in kg.risc(NCRISC)))
    self.assertFalse(any(u.op is Ops.RANGE and not rv32.is_gate(u) for u in kg.risc(NCRISC)))
    def bad_when(y, x, n_cores):
      g = when(core_id(16) < n_cores, slot=1)
      return tiles(y, 16, 1)[0].store(put(l1(1, dtype=F32), tiles(x, 16, 1)[0])).end(g)
    sb = kernel("bad_when", bad_when, 16)(UOp.param(0, F32, 16*256), UOp.param(1, F32, 16*256),
                                          UOp.param(2, dtypes.int, (), vmin_vmax=(1, 16), addrspace=AddrSpace.ALU))
    with self.assertRaisesRegex(Unsupported, "empty when"): lower.compile_kernel(sb)
    # changing Variable bindings produce the exact same compiled sink and matching TT kernarg offsets (zero-recompile launch patching)
    y, x, kv = Tensor.empty(16*256, dtype=F32), Tensor.empty(16*256, dtype=dtypes.uint16), Tensor.empty(32*256, dtype=dtypes.uint16)
    v_len, v_cores = Variable("kv_len", 1, 32), Variable("n_cores", 1, 16)
    out1 = run_kernel(kern, y, x, kv, v_len.bind(5), v_cores.bind(4))[0]
    out2 = run_kernel(kern, y, x, kv, v_len.bind(12), v_cores.bind(9))[0]
    call1, call2 = out1.uop.src[-1], out2.uop.src[-1]
    self.assertIs(call1.body, call2.body)
    pi = ProgramInfo.from_sink(call1.body)
    offs = kernarg_offsets(pi.params)
    # verify unbound Variable args (as inside TinyJit) lay out identically to kernarg_offsets
    call_u = run_kernel(kern, y, x, kv, v_len, v_cores)[0].uop.src[-1]
    self.assertEqual([offs[p.arg.slot] for p in pi.params], [0, 8, 16, 24, 28])
    self.assertEqual([call_u.scalar_arg(p) for p in pi.params if p.addrspace is AddrSpace.ALU], [v_len, v_cores])
    self.assertEqual(len(lower.compile_kernel(call1.body)) > 64, True)

class TestGrid(unittest.TestCase):
  def test_grid(self):
    from tinybh import grid
    from tinybh.helpers import Context
    from tinybh.hw.program import Grid
    self.assertEqual((Grid().workers, Grid(12, 7).workers), (138, 118))
    # Override harvesting without opening a card.
    copy = lambda y, x: tiles(y, 200)[core_id()].store(put(l1(1, dtype=F32), tiles(x, 200)[core_id()]))
    params = [UOp.param(i, F32, 200*256) for i in range(2)]
    for cols, workers in ((14, 138), (12, 118)):
      with Context(TT_GRID=f"{cols},8"):
        self.assertEqual(grid(), Grid(cols, 8))
        sink = kernel("copy", copy)(*params)
        self.assertEqual({u.src[0].vmax for u in sink.toposort() if u.op is Ops.SPECIAL}, {workers})
        self.assertEqual(int.from_bytes(lower.compile_kernel(sink)[24:28], "little"), workers)
  def test_one_tile(self):
    shapes = [(tiles(UOp.param(0, F32, 1024), 4, *a), tiles(UOp.param(1, F32, 1024), 4, *b)) for a in ((), (1,)) for b in ((), (1,))]
    def build(y, x):
      i = UOp.range(4, 0)
      return y[i].store(put(l1(1, dtype=F32, depth=2), x[i])).end(i)
    self.assertEqual(len({lower.compile_kernel(kernel("t", lambda y=y, x=x: build(y, x), 1)()) for y,x in shapes}), 1)
    with self.assertRaisesRegex(lower.Unsupported, "EXPAND"):  # one tile to four does repeat
      lower.compile_kernel(kernel("t", lambda: shapes[0][0].store(put(l1(4, dtype=F32), shapes[0][1][0])), 1)())

  def test_sync_cross_loop_lag_and_deadlock_verifier(self):
    from tinybh.compiler.sync import Edge, semaphores, verify_sync
    from tinybh.compiler.tile import Loop, Op
    # Regression for D4DRC convlstm_lstm_l1: merging lag>0 semaphores across loops with unequal edge counts deadlocks!
    op = lambda k, r: Op(k, r, (), (), None)
    l0 = Loop(UOp.range(8, 0), 8, None, [op("elw", MATH), op("elw", MATH), op("pack", PACK), op("pack", PACK)])
    l1_ = Loop(UOp.range(8, 1), 8, None, [op("elw", MATH), op("pack", PACK)])
    root = Loop(None, 1, None, [l0, l1_])
    # 9 edges (>8 hardware semaphores) forces Pass 2 cross-loop merging.
    es = [
      Edge("d0_fwd", MATH, PACK, 1, 2, (root, l0), 0, True),
      Edge("d1_fwd", MATH, PACK, 1, 3, (root, l0), 0, True),
      Edge("d0_ret", PACK, MATH, 2, 0, (root, l0), 1, True),
      Edge("d1_ret", PACK, MATH, 3, 1, (root, l0), 1, True),
      Edge("s_fwd", MATH, PACK, 0, 1, (root, l1_), 0, True),
      Edge("s_ret", PACK, MATH, 1, 0, (root, l1_), 1, True),
      *(Edge(f"extra{i}", UNPACK, MATH, 0, 0, (root, l0), 0, True) for i in range(3)),
    ]
    groups = semaphores(root, list(es))
    # Every lag>0 group must have identical per-loop edge counts across all loops in the group.
    for g in groups:
      if g[0].lag:
        counts = {sum(o.path[-1] is l for o in g) for l in {e.path[-1] for e in g}}
        self.assertEqual(len(counts), 1, f"merged lag>0 loops with unequal counts: {g}")
    # Deliberately passing a broken SEMINIT(init=1) for a 2-edge lag=1 loop must be caught by verify_sync().
    sem = {es[0]: 0, es[1]: 0, es[2]: 1, es[3]: 1}
    with self.assertRaisesRegex(Unsupported, "deadlock"):
      verify_sync(root, es[:4], sem, {}, {}, {1: 1}, "broken_sem_init")
    # With correct SEMINIT(init=2), verify_sync() passes cleanly.
    verify_sync(root, es[:4], sem, {}, {}, {1: 2}, "fixed_sem_init")

if __name__ == "__main__": unittest.main()
