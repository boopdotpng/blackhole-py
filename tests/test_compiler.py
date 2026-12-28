import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

import tinybh as bh
from tinybh import compiler, dtypes
from tinybh.autogen import tensix as tt
from tinybh.compiler import authored as authored_ir, lower as select, sfpu as sf
from tinybh.compiler.authored import lower_authored
from tinybh.compiler.emit import check_words
from tinybh.compiler.ir import BRISC, MATH, NCRISC, PACK, UNPACK, Lanes, Scalar, op_load_refs, load_refs
from tinybh.compiler.lower import pass_cost
from tinybh.compiler.sfpu import SFPUError
from tinybh.compiler.uir import print_uir
from tinybh.runtime.abi import DATA_BASE, L1_END, L1Overflow, PROG_READ_PORTS
from tinybh.tools.disasm import disassemble
from tinybh.verify import Tensor


def _act_args(n): return bh.Buffer((n, 16, 16), dtypes.bf16), bh.Buffer((1, 16, 16))


@bh.kernel(cores=4)
def _activate(g, x, bias):
  out, b = g.dram(x), g.eval(bias.read())
  for i in g.shard(x.shape[0]): out[i] = (x[i].read(depth=2) + b).silu()
  return out


@bh.kernel(cores=4)
def _add(g, x, y):
  out = g.dram(x.shape, dtypes.f32)
  for i in g.shard(x.shape[0]): out[i] = x[i].read().elwadd(y[i].read()).pack()
  return out


def _random_dag(rng, leaves, ops, outputs, maximum, minimum, where):
  vals = [(x, 8.0, 0) for x in leaves]
  for _ in range(ops):
    (a, ba, da), (b, bb, db) = (vals[int(rng.integers(len(vals)))] for _ in range(2))
    c = float(rng.choice((-2.0, 0.5, 2.0, 3.0)))
    match int(rng.integers(9)):
      case 0: new = a + b, ba + bb
      case 1: new = a - b, ba + bb
      case 2: new = (a * b, ba * bb) if da == db == 0 else (a * c, ba * abs(c))
      case 3: new = maximum(a, b), max(ba, bb)
      case 4: new = minimum(a, b), max(ba, bb)
      case 5: new = -a, ba
      case 6: new = where(a < b, a, b * c), max(ba, bb * abs(c))
      case 7: new = a * c + b, ba * abs(c) + bb
      case _: new = a + c, ba + abs(c)
    if new[1] < 2**20: vals.append((*new, 1 + max(da, db)))
  made = vals[len(leaves):]
  return [made[int(i)][0] for i in rng.choice(len(made), size=min(outputs, len(made)), replace=False)]


def _dag_kernel(g, a, b, *, seed, ops, outputs):
  outs = _random_dag(np.random.default_rng(seed), [a.read(), b.read()], ops, outputs,
                     lambda x, y: x.maximum(y), lambda x, y: x.minimum(y), lambda c, x, y: c.where(x, y))
  results = []
  for x in outs:
    out = g.dram(a)
    out[...] = x
    results.append(out)
  return tuple(results)


def _split(g, src):
  x = src.read()
  values = [x + i for i in range(8)]
  out = g.dram(src)
  out[...] = sum(values) * sum(reversed(values))
  return out


def _spill(g, src):
  values = [(v + 1).eval() for v in src.read()]
  total = values[0]
  for v in values[1:]: total = (total + v).eval()
  out = g.dram(total)
  out[...] = total
  return out


class TestCompiler(unittest.TestCase):
  def roundtrip(self, kernel):
    tr = kernel.lower(to="trace")
    text = print_uir(tr, origins=False)
    self.assertEqual(print_uir(lower_authored(kernel.authored), origins=False), text)
    return text

  def test_device_workers(self):
    from tinybh.runtime import cluster

    cards = [object.__new__(bh.Card) for _ in range(2)]
    with patch.dict(cluster._cards, enumerate(cards)):
      for i, (grid, count) in enumerate(((bh.P150, 138), (bh.P100A, 118))):
        cards[i].grid = grid
        dev = bh.device(i)
        dev.l1_allocs, dev._l1_limits, dev.workers = {}, None, tuple(range(count))
        self.assertEqual(len(dev.all), count)

        @bh.kernel(cores=dev.all)
        def identity(g, x): return x.multicast(to=g.core.all)

        p = identity.lower(bh.Buffer((1, 16, 16)))
        self.assertEqual((p.grid, p.binary.cores, p.ops[0].arg.peers.arg, p.outputs[0].space), (grid, count, count - 1, "L1"))
        with patch.object(dev, "alloc_l1", return_value=bh.Mem(dev, 0, 1024, "l1")) as alloc:
          buf = bh.Buffer.l1(bh.Buffer((1, 16, 16), dtypes.f32), cores=dev.all)
          alloc.assert_called_once_with(1024, (1 << count) - 1)
          self.assertIs(buf.card, dev)

      x = bh.Buffer((1, 16, 16), mem=bh.Mem(cards[0], 0, 1024, "dram"))
      with self.assertRaisesRegex(ValueError, "share a device"): identity.lower(x)
      with self.assertRaisesRegex(ValueError, "grid"): identity.lower(bh.Buffer((1, 16, 16)), grid=bh.P150)

  def test_buffer_results(self):
    @bh.kernel(cores=1)
    def pair(g, x):
      local, remote = g.l1(x.shape, dtypes.bf16), g.dram(x)
      for i in g.loop(3):
        v = x[i].read()
        v.pack(to=local[i])
        remote[i] = (v + 1).pack()
      return local, remote

    p = pair.lower(bh.Buffer((3, 16, 16)))
    local, remote = p.outputs
    self.assertEqual((local.space, local.dtype, remote.space), ("L1", dtypes.bf16, "DRAM"))
    self.assertEqual((p.placement[local.id].output, p.placement[local.id].size), (local.id, 3 * 512))
    self.assertEqual((sum(o.kind == "PACK" for o in p.ops), sum(o.kind == "COPY" for o in p.ops)), (2, 2))

    @bh.kernel(cores=1)
    def bad(g, x, *, mode):
      out = g.l1(x.shape)
      if mode == "alias": return out, x.pack(to=out[0])
      if mode == "read": out.pack(to=out)
      if mode == "shape": bh.zeros((2, 16, 16)).pack(to=out)
      return out

    for mode, msg in (("read", "unwritten"), ("shape", "mismatch"), ("empty", "unwritten"), ("alias", "once")):
      with self.subTest(mode=mode), self.assertRaisesRegex((TypeError, ValueError), msg):
        bad.specialize(mode=mode).lower(bh.l1((1, 16, 16)))

  def test_shared_init_captured_zero_and_invalid_update(self):
    @bh.kernel(cores=1)
    def shared(g, x):
      v = g.eval(x.read())[0]
      for _, s in g.loop(2, carry=dict(a=v, b=v)): s.next(a=s.a + s.a, b=s.b)
      out = g.dram((2, 16, 16))
      out[0], out[1] = s.a, s.b
      return out

    p = shared.lower(bh.Buffer((1, 16, 16)), to="place")
    a, b = next(o.dst for o in p.ops if o.kind == "RANGE")
    self.assertNotEqual(p.placement[a.id].at, p.placement[b.id].at)
    p.lower()

    @bh.kernel(cores=1)
    def captured(g, x):
      zero, out = g.eval(bh.zeros((16, 16))), g.dram((2, 16, 16))
      for i in g.loop(2):
        tile = x[0].read()
        for _, s in g.loop(1, carry=dict(acc=zero)): s.next(acc=s.acc + tile @ tile)
        out[i] = s.acc
      return out
    self.assertNotIn("zeroacc", [o.arg.kind for o in captured.lower(bh.Buffer((1, 16, 16), dtypes.bf16)).ops if o.kind == "SFPU"])

    @bh.kernel(cores=1)
    def bad_update(g):
      for _, s in g.loop(3, carry=dict(acc=bh.zeros((1, 16, 16)))): s.next(acc=bh.zeros((2, 16, 16)))
      return s.acc.pack()
    with self.assertRaisesRegex((TypeError, ValueError), "shape"): bad_update.lower()

  def test_coverage_dense_shard_and_symbolic_compile(self):
    from tinybh.compiler.ir import Val

    for n in (1, 3, 4, 11): _add.compile(*[bh.Buffer((n, 16, 16), dtypes.bf16)] * 2)

    @bh.kernel(cores=2)
    def dup(g, x):
      out = g.dram(x)
      out[0] = x[0].read()
      return out
    with self.assertRaisesRegex(ValueError, "duplicate"): dup.compile(bh.Buffer((1, 16, 16)))

    def trace_len(n):
      x = bh.Buffer((n, 16, 16), dtypes.bf16)
      return len(_add.lower(x, x, to="trace").ops)
    self.assertEqual(trace_len(1_000_000), trace_len(4))

    @bh.kernel(cores=1)
    def transpose(g, x):
      out = g.dram(x)
      for i in g.loop(x.shape[0]):
        for j in g.loop(x.shape[1]): out[j, i] = x[i, j].read()
      return out
    with patch.object(Val, "evaluate", side_effect=AssertionError):
      small = transpose.lower(bh.Buffer((4, 4, 16, 16)))
      large = transpose.lower(bh.Buffer((1024, 1024, 16, 16)))
    self.assertEqual(len(small.ops), len(large.ops))

  def test_scalar_region_inputs_and_splat(self):
    from tinybh.sim.graph import encode

    @bh.kernel(cores=1)
    def guarded(g, x, y): return x.read().scalar().where(y + 1., y).pack()
    p = guarded.lower(bh.Buffer((1, 16, 16), dtypes.i32), bh.l1((1, 16, 16)))
    before = p.ops[:next(i for i, o in enumerate(p.ops) if o.kind == "IF")]
    self.assertEqual({(o.arg.src, o.arg.dst) for o in before if o.kind == "SYNC"}, {(BRISC, UNPACK), (BRISC, MATH)})

    @bh.kernel(cores=1)
    def load(g, x): return g.eval(bh.splat(x.read().scalar(3).clamp(0, 15) + 1, shape=(2, 8, 16))).pack()
    tr = load.lower(bh.Buffer((1, 16), dtypes.i32), to="trace")
    self.assertIsInstance(tr.ops[1].arg, Scalar)
    self.assertEqual(op_load_refs(tr.ops[1]), tr.ops[0].dst)
    p = tr.lower()
    self.assertEqual((p.outputs[0].dtype, p.outputs[0].shape), (dtypes.i32, (2, 8, 16)))
    self.assertEqual((p.ops[1].kind, p.ops[1].arg.src, p.ops[1].arg.dst), ("SYNC", BRISC, MATH))
    self.assertEqual(op_load_refs(p.ops[2]), p.ops[0].dst)
    self.assertFalse(p.precision().unknowns)
    nodes, _, _, edges, _, features = encode(p)
    self.assertTrue(np.isfinite(nodes).all())
    self.assertEqual(features[19], 1)
    self.assertIn((2, 0, 0), map(tuple, edges))

    @bh.kernel(cores=1)
    def escaped_loop(g):
      for i in g.loop(3): pass
      return g.eval(bh.splat(i)).pack()
    with self.assertRaisesRegex(ValueError, "escapes its loop"): escaped_loop.lower()

    @bh.kernel(cores=1)
    def escaped_load(g, x):
      for _ in g.loop(3): v = x.read().scalar()
      return g.eval(bh.splat(v)).pack()
    with self.assertRaisesRegex(ValueError, "escapes its region"): escaped_load.lower(bh.Buffer((1, 16), dtypes.i32))

  def test_scope_bounds_and_correctness_regressions(self):
    from tinybh.compiler.ir import node

    @bh.kernel(cores=1)
    def leak(g):
      for _ in g.loop(4): v = g.eval(bh.zeros((16, 16)))
      v.pack()
    with self.assertRaisesRegex(ValueError, "escapes"): leak.lower()

    @bh.kernel(cores=1)
    def oob(g, x): x[1].read()
    with self.assertRaisesRegex(IndexError, "axis 0"): oob.lower(bh.Buffer((1, 16, 16)))

    c = node("special", (), "id", 5, 9).clamp(0, 3)
    self.assertEqual((c.vmin, c.vmax), (3, 3))

    @bh.kernel(cores=1)
    def bad_cond_loop(g, x):
      out = g.dram((1, 16, 16))
      for i in g.loop(3):
        with g.when(i == 1): x[i + 1].read()
      out[0] = x[0].read().pack()
      return out
    with self.assertRaisesRegex(IndexError, "axis 0"): bad_cond_loop.lower(bh.Buffer((2, 16, 16)))

    @bh.kernel(cores=1)
    def bad_dyn_out(g, x):
      out = g.dram((2, 16, 16))
      out[g.param("pos", 0, 2)] = x[0].read().pack()
      return out
    with self.assertRaisesRegex(ValueError, "dynamic output write"): bad_dyn_out.lower(bh.Buffer((1, 16, 16)))

  def test_large_ring_credit_relocation_hazards_and_hoisting(self):
    from tinybh.autogen import cfg
    from tinybh.compiler.emit import Emitter
    from tinybh.compiler.ir import TX, MemRef, Row
    from tinybh.compiler.lower import pack_plan

    @bh.kernel(cores=1)
    def deep(g, x):
      out = g.dram(x)
      for i in g.loop(2051): out[i] = x[i].read(depth=2050).pack(dtypes.bf16)
      return out
    p = deep.lower(bh.Buffer((2051, 1, 16), dtypes.bf16))
    self.assertIn(2049, [o.arg.credits for o in p.ops if o.kind == "SYNC"])
    self.assertTrue(all(-2048 <= ins.imm < 2048 for s in p.assembly for ins in s if ins.op == "addi"))

    x = MemRef(0, "dst", (5,), dtypes.f32, rows=2)
    y = MemRef(1, "l1", (5,), dtypes.f32, rows=2, row_major=True)
    word = tt.SFPLOAD(lreg=3, format=tt.SfpuFormat.INT32_ALL, addr_mod=7, addr=63)
    load = TX(word, tt.SfpuMem.addr, Row(x, 2))
    for base in (16, 80, 0): self.assertEqual(load.bind(lambda _: base), word.replace(addr=base + 2))
    with self.assertRaisesRegex(ValueError, "does not fit"): load.bind(lambda _: -3)
    with self.assertRaisesRegex(TypeError, "repeated field"): tt.SFPLOAD(1, lreg=2)
    self.assertEqual([w.bind(lambda _: 16).value for w in pack_plan(x, y, False, start=1).body if isinstance(w, TX)], [1, 4, 1, 4])

    with self.assertRaisesRegex(ValueError, "PACR"): check_words([tt.PACR(flush=1)])
    with self.assertRaisesRegex(ValueError, "SFPNOP"): check_words([tt.SFPMAD(dest=1), tt.SFPSHFT2(src=1, dest=2, mode=3)])

    am = cfg.ADDR_MOD[2]
    emitter = object.__new__(Emitter)
    emitter.role = MATH
    def op_cfg(v): return (cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=v, dst_clear=1, fidelity_clear=v), ())
    emitter._op_cfg = op_cfg
    hoisted, forgotten, _ = emitter._config_split((0, 1), True)
    self.assertTrue({am.srca_clear, am.srcb_clear, am.dst_clear, am.fidelity_clear} <= forgotten)
    self.assertFalse(any(w.field in forgotten for w in hoisted))

  def test_guarded_ring_alias_and_read_ports(self):
    @bh.kernel(cores=1)
    def guarded(g, x):
      out = g.dram((2, 16, 16))
      for i in g.loop(4):
        with g.when(i % 2 == 0): out[i // 2] = x[i].read(depth=2).pack()
      return out
    p = guarded.lower(bh.Buffer((4, 16, 16)), to="place")
    slot = p.placement[next(o for o in p.ops if o.kind == "COPY").dst[0].id]
    self.assertEqual((slot.size, slot.index.arg), (2048, 0))

    pa = _activate.lower(*_act_args(11), to="place")
    syncs = [o.arg for o in pa.ops if o.kind == "SYNC"]
    self.assertFalse(any(s.reason == "alias" for s in syncs))
    self.assertTrue(any(s.credits == 1 for s in syncs))
    self.assertNotIn("clamp", pa.summary())
    maps = [o for o in pa.ops if o.kind == "SFPU"]
    self.assertEqual((len(maps), len(maps[0].arg.origins)), (1, 3))

    @bh.kernel(cores=4)
    def bad_shard(g, x):
      out = g.dram(x)
      for i in g.shard(11): out[i] = x[i + 1].read().pack()
      return out
    with self.assertRaisesRegex(IndexError, "axis 0"): bad_shard.lower(bh.Buffer((11, 16, 16)))

    @bh.kernel(cores=1)
    def read_only(g, x): return x.read()[:1].pack()
    @bh.kernel(cores=1)
    def read_heavy(g, a, b):
      out = g.dram(a)
      out[:] = (a.read() + b.read()).pack()
      return out
    @bh.kernel(cores=1)
    def balanced(g, x):
      out = g.dram(x)
      out[:] = x.read().pack()
      return out
    buf4 = bh.Buffer((4, 16, 16))
    self.assertTrue(read_only.lower(buf4).binary.flags & PROG_READ_PORTS)
    self.assertTrue(read_heavy.lower(buf4, buf4).binary.flags & PROG_READ_PORTS)
    self.assertFalse(balanced.lower(buf4).binary.flags & PROG_READ_PORTS)

  def test_raw_kernel_ten_and_noc(self):
    from tinybh.autogen import cfg

    @bh.raw_kernel(cores=1)
    def manual_demo(s, iters=2):
      b, n, u, m, p = s
      b.read(arg=0, to=0x16000, nbytes=512)
      b.signal(0x50A0, 1)
      u.wait(0x50A0, 1)
      u.cfg(cfg.UNPACK[0].base_addr[0](0x16000 // 16 - 1))
      u.tx(tt.SETADCZW(counters=tt.Adc.UNPACK0, mask=15), tt.UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1))
      with m.loop(iters):
        m.tx(tt.ZEROACC(mode=1, fp32=1), tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH),
             tt.SFPMAD(a=0, b=0, c=9, dest=0, mode=0), tt.SFPSHFT2(src=0, dest=1, mode=3))
      m.tx(tt.SEMPOST(sems=1))
      p.tx(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1))
      p.signal(0x50A8, 1)
      n.wait(0x50A8, 1)
      n.write(src=0x16200, arg=1, nbytes=512)

    program = manual_demo.compile()
    self.assertEqual((program.name, program.cores, program.ctrl), ("manual_demo", 1, 0xB0))
    tabs = {t["name"].split()[0]: t["src"] for t in disassemble(program.image)}
    for role, tok in (("BRISC", "FW_STREAM"), ("NCRISC", "FW_WAIT"), ("TRISC0", "UNPACR"), ("TRISC1", "SFPNOP"), ("TRISC2", "SEMGET")):
      self.assertIn(tok, tabs[role])
    stalls = [ln.strip() for ln in tabs["TRISC1"].splitlines() if "STALLWAIT" in ln]
    self.assertFalse(any(a == b for a, b in zip(stalls, stalls[1:])))

    @bh.raw_kernel(cores=1)
    def bad_brisc_ten(s): s.brisc.tx(tt.NOP())
    @bh.raw_kernel(cores=1)
    def bad_math_read(s): s.math.read(arg=0, to=0x16000, nbytes=512)
    with self.assertRaisesRegex(ValueError, "only TRISCs"): bad_brisc_ten.compile()
    with self.assertRaisesRegex(ValueError, "only BRISC/NCRISC"): bad_math_read.compile()

  def test_stream_patch_bounds(self):
    from tinybh.runtime.graph import _Stream

    dummy = type("DummyCard", (), {"workers": [(1, 2)], "timeline": type("M", (), {"addr": 0})()})()
    st = _Stream(dummy)
    st.mv = memoryview(bytearray(64))
    st.patches.append((32, "pos", "i", 0, (0, 15)))
    st.patch(1, {"pos": 15})
    for bad in (16, -1):
      with self.assertRaisesRegex(ValueError, "outside"): st.patch(1, {"pos": bad})

  def test_expression_alu_folds_and_step_unpack(self):
    from tinybh.compiler.ir import alu, node, param, val

    x = node("special", (), "id", 0, 31)
    self.assertIs(alu("select", 0, x, 1), val(1))
    self.assertIs(alu("select", 1, x, 1), x)
    self.assertIs(x + 1, x + 1)
    self.assertEqual((x % 3).vmax, 2)
    self.assertNotIn("select", _add.lower(*[bh.Buffer((12, 16, 16), dtypes.bf16)] * 2, to="trace").summary())

    px = param(0, "x", 0, 7)
    self.assertIs(px % 8, px)
    self.assertIs(px % 16, px)
    self.assertEqual((px % 4).op, "rem")
    py = param(0, "y", 0, 63)
    self.assertIs((py // 4) * 4 + (py % 4), py)
    self.assertIs((py % 4) + 4 * (py // 4), py)
    self.assertIs((py // 4) * 8 + (py % 4) * 2, py * 2)
    self.assertIs((py % 4) * 2 + 8 * (py // 4), py * 2)
    pz = param(0, "z", 0, 15)
    pred = pz < 8
    self.assertIs(~~pred, pred)
    self.assertIs((pz >= 8) ^ 1, pred)
    a, b = param(0, "a", 0, 3), param(1, "b", 4, 7)
    self.assertIs(a == a, val(1))
    self.assertIs(a != a, val(0))
    self.assertIs(a == b, val(0))
    self.assertIs(a != b, val(1))
    self.assertIs(1 * a, a)
    self.assertIs(alu("select", a < 2, b, b), b)
    self.assertIs(a & 3, a)
    self.assertIs(3 & a, a)
    self.assertIs(a & 0, val(0))
    self.assertIs(a | 0, a)
    self.assertIs(0 | a, a)
    self.assertIs(a ^ 0, a)
    self.assertIs(0 ^ a, a)

    @bh.kernel(cores=1)
    def narrowed(g, u, v):
      idx, out = g.param("idx", 0, 16), g.l1((1, 16, 16))
      with g.when(idx >= 8): out[0] = v[idx - 8].read()
      with g.otherwise(): out[0] = u[idx].read()
      return out
    self.assertTrue(narrowed.compile(bh.Buffer((8, 16, 16)), bh.Buffer((8, 16, 16))).image)

    @bh.kernel(cores=1)
    def gemm_step(g, u, w):
      k = g.range(16)
      return u[k // 4, k % 4].matmul(w[k], fidelity=2).sum(k).pack()
    prog = gemm_step.lower(bh.l1((4, 4, 16, 16), dtypes.bf16), bh.l1((16, 4, 16, 16), dtypes.bf16))
    self.assertTrue(any("hardware counters step" in n for ns in prog.notes[UNPACK].values() for n in ns))
    tr = gemm_step.lower(bh.l1((4, 4, 1, 16), dtypes.bf16), bh.l1((16, 4, 16, 16), dtypes.bf16), to="trace")
    self.assertEqual(next(o for o in tr.ops if o.kind == "UNPACK" and o.dst[0].space == "B").src[0].offset.op, "index")

  # --- Folded from test_authored.py ---

  def test_axis_movement_and_blocks(self):
    g = bh.Graph("bad", cores=1)
    src, local, k = g.input((4, 16, 16)), g.input(bh.l1((4, 16, 16))), g.range(4)
    for move in (lambda: src[k].read(), lambda: src[k].mcast(), lambda: local[k].send(to=(0, 0)),
                 lambda: local.gather(root=(0, 0), at=k, count=4), lambda: local[k].exchange(),
                 lambda: local.mcast(root=(0, k)), lambda: local[0].send(to=(0, 0), when=k < 2)):
      with self.assertRaisesRegex(ValueError, "lazy axis"): move()
    with self.assertRaisesRegex(ValueError, "lazy axis"): src[k] = local[0]
    with self.assertRaisesRegex(ValueError, "lazy axis"): src[0] = local[k] + 1

    spans = list(bh.Graph("peel", cores=1).blocks(23, 4, first=2, last=9))
    self.assertEqual([(s.length, s.first, s.last) for s in spans], [(2, True, False), (4, False, False), (9, False, True)])
    self.assertEqual((spans[0].start, spans[-1].start, spans[-1].stop), (0, 14, 23))

  def test_auto_split_pass_search_and_random_dags(self):
    kernel = bh.build_kernel(_split, bh.Buffer((16, 16), dtypes.f32), cores=1)
    self.roundtrip(kernel)
    self.assertFalse(any(isinstance(o.arg, Lanes) and o.arg.pinned for o in kernel.trace.ops))
    passes = [o for o in kernel.lower(to="select").ops if o.kind == "SFPU"]
    self.assertEqual(len(passes), 2)
    self.assertGreater(len(passes[0].dst), 1)
    g = bh.Graph("tables", cores=1)
    tbl = g.build(g.input(bh.l1((16, 16))).tanh(fast=True).sigmoid(fast=True).pack())
    self.roundtrip(tbl)
    self.assertEqual(sum(o.kind == "SFPU" for o in tbl.lower(to="select").ops), 2)

    def shared(g, src):
      y = src.read() * 2.0 + 1.0
      a, b = g.dram(src), g.dram(src)
      a[...], b[...] = y * y, y + 3.0
      return a, b
    sk = bh.build_kernel(shared, bh.Buffer((16, 16), dtypes.f32), cores=1)
    self.assertEqual(self.roundtrip(sk).count(" pass=0"), 4)
    (one,) = [o for o in sk.lower(to="select").ops if o.kind == "SFPU"]
    self.assertEqual(len(one.dst), 2)
    lane_ids = [i for i, o in enumerate(sk.trace.ops) if isinstance(o.arg, Lanes) and o.arg.group == 0]
    def retag(idxs):
      return replace(sk.trace, ops=tuple(replace(o, arg=replace(o.arg, group=5)) if i in idxs else o for i, o in enumerate(sk.trace.ops)))
    retagged = [o for o in retag({lane_ids[0]}).lower(to="select").ops if o.kind == "SFPU"]
    self.assertEqual([len(o.dst) for o in retagged], [1, 2])
    self.assertGreater(sum(map(pass_cost, retagged)), pass_cost(one))
    with self.assertRaisesRegex(SFPUError, "each need a result of another"): retag({lane_ids[1]}).lower(to="select")

    for seed in range(30):
      faces, ops, outputs = (1, 2, 3)[seed % 3], 6 + seed, 1 + seed % 4
      with self.subTest(seed=seed):
        args = [bh.Buffer((faces, 16, 16), dtypes.f32) for _ in range(2)]
        self.assertTrue(bh.build_kernel(_dag_kernel, *args, cores=1, seed=seed, ops=ops, outputs=outputs).lower().binary.image)

  def test_auto_spill_and_loop_invariants(self):
    for n in (8, 16, 17):
      kernel = bh.build_kernel(_spill, bh.Buffer((n, 16, 16), dtypes.f32), cores=1)
      self.roundtrip(kernel)
      notes = [s for s in kernel.trace.lowering_notes if "auto-spilled" in s]
      self.assertEqual(bool(notes), n > 16)
      with redirect_stdout(io.StringIO()) as report: kernel.explain()
      for note in notes: self.assertIn(note, report.getvalue())
      spills = [o.dst[0] for o in kernel.trace.ops if o.kind == "PACK"][:-1]
      self.assertEqual(len(notes), len(spills))
      for x in spills:
        self.assertEqual((x.dtype, x.depth), (dtypes.f32, 1))
        self.assertTrue(any(o.kind == "UNPACK" and o.src[0] is x for o in kernel.trace.ops))
      self.assertEqual(bh.check(kernel, lambda x: (x + 1).sum(axis=0)).verdict, bh.EQUAL)

    g = bh.Graph("invariants", cores=1)
    values = [(x + 1).eval() for x in g.input(bh.l1((17, 16, 16)))]
    for _, carry in g.loop(4, carry=dict(total=bh.zeros((16, 16)))): carry.next(total=carry.total + sum(values))
    inv = g.build(carry.total.pack())
    self.roundtrip(inv)
    self.assertTrue(any(o.kind == "UNPACK" and o.scope for o in inv.trace.ops))
    self.assertEqual(bh.check(inv, lambda x: (x + 1).sum(axis=0) * 4).verdict, bh.EQUAL)

  def test_dead_math_l1_versions_and_math_api(self):
    def dead(g, src):
      x = src.read()
      _ = (x * 3.0).exp() + x.sum(over=bh.cols).bcast(col=0)
      out = g.dram(src)
      out[...] = (x + 1.0) * (x + 1.0)
      return out
    dk = bh.build_kernel(dead, bh.Buffer((16, 16), dtypes.f32), cores=1)
    self.roundtrip(dk)
    self.assertEqual([o.kind for o in dk.trace.ops], ["COPY", "UNPACK", "SFPU", "SFPU", "PACK", "COPY"])
    self.assertEqual(bh.check(dk, lambda x: (x + 1) * (x + 1)).verdict, bh.EQUAL)

    def versions(g, x):
      buf = g.l1(x)
      buf[...] = x * 2.0
      before = buf * 3.0
      buf[...] = x + 1.0
      out = g.dram(x)
      out[...] = before + buf * 3.0
      return out
    vk = bh.build_kernel(versions, bh.l1((16, 16)), cores=1)
    self.roundtrip(vk)
    self.assertEqual(bh.check(vk, lambda x: x * 6 + (x + 1) * 3).verdict, bh.EQUAL)

    one, row, col = bh.full((16, 16), 1.0), bh.lane_row(), bh.lane_col()
    g = bh.Graph("api", cores=1)
    x, out = g.input(bh.l1((16, 16))), g.dram((2, 16, 16))
    for i in g.loop(2): out[i] = ((i % 2 == 0) & (row < col)).where(x * 2.0, one)
    ak = g.build(out)
    self.roundtrip(ak)
    def ref(v):
      upper = (Tensor.arange(16)[:, None] < Tensor.arange(16)[None, :]).where(v * 2.0, 1.0)
      return Tensor.stack(upper, upper * 0.0 + 1.0)
    self.assertEqual(bh.check(ak, ref).verdict, bh.EQUAL)
    for name in ("where", "mma", "elwadd", "elwsub", "elwmul", "zeros", "full", "splat", "stack", "lane", "lane_row", "lane_col", "sfpu"):
      self.assertFalse(hasattr(g, name), name)
    with self.assertRaisesRegex(TypeError, "matmul multiplies L1"): (x + 1.0) @ x
    with self.assertRaisesRegex(TypeError, "in no graph"): one.pack()

  def test_constants_fpu_errors_and_accumulate_error(self):
    def scaled(g, x):
      inv = bh.const(1 / 127, "inv_scale")
      return ((x * inv + 0.1) * inv * 0.3333333333333333 + 1.234567891234567).maximum(1e-8).pack()
    kernel = bh.build_kernel(scaled, bh.l1((16, 16)), cores=1)
    text = self.roundtrip(kernel)
    self.assertIn("consts (inv_scale = f32(1/127))", text)
    self.assertEqual(text.count("x0:f32 * inv_scale"), 2)
    for lit in ("f32(0.1)", "f32(1/3)", "f32(1.2345679)", "f32(1e-08)"): self.assertIn(lit, text)
    self.assertNotIn("0.0078", text)
    def plain(g, x): return ((x * (1 / 127) + 0.1) * (1 / 127) * 0.3333333333333333 + 1.234567891234567).maximum(1e-8).pack()
    self.assertEqual(replace(bh.build_kernel(plain, bh.l1((16, 16)), cores=1).lower().binary, name="scaled"), kernel.lower().binary)
    self.assertEqual(bh.check(kernel, lambda x: ((x * (1 / 127) + 0.1) * (1 / 127) * (1 / 3) + 1.234567891234567).maximum(1e-8)).verdict, bh.EQUAL)
    def clash(g, x): return (x * bh.const(2.0, "k") + bh.const(3.0, "k")).pack()
    with self.assertRaisesRegex(ValueError, "two constants are named k"):
      print_uir(bh.build_kernel(clash, bh.l1((16, 16)), cores=1).lower(to="trace"))
    for name in ("x0", "t3", "f32", "where", "not a name"):
      with self.assertRaisesRegex(ValueError, "cannot name a constant"): bh.const(1.0, name)

    g = bh.Graph("errors", cores=1)
    a, b = g.l1((4, 16, 16), dtypes.bf16), g.l1((4, 16, 16), dtypes.bf16)
    with self.assertRaisesRegex(ValueError, "the left one"): a.elwsub(b.T)
    with self.assertRaisesRegex(ValueError, "one operand"): a.T.elwmul(b.T)
    with self.assertRaisesRegex(TypeError, "pack math operands first"): (a + 1.0).elwmul(b)
    with self.assertRaisesRegex(ValueError, "matching full faces"): a.elwmul(g.l1((2, 16, 16), dtypes.bf16))
    with self.assertRaisesRegex(ValueError, "FP16 Pack_L1_Acc"): g.l1((16, 16), dtypes.f16)[...] += bh.zeros((16, 16))

  def test_param_bounds_launch_scalars_and_optional_input(self):
    def pick(g, x, ids, *, shift=0):
      p, q, r, free = g.param("p"), g.param("q", 2, 100), g.param("r"), g.param("free")
      out = g.dram(x[:4])
      out[0], out[1] = x[p + shift].read(), x[q].read()
      out[2] = x[ids.read().scalar(0)].read() + bh.splat(free, x.shape[1:]).cast(dtypes.f32)
      for i in g.loop(2): out[3] = x[2 * (i + 2) - r].read()
      return out

    x, ids = bh.Buffer((8, 16, 16)), bh.Buffer((1, 16, 16), dtypes.i32)
    for shift in (0, 3, -2):
      tr = bh.build_kernel(pick, x, ids, cores=1, shift=shift).trace
      self.assertEqual(tr.params, (("p", -shift, 7 - shift), ("q", 2, 7), ("r", -1, 4), ("free", -(1 << 31), (1 << 31) - 1)))
      clamps = {id(v): v for o in tr.ops for m in (*o.src, *o.dst) for v in authored_ir._walk(m.offset) if v.op == "clamp"}
      self.assertEqual([load_refs(v) != () for v in clamps.values()], [True])
    with self.assertRaisesRegex(IndexError, r"p needs \[0, 8\).*bh.kernel"):
      g = bh.Graph("direct", cores=1)
      inp = g.input(bh.Buffer((8, 16, 16)))
      out = g.dram(inp[0])
      out[...] = inp[g.param("p")].read()
      g.build(out)
    g = bh.Graph("modulo", cores=1)
    with self.assertRaisesRegex(IndexError, "outside"): g.input(bh.Buffer((8, 16, 16)))[g.param("p", 0) % 16]

    with self.assertRaisesRegex(ValueError, "outside control flow"):
      g = bh.Graph("late", cores=1)
      for _ in g.loop(2): g.param("n", 0, 4)
    with self.assertRaisesRegex(ValueError, "empty param"): bh.Graph("empty", cores=1).param("n", 3, 3)

    def maybe_bias(g, v, bias):
      out = g.dram(v)
      out[...] = v.read() if bias is None else v.read() + bias.read()
      return out
    k, bx = bh.kernel(maybe_bias, cores=1), bh.Buffer((16, 16))
    plain, biased = k.build(bx, None), k.build(bx, bx)
    self.assertEqual((len(plain.trace.inputs), len(biased.trace.inputs)), (1, 2))
    self.assertEqual(plain.lower(bx, None).binary, k.lower(bx, None).binary)
    self.assertEqual(bh.check(plain, lambda v: v).verdict, bh.EQUAL)
    self.assertEqual(bh.check(k, lambda v, b: v + b, bx, bx).verdict, bh.EQUAL)
    with self.assertRaisesRegex(TypeError, "expected 1 input"): plain.lower(bx, bx)

  # --- Folded from test_frontend.py ---

  def test_frontend_invariants(self):
    @bh.kernel(cores=1)
    def shrink(g, x):
      out = g.dram(x)
      out[...] = x.read()
      return out[0]
    with self.assertRaises(ValueError): shrink.lower(bh.Buffer((2, 16, 16)), to="trace")

    @bh.kernel(cores=1)
    def fill(g, x, out):
      bh.zeros((16, 16)).pack(to=x)
      out[...] = x
    p = fill.lower(bh.l1((1, 16, 16)), bh.Buffer((1, 16, 16)), to="place")
    self.assertTrue(any(o.kind == "SYNC" and (o.arg.src, o.arg.dst) == (PACK, NCRISC) for o in p.ops), p.ops)

    @bh.kernel(cores=4)
    def bcast(g, x): return x.multicast(root=(g.core.x, 0), to=g.core.col)
    group = next(o.arg for o in bcast.lower(bh.Buffer((1, 16, 16)), grid=bh.P150, to="trace").ops if o.kind == "COPY")
    self.assertEqual(group.peers.evaluate({("special", "x"): 0, ("special", "y"): 0, ("special", "id"): 0}), 3)

    @bh.kernel(cores=1)
    def snap(g, out):
      old = g.eval(bh.zeros((16, 16)))
      for _, s in g.loop(3, carry=dict(acc=old)): s.next(acc=s.acc + (old + 1.))
      out[...] = s.acc
    pt = snap.lower(bh.Buffer((1, 16, 16)), to="trace")
    self.assertEqual(next(o for o in pt.ops if o.kind == "SFPU" and o.scope).src[0].scope, ())

    @bh.kernel(cores=1)
    def bad_branch(g, x, *, gap):
      n = g.param("n", 0, 4)
      with g.when(n < 2): v = g.eval(x[0])
      if gap:
        g.eval(x[1])
        with g.otherwise(): g.eval(x[1])
      return v.pack()
    for gap in (True, False):
      with self.assertRaises(ValueError): bad_branch.specialize(gap=gap).lower(bh.l1((2, 16, 16)), to="trace")

  def test_read_depth_scratch_lifetime_and_source_tokens(self):
    @bh.kernel(cores=1)
    def stream(g, x, *, depth=None):
      scratch = g.l1((16, 16))
      for j in range(2):
        for i in g.loop(8): x[j, i].read(depth=depth).pack(to=scratch)
      x[0, 0] = scratch

    def depths(p): return [p.placement[o.dst[0].id].depth for o in p.ops if o.kind == "COPY" and o.arg == "read"]

    card = type("Card", (), {"grid": bh.P150, "l1_limits": (L1_END, DATA_BASE)})()
    x = bh.Buffer((2, 8, 16, 16), mem=bh.Mem(card, 0, 16384, "dram"))
    self.assertEqual(depths(stream.lower(x)), [8, 8])
    graph = bh.CommandGraph()
    self.assertIsNone(stream.enqueue(graph, x))
    self.assertEqual(graph.ops[0].writes, (x.mem,))
    card.l1_limits = (DATA_BASE + 3 * 1024,)
    small = stream.lower(x)
    self.assertEqual(depths(small), [2, 2])
    self.assertLessEqual(small.binary.l1_end, card.l1_limits[0])
    with patch("tinybh.runtime.graph.CompiledGraph") as compiled:
      graph.compile()
      op = compiled.call_args.args[0][0]
      self.assertEqual((op.payload[0], depths(compiled.call_args.kwargs["kernels"][op.payload[0].pid])), (small.binary, [2, 2]))
    with self.assertRaises(L1Overflow): stream.specialize(depth=3).lower(x)
    card.l1_limits = (DATA_BASE + 2 * 1024,)
    with self.assertRaisesRegex(L1Overflow, "depth=1"): stream.lower(x)
    self.assertEqual(depths(stream.specialize(depth=1).lower(x)), [1, 1])

    @bh.kernel(cores=1)
    def loop_scratch(g, v):
      out, buf = g.dram((4, 16, 16)), g.l1((4, 16, 16))
      for i in g.loop(4): (v[i].read(depth=1) + 1.).pack(to=buf[i])
      out[...] = buf
      return out
    tr = loop_scratch.lower(bh.Buffer((4, 16, 16)), to="trace")
    need = DATA_BASE + 5 * 1024
    pl = replace(tr, l1_limit=need).lower(to="place")
    buf_s = pl.placement[tr.scratch[0].id]
    tile_s = pl.placement[next(o.dst[0].id for o in pl.ops if o.kind == "COPY" and o.arg == "read")]
    self.assertEqual((buf_s.size, tile_s.size), (4096, 1024))
    self.assertFalse(buf_s.at < tile_s.end and tile_s.at < buf_s.end)
    with self.assertRaises(L1Overflow): replace(tr, l1_limit=need - 64).lower(to="place")

    @bh.kernel(cores=1)
    def mm(g, a):
      i = g.range(2)
      return (a[i] @ a[0]).sum(i).pack()
    pt = mm.lower(bh.l1((2, 16, 16), dtypes.bf16), to="trace")
    unpack = next(o for o in pt.ops if o.kind == "UNPACK")
    start = next(o for o in pt.ops if o.kind == "RANGE")
    for msg, extra in (("holds one token", [unpack, unpack]), ("nothing consumes", [unpack]), ("loop or branch", [unpack, start])):
      ops = extra if msg == "nothing consumes" else extra + [o for o in pt.ops if o.kind == "FPU"]
      with self.assertRaisesRegex(ValueError, rf"test_compiler\.py:\d+: .*{msg}"):
        replace(pt, ops=tuple(replace(o, id=i) for i, o in enumerate(ops))).lower("select")

  # --- Folded from test_primitives.py ---

  def test_primitive_negative_checks(self):
    @bh.kernel(cores=4)
    def pipe(g, x):
      out, middle = g.dram(x), g.core[1:3]
      feed = g.channel((16, 16), x.dtype, depth=3, src=0, dst=middle)
      done = g.channel((16, 16), x.dtype, depth=3, src=middle, dst=3)
      with g.role(0):
        for i in g.loop(x.shape[0]): feed.push(x[i].read(), to=1 + i % 2)
      with g.role(middle) as rank:
        for i in g.loop(x.shape[0] // 2): done.push((feed.pop() + bh.splat(rank, (16, 16)).cast(dtypes.f32)).pack())
      with g.role(3):
        for i in g.loop(x.shape[0]): out[i] = done.pop(from_=1 + i % 2)
      return out
    with self.assertRaisesRegex(ValueError, "unmatched"): pipe.lower(bh.Buffer((51, 16, 16)))

    def broken_chan(g, x, *, how):
      y = g.dram(x)
      if how == "dynamic": p = g.param("p", 0, 2)
      a = g.channel((16, 16), depth=1, src=0, dst=1)
      b = g.channel((16, 16), depth=1, src=1 if how == "cycle" else 0, dst=0 if how == "cycle" else 1)
      with g.role(0):
        data = x.read()
        a.push(data, to=0 if how == "peer" else None)
        if how == "order": a.push(data)
        if how == "dynamic":
          with g.when(p): a.push(data)
        b.push(data)
      with g.role(1):
        b.pop()
        y[...] = a.pop()
        if how == "order": a.pop()
      return y
    for how, err in (("cycle", "cyclic"), ("order", "deadlock"), ("peer", "roles"), ("dynamic", "static")):
      with self.assertRaisesRegex(ValueError, err): bh.kernel(broken_chan, cores=2, how=how).lower(bh.Buffer((16, 16)))
    with self.assertRaisesRegex(TypeError, "dtype"): bh.kernel(broken_chan, cores=2, how="dtype").lower(bh.Buffer((16, 16), dtypes.bf16))

    def bad_peer(g, x, *, how):
      w = g.l1((16, 16), shared=True)
      w[...] = x.read()
      if how != "unpublished": g.barrier()
      if how == "read-only": w[...] = x.read()
      return w.remote_read(5)
    for how, err in (("read-only", "read-only"), ("unpublished", "published"), ("outside", "inside")):
      with self.assertRaisesRegex(ValueError, err): bh.kernel(bad_peer, cores=4, how=how).lower(bh.Buffer((16, 16)))

    g = bh.Graph("bad", cores=1)
    with self.assertRaisesRegex(ValueError, "max_trips"): g.while_loop(True, max_trips=g.core.id)
    with self.assertRaises(TypeError): g.l1((16, 16)).store_l1(0, 1)
    with self.assertRaises(IndexError): g.l1((16, 16), dtypes.i32).store_l1(256, 1)

    @bh.kernel(cores=1)
    def stale(g, x):
      for _, s in g.loop(5, carry=dict(a=1)):
        inside = s.a
        s.next(a=s.a + 1)
      return x[inside].read()
    @bh.kernel(cores=1)
    def racy(g, x):
      for _ in g.while_loop(x.scalar(), max_trips=8): x.store_l1(0, 0)
    with self.assertRaisesRegex(ValueError, "escapes"): stale.lower(bh.Buffer((8, 16, 16)))
    with self.assertRaisesRegex(ValueError, "condition reads"): racy.lower(bh.l1((16, 16), dtypes.i32))

    @bh.kernel(cores=1)
    def shuf(g, data, *, op, args=()): return getattr(data.read(), op)(*args).pack()
    with self.assertRaises(ValueError): shuf.specialize(op="sort_step", args=(8, 4)).lower(bh.Buffer((3, 16, 16)))
    with self.assertRaises(TypeError): shuf.specialize(op="sort").lower(bh.Buffer((3, 16, 16), dtypes.i32))

  # --- Folded from test_uir.py ---

  def test_print_uir_options_and_inf(self):
    p = _activate.lower(*_act_args(7), to="trace")
    moved = replace(p, ops=tuple(replace(o, origin="/other/kernel.py:42" if o.id else "generated") for o in p.ops))
    self.assertNotEqual(print_uir(p), print_uir(moved))
    text = print_uir(p, origins=False)
    self.assertEqual(text, print_uir(moved, origins=False))
    self.assertNotIn("source ", text)
    self.assertNotIn("@", text)
    with self.assertRaisesRegex(ValueError, "trace"): print_uir(p.lower("select"))
    op = next(o for o in p.ops if isinstance(o.arg, Lanes) and not isinstance(o.arg.fn, str))
    inf_val = sf.LConst(struct.unpack(">f", (0x7F800000).to_bytes(4, "big"))[0])
    self.assertTrue(print_uir(replace(p, ops=tuple(replace(op, arg=Lanes(inf_val, True)) if o is op else o for o in p.ops))))


# --- Folded from test_kernel_cache.py ---

def _cache_factory(scale):
  @bh.kernel(cores=1)
  def scaled(g, x): return (x * scale).pack()
  return scaled.build(bh.l1((1, 16, 16)))


class TestKernelCache(unittest.TestCase):
  def setUp(self):
    self.folder = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(compiler, "CACHE_DIR", self.folder))
    self.enterContext(patch.object(compiler, "_images", {}))
    self.enterContext(bh.Context(TT_KERNEL_CACHE=1, VIZ=0))

  def test_identical_trace(self):
    @bh.kernel(cores=1)
    def renamed(g, x): return (x * 2.0).pack()
    first = _cache_factory(2.0).lower()
    with patch.object(select, "select", side_effect=AssertionError):
      self.assertEqual(_cache_factory(2.0).compile().image, first.binary.image)
      second = renamed.lower(bh.l1((1, 16, 16)))
      self.assertEqual((second.binary.name, second.binary.image, second.outputs[0].signature),
                       ("renamed", first.binary.image, first.outputs[0].signature))
    with patch("tinybh.compiler.emit.emit", side_effect=AssertionError):
      self.assertNotEqual(first.ops[0].origin, second.ops[0].origin)
    self.assertEqual((second.assembly, repr(second.ops)), (first.assembly, repr(first.ops)))

  def test_incremental(self):
    factor = 2.0
    def helper(x): return x * factor
    @bh.kernel(cores=1)
    def scaled(g, x): return helper(x).pack()
    stable = _cache_factory(7.0)
    with patch.object(select, "select", wraps=select.select) as lower:
      a, b = scaled.compile(bh.l1((1, 16, 16))), stable.compile()
      factor = 3.0
      self.assertNotEqual(scaled.compile(bh.l1((1, 16, 16))).image, a.image)
      self.assertEqual(stable.compile().image, b.image)
      factor = 2.0
      self.assertEqual(scaled.compile(bh.l1((1, 16, 16))).image, a.image)
      self.assertEqual(lower.call_count, 3)
      with bh.Context(TT_KERNEL_CACHE=0):
        stable.compile()
        stable.compile()
      self.assertEqual(lower.call_count, 5)

  def test_specialization(self):
    @bh.kernel(cores=1)
    def indexed(g, x):
      out = g.dram((1, 16, 16))
      out[0] = x[g.param("pos", 0, 8)].read()
      return out
    with patch.object(select, "select", wraps=select.select) as lower:
      first = indexed.lower(bh.Buffer((8, 16, 16)), pos=1)
      self.assertIs(first, indexed.lower(bh.Buffer((8, 16, 16)), pos=6))
      indexed.lower(bh.Buffer((8, 16, 16)), pos=bh.Param("pos", "i", bounds=(0, 3)))
      indexed.lower(bh.Buffer((8, 16, 16)), pos=1, grid=bh.P100)
      self.assertEqual(lower.call_count, 3)

  def test_unwritable_cache(self):
    with patch.object(compiler, "_write", side_effect=PermissionError):
      image = _cache_factory(2.0).compile().image
    self.assertEqual(image, _cache_factory(2.0).compile().image)

  def test_disk_and_corruption(self):
    image = _cache_factory(3.0).compile().image
    compiler._images.clear()
    with patch.object(select, "select", side_effect=AssertionError):
      self.assertEqual(_cache_factory(3.0).compile().image, image)
    compiler._images.clear()
    path, = (Path(self.folder) / "kernels").iterdir()
    path.write_bytes(b"short")
    self.assertEqual(_cache_factory(3.0).compile().image, image)
    self.assertGreater(path.stat().st_size, len(image))


if __name__ == "__main__":
  unittest.main()
