"""Compiler IR, authored lowering, pass search, spilling, frontend invariants, UIR, and kernel cache tests."""
from __future__ import annotations

import io
import struct
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

import tinybh as bh
from tinybh import compiler, dtypes
from tinybh.autogen import cfg, tensix as tt
from tinybh.compiler import authored as authored_ir, lower as select, sfpu as sf
from tinybh.compiler.authored import Graph, build_kernel, lower_authored
from tinybh.compiler.emit import Emitter, check_words
from tinybh.compiler.ir import BRISC, MATH, NCRISC, PACK, UNPACK, Lanes, MemRef, Row, Scalar, TX, Val, alu, load_refs, node, op_load_refs, param, val
from tinybh.compiler.lower import pack_plan, pass_cost
from tinybh.compiler.sfpu import SFPUError
from tinybh.compiler.uir import print_uir
from tinybh.helpers import Context
from tinybh.runtime import Card, Mem, P100, P100A, P150, Queue, cluster, get_card
from tinybh.runtime.abi import DATA_BASE, L1_END, L1Overflow, PROG_READ_PORTS
from tinybh.runtime.graph import _Stream
from tinybh.sim.graph import encode
from tinybh.tools.disasm import disassemble
from tinybh.verify import Tensor, check


def _act_args(n): return bh.Buffer((n, 16, 16), dtypes.bf16), bh.Buffer((1, 16, 16))


@bh.kernel(cores=4)
def _activate(g, x, bias):
  out, b = g.dram(x), bias.read()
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
  values = [(v + 1)._pin() for v in src.read()]
  total = values[0]
  for v in values[1:]: total = (total + v)._pin()
  out = g.dram(total)
  out[...] = total
  return out


def _roundtrip(kernel):
  tr = kernel.lower(to="trace")
  text = print_uir(tr, origins=False)
  assert print_uir(lower_authored(kernel.authored), origins=False) == text
  return text


class TestCompiler:
  def test_device_workers(self):
    cards = [object.__new__(Card) for _ in range(2)]
    with patch.dict(cluster._cards, enumerate(cards)):
      for i, (grid, count) in enumerate(((P150, P150.workers), (P100A, P100A.workers))):
        cards[i].grid = grid
        dev = get_card(i)
        dev.l1_allocs, dev._l1_limits, dev.workers = {}, None, tuple(range(count))
        assert len(dev.all) == count

        @bh.kernel(cores=dev.all)
        def identity(g, x): return x.mcast(to=g.core.all)

        p = identity.lower(bh.Buffer((1, 16, 16)))
        assert (p.grid, p.binary.cores, p.ops[0].arg.peers.arg, p.outputs[0].space) == (grid, count, count - 1, "L1")
        with patch.object(dev, "alloc_l1", return_value=Mem(dev, 0, 1024, "l1")) as alloc:
          buf = bh.Buffer.l1(bh.Buffer((1, 16, 16), dtypes.f32), cores=dev.all)
          alloc.assert_called_once_with(1024, (1 << count) - 1)
          assert buf.card is dev

      x = bh.Buffer((1, 16, 16), mem=Mem(cards[0], 0, 1024, "dram"))
      with pytest.raises(ValueError, match="share a device"): identity.lower(x)
      with pytest.raises(ValueError, match="grid"): identity.lower(bh.Buffer((1, 16, 16)), grid=P150)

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
    assert (local.space, local.dtype, remote.space) == ("L1", dtypes.bf16, "DRAM")
    assert (p.placement[local.id].output, p.placement[local.id].size) == (local.id, 3 * 512)
    assert (sum(o.kind == "PACK" for o in p.ops), sum(o.kind == "DMA" for o in p.ops)) == (2, 2)

  @pytest.mark.parametrize("mode,msg", [("read", "unwritten"), ("shape", "mismatch"), ("empty", "unwritten"), ("alias", "once")])
  def test_buffer_results_errors(self, mode, msg):
    @bh.kernel(cores=1)
    def bad(g, x, *, mode):
      out = g.l1(x.shape)
      if mode == "alias": return out, x.pack(to=out[0])
      if mode == "read": out.pack(to=out)
      if mode == "shape": bh.zeros((2, 16, 16)).pack(to=out)
      return out
    with pytest.raises((TypeError, ValueError), match=msg):
      bad.specialize(mode=mode).lower(bh.Buffer((1, 16, 16), l1=True))

  def test_shared_init_captured_zero_and_invalid_update(self):
    @bh.kernel(cores=1)
    def shared(g, x):
      v = g._dst(x.read())[0]
      for _, s in g.loop(2, carry=dict(a=v, b=v)): s.next(a=s.a + s.a, b=s.b)
      out = g.dram((2, 16, 16))
      out[0], out[1] = s.a, s.b
      return out

    p = shared.lower(bh.Buffer((1, 16, 16)), to="place")
    a, b = next(o.dst for o in p.ops if o.kind == "RANGE")
    assert p.placement[a.id].at != p.placement[b.id].at
    p.lower()

    @bh.kernel(cores=1)
    def captured(g, x):
      zero, out = g._dst(bh.zeros((16, 16))), g.dram((2, 16, 16))
      for i in g.loop(2):
        tile = x[0].read()
        for _, s in g.loop(1, carry=dict(acc=zero)): s.next(acc=s.acc + tile @ tile)
        out[i] = s.acc
      return out
    assert "zeroacc" not in [o.arg.kind for o in captured.lower(bh.Buffer((1, 16, 16), dtypes.bf16)).ops if o.kind == "SFPU"]

    @bh.kernel(cores=1)
    def bad_update(g):
      for _, s in g.loop(3, carry=dict(acc=bh.zeros((1, 16, 16)))): s.next(acc=bh.zeros((2, 16, 16)))
      return s.acc.pack()
    with pytest.raises((TypeError, ValueError), match="shape"): bad_update.lower()

  def test_coverage_dense_shard_and_symbolic_compile(self):
    for n in (1, 3, 4, 11): _add.compile(*[bh.Buffer((n, 16, 16), dtypes.bf16)] * 2)

    @bh.kernel(cores=2)
    def dup(g, x):
      out = g.dram(x)
      out[0] = x[0].read()
      return out
    with pytest.raises(ValueError, match="duplicate"): dup.compile(bh.Buffer((1, 16, 16)))

    def trace_len(n):
      x = bh.Buffer((n, 16, 16), dtypes.bf16)
      return len(_add.lower(x, x, to="trace").ops)
    assert trace_len(1_000_000) == trace_len(4)

    @bh.kernel(cores=1)
    def transpose(g, x):
      out = g.dram(x)
      for i in g.loop(x.shape[0]):
        for j in g.loop(x.shape[1]): out[j, i] = x[i, j].read()
      return out
    with patch.object(Val, "evaluate", side_effect=AssertionError):
      small = transpose.lower(bh.Buffer((4, 4, 16, 16)))
      large = transpose.lower(bh.Buffer((1024, 1024, 16, 16)))
    assert len(small.ops) == len(large.ops)

  def test_scalar_region_inputs_and_splat(self):
    @bh.kernel(cores=1)
    def guarded(g, x, y): return x.read().scalar().where(y + 1., y).pack()
    p = guarded.lower(bh.Buffer((1, 16, 16), dtypes.i32), bh.Buffer((1, 16, 16), l1=True))
    before = p.ops[:next(i for i, o in enumerate(p.ops) if o.kind == "IF")]
    assert {(o.arg.src, o.arg.dst) for o in before if o.kind == "SYNC"} == {(BRISC, UNPACK), (BRISC, MATH)}

    @bh.kernel(cores=1)
    def load(g, x): return bh.splat(x.read().scalar(3).clamp(0, 15) + 1, shape=(2, 8, 16)).pack(to=g.l1((2, 8, 16), dtypes.i32))
    tr = load.lower(bh.Buffer((1, 16), dtypes.i32), to="trace")
    assert isinstance(tr.ops[1].arg, Scalar)
    assert op_load_refs(tr.ops[1]) == tr.ops[0].dst
    p = tr.lower()
    assert (p.outputs[0].dtype, p.outputs[0].shape) == (dtypes.i32, (2, 8, 16))
    assert (p.ops[1].kind, p.ops[1].arg.src, p.ops[1].arg.dst) == ("SYNC", BRISC, MATH)
    assert op_load_refs(p.ops[2]) == p.ops[0].dst
    assert not p.precision().unknowns
    nodes, _, _, edges, _, features = encode(p)
    assert np.isfinite(nodes).all()
    assert features[19] == 1
    assert (2, 0, 0) in map(tuple, edges)

    @bh.kernel(cores=1)
    def escaped_loop(g):
      for i in g.loop(3): pass
      return bh.splat(i).pack(to=g.l1((1, 16), dtypes.i32))
    with pytest.raises(ValueError, match="escapes its loop"): escaped_loop.lower()

    @bh.kernel(cores=1)
    def escaped_load(g, x):
      for _ in g.loop(3): v = x.read().scalar()
      return bh.splat(v).pack(to=g.l1((1, 16), dtypes.i32))
    with pytest.raises(ValueError, match="escapes its region"): escaped_load.lower(bh.Buffer((1, 16), dtypes.i32))

  def test_scope_bounds_and_correctness_regressions(self):
    @bh.kernel(cores=1)
    def leak(g):
      for _ in g.loop(4): v = g._dst(bh.zeros((16, 16)))
      v.pack()
    with pytest.raises(ValueError, match="escapes"): leak.lower()

    @bh.kernel(cores=1)
    def oob(g, x): x[1].read()
    with pytest.raises(IndexError, match="axis 0"): oob.lower(bh.Buffer((1, 16, 16)))

    c = node("special", (), "id", 5, 9).clamp(0, 3)
    assert (c.vmin, c.vmax) == (3, 3)

    @bh.kernel(cores=1)
    def bad_cond_loop(g, x):
      out = g.dram((1, 16, 16))
      for i in g.loop(3):
        with g.when(i == 1): x[i + 1].read()
      out[0] = x[0].read().pack()
      return out
    with pytest.raises(IndexError, match="axis 0"): bad_cond_loop.lower(bh.Buffer((2, 16, 16)))

    @bh.kernel(cores=1)
    def bad_dyn_out(g, x):
      out = g.dram((2, 16, 16))
      out[g.param("pos", 0, 2)] = x[0].read().pack()
      return out
    with pytest.raises(ValueError, match="dynamic output write"): bad_dyn_out.lower(bh.Buffer((1, 16, 16)))

  def test_large_ring_credit_relocation_hazards_and_hoisting(self):
    @bh.kernel(cores=1)
    def deep(g, x):
      out = g.dram(x)
      for i in g.loop(2051): out[i] = x[i].read(depth=2050).pack(dtypes.bf16)
      return out
    p = deep.lower(bh.Buffer((2051, 1, 16), dtypes.bf16))
    assert 2049 in [o.arg.credits for o in p.ops if o.kind == "SYNC"]
    assert all(-2048 <= ins.imm < 2048 for s in p.assembly for ins in s if ins.op == "addi")

    x = MemRef(0, "dst", (5,), dtypes.f32, rows=2)
    y = MemRef(1, "l1", (5,), dtypes.f32, rows=2, row_major=True)
    word = tt.SFPLOAD(lreg=3, format=tt.SfpuFormat.INT32_ALL, addr_mod=7, addr=63)
    load = TX(word, tt.SfpuMem.addr, Row(x, 2))
    for base in (16, 80, 0): assert load.bind(lambda _: base) == word.replace(addr=base + 2)
    with pytest.raises(ValueError, match="does not fit"): load.bind(lambda _: -3)
    with pytest.raises(TypeError, match="repeated field"): tt.SFPLOAD(1, lreg=2)
    assert [w.bind(lambda _: 16).value for w in pack_plan(x, y, False, start=1).body if isinstance(w, TX)] == [1, 4, 1, 4]

    with pytest.raises(ValueError, match="PACR"): check_words([tt.PACR(flush=1)])
    with pytest.raises(ValueError, match="SFPNOP"): check_words([tt.SFPMAD(dest=1), tt.SFPSHFT2(src=1, dest=2, mode=3)])

    am = cfg.ADDR_MOD[2]
    emitter = object.__new__(Emitter)
    emitter.role = MATH
    def op_cfg(v): return (cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=v, dst_clear=1, fidelity_clear=v), ())
    emitter._op_cfg = op_cfg
    hoisted, forgotten, _ = emitter._config_split((0, 1), True)
    assert {am.srca_clear, am.srcb_clear, am.dst_clear, am.fidelity_clear} <= forgotten
    assert not any(w.field in forgotten for w in hoisted)

  def test_guarded_ring_alias_and_read_ports(self):
    @bh.kernel(cores=1)
    def guarded(g, x):
      out = g.dram((2, 16, 16))
      for i in g.loop(4):
        with g.when(i % 2 == 0): out[i // 2] = x[i].read(depth=2).pack()
      return out
    p = guarded.lower(bh.Buffer((4, 16, 16)), to="place")
    slot = p.placement[next(o for o in p.ops if o.kind == "DMA").dst[0].id]
    assert (slot.size, slot.index.arg) == (2048, 0)

    pa = _activate.lower(*_act_args(11), to="place")
    syncs = [o.arg for o in pa.ops if o.kind == "SYNC"]
    assert not any(s.reason == "alias" for s in syncs)
    assert any(s.credits == 1 for s in syncs)
    assert "clamp" not in pa.summary()
    maps = [o for o in pa.ops if o.kind == "SFPU"]
    assert (len(maps), len(maps[0].arg.origins)) == (1, 3)

    @bh.kernel(cores=4)
    def bad_shard(g, x):
      out = g.dram(x)
      for i in g.shard(11): out[i] = x[i + 1].read().pack()
      return out
    with pytest.raises(IndexError, match="axis 0"): bad_shard.lower(bh.Buffer((11, 16, 16)))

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
    assert read_only.lower(buf4).binary.flags & PROG_READ_PORTS
    assert read_heavy.lower(buf4, buf4).binary.flags & PROG_READ_PORTS
    assert not (balanced.lower(buf4).binary.flags & PROG_READ_PORTS)

  def test_raw_kernel_ten_and_noc(self):
    @bh.raw_kernel(cores=1)
    def manual_demo(k, iters=2):
      buf_in, buf_out = k.l1(512), k.l1(512)
      k.brisc.read(arg=0, to=buf_in, nbytes=512)
      k.brisc.signal()
      k.trisc0.wait()
      k.trisc0.cfg(cfg.UNPACK[0].base_addr[0](buf_in // 16 - 1))
      k.trisc0.SETADCZW(counters=tt.Adc.UNPACK0, mask=15)
      k.trisc0.UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1)
      with k.trisc1.loop(iters):
        k.trisc1.ZEROACC(mode=1, fp32=1)
        k.trisc1.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH)
        k.trisc1.SFPMAD(src_a=0, src_b=0, src_c=9, dest=0, mode=0)
        k.trisc1.SFPSHFT2(src=0, dest=1, mode=3)
      k.trisc1.SEMPOST(sems=1)
      k.trisc2.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO)
      k.trisc2.SEMGET(sems=1)
      k.trisc2.signal()
      k.ncrisc.wait()
      k.ncrisc.write(src=buf_out, arg=1, nbytes=512)

    program = manual_demo.compile()
    assert (program.name, program.cores, program.ctrl, program.l1_end) == ("manual_demo", 1, 16, 0x16400)
    tabs = {t["name"].split()[0]: t["src"] for t in disassemble(program.image)}
    for role, tok in (("BRISC", "FW_DMA"), ("NCRISC", "FW_WAIT"), ("TRISC0", "UNPACR"), ("TRISC1", "SFPNOP"), ("TRISC2", "SEMGET")):
      assert tok in tabs[role]
    stalls = [ln.strip() for ln in tabs["TRISC1"].splitlines() if "STALLWAIT" in ln]
    assert not any(a == b for a, b in zip(stalls, stalls[1:]))

    # Callable directly under NULL=1!
    with bh.Context(NULL=1):
      manual_demo(bh.Buffer.empty((1, 16, 16), dtypes.bf16), bh.Buffer.empty((1, 16, 16), dtypes.bf16))

    @bh.raw_kernel(cores=1)
    def bad_brisc_ten(k): k.brisc.NOP()
    @bh.raw_kernel(cores=1)
    def bad_math_read(k): k.trisc1.read(arg=0, to=0x16000, nbytes=512)
    with pytest.raises(ValueError, match="only TRISCs"): bad_brisc_ten.compile()
    with pytest.raises(ValueError, match="only BRISC/NCRISC"): bad_math_read.compile()

  def test_stream_patch_bounds(self):
    dummy = type("DummyCard", (), {"workers": [(1, 2)], "timeline": type("M", (), {"addr": 0})()})()
    st = _Stream(dummy)
    st.mv = memoryview(bytearray(64))
    st.patches.append((32, "pos", "i", 0, (0, 15)))
    st.patch(1, 0, 0, {"pos": 15})
    for bad in (16, -1):
      with pytest.raises(ValueError, match="outside"): st.patch(1, 0, 0, {"pos": bad})

  def test_expression_alu_folds_and_step_unpack(self):
    x = node("special", (), "id", 0, 31)
    assert alu("select", 0, x, 1) is val(1)
    assert alu("select", 1, x, 1) is x
    assert (x + 1) is (x + 1)
    assert (x % 3).vmax == 2
    assert "select" not in _add.lower(*[bh.Buffer((12, 16, 16), dtypes.bf16)] * 2, to="trace").summary()

    px = param(0, "x", 0, 7)
    assert (px % 8) is px and (px % 16) is px
    assert (px % 4).op == "rem"
    py = param(0, "y", 0, 63)
    assert ((py // 4) * 4 + (py % 4)) is py
    assert ((py % 4) + 4 * (py // 4)) is py
    assert ((py // 4) * 8 + (py % 4) * 2) is (py * 2)
    assert ((py % 4) * 2 + 8 * (py // 4)) is (py * 2)
    pz = param(0, "z", 0, 15)
    pred = pz < 8
    assert (~~pred) is pred
    assert ((pz >= 8) ^ 1) is pred
    a, b = param(0, "a", 0, 3), param(1, "b", 4, 7)
    assert (a == a) is val(1) and (a != a) is val(0)
    assert (a == b) is val(0) and (a != b) is val(1)
    assert (1 * a) is a
    assert alu("select", a < 2, b, b) is b
    assert (a & 3) is a and (3 & a) is a and (a & 0) is val(0)
    assert (a | 0) is a and (0 | a) is a and (a ^ 0) is a and (0 ^ a) is a

    @bh.kernel(cores=1)
    def narrowed(g, u, v):
      idx, out = g.param("idx", 0, 16), g.l1((1, 16, 16))
      with g.when(idx >= 8): out[0] = v[idx - 8].read()
      with g.otherwise(): out[0] = u[idx].read()
      return out
    assert narrowed.compile(bh.Buffer((8, 16, 16)), bh.Buffer((8, 16, 16))).image

    @bh.kernel(cores=1)
    def gemm_step(g, u, w):
      for k, s in g.loop(16, carry=dict(acc=bh.zeros((4, u.shape[-2], 16)))):
        s.next(acc=s.acc + u[k // 4, k % 4].matmul(w[k], fidelity=2))
      return s.acc.pack()
    prog = gemm_step.lower(bh.Buffer((4, 4, 16, 16), dtypes.bf16, l1=True), bh.Buffer((16, 4, 16, 16), dtypes.bf16, l1=True))
    assert any("hardware counters step" in n for ns in prog.notes[UNPACK].values() for n in ns)
    tr = gemm_step.lower(bh.Buffer((4, 4, 1, 16), dtypes.bf16, l1=True), bh.Buffer((16, 4, 16, 16), dtypes.bf16, l1=True), to="trace")
    assert next(o for o in tr.ops if o.kind == "UNPACK" and o.dst[0].space == "B").src[0].offset.op == "index"

  def test_blocks(self):
    spans = list(Graph("peel", cores=1).blocks(23, 4, first=2, last=9))
    assert [(s.length, s.first, s.last) for s in spans] == [(2, True, False), (4, False, False), (9, False, True)]
    assert (spans[0].start, spans[-1].start, spans[-1].stop) == (0, 14, 23)

  def test_auto_split_pass_search(self):
    kernel = build_kernel(_split, bh.Buffer((16, 16), dtypes.f32), cores=1)
    _roundtrip(kernel)
    assert not any(isinstance(o.arg, Lanes) and o.arg.pinned for o in kernel.trace.ops)
    passes = [o for o in kernel.lower(to="select").ops if o.kind == "SFPU"]
    assert len(passes) == 2 and len(passes[0].dst) > 1

    g = Graph("tables", cores=1)
    tbl = g._build(g._input(bh.Buffer((16, 16), l1=True)).tanh(fast=True).sigmoid(fast=True).pack())
    _roundtrip(tbl)
    assert sum(o.kind == "SFPU" for o in tbl.lower(to="select").ops) == 2

    def shared(g, src):
      y = src.read() * 2.0 + 1.0
      a, b = g.dram(src), g.dram(src)
      a[...], b[...] = y * y, y + 3.0
      return a, b
    sk = build_kernel(shared, bh.Buffer((16, 16), dtypes.f32), cores=1)
    assert _roundtrip(sk).count(" pass=0") == 4
    (one,) = [o for o in sk.lower(to="select").ops if o.kind == "SFPU"]
    assert len(one.dst) == 2
    lane_ids = [i for i, o in enumerate(sk.trace.ops) if isinstance(o.arg, Lanes) and o.arg.group == 0]
    def retag(idxs):
      return replace(sk.trace, ops=tuple(replace(o, arg=replace(o.arg, group=5)) if i in idxs else o for i, o in enumerate(sk.trace.ops)))
    retagged = [o for o in retag({lane_ids[0]}).lower(to="select").ops if o.kind == "SFPU"]
    assert [len(o.dst) for o in retagged] == [1, 2]
    assert sum(map(pass_cost, retagged)) > pass_cost(one)
    with pytest.raises(SFPUError, match="each need a result of another"): retag({lane_ids[1]}).lower(to="select")

  @pytest.mark.parametrize("seed", range(30))
  def test_random_dags_lower(self, seed):
    faces, ops, outputs = (1, 2, 3)[seed % 3], 6 + seed, 1 + seed % 4
    args = [bh.Buffer((faces, 16, 16), dtypes.f32) for _ in range(2)]
    assert build_kernel(_dag_kernel, *args, cores=1, seed=seed, ops=ops, outputs=outputs).lower().binary.image

  def test_auto_spill_and_loop_invariants(self):
    for n in (8, 16, 17):
      kernel = build_kernel(_spill, bh.Buffer((n, 16, 16), dtypes.f32), cores=1)
      _roundtrip(kernel)
      notes = [s for s in kernel.trace.lowering_notes if "auto-spilled" in s]
      assert bool(notes) == (n > 16)
      with redirect_stdout(io.StringIO()) as report: print(kernel.lower())
      for note in notes: assert note in report.getvalue()
      spills = [o.dst[0] for o in kernel.trace.ops if o.kind == "PACK"][:-1]
      assert len(notes) == len(spills)
      for x in spills:
        assert (x.dtype, x.depth) == (dtypes.f32, 1)
        assert any(o.kind == "UNPACK" and o.src[0] is x for o in kernel.trace.ops)
      assert check(kernel, lambda x: (x + 1).sum(axis=0))

    g = Graph("invariants", cores=1)
    values = [(x + 1)._pin() for x in g._input(bh.Buffer((17, 16, 16), l1=True))]
    for _, carry in g.loop(4, carry=dict(total=bh.zeros((16, 16)))): carry.next(total=carry.total + sum(values))
    inv = g._build(carry.total.pack())
    _roundtrip(inv)
    assert any(o.kind == "UNPACK" and o.scope for o in inv.trace.ops)
    assert check(inv, lambda x: (x + 1).sum(axis=0) * 4)

  def test_dead_math_l1_versions_and_math_api(self):
    def dead(g, src):
      x = src.read()
      _ = (x * 3.0).exp() + x.sum(over=bh.cols).bcast(col=0)
      out = g.dram(src)
      out[...] = (x + 1.0) * (x + 1.0)
      return out
    dk = build_kernel(dead, bh.Buffer((16, 16), dtypes.f32), cores=1)
    _roundtrip(dk)
    assert [o.kind for o in dk.trace.ops] == ["DMA", "UNPACK", "SFPU", "SFPU", "PACK", "DMA"]
    assert check(dk, lambda x: (x + 1) * (x + 1))

    def versions(g, x):
      buf = g.l1(x)
      buf[...] = x * 2.0
      before = buf * 3.0
      buf[...] = x + 1.0
      out = g.dram(x)
      out[...] = before + buf * 3.0
      return out
    vk = build_kernel(versions, bh.Buffer((16, 16), l1=True), cores=1)
    _roundtrip(vk)
    assert check(vk, lambda x: x * 6 + (x + 1) * 3)

    one, row, col = bh.full((16, 16), 1.0), bh.lane_row(), bh.lane_col()
    g = Graph("api", cores=1)
    x, out = g._input(bh.Buffer((16, 16), l1=True)), g.dram((2, 16, 16))
    for i in g.loop(2): out[i] = ((i % 2 == 0) & (row < col)).where(x * 2.0, one)
    ak = g._build(out)
    _roundtrip(ak)
    def ref(v):
      upper = (Tensor.arange(16)[:, None] < Tensor.arange(16)[None, :]).where(v * 2.0, 1.0)
      return Tensor.stack(upper, upper * 0.0 + 1.0)
    assert check(ak, ref)
    for name in ("where", "mma", "elwadd", "elwsub", "elwmul", "zeros", "full", "splat", "stack", "lane", "lane_row", "lane_col", "sfpu"):
      assert not hasattr(g, name), name
    with pytest.raises(TypeError, match="matmul multiplies L1"): (x + 1.0) @ x
    with pytest.raises(TypeError, match="in no graph"): one.pack()

  def test_constants_fpu_errors_and_accumulate_error(self):
    def scaled(g, x):
      return ((x * (1 / 127) + 0.1) * (1 / 127) * 0.3333333333333333 + 1.234567891234567).maximum(1e-8).pack()
    kernel = build_kernel(scaled, bh.Buffer((16, 16), l1=True), cores=1)
    text = _roundtrip(kernel)
    for lit in ("f32(1/127)", "f32(0.1)", "f32(1/3)", "f32(1.2345679)", "f32(1e-08)"): assert lit in text
    assert check(kernel, lambda x: ((x * (1 / 127) + 0.1) * (1 / 127) * (1 / 3) + 1.234567891234567).maximum(1e-8))

    g = Graph("errors", cores=1)
    a, b = g.l1((4, 16, 16), dtypes.bf16), g.l1((4, 16, 16), dtypes.bf16)
    with pytest.raises(ValueError, match="the left one"): a.elwsub(b.T)
    with pytest.raises(ValueError, match="one operand"): a.T.elwmul(b.T)
    with pytest.raises(TypeError, match="pack math operands first"): (a + 1.0).elwmul(b)
    with pytest.raises(ValueError, match="matching full faces"): a.elwmul(g.l1((2, 16, 16), dtypes.bf16))
    with pytest.raises(ValueError, match="FP16 Pack_L1_Acc"): g.l1((16, 16), dtypes.f16)[...] += bh.zeros((16, 16))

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
      tr = build_kernel(pick, x, ids, cores=1, shift=shift).trace
      assert tr.params == (("p", -shift, 7 - shift), ("q", 2, 7), ("r", -1, 4), ("free", -(1 << 31), (1 << 31) - 1))
      clamps = {id(v): v for o in tr.ops for m in (*o.src, *o.dst) for v in authored_ir._walk(m.offset) if v.op == "clamp"}
      assert [load_refs(v) != () for v in clamps.values()] == [True]
    with pytest.raises(IndexError, match=r"p needs \[0, 8\).*bh.kernel"):
      g = Graph("direct", cores=1)
      inp = g._input(bh.Buffer((8, 16, 16)))
      out = g.dram(inp[0])
      out[...] = inp[g.param("p")].read()
      g._build(out)
    g = Graph("modulo", cores=1)
    with pytest.raises(IndexError, match="outside"): g._input(bh.Buffer((8, 16, 16)))[g.param("p", 0) % 16]

    with pytest.raises(ValueError, match="outside control flow"):
      g = Graph("late", cores=1)
      for _ in g.loop(2): g.param("n", 0, 4)
    with pytest.raises(ValueError, match="empty param"): Graph("empty", cores=1).param("n", 3, 3)

    def maybe_bias(g, v, bias):
      out = g.dram(v)
      out[...] = v.read() if bias is None else v.read() + bias.read()
      return out
    k, bx = bh.kernel(maybe_bias, cores=1), bh.Buffer((16, 16))
    plain, biased = k.build(bx, None), k.build(bx, bx)
    assert (len(plain.trace.inputs), len(biased.trace.inputs)) == (1, 2)
    assert plain.lower(bx, None).binary == k.lower(bx, None).binary
    assert check(plain, lambda v: v)
    assert check(k, lambda v, b: v + b, bx, bx)
    with pytest.raises(TypeError, match="expected 1 input"): plain.lower(bx, bx)

  def test_frontend_invariants(self):
    @bh.kernel(cores=1)
    def shrink(g, x):
      out = g.dram(x)
      out[...] = x.read()
      return out[0]
    with pytest.raises(ValueError): shrink.lower(bh.Buffer((2, 16, 16)), to="trace")

    @bh.kernel(cores=1)
    def fill(g, x, out):
      bh.zeros((16, 16)).pack(to=x)
      out[...] = x
    p = fill.lower(bh.Buffer((1, 16, 16), l1=True), bh.Buffer((1, 16, 16)), to="place")
    assert any(o.kind == "SYNC" and (o.arg.src, o.arg.dst) == (PACK, NCRISC) for o in p.ops), p.ops

    @bh.kernel(cores=4)
    def bcast(g, x): return x.mcast(root=(g.core.x, 0), to=g.core.col)
    group = next(o.arg for o in bcast.lower(bh.Buffer((1, 16, 16)), grid=P150, to="trace").ops if o.kind == "DMA")
    assert group.peers.evaluate({("special", "x"): 0, ("special", "y"): 0, ("special", "id"): 0}) == 3

    @bh.kernel(cores=1)
    def snap(g, out):
      old = g._dst(bh.zeros((16, 16)))
      for _, s in g.loop(3, carry=dict(acc=old)): s.next(acc=s.acc + (old + 1.))
      out[...] = s.acc
    pt = snap.lower(bh.Buffer((1, 16, 16)), to="trace")
    assert next(o for o in pt.ops if o.kind == "SFPU" and o.scope).src[0].scope == ()

    @bh.kernel(cores=1)
    def bad_branch(g, x, *, gap):
      n = g.param("n", 0, 4)
      with g.when(n < 2): v = g._dst(x[0])
      if gap:
        g._dst(x[1])
        with g.otherwise(): g._dst(x[1])
      return v.pack()
    for gap in (True, False):
      with pytest.raises(ValueError): bad_branch.specialize(gap=gap).lower(bh.Buffer((2, 16, 16), l1=True), to="trace")

  def test_read_depth_scratch_lifetime_and_source_tokens(self):
    @bh.kernel(cores=1)
    def stream(g, x, *, depth=None):
      scratch = g.l1((16, 16))
      for j in range(2):
        for i in g.loop(8): x[j, i].read(depth=depth).pack(to=scratch)
      x[0, 0] = scratch

    def depths(p): return [p.placement[o.dst[0].id].depth for o in p.ops if o.kind == "DMA" and o.arg == "read"]

    card = type("Card", (), {"grid": P150, "l1_limits": (L1_END, DATA_BASE)})()
    x = bh.Buffer((2, 8, 16, 16), mem=Mem(card, 0, 16384, "dram"))
    assert depths(stream.lower(x)) == [8, 8]
    graph = Queue()
    assert stream.enqueue(graph, x) is None
    assert graph.ops[0].writes == (x.mem,)
    card.l1_limits = (DATA_BASE + 3 * 1024,)
    small = stream.lower(x)
    assert depths(small) == [2, 2]
    assert small.binary.l1_end <= card.l1_limits[0]
    with patch("tinybh.runtime.graph.CompiledQueue") as compiled:
      graph.compile()
      op = compiled.call_args.args[0][0]
      assert (op.payload[0], depths(compiled.call_args.kwargs["kernels"][op.payload[0].pid])) == (small.binary, [2, 2])
    with pytest.raises(L1Overflow): stream.specialize(depth=3).lower(x)
    card.l1_limits = (DATA_BASE + 2 * 1024,)
    with pytest.raises(L1Overflow, match="depth=1"): stream.lower(x)
    assert depths(stream.specialize(depth=1).lower(x)) == [1, 1]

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
    tile_s = pl.placement[next(o.dst[0].id for o in pl.ops if o.kind == "DMA" and o.arg == "read")]
    assert (buf_s.size, tile_s.size) == (4096, 1024)
    assert not (buf_s.at < tile_s.end and tile_s.at < buf_s.end)
    with pytest.raises(L1Overflow): replace(tr, l1_limit=need - 64).lower(to="place")

    @bh.kernel(cores=1)
    def mm(g, a):
      for i, s in g.loop(2, carry=dict(acc=bh.zeros((16, 16)))): s.next(acc=s.acc + (a[i] @ a[0]))
      return s.acc.pack()
    pt = mm.lower(bh.Buffer((2, 16, 16), dtypes.bf16, l1=True), to="trace")
    unpack = next(o for o in pt.ops if o.kind == "UNPACK")
    start = next(o for o in pt.ops if o.kind == "RANGE")
    for msg, extra in (("holds one token", [unpack, unpack]), ("nothing consumes", [unpack]), ("loop or branch", [unpack, start])):
      ops = extra if msg == "nothing consumes" else extra + [o for o in pt.ops if o.kind == "FPU"]
      with pytest.raises(ValueError, match=rf"test_compiler\.py:\d+: .*{msg}"):
        replace(pt, ops=tuple(replace(o, id=i) for i, o in enumerate(ops))).lower("select")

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
    with pytest.raises(ValueError, match="unmatched"): pipe.lower(bh.Buffer((51, 16, 16)))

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
      with pytest.raises(ValueError, match=err): bh.kernel(broken_chan, cores=2, how=how).lower(bh.Buffer((16, 16)))
    with pytest.raises(TypeError, match="dtype"): bh.kernel(broken_chan, cores=2, how="dtype").lower(bh.Buffer((16, 16), dtypes.bf16))

    def bad_peer(g, x, *, how):
      w = g.l1((16, 16), shared=True)
      w[...] = x.read()
      if how != "unpublished": g.barrier()
      if how == "read-only": w[...] = x.read()
      return w.remote_read(5)
    for how, err in (("read-only", "read-only"), ("unpublished", "published"), ("outside", "inside")):
      with pytest.raises(ValueError, match=err): bh.kernel(bad_peer, cores=4, how=how).lower(bh.Buffer((16, 16)))

    g = Graph("bad", cores=1)
    with pytest.raises(ValueError, match="max_trips"): g.while_loop(True, max_trips=g.core.id)
    with pytest.raises(TypeError): g.l1((16, 16)).store_l1(0, 1)
    with pytest.raises(IndexError): g.l1((16, 16), dtypes.i32).store_l1(256, 1)

    @bh.kernel(cores=1)
    def stale(g, x):
      for _, s in g.loop(5, carry=dict(a=1)):
        inside = s.a
        s.next(a=s.a + 1)
      return x[inside].read()
    @bh.kernel(cores=1)
    def racy(g, x):
      for _ in g.while_loop(x.scalar(), max_trips=8): x.store_l1(0, 0)
    with pytest.raises(ValueError, match="escapes"): stale.lower(bh.Buffer((8, 16, 16)))
    with pytest.raises(ValueError, match="condition reads"): racy.lower(bh.Buffer((16, 16), dtypes.i32, l1=True))

    @bh.kernel(cores=1)
    def shuf(g, data, *, op, args=()): return getattr(data.read(), op)(*args).pack()
    with pytest.raises(ValueError): shuf.specialize(op="sort_step", args=(8, 4)).lower(bh.Buffer((3, 16, 16)))
    with pytest.raises(TypeError): shuf.specialize(op="sort").lower(bh.Buffer((3, 16, 16), dtypes.i32))

  def test_print_uir_options_and_inf(self):
    p = _activate.lower(*_act_args(7), to="trace")
    moved = replace(p, ops=tuple(replace(o, origin="/other/kernel.py:42" if o.id else "generated") for o in p.ops))
    assert print_uir(p) != print_uir(moved)
    text = print_uir(p, origins=False)
    assert text == print_uir(moved, origins=False)
    assert "source " not in text and "@" not in text
    with pytest.raises(ValueError, match="trace"): print_uir(p.lower("select"))
    op = next(o for o in p.ops if isinstance(o.arg, Lanes) and not isinstance(o.arg.fn, str))
    inf_val = sf.LConst(struct.unpack(">f", (0x7F800000).to_bytes(4, "big"))[0])
    assert print_uir(replace(p, ops=tuple(replace(op, arg=Lanes(inf_val, True)) if o is op else o for o in p.ops)))


def _cache_factory(scale):
  @bh.kernel(cores=1)
  def scaled(g, x): return (x * scale).pack()
  return scaled.build(bh.Buffer((1, 16, 16), l1=True))


class TestKernelCache:
  @pytest.fixture(autouse=True)
  def _isolated_cache(self, tmp_path, monkeypatch):
    monkeypatch.setattr(compiler, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(compiler, "_images", {})
    self.folder = tmp_path
    with Context(TT_KERNEL_CACHE=1, VIZ=0): yield

  def test_identical_trace(self):
    @bh.kernel(cores=1)
    def renamed(g, x): return (x * 2.0).pack()
    first = _cache_factory(2.0).lower()
    with patch.object(select, "select", side_effect=AssertionError):
      assert _cache_factory(2.0).compile().image == first.binary.image
      second = renamed.lower(bh.Buffer((1, 16, 16), l1=True))
      assert (second.binary.name, second.binary.image, second.outputs[0].signature) == ("renamed", first.binary.image, first.outputs[0].signature)
    with patch("tinybh.compiler.emit.emit", side_effect=AssertionError):
      assert first.ops[0].origin != second.ops[0].origin
    assert (second.assembly, repr(second.ops)) == (first.assembly, repr(first.ops))

  def test_incremental(self):
    factor = 2.0
    def helper(x): return x * factor
    @bh.kernel(cores=1)
    def scaled(g, x): return helper(x).pack()
    stable = _cache_factory(7.0)
    with patch.object(select, "select", wraps=select.select) as lower:
      a, b = scaled.compile(bh.Buffer((1, 16, 16), l1=True)), stable.compile()
      factor = 3.0
      assert scaled.compile(bh.Buffer((1, 16, 16), l1=True)).image != a.image
      assert stable.compile().image == b.image
      factor = 2.0
      assert scaled.compile(bh.Buffer((1, 16, 16), l1=True)).image == a.image
      assert lower.call_count == 3
      with Context(TT_KERNEL_CACHE=0):
        stable.compile()
        stable.compile()
      assert lower.call_count == 5

  def test_specialization(self):
    @bh.kernel(cores=1)
    def indexed(g, x):
      out = g.dram((1, 16, 16))
      out[0] = x[g.param("pos", 0, 8)].read()
      return out
    with patch.object(select, "select", wraps=select.select) as lower:
      first = indexed.lower(bh.Buffer((8, 16, 16)), pos=1)
      assert first is indexed.lower(bh.Buffer((8, 16, 16)), pos=6)
      indexed.lower(bh.Buffer((8, 16, 16)), pos=bh.Variable("pos", 0, 3))
      indexed.lower(bh.Buffer((8, 16, 16)), pos=1, grid=P100)
      assert lower.call_count == 3

  def test_unwritable_cache(self):
    with patch.object(compiler, "_write", side_effect=PermissionError):
      image = _cache_factory(2.0).compile().image
    assert image == _cache_factory(2.0).compile().image

  def test_disk_and_corruption(self):
    image = _cache_factory(3.0).compile().image
    compiler._images.clear()
    with patch.object(select, "select", side_effect=AssertionError):
      assert _cache_factory(3.0).compile().image == image
    compiler._images.clear()
    path, = (self.folder / "kernels").iterdir()
    path.write_bytes(b"short")
    assert _cache_factory(3.0).compile().image == image
    assert path.stat().st_size > len(image)

  def test_pack_edge_mask_relu6_and_row_major_unpack(self):
    @bh.kernel(cores=1)
    def masked_r6(g, x):
      o = g.dram((32, 32), dtypes.bf16)
      o[...] = (x.read() + 0.0).pack(dtypes.bf16, relu=6.0, mask=(19, 25))
      return o
    uir = print_uir(masked_r6.lower(bh.Buffer((32, 32), dtypes.f32), to="trace"))
    assert "relu=6.0" in uir and "mask=(19, 25)" in uir

    @bh.kernel(cores=1)
    def rm_roundtrip(g, x):
      o = g.dram(x)
      o[...] = (x.read() + 1.0).pack(x.dtype, layout=bh.ROW_MAJOR)
      return o
    p = rm_roundtrip.lower(bh.Buffer((32, 64), dtypes.f32, layout=bh.ROW_MAJOR))
    assert p.binary.image

    with pytest.raises(ValueError, match="fill=-inf"):
      @bh.kernel(cores=1)
      def bad_combo(g, x): return x.pack(relu=True, mask=(8, 8), fill=float("-inf"))
      bad_combo.lower(bh.Buffer((16, 16), dtypes.f32, l1=True))

    with pytest.raises(TypeError, match="f32 or bf16"):
      @bh.kernel(cores=1)
      def bad_f16_inf(g, x): return x.pack(dtypes.f16, mask=(8, 8), fill=float("-inf"))
      bad_f16_inf.lower(bh.Buffer((16, 16), dtypes.f32, l1=True))
