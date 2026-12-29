"""Offline compiler invariants, compile-time error rejections, lowering passes, and UIR tests."""
from __future__ import annotations

import struct
from dataclasses import replace
from unittest.mock import patch

import pytest

import tinybh as bh
import tinybh.raw as bh_raw
from tinybh import dtypes
from tinybh.autogen import cfg, tensix as tt
from tinybh.compiler import dsl as authored_ir, sfpu as sf
from tinybh.compiler.dsl import Graph
from tinybh.compiler.trace import lower_authored
from tinybh.compiler.emit import Emitter, check_words
from tinybh.compiler.ir import BRISC, MATH, NCRISC, PACK, UNPACK, Lanes, MemRef, Row, Scalar, TX, Val, alu, load_refs, node, op_load_refs, param, val
from tinybh.compiler.lower import pack_plan, pass_cost
from tinybh.compiler.sfpu import SFPUError
from tinybh.compiler.uir import print_uir
from tinybh.runtime import Card, P100A, P150, Queue, cluster, get_card
from tinybh.runtime.card import Mem
from tinybh.runtime.abi import DATA_BASE, L1_END, L1Overflow
from tinybh.tools.disasm import disassemble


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
        identity = bh.kernel(lambda g, x: x.mcast(to=g.core.all), cores=dev.all)
        p = identity.lower(bh.Buffer((1, 16, 16)))
        assert (p.grid, p.binary.cores, p.ops[0].arg.peers.arg, p.outputs[0].space) == (grid, count, count - 1, "L1")
        with patch.object(dev, "alloc_l1", return_value=Mem(dev, 0, 1024, "l1")) as alloc:
          buf = bh.Buffer.l1(bh.Buffer((1, 16, 16), dtypes.f32), cores=dev.all)
          alloc.assert_called_once_with(1024, (1 << count) - 1)
          assert buf.card is dev
      with pytest.raises(ValueError, match="share a device"): identity.lower(bh.Buffer((1, 16, 16), mem=Mem(cards[0], 0, 1024, "dram")))
      with pytest.raises(ValueError, match="grid"): identity.lower(bh.Buffer((1, 16, 16)), grid=P150)

  def test_buffer_results_carry_and_coverage(self):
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

    @bh.kernel(cores=1)
    def bad_out(g, x, *, mode):
      out = g.l1(x.shape)
      if mode == "alias": return out, x.pack(to=out[0])
      if mode == "read": out.pack(to=out)
      if mode == "shape": bh.zeros((2, 16, 16)).pack(to=out)
      return out
    for mode, msg in (("read", "unwritten"), ("shape", "mismatch"), ("empty", "unwritten"), ("alias", "once")):
      with pytest.raises((TypeError, ValueError), match=msg):
        bad_out.specialize(mode=mode).lower(bh.Buffer((1, 16, 16), l1=True))

    @bh.kernel(cores=1)
    def shared(g, x):
      v = g._dst(x.read())[0]
      for _, s in g.loop(2, carry=dict(a=v, b=v)): s.next(a=s.a + s.a, b=s.b)
      out = g.dram((2, 16, 16))
      out[0], out[1] = s.a, s.b
      return out
    ps = shared.lower(bh.Buffer((1, 16, 16)), to="place")
    a, b = next(o.dst for o in ps.ops if o.kind == "RANGE")
    assert ps.placement[a.id].at != ps.placement[b.id].at
    ps.lower()

    @bh.kernel(cores=1)
    def captured(g, x):
      zero, out = g._dst(bh.zeros((16, 16))), g.dram((2, 16, 16))
      for i in g.loop(2):
        tile = x[0].read()
        for _, s in g.loop(1, carry=dict(acc=zero)): s.next(acc=s.acc + tile @ tile)
        out[i] = s.acc
      return out
    assert "zeroacc" not in [o.arg.kind for o in captured.lower(bh.Buffer((1, 16, 16), dtypes.bf16)).ops if o.kind == "SFPU"]

    for n in (1, 3, 4, 11): _add.compile(*[bh.Buffer((n, 16, 16), dtypes.bf16)] * 2)
    n_big = len(_add.lower(*[bh.Buffer((1_000_000, 16, 16), dtypes.bf16)] * 2, to="trace").ops)
    assert n_big == len(_add.lower(*[bh.Buffer((4, 16, 16), dtypes.bf16)] * 2, to="trace").ops)

    @bh.kernel(cores=1)
    def transpose(g, x):
      out = g.dram(x)
      for i in g.loop(x.shape[0]):
        for j in g.loop(x.shape[1]): out[j, i] = x[i, j].read()
      return out
    with patch.object(Val, "evaluate", side_effect=AssertionError):
      assert len(transpose.lower(bh.Buffer((4, 4, 16, 16))).ops) == len(transpose.lower(bh.Buffer((1024, 1024, 16, 16))).ops)

  def test_scalar_region_inputs_and_frontend_invariants(self):
    p = bh.kernel(lambda g, x, y: x.read().scalar().where(y + 1., y).pack(), cores=1).lower(
      bh.Buffer((1, 16, 16), dtypes.i32), bh.Buffer((1, 16, 16), l1=True))
    before = p.ops[:next(i for i, o in enumerate(p.ops) if o.kind == "IF")]
    assert {(o.arg.src, o.arg.dst) for o in before if o.kind == "SYNC"} == {(BRISC, UNPACK), (BRISC, MATH)}

    tr = bh.kernel(lambda g, x: bh.splat(x.read().scalar(3).clamp(0, 15) + 1, shape=(2, 8, 16)).pack(to=g.l1((2, 8, 16), dtypes.i32)), cores=1).lower(
      bh.Buffer((1, 16), dtypes.i32), to="trace")
    assert isinstance(tr.ops[1].arg, Scalar) and op_load_refs(tr.ops[1]) == tr.ops[0].dst
    pl = tr.lower()
    assert (pl.outputs[0].dtype, pl.outputs[0].shape) == (dtypes.i32, (2, 8, 16))
    assert (pl.ops[1].kind, pl.ops[1].arg.src, pl.ops[1].arg.dst) == ("SYNC", BRISC, MATH)
    assert op_load_refs(pl.ops[2]) == pl.ops[0].dst
    assert (node("special", (), "id", 5, 9).clamp(0, 3).vmin, node("special", (), "id", 5, 9).clamp(0, 3).vmax) == (3, 3)

    @bh.kernel(cores=1)
    def fill(g, x, out):
      bh.zeros((16, 16)).pack(to=x)
      out[...] = x
    pf = fill.lower(bh.Buffer((1, 16, 16), l1=True), bh.Buffer((1, 16, 16)), to="place")
    assert any(o.kind == "SYNC" and (o.arg.src, o.arg.dst) == (PACK, NCRISC) for o in pf.ops)

    group = next(o.arg for o in bh.kernel(lambda g, x: x.mcast(root=(g.core.x, 0), to=g.core.col), cores=4).lower(
      bh.Buffer((1, 16, 16)), grid=P150, to="trace").ops if o.kind == "DMA")
    assert group.peers.evaluate({("special", "x"): 0, ("special", "y"): 0, ("special", "id"): 0}) == 3

    @bh.kernel(cores=1)
    def snap(g, out):
      old = g._dst(bh.zeros((16, 16)))
      for _, s in g.loop(3, carry=dict(acc=old)): s.next(acc=s.acc + (old + 1.))
      out[...] = s.acc
    assert next(o for o in snap.lower(bh.Buffer((1, 16, 16)), to="trace").ops if o.kind == "SFPU" and o.scope).src[0].scope == ()

  def test_large_ring_credit_relocation_hazards_and_hoisting(self):
    @bh.kernel(cores=1)
    def deep(g, x):
      out = g.dram(x)
      for i in g.loop(2051): out[i] = x[i].read(depth=2050).pack(dtypes.bf16)
      return out
    p = deep.lower(bh.Buffer((2051, 1, 16), dtypes.bf16))
    assert 2049 in [o.arg.credits for o in p.ops if o.kind == "SYNC"]
    assert all(-2048 <= ins.imm < 2048 for s in p.assembly for ins in s if ins.op == "addi")

    x, y = MemRef(0, "dst", (5,), dtypes.f32, rows=2), MemRef(1, "l1", (5,), dtypes.f32, rows=2, row_major=True)
    word = tt.SFPLOAD(lreg=3, format=tt.SfpuFormat.INT32_ALL, addr_mod=7, addr=63)
    load = TX(word, tt.SfpuMem.addr, Row(x, 2))
    for base in (16, 80, 0): assert load.bind(lambda _: base) == word.replace(addr=base + 2)
    with pytest.raises(ValueError, match="does not fit"): load.bind(lambda _: -3)
    with pytest.raises(TypeError, match="multiple values|repeated field"): tt.SFPLOAD(1, lreg=2)
    assert [w.bind(lambda _: 16).value for w in pack_plan(x, y, False, start=1).body if isinstance(w, TX)] == [1, 4, 1, 4]
    with pytest.raises(ValueError, match="PACR"): check_words([tt.PACR(flush=1)])
    with pytest.raises(ValueError, match="SFPNOP"): check_words([tt.SFPMAD(dest=1), tt.SFPSHFT2(src=1, dest=2, mode=3)])

    am = cfg.ADDR_MOD[2]
    emitter = object.__new__(Emitter)
    emitter.role = MATH
    emitter._op_cfg = lambda v: (cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=v, dst_clear=1, fidelity_clear=v), ())
    hoisted, forgotten, _ = emitter._config_split((0, 1), True)
    assert {am.srca_clear, am.srcb_clear, am.dst_clear, am.fidelity_clear} <= forgotten and not any(w.field in forgotten for w in hoisted)

  def test_guarded_ring_alias_and_activate_fusion(self):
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
    maps = [o for o in pa.ops if o.kind == "SFPU"]
    assert not any(s.reason == "alias" for s in syncs) and any(s.credits == 1 for s in syncs) and "clamp" not in pa.summary()
    assert (len(maps), len(maps[0].arg.origins)) == (1, 3)

  def test_raw_kernel_scoreboard_and_guards(self):
    @bh_raw.raw_kernel(cores=1)
    def manual_demo(k, iters=2):
      buf_in, buf_out = k.alloc_l1(512), k.alloc_l1(512)
      k.brisc.read(arg=0, to=buf_in, nbytes=512)
      k.sync(k.brisc, k.trisc0)
      k.trisc0.cfg(cfg.UNPACK[0].base_addr[0](buf_in // 16 - 1))
      k.trisc0.SETADCZW(counters=tt.Adc.UNPACK0, mask=15)
      k.trisc0.UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1)
      with k.trisc1.loop(iters):
        k.trisc1.ZEROACC(mode=1, fp32=1)
        k.trisc1.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH)
        k.trisc1.SFPMAD(src_a=0, src_b=0, src_c=9, dest=0, mode=0)
        k.trisc1.SFPNOP()
        k.trisc1.SFPSHFT2(src=0, dest=1, mode=3)
        k.trisc1.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.SFPU)
      k.trisc1.SEMPOST(sems=1)
      k.trisc2.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO)
      k.trisc2.SEMGET(sems=1)
      k.sync(k.trisc2, k.ncrisc)
      k.ncrisc.write(src=buf_out, arg=1, nbytes=512)

    program = manual_demo.compile()
    assert (program.name, program.cores, program.ctrl, program.l1_end) == ("manual_demo", 1, 16, 0x16400)
    tabs = {t["name"].split()[0]: t["src"] for t in disassemble(program.image)}
    for role, tok in (("BRISC", "FW_DMA"), ("NCRISC", "FW_WAIT"), ("TRISC0", "UNPACR"), ("TRISC1", "SFPNOP"), ("TRISC2", "SEMGET")):
      assert tok in tabs[role]

    @bh_raw.raw_kernel(cores=1)
    def copy_with_args(k, src, dst):
      assert (src.shape, src.dtype, src.nbytes, src.numel, src.faces) == ((32, 32), dtypes.bf16, 2048, 1024, 4)
      buf = k.alloc_l1(src)
      k.brisc.read(src, to=buf)
      k.sync(k.brisc, k.ncrisc)
      k.ncrisc.write(buf, dst)
    desc = bh.Buffer((32, 32), dtypes.bf16)
    assert (copy_with_args.compile(desc, desc).cores, copy_with_args.compile(desc, desc).l1_end) == (1, 0x16800)
    with bh.Context(NULL=1):
      manual_demo(bh.Buffer.empty((1, 16, 16), dtypes.bf16), bh.Buffer.empty((1, 16, 16), dtypes.bf16))
      copy_with_args(bh.Buffer.empty((32, 32), dtypes.bf16), bh.Buffer.empty((32, 32), dtypes.bf16))

    for fn, exc, msg in (
      (lambda k: (k.trisc1.SFPMAD(src_a=0, src_b=0, src_c=9, dest=0, mode=0),
                  k.trisc1.SFPSHFT2(src=0, dest=1, mode=3)), ValueError, "missing SFPNOP"),
      (lambda k: (k.trisc1.ZEROACC(mode=1, fp32=1), k.trisc1.SEMPOST(sems=1)), ValueError, "SEMPOST before completion"),
      (lambda k: k.brisc.NOP(), (AttributeError, ValueError), None),
      (lambda k: k.trisc1.read(arg=0, to=0x16000, nbytes=512), (AttributeError, ValueError), None),
    ):
      with pytest.raises(exc, match=msg): bh_raw.raw_kernel(fn, cores=1).compile()
    with pytest.raises(TypeError, match="cores="): bh_raw.raw_kernel(lambda k: None)
    with pytest.raises(TypeError, match="cores="): bh_raw.raw_kernel()
    assert tt.ELWADD(release=tt.Release.AB, addr_mod=2) == tt.ELWADD(release=3, addr_mod=2)
    assert tt.ELWADD(release=tt.Release.A | tt.Release.B).release is tt.Release.AB

  def test_expression_alu_folds_and_branch_narrowing(self):
    x = node("special", (), "id", 0, 31)
    assert alu("select", 0, x, 1) is val(1) and alu("select", 1, x, 1) is x and (x + 1) is (x + 1) and (x % 3).vmax == 2
    assert "select" not in _add.lower(*[bh.Buffer((12, 16, 16), dtypes.bf16)] * 2, to="trace").summary()

    px, py, pz = param(0, "x", 0, 7), param(0, "y", 0, 63), param(0, "z", 0, 15)
    assert (px % 8) is px and (px % 16) is px and (px % 4).op == "rem"
    assert ((py // 4) * 4 + (py % 4)) is py and ((py % 4) + 4 * (py // 4)) is py
    assert ((py // 4) * 8 + (py % 4) * 2) is (py * 2) and ((py % 4) * 2 + 8 * (py // 4)) is (py * 2)
    pred = pz < 8
    assert (~~pred) is pred and ((pz >= 8) ^ 1) is pred
    a, b = param(0, "a", 0, 3), param(1, "b", 4, 7)
    assert (a == a) is val(1) and (a != a) is val(0) and (a == b) is val(0) and (a != b) is val(1) and (1 * a) is a
    assert alu("select", a < 2, b, b) is b and (a & 3) is a and (3 & a) is a and (a & 0) is val(0)
    assert (a | 0) is a and (0 | a) is a and (a ^ 0) is a and (0 ^ a) is a

    @bh.kernel(cores=1)
    def narrowed(g, u, v):
      idx, out = g.param("idx", 0, 16), g.l1((1, 16, 16))
      with g.when(idx >= 8): out[0] = v[idx - 8].read()
      with g.otherwise(): out[0] = u[idx].read()
      return out
    assert narrowed.compile(bh.Buffer((8, 16, 16)), bh.Buffer((8, 16, 16))).image

  def test_sfpu_pass_cost_cycle_and_dce(self):
    def shared(g, src):
      y, a, b = src.read() * 2.0 + 1.0, g.dram(src), g.dram(src)
      a[...], b[...] = y * y, y + 3.0
      return a, b
    sk = bh.kernel(shared, cores=1).build(bh.Buffer((16, 16), dtypes.f32))
    assert _roundtrip(sk).count(" pass=0") == 4
    (one,) = [o for o in sk.lower(to="select").ops if o.kind == "SFPU"]
    assert len(one.dst) == 2
    lane_ids = [i for i, o in enumerate(sk.trace.ops) if isinstance(o.arg, Lanes) and o.arg.group == 0]
    def retag(idxs):
      return replace(sk.trace, ops=tuple(replace(o, arg=replace(o.arg, group=5)) if i in idxs else o for i, o in enumerate(sk.trace.ops)))
    retagged = [o for o in retag({lane_ids[0]}).lower(to="select").ops if o.kind == "SFPU"]
    assert [len(o.dst) for o in retagged] == [1, 2] and sum(map(pass_cost, retagged)) > pass_cost(one)
    with pytest.raises(SFPUError, match="each need a result of another"): retag({lane_ids[1]}).lower(to="select")

    def dead(g, src):
      x = src.read()
      _ = (x * 3.0).exp() + x.sum(over=bh.cols).bcast(col=0)
      out = g.dram(src)
      out[...] = (x + 1.0) * (x + 1.0)
      return out
    dk = bh.kernel(dead, cores=1).build(bh.Buffer((16, 16), dtypes.f32))
    assert [o.kind for o in dk.trace.ops] == ["DMA", "UNPACK", "SFPU", "SFPU", "PACK", "DMA"]

  def test_dsl_and_compile_time_rejections(self):
    g = Graph("errors", cores=1)
    a, b = g.l1((4, 16, 16), dtypes.bf16), g.l1((4, 16, 16), dtypes.bf16)
    for name in ("where", "mma", "elwadd", "elwsub", "elwmul", "zeros", "full", "splat", "stack", "lane", "lane_row", "lane_col", "sfpu"):
      assert not hasattr(g, name), name
    for fn, exc, msg in (
      (lambda: (a + 1.0) @ a, TypeError, "matmul multiplies L1"),
      (lambda: bh.full((16, 16), 1.0).pack(), TypeError, "in no graph"),
      (lambda: a.elwsub(b.T), ValueError, "the left one"),
      (lambda: a.T.elwmul(b.T), ValueError, "one operand"),
      (lambda: (a + 1.0).elwmul(b), TypeError, "pack math operands first"),
      (lambda: a.elwmul(g.l1((2, 16, 16), dtypes.bf16)), ValueError, "matching shapes"),
      (lambda: g.l1((16, 16), dtypes.f16).__setitem__(..., bh.zeros((16, 16))), None, None),
      (lambda: g.while_loop(True, max_trips=g.core.id), ValueError, "max_trips"),
      (lambda: g.l1((16, 16)).store_l1(0, 1), TypeError, None),
      (lambda: g.l1((16, 16), dtypes.i32).store_l1(256, 1), IndexError, None),
      (lambda: Graph("empty", cores=1).param("n", 3, 3), ValueError, "empty param"),
      (lambda: Graph("modulo", cores=1)._input(bh.Buffer((8, 16, 16)))[Graph("modulo2", cores=1).param("p", 0) % 16], IndexError, "outside"),
    ):
      if exc is not None:
        with pytest.raises(exc, match=msg): fn()
    with pytest.raises(ValueError, match="FP16 Pack_L1_Acc"): g.l1((16, 16), dtypes.f16)[...] += bh.zeros((16, 16))
    with pytest.raises(ValueError, match="outside control flow"):
      gl = Graph("late", cores=1)
      for _ in gl.loop(2): gl.param("n", 0, 4)

    def _bad_update(g):
      for _, s in g.loop(3, carry=dict(acc=bh.zeros((1, 16, 16)))): s.next(acc=bh.zeros((2, 16, 16)))
      return s.acc.pack()
    def _dup(g, x):
      out = g.dram(x)
      out[0] = x[0].read()
      return out
    def _esc_loop(g):
      for i in g.loop(3): pass
      return bh.splat(i).pack(to=g.l1((1, 16), dtypes.i32))
    def _esc_load(g, x):
      for _ in g.loop(3): v = x.read().scalar()
      return bh.splat(v).pack(to=g.l1((1, 16), dtypes.i32))
    def _leak(g):
      for _ in g.loop(4): v = g._dst(bh.zeros((16, 16)))
      v.pack()
    def _cond_oob(g, x):
      out = g.dram((1, 16, 16))
      for i in g.loop(3):
        with g.when(i == 1): x[i + 1].read()
      out[0] = x[0].read().pack()
      return out
    def _dyn_out(g, x):
      out = g.dram((2, 16, 16))
      out[g.param("pos", 0, 2)] = x[0].read().pack()
      return out
    def _bad_shard(g, x):
      out = g.dram(x)
      for i in g.shard(11): out[i] = x[i + 1].read().pack()
      return out
    def _shrink(g, x):
      out = g.dram(x)
      out[...] = x.read()
      return out[0]
    def _bad_branch(g, x, *, gap):
      n = g.param("n", 0, 4)
      with g.when(n < 2): v = g._dst(x[0])
      if gap:
        g._dst(x[1])
        with g.otherwise(): g._dst(x[1])
      return v.pack()
    def _stale(g, x):
      for _, s in g.loop(5, carry=dict(a=1)):
        inside = s.a
        s.next(a=s.a + 1)
      return x[inside].read()
    def _racy(g, x):
      for _ in g.while_loop(x.scalar(), max_trips=8): x.store_l1(0, 0)

    t1, t1_l1 = bh.Buffer((1, 16, 16)), bh.Buffer((16, 16), dtypes.f32, l1=True)
    for cores, fn, args, kw, exc, msg in (
      (1, _bad_update, (), {}, (TypeError, ValueError), "shape"),
      (2, _dup, (t1,), {}, ValueError, "duplicate"),
      (1, _esc_loop, (), {}, ValueError, "escapes its loop"),
      (1, _esc_load, (bh.Buffer((1, 16), dtypes.i32),), {}, ValueError, "escapes its region"),
      (1, _leak, (), {}, ValueError, "escapes"),
      (1, lambda g, x: x[1].read(), (t1,), {}, IndexError, "axis 0"),
      (1, _cond_oob, (bh.Buffer((2, 16, 16)),), {}, IndexError, "axis 0"),
      (1, _dyn_out, (t1,), {}, ValueError, "dynamic output write"),
      (4, _bad_shard, (bh.Buffer((11, 16, 16)),), {}, IndexError, "axis 0"),
      (1, lambda g, x: x.pack(relu=True, mask=(8, 8), fill=float("-inf")), (t1_l1,), {}, ValueError, "fill=-inf"),
      (1, lambda g, x: x.pack(dtypes.f16, mask=(8, 8), fill=float("-inf")), (t1_l1,), {}, TypeError, "f32 or bf16"),
      (1, _shrink, (bh.Buffer((2, 16, 16)),), {"to": "trace"}, ValueError, None),
      (1, lambda g, x: _bad_branch(g, x, gap=True), (bh.Buffer((2, 16, 16), l1=True),), {"to": "trace"}, ValueError, None),
      (1, lambda g, x: _bad_branch(g, x, gap=False), (bh.Buffer((2, 16, 16), l1=True),), {"to": "trace"}, ValueError, None),
      (1, _stale, (bh.Buffer((8, 16, 16)),), {}, ValueError, "escapes"),
      (1, _racy, (bh.Buffer((16, 16), dtypes.i32, l1=True),), {}, ValueError, "condition reads"),
      (1, lambda g, d: d.read().sort_step(8, 4).pack(), (bh.Buffer((3, 16, 16)),), {}, ValueError, None),
      (1, lambda g, d: d.read().sort().pack(), (bh.Buffer((3, 16, 16), dtypes.i32),), {}, TypeError, None),
    ):
      with pytest.raises(exc, match=msg): bh.kernel(fn, cores=cores).lower(*args, **kw)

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
      tr = bh.kernel(pick, cores=1, shift=shift).build(x, ids).trace
      assert tr.params == (("p", -shift, 7 - shift), ("q", 2, 7), ("r", -1, 4), ("free", -(1 << 31), (1 << 31) - 1))
      clamps = {id(v): v for o in tr.ops for m in (*o.src, *o.dst) for v in authored_ir._walk(m.offset) if v.op == "clamp"}
      assert [load_refs(v) != () for v in clamps.values()] == [True]
    with pytest.raises(IndexError, match=r"p needs \[0, 8\).*bh.kernel"):
      g = Graph("direct", cores=1)
      inp = g._input(x)
      out = g.dram(inp[0])
      out[...] = inp[g.param("p")].read()
      g._build(out)

    def maybe_bias(g, v, bias):
      o = g.dram(v)
      o[...] = v.read() if bias is None else v.read() + bias.read()
      return o
    k, bx = bh.kernel(maybe_bias, cores=1), bh.Buffer((16, 16))
    plain, biased = k.build(bx, None), k.build(bx, bx)
    assert (len(plain.trace.inputs), len(biased.trace.inputs)) == (1, 2) and plain.lower(bx, None).binary == k.lower(bx, None).binary
    with pytest.raises(TypeError, match="expected 1 input"): plain.lower(bx, bx)

  def test_read_depth_scratch_lifetime_and_source_tokens(self):
    @bh.kernel(cores=1)
    def stream(g, x, *, depth=None):
      scratch = g.l1((16, 16))
      for j in range(2):
        for i in g.loop(8): x[j, i].read(depth=depth).pack(to=scratch)
      x[0, 0] = scratch

    def depths(p):
      pl = p if p.placement is not None else p.trace.lower("place")
      return [pl.placement[o.dst[0].id].depth for o in pl.ops if o.kind == "DMA" and o.arg == "read"]

    card = type("Card", (), {"grid": P150, "l1_limits": (L1_END, DATA_BASE)})()
    x = bh.Buffer((2, 8, 16, 16), mem=Mem(card, 0, 16384, "dram"))
    assert depths(stream.lower(x)) == [8, 8]
    graph = Queue()
    assert stream.enqueue(graph, x) is None and graph.ops[0].writes == (x.mem,)
    card.l1_limits = (DATA_BASE + 3 * 1024,)
    small = stream.lower(x)
    assert depths(small) == [2, 2] and small.binary.l1_end <= card.l1_limits[0]
    with patch("tinybh.runtime.graph.CompiledQueue") as compiled:
      graph.compile()
      op = compiled.call_args.args[0][0]
      assert (op.payload[0], depths(compiled.call_args.kwargs["kernels"][op.payload[0].pid])) == (small.binary, [2, 2])
    with pytest.raises(L1Overflow): stream.specialize(depth=3).lower(x)
    card.l1_limits = (DATA_BASE + 2 * 1024,)
    with pytest.raises(L1Overflow, match="depth=1"): stream.lower(x)
    assert depths(stream.specialize(depth=1).lower(x)) == [1, 1]

    @bh.kernel(cores=1)
    def stream_out(g, a, *, out_depth=None):
      out = g.dram(a)
      for i in g.loop(a.shape[0]):
        if out_depth is None: out[i] = a[i].read() + 1.0
        else: out[i].write(a[i].read() + 1.0, depth=out_depth)
      return out
    y16 = bh.Buffer((16, 16, 16), dtypes.bf16)
    assert [p.placement[o.dst[0].id].depth for p in (stream_out.lower(y16, to="place"),) for o in p.ops if o.kind == "PACK"] == [8]
    p_d1 = stream_out.specialize(out_depth=1).lower(y16, to="place")
    assert [p_d1.placement[o.dst[0].id].depth for o in p_d1.ops if o.kind == "PACK"] == [1]

    t2d = bh.Buffer((32, 32), dtypes.bf16)
    add_2d_write = bh.kernel(lambda g, a, b: ((o := g.dram(a)), o.write(a.read().elwadd(b.read())), o)[2], cores=1)
    add_2d_dram = bh.kernel(lambda g, a, b: a.read().elwadd(b.read()).dram(dtypes.bf16), cores=1)
    assert add_2d_write.compile(t2d, t2d).image == add_2d_dram.compile(t2d, t2d).image
    assert not any(o.kind == "PACK" for o in bh.kernel(lambda g, a: a.read().dram(), cores=1).lower(t2d, to="trace").ops)
    with pytest.raises(IndexError, match="leading block"):
      bh.kernel(lambda g, a: ((o := g.dram(a)), o.__setitem__(slice(None), a.read()), o)[2], cores=1).lower(t2d)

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
    assert (buf_s.size, tile_s.size) == (4096, 1024) and not (buf_s.at < tile_s.end and tile_s.at < buf_s.end)
    with pytest.raises(L1Overflow): replace(tr, l1_limit=need - 64).lower(to="place")

    @bh.kernel(cores=1)
    def mm(g, a):
      for i, s in g.loop(2, carry=dict(acc=bh.zeros((16, 16)))): s.next(acc=s.acc + (a[i] @ a[0]))
      return s.acc.pack()
    pt = mm.lower(bh.Buffer((2, 16, 16), dtypes.bf16, l1=True), to="trace")
    unpack, start = next(o for o in pt.ops if o.kind == "UNPACK"), next(o for o in pt.ops if o.kind == "RANGE")
    for msg, extra in (("holds one token", [unpack, unpack]), ("nothing consumes", [unpack]), ("loop or branch", [unpack, start])):
      ops = extra if msg == "nothing consumes" else extra + [o for o in pt.ops if o.kind == "FPU"]
      with pytest.raises(ValueError, match=rf"test_lowering\.py:\d+: .*{msg}"):
        replace(pt, ops=tuple(replace(o, id=i) for i, o in enumerate(ops))).lower("select")

  def test_channel_and_peer_negative_checks(self):
    @bh.kernel(cores=4)
    def pipe(g, x):
      out, middle = g.dram(x), g.core[1:3]
      feed, done = g.channel((16, 16), x.dtype, depth=3, src=0, dst=middle), g.channel((16, 16), x.dtype, depth=3, src=middle, dst=3)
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
    for how, exc, err in (("cycle", ValueError, "cyclic"), ("order", ValueError, "deadlock"),
                          ("peer", ValueError, "roles"), ("dynamic", ValueError, "static"), ("dtype", TypeError, "dtype")):
      with pytest.raises(exc, match=err):
        bh.kernel(broken_chan, cores=2, how=how).lower(bh.Buffer((16, 16), dtypes.bf16 if how == "dtype" else dtypes.f32))

    def bad_peer(g, x, *, how):
      w = g.l1((16, 16), shared=True)
      w[...] = x.read()
      if how != "unpublished": g.barrier()
      if how == "read-only": w[...] = x.read()
      return w.remote_read(5)
    for how, err in (("read-only", "read-only"), ("unpublished", "published"), ("outside", "inside")):
      with pytest.raises(ValueError, match=err): bh.kernel(bad_peer, cores=4, how=how).lower(bh.Buffer((16, 16)))

  def test_print_uir_options_literals_and_inf(self):
    p = _activate.lower(*_act_args(7), to="trace")
    moved = replace(p, ops=tuple(replace(o, origin="/other/kernel.py:42" if o.id else "generated") for o in p.ops))
    assert print_uir(p) != print_uir(moved)
    text = print_uir(p, origins=False)
    assert text == print_uir(moved, origins=False) and "source " not in text and "@" not in text
    with pytest.raises(ValueError, match="trace"): print_uir(p.lower("select"))
    op = next(o for o in p.ops if isinstance(o.arg, Lanes) and not isinstance(o.arg.fn, str))
    inf_val = sf.LConst(struct.unpack(">f", (0x7F800000).to_bytes(4, "big"))[0])
    assert print_uir(replace(p, ops=tuple(replace(op, arg=Lanes(inf_val, True)) if o is op else o for o in p.ops)))

    @bh.kernel(cores=1)
    def masked_r6(g, x):
      o = g.dram((32, 32), dtypes.bf16)
      o[...] = (x.read() * (1 / 127) + 0.1).pack(dtypes.bf16, relu=6.0, mask=(19, 25))
      return o
    uir = print_uir(masked_r6.lower(bh.Buffer((32, 32), dtypes.f32), to="trace"))
    for tok in ("f32(1/127)", "f32(0.1)", "relu=6.0", "mask=(19, 25)"): assert tok in uir

  def test_lean_metadata_peer_xy_hints_blocks_and_queue_bufs(self):
    from tinybh.compiler.ir import LoopHint, RemoteRead, Route, ShardHint
    from tinybh.runtime.grid import P150

    @bh.kernel(cores=4)
    def rr_shard(g, x):
      s = g.l1((16, 16), dtypes.bf16, shared=True)
      x[g.core.id].read().pack(dtypes.bf16, to=s)
      g.barrier()
      peer = s.remote_read((g.core.id + 1) % 4)
      o = g.dram((4, 16, 16), dtypes.bf16)
      for i in g.shard(4): o[i] = (peer + x[i].read()).pack(dtypes.bf16)
      return o

    p = rr_shard.lower(bh.Buffer((4, 16, 16), dtypes.bf16), to="streams")
    by_id = {o.id: o for o in p.ops}
    assert len(next(o.arg for o in p.ops if isinstance(o.arg, RemoteRead)).peer_xy) == 2
    assert any(isinstance(h, ShardHint) and h.dims == (4,) and h.cores == 4 and by_id[h.opener].kind == "RANGE" for h in p.hints)
    assert bh.verify.check(rr_shard, lambda x: x.roll(-1, dims=0) + x, bh.Buffer((4, 16, 16), dtypes.bf16))

    @bh.kernel(cores=4)
    def route_and_loop_hint(g, x):
      routed, _ = x[g.core.id].read().route(to_core=g.core.id, capacity=1)
      for _, s in g.loop(2, carry=dict(acc=bh.zeros((16, 16))), hint=("sum", ("acc",))): s.next(acc=s.acc + routed[0])
      o = g.dram((4, 16, 16), dtypes.bf16)
      o[g.core.id] = s.acc.pack(dtypes.bf16)
      return o

    pr = route_and_loop_hint.lower(bh.Buffer((4, 16, 16), dtypes.bf16), to="streams")
    pr_by_id = {o.id: o for o in pr.ops}
    assert len(next(o.arg for o in pr.ops if isinstance(o.arg, Route)).peer_xy) == 2
    assert any(isinstance(h, LoopHint) and h.kind == "sum" and h.payload == ("acc",) and pr_by_id[h.opener].kind == "RANGE" for h in pr.hints)

    @bh.kernel(cores=4)
    def add1(g, x):
      o = g.dram(x)
      for i in g.shard(4): o[i] = (x[i].read() + 1.0).pack(dtypes.bf16)
      return o

    q, a, c = Queue(grid=P150), bh.Buffer((4, 16, 16), dtypes.bf16), bh.Buffer((4, 16, 16), dtypes.bf16)
    with q.block("layer0", inputs=(a,)) as blk:
      b = add1.enqueue(q, a)
      q.copy(c, b)
      blk.outputs = (c,)
    assert len(q.blocks) == 1
    assert (q.blocks[0].name, q.blocks[0].start, q.blocks[0].stop, q.blocks[0].inputs, q.blocks[0].outputs) == ("layer0", 0, 2, (a,), (c,))
    assert (q.ops[0].buf_reads, q.ops[0].buf_writes, q.ops[1].kind, q.ops[1].buf_reads, q.ops[1].buf_writes) == ((a,), (b,), "copy_local", (b,), (c,))
