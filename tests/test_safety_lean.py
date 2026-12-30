"""Adversarial Stage-4 IR tests for the Stage-4 `tinybh.verify.safety` verifier.

Every test below constructs or mutates a Stage-4 (`streams`) `KernelProgram` directly — bypassing
Python's frontend — to confirm that `check_safe_program` rejects every class of hang,
semaphore overflow, DValid leak, memory/control OOB, data race, collective mismatch, and ERISC exchange bug.
"""
from __future__ import annotations
from dataclasses import replace
import pytest
import tinybh as bh
from tinybh.compiler.ir import (
  BRISC, NCRISC, PACK, UNPACK, KernelProgram, Multicast, Op, Region, RemoteRead,
  Store, node, val,
)
from tinybh.compiler.lower import Sync
from tinybh.runtime.abi import DATA_BASE, KERNEL_CTRL, L1_END
from tinybh.verify import check_safe
from tinybh.verify.safety import check_safe_program
from tinygrad.dtype import dtypes


def _base_vadd_streams(trips: int = 4) -> KernelProgram:
  @bh.kernel(cores=1)
  def vadd(g, a, b):
    out = g.dram(a.shape, dtypes.bf16)
    for i in g.loop(trips):
      x = a[i].read(depth=2)
      y = b[i].read(depth=2)
      out[i] = (x + y).pack(dtypes.bf16, depth=2)
    return out
  a = bh.Buffer((trips, 32, 32), dtypes.bf16)
  b = bh.Buffer((trips, 32, 32), dtypes.bf16)
  return vadd.lower(a, b, to="streams")


def _base_simple_streams() -> KernelProgram:
  @bh.kernel(cores=1)
  def copy(g, a):
    out = g.dram(a.shape, dtypes.bf16)
    out[0] = (a[0].read() + 1.0).pack(dtypes.bf16)
    return out
  return copy.lower(bh.Buffer((1, 16, 16), dtypes.bf16), to="streams")


def _inject_syncs(p: KernelProgram, extra_ops: list[Op], stream_patches: dict[int, list[Op]]) -> KernelProgram:
  streams = list(p.streams)
  for r, ops in stream_patches.items():
    streams[r] = tuple(ops)
  return replace(p, ops=tuple(extra_ops), streams=tuple(streams))


class TestLeanSafetyVerifier:
  def test_valid_kernels_and_public_api(self):
    @bh.kernel(cores=1)
    def add1(g, a):
      out = g.dram(a.shape, dtypes.bf16)
      out[0] = (a[0].read() + 1.0).pack(dtypes.bf16)
      return out
    buf = bh.Buffer((1, 16, 16), dtypes.bf16)
    bk = add1.build(buf)
    assert check_safe(bk) is True
    assert check_safe(bk.lower(to="streams")) is True
    assert check_safe(bk.lower(to="trace")) is True

  def test_abba_and_3risc_deadlock_cycles_rejected(self):
    p = _base_simple_streams()
    # Build an AB-BA 0-credit deadlock between BRISC and NCRISC in top-level scope ()
    s1 = Op(-900, "SYNC", (), (), Sync(BRISC, NCRISC, "ab", credits=0, via="counter", slot=KERNEL_CTRL + 0x200), None, "test:1", ())
    s2 = Op(-901, "SYNC", (), (), Sync(NCRISC, BRISC, "ba", credits=0, via="counter", slot=KERNEL_CTRL + 0x210), None, "test:2", ())
    # BRISC waits on s2 BEFORE posting s1; NCRISC waits on s1 BEFORE posting s2 -> classic AB-BA hang!
    bad_abba = _inject_syncs(
      p,
      [*p.ops, s1, s2],
      {
        BRISC: [*p.streams[BRISC], replace(s2, role=BRISC), replace(s1, role=BRISC)],
        NCRISC: [*p.streams[NCRISC], replace(s1, role=NCRISC), replace(s2, role=NCRISC)],
      },
    )
    with pytest.raises(ValueError, match=r"SAFETY \[deadlock\]"):
      check_safe_program(bad_abba)

    # 3-RISC cycle: BRISC -> NCRISC -> TRISC0 -> BRISC (all 0-credit)
    c1 = Op(-910, "SYNC", (), (), Sync(BRISC, NCRISC, "c1", credits=0, via="counter", slot=KERNEL_CTRL + 0x200), None, "test:3", ())
    c2 = Op(-911, "SYNC", (), (), Sync(NCRISC, UNPACK, "c2", credits=0, via="counter", slot=KERNEL_CTRL + 0x210), None, "test:4", ())
    c3 = Op(-912, "SYNC", (), (), Sync(UNPACK, BRISC, "c3", credits=0, via="counter", slot=KERNEL_CTRL + 0x220), None, "test:5", ())
    bad_3 = _inject_syncs(
      p,
      [*p.ops, c1, c2, c3],
      {
        BRISC: [*p.streams[BRISC], replace(c3, role=BRISC), replace(c1, role=BRISC)],
        NCRISC: [*p.streams[NCRISC], replace(c1, role=NCRISC), replace(c2, role=NCRISC)],
        UNPACK: [*p.streams[UNPACK], replace(c2, role=UNPACK), replace(c3, role=UNPACK)],
      },
    )
    with pytest.raises(ValueError, match=r"SAFETY \[deadlock\]"):
      check_safe_program(bad_3)

  def test_sync_invariants_rejected(self):
    p = _base_simple_streams()
    sync_op = next(o for o in p.ops if o.kind == "SYNC")

    # 1. Non-TRISC using hardware semaphore
    bad_nontrisc = replace(
      p,
      ops=tuple(replace(o, arg=replace(o.arg, via="sem", slot=7)) if o.id == sync_op.id and o.arg.src == BRISC else o for o in p.ops),
    )
    if any(o.kind == "SYNC" and o.arg.via == "sem" and o.arg.src == BRISC for o in bad_nontrisc.ops):
      with pytest.raises(ValueError, match=r"SAFETY \[sync\]"):
        check_safe_program(bad_nontrisc)

    # 2. Hardware semaphore slot >= 8
    trisc_sync = next(o for o in p.ops if o.kind == "SYNC" and o.arg.via == "sem")
    bad_slot = replace(p, ops=tuple(replace(o, arg=replace(o.arg, slot=8)) if o.id == trisc_sync.id else o for o in p.ops))
    with pytest.raises(ValueError, match=r"SAFETY \[sync\]"):
      check_safe_program(bad_slot)

    # 3. Duplicate hardware semaphore slot across two SYNCs
    sem_syncs = [o for o in p.ops if o.kind == "SYNC" and o.arg.via == "sem"]
    if len(sem_syncs) >= 2:
      bad_dup = replace(p, ops=tuple(replace(o, arg=replace(o.arg, slot=sem_syncs[0].arg.slot)) if o.id == sem_syncs[1].id else o for o in p.ops))
      with pytest.raises(ValueError, match=r"SAFETY \[sync\]"):
        check_safe_program(bad_dup)

    # 4. SYNC missing from consumer stream
    streams = list(p.streams)
    streams[sync_op.arg.dst] = tuple(o for o in streams[sync_op.arg.dst] if o.id != sync_op.id)
    with pytest.raises(ValueError, match=r"SAFETY \[sync\]"):
      check_safe_program(replace(p, streams=tuple(streams)))

    # 5. Hardware semaphore overflow > 15 in a 20-trip loop (credits=14 + DValid return cost 2 + 1 = 17 > 15)
    p_loop = _base_vadd_streams(trips=20)
    loop_op = next(o for o in p_loop.ops if o.kind == "RANGE")
    loop_scope = (loop_op.id,)
    ovf = Op(-950, "SYNC", (), (), Sync(UNPACK, PACK, "ovf", credits=14, via="sem", slot=7), None, "test:ovf", loop_scope)
    def insert_ovf(ops_seq, role=None):
      out = []
      for o in ops_seq:
        if o.kind == "END" and o.arg.opener == loop_op.id:
          out.append(ovf if role is None else replace(ovf, role=role))
        out.append(o)
      return tuple(out)
    p_ovf = replace(
      p_loop,
      ops=insert_ovf(p_loop.ops),
      streams=tuple(insert_ovf(st, role=r) if r in (UNPACK, PACK) else st for r, st in enumerate(p_loop.streams)),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[sync\]"):
      check_safe_program(p_ovf)

  def test_dvalid_violations_rejected(self):
    p = _base_simple_streams()
    unpack_a = next(o for o in p.ops if o.kind == "UNPACK" and o.dst and o.dst[0].space == "A")
    # 1. Dangling SrcA token at exit (append an extra UNPACK -> SrcA at end of ops)
    dangling = replace(p, ops=(*p.ops, replace(unpack_a, id=-800, scope=())))
    with pytest.raises(ValueError, match=r"SAFETY \[dvalid\]"):
      check_safe_program(dangling)

    # 2. Double-unpack overwrite (insert duplicate UNPACK -> SrcA right before the original)
    idx = next(i for i, o in enumerate(p.ops) if o.id == unpack_a.id)
    dup = replace(p, ops=(*p.ops[:idx], replace(unpack_a, id=-801), *p.ops[idx:]))
    with pytest.raises(ValueError, match=r"SAFETY \[dvalid\]"):
      check_safe_program(dup)

  def test_bounds_violations_rejected(self):
    p = _base_simple_streams()
    # 1. L1 slot below DATA_BASE
    l1_vid = next(k for k, s in p.placement.items() if s.output is None and s.at >= DATA_BASE)
    bad_lo = replace(p, placement={**p.placement, l1_vid: replace(p.placement[l1_vid], at=DATA_BASE - 64)})
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(bad_lo)

    # 2. L1 slot past l1_limit
    bad_hi = replace(p, placement={**p.placement, l1_vid: replace(p.placement[l1_vid], at=L1_END - 16, size=64)})
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(bad_hi)

    # 3. Dst slot past 256 rows
    dst_vid = next(k for k, s in p.placement.items() if s.output is None and s.at < DATA_BASE)
    bad_dst = replace(p, placement={**p.placement, dst_vid: replace(p.placement[dst_vid], at=240, size=32)})
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(bad_dst)

    # 4. MemRef offset past root buffer extent
    dma_op = next(o for o in p.ops if o.kind == "DMA" and o.src)
    oob_src = replace(dma_op.src[0], offset=val(99))
    bad_off = replace(p, ops=tuple(replace(o, src=(oob_src, *o.src[1:])) if o.id == dma_op.id else o for o in p.ops))
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(bad_off)

    # 5. Scalar store index past buffer word count
    buf_ref = next(o.dst[0] for o in p.ops if o.dst and o.dst[0].space == "L1")
    oob_store = Op(-850, "SCALAR", (), (buf_ref,), Store(val(buf_ref.nbytes // 4), val(1)), BRISC, "test:store", ())
    bad_store = replace(p, ops=(*p.ops, oob_store))
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(bad_store)

  def test_cross_risc_data_race_rejected(self):
    p = _base_simple_streams()
    # Drop the BRISC -> UNPACK SYNC so UNPACK reads L1 before BRISC finishes DMA read!
    br_to_un = next(o for o in p.ops if o.kind == "SYNC" and o.arg.src == BRISC and o.arg.dst == UNPACK)
    racy = replace(
      p,
      ops=tuple(o for o in p.ops if o.id != br_to_un.id),
      streams=tuple(tuple(o for o in st if o.id != br_to_un.id) for st in p.streams),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[race\]"):
      check_safe_program(racy)

    # Conditional race: wrap the BRISC -> UNPACK SYNC inside an IF(param) so it doesn't run when param==0!
    cond_r = Region(860, node("param", (), (0, "flag"), 0, 1))
    if_op = Op(860, "IF", (), (), cond_r, None, "test:if", ())
    end_op = Op(861, "END", (), (), cond_r, None, "test:end", ())
    def wrap_sync(seq, role=None):
      out = []
      for o in seq:
        if o.id == br_to_un.id:
          out.extend((if_op, replace(o, scope=(860,), role=role), end_op))
        else:
          out.append(o)
      return tuple(out)
    racy_if = replace(
      p,
      params=(("flag", 0, 1),),
      ops=wrap_sync(p.ops, role=None),
      streams=tuple(wrap_sync(st, role=r) if r in (BRISC, UNPACK) else st for r, st in enumerate(p.streams)),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[race\]"):
      check_safe_program(racy_if)

  def test_regions_violations_rejected(self):
    p = _base_vadd_streams(trips=2)
    # 1. Negative loop bound
    rng = next(o for o in p.ops if o.kind == "RANGE")
    bad_neg = replace(
      p,
      ops=tuple(replace(o, arg=replace(o.arg, bound=node("const", (), -1, -1, -1))) if o.id == rng.id else o for o in p.ops),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[regions\]"):
      check_safe_program(bad_neg)

    # 2. Unbalanced END removed from one stream
    streams = list(p.streams)
    streams[BRISC] = tuple(o for o in streams[BRISC] if o.kind != "END")
    with pytest.raises(ValueError, match=r"SAFETY \[regions\]"):
      check_safe_program(replace(p, streams=tuple(streams)))

  def test_collective_and_exchange_violations_rejected(self):
    # 1. Broken Send bijection (two senders to (0,0), nobody sending to (0,1))
    @bh.kernel(cores=2)
    def bad_send(g, x): return x.send(to=(0, 0), source=(0, 0))
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      bad_send.lower(bh.Buffer((16, 16), l1=True))

    # 2. Broken Gather duplicate slot
    @bh.kernel(cores=2)
    def bad_gather(g, x): return x.gather(root=(0, 0), at=0, count=2)
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      bad_gather.lower(bh.Buffer((16, 16), l1=True))

    # 3. Mismatched ERISC exchange byte sizes
    @bh.kernel(cores=2)
    def bad_exchange(g, a, b):
      a.exchange()
      return b.exchange()
    with pytest.raises(ValueError, match=r"SAFETY \[exchange\]"):
      bad_exchange.lower(bh.Buffer((16, 16), dtypes.bf16, l1=True), bh.Buffer((32, 32), dtypes.bf16, l1=True))

  def test_noc_overlaps_and_invalid_multicasts_rejected(self):
    @bh.kernel(cores=4)
    def row_mcast(g, x): return x.mcast(to=g.core.col)
    p = row_mcast.lower(bh.Buffer((16, 16), dtypes.bf16, l1=True), to="streams")
    mc_op = next(o for o in p.ops if isinstance(o.arg, Multicast))
    noc_bit = 1 << 24  # col mcast uses NoC 1 (NCRISC)

    def with_mcast(m: Multicast, role=None) -> KernelProgram:
      r = mc_op.role if role is None else role
      return replace(
        p,
        ops=tuple(replace(o, arg=m, role=r) if o.id == mc_op.id else o for o in p.ops),
        streams=tuple(tuple(replace(o, arg=m, role=r) if o.id == mc_op.id else o for o in st) for st in p.streams),
      )

    # 1. Overlapping multicast rectangles: workers 0,1 and workers 2,3 both claim rect (0,0)..(0,1) with different leaders!
    p00, p01, p02 = (2 << 6) | 1, (3 << 6) | 1, (4 << 6) | 1
    rect01 = val(p00 | (p01 << 12) | noc_bit)
    cid = node("special", (), "id", 0, 3)
    target_overlap = (cid < 2).where(p00 | noc_bit, p02 | noc_bit)
    leader_overlap = (cid == 0) | (cid == 2)
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(with_mcast(Multicast(leader_overlap, target_overlap, rect01, val(1), 1)))

    # 2. Wraparound rectangle (StartY > EndY wraps around the 17x12 torus!)
    p03 = (5 << 6) | 1
    rect_wrap = val(p03 | (p00 << 12) | noc_bit)  # lo=y3 > hi=y0!
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(with_mcast(Multicast(cid == 0, val(p00 | noc_bit), rect_wrap, val(3), 1)))

    # 3. Multicast rectangle touching DRAM column x=0 (phys px=0) or ARC column (phys px=8)
    dram_coord = (2 << 6) | 0
    rect_dram = val(dram_coord | (p03 << 12) | noc_bit)
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(with_mcast(Multicast(cid == 0, val(p00 | noc_bit), rect_dram, val(3), 1)))

    # 4. Multicast rectangle extending into inactive worker (0, 4) when cores=4
    p04 = (6 << 6) | 1
    rect_inactive = val(p00 | (p04 << 12) | noc_bit)
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(with_mcast(Multicast(cid == 0, val(p00 | noc_bit), rect_inactive, val(4), 1)))

    # 5. Two leaders inside one multicast group (peers wait forever / count mismatch)
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(with_mcast(replace(mc_op.arg, leader=(cid == 0) | (cid == 1))))

    # 6. NIU / RISC ownership collision: NoC 1 multicast placed on BRISC (which owns NoC 0!)
    with pytest.raises(ValueError, match=r"SAFETY \[noc\]"):
      check_safe_program(with_mcast(mc_op.arg, role=BRISC))

    # 7. Overlapping L1-to-L1 NoC copy (`dmaL1Copy` where src and dst share the exact same L1 buffer/slot)
    @bh.kernel(cores=1)
    def l1_cp(g, x):
      a = x.read()
      b = a.l1_copy()
      return b
    p_cp = l1_cp.lower(bh.Buffer((1, 16, 16), dtypes.bf16), to="streams")
    cp_op = next(o for o in p_cp.ops if o.kind == "DMA" and o.arg == "l1_copy")
    # Force same-buffer self-overlap (src.id == dst.id at offset 0)
    bad_cp = replace(p_cp, ops=tuple(replace(o, dst=(o.src[0],)) if o.id == cp_op.id else o for o in p_cp.ops))
    with pytest.raises(ValueError, match=r"SAFETY \[noc\]"):
      check_safe_program(bad_cp)

    # 8. RemoteRead targeting an invalid/DRAM physical coordinate (x=0, y=2 -> DRAM col 0)
    @bh.kernel(cores=2)
    def rread(g, x):
      w = g.l1((16, 16), shared=True)
      w[...] = x.read()
      g.barrier()
      return w.remote_read(0)
    p_rr = rread.lower(bh.Buffer((16, 16)), to="streams")
    rr_op = next(o for o in p_rr.ops if isinstance(o.arg, RemoteRead))
    bad_rr = replace(p_rr, ops=tuple(replace(o, arg=RemoteRead(val(dram_coord))) if o.id == rr_op.id else o for o in p_rr.ops))
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(bad_rr)

  def test_hardened_soundness_regressions(self):
    spec = bh.Buffer((16, 16), dtypes.f32)

    # 1. Escaped guarded Val bounds (`buf[p].offset`) rejected in DSL frontend
    @bh.kernel(cores=1)
    def escape_offset(g, x):
      p = g.param("p", -(1 << 30), 1 << 30)
      buf = g.l1((4, 16, 16), dtypes.i32)
      buf.store_l1(0, 0)
      with g.when((p >= 0) & (p < 4)):
        forged = buf[p].offset
      buf.store_l1(forged, 1)
      y = g.dram(x)
      y[...] = x.read()
      return y
    with pytest.raises(IndexError, match="outside"):
      escape_offset.lower(spec, to="streams")

    # 2. Forged Val vmin/vmax in raw Stage-4 IR rejected by Lean interval verifier
    @bh.kernel(cores=1)
    def ok_store(g, x):
      p = g.param("p", -(1 << 30), 1 << 30)
      buf = g.l1((4, 16, 16), dtypes.i32)
      buf.store_l1(0, 0)
      with g.when((p >= 0) & (p < 4)):
        buf.store_l1(p.clamp(0, 3), 1)
      y = g.dram(x)
      y[...] = x.read()
      return y
    p_st = ok_store.lower(spec, to="streams")
    st_in_if = next(o for o in p_st.ops if o.kind == "SCALAR" and isinstance(o.arg, Store) and o.scope)
    # Forge a Store outside the IF using a forged param Val claiming (vmin=0, vmax=3)
    forged_st = replace(st_in_if, id=-970, scope=(), arg=Store(node("param", (), (0, "p"), 0, 3), val(1)))
    p_forged = replace(p_st, ops=(*p_st.ops, forged_st))
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(p_forged)

    # 3. Spoofed out-of-bounds `load_l1` inside Store.value rejected by Lean
    buf_ref = st_in_if.dst[0]
    bad_load_val = node("load_l1", (val(99999),), buf_ref, -(1 << 31), (1 << 31) - 1)
    bad_load_op = Op(-971, "SCALAR", (), (buf_ref,), Store(val(0), bad_load_val), BRISC, "test:load_oob", ())
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(replace(p_st, ops=(*p_st.ops, bad_load_op)))

    # 4. Dynamic `send()` (loop index with broken bijection, and param coordinate) rejected by Lean
    @bh.kernel(cores=1)
    def hang_send(g, x):
      y = g.dram(x)
      for i in g.loop(1):
        y[...] = x.read().send(to=(0, i), source=(0, i), when=1, recv_when=0)
      return y
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      hang_send.lower(spec, to="streams")

    @bh.kernel(cores=1)
    def bad_noc_send(g, x):
      px = g.param("px", -2, 64)
      py = g.param("py", -2, 64)
      y = g.dram(x)
      y[...] = x.read().send(to=(px, py), source=(px, py), when=1, recv_when=1)
      return y
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      bad_noc_send.lower(spec, to="streams")

    # 5. Dynamic `gather()` (loop index with broken sender count) rejected by Lean
    @bh.kernel(cores=1)
    def hang_gather(g, x):
      y = g.dram((2, *x.shape), x.dtype)
      for i in g.loop(1):
        y[...] = x.read().gather(root=(0, 0), at=i, count=2, when=0, root_when=1)
      return y
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      hang_gather.lower(spec, to="streams")

    # 6. Cross-iteration loop backedge ring-credit race (`credits > depth - 1` or missing backedge SYNC)
    p_ring = _base_vadd_streams(trips=4)
    ring_sync = next(o for o in p_ring.ops if o.kind == "SYNC" and o.arg.credits == 1)
    bad_credits = replace(
      p_ring,
      ops=tuple(replace(o, arg=replace(o.arg, credits=2)) if o.id == ring_sync.id else o for o in p_ring.ops),
      streams=tuple(tuple(replace(o, arg=replace(o.arg, credits=2)) if o.id == ring_sync.id else o for o in st) for st in p_ring.streams),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[race\]"):
      check_safe_program(bad_credits)

    no_backedge = replace(
      p_ring,
      ops=tuple(o for o in p_ring.ops if o.id != ring_sync.id),
      streams=tuple(tuple(o for o in st if o.id != ring_sync.id) for st in p_ring.streams),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[race\]"):
      check_safe_program(no_backedge)

    # 7. Sub-group `RemoteRead` targeting a peer outside the publishing barrier rectangle rejected
    @bh.kernel(cores=20)
    def sub_rread(g, x):
      w = g.l1((16, 16), shared=True)
      w[...] = x.read()
      g.barrier(g.core.row)
      return w.remote_read((1 - g.core.x, g.core.y))
    p_sub = sub_rread.lower(spec, to="streams")
    assert check_safe_program(p_sub) is True
    rr_sub = next(o for o in p_sub.ops if isinstance(o.arg, RemoteRead))
    # Point every worker to physical (x=0, y=1) -> row 1, which is OUTSIDE row 0's barrier group!
    other_row_phys = (3 << 6) | 1
    bad_sub_rr = replace(p_sub, ops=tuple(replace(o, arg=RemoteRead(val(other_row_phys))) if o.id == rr_sub.id else o for o in p_sub.ops))
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(bad_sub_rr)

    # 8. `while_loop` test reading a buffer mutated inside its own body rejected in Lean
    @bh.kernel(cores=1)
    def ok_while(g, x, lim):
      l = lim.read().scalar(0)
      out = g.dram(x)
      t = x.read()
      for _, s in g.loop(4, cond=lambda i, s: s.k < l, carry=dict(acc=bh.zeros((16, 16)), k=0)):
        s.next(acc=s.acc + t, k=s.k + 1)
      out[...] = s.acc
      return out
    p_wh = ok_while.lower(spec, bh.Buffer((16, 16), dtypes.i32), to="streams")
    assert check_safe_program(p_wh) is True
    rng_wh = next(o for o in p_wh.ops if o.kind == "RANGE")
    # Inject a Store writing to the buffer read by rng_wh.arg.test inside the loop body
    lim_ref = next(o.dst[0] for o in p_wh.ops if o.kind == "DMA" and o.dst[0].dtype is dtypes.i32)
    mut_op = Op(-980, "SCALAR", (), (lim_ref,), Store(val(0), val(0)), BRISC, "test:while_mut", (rng_wh.id,))
    ins_at = next(i for i, o in enumerate(p_wh.ops) if o.id == rng_wh.id) + 1
    bad_wh = replace(p_wh, ops=(*p_wh.ops[:ins_at], mut_op, *p_wh.ops[ins_at:]))
    with pytest.raises(ValueError, match=r"SAFETY \[bounds\]"):
      check_safe_program(bad_wh)

    # 10. Reject unknown sync transport (fail-closed)
    p_base = _base_simple_streams()
    first_sync = next(o for o in p_base.ops if o.kind == "SYNC")
    bad_via = replace(p_base, ops=tuple(replace(o, arg=replace(o.arg, via="bogus")) if o.id == first_sync.id else o for o in p_base.ops))
    with pytest.raises(ValueError, match=r"SAFETY \[sync\]"):
      check_safe_program(bad_via)

  def test_gap_a_cross_scope_deadlock_and_branch_exclusivity(self):
    p = _base_simple_streams()
    flag = node("param", (), (0, "flag"), 0, 1)
    r_if = Region(920, flag)
    if_op, else_op, end_op = Op(920, "IF", (), (), r_if, None, "test:if", ()), Op(921, "ELSE", (), (), r_if, None, "test:else", ()), Op(922, "END", (), (), r_if, None, "test:end", ())
    s_out = Op(-920, "SYNC", (), (), Sync(BRISC, NCRISC, "out", credits=0, via="counter", slot=KERNEL_CTRL + 0x200), None, "test:out", ())
    s_in = Op(-921, "SYNC", (), (), Sync(NCRISC, BRISC, "in", credits=0, via="counter", slot=KERNEL_CTRL + 0x210), None, "test:in", (920,))
    # Gap A: BRISC waits on s_in inside IF before posting s_out in outer scope; NCRISC waits on s_out in outer scope before posting s_in inside IF!
    bad_cross = replace(
      p,
      params=(("flag", 0, 1),),
      ops=(*p.ops, if_op, s_in, end_op, s_out),
      streams=tuple(
        (*st, if_op, replace(s_in, role=BRISC), end_op, replace(s_out, role=BRISC)) if r == BRISC else
        (*st, replace(s_out, role=NCRISC), if_op, replace(s_in, role=NCRISC), end_op) if r == NCRISC else st
        for r, st in enumerate(p.streams)
      ),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[deadlock\]"):
      check_safe_program(bad_cross)

    # Opposite-direction SYNCs in mutually exclusive THEN vs ELSE branches must NOT deadlock!
    s_then = Op(-922, "SYNC", (), (), Sync(BRISC, NCRISC, "th", credits=0, via="counter", slot=KERNEL_CTRL + 0x200), None, "test:th", (920,))
    s_else = Op(-923, "SYNC", (), (), Sync(NCRISC, BRISC, "el", credits=0, via="counter", slot=KERNEL_CTRL + 0x210), None, "test:el", (~920,))
    ok_branch = replace(
      p,
      params=(("flag", 0, 1),),
      ops=(*p.ops, if_op, s_then, else_op, s_else, end_op),
      streams=tuple(
        (*st, if_op, replace(s_then, role=r), else_op, replace(s_else, role=r), end_op) if r in (BRISC, NCRISC) else st
        for r, st in enumerate(p.streams)
      ),
    )
    assert check_safe_program(ok_branch) is True

  def test_gap_b_dram_race_and_remote_read_mutation(self):
    # 1. Cross-RISC DRAM race: BRISC reads DRAM %0 while NCRISC writes DRAM %0 from a distinct L1 input, with SYNC stripped
    @bh.kernel(cores=1)
    def rw_dram(g, a, b_l1):
      x = a[0].read()
      a[0] = b_l1
      return x
    p = rw_dram.lower(bh.Buffer((1, 16, 16), dtypes.bf16), bh.Buffer((1, 16, 16), dtypes.bf16, l1=True), to="streams")
    assert check_safe_program(p) is True
    racy_dram = replace(
      p,
      ops=tuple(o for o in p.ops if o.kind != "SYNC"),
      streams=tuple(tuple(o for o in st if o.kind != "SYNC") for st in p.streams),
    )
    with pytest.raises(ValueError, match=r"SAFETY \[race\]"):
      check_safe_program(racy_dram)

    # 2. RemoteRead published shared L1 mutated after the publishing barrier
    spec = bh.Buffer((16, 16), dtypes.f32)
    @bh.kernel(cores=2)
    def rread_ok(g, x):
      w = g.l1((16, 16), shared=True)
      w[...] = x.read()
      g.barrier()
      return w.remote_read(0)
    p_rr = rread_ok.lower(spec, to="streams")
    assert check_safe_program(p_rr) is True
    rr_op = next(o for o in p_rr.ops if isinstance(o.arg, RemoteRead))
    mut_after = Op(-990, "SCALAR", (), (rr_op.src[0],), Store(val(0), val(1)), BRISC, "test:mut_after", ())
    bad_rr_mut = replace(p_rr, ops=(*p_rr.ops, mut_after))
    with pytest.raises(ValueError, match=r"SAFETY \[collective\]"):
      check_safe_program(bad_rr_mut)

  def test_gap_c_preloop_pack_to_inloop_load_l1_and_fused_post_drain(self):
    # 1. Regression for lower.py: pre-loop PACK into cur_idx followed by in-loop load_l1 and loop-tail PACK into cur_idx
    # must emit a TRISC2 -> BRISC SYNC before the loop (so check_safe passes and BRISC doesn't race on iter 0).
    @bh.kernel(cores=1)
    def loop_ptr_chase(g, ptrs, data):
      out = g.dram((4, 16, 16), dtypes.f32)
      cur = g.l1((16, 16), dtypes.i32)
      cur[...] = ptrs[0].read()
      for i in g.loop(4):
        slot = cur.scalar(0).clamp(0, 3)
        out[i] = (data[slot].read() + 1.0).pack(dtypes.f32)
        cur[...] = ptrs[(i + 1).clamp(0, 3)].read()
      return out
    p = loop_ptr_chase.lower(bh.Buffer((4, 16, 16), dtypes.i32), bh.Buffer((4, 16, 16), dtypes.f32), to="emit")
    assert check_safe_program(p) is True
    # 2. Regression for emit.py Gap C1: a loop ending in DMA + fused SYNC must mark dma_dirty=True at loop entry
    # so load_l1 at the top of the loop emits a FW_WAIT (drain) on BRISC inside the loop body!
    @bh.kernel(cores=1)
    def fused_loop_load(g, a, idx_buf):
      out = g.dram((4, 16, 16), dtypes.f32)
      idx_l1 = idx_buf.read()
      for i in g.loop(4):
        sel = idx_l1.scalar(i).clamp(0, 3)
        out[i] = (a[sel].read(depth=2) + 1.0).pack(dtypes.f32, depth=2)
      return out
    pe = fused_loop_load.lower(bh.Buffer((4, 16, 16), dtypes.f32), bh.Buffer((16, 16), dtypes.i32), to="emit")
    assert check_safe_program(pe) is True
    from tinybh.runtime import abi
    brisc_asm = pe.assembly[BRISC]
    # Verify there is a drain call (call FW_WAIT with a0=0) inside the loop (before the backward branch)!
    loop_back = max(i for i, inst in enumerate(brisc_asm) if inst.op == "blt")
    loop_lbl = brisc_asm[loop_back].label
    loop_start = next(i for i, inst in enumerate(brisc_asm) if inst.op == "label" and inst.label == loop_lbl)
    assert any(inst.op == "call" and inst.imm == abi.FW_WAIT for inst in brisc_asm[loop_start:loop_back])

