"""Control flow, cross-TRISC pipelines, Dst half-rotation, L1 rings, raw_kernel & offline codegen."""
from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.autogen import cfg, tensix as tt
from tinybh.compiler.ir import MATH, PACK, UNPACK
from .harness import L1_BW, O, TRIPS, Steady, hw, inner_loop, lower, measure, pack_floor, profile, read_l1, tx, upload_l1


def overlapped(g, a, b, *, trips, k, negate=False):
  shape = (a.shape[1], b.shape[0], 16, 16)
  total = g.l1(shape)
  for i in g.loop(trips):
    for _, c in g.loop(k, carry=dict(acc=bh.zeros(shape))):
      c.next(acc=c.acc + a[i % 2] @ b)
    total[...] += -c.acc if negate else c.acc
  return total


def two_maps(g, x, *, trips):
  for _, c in g.loop(trips, carry=dict(u=x[:8], v=x[8:])):
    c.next(u=-c.u, v=abs(c.v))
  return c.u.pack(), c.v.pack()


def format_switch(g, a, b, *, trips):
  x, y = g.l1(a.shape), g.l1(b.shape, dtypes.f16)
  x[...], y[...] = a, b
  for _ in g.loop(trips - 1):
    a.pack(to=x, add=True)
    b.pack(to=y, add=True)
  return x, y


def roundtrip(g, x, *, trips):
  for _, c in g.loop(trips, carry=dict(v=x)): c.next(v=c.v.pack())
  return c.v.pack()


def indexed_sum(g, x, *, trips):
  for i, c in g.loop(trips, carry=dict(total=bh.zeros((4, 16, 16)))):
    c.next(total=c.total + x[i % 2])
  return c.total.pack()


def swap(g, x, *, trips):
  for _, c in g.loop(trips, carry=dict(u=x[:4], v=x[4:])): c.next(u=c.v, v=c.u)
  return c.u.pack(), c.v.pack()


def branch(g, x, *, trips):
  for i, c in g.loop(trips, carry=dict(v=x)):
    c.next(v=(i % 2 == 0).where(c.v * -1., c.v + 1.))
  return c.v.pack()


def nested_maps(g, x):
  trips = g.param("trips", 1, 8194)
  for _, c in g.loop(trips, carry=dict(u=x[:4], v=x[4:])):
    for _, a in g.loop(3, carry=dict(v=c.u)): a.next(v=1. - a.v)
    for _, b in g.loop(2, carry=dict(v=c.v)): b.next(v=2. - b.v)
    c.next(u=a.v, v=b.v)
  return c.u.pack(), c.v.pack()


def residual_mma(g, a, b, bias, *, trips):
  residual = g._dst(bias)
  total = g.l1(bias.shape)
  for i in g.loop(trips):
    for _, c in g.loop(4, carry=dict(acc=bh.zeros(bias.shape))):
      c.next(acc=c.acc + a[i % 2] @ b)
    total[...] += c.acc + residual
  return total


def changing_store(g, x, *, trips, stages, dtype):
  for _, c in g.loop(trips, carry=dict(v=x)): c.next(v=-c.v.pack(dtype, depth=stages))
  return c.v.pack()


def changing_pack(g, x, *, trips, dtype):
  total = g.l1((4, 16, 16), dtype)
  for i in g.loop(trips): x[i % 2].pack(to=total, add=i > 0)
  return total


@hw
def test_control_flow_and_dsl_features(card):
  x = np.random.default_rng(27).integers(-8, 9, (8, 16, 16)).astype(np.float32)
  profile(card, "ctrl parallel copies", swap, dtypes.f32, (x,),
          lambda n: (x[4:], x[:4]) if n % 2 else (x[:4], x[4:]), 4097, Steady(192.0, 206.0))
  profile(card, "ctrl scalar where", branch, dtypes.f32, (x[:4],),
          lambda n: (-x[:4], 1 - x[:4], x[:4] - 1, x[:4])[(n - 1) % 4], 4099, Steady(96.0, 118.0))
  a, b = np.random.default_rng(201).integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  profile(card, "ctrl nested maps", nested_maps, dtypes.f32, (np.concatenate([a, b], axis=0),),
          lambda n: (1 - a if n % 2 else a, b), 2049, Steady(5 * 32 * 3, 575.0), dynamic=True)

  @bh.kernel(cores=1)
  def while_store(g, counts, *, trips):
    out = g.l1((1, 16), dtypes.i32)
    for i, s in g.while_loop(lambda i, s: s.total < 1000000, max_trips=trips, carry=dict(total=0)):
      out.store_l1(i % 16, s.total)
      s.next(total=s.total + counts.scalar(i % 16))
    out.store_l1(0, s.total)
    return out
  cnt = upload_l1(card, np.ones((1, 16), np.int32), dtypes.i32)
  try:
    def enq_while(graph, n):
      return while_store.specialize(trips=n).enqueue(graph, cnt, timed=True)
    measure(card, "ctrl RV32 while+store", enq_while, lambda n: lambda got: np.testing.assert_equal(int(got[0, 0]), n),
            2048, Steady(16.0, 62.0), lo=512)
  finally:
    cnt.free()

  @bh.kernel(cores=1)
  def when_otherwise_and_blocks(g, x, out_mut):
    sel = g.param("sel", 0, 2)
    acc = g.l1((16, 16), dtypes.f32)
    for blk in g.blocks(7, 2, first=1, last=1):
      chunk = x[blk]
      if blk.length == 2:
        chunk = chunk.view(1, 2, 16, 16).view(2, 16, 16)
      for j in range(blk.length):
        s = chunk[j]
        if blk.first and j == 0:
          with g.when(sel == 1): acc[...] = s * 2.0
          with g.otherwise(): acc[...] = s * -1.0
        else:
          acc[...] += s
    cnt = g.l1((1, 16), dtypes.i32)
    cnt.store_l1(0, 0)
    for i in g.while_loop(lambda i: i < 3, max_trips=6):
      cnt.store_l1(i + 1, i * 10 + 1)
    out_mut[...] = acc + bh.splat(cnt.scalar(3), (16, 16)).cast(dtypes.f32)
    return acc

  x7 = np.random.default_rng(77).integers(-3, 4, (7, 16, 16)).astype(np.float32)
  bx7 = upload_l1(card, x7, dtypes.f32)
  bmut = upload_l1(card, np.zeros((16, 16), np.float32), dtypes.f32)
  try:
    @bh.jit
    def run_jit(v, m, sel): return when_otherwise_and_blocks(v, m, sel=sel)
    sel_v = bh.Variable("sel", 0, 1)
    res = None
    for sv in (0, 1):
      res = run_jit(bx7, bmut, sel_v.bind(sv))
      exp = x7[0] * (2.0 if sv else -1.0) + x7[1:].sum(axis=0)
      np.testing.assert_array_equal(read_l1(res), exp)
      np.testing.assert_array_equal(read_l1(bmut), exp + 21.0)
    if res is not None: res.free()
  finally:
    bx7.free(); bmut.free()

  @bh.kernel(cores=1)
  def reload_word(g, x, *, dma):
    w, out = g.l1((16, 16), dtypes.i32), g.l1((2, 1, 16), dtypes.i32)
    for i in range(2):
      if dma: x[i].l1_copy(to=w)
      else: w[...] = x[i]
      out[i] = bh.splat(w.scalar())
    return out
  vals = np.repeat(np.array([123, 123456], np.int32), 256).reshape(2, 16, 16)
  bv = upload_l1(card, vals, dtypes.i32)
  try:
    for dma in (False, True):
      o = reload_word.specialize(dma=dma)(bv)
      try: np.testing.assert_array_equal(read_l1(o), vals[:, :1])
      finally: o.free()
  finally: bv.free()

  @bh.kernel(cores=1)
  def prefix(g, counts):
    limit = g.param("limit", 0, 33)
    offsets = g.l1(counts)
    for i, s in g.while_loop(lambda i, s: (s.total < limit) & (counts.scalar(i) != 0), max_trips=8, carry=dict(total=0, a=3, b=-2)):
      offsets.store_l1(i, s.total)
      s.next(total=s.total + counts.scalar(i), a=s.b, b=s.a)
    for j, v in enumerate((s.total, s.a, s.b)): offsets.store_l1(8 + j, v)
    offsets.store_l1(11, offsets.scalar(8))
    return offsets
  for length in (0, 5, 8):
    counts = np.full((16, 16), 2, np.int32); counts[0, length] = 0
    bc = upload_l1(card, counts, dtypes.i32)
    try:
      for lim in (0, 1, 6, 32):
        o = prefix(bc, limit=lim)
        try:
          out = read_l1(o)[0]
          n = min((lim + 1) // 2, length, 8)
          np.testing.assert_array_equal(out[:n], 2 * np.arange(n))
          np.testing.assert_array_equal(out[8:12], [2 * n, *([-2, 3] if n % 2 else [3, -2]), 2 * n])
        finally: o.free()
    finally: bc.free()

  @bh.kernel(cores=1)
  def offset_k(g, v): return (v + bh.splat(g.param("n", 0, 16), v.shape).cast(dtypes.f32)).pack()
  bx1 = upload_l1(card, np.arange(256, dtype=np.float32).reshape(16, 16), dtypes.f32)
  try:
    o = offset_k(bx1, n=3)
    try: np.testing.assert_array_equal(read_l1(o), np.arange(256, dtype=np.float32).reshape(16, 16) + 3)
    finally: o.free()
    with pytest.raises(ValueError, match="outside"): offset_k(bx1, n=16)
    with pytest.raises(TypeError, match="missing launch scalar"): offset_k(bx1)
  finally: bx1.free()


@hw
def test_pipeline_overlap_rings_and_raw_kernel(card):
  rng = np.random.default_rng(42)
  a, b = rng.integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  product, second = np.einsum("mik,nkj->mnij", a, b), np.einsum("mik,nkj->mnij", b, b)

  for m, k, lim in ((4, 16, 2065.0), (2, 16, 1040.0), (4, 1, 170.0), (4, 4, 528.0)):
    inputs = (np.stack([a[:m], b[:m]], axis=0), b)
    floor = max(32.0 * m * k, pack_floor(m * 4))
    profile(card, f"pipe MVMUL {m}x4 K{k} + PACR", overlapped, dtypes.f16, inputs,
            lambda n, k=k, m=m: k * (product[:m] * ((n + 1) // 2) + second[:m] * (n // 2)), 513, Steady(floor, lim), k=k)
  profile(card, "pipe MVMUL + neg + PACR", overlapped, dtypes.f16, (np.stack([a, b], axis=0), b),
          lambda n: -16 * (product * ((n + 1) // 2) + second * (n // 2)), 513, Steady(128 * 16 + 128 * 3, 2480.0), k=16, negate=True)

  bias = rng.integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  left = np.stack([a[:2], b[:2]], axis=0)
  prods = np.einsum("kmij,njl->kmnil", left, b)
  profile(card, "pipe MVMUL + residual", residual_mma, (dtypes.f16, dtypes.f16, dtypes.f32), (left, b, bias),
          lambda n: 4 * (prods[0] * ((n + 1) // 2) + prods[1] * (n // 2)) + n * bias, 513, Steady(4 * 64 + 64 * 4, 665.0))

  xr = np.random.default_rng(52).normal(size=(4, 16, 16)).astype(np.float32)
  for dtype, depths in ((dtypes.f32, ((1, 245.0), (2, 265.0))), (dtypes.bf16, ((1, 375.0), (3, 405.0)))):
    y = xr if dtype is dtypes.f32 else xr.astype(ml_dtypes.bfloat16).astype(np.float32)
    floor = pack_floor(4, dtype=dtype) + 1024 * dtype.itemsize / L1_BW + 32 * (3 if dtype is dtypes.f32 else 6)
    for depth, lim in depths:
      profile(card, f"pipe {dtype.name} ring d{depth}", changing_store, dtypes.f32, (xr,), lambda n, y=y: y * (-1) ** n,
              4097, Steady(floor, lim), stages=depth, dtype=dtype)

  xc = np.random.default_rng(83).integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  for dt, trips, lim in ((dtypes.f32, 2047, 130.0), (dtypes.f16, 2047, 132.0), (dtypes.bf16, 251, 132.0)):
    profile(card, f"pipe changing pack {dt.name}", changing_pack, dtypes.f32, (xc,),
            lambda n: xc[0] * ((n + 1) // 2) + xc[1] * (n // 2), trips,
            Steady(4096 / L1_BW + pack_floor(4, dtype=dt), lim), dtype=dt)

  xf = np.random.default_rng(31).integers(-4, 5, (8, 16, 16)).astype(np.float32)
  for faces, fl, lim in ((1, 16.0, 70.0), (8, 128.0, 190.0)):
    profile(card, f"pipe feedback {faces}f", roundtrip, dtypes.f32, (xf[:faces],), xf[:faces], 4096, Steady(fl, lim))
  profile(card, "pipe indexed_sum", indexed_sum, dtypes.f32, (xf.reshape(2, 4, 16, 16),),
          lambda n: xf[:4] * ((n + 1) // 2) + xf[4:] * (n // 2), 2049, Steady(128.0, 215.0))

  xm = np.random.default_rng(45).normal(size=(16, 16, 16)).astype(np.float32)
  profile(card, "pipe two maps", two_maps, dtypes.f32, (xm,), lambda n: ((-1) ** n * xm[:8], np.abs(xm[8:])),
          TRIPS, Steady(16 * 8 * 3, 16 * 8 * 3.15))
  profile(card, "pipe format switch", format_switch, (dtypes.bf16, dtypes.f32), (a, b), lambda n: (a * n, b * n),
          2048, Steady(2 * pack_floor(4), 148.0))

  @bh.kernel(cores=1)
  def block_scratch(g, x):
    buf = g.l1((4, 16, 16), dtypes.f32)
    for i in g.loop(4): (x[i] + 1.0).pack(to=buf[i])
    return buf
  ba = upload_l1(card, a, dtypes.f32)
  try:
    o = block_scratch(ba)
    try: np.testing.assert_array_equal(read_l1(o), a + 1.0)
    finally: o.free()
  finally: ba.free()

  import tinybh.raw as bh_raw
  @bh_raw.raw_kernel(cores=1)
  def raw_add_one(k):
    buf = k.l1(1024)
    k.brisc.read(arg=0, to=buf, nbytes=1024)
    k.brisc.signal()
    k.trisc0.wait()
    k.trisc0.cfg(
      cfg.UNPACK[0].in_fmt(cfg.DF.FLOAT32), cfg.UNPACK[0].out_fmt(cfg.DF.FLOAT32),
      cfg.UNPACK[0].context_in_fmt[0](cfg.DF.FLOAT32), cfg.UNPACK[0].context_out_fmt[0](cfg.DF.FLOAT32),
      cfg.UNPACK[0].x_dim(256), cfg.UNPACK[0].y_dim(1), cfg.UNPACK[0].z_dim(1), cfg.UNPACK[0].w_dim(0),
      cfg.UNPACK[0].row_stride(64), cfg.UNPACK[0].face_stride(1024), cfg.UNPACK[0].w_stride(16384),
      cfg.UNPACK[0].unpack_to_dst[0](1), cfg.UNPACK[0].tile_x_dim[0](256), cfg.UNPACK[0].dst_addr[0](64),
      cfg.UNPACK[0].base_addr[0](buf // 16 - 1), cfg.THREAD.srca_override_addr(0),
    )
    k.trisc0.SETADCZW(counters=tt.Adc.UNPACK0, mask=15)
    k.trisc0.SETADCXY(counters=tt.Adc.UNPACK0, mask=11)
    k.trisc0.SETADCXX(counters=tt.Adc.UNPACK0, x_end=255)
    k.trisc0.UNPACR(unpacker=0, per_ctx=1, last=1)
    k.trisc0.SEMPOST(sems=1)
    k.trisc1.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO)
    k.trisc1.SEMGET(sems=1)
    k.trisc1.cfg(cfg.MATH.fp32_dst_acc(1))
    for r in range(0, 16, 2):
      k.trisc1.SFPLOAD(lreg=0, format=tt.SfpuFormat.FP32, addr=r)
      k.trisc1.SFPMAD(src_a=tt.LReg.ONE, src_b=0, src_c=tt.LReg.ONE, dest=0)
      k.trisc1.SFPSTORE(lreg=0, format=tt.SfpuFormat.FP32, addr=r)
    k.trisc1.SEMPOST(sems=2)
    k.trisc2.SEMWAIT(stall=tt.Stall.THREAD, sems=2, cond=tt.SemWait.STALL_ON_ZERO)
    k.trisc2.SEMGET(sems=2)
    pc = cfg.PACK.ctx[0]
    k.trisc2.cfg(
      pc.in_fmt(cfg.DF.FLOAT32), pc.out_fmt(cfg.DF.FLOAT32), cfg.PACK.read_32b(1),
      cfg.PACK.y_stride(64), cfg.PACK.z_stride(1024), cfg.PACK.w_stride(4096),
      cfg.PACK_ADDR_MOD[0].ysrc_incr(4), cfg.PACK_ADDR_MOD[0].ydst_incr(4),
      pc.l1_dest_addr(buf // 16 - 1),
    )
    k.trisc2.SETADCXX(counters=tt.Adc.PACK, x_end=15)
    k.trisc2.SETADCXY(counters=tt.Adc.PACK, mask=11)
    k.trisc2.SETADCZW(counters=tt.Adc.PACK, mask=5)
    for i in range(4):
      k.trisc2.PACR(rows=15, addr_mod=1 if i == 3 else 0, last=int(i == 3))
    k.trisc2.signal()
    k.ncrisc.wait()
    k.ncrisc.write(src=buf, arg=1, nbytes=1024)

  raw_in = np.arange(256, dtype=np.float32).reshape(16, 16)
  bd_in = bh.Buffer.from_numpy(raw_in, dtypes.f32, device=card, layout=bh.TILED)
  bd_out = bh.Buffer.empty((16, 16), dtypes.f32, device=card, layout=bh.TILED)
  try:
    raw_add_one(bd_in, bd_out)
    np.testing.assert_array_equal(bd_out.numpy(), raw_in + 1.0)
  finally:
    bd_in.free(); bd_out.free()


# ---- Offline codegen checks ----

def test_reuse_after_sfpu_codegen():
  @bh.kernel(cores=1)
  def reuse(g, a, b):
    for _, c in g.loop(11, carry=dict(v=bh.zeros((1, 1, 16, 16)))): c.next(v=c.v + a @ b)
    for _, d in g.loop(11, carry=dict(v=-c.v)): d.next(v=d.v + a @ b)
    return d.v.pack()
  tile = bh.Buffer((1, 16, 16), dtypes.bf16, l1=True)
  words = tx(reuse.lower(tile, tile).assembly[MATH])
  assert sum(w.op == O.REPLAY and w.record for w in words) == 1
  first, second = [i for i, w in enumerate(words) if w.op == O.MOP]
  store_i = max(i for i, w in enumerate(words) if w.op == O.SFPSTORE)
  assert first < store_i
  assert tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.SFPU) in words[store_i + 1:second]


def test_dst_rotation_codegen():
  tile = bh.Buffer((4, 16, 16), dtypes.f16, l1=True)
  p = lower(overlapped, bh.Buffer((2, 4, 16, 16), dtypes.f16, l1=True), tile, trips=513, k=16)
  mma = next(o for o in p.ops if o.kind == "FPU")
  slot = p.placement[mma.dst[0].id]
  assert (slot.at, slot.size, slot.depth) == (0, 256, 2) and slot is p.placement[mma.src[0].id]
  assert [o.arg.credits for o in p.ops if o.kind == "SYNC" and o.arg.src == PACK] == [1]
  for role in (MATH, PACK):
    body = tx(inner_loop(p.assembly[role]))
    assert tt.MOP(template=1) in body and not any(w.op in (O.REPLAY, O.WRCFG) for w in body)

  p = lower(overlapped, bh.Buffer((2, 4, 16, 16), dtypes.f16, l1=True), tile, trips=513, k=16, negate=True)
  epilogue = next(o for o in p.ops if o.kind == "SFPU" and o.arg.uses_sfpu)
  assert p.placement[epilogue.dst[0].id].depth == 2
  body = inner_loop(p.assembly[MATH])
  assert not any(i.op == "sw" for i in body) and sum(w.op == O.SFPSTORE for w in tx(body)) == 128

  @bh.kernel(cores=1)
  def live(g, a, b):
    keep = g._dst(a)
    for _ in g.loop(17): (a[:2] @ b).pack()
    return keep.pack()
  p = live.lower(tile, tile)
  assert p.placement[next(o for o in p.ops if o.kind == "FPU").dst[0].id].depth == 1


def test_branch_swap_feedback_and_rv32_codegen():
  p = lower(branch, bh.Buffer((4, 16, 16), dtypes.f32, l1=True), trips=4099)
  assert not any(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops)
  assert not any(i.op == "sw" for i in inner_loop(p.assembly[MATH]))
  assert not any(w.op == O.REPLAY for w in tx(inner_loop(p.assembly[MATH])))
  assert sum(o.kind == "SFPU" and o.arg.kind == "copy" for o in lower(swap, bh.Buffer((8, 16, 16), l1=True), trips=4097).ops) == 3

  for faces in (1, 4, 8):
    p = lower(roundtrip, bh.Buffer((faces, 16, 16), dtypes.f32, l1=True), trips=4096)
    assert not tx(p.assembly[MATH])
    assert [(s.src, s.dst, s.credits) for s in (o.arg for o in p.ops if o.kind == "SYNC" and o.scope)] == [(PACK, UNPACK, 0), (UNPACK, PACK, 0)]

  @bh.kernel(cores=1)
  def scan(g, counts):
    limit = g.param("limit", 0, 33)
    out = g.l1((16, 16), dtypes.i32)
    for i, s in g.while_loop(lambda i, s: (s.total < limit) & (counts.scalar(i) != 0), max_trips=16, carry=dict(total=0)):
      out.store_l1(i, s.total); s.next(total=s.total + counts.scalar(i))
    out.store_l1(16, s.total)
    return out
  p = scan.lower(bh.Buffer((16, 16), dtypes.i32, l1=True))
  assert not tx(p.assembly[MATH])
  brisc_ops = [i.op for i in p.assembly[0]]
  assert any(op in ("beq", "bne", "blt", "bge") for op in brisc_ops) and "sw" in brisc_ops and "lw" in brisc_ops
