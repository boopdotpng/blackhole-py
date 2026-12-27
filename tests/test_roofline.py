import itertools
import operator
import os
import unittest
from dataclasses import dataclass
from math import ceil
from statistics import median

import ml_dtypes
import numpy as np

import tinybh as bh
from tinybh import dtypes
from tinybh.asm import RInst
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.compiler.emit import RawStreams
from tinybh.compiler.ir import MATH, PACK, UNPACK
from tinybh.runtime.abi import WALL_CLOCK_HZ

O = tt.TensixOp
WORKERS = 4
TRIPS = 1001
FACES = 16


# Per port, per worker, in device wall-clock cycles. The nominal datapath
# is 128 B/cycle. Independent MOP streams below sustain 118.15 on P150.
L1_RATE = 118.15


@dataclass(frozen=True)
class Bandwidth:
  nbytes: int
  issue: float = 0
  ports: int = 1

  @property
  def cycles(self):
    return max(self.issue, self.nbytes / (self.ports * L1_RATE))


# One trip of a four-face elementwise product by fidelity phases: both banks reload at L1 bandwidth while each phase issues eight ELWMULs.
# A trip measures five cycles more than its phases (ZEROACC and the hand-off between trips), hidden under the reload at one phase.
ELWMUL_CYCLES = {n: Bandwidth(4096, issue=8 * n + 5, ports=2) for n in (1, 3, 4)}


def pack_bound(faces, *, rows=16, dtype=dtypes.f32, row_major=False, start=0):
  # One PACR reads up to four rows or four aligned faces. Last costs
  # two more cycles. E4M3 goes via the packer's 16-bit input path.
  pacrs = rows * ((start % 4 + faces + 3) // 4) if row_major else faces * ((rows + 3) // 4)
  return Bandwidth(faces * rows * 16 * dtype.itemsize, pacrs * (1 if dtype is dtypes.fp8e4m3 else 2) + 2)


@dataclass(frozen=True)
class Steady:
  cycles: float
  limit: float | None = None


def matrix_bound(m, n, height, phases):
  # One MVMUL per eight-row destination per phase. Reusing a destination
  # takes six cycles. A and B have independent 128-byte unpack ports.
  math = max(6, m * n * ((height + 7) // 8)) * phases
  payload = max(n * 512, m * height * 32)
  floor = max(math, payload / 128)
  # Short SrcB faces need one UNPACR each plus reset and bank handoff.
  # Short-face scheduling can add one cycle in the unpack-limited regime.
  unpack_cycles = max(payload / L1_RATE, 2 * m + 3 if height < 16 else 0)
  if height in (2, 8) and m > 1 and unpack_cycles > math:
    unpack_cycles += 1
  return Steady(floor, max(math, ceil(unpack_cycles)))


def repeat_mop(stream, words, trips):
  assert trips % 512 == 0
  base = stream.li(cfg.MOP_CFG)
  for i, word in enumerate(words):
    stream.st(base, stream.li(word), 4 * i)
  stream.emit(RInst("fence"))
  stream.tx(*([tt.MOP(template=1)] * (trips // 512)))


def setup_pack(p, dest):
  pk = cfg.PACK
  p.cfg(pk.read_32b(1), pk.y_stride(64), pk.z_stride(1024), pk.w_stride(4096),
        pk.ctx[0].l1_dest_addr(dest.mem.addr // 16 - 1), cfg.PACK_ADDR_MOD[0].ysrc_incr(4), cfg.PACK_ADDR_MOD[0].ydst_incr(4))
  p.tx(tt.SETADCXX(counters=tt.Adc.PACK, x_end=15))


def raw_transfer(card, graph, src, dest, faces, unpacking, trips):
  streams = RawStreams()
  u, m, p = streams.unpack, streams.math, streams.pack
  up, pk = cfg.UNPACK[0], cfg.PACK
  size = faces * 256
  bfp = {dtypes.bfp4: cfg.DF.BFP4_B, dtypes.bfp8: cfg.DF.BFP8_B}
  widen = src.dtype in bfp
  width = 1 if widen else 4
  u.cfg(up.x_dim(size), up.y_dim(1), up.z_dim(1), up.tile_x_dim[0](size), up.row_stride(16 * width),
        up.face_stride(size * width), up.w_stride(16384), up.unpack_to_dst[0](int(not widen)), up.dst_addr[0](64),
        up.base_addr[0](src.mem.addr // 16 - 1))
  if widen:
    fmt = bfp[src.dtype]
    u.cfg(up.in_fmt(fmt), up.out_fmt(fmt), up.context_in_fmt[0](fmt), up.context_out_fmt[0](fmt), cfg.THREAD.srca_override_addr(1))
    m.cfg(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(1, srca_incr=8, dst_incr=8), *cfg.addr_mod_sets(2, srca_clear=1, dst_clear=1))
  if dest.dtype in bfp:
    p.cfg(pk.ctx[0].out_fmt(bfp[dest.dtype]), pk.ctx[0].exp_section_size(faces))
  u.tx(tt.SETADCXX(counters=tt.Adc.UNPACK0, x_end=size - 1))
  setup_pack(p, dest)

  load = tt.UNPACR(unpacker=0, per_ctx=1, set_dvalid=int(widen), last=1)
  if unpacking:
    repeat_mop(u, tt.mop_cfg_t1(1, 512, load), trips)
  else:
    u.tx(load)
  if widen:
    last = tt.MOVA2D(rows=2, addr_mod=2)
    repeat_mop(m, tt.mop_cfg_t1(512, faces * 2, tt.MOVA2D(rows=2, addr_mod=1), l0_last=last, l1_last=last, ends=(tt.SETRWC(release=1),)), trips)
    m.tx(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH), tt.SEMPOST(sems=1))
  else:
    u.tx(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.UNPACK0), tt.SEMPOST(sems=1))
  p.tx(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1))
  body, last = tt.PACR(rows=15), tt.PACR(rows=15, addr_mod=1, last=1)
  if unpacking:
    p.tx(*([body] * (faces * 4 - 1)), last)
  else:
    repeat_mop(p, tt.mop_cfg_t1(512, faces * 4, body, l0_last=last, l1_last=last), trips)
  p.tx(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
  graph.exec(card, streams.compile(cores=WORKERS), [src.mem, dest.mem], reads=[src.mem], writes=[dest.mem], timed=True)
  return dest


def raw_matrix(card, graph, a, b, dest, count, trips, stream_b=False):
  streams = RawStreams()
  u, m, p = streams.unpack, streams.math, streams.pack
  for unit, src in enumerate((b, a)):
    up, fmt = cfg.UNPACK[unit], cfg.DF.FLOAT16_B
    size = src.shape[0] * 256
    u.cfg(up.in_fmt(fmt), up.out_fmt(fmt), up.context_in_fmt[0](fmt), up.context_out_fmt[0](fmt),
          up.x_dim(size), up.y_dim(1), up.z_dim(1), up.row_stride(32), up.face_stride(2 * size),
          up.unpack_to_dst[0](0), up.base_addr[0](src.mem.addr // 16 - 1))
    if not unit:
      u.cfg(up.tile_x_dim[0](size), up.dst_addr[0](64), cfg.THREAD.srca_override_addr(1))
    u.tx(tt.SETADCXX(counters=tt.Adc.UNPACK1 if unit else tt.Adc.UNPACK0, x_end=size - 1))
    load = tt.UNPACR(unpacker=unit, per_ctx=1, set_dvalid=1, last=1)
    if unit and stream_b:
      repeat_mop(u, tt.mop_cfg_t1(1, 512, load), trips)
    else:
      u.tx(load)

  m.cfg(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0))
  m.tx(*(tt.ZEROACC(mode=1, fp32=1, where=i) for i in range((count + 1) // 2)))
  words = [tt.MVMUL(dst=i * 8, release=2 if stream_b and i == count - 1 else 0) for i in range(count)]
  for w in tt.replay_record(words):
    m.words(tt.inline(int(w)), 0x13)
  repeat_mop(m, tt.mop_cfg_t1(1, 512, tt.replay_exec(count)), trips)
  m.tx(tt.SETRWC(release=1 if stream_b else 3), tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH), tt.SEMPOST(sems=1))
  setup_pack(p, dest)
  p.tx(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1))
  p.tx(*([tt.PACR(rows=15)] * (count * 2 - 1)), tt.PACR(rows=15, addr_mod=1, last=1))
  p.tx(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
  graph.exec(card, streams.compile(cores=WORKERS), [a.mem, b.mem, dest.mem], reads=[a.mem, b.mem], writes=[dest.mem], timed=True)
  return dest


def vector_body(kind):
  # Four full faces in rows 0..63. Write the next four without touching the input.
  def load(r, addr):
    return tt.SFPLOAD(lreg=r, format=tt.SfpuFormat.FP32, addr=addr)

  def store(r, addr):
    return tt.SFPSTORE(lreg=r, format=tt.SfpuFormat.FP32, addr=64 + addr)

  def combine(i, j):
    if kind == "max":
      return tt.SFPSWAP(src=j, dest=i, mode=9)
    return tt.SFPMAD(a=10, b=i, c=j, dest=i)

  for base in range(0, 64, 16):
    if kind == "row":
      for r in range(8):
        yield load(r, base + 12 + 2 * (r // 4))
      yield tt.SFPTRANSP()
      for j in range(8):
        yield store(3 + 4 * (j % 2), base + 2 * j)
    elif kind in ("sum", "max"):
      # Reduce four rows at once, keeping even and odd groups together.
      for r in range(8):
        yield load(r, base + 2 * r)
      for i, j in ((0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5)):
        yield combine(i, j)
      for i in (4, 5, 6, 7):
        yield tt.SFPMOV(src=1, dest=i)
      for i in (1, 2, 3):
        yield tt.SFPMOV(src=0, dest=i)
      yield tt.SFPTRANSP()
      for i, j in ((0, 1), (4, 5), (2, 3), (6, 7), (0, 2), (4, 6)):
        yield combine(i, j)
      for j in range(8):
        yield store(4 * (j % 2), base + 2 * j)
    else:
      for j in range(0, 8, 2):
        yield load(0, base + 2 * j)
        yield load(1, base + 2 * j + 2)
        if kind == "double":
          yield combine(0, 0)
          yield combine(1, 1)
        yield store(0, base + 2 * j)
        yield store(1, base + 2 * j + 2)


def raw_pipeline(card, graph, src, dest, mode, trips):
  streams = RawStreams()
  u, p = streams.unpack, streams.pack
  up = cfg.UNPACK[0]
  faces = src.shape[0]
  size = min(4, faces) * 256
  pieces = max(1, faces // 4)
  u.cfg(up.x_dim(size), up.y_dim(1), up.z_dim(pieces), up.tile_x_dim[0](size), up.row_stride(64),
        up.face_stride(size * 4), up.w_stride(16384), up.unpack_to_dst[0](1), up.dst_addr[0](64),
        up.base_addr[0](src.mem.addr // 16 - 1))
  u.tx(tt.SETADCXX(counters=tt.Adc.UNPACK0, x_end=size - 1))
  setup_pack(p, dest)
  load = tt.UNPACR(unpacker=0, per_ctx=1, last=1)
  loads = (load,) if pieces == 1 else (tt.SETADCZW(counters=tt.Adc.UNPACK0, mask=15),
                                      tt.UNPACR(unpacker=0, per_ctx=1, steps=0x11, last=1), load)
  body, last = tt.PACR(rows=15), tt.PACR(rows=15, addr_mod=1, last=1)

  def wait(stream, bit):
    stream.tx(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=bit, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=bit))

  # Load the original data once before handing Dst to pack.
  u.tx(*loads, tt.SEMPOST(sems=1))
  if mode in ("copy", "double", "row", "sum", "max"):
    m = streams.math
    m.cfg(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0))
    wait(m, 1)
    with m.loop(trips):
      m.tx(*vector_body(mode))
    m.tx(tt.SEMPOST(sems=2))
    wait(p, 2)
    p.tx(tt.SETADC(counters=tt.Adc.PACK, channel=0, dim=3, value=1))
    p.tx(*([body] * (faces * 4 - 1)), last)
  elif mode == "parallel":
    wait(p, 1)
    # Read into the other Dst half while packing the first one.
    u.cfg(up.dst_addr[0](64 + 4096))
    if pieces == 1:
      repeat_mop(u, tt.mop_cfg_t1(1, 512, load), trips)
    else:
      repeat_mop(u, tt.mop_cfg_t1(512, 1, loads[1], loop1=load, start=loads[0]), trips)
    repeat_mop(p, tt.mop_cfg_t1(512, faces * 4, body, l0_last=last, l1_last=last), trips)
    u.tx(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.UNPACK0), tt.SEMPOST(sems=2))
    # Read back the concurrent unpack after both independent loops finish.
    p.tx(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
    wait(p, 2)
    p.tx(tt.SETADC(counters=tt.Adc.PACK, channel=0, dim=3, value=4))
    p.tx(*([body] * (faces * 4 - 1)), last)
  else:
    wait(p, 1)
    if mode == "feedback":
      u.cfg(up.base_addr[0](dest.mem.addr // 16 - 1))
    with p.loop(trips):
      if mode != "semaphore":
        p.tx(*([body] * (faces * 4 - 1)), last)
      p.tx(tt.SEMPOST(sems=2))
      wait(p, 1)
    with u.loop(trips):
      wait(u, 2)
      if mode != "semaphore":
        u.tx(*loads)
      u.tx(tt.SEMPOST(sems=1))
    # Expose the final reload to the numerical check.
    p.tx(*([body] * (faces * 4 - 1)), last)
  p.tx(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
  graph.exec(card, streams.compile(cores=WORKERS), [src.mem, dest.mem], reads=[src.mem], writes=[dest.mem], timed=True)
  return dest


# Macro body length and SFPLOADMACROs per body.
FAST_MACROS = {"recip": (1, 1), "tanh": (1, 1), "sigmoid": (3, 1), "silu": (3, 1), "gelu": (3, 1), "exp": (19, 16), "exp2": (19, 16)}


def fast(name): return operator.methodcaller(name, fast=True)


def matmul(g, a, b, *, trips=None, fidelity=None):
  if trips is None: trips = g.param("trips", 1, 8193)
  initial = bh.zeros((a.shape[0], b.shape[0], a.rows, 16))
  for _, c in g.loop(trips, carry=dict(acc=initial)):
    c.next(acc=c.acc + a.matmul(b, fidelity=fidelity))
  return c.acc.pack()


def stepping(g, a, b, *, trips, fidelity, cyclic=False, strided=False):
  initial = bh.zeros((4, 4, 16, 16))
  if cyclic:
    for k, c in g.loop(trips, carry=dict(acc=initial)):
      left = a[:, k % a.shape[1]] if strided else a[k % a.shape[0]]
      c.next(acc=c.acc + left.matmul(b[k % b.shape[0]], fidelity=fidelity))
  else:
    for _, c in g.loop(trips, carry=dict(acc=initial)):
      for k, inner in g.loop(a.shape[0], carry=dict(acc=c.acc)):
        inner.next(acc=inner.acc + a[k].matmul(b[k], fidelity=fidelity))
      c.next(acc=inner.acc)
  return c.acc.pack()


def overlapped(g, a, b, *, trips, k, negate=False):
  shape = (a.shape[1], b.shape[0], 16, 16)
  total = g.l1(shape)
  for i in g.loop(trips):
    for _, c in g.loop(k, carry=dict(acc=bh.zeros(shape))):
      c.next(acc=c.acc + a[i % 2] @ b)
    total[...] += -c.acc if negate else c.acc
  return total


def vector(g, x, *, trips, op):
  for _, c in g.loop(trips, carry=dict(v=x)): c.next(v=op(c.v))
  return c.v.pack()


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


def reload(g, x, *, trips, op=None, load=None, via_srca=False):
  # Force each transfer, including the trips without readback. Peel the final
  # iteration so we can return the result without a loop-carried copy.
  def step():
    v = g.eval(load(x) if load else x, via_srca=via_srca)
    return g.eval(op(v)) if op else v
  for _ in g.loop(trips - 1): step()
  return step().pack()


def store(g, x, *, trips, start=0, **options):
  v = g.eval(x)[start:]
  for _ in g.loop(trips - 1): v.pack(**options)
  return v.pack(**options)


def accumulate(g, x, *, trips, dtype, reset=False, reread=False):
  v = g.eval(x)
  total = g.l1(v.shape, dtype)
  total[...] = -v if reset else v
  for i in g.loop(trips if reset else trips - 1):
    v.pack(to=total, add=i > 0 if reset else True, round=True)
  return total.pack() if reread else total


def reset_then_store(g, x):
  # One trip skips the fold. Otherwise the final iteration leaves L1_Acc enabled.
  trips = g.param("trips", 1, 4097)
  v, total = g.eval(x), g.l1(x.shape)
  total[...] = v
  for i in g.loop(trips - 1): v.pack(to=total, add=i > 0)
  return total, (v[2] - v[0]).pack()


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


def two_products(g, x, y, *, trips, share_a=False):
  shape = (2, 4, 16, 16) if share_a else (4, 2, 16, 16)
  for _, c in g.loop(trips, carry=dict(u=bh.zeros(shape), v=bh.zeros(shape))):
    if share_a:
      c.next(u=c.u + x[:2] @ y, v=c.v + x[2:] @ y)
    else:
      c.next(u=c.u + x @ y[:2], v=c.v + x @ y[2:])
  return c.u.pack(), c.v.pack()


def nested_maps(g, x):
  trips = g.param("trips", 1, 8194)
  for _, c in g.loop(trips, carry=dict(u=x[:4], v=x[4:])):
    for _, a in g.loop(3, carry=dict(v=c.u)): a.next(v=1. - a.v)
    for _, b in g.loop(2, carry=dict(v=c.v)): b.next(v=2. - b.v)
    c.next(u=a.v, v=b.v)
  return c.u.pack(), c.v.pack()


def residual_mma(g, a, b, bias, *, trips):
  residual = g.eval(bias)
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


def irregular(g, a, b, *, trips):
  for i, c in g.loop(trips, carry=dict(acc=bh.zeros((4, 4, 16, 16)))):
    j = (i * 3) % a.shape[0]
    c.next(acc=c.acc + a[j].matmul(b[j], fidelity=1))
  return c.acc.pack()


def rms_norm(v):
  return v * ((v * v).sum() * (1 / 64) + 1e-5).rsqrt(fast=True)


def softmax(v):
  e = (v - v.max()).exp(fast=True)
  return e * e.sum().recip(fast=True)


def four_live(v):
  a, b, c, d = v[0], v[1], v[2], v[3]
  return (a * b + c * d) * (a * c + b * d) + (a * d + b * c)


def typed_stack(v):
  i, mask = v.cast(dtypes.i32), v < 0.
  values = bh.stack(i[2], i[0])
  return bh.stack(mask[0], mask[2]).where(values.cast(dtypes.f32), 3.)


def shard(card, x, dtype, valid):
  def worker(_, col, row):
    i = col * card.grid.rows + row
    return i if i < WORKERS else None

  if dtype in (dtypes.bfp4, dtypes.bfp8):
    # Each face contributes 16 exponent bytes before the packed mantissas.
    raw = bh.Buffer.shard_l1(x, [card], worker)[0]
    return raw.replace(shape=(*x.shape[1:-1], x.shape[-1] // (272 if dtype is dtypes.bfp8 else 144), 16, 16), dtype=dtype, layout=bh.TILED)
  src = bh.Buffer.from_numpy(x.astype(np.float16) if dtype is dtypes.f16 else x, dtype, layout=bh.TILED, device=card)
  return bh.Buffer.shard_l1(src, [card], worker)[0].replace(valid=valid)


def check(result, expected, rtol, atol):
  if isinstance(result, tuple):
    for buf, ref in zip(result, expected, strict=True):
      check(buf, ref, rtol, atol)
    return
  for worker in range(WORKERS):
    actual = result.numpy(worker=worker, raw=True)
    if result.dtype is dtypes.bf16:
      actual = actual.view(ml_dtypes.bfloat16).astype(np.float32)
    if callable(expected):
      expected(actual, worker)
    else:
      np.testing.assert_allclose(actual, expected[worker], rtol=rtol, atol=atol, equal_nan=False, err_msg=f"worker {worker}")


def sig(v):
  return 1 / (1 + np.exp(-v))


def gelu(v):
  return v * sig(1.59576912 * v * (1 + 0.044715 * v * v))


# A fast function with a consumer. The pass search prices both forms: the function fused into the consumer's LReg pass, or
# its load macro followed by the consumer's own pass. The macro form is coarser and the precision report says so.
# Where the macro form is cheaper, the budget is cycles per 32 lanes of both passes.
MACRO_FAST = (
  ("exp", lambda v: v.exp(fast=True) * -0.25, lambda v: np.exp(v) * -0.25, 6.3),
  ("exp2", lambda v: v.exp2(fast=True) * -0.25, lambda v: np.exp2(v) * -0.25, 6.04),
  ("recip", lambda v: v.recip(fast=True) * 1.5, lambda v: 1.5 / v, 4.2),
)
# Where fusion is cheaper, the two budgets are replay slots per body and cycles per 32 lanes.
FUSED_FAST = (
  ("sigmoid", lambda v: v.sigmoid(fast=True) * 0.5, lambda v: sig(v) * 0.5, 5, 8),
  ("silu", lambda v: v.silu(fast=True) * 0.5, lambda v: v * sig(v) * 0.5, 6, 9),
  ("tanh", lambda v: v.tanh(fast=True) * 0.5, lambda v: np.tanh(v) * 0.5, 4, 6),
  ("gelu", lambda v: v.gelu(fast=True) * 0.5, lambda v: gelu(v) * 0.5, 6, 9),
  ("rsqrt", lambda v: v.rsqrt(fast=True) * 0.5, lambda v: 0.5 / np.sqrt(v), 16, 8),
)


@unittest.skipUnless(int(os.getenv("TT_TEST_DEVICE") or 0) > 0, "requires a locked Blackhole card")
class TestRoofline(unittest.TestCase):
  def measure(self, name, device, enqueue, reference, trips, budget, target, rtol=0, atol=0):
    def time(n):
      graph = bh.CommandGraph()
      result = enqueue(graph, n)
      run = graph.compile()
      run.run(wait=True)
      samples = []
      for _ in range(9):
        run.run(wait=True)
        ((_, us),) = run.timings_us()
        samples.append(us)
      check(result, reference(n), rtol, atol)
      self.assertGreater(min(samples), 0)
      return median(samples)

    rate = ""
    if isinstance(budget, (Bandwidth, Steady)):
      # Subtract launch, the opposite direction and peeled final iteration.
      # Keep all costs inside the repeated body, including synchronization.
      short = trips // 4
      elapsed = time(trips) - time(short)
      goal = (trips - short) * budget.cycles / WALL_CLOCK_HZ
      self.assertGreater(elapsed, 0)
      if isinstance(budget, Bandwidth):
        actual = budget.nbytes * (trips - short) / (elapsed * WALL_CLOCK_HZ)
        rate = f"  {actual:6.2f}/{budget.nbytes / budget.cycles:6.2f} B/cycle"
        target = "bandwidth"
      elif budget.limit is not None:
        actual = elapsed * WALL_CLOCK_HZ / (trips - short)
        print(f"card {device} bound     {name:20s} {actual:8.3f} cycles vs {budget.cycles:8.3f} floor"
              f"  limit {budget.limit:.2f}  {budget.cycles / actual:.1%} utilization", flush=True)
        self.assertGreaterEqual(actual, budget.cycles * 0.98, name)
        self.assertLessEqual(actual, budget.limit * 1.02, name)
        return
    else:
      elapsed = time(trips)
      goal = trips * budget / WALL_CLOCK_HZ
    print(f"card {device} {target:9s} {name:20s} {elapsed:9.3f} us vs {goal:9.3f} us  {elapsed / goal - 1:+.2%}{rate}", flush=True)
    self.assertAlmostEqual(elapsed, goal, delta=goal * 0.02, msg=name)

  def profile(
    self, name, builder, input_dtype, inputs, reference, trips, cycles, *, rtol=0, atol=0, accumulated_rtol=None, valid=None, dynamic=False, **kwargs
  ):
    template = bh.kernel(builder, cores=WORKERS, **kwargs)

    def expected(n):
      return reference(n) if callable(reference) else reference

    def bind(n):
      return (template, dict(trips=n)) if dynamic else (template.specialize(trips=n), {})

    dts = input_dtype if isinstance(input_dtype, tuple) else (input_dtype,) * len(inputs)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device, kernel=name), bh.l1_scope():
        card = bh.device(device)
        args = [shard(card, x, dt, valid) for x, dt in zip(inputs, dts, strict=True)]
        # A second check at one step catches mistakes hidden by fixed points.
        kernel, scalars = bind(1)
        check(kernel(*args, **scalars), expected(1), rtol, atol)
        def enqueue(graph, n, args=args):
          kernel, scalars = bind(n)
          return kernel.enqueue(graph, *args, timed=True, **scalars)
        target = "baseline"
        if builder is overlapped and kwargs.get("negate"):
          target = "issue"
        elif builder in (matmul, two_products, stepping) or (builder is overlapped and kwargs["k"] > 1):
          target = "peak"
        elif builder in (vector, two_maps) and args[0].face[0] == 16:
          target = "issue"
        self.measure(name, device, enqueue, expected, trips, cycles, target, rtol if accumulated_rtol is None else accumulated_rtol, atol)

  def control(self, name, x, expected, faces, read, bound, dtype=dtypes.f32):
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device, kernel=name), bh.l1_scope():
        card = bh.device(device)
        src = shard(card, x, dtype if read else dtypes.f32, None)
        def enqueue(graph, n, card=card, src=src):
          dest = bh.Buffer.l1(bh.Buffer((faces, 16, 16), dtypes.f32 if read else dtype), device=card, cores=(1 << WORKERS) - 1)
          return raw_transfer(card, graph, src, dest, faces, read, n)
        self.measure(name, device, enqueue, lambda _: expected, 8192, bound, "bandwidth")

  def test_raw_bandwidth(self):
    x = np.random.default_rng(84).normal(size=(WORKERS, 4, 16, 16)).astype(np.float32)
    for n in (1, 2, 4):
      a = x[:, :n]
      self.control(f"raw unpack {n}f", a, a, n, True, Bandwidth(1024 * n))
      self.control(f"raw pack {n}f", a, a, n, False, pack_bound(n))

  def test_raw_matrix(self):
    a, b = np.random.default_rng(57).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    product = a[:, :1, :8] @ b[:, :1]
    for count, faces in [(i, 0) for i in range(1, 17)] + [(1, i) for i in range(1, 5)]:
      name = f"raw SrcB {faces}f" if faces else f"raw {count} Dst"
      expected = np.repeat(product, count, axis=1)
      for device in range(int(os.environ["TT_TEST_DEVICE"])):
        with self.subTest(device=device, kernel=name), bh.l1_scope():
          card = bh.device(device)
          x = shard(card, a[:, :max(1, faces)], dtypes.bf16, None)
          y = shard(card, b[:, :1], dtypes.bf16, None)
          def enqueue(graph, n, x=x, y=y, card=card, count=count, faces=faces):
            dest = bh.Buffer.l1(bh.Buffer((count, 8, 16), dtypes.f32), device=card, cores=(1 << WORKERS) - 1)
            return raw_matrix(card, graph, x, y, dest, count, n, stream_b=bool(faces))
          self.measure(name, device, enqueue, lambda n, expected=expected: n * expected, 8192,
                       Steady(max(6, count, faces * 512 / L1_RATE)), "control")

  def test_raw_vector(self):
    x = np.random.default_rng(267).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32)
    # The loop drain adds six cycles. The two 36-word reduction trees
    # need another one (sum) or twelve (max) cycles per face on P150.
    for mode, expected, issue in (
      ("copy", x, 16), ("double", 2 * x, 24), ("row", x[:, :, 15:], 17),
      ("sum", x.sum(2, keepdims=True), 36 + 1), ("max", x.max(2, keepdims=True), 36 + 12),
    ):
      for device in range(int(os.environ["TT_TEST_DEVICE"])):
        with self.subTest(device=device, mode=mode), bh.l1_scope():
          card = bh.device(device)
          src = shard(card, x, dtypes.f32, None)
          def enqueue(graph, n, card=card, src=src, mode=mode):
            dest = bh.Buffer.l1(bh.Buffer((4, 16, 16), dtypes.f32), device=card, cores=(1 << WORKERS) - 1)
            return raw_pipeline(card, graph, src, dest, mode, n)
          ref = np.broadcast_to(expected, x.shape)
          self.measure(f"raw SFPU {mode}", device, enqueue, lambda _, ref=ref: ref, 4096, Steady(4 * issue + 6), "control")

  def test_raw_pipeline(self):
    rng = np.random.default_rng(384)
    for faces, serial in ((1, 61), (4, 110.5), (8, 178)):
      x = rng.normal(size=(WORKERS, faces, 16, 16)).astype(np.float32)
      transfer = pack_bound(faces).cycles
      for mode, cost in (("parallel", transfer), ("serial", serial), ("feedback", serial), ("semaphore", 9)):
        if mode == "semaphore" and faces != 1:
          continue
        for device in range(int(os.environ["TT_TEST_DEVICE"])):
          with self.subTest(device=device, mode=mode, faces=faces), bh.l1_scope():
            card = bh.device(device)
            src = shard(card, x, dtypes.f32, None)
            def enqueue(graph, trips, card=card, src=src, faces=faces, mode=mode):
              dest = bh.Buffer.l1(bh.Buffer((faces, 16, 16), dtypes.f32), device=card, cores=(1 << WORKERS) - 1)
              return raw_pipeline(card, graph, src, dest, mode, trips)
            self.measure(f"raw {mode} {faces}f", device, enqueue, lambda _, x=x: x, 8192, Steady(cost), "control")

  def test_matrix_saturation(self):
    rng = np.random.default_rng(789)
    a, b = rng.integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    # Preserve each mantissa contribution even in a one-row decode.
    a[..., 0, :] = a[..., :, 0] = b[..., 0, :] = b[..., :, 0] = 0
    a[..., 0, 0], b[..., 0, 0] = 1 + 1 / 128, 1 + 1 / 32
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    for height, m, n, phases in itertools.product((1, 2, 8, 16), range(1, 5), range(1, 5), range(1, 5)):
      product[..., 0, 0] = sum((1, 1 / 32, 1 / 128, 1 / 4096)[:phases])
      expected = product[:, :m, :n, :height]
      self.profile(f"{m}x{n} {height}r phase {phases}", matmul, dtypes.bf16, (a[:, :m, :height], b[:, :n]),
                   lambda t, expected=expected: expected * t, 2048 if phases == 4 else 8192,
                   matrix_bound(m, n, height, phases), fidelity=phases)

  def test_irregular_k(self):
    rng = np.random.default_rng(102)
    for k in (5, 17):
      a, b = rng.integers(-1, 2, (2, WORKERS, k, 4, 16, 16)).astype(np.float32)
      products = np.einsum("wkmij,wknjl->wkmnil", a, b)[:, np.arange(k) * 3 % k]
      def ref(n, products=products):
        q, r = divmod(n, products.shape[1])
        return products.sum(1) * q + products[:, :r].sum(1)
      self.profile(f"irregular K{k}", irregular, dtypes.bf16, (a, b), ref, 8191, Steady(32, 66 if k == 5 else 72))

  def test_conversion(self):
    x = np.random.default_rng(19).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32) / 8
    self.profile("single BF16", reload, dtypes.bf16, (x[:, :1],), x[:, :1], 8192, Steady(512 / L1_RATE, 4.5))
    for dt in (dtypes.f16, dtypes.f32, dtypes.fp8e4m3):
      data = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) if dt is dtypes.fp8e4m3 else x
      cost = Bandwidth(4096) if dt is dtypes.f32 else Steady(32 * 3 + 8, 118)
      self.profile(f"transpose {dt.name}", reload, dt, (data,), x.swapaxes(-2, -1), 8192, cost, load=lambda v: v.T)
      if dt is dtypes.f32:
        continue
      # Two eight-row moves per face. Correction uses load, multiply and store per group.
      self.profile(f"single {dt.name}", reload, dt, (data[:, :1],), x[:, :1], 8192, Steady(2 + 8 * 3, 40))
      self.profile(f"widen MAD {dt.name}", reload, dt, (data,), x * 2 + 1, 8192, Steady(8 + 32 * 4, 150),
                   op=lambda v: v * 2. + 1.)

  def test_l1_rings(self):
    x = np.random.default_rng(52).normal(size=(WORKERS, 4, 16, 16)).astype(np.float32)
    for dtype in (dtypes.f32, dtypes.bf16):
      y = x if dtype is dtypes.f32 else x.astype(ml_dtypes.bfloat16).astype(np.float32)
      # A dependent trip needs the transfer pair and 32 groups of negation.
      # Repeated BF16 rounding consumes three additional issues per group.
      floor = pack_bound(4, dtype=dtype).cycles + 1024 * dtype.itemsize / L1_RATE + 32 * (3 if dtype is dtypes.f32 else 6)
      for depth in (1, 2, 3):
        # The same BF16 programs have two measured timing plateaus, up to
        # 426.3/431.4/442 cycles respectively. Keep both below the limit.
        limit = ((295, 316, 316) if dtype is dtypes.f32 else (427, 432, 442))[depth - 1]
        self.profile(f"{dtype.name} ring {depth}", changing_store, dtypes.f32, (x,), lambda n, y=y: y * (-1) ** n,
                     8193, Steady(floor, limit), stages=depth, dtype=dtype)

  def test_changing_pack(self):
    x = np.random.default_rng(83).integers(-1, 2, (WORKERS, 2, 4, 16, 16)).astype(np.float32)
    for dtype, trips, limit in ((dtypes.f32, 2047, 125), (dtypes.f16, 2047, 126), (dtypes.bf16, 251, 126)):
      self.profile(f"changing {dtype.name}", changing_pack, dtypes.f32, (x,),
                   lambda n: x[:, 0] * ((n + 1) // 2) + x[:, 1] * (n // 2), trips,
                   Steady(4096 / L1_RATE + pack_bound(4, dtype=dtype).cycles, limit), dtype=dtype)

  def test_nested_and_residual(self):
    rng = np.random.default_rng(201)
    a, b = rng.integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    # Five maps on four faces, with independent constants and an RV loop.
    self.profile("nested maps", nested_maps, dtypes.f32, (np.concatenate([a, b], axis=1),),
                 lambda n: (1 - a if n % 2 else a, b), 2049, Steady(5 * 32 * 3, 558), dynamic=True)
    bias = rng.integers(-1, 2, (WORKERS, 2, 4, 16, 16)).astype(np.float32)
    left = np.stack([a[:, :2], b[:, :2]], axis=1)
    products = np.einsum("wkmij,wnjl->wkmnil", left, b)
    def ref(n):
      return 4 * (products[:, 0] * ((n + 1) // 2) + products[:, 1] * (n // 2)) + n * bias
    # A live residual excludes private half rotation. Matrix work and
    # a two-input SFPU add (two loads, add, store) share Dst.
    self.profile("MVMUL + residual", residual_mma, (dtypes.f16, dtypes.f16, dtypes.f32), (left, b, bias), ref, 513, Steady(4 * 64 + 64 * 4, 654))

  def test_composition(self):
    x = np.random.default_rng(46).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32) / 8
    r = x[:, :, :1]
    axes = (1, 3)
    # Warm data stays in L1. Read every input afresh so convergence cannot mask errors.
    rms = r / np.sqrt(np.mean(r * r, axis=axes, keepdims=True) + 1e-5)
    soft = np.exp(r) / np.sum(np.exp(r), axis=axes, keepdims=True)
    a, b, c, d = x.swapaxes(0, 1)
    for name, data, fn, expected, limit in (
      ("RMSNorm 64", r, rms_norm, rms, 159),
      ("softmax 64", r, softmax, soft, 384),
      ("SwiGLU", x, lambda v: v[:2].silu(fast=True) * v[2:], x[:, :2] * sig(x[:, :2]) * x[:, 2:], 208),
      ("live SiLU", x, lambda v: v.silu(fast=True) + v, x * sig(x) + x, 351),
      ("four live faces", x, four_live, (a * b + c * d) * (a * c + b * d) + (a * d + b * c), 200),
    ):
      loose = fn is not four_live
      self.profile(name, reload, dtypes.f32, (data,), expected, 2048, limit, op=fn,
                   rtol=0.06 if loose else 0, atol=0.02 if loose else 0)

  def test_matmul(self):
    # Each MVMUL contributes 4096 FLOP per cycle per worker at one phase.
    a, b = np.random.default_rng(41).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    # Six independent Dst addresses at both eight and sixteen rows.
    for height in (8, 16):
      self.profile(f"2x3 six Dst {height}r", matmul, dtypes.bf16, (a[:, :2, :height], b[:, :3]),
                   lambda n, h=height: product[:, :2, :3, :h] * n, 8192, 6 * (height // 8) * 3)
    self.profile("shared SrcB", two_products, dtypes.bf16, (a, b), lambda n: (product[:, :, :2] * n, product[:, :, 2:] * n), 4096, 32 * 3)

    self.profile("shared SrcA", two_products, dtypes.bf16, (a, b), lambda n: (product[:, :2] * n, product[:, 2:] * n), 4096, 32 * 3, share_a=True)
    bits = tuple(v.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) for v in (a, b))
    self.profile("FP8 LoFi", matmul, dtypes.fp8e4m3, bits, lambda n: product * n, 4096, 32)

    # Reserve one element in each output face for the four mantissa
    # contributions. Ternary data alone cannot detect a wrong phase step.
    a[..., 0, :] = a[..., :, 0] = b[..., 0, :] = b[..., :, 0] = 0
    a[..., 0, 0], b[..., 0, 0] = 1 + 1 / 128, 1 + 1 / 32
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    terms = (1, 1 / 32, 1 / 128, 1 / 4096)
    for dtype, height, fidelity, phases in [(dtypes.bf16, 16, 1, 1), (dtypes.bf16, 16, None, 3), (dtypes.f16, 16, None, 4),
                                             (dtypes.f32, 16, None, 4), (dtypes.bf16, 8, 2, 2)]:
      product[..., 0, 0] = sum(terms[:phases])
      self.profile(
        f"{dtype.name} {height}r phase {phases}",
        matmul,
        dtype,
        (a[:, :, :height], b),
        lambda n, h=height: product[:, :, :, :h] * n,
        2048 if phases == 4 else 4096,  # Keep the low-low term exact in FP32.
        2 * (4 * height) * 16 * 64 * phases // 4096,
        fidelity=fidelity,
      )

    product[..., 0, 0] = sum(terms[:3])
    self.profile("dynamic K", matmul, dtypes.bf16, (a, b), lambda n: product * n, 4095, 96, dynamic=True)

    for left, right, phases in [(dtypes.f16, dtypes.fp8e4m3, 2), (dtypes.fp8e4m3, dtypes.f16, 2),
                                (dtypes.bf16, dtypes.f32, 4), (dtypes.f32, dtypes.bf16, 4)]:
      # SrcA narrow skips phase 1. SrcB narrow skips phase 2.
      x, y = a.copy(), b.copy()
      if left is dtypes.fp8e4m3:
        x[..., 0, 0] = 1
      if right is dtypes.fp8e4m3:
        y[..., 0, 0] = 1
      product = np.einsum("wmik,wnkj->wmnij", x, y)
      data = tuple(v.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) if dt is dtypes.fp8e4m3 else v for dt, v in [(left, x), (right, y)])
      self.profile(f"{left.name} x {right.name}", matmul, (left, right), data, lambda n, product=product: product * n, 2048, 32 * phases)

  def test_k_stepping(self):
    rng = np.random.default_rng(29)
    def values(n):
      return rng.integers(-1, 2, (WORKERS, n, 4, 16, 16)).astype(np.float32)

    for m, n in ((64, 64), (2, 8)):
      a, b = values(m), values(n)
      products = np.einsum("wkmij,wknjl->wkmnil", a[:, np.arange(n) % m], b)
      def ref(trips, products=products):
        q, r = divmod(trips, products.shape[1])
        return products.sum(1) * q + products[:, :r].sum(1)
      self.profile(f"LoFi K {m}x{n}", stepping, dtypes.bf16, (a, b), ref, 8191, 32, fidelity=1, cyclic=True)

      if m == n:
        self.profile("LoFi linear K", stepping, dtypes.bf16, (a, b), lambda t, length=n: ref(t * length), 127, n * 32, fidelity=1)
        self.profile("LoFi strided K", stepping, dtypes.bf16, (a.swapaxes(1, 2), b), ref, 8191, 32, fidelity=1, cyclic=True, strided=True)

    # A header per four faces. Vary the row exponent across K and both banks.
    def encode(x, dtype):
      scale = rng.integers(0, 2, (*x.shape[:-1], 1))
      mantissa = np.where(x < 0, 12, x * 4).astype(np.uint8)
      data = mantissa << 4 if dtype is dtypes.bfp8 else mantissa[..., ::2] | (mantissa[..., 1::2] << 4)
      return np.concatenate(((scale + 127).astype(np.uint8).reshape(*x.shape[:2], -1),
                             data.reshape(*x.shape[:2], -1)), axis=-1), np.ldexp(x, scale)

    for dt, phases in ((dtypes.bfp4, 1), (dtypes.bfp8, 2)):
      a, x = encode(values(128), dt)
      b, y = encode(values(128), dt)
      product = np.einsum("wkmij,wknjl->wmnil", x, y)
      self.profile(f"{dt.name} K walk", stepping, dt, (a, b), lambda n, product=product: n * product, 127, 128 * 32 * phases, fidelity=phases)

  def test_overlap(self):
    a, b = np.random.default_rng(42).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    second = np.einsum("wmik,wnkj->wmnij", b, b)
    for m, k in ((4, 16), (2, 16), (4, 1), (4, 2), (4, 4), (4, 8)):
      inputs = (np.stack([a[:, :m], b[:, :m]], axis=1), b)
      def ref(n, k=k, m=m):
        return k * (product[:, :m] * ((n + 1) // 2) + second[:, :m] * (n // 2))
      # Pack dominates at K=1. At K>=2 a fixed 13-cycle cost remains per product group.
      cycles = 32 * m * k
      if m == 4:
        cycles = Steady(max(cycles, pack_bound(m * 4).cycles), 167 if k == 1 else cycles + 13)
      self.profile(f"MVMUL {m}x4 K{k} + PACR", overlapped, dtypes.f16, inputs, ref, 513, cycles, k=k)

    # The SFPU and FPU share Dst. Charge both schedules, with pack overlapped.
    self.profile("MVMUL + neg + PACR", overlapped, dtypes.f16, (np.stack([a, b], axis=1), b),
                 lambda n: -16 * (product * ((n + 1) // 2) + second * (n // 2)), 513, 128 * 16 + 128 * 3, k=16, negate=True)

  def test_two_maps(self):
    x = np.random.default_rng(45).normal(size=(WORKERS, 16, 16, 16)).astype(np.float32)
    self.profile("two maps", two_maps, dtypes.f32, (x,), lambda n: ((-1) ** n * x[:, :8], abs(x[:, 8:])), TRIPS, 16 * 8 * 3)

  def test_format_switch(self):
    x, y = np.random.default_rng(44).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    self.profile("format switch", format_switch, (dtypes.bf16, dtypes.f32), (x, y), lambda n: (x * n, y * n), 2048, 377.5)

  def test_control(self):
    x = np.random.default_rng(27).integers(-8, 9, (WORKERS, 8, 16, 16)).astype(np.float32)
    # A four-face swap needs three 64-instruction moves and loop control.
    self.profile("parallel copies", swap, dtypes.f32, (x,), lambda n: (x[:, 4:], x[:, :4]) if n % 2 else (x[:, :4], x[:, 4:]), 4097, 198.5)
    # Negate, add one, negate, add one is the identity after four trips.
    self.profile(
      "cond", branch, dtypes.f32, (x[:, :4],), lambda n: (-x[:, :4], 1 - x[:, :4], x[:, :4] - 1, x[:, :4])[(n - 1) % 4], 4099, 111
    )

  def test_accumulate(self):
    x = np.random.default_rng(53).integers(-1, 2, (WORKERS, 4, 16, 16)).astype(np.float32)
    # Bound the number of updates so +/-1 remains exact in the accumulator.
    for name, dtype, trips, cost, options in [
      ("pack add", dtypes.f32, 4096, pack_bound(4), {}),
      ("pack add + read", dtypes.f32, 4096, pack_bound(4), {"reread": True}),
      ("pack add fp16", dtypes.f16, 2048, pack_bound(4, dtype=dtypes.f16), {}),
      ("pack reset", dtypes.f32, 4096, 53, {"reset": True}),
      ("pack reset bf16", dtypes.bf16, 251, 61.5, {"reset": True}),
    ]:
      self.profile(name, accumulate, dtypes.f32, (x,), lambda n: x * n, trips, cost, dtype=dtype, **options)

    full = np.random.default_rng(54).integers(-1, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)
    # Repeated one-face updates have a different read-after-write cost
    # from a plain store. Keep a regression budget until it is modeled.
    self.profile("pack add 1f", accumulate, dtypes.f32, (full[:, :1],), lambda n: full[:, :1] * n, 8192, 10.65, dtype=dtypes.f32)
    for faces in (2, 3, 8, 16):
      a = full[:, :faces]
      self.profile(f"pack add {faces}f", accumulate, dtypes.f32, (a,), lambda n, a=a: a * n, 8192, pack_bound(faces), dtype=dtypes.f32)

    self.profile(
      "reset then store", reset_then_store, dtypes.f32, (x,), lambda n: (x * max(n - 1, 1), x[:, 2] - x[:, 0]), 4096, 53, dynamic=True
    )

  def test_pipeline(self):
    x = np.random.default_rng(31).integers(-4, 5, (WORKERS, 8, 16, 16)).astype(np.float32)
    for faces, raw, limit in ((1, 61, 67), (4, 110.5, 117), (8, 178, 186.5)):
      a = x[:, :faces]
      self.profile(f"feedback {faces}f", roundtrip, dtypes.f32, (a,), a, 4096, Steady(raw, limit))
    blocks = x.reshape(WORKERS, 2, 4, 16, 16)
    self.profile(
      "dynamic L1 + zero", indexed_sum, dtypes.f32, (blocks,), lambda n: blocks[:, 0] * ((n + 1) // 2) + blocks[:, 1] * (n // 2), 2049, 205
    )

  def test_short_faces(self):
    x = np.random.default_rng(47).normal(size=(WORKERS, FACES, 16, 16)).astype(np.float32)
    for height in (1, 2, 4, 8):
      a = x[:, :, :height]
      self.profile(
        f"short {height}r", vector, dtypes.f32, (a,), lambda n, a=a: -a if n % 2 else a, TRIPS, 195 if height == 8 else 99, op=lambda v: v * -1.0
      )
      self.profile(f"pack {height}r", store, dtypes.f32, (a,), a, 8192, pack_bound(FACES, rows=height))
      # One UNPACR per short face plus a shared Z reset.
      self.profile(f"unpack {height}r", reload, dtypes.f32, (a,), a, 8192,
                   Bandwidth(FACES * height * 64, 2 * FACES + 1))

  def test_unpack(self):
    rng = np.random.default_rng(263)
    x = rng.integers(-8, 9, (WORKERS, FACES, 16, 16)).astype(np.float32) / 4
    for n in (1, 2, 3, 4, 8, 16):
      a = x[:, :n]
      self.profile(f"direct {n}f", reload, dtypes.f32, (a,), a, 8192, Bandwidth(n * 1024))
    for n in (2, 3, 4):
      a, b = x[:, :n], x[:, n:2 * n]
      self.profile(f"widen {n}f", reload, dtypes.bf16, (a,), a, 8192, Bandwidth(n * 512))
      self.profile(f"ELWADD {n}f", reload, dtypes.bf16, (x[:, :2 * n],), a + b, 8192, Bandwidth(n * 1024, ports=2),
                   load=lambda v, n=n: v[:n].elwadd(v[n:]))
    for dt in (dtypes.f16, dtypes.f32, dtypes.fp8e4m3):
      data = x[:, :8]
      if dt is dtypes.fp8e4m3:
        data = data.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
      # A raw paired E4M3 MOP takes 17 cycles, even with independent banks.
      bound = Bandwidth(2048 * dt.itemsize, issue=17 if dt is dtypes.fp8e4m3 else 0, ports=2)
      self.profile(f"ELWADD {dt.name}", reload, dt, (data,), x[:, :4] + x[:, 4:8], 8192, bound,
                   load=lambda v: v[:4].elwadd(v[4:]))
      self.profile(f"ELWSUB {dt.name}", reload, dt, (data,), x[:, 4:8] - x[:, :4], 8192, bound,
                   load=lambda v: v[4:].elwsub(v[:4]))
    # An elementwise product costs one FPU pass over both sources per fidelity phase. The operands are quarters, so every phase count is exact.
    for dt, phases in ((dtypes.bf16, 1), (dtypes.bf16, 3), (dtypes.f16, 4)):
      self.profile(f"ELWMUL {dt.name} HiFi{phases}", reload, dt, (x[:, :8],), x[:, :4] * x[:, 4:8], 8192,
                   ELWMUL_CYCLES[phases], load=lambda v, phases=phases: v[:4].elwmul(v[4:], fidelity=phases))
    a = x[:, :4]
    self.profile("half widen", reload, dtypes.f16, (a,), a, 8192, 118)
    self.profile("TF32 via A", reload, dtypes.f32, (a,), a, 8192, Bandwidth(4096), via_srca=True)
    self.profile("transpose", reload, dtypes.bf16, (a,), a.swapaxes(-2, -1), 8192, Bandwidth(2048), load=lambda v: v.T)
    for pitch in (2, 3, 4):
      a = x[:, :4 * pitch].reshape(WORKERS, 4, pitch, 16, 16)
      self.profile(f"pitch {pitch}", reload, dtypes.bf16, (a,), a[:, :, -1], 8192, Bandwidth(2048),
                   load=lambda v, pitch=pitch: v[:, pitch - 1])

  def test_integer_io(self):
    bits = np.random.default_rng(415).integers(0, 2**32, (WORKERS, FACES, 16, 16), dtype=np.uint32)
    # Both types use INT32 on silicon. Exercise each API with raw sign bits.
    signed = bits.view(np.int32)
    self.profile("unpack i32", reload, dtypes.i32, (signed,), signed, 8192, Bandwidth(FACES * 1024))
    self.profile("pack u32", store, dtypes.u32, (bits,), bits, 8192, pack_bound(FACES))

  def test_low_precision(self):
    # Exercise partial groups as well as full four-face exponent sections.
    rng = np.random.default_rng(75)
    for nf in (1, 2, 3, 4):
      m = rng.integers(-7, 8, (WORKERS, nf, 16, 16))
      m[..., 0] = 4
      scale = rng.integers(-4, 5, (*m.shape[:-1], 1))
      x = np.ldexp(m.astype(np.float32) / 4, scale)
      mag = np.where(m < 0, 8 - m, m).astype(np.uint8)
      for dtype, data in [(dtypes.bfp4, mag[..., ::2] | (mag[..., 1::2] << 4)), (dtypes.bfp8, mag << 4)]:
        bits = np.concatenate(((scale + 127).astype(np.uint8).reshape(WORKERS, -1), data.reshape(WORKERS, -1)), axis=1)
        raw = bits.reshape(WORKERS, nf, -1, 16)
        # Two MOVA2D per face plus release, or four PACRs per face plus Last and exponent output.
        read, write = Bandwidth(bits.shape[1], 2 * nf + 1.5), Bandwidth(bits.shape[1], 8 * nf + 3)
        self.control(f"raw unpack {dtype.name} {nf}f", bits, x, nf, True, read, dtype)
        self.control(f"raw pack {dtype.name} {nf}f", x, raw, nf, False, write, dtype)
        self.profile(f"{dtype.name} {nf}f", reload, dtype, (bits,), x, 8192, read)
        self.profile(f"pack {dtype.name} {nf}f", store, dtypes.f32, (x,), raw, 8192, write, dtype=dtype)
    bits = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    self.profile("fp8e4m3", reload, dtypes.fp8e4m3, (bits,), x, 4096, 118)
    self.profile("pack fp8e4m3", store, dtypes.f32, (x,), bits, 8192, pack_bound(4, dtype=dtypes.fp8e4m3), dtype=dtypes.fp8e4m3)

  def test_pack(self):
    x = np.random.default_rng(63).uniform(-3, 3, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for n in (1, 2, 3, 4, 8, 16):
      a = x[:, :n]
      self.profile(f"tiled {n}f", store, dtypes.f32, (a,), a, 8192, pack_bound(n))
    for name, n, options in [
      ("pack_relu", 8, {"relu": True}),
      ("pack_f16", 8, {"dtype": dtypes.f16}),
      ("pack_bf16", 8, {"dtype": dtypes.bf16}),
      ("row_major", 16, {"layout": bh.ROW_MAJOR}),
      ("row_major_bf16", 8, {"layout": bh.ROW_MAJOR, "dtype": dtypes.bf16}),
      ("row_major_tail", 3, {"layout": bh.ROW_MAJOR}),
      *((f"slice {start}", 8, {"start": start}) for start in (1, 2, 3, 4)),
      *((f"row_major_slice {start}", 8, {"layout": bh.ROW_MAJOR, "start": start}) for start in (1, 2, 3, 4)),
    ]:
      start = options.get("start", 0)
      dtype = options.get("dtype", dtypes.f32)
      cost = pack_bound(n - start, dtype=dtype, row_major=options.get("layout") is bh.ROW_MAJOR, start=start)
      y = x[:, start:n]
      if options.get("relu"):
        y = np.maximum(y, 0)
      if options.get("dtype") is dtypes.bf16:
        y = y.astype(ml_dtypes.bfloat16).astype(np.float32)
      if options.get("dtype") is dtypes.f16:
        y = y.astype(np.float16)
      if options.get("layout") is bh.ROW_MAJOR:
        y = y.swapaxes(1, 2).reshape(WORKERS, 16, -1)
      self.profile(name, store, dtypes.f32, (x[:, :n],), y, 8192, cost, **options)

  def test_sum(self):
    x = np.random.default_rng(77).integers(-4, 5, (WORKERS, 8, 1, 16)).astype(np.float32)
    y = np.broadcast_to(x.sum((1, 3))[:, :, None], (WORKERS, 1, 16))
    self.profile("sum_all", reload, dtypes.f32, (x,), y, 4096, 99.5, op=lambda a: a.sum())

    # Nonzero padding makes a missing final-lane mask observable.
    padded = x.reshape(WORKERS, 1, 8, 1, 16)
    y = np.broadcast_to(x.reshape(WORKERS, -1)[:, :117].sum(1)[:, None, None], (WORKERS, 1, 16))
    self.profile("masked sum", reload, dtypes.f32, (padded,), y, 4096, 115.5, valid=(1, 117), op=lambda a: a.sum())

  def test_reduce_axes(self):
    x = np.random.default_rng(32).integers(-18, 15, (WORKERS, 4, 16, 16)).astype(np.float32)
    for n, ref, cost in [(16, np.sum, 214), (16, np.max, 230), (8, np.sum, 167), (2, np.max, 101.5)]:
      a = x[:, :, :n]
      self.profile(f"{ref.__name__} rows {n}", reload, dtypes.f32, (a,), ref(a, axis=2, keepdims=True), 4096,
                   cost, op=operator.methodcaller(ref.__name__, over=bh.rows))
    for ref, cost in [(np.sum, 254), (np.max, 274)]:
      y = np.broadcast_to(ref(x, axis=(1, 2, 3))[:, None, None], (WORKERS, 1, 16))
      self.profile(f"{ref.__name__} full", reload, dtypes.f32, (x,), y, 4096, cost, op=operator.methodcaller(ref.__name__))
    # Zero would be the wrong identity for an all-negative partial max.
    a = -abs(x[:, :1, :8].reshape(WORKERS, 1, 8, 1, 16)) - 1
    a[:, :, -1, :, 5:] = 10
    y = np.broadcast_to(a.reshape(WORKERS, -1)[:, :117].max(1)[:, None, None], (WORKERS, 1, 16))
    self.profile("masked max", reload, dtypes.f32, (a,), y, 4096, 129.5, valid=(1, 117), op=lambda v: v.max())

  def test_broadcast(self):
    x = np.random.default_rng(33).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32)
    r = x[:, :, :1]
    for name, data, fn, ref, cost in [
      ("row", x, lambda a: a.bcast(row=15), x[:, :, 15:], 130.5),
      ("expand row", r, lambda a: a.bcast(row=0), r, 105.5),
      ("column", x, lambda a: a.bcast(col=0), x[..., :1], 447),
      ("scalar", x, lambda a: a.bcast(row=6, col=0), x[:, :, 6:7, :1], 209.5),
    ]:
      self.profile(name, reload, dtypes.f32, (data,), np.broadcast_to(ref, x.shape), 4096, cost, op=fn)
    y = np.broadcast_to(r[:, 0, :, 11:12], (WORKERS, 1, 16))
    self.profile("elem", reload, dtypes.f32, (r,), y, 4096, 54.4, load=lambda a: a[0], op=lambda a: a.bcast(col=11))

    self.profile("scale", reload, dtypes.f32, (r,), r * r.sum((1, 3), keepdims=True), 4096, 108.5, op=lambda v: v * v.sum())

  def test_dst(self):
    x = np.random.default_rng(31).integers(-18, 15, (WORKERS, 4, 16, 16)).astype(np.float32) / 4

    def saved(v):
      mask = v < 0.0
      i = v.cast(dtypes.i32)
      return mask.where(abs(v), i.cast(dtypes.f32))

    for name, fn, ref, cost in [
      ("typed stack", typed_stack, np.where(x[:, [0, 2]] < 0., np.trunc(x[:, [2, 0]]), 3.), 891.5),
      ("slice and face", lambda v: v[:1] * v + v[2], x[:, :1] * x + x[:, 2:3], 222.5),
      ("saved mask and i32", saved, np.where(x < 0.0, abs(x), np.trunc(x)), 638.5),
      ("face reuse", lambda v: v[0] * v, x[:, :1] * x, 191),
      ("sum faces", sum, x.sum(1), 126.5),
      ("stack", lambda v: bh.stack(*(v[i] for i in (2, 0, 1))), x[:, [2, 0, 1]], 110),
    ]:
      self.profile(name, reload, dtypes.f32, (x,), ref, 4096, cost, op=fn, rtol=1e-6)

  def issue(self, name, x, fn, ref, cost, **tolerance):
    def reference(n):
      y = x
      for _ in range(n):
        y = ref(y)
      return y

    self.profile(name, vector, dtypes.f32, (x,), reference, TRIPS, FACES * 8 * cost, op=fn, **tolerance)

  def test_operators(self):
    x = np.random.default_rng(31).integers(-18, 15, (WORKERS, FACES, 16, 16)).astype(np.float32) / 4
    for name, fn, ref, cost in [
      ("neg", lambda v: -v, np.negative, 3),
      ("reverse sub", lambda v: 1.0 - v, lambda v: 1.0 - v, 3),
      ("min", lambda v: v.minimum(0.0), lambda v: np.minimum(v, 0.0), 4),
      ("div scalar", lambda v: v / 2.0, lambda v: v / 2.0, 3),
      ("div", lambda v: v / (abs(v) + 1.0), lambda v: v / (abs(v) + 1.0), 9),
      ("reverse div", lambda v: 3.0 / (abs(v) + 1.0), lambda v: 3.0 / (abs(v) + 1.0), 9),
      ("cast", lambda v: v.cast(dtypes.i32).cast(dtypes.f32), np.trunc, 13),
    ]:
      self.issue(name, x, fn, ref, cost, rtol=1e-5, atol=1e-7)
    for op in (operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne):
      cost = 8 if op in (operator.eq, operator.ne) else 7
      self.issue(f"where {op.__name__}", x, lambda v, op=op: op(v, 0.0).where(1.0, -1.0), lambda v, op=op: np.where(op(v, 0.0), 1.0, -1.0), cost)

  def test_exponentials(self):
    x = np.random.default_rng(71).uniform(-10, 4, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for name, ref, cost in [
      ("exp_fast", np.exp, 491),
      ("exp2_fast", np.exp2, 491),
      ("exp", np.exp, 3370),
      ("exp2", np.exp2, 3113),
      ("log2", np.log2, 3754),
    ]:
      data = x + 11 if name == "log2" else x
      cheap = name.endswith("_fast")
      fn = fast(name.removesuffix("_fast")) if cheap else operator.methodcaller(name)
      self.profile(name, reload, dtypes.f32, (data,), ref(data), 1024, cost, op=fn, rtol=0.032 if cheap else 1e-5, atol=1e-6)

  def test_stochastic_rounding(self):
    # All values are halfway between two representable neighbors. Both
    # answers must occur. Reload to avoid accumulating hardware rounding bias.
    for dt, step in [(dtypes.bf16, 2.0**-7), (dtypes.f16, 2.0**-10)]:
      lo = 1 + np.random.default_rng(23).integers(0, 120, (WORKERS, FACES, 16, 16)).astype(np.float32) * step

      def check_neighbors(actual, worker, lo=lo, step=step):
        np.testing.assert_array_equal(np.unique(actual - lo[worker]), [0.0, step])

      self.profile(
        f"stochastic {dt.name}",
        reload,
        dtypes.f32,
        (lo + step / 2,),
        lambda _, check_neighbors=check_neighbors: check_neighbors,
        2048,
        554,
        op=lambda v, dt=dt: v.stoch_round(dt),
      )

  def test_lane(self):
    x = np.random.default_rng(25).uniform(-3, 3, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for name, fn, ref, cost in [
      ("abs", abs, np.abs, 3),
      ("rotate", bh.sfpu.ror8, lambda v: np.roll(v, 2, axis=-1), 4),
      (
        "transpose max4",
        lambda v: bh.sfpu.fold_rows(v, "max"),
        lambda v: np.repeat(v.reshape(*v.shape[:-2], 4, 4, 16).max(-2), 4, axis=-2),
        12,
      ),
      ("setexp", lambda v: bh.sfpu.setexp(v, 127), lambda v: np.frexp(v)[0] * 2, 3),
      ("mantissa", lambda v: bh.sfpu.exman(v).cast(dtypes.f32), lambda v: np.abs(np.frexp(v)[0]) * 2.0**24, 5),
      ("maximum", lambda v: v.maximum(0.0), lambda v: np.maximum(v, 0.0), 4),
      ("lane", lambda v: v + (bh.lane() & 1).cast(dtypes.f32), lambda v: v + (np.arange(16, dtype=np.int32) & 1).astype(np.float32), 9),
      ("shift", lambda v: ((v.cast(dtypes.i32) << 1) >> 1).cast(dtypes.f32), np.trunc, 15),
      ("predicated", lambda v: (v < 0.0).where(-v, v), np.abs, 8),
      (
        "bitcast",
        lambda v: ((v.bitcast(dtypes.i32) ^ 0x800000) & 0x7FFFFFFF).bitcast(dtypes.f32),
        lambda v: ((v.view(np.int32) ^ 0x800000) & 0x7FFFFFFF).view(np.float32),
        4,
      ),
    ]:
      self.issue(name, x, fn, ref, cost)

  def test_sfpu(self):
    # Static budgets per 32 lanes, including loads/stores and dependent MAD latency.
    # Keep the reference independent of the emitted instruction count.
    x = np.random.default_rng(24).uniform(0.5, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)

    for name, fn, ref, cost in [
      ("row_max", lambda v: v.max(over=bh.cols), lambda v: np.broadcast_to(v.max(-1, keepdims=True), v.shape), 13),
      ("row_mean", lambda v: (v * 0.0625).sum(over=bh.cols), lambda v: np.broadcast_to(v.mean(-1, keepdims=True), v.shape), 16),
      ("max_abs", lambda v: v.maximum(v * -1.0), np.abs, 5),
      ("sub", lambda v: v - v, np.zeros_like, 3),
      ("add", lambda v: v + 1.0, lambda v: v + 1.0, 3),
      ("mul", lambda v: v * -1.0, np.negative, 3),
      ("fused_mad", lambda v: v * -1.0 + 3.0, lambda v: 3.0 - v, 3),
      ("recip", lambda v: v.recip(), np.reciprocal, 6),
      ("sqrt", lambda v: v.sqrt(), np.sqrt, 11),
      ("rsqrt", lambda v: v.rsqrt(), lambda v: 1 / np.sqrt(v), 11),
      ("exp_scale", lambda v: v.exp() * -0.25, lambda v: np.exp(v) * -0.25, 28),
      ("exp2_scale", lambda v: v.exp2() * -0.25, lambda v: np.exp2(v) * -0.25, 26),
      ("log2_bias", lambda v: v.log2() + 3.0, lambda v: np.log2(v) + 3.0, 30),
      ("log_bias", lambda v: v.log() + 3.0, lambda v: np.log(v) + 3.0, 32),
      ("sigmoid", lambda v: v.sigmoid(), sig, 36),
      ("silu", lambda v: v.silu(), lambda v: v * sig(v), 39),
      ("tanh", lambda v: v.tanh(), np.tanh, 48),
      ("gelu", lambda v: v.gelu(), gelu, 51),
      ("rsqrt_fast", fast("rsqrt"), lambda v: 1 / np.sqrt(v), 7),
      ("recip_fast", fast("recip"), np.reciprocal, 1),
      ("sigmoid_fast", fast("sigmoid"), sig, 3),
      ("silu_fast", fast("silu"), lambda v: v * sig(v), 3),
      ("gelu_fast", fast("gelu"), gelu, 3),
    ]:
      loose = name.endswith("_fast")
      # Repeated reciprocal and tanh accumulate roundoff over 1001 steps.
      accumulated = {"recip": 1e-4, "tanh": 3e-4}.get(name)
      self.issue(
        name,
        x,
        fn,
        ref,
        cost,
        accumulated_rtol=accumulated,
        rtol=0.06 if loose else 1e-5,
        atol=0.02 if loose else 1e-6,
      )

  def test_fused_fast(self):
    x = np.random.default_rng(24).uniform(0.5, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)
    wide = np.random.default_rng(82).uniform(-10, 4, x.shape).astype(np.float32)
    for name, fn, ref, _, cycles in FUSED_FAST:
      self.issue(f"fused_{name}_fast", x, fn, ref, cycles, rtol=0.06, atol=0.02)
    for name, fn, ref, cycles in MACRO_FAST:
      # The exponential macros are piecewise linear in the fraction: 3.13% at worst.
      exp = name in ("exp", "exp2")
      self.issue(f"macro_{name}_fast", wide if exp else x, fn, ref, cycles, rtol=0.035 if exp else 0.06, atol=1e-7 if exp else 0.02)

  def test_tanh_fast(self):
    # Stay in the first segment of the odd LUT. Its nonzero intercept
    # changes the fixed point, so iterate the quantized line explicitly.
    x = np.random.default_rng(71).uniform(-0.45, 0.45, (WORKERS, FACES, 16, 16)).astype(np.float32)

    def reference(n):
      y = x
      for _ in range(n):
        y = y * 0.92431640625 + np.copysign(np.float32(0.00702667236328125), y)
      return y

    self.profile("tanh_fast", vector, dtypes.f32, (x,), reference, TRIPS, FACES * 256 // 32, op=fast("tanh"), atol=1e-6)

  def test_shuffles(self):
    x = np.random.default_rng(19).uniform(-2, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)

    def shift_ref(axis, k):
      def f(v):
        y = np.roll(v, k, axis=axis)
        y.swapaxes(axis, 0)[slice(k) if k >= 0 else slice(k, None)] = 0
        return y
      return f

    def sort_step_ref(d):
      def f(v):
        p = v[..., np.arange(16) ^ d]
        return np.where(((np.arange(16) // d) % 2) == 0, np.minimum(v, p), np.maximum(v, p))
      return f

    for name, fn, ref, cost in [
      ("swap_adjacent", lambda v: v.swap_adjacent(), lambda v: v[..., np.arange(16) ^ 1], 3),
      ("shift_cols+3", lambda v: v.shift_cols(3), shift_ref(3, 3), 5),
      ("shift_cols-5", lambda v: v.shift_cols(-5), shift_ref(3, -5), 20),
      ("shift_rows+2", lambda v: v.shift_rows(2), shift_ref(2, 2), 5),
      ("shift_rows-3", lambda v: v.shift_rows(-3), shift_ref(2, -3), 3.25),
      ("sort_step_1", lambda v: v.sort_step(1, 16), sort_step_ref(1), 3),
      ("sort_step_4", lambda v: v.sort_step(4, 16), sort_step_ref(4), 24.5),
      ("sort", lambda v: v.sort(), np.sort, 185),
    ]:
      self.issue(name, x, fn, ref, cost)

    def rope_loop(g, a, cos, sin, *, trips):
      c, s = g.eval(cos), g.eval(sin)
      for _, st in g.loop(trips, carry=dict(v=a)): st.next(v=st.v.rope(c, s))
      return st.v.pack()

    rng = np.random.default_rng(20)
    x4 = rng.uniform(-2, 2, (WORKERS, 4, 16, 16)).astype(np.float32)
    theta = np.broadcast_to(np.float32(0.01), x4.shape).copy()
    c, s = np.cos(theta), np.sin(theta)
    def rope_ref(n):
      cn, sn = np.cos(n * theta), np.sin(n * theta)
      rot = x4[..., np.arange(16) ^ 1]
      rot[..., ::2] *= -1
      return x4 * cn + rot * sn
    self.profile("rope", rope_loop, dtypes.f32, (x4, c, s), rope_ref, TRIPS, 380, rtol=1e-4, atol=1e-4)

  def _steady(self, name, device, run_n, hi, lo, floor, limit, verify_fn=None):
    def sample(n):
      cg, res = run_n(n)
      cg.run(wait=True)
      ts = []
      for _ in range(9):
        cg.run(wait=True)
        ts.append(max(t for _, t in cg.timings_us()))
      if verify_fn is not None:
        verify_fn(res, n)
      return median(ts)

    elapsed = sample(hi) - sample(lo)
    actual = elapsed * WALL_CLOCK_HZ / (hi - lo)
    print(f"card {device} bound     {name:20s} {actual:8.3f} cycles vs {floor:8.3f} floor  limit {limit:.2f}  {floor / actual:.1%} utilization", flush=True)
    self.assertGreaterEqual(actual, floor * 0.98, name)
    self.assertLessEqual(actual, limit * 1.02, name)

  def test_dram(self):
    @bh.kernel(cores=138)
    def dram_read(g, x, *, trips):
      for i in g.loop(trips): x[g.core.id, i % 8].read()
      return x[g.core.id, 0].read()

    @bh.kernel(cores=138)
    def dram_write(g, x, *, trips):
      out = g.dram((138, 8, 4, 16, 16), dtypes.f32)
      for i in g.loop(trips): out[g.core.id, i % 8] = x
      return out

    @bh.kernel(cores=138)
    def dram_read_2d(g, x, *, trips):
      for i in g.loop(trips): x[g.core.id, i % 4, :, :4].read()
      return x[g.core.id, 0, :, :4].read()

    @bh.kernel(cores=138)
    def dram_mcast_row(g, x, *, trips):
      for i, s in g.loop(trips, carry=dict(acc=bh.zeros((4, 16, 16)))):
        s.next(acc=s.acc + x[g.core.y, i % 8].mcast(to=g.core.row))
      return s.acc.pack()

    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      card = bh.device(device)
      if card.grid.workers < 138: continue
      xall = np.arange(138, dtype=np.float32)[:, None, None, None, None] * np.ones((1, 8, 4, 16, 16), np.float32)
      x2d = np.arange(138, dtype=np.float32)[:, None, None, None, None, None] * np.ones((1, 4, 2, 8, 16, 16), np.float32)
      xrow = np.arange(10, dtype=np.float32)[:, None, None, None, None] * np.ones((1, 8, 4, 16, 16), np.float32)
      b_all = bh.Buffer.from_numpy(xall, layout=bh.TILED, device=card)
      b_2d = bh.Buffer.from_numpy(x2d, layout=bh.TILED, device=card)
      b_row = bh.Buffer.from_numpy(xrow, layout=bh.TILED, device=card)
      try:
        with self.subTest(device=device, kernel="DRAM read 138c"), bh.l1_scope():
          def run_r(n, b=b_all):
            g = bh.CommandGraph(); y = dram_read.specialize(trips=n).enqueue(g, b, timed=True); return g.compile(), y
          self._steady("DRAM read 138c", device, run_r, 256, 64, 138 * 4096 / 360, 2150,
                       lambda y, _: np.testing.assert_array_equal(y.numpy(worker=137, raw=True), xall[137, 0]))
        with self.subTest(device=device, kernel="DRAM write 138c"), bh.l1_scope():
          l1_in = bh.Buffer.from_numpy(np.full((4, 16, 16), 3.0, np.float32), layout=bh.TILED, device=card, l1=True)
          def run_w(n, src=l1_in):
            g = bh.CommandGraph(); y = dram_write.specialize(trips=n).enqueue(g, src, timed=True); return g.compile(outputs=y), y
          self._steady("DRAM write 138c", device, run_w, 256, 64, 138 * 4096 / 320, 2750,
                       lambda y, _: (np.testing.assert_array_equal(y.numpy(raw=True)[137, 0], np.full((4, 16, 16), 3.0, np.float32)), y.free()))
        with self.subTest(device=device, kernel="DRAM 2D read 138c"), bh.l1_scope():
          def run_2d(n, b=b_2d):
            g = bh.CommandGraph(); y = dram_read_2d.specialize(trips=n).enqueue(g, b, timed=True); return g.compile(), y
          self._steady("DRAM 2D read 138c", device, run_2d, 128, 32, 138 * 8192 / 360, 4200,
                       lambda y, _: np.testing.assert_array_equal(y.numpy(worker=137, raw=True), x2d[137, 0, :, :4]))
        with self.subTest(device=device, kernel="DRAM mcast row"), bh.l1_scope():
          def run_mc(n, b=b_row):
            g = bh.CommandGraph(); y = dram_mcast_row.specialize(trips=n).enqueue(g, b, timed=True); return g.compile(), y
          self._steady("DRAM mcast row", device, run_mc, 256, 64, 138 * 4096 / 680, 1200,
                       lambda y, n: np.testing.assert_array_equal(y.numpy(worker=17, raw=True), np.full((4, 16, 16), 7.0 * n, np.float32)))
      finally:
        b_all.free(); b_2d.free(); b_row.free()

  def test_collectives_and_noc(self):
    @bh.kernel(cores=4)
    def k_l1_copy(g, x, *, trips):
      dst = g.l1(x)
      for _ in g.loop(trips): x.l1_copy(to=dst)
      return dst

    @bh.kernel(cores=10)
    def k_mcast_col(g, x, *, trips):
      for _ in g.loop(trips): x.mcast(to=g.core.col)
      return x.mcast(to=g.core.col)

    @bh.kernel(cores=10)
    def k_send_ring(g, x, *, trips):
      for _ in g.loop(trips): x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))
      return x.send(to=(0, (g.core.y + 1) % 10), source=(0, (g.core.y + 9) % 10))

    @bh.kernel(cores=10)
    def k_gather_col(g, x, *, trips):
      for _ in g.loop(trips): x.gather(root=(0, 0), at=g.core.y, count=10)
      return x.gather(root=(0, 0), at=g.core.y, count=10)

    @bh.kernel(cores=10)
    def k_barrier_col(g, x, *, trips):
      for _ in g.loop(trips): g.barrier(g.core.col)
      return x.l1_copy()

    @bh.kernel(cores=10)
    def k_remote_read(g, x, *, trips):
      w = g.l1(x, shared=True)
      w[...] = x
      g.barrier(g.core.col)
      for _ in g.loop(trips): w.from_core(0, 0).read()
      return w.from_core(0, 0).read()

    @bh.kernel(cores=2)
    def k_channel(g, x, *, trips):
      out = g.dram((1, *x.shape), x.dtype)
      ch = g.channel(x.shape, x.dtype, depth=4, src=0, dst=1)
      with g.role(0):
        for _ in g.loop(trips): ch.push(x)
      with g.role(1):
        for _, s in g.loop(trips, carry=dict(acc=bh.zeros(x.shape))):
          s.next(acc=s.acc + ch.pop())
        out[0] = s.acc
      return out

    @bh.kernel(cores=10)
    def k_route(g, x, ids, *, trips):
      out = g.l1((1, 16), dtypes.i32)
      for _ in g.loop(trips):
        inbox, n = x.route(to_core=ids.scalar(0), capacity=10, group=g.core.col)
        out.store_l1(0, n)
      return out

    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      card = bh.device(device)
      vals = np.arange(1, 11, dtype=np.float32)[:, None, None, None] * np.ones((1, 4, 16, 16), np.float32)
      ids_np = ((np.arange(10, dtype=np.int32) + 1) % 10)[:, None, None] * np.ones((1, 1, 16), np.int32)
      with bh.l1_scope():
        t4 = bh.Buffer.shard_l1(vals, card, layout=bh.TILED)
        t1 = bh.Buffer.shard_l1(vals[:, :1].copy(), card, layout=bh.TILED)
        ids = bh.Buffer.shard_l1(ids_np, card, layout=bh.TILED)

        def run_k(k, args, hi, lo, name, floor, limit, check_fn, outputs=False):
          with self.subTest(device=device, kernel=name):
            def run_n(n):
              g = bh.CommandGraph()
              y = k.specialize(trips=n).enqueue(g, *args, timed=True)
              return g.compile(outputs=y if outputs else None), y
            self._steady(name, device, run_n, hi, lo, floor, limit, check_fn)

        run_k(k_l1_copy, (t4,), 2048, 512, "L1 copy 4f", 64, 260,
              lambda y, _: np.testing.assert_array_equal(y.numpy(worker=3, raw=True), vals[3]))
        run_k(k_mcast_col, (t4,), 512, 128, "L1 mcast col 4f", 160 + 4096 / 64, 950,
              lambda y, _: np.testing.assert_array_equal(y.numpy(worker=9, raw=True), vals[0]))
        run_k(k_send_ring, (t4,), 512, 128, "L1 send ring 4f", 160 + 4096 / 64, 1250,
              lambda y, _: np.testing.assert_array_equal(y.numpy(worker=0, raw=True), vals[9]))
        run_k(k_gather_col, (t4,), 512, 128, "L1 gather 10x 4f", 10 * 4096 / 64, 1750,
              lambda y, _: np.testing.assert_array_equal(y.numpy(worker=0, raw=True), vals))
        run_k(k_barrier_col, (t1,), 512, 128, "L1 barrier 10c", 120, 600,
              lambda y, _: np.testing.assert_array_equal(y.numpy(worker=5, raw=True), vals[5, :1]))
        run_k(k_remote_read, (t4,), 512, 128, "L1 remote_read 4f", 10 * 4096 / 64, 850,
              lambda y, _: np.testing.assert_array_equal(y.numpy(worker=9, raw=True), vals[0]))
        run_k(k_channel, (t4,), 256, 64, "L1 channel d4 4f", 160 + 4096 / 64, 1200,
              lambda y, n: (np.testing.assert_array_equal(y.numpy(raw=True)[0], vals[0] * n), y.free()), outputs=True)
        run_k(k_route, (t1, ids), 256, 64, "L1 route 10c 1f", 240, 2200,
              lambda y, _: self.assertEqual(int(y.numpy(worker=0, raw=True)[0, 0]), 1))

  def test_rv32_control(self):
    @bh.kernel(cores=1)
    def while_store(g, counts, *, trips):
      out = g.l1((1, 16), dtypes.i32)
      for i, s in g.while_loop(lambda i, s: s.total < 1000000, max_trips=trips, carry=dict(total=0)):
        out.store_l1(i % 16, s.total)
        s.next(total=s.total + counts.scalar(i % 16))
      out.store_l1(0, s.total)
      return out

    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      card = bh.device(device)
      with self.subTest(device=device), bh.l1_scope():
        cnt = bh.Buffer.from_numpy(np.ones((1, 16), np.int32), layout=bh.TILED, device=card, l1=True, cores=1)
        def run_n(n, c=cnt):
          g = bh.CommandGraph(); y = while_store.specialize(trips=n).enqueue(g, c, timed=True); return g.compile(), y
        self._steady("RV32 while+store", device, run_n, 2048, 512, 16, 60,
                     lambda y, n: self.assertEqual(int(y.numpy(worker=0, raw=True)[0, 0]), n))

  @unittest.skipUnless(os.getenv("TT_TEST_DEVICE") == "2", "requires two Blackhole cards")
  def test_ethernet(self):
    @bh.kernel(cores=138)
    def eth_exchange(g, x, *, trips):
      for _ in g.loop(trips): x.exchange()
      return x.exchange()

    cl = bh.get_cluster()
    c0, c1 = cl.cards[:2]
    with bh.l1_scope():
      e0 = bh.Buffer.from_numpy(np.full((4, 16, 16), 1.0, np.float32), layout=bh.TILED, device=c0, l1=True)
      e1 = bh.Buffer.from_numpy(np.full((4, 16, 16), 2.0, np.float32), layout=bh.TILED, device=c1, l1=True)
      def run_n(n):
        g = bh.CommandGraph(cl)
        y0 = eth_exchange.specialize(trips=n).enqueue(g, e0, timed=True)
        y1 = eth_exchange.specialize(trips=n).enqueue(g, e1, timed=True)
        return g.compile(), (y0, y1)
      def check_ex(ys, _):
        np.testing.assert_array_equal(ys[0].numpy(worker=137, raw=True), np.full((4, 16, 16), 2.0, np.float32))
        np.testing.assert_array_equal(ys[1].numpy(worker=137, raw=True), np.full((4, 16, 16), 1.0, np.float32))
      self._steady("ETH exch 138c 4f", "0+1", run_n, 32, 8, 138 * 4096 / 40, 30000, check_ex)


def tx(code):
  return [tt.decode(tt.outline(w)) for ins in code for w in ins.words if w & 3 != 3]


def inner_loop(code):
  # The first backward branch closes the innermost loop of these kernels.
  end = next(i for i, ins in enumerate(code) if ins.op == "blt")
  start = next(i for i, ins in enumerate(code[:end]) if ins.op == "label" and ins.label == code[end].label)
  return code[start + 1:end]


def mop_config(code):
  regs, words = {}, []
  for ins in code:
    if ins.op == "li":
      regs[ins.rd] = ins.imm
    elif ins.rd is not None:
      regs.pop(ins.rd, None)
    if ins.op == "sw" and regs.get(ins.rs1) == cfg.MOP_CFG:
      words.append((ins.imm, regs[ins.rs2]))
  assert [off for off, _ in words] == list(range(0, 36, 4)), words
  return [v for _, v in words]


def lower(builder, *args, to="emit", **options):
  return bh.kernel(builder, cores=WORKERS, **options).lower(*args, to=to)


class TestRooflineCodegen(unittest.TestCase):
  def test_face_coordinates(self):
    @bh.kernel(cores=1)
    def coords(g, x):
      return (x + bh.lane_row() + bh.lane_col() + bh.lane()).pack()

    for rows in (1, 2, 4, 8, 16):
      with self.subTest(rows=rows):
        words = tx(coords.lower(bh.l1((2, rows, 16), dtypes.i32)).assembly[MATH])
        self.assertFalse(any(w.op in (O.REPLAY, O.MOP) for w in words))
        self.assertEqual([w.imm for w in words if w.op == O.SFPLOADI], [15, 63])
        offsets = [16 * f + j for f in (0, 1) for j in range(0, max(4, rows), 2)]
        self.assertEqual([w.addr for w in words if w.op == O.SFPSTORE], offsets)
        adds = [w for w in words if w.op == O.SFPIADD and w.src == 15]
        self.assertEqual(len(adds), len(offsets))
        for addr, add in zip(offsets, adds):
          self.assertEqual(add.mode, 5)
          # SFPSTORE writes four rows, selecting column parity with address bit 1.
          for i in range(32):
            row, col = (addr & 12) + i // 8, (i % 8) * 2 + ((addr >> 1) & 1)
            if row < rows:
              v = 2 * i + add.imm
              self.assertEqual((v >> 4, v & 15, v & 63), (row, col, (row % 4) * 16 + col))
        reg = adds[0].dest
        self.assertEqual([w for w in words if w.op == O.SFPSHFT], [tt.SFPSHFT(imm=0xFFC, src=reg, dest=1, mode=7)] * len(adds))
        masks = [tt.SFPAND(imm=m, src=reg, dest=1, mode=1) for m in (12, 13)]
        self.assertEqual([w for w in words if w.op == O.SFPAND], masks * len(adds))

  def test_column_replay(self):
    @bh.kernel(cores=1)
    def cols(g, x):
      return (x + bh.lane_col()).pack()
    code = cols.lower(bh.l1((2, 16, 16), dtypes.i32)).assembly[MATH]
    words = tx(code)
    self.assertIn(tt.MOP(template=1), words)
    self.assertIn(tt.SETC16(word=cfg.ADDR_MOD[7].dst_incr.word, value=4), words)
    self.assertEqual([w.imm for w in words if w.op == O.SFPIADD and w.src == 15], [0, 1])
    self.assertEqual([w.addr for w in words if w.op == O.SFPLOAD], [0, 2])
    self.assertEqual(mop_config(code)[:2], [8, 1])

  def test_splat_loads(self):
    @bh.kernel(cores=1)
    def constant(g): return g.eval(bh.splat(-0x1234567)).pack()

    @bh.kernel(cores=1)
    def small(g): return g.eval(bh.splat(g.param("v", 0, 65536))).pack()

    @bh.kernel(cores=1)
    def wide(g): return g.eval(bh.splat(g.param("v"), shape=(2, 8, 16))).pack()

    # Evaluate the RV32 patch sequence, including sign extension, before decoding the resulting words.
    def pushed(code, v):
      regs, words = {}, []
      for i in code:
        match i.op:
          case "li": regs[i.rd] = i.imm
          case "lw": regs[i.rd] = v
          case "srai": regs[i.rd] = regs[i.rs1] >> i.imm
          case "and": regs[i.rd] = regs[i.rs1] & regs[i.rs2]
          case "or": regs[i.rd] = regs[i.rs1] | regs[i.rs2]
          case "push_word": words.append(regs[i.rs1])
      return words

    static = constant.lower().assembly[MATH]
    self.assertEqual(pushed(static, 0), [])
    self.assertEqual([int(w) for w in tx(static) if w.op == O.SFPLOADI], [0x7108FEDC, 0x710ABA99])
    self.assertEqual([w.addr for w in tx(static) if w.op == O.SFPSTORE], [0, 2])
    narrow = small.lower().assembly[MATH]
    for v in (0, 32768, 65535): self.assertEqual(pushed(narrow, v), [0x71020000 | v])
    full = wide.lower().assembly[MATH]
    for v in (-2**31, -0x1234567, -1, 0, 65536, 2**31 - 1):
      self.assertEqual(pushed(full, v), [0x71080000 | ((v >> 16) & 65535), 0x710A0000 | (v & 65535)])
    stores = [tt.SFPSTORE(lreg=0, format=tt.SfpuFormat.INT32, addr=16*f+j) for f in (0, 1) for j in range(0, 8, 2)]
    self.assertEqual([w for w in tx(full) if w.op == O.SFPSTORE], stores)

  def test_splat_loop(self):
    @bh.kernel(cores=1)
    def accumulate(g):
      v = g.param("v", 0, 17)
      for i, c in g.loop(10, carry=dict(a=bh.splat(0))): c.next(a=c.a + bh.splat(i + v))
      return c.a.pack()
    code = inner_loop(accumulate.lower().assembly[MATH])
    self.assertEqual(sum(i.op == "push_word" for i in code), 1)
    self.assertFalse(any(w.op in (O.REPLAY, O.MOP) for w in tx(code)))

  def test_unpack_and_add(self):
    for dtype in (dtypes.f32, dtypes.i32, dtypes.u32, dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.bfp4, dtypes.bfp8):
      with self.subTest(dtype=dtype):
        p = lower(reload, bh.l1((4, 16, 16), dtype), trips=8192)
        direct = dtype in (dtypes.f32, dtypes.i32, dtypes.u32)
        body = tx(inner_loop(p.assembly[UNPACK]))
        self.assertFalse(any(w.writes_cfg for w in body))
        self.assertEqual([w.set_dvalid for w in body if w.op == O.UNPACR], [int(not direct)])
        if direct:
          self.assertFalse(tx(p.assembly[MATH]))
        else:
          code = p.assembly[MATH]
          math = tx(inner_loop(code))
          if dtype in (dtypes.f16, dtypes.fp8e4m3):
            self.assertEqual([w.addr_mod for w in math if w.op == O.MOVA2D], [1] * 7 + [2])
            self.assertIn(tt.SETRWC(release=1), math)
            self.assertIn(tt.MOP(template=1), math)  # SFPU exponent correction.
          else:
            self.assertEqual(math, [tt.MOP(template=1)])
            outer, inner, _, release, _, move, _, last, other = mop_config(code)
            self.assertEqual((outer, inner), (1, 8))
            self.assertEqual(release, tt.SETRWC(release=1))
            self.assertEqual(move, tt.MOVA2D(rows=2, addr_mod=1))
            self.assertEqual(last, tt.MOVA2D(rows=2, addr_mod=2))
            self.assertEqual(other, last)
    p = lower(reload, bh.l1((8, 16, 16), dtypes.bf16), trips=8192, load=lambda a: a[:4].elwadd(a[4:]))
    self.assertEqual(tx(inner_loop(p.assembly[MATH])), [tt.MOP(template=1)])
    self.assertEqual(mop_config(p.assembly[MATH])[2], tt.replay_exec(7))
    self.assertEqual(mop_config(p.assembly[MATH])[5], tt.ELWADD(addr_mod=2, release=3))
    self.assertEqual([w for w in tx(p.assembly[MATH]) if w.op == O.ELWADD][:7], [tt.ELWADD(addr_mod=1)] * 7)
    self.assertFalse(any(w.op == O.SETC16 and w.word == cfg.ADDR_MOD[6].dst_incr.word for w in tx(p.assembly[MATH])))

  def test_matrix_phases(self):
    for m, n, height, phases in itertools.product(range(1, 5), range(1, 5), (1, 2, 8, 16), range(1, 5)):
      with self.subTest(m=m, n=n, height=height, phases=phases):
        p = lower(matmul, bh.l1((m, height, 16), dtypes.bf16), bh.l1((n, 16, 16), dtypes.bf16), trips=17, fidelity=phases)
        code = p.assembly[MATH]
        words = tx(code)
        self.assertEqual(sum(w.op == O.MOP for w in words), 1)
        self.assertFalse(any(i.op == "blt" for i in code))
        outer, inner, _, _, _, loop, second, last, other = mop_config(code)
        self.assertEqual((outer, inner), (17, phases))
        # 4 advances eight rows, 5 changes SrcA face, 3 changes SrcB face.
        row = ([4, 5] if height == 16 else [5]) * n
        row[-1] = 3
        mods = (row * m)[:-1]
        self.assertEqual([w for w in words if w.op == O.MVMUL], [tt.MVMUL(addr_mod=i) for i in mods])
        self.assertEqual([w.length for w in words if w.op == O.REPLAY and w.record], [len(mods)] if mods else [])
        if mods:
          self.assertEqual(loop, tt.replay_exec(len(mods)))
        if phases > 1:
          self.assertEqual(second if mods else loop, tt.MVMUL(addr_mod=6))
        self.assertEqual(last, tt.MVMUL(addr_mod=2, release=3))
        self.assertEqual(other, last)

  def test_reuse_after_sfpu(self):
    @bh.kernel(cores=WORKERS)
    def reuse(g, a, b):
      for _, c in g.loop(11, carry=dict(v=bh.zeros((1, 1, 16, 16)))): c.next(v=c.v + a @ b)
      for _, d in g.loop(11, carry=dict(v=-c.v)): d.next(v=d.v + a @ b)
      return d.v.pack()

    # A one-face negate runs inline, leaving the first matrix MOP resident.
    tile = bh.l1((1, 16, 16), dtypes.bf16)
    words = tx(reuse.lower(tile, tile).assembly[MATH])
    self.assertEqual(sum(w.op == O.REPLAY and w.record for w in words), 1)
    first, second = [i for i, w in enumerate(words) if w.op == O.MOP]
    store = max(i for i, w in enumerate(words) if w.op == O.SFPSTORE)
    self.assertLess(first, store)
    self.assertIn(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.SFPU), words[store + 1:second])

  def test_long_k_and_stepping(self):
    tile = bh.l1((4, 16, 16), dtypes.bf16)
    code = bh.kernel(matmul, cores=WORKERS).lower(tile, tile, trips=4095).assembly[MATH]
    self.assertEqual(mop_config(code)[:2], [1, 3])
    self.assertEqual(tx(inner_loop(code)), [tt.MOP(template=1)])
    for dtype, left, right, cyclic, strided, steps in [
      (dtypes.bf16, (64, 4), (64, 4), False, False, [1, 1]),
      (dtypes.bf16, (64, 4), (64, 4), True, False, [0, 0]),
      (dtypes.bf16, (4, 64), (64, 4), True, True, [17, 17, 17, 0, 0]),
      (dtypes.bf16, (2, 4), (8, 4), True, False, []),  # Both UNPACRs use dynamic contexts.
      (dtypes.bfp8, (128, 4), (128, 4), False, False, [0, 0]),
    ]:
      with self.subTest(dtype=dtype, left=left, cyclic=cyclic):
        p = lower(stepping, bh.l1((*left, 16, 16), dtype), bh.l1((*right, 16, 16), dtype), trips=8191,
                  fidelity=1, cyclic=cyclic, strided=strided)
        code = inner_loop(p.assembly[UNPACK])
        words = tx(code)
        self.assertFalse(any(w.op == O.WRCFG for w in words))
        self.assertEqual([w.steps for w in words if w.op == O.UNPACR], steps)
        self.assertEqual(sum(w.op == O.CFGSHIFTMASK for w in words), 2 if dtype is dtypes.bfp8 else 0)
        self.assertEqual(sum(i.op == "push_word" for i in code), 2 if cyclic else 0)
        math = inner_loop(p.assembly[MATH])
        self.assertFalse(any(i.op == "sw" for i in math))
        self.assertEqual(tx(math), [tt.MOP(template=1)])

  def test_fast_macros(self):
    for name, (length, loads) in FAST_MACROS.items():
      with self.subTest(op=name):
        code = lower(vector, bh.l1((FACES, 16, 16), dtypes.f32), trips=TRIPS, op=fast(name)).assembly[MATH]
        words = tx(code)
        config = mop_config(code)
        self.assertEqual(config[:2], [TRIPS, FACES if loads == 16 else FACES * 8])
        self.assertEqual(sum(w.op == O.MOP for w in words), 1)
        self.assertIn(tt.SFPCONFIG(target=8, mode=1), words)
        self.assertEqual([w.length for w in words if w.op == O.REPLAY and w.record], [] if length == 1 else [length])
        if length == 1:
          self.assertEqual(tt.decode(config[5]).op, O.SFPLOADMACRO)
          self.assertEqual(tt.decode(config[7]).addr_mod, 2)
        else:
          self.assertEqual(config[5], tt.replay_exec(length))
          self.assertEqual(sum(w.op == O.SFPLOADMACRO for w in words), loads)

  def test_live_macro_input(self):
    def saved(g, a, *, op):
      v = g.eval(a)
      return op(v).pack(), v.pack()

    for name in FAST_MACROS:
      with self.subTest(op=name):
        p = lower(saved, bh.l1((8, 16, 16), dtypes.f32), op=fast(name))
        op, = (o for o in p.ops if o.kind == "SFPU")
        self.assertNotEqual(p.placement[op.src[0].id].at, p.placement[op.dst[0].id].at)
        self.assertFalse(any(w.op == O.SFPLOADMACRO for w in tx(p.assembly[MATH])))
        self.assertEqual(tt.decode(mop_config(p.assembly[MATH])[5]).op, O.SFPSTORE)

  def test_fused_replay(self):
    tile = bh.l1((FACES, 16, 16), dtypes.f32)
    for name, fn, _, budget, _ in FUSED_FAST:
      with self.subTest(op=name):
        p = lower(vector, tile, trips=TRIPS, op=fn)
        words = tx(p.assembly[MATH])
        (record,) = [w for w in words if w.op == O.REPLAY and w.record]
        self.assertLessEqual(record.length, budget)
        self.assertEqual(sum(w.op == O.MOP for w in words), 1)
        self.assertFalse(any(w.op == O.SFPLOADMACRO for w in words))
        groups = mop_config(p.assembly[MATH])[1]
        for op in (O.SFPLOAD, O.SFPSTORE):
          self.assertEqual(groups * sum(w.op == op for w in words), FACES * 8)
    for name, fn, _, _ in MACRO_FAST:
      with self.subTest(op=name):
        p = lower(vector, tile, trips=TRIPS, op=fn, to="select")
        macro, consumer = [o for o in p.ops if o.kind == "SFPU"]
        self.assertTrue(macro.arg.macro)
        self.assertFalse(consumer.arg.macro)
        self.assertEqual(consumer.arg.repeat[0], 4)  # the consumer's own pass still interleaves two groups
    # Two interleaved groups hide the MAD latency without any bubbles.
    p = lower(vector, tile, trips=TRIPS, op=lambda v: v * -1.0 + 3.0)
    words = tx(p.assembly[MATH])
    start = words.index(tt.REPLAY(length=6, record=1)) + 1
    self.assertEqual([w.op for w in words[start:start + 6]], [O.SFPLOAD] * 2 + [O.SFPMAD] * 2 + [O.SFPSTORE] * 2)

  def test_peeled_setup(self):
    p = lower(reload, bh.l1((FACES, 16, 16), dtypes.f32), trips=1024, op=lambda a: a.exp(fast=True))
    for role in (UNPACK, MATH):
      body = inner_loop(p.assembly[role])
      self.assertFalse(any(i.op in ("sw", "push_word") for i in body))
      self.assertFalse(any(w.writes_cfg or w.op in (O.SFPCONFIG, O.SFPLOADI, O.REPLAY) for w in tx(body)))
    self.assertIn(tt.MOP(template=1), tx(inner_loop(p.assembly[MATH])))
    self.assertEqual(sum(w.op == O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))), 4)

  def test_dst_allocation(self):
    p = lower(overlapped, bh.l1((2, 4, 16, 16), dtypes.f16), bh.l1((4, 16, 16), dtypes.f16), trips=513, k=16)
    mma = next(o for o in p.ops if o.kind == "FPU")
    slot = p.placement[mma.dst[0].id]
    self.assertEqual((slot.at, slot.size, slot.depth), (0, 256, 2))
    self.assertIs(slot, p.placement[mma.src[0].id])
    self.assertEqual([o.arg.credits for o in p.ops if o.kind == "SYNC" and o.arg.src == PACK], [1])
    for role in (MATH, PACK):
      body = tx(inner_loop(p.assembly[role]))
      self.assertIn(tt.MOP(template=1), body)
      self.assertFalse(any(w.op in (O.REPLAY, O.WRCFG) for w in body))
    for share_a in (True, False):
      p = lower(two_products, bh.l1((4, 16, 16), dtypes.bf16), bh.l1((4, 16, 16), dtypes.bf16), trips=17, share_a=share_a)
      products = [o for o in p.ops if o.kind == "FPU"]
      self.assertEqual([o.arg.release for o in products], [2 if share_a else 1, 3])
      self.assertEqual({p.placement[o.dst[0].id].at for o in products}, {0, 128})
      self.assertFalse(any(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops))

  def test_resident_transfers(self):
    for n in (1, 2, 3, 4, 8, 16):
      tile = bh.l1((n, 16, 16), dtypes.f32)
      with self.subTest(faces=n):
        p = lower(reload, tile, trips=8192)
        body = tx(inner_loop(p.assembly[UNPACK]))
        self.assertEqual([w.op for w in body], [O.UNPACR] if n <= 4 else [O.SETADCZW] + [O.UNPACR] * (n // 4))
        p = lower(store, tile, trips=8192)
        body = tx(inner_loop(p.assembly[PACK]))
        if n == 16:
          self.assertEqual(body, [tt.MOP(template=1)])
        else:
          self.assertEqual(body, [tt.PACR(rows=15)] * (4 * n - 1) + [tt.PACR(rows=15, addr_mod=1, last=1)])
    # A row-major strip has a fixed Z and relocates W at the group boundary.
    p = lower(store, bh.l1((8, 16, 16), dtypes.f32), trips=8192, start=1, layout=bh.ROW_MAJOR)
    body = tx(inner_loop(p.assembly[PACK]))
    self.assertEqual([w.value for w in body if w.op == O.SETADC], [1, 4] * 16)
    # Last clears Z. An unaligned tiled view still needs to restore it.
    p = lower(store, bh.l1((8, 16, 16), dtypes.f32), trips=8192, start=2)
    self.assertEqual(tx(inner_loop(p.assembly[PACK]))[0], tt.SETADCZW(counters=tt.Adc.PACK, mask=5, ch0_z=2))
    p = lower(store, bh.l1((8, 16, 16), dtypes.f32), trips=8192, dtype=dtypes.bf16)
    self.assertFalse(any(o.kind == "SFPU" and o.scope for o in p.ops))
    self.assertTrue(all(w.op == O.PACR for w in tx(inner_loop(p.assembly[PACK]))))

    # A conversion of a carried value must still execute on every trip.
    def changing(g, x, *, trips):
      for _, c in g.loop(trips, carry=dict(v=x)):
        c.v.pack(dtypes.bf16)
        c.next(v=-c.v)
      return c.v.pack()

    p = lower(changing, bh.l1((8, 16, 16), dtypes.f32), trips=17)
    self.assertTrue(any(o.kind == "SFPU" and o.arg.kind == "round_bf16" and o.scope for o in p.ops))

  def test_long_and_competing_replay(self):
    tile = bh.l1((16, 16, 16), dtypes.f32)
    for name, tail in (("tanh", 4), ("gelu", 8)):
      code = lower(vector, tile, trips=TRIPS, op=operator.methodcaller(name)).assembly[MATH]
      self.assertEqual([w.length for w in tx(code) if w.op == O.REPLAY and w.record], [32])
      words = tx(inner_loop(code))
      self.assertEqual(words[0], tt.replay_exec(32))
      self.assertEqual(len(words), 1 + tail)
      self.assertEqual(words[-1].addr_mod, 7)
    code = lower(two_maps, tile, trips=TRIPS).assembly[MATH]
    self.assertEqual(mop_config(code)[:2], [TRIPS, 32])
    self.assertEqual([w.length for w in tx(code) if w.op == O.REPLAY and w.record], [12])
    self.assertEqual([w.addr_mod for w in tx(code) if w.op == O.SFPSTORE], [0, 0, 0, 7])

    # Alternating short branches should not reprogram MOP_CFG or the
    # replay buffer each time the other arm executes.
    p = lower(branch, bh.l1((4, 16, 16), dtypes.f32), trips=4099)
    self.assertFalse(any(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops))
    code = p.assembly[MATH]
    self.assertFalse(any(i.op == "sw" for i in inner_loop(code)))
    self.assertFalse(any(w.op == O.REPLAY for w in tx(inner_loop(code))))
    p = lower(swap, bh.l1((8, 16, 16)), trips=4097)
    self.assertEqual(sum(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops), 3)

  def test_feedback_and_accumulation(self):
    for faces in (1, 4, 8):
      p = lower(roundtrip, bh.l1((faces, 16, 16), dtypes.f32), trips=4096)
      self.assertFalse(tx(p.assembly[MATH]))
      loop_links = [o.arg for o in p.ops if o.kind == "SYNC" and o.scope]
      self.assertEqual([(s.src, s.dst, s.credits) for s in loop_links], [(PACK, UNPACK, 0), (UNPACK, PACK, 0)])
      self.assertTrue(any(w.op == O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))))
      self.assertTrue(any(w.op in (O.PACR, O.MOP) for w in tx(inner_loop(p.assembly[PACK]))))
    p = lower(changing_store, bh.l1((4, 16, 16), dtypes.f32), trips=4097, stages=2, dtype=dtypes.bf16)
    self.assertTrue(any(o.kind == "SFPU" and o.scope and o.arg.kind == "round_bf16" for o in p.ops))

  def test_local_composition(self):
    p = lower(residual_mma, bh.l1((2, 2, 16, 16), dtypes.f16), bh.l1((4, 16, 16), dtypes.f16), bh.l1((2, 4, 16, 16), dtypes.f32), trips=513)
    mma = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual(p.placement[mma.dst[0].id].depth, 1)
    for fn, rows in ((rms_norm, 1), (softmax, 1), (four_live, 16)):
      p = lower(reload, bh.l1((4, rows, 16), dtypes.f32), trips=2048, op=fn)
      self.assertFalse(any(o.kind == "PACK" and o.scope for o in p.ops))
      self.assertEqual(sum(o.kind == "PACK" for o in p.ops), 1)
      if fn is four_live:
        # All three terms should share each of the four Dst slices.
        self.assertEqual([len(o.src) for o in p.ops if o.kind == "SFPU" and o.scope], [4])
      # Every trip stores its result, either inline or as the loop op of the MOP that runs a fused pass.
      stores = [w.op for w in tx(p.assembly[MATH])]
      if O.MOP in stores: stores.append(tt.decode(mop_config(p.assembly[MATH])[5]).op)
      self.assertIn(O.SFPSTORE, stores)
    # A simultaneous integer and predicate result followed by two stacks fits in one Dst half.
    p = lower(reload, bh.l1((4, 16, 16)), trips=2048, op=typed_stack)
    self.assertFalse(any(o.kind == "PACK" and o.scope for o in p.ops))
    outputs = [tuple(v.dtype for v in o.dst) for o in p.ops if o.kind == "SFPU" and o.scope]
    self.assertIn((dtypes.i32, dtypes.bool), outputs)

  def test_partial_rotation(self):
    tile = bh.l1((4, 16, 16), dtypes.f16)
    p = lower(overlapped, bh.l1((2, 2, 16, 16), dtypes.f16), tile, trips=513, k=16)
    mma = next(o for o in p.ops if o.kind == "FPU")
    slot = p.placement[mma.dst[0].id]
    self.assertEqual((slot.at, slot.size, slot.depth), (0, 256, 2))
    self.assertEqual([o.arg.credits for o in p.ops if o.kind == "SYNC" and o.arg.src == PACK], [1])

    p = lower(overlapped, bh.l1((2, 4, 16, 16), dtypes.f16), tile, trips=513, k=16, negate=True)
    epilogue = next(o for o in p.ops if o.kind == "SFPU" and o.arg.uses_sfpu)
    self.assertEqual(p.placement[epilogue.dst[0].id].depth, 2)
    body = inner_loop(p.assembly[MATH])
    self.assertFalse(any(i.op == "sw" for i in body))
    self.assertEqual(sum(w.op == O.SFPSTORE for w in tx(body)), 128)

    @bh.kernel(cores=WORKERS)
    def live(g, a, b):
      keep = g.eval(a)
      for _ in g.loop(17): (a[:2] @ b).pack()
      return keep.pack()

    p = live.lower(tile, tile)
    mma = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual(p.placement[mma.dst[0].id].depth, 1)

  def test_l1_acc(self):
    p = lower(accumulate, bh.l1((FACES, 16, 16), dtypes.f32), trips=4096, dtype=dtypes.f32)
    code = p.assembly[PACK]
    self.assertFalse(any(w.writes_cfg for w in tx(inner_loop(code))))
    self.assertIn(tt.MOP(template=1), tx(inner_loop(code)))
    config = mop_config(code)
    self.assertEqual(config[:2], [1, 64])
    self.assertEqual((tt.decode(config[5]).last, tt.decode(config[7]).last), (0, 1))
    field = cfg.PACK.ctx[0].l1_acc
    bit = 1 << (field.shift % 8)
    self.assertEqual([w.data & bit for w in tx(code) if w.op == O.RMWCIB2 and w.word == field.word and w.mask & bit], [0, bit])

  def test_shuffles_and_sort(self):
    tile = bh.l1((4, 16, 16), dtypes.f32)
    for name, fn, need_op, single_mop in [
      ("swap_adjacent", lambda v: v.swap_adjacent(), O.SFPSWAP, True),
      ("shift_cols_r", lambda v: v.shift_cols(3), O.SFPSHFT2, True),
      ("shift_cols_l", lambda v: v.shift_cols(-5), O.SFPSHFT2, False),
      ("shift_rows_d", lambda v: v.shift_rows(2), O.SFPTRANSP, True),
      ("shift_rows_u", lambda v: v.shift_rows(-3), O.SFPTRANSP, True),
      ("sort_step", lambda v: v.sort_step(4, 16), O.SFPSWAP, False),
      ("sort", lambda v: v.sort(), O.SFPSWAP, False),
    ]:
      with self.subTest(op=name):
        p = lower(vector, tile, trips=64, op=fn)
        self.assertFalse([n for n in p.lowering_notes if "auto-spilled" in n])
        code = p.assembly[MATH]
        words = tx(code)
        self.assertIn(need_op, [w.op for w in words])
        if single_mop:
          self.assertEqual(sum(w.op == O.MOP for w in words), 1)
          self.assertFalse(any(i.op == "blt" for i in code))
          self.assertEqual(mop_config(code)[0], 64)
        else:
          self.assertTrue(any(w.op == O.REPLAY and w.record for w in words))
          self.assertFalse(any(w.writes_cfg for w in tx(inner_loop(code))))

    @bh.kernel(cores=WORKERS)
    def rope_loop(g, x, cos, sin):
      for _, c in g.loop(64, carry=dict(v=x)): c.next(v=c.v.rope(cos, sin))
      return c.v.pack()

    p = rope_loop.lower(tile, tile, tile)
    self.assertFalse([n for n in p.lowering_notes if "auto-spilled" in n])
    words = tx(p.assembly[MATH])
    self.assertIn(O.SFPSWAP, [w.op for w in words])
    self.assertIn(tt.MOP(template=1), words)

  def test_rv32_loops_and_l1_words(self):
    @bh.kernel(cores=1)
    def scan(g, counts):
      limit = g.param("limit", 0, 33)
      out = g.l1((16, 16), dtypes.i32)
      for i, s in g.while_loop(lambda i, s: (s.total < limit) & (counts.scalar(i) != 0),
                               max_trips=16, carry=dict(total=0)):
        out.store_l1(i, s.total)
        s.next(total=s.total + counts.scalar(i))
      out.store_l1(16, s.total)
      return out

    p = scan.lower(bh.l1((16, 16), dtypes.i32))
    self.assertFalse(tx(p.assembly[MATH]))
    # Early-exit while_loop emits a conditional branch inside the loop body on BRISC.
    brisc_ops = [i.op for i in p.assembly[0]]
    self.assertTrue(any(op in ("beq", "bne", "blt", "bge") for op in brisc_ops))
    self.assertIn("sw", brisc_ops)
    self.assertIn("lw", brisc_ops)

  def test_l1_copy_and_channels(self):
    @bh.kernel(cores=WORKERS)
    def copy_only(g, x):
      return x.l1_copy()

    p = copy_only.lower(bh.l1((4, 16, 16), dtypes.bfp8))
    self.assertTrue(all(o.kind == "COPY" for o in p.ops))
    self.assertTrue(any(i.op == "call" and i.imm == bh.runtime.abi.FW_SEND for i in p.assembly[1]))
    for role in (UNPACK, MATH, PACK):
      self.assertFalse(tx(p.assembly[role]))

    @bh.kernel(cores=3)
    def fifo(g, x):
      out = g.dram(x)
      ch = g.channel((16, 16), x.dtype, depth=2, src=0, dst=g.core[1:])
      with g.role(0):
        for i in g.loop(x.shape[0]): ch.push(x[i].read(), to=1 + i % 2)
      with g.role(g.core[1:]) as rank:
        for i in g.loop(x.shape[0] // 2): out[2 * i + rank] = ch.pop().silu()
      return out

    p = fifo.lower(bh.Buffer((16, 16, 16), dtypes.f32))
    self.assertTrue(any(o.kind == "COPY" and getattr(o.arg, "depth", 0) == 2 for o in p.ops))
    self.assertTrue(p.binary.image)

    # Large L1 multicast must copy root via NoC FW_SEND, never a scalar RV32 word loop.
    @bh.kernel(cores=10)
    def l1_mc(g, x):
      return x.mcast(to=g.core.col)

    mc_code = l1_mc.lower(bh.l1((4, 16, 16), dtypes.f32)).assembly[1]
    self.assertTrue(any(i.op == "call" and i.imm == bh.runtime.abi.FW_SEND for i in mc_code))

    # Column broadcast must hoist column mask setup outside the loop and replay via MOP.
    bc_code = lower(reload, bh.l1((4, 16, 16), dtypes.f32), trips=64, op=lambda a: a.bcast(col=0)).assembly[MATH]
    self.assertIn(tt.MOP(template=1), tx(inner_loop(bc_code)))
    self.assertFalse(any(w.op == O.SFPIADD for w in tx(inner_loop(bc_code))))
