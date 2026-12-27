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
from tinybh.asm import RInst
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.compiler import lregs as lr
from tinybh.compiler.emit import RawStreams
from tinybh.compiler.uop import MATH, PACK, UNPACK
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


def pack_bound(faces, *, rows=16, dtype=bh.f32, row_major=False, start=0):
  # One PACR reads up to four rows or four aligned faces. Last costs
  # two more cycles. E4M3 goes via the packer's 16-bit input path.
  pacrs = rows * ((start % 4 + faces + 3) // 4) if row_major else faces * ((rows + 3) // 4)
  return Bandwidth(faces * rows * 16 * dtype.itemsize, pacrs * (1 if dtype is bh.fp8e4m3 else 2) + 2)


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
  stream.ten(*([tt.MOP(template=1)] * (trips // 512)))


def setup_pack(p, dest):
  pk = cfg.PACK
  p.cfg(pk.read_32b(1), pk.y_stride(64), pk.z_stride(1024), pk.w_stride(4096),
        pk.ctx[0].l1_dest_addr(dest.mem.addr // 16 - 1), cfg.PACK_ADDR_MOD[0].ysrc_incr(4), cfg.PACK_ADDR_MOD[0].ydst_incr(4))
  p.ten(tt.SETADCXX(counters=tt.Adc.PACK, x_end=15))


def raw_transfer(card, graph, src, dest, faces, unpacking, trips):
  streams = RawStreams()
  u, m, p = streams.unpack, streams.math, streams.pack
  up, pk = cfg.UNPACK[0], cfg.PACK
  size = faces * 256
  bfp = {bh.bfp4: cfg.DF.BFP4_B, bh.bfp8: cfg.DF.BFP8_B}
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
  u.ten(tt.SETADCXX(counters=tt.Adc.UNPACK0, x_end=size - 1))
  setup_pack(p, dest)

  load = tt.UNPACR(unpacker=0, per_ctx=1, set_dvalid=int(widen), last=1)
  if unpacking:
    repeat_mop(u, tt.mop_cfg_t1(1, 512, load), trips)
  else:
    u.ten(load)
  if widen:
    last = tt.MOVA2D(rows=2, addr_mod=2)
    repeat_mop(m, tt.mop_cfg_t1(512, faces * 2, tt.MOVA2D(rows=2, addr_mod=1), l0_last=last, l1_last=last, ends=(tt.SETRWC(release=1),)), trips)
    m.ten(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH), tt.SEMPOST(sems=1))
  else:
    u.ten(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.UNPACK0), tt.SEMPOST(sems=1))
  p.ten(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1))
  body, last = tt.PACR(rows=15), tt.PACR(rows=15, addr_mod=1, last=1)
  if unpacking:
    p.ten(*([body] * (faces * 4 - 1)), last)
  else:
    repeat_mop(p, tt.mop_cfg_t1(512, faces * 4, body, l0_last=last, l1_last=last), trips)
  p.ten(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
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
    u.ten(tt.SETADCXX(counters=tt.Adc.UNPACK1 if unit else tt.Adc.UNPACK0, x_end=size - 1))
    load = tt.UNPACR(unpacker=unit, per_ctx=1, set_dvalid=1, last=1)
    if unit and stream_b:
      repeat_mop(u, tt.mop_cfg_t1(1, 512, load), trips)
    else:
      u.ten(load)

  m.cfg(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0))
  m.ten(*(tt.ZEROACC(mode=1, fp32=1, where=i) for i in range((count + 1) // 2)))
  words = [tt.MVMUL(dst=i * 8, release=2 if stream_b and i == count - 1 else 0) for i in range(count)]
  for w in tt.replay_record(words):
    m.words(tt.inline(int(w)), 0x13)
  repeat_mop(m, tt.mop_cfg_t1(1, 512, tt.replay_exec(count)), trips)
  m.ten(tt.SETRWC(release=1 if stream_b else 3), tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.MATH), tt.SEMPOST(sems=1))
  setup_pack(p, dest)
  p.ten(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1))
  p.ten(*([tt.PACR(rows=15)] * (count * 2 - 1)), tt.PACR(rows=15, addr_mod=1, last=1))
  p.ten(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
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
  u.ten(tt.SETADCXX(counters=tt.Adc.UNPACK0, x_end=size - 1))
  setup_pack(p, dest)
  load = tt.UNPACR(unpacker=0, per_ctx=1, last=1)
  loads = (load,) if pieces == 1 else (tt.SETADCZW(counters=tt.Adc.UNPACK0, mask=15),
                                      tt.UNPACR(unpacker=0, per_ctx=1, steps=0x11, last=1), load)
  body, last = tt.PACR(rows=15), tt.PACR(rows=15, addr_mod=1, last=1)

  def wait(stream, bit):
    stream.ten(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=bit, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=bit))

  # Load the original data once before handing Dst to pack.
  u.ten(*loads, tt.SEMPOST(sems=1))
  if mode in ("copy", "double", "row", "sum", "max"):
    m = streams.math
    m.cfg(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0))
    wait(m, 1)
    with m.loop(trips):
      m.ten(*vector_body(mode))
    m.ten(tt.SEMPOST(sems=2))
    wait(p, 2)
    p.ten(tt.SETADC(counters=tt.Adc.PACK, channel=0, dim=3, value=1))
    p.ten(*([body] * (faces * 4 - 1)), last)
  elif mode == "parallel":
    wait(p, 1)
    # Read into the other Dst half while packing the first one.
    u.cfg(up.dst_addr[0](64 + 4096))
    if pieces == 1:
      repeat_mop(u, tt.mop_cfg_t1(1, 512, load), trips)
    else:
      repeat_mop(u, tt.mop_cfg_t1(512, 1, loads[1], loop1=load, start=loads[0]), trips)
    repeat_mop(p, tt.mop_cfg_t1(512, faces * 4, body, l0_last=last, l1_last=last), trips)
    u.ten(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.UNPACK0), tt.SEMPOST(sems=2))
    # Read back the concurrent unpack after both independent loops finish.
    p.ten(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
    wait(p, 2)
    p.ten(tt.SETADC(counters=tt.Adc.PACK, channel=0, dim=3, value=4))
    p.ten(*([body] * (faces * 4 - 1)), last)
  else:
    wait(p, 1)
    if mode == "feedback":
      u.cfg(up.base_addr[0](dest.mem.addr // 16 - 1))
    with p.loop(trips):
      if mode != "semaphore":
        p.ten(*([body] * (faces * 4 - 1)), last)
      p.ten(tt.SEMPOST(sems=2))
      wait(p, 1)
    with u.loop(trips):
      wait(u, 2)
      if mode != "semaphore":
        u.ten(*loads)
      u.ten(tt.SEMPOST(sems=1))
    # Expose the final reload to the numerical check.
    p.ten(*([body] * (faces * 4 - 1)), last)
  p.ten(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.PACK0))
  graph.exec(card, streams.compile(cores=WORKERS), [src.mem, dest.mem], reads=[src.mem], writes=[dest.mem], timed=True)
  return dest


@bh.kernel(cores=WORKERS)
def matmul(a, b, *, trips, fidelity=None):
  def step(_, acc):
    return bh.fpu.mvmul(acc, bh.unpack.b(a), bh.unpack.a(b), fidelity=fidelity)

  return bh.pack(bh.fold(trips, bh.dst.zeros((a.shape[0], b.shape[0]), face=a.rows), step))


@bh.kernel(cores=WORKERS)
def stepping(a, b, *, trips, fidelity, cyclic=False, strided=False):
  def step(k, acc):
    left = a[:, k % a.shape[1]] if strided else a[k % a.shape[0]] if cyclic else a[k]
    right = b[k % b.shape[0]] if cyclic else b[k]
    return bh.fpu.mvmul(acc, bh.unpack.b(left), bh.unpack.a(right), fidelity=fidelity)

  init = bh.dst.zeros((4, 4))
  if cyclic:
    return bh.pack(bh.fold(trips, init, step))
  return bh.pack(bh.fold(trips, init, lambda _, acc: bh.fold(a.shape[0], acc, step)))


@bh.kernel(cores=WORKERS)
def overlapped(a, b, *, trips, k, negate=False):
  shape = (a.shape[1], b.shape[0])
  def block(i, prev):
    left = a[i % 2]
    def step(_, acc):
      return bh.fpu.mvmul(acc, bh.unpack.b(left), bh.unpack.a(b))

    product = bh.fold(k, bh.dst.zeros(shape), step)
    yield bh.pack(-product if negate else product, add=prev)

  return bh.fold(trips, bh.L1[bh.Tile[bh.f32, *shape]], block)


@bh.kernel(cores=WORKERS)
def vector(x, *, trips, fn):
  return bh.pack(bh.fold(trips, bh.unpack.dst(x), lambda _, v: fn(v)))


@bh.kernel(cores=WORKERS)
def two_maps(x, *, trips):
  a, b = bh.unpack.dst(x[:8]), bh.unpack.dst(x[8:])
  u, v = bh.fold(trips, (a, b), lambda _, u, v: (-u, abs(v)))
  return bh.pack(u), bh.pack(v)


@bh.kernel(cores=WORKERS)
def format_switch(a, b, *, trips):
  def step(_, x, y):
    return bh.pack(bh.unpack.dst(a), add=x), bh.pack(bh.unpack.dst(b), add=y)

  return bh.fold(trips - 1, (bh.pack(bh.unpack.dst(a)), bh.pack(bh.unpack.dst(b), dtype=bh.f16)), step)


@bh.kernel(cores=WORKERS)
def dynamic_k(a, b, *, trips: bh.i32[1:8193]):
  return bh.pack(bh.fold(trips, bh.dst.zeros((4, 4)), lambda _, acc: bh.fpu.mvmul(acc, bh.unpack.b(a), bh.unpack.a(b))))


@bh.kernel(cores=WORKERS)
def reload(x, *, trips, fn):
  # Feed fresh inputs each time, e.g. iterating exp would overflow. Peel the
  # final iteration so we can return the result without a loop-carried copy.
  for _ in bh.loop(trips - 1):
    fn(x)
  return bh.pack(fn(x))


@bh.kernel(cores=WORKERS)
def store(x, *, trips, start=0, **options):
  v = bh.unpack.dst(x)[start:]
  for _ in bh.loop(trips - 1):
    bh.pack(v, **options)
  return bh.pack(v, **options)


@bh.kernel(cores=WORKERS)
def accumulate(x, *, trips, dtype, reset=False, reread=False):
  v = bh.unpack.dst(x)
  if reset:
    total = bh.fold(trips, bh.pack(-v, dtype=dtype), lambda i, prev: bh.pack(v, add=(prev, i > 0)))
  else:
    total = bh.fold(trips - 1, bh.pack(v, dtype=dtype), lambda _, prev: bh.pack(v, add=prev))
  return bh.pack(bh.unpack.dst(total)) if reread else total


@bh.kernel(cores=WORKERS)
def reset_then_store(x, *, trips: bh.i32[1:4097]):
  # One trip skips the fold. Otherwise the final iteration leaves L1_Acc enabled.
  v = bh.unpack.dst(x)
  total = bh.fold(trips - 1, bh.pack(v), lambda i, prev: bh.pack(v, add=(prev, i > 0)))
  return total, bh.pack(v[2] - v[0])


@bh.kernel(cores=WORKERS)
def roundtrip(x, *, trips):
  return bh.pack(bh.fold(trips, bh.unpack.dst(x), lambda _, v: bh.unpack.dst(bh.pack(v))))


@bh.kernel(cores=WORKERS)
def indexed_sum(x, *, trips):
  return bh.pack(bh.fold(trips, bh.dst.zeros((4,)), lambda i, v: v + bh.unpack.dst(x[i % 2])))


@bh.kernel(cores=WORKERS)
def swap(x, *, trips):
  a, b = bh.unpack.dst(x[:4]), bh.unpack.dst(x[4:])
  u, v = bh.fold(trips, (a, b), lambda _, u, v: (v, u))
  return bh.pack(u), bh.pack(v)


@bh.kernel(cores=WORKERS)
def branch(x, *, trips):
  def step(i, v):
    return bh.cond(i % 2 == 0, lambda: v * -1.0, lambda: v + 1.0)

  return bh.pack(bh.fold(trips, bh.unpack.dst(x), step))


@bh.kernel(cores=WORKERS)
def two_products(x, y, *, trips, share_a=False):
  def step(_, u, v):
    if share_a:
      a = bh.unpack.a(y)
      return bh.fpu.mvmul(u, bh.unpack.b(x[:2]), a), bh.fpu.mvmul(v, bh.unpack.b(x[2:]), a)
    b = bh.unpack.b(x)
    return bh.fpu.mvmul(u, b, bh.unpack.a(y[:2])), bh.fpu.mvmul(v, b, bh.unpack.a(y[2:]))

  shape = (2, 4) if share_a else (4, 2)
  u, v = bh.fold(trips, (bh.dst.zeros(shape), bh.dst.zeros(shape)), step)
  return bh.pack(u), bh.pack(v)


@bh.kernel(cores=WORKERS)
def nested_maps(x, *, trips: bh.i32[1:8194]):
  def step(i, u, v):
    return bh.fold(3, u, lambda _, a: 1. - a), bh.fold(2, v, lambda _, b: 2. - b)
  u, v = bh.fold(trips, (bh.unpack.dst(x[:4]), bh.unpack.dst(x[4:])), step)
  return bh.pack(u), bh.pack(v)


@bh.kernel(cores=WORKERS)
def residual_mma(a, b, bias, *, trips):
  residual = bh.unpack.dst(bias)
  def block(i, prev):
    def step(_, v):
      return bh.fpu.mvmul(v, bh.unpack.b(a[i % 2]), bh.unpack.a(b))
    result = bh.fold(4, bh.dst.zeros((2, 4)), step)
    yield bh.pack(result + residual, add=prev)
  return bh.fold(trips, bh.L1[bh.Tile[bh.f32, 2, 4]], block)


@bh.kernel(cores=WORKERS)
def changing_store(x, *, trips, stages, dtype):
  def step(i, v):
    result = bh.pack(v, dtype=dtype, stages=stages)
    return -bh.unpack.dst(result)
  return bh.pack(bh.fold(trips, bh.unpack.dst(x), step))


@bh.kernel(cores=WORKERS)
def changing_pack(x, *, trips, dtype):
  def block(i, prev):
    yield bh.pack(bh.unpack.dst(x[i % 2]), add=prev)
  return bh.fold(trips, bh.L1[bh.Tile[dtype, 4]], block)


@bh.kernel(cores=WORKERS)
def irregular(a, b, *, trips):
  def step(i, v):
    j = (i * 3) % a.shape[0]
    return bh.fpu.mvmul(v, bh.unpack.b(a[j]), bh.unpack.a(b[j]), fidelity=1)
  return bh.pack(bh.fold(trips, bh.dst.zeros((4, 4)), step))


def rms_norm(v):
  return v * bh.sfpu.rsqrt_fast(bh.sfpu.sum(v * v) * (1 / 64) + 1e-5)


def softmax(v):
  e = bh.sfpu.exp_fast(v - bh.sfpu.max(v))
  return e * bh.sfpu.recip_fast(bh.sfpu.sum(e))


def four_live(v):
  a, b, c, d = v[0], v[1], v[2], v[3]
  return (a * b + c * d) * (a * c + b * d) + (a * d + b * c)


def shard(card, x, dtype, valid):
  def worker(_, col, row):
    i = col * card.grid.rows + row
    return i if i < WORKERS else None

  if dtype in (bh.bfp4, bh.bfp8):
    # Each face contributes 16 exponent bytes before the packed mantissas.
    raw = bh.Buffer.shard_l1(x, [card], worker)[0]
    return raw.replace(shape=(*x.shape[1:-1], x.shape[-1] // (272 if dtype is bh.bfp8 else 144)), dtype=dtype, layout=bh.TILED, face=16)
  src = bh.Buffer.from_numpy(x.astype(np.float16) if dtype is bh.f16 else x, dtype, layout=bh.TILED, device=card)
  return bh.Buffer.shard_l1(src, [card], worker)[0].replace(valid=valid)


def check(result, expected, rtol, atol):
  if isinstance(result, tuple):
    for buf, ref in zip(result, expected, strict=True):
      check(buf, ref, rtol, atol)
    return
  for worker in range(WORKERS):
    actual = result.numpy(worker=worker, raw=True)
    if result.dtype is bh.bf16:
      actual = actual.view(ml_dtypes.bfloat16).astype(np.float32)
    if callable(expected):
      expected(actual, worker)
    else:
      np.testing.assert_allclose(actual, expected[worker], rtol=rtol, atol=atol, equal_nan=False, err_msg=f"worker {worker}")


def sig(v):
  return 1 / (1 + np.exp(-v))


def gelu(v):
  return v * sig(1.59576912 * v * (1 + 0.044715 * v * v))


# A consumer forces register fusion instead of a standalone load macro.
# The two budgets are replay slots per body and cycles per 32 lanes.
FUSED_FAST = (
  ("exp", lambda v: bh.sfpu.exp_fast(v) * -0.25, lambda v: np.exp(v) * -0.25, 15, 24),
  ("exp2", lambda v: bh.sfpu.exp2_fast(v) * -0.25, lambda v: np.exp2(v) * -0.25, 11, 17),
  ("recip", lambda v: bh.sfpu.recip_fast(v) * 1.5, lambda v: 1.5 / v, 12, 6),
  ("sigmoid", lambda v: bh.sfpu.sigmoid_fast(v) * 0.5, lambda v: sig(v) * 0.5, 5, 8),
  ("silu", lambda v: bh.sfpu.silu_fast(v) * 0.5, lambda v: v * sig(v) * 0.5, 6, 9),
  ("tanh", lambda v: bh.sfpu.tanh_fast(v) * 0.5, lambda v: np.tanh(v) * 0.5, 4, 6),
  ("gelu", lambda v: bh.sfpu.gelu_fast(v) * 0.5, lambda v: gelu(v) * 0.5, 6, 9),
  ("rsqrt", lambda v: bh.sfpu.rsqrt_fast(v) * 0.5, lambda v: 0.5 / np.sqrt(v), 16, 8),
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
    self, name, op, input_dtype, inputs, reference, trips, cycles, *, rtol=0, atol=0, accumulated_rtol=None, valid=None, **kwargs
  ):
    def expected(n):
      return reference(n) if callable(reference) else reference

    dtypes = input_dtype if isinstance(input_dtype, tuple) else (input_dtype,) * len(inputs)
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device, kernel=name), bh.l1_scope():
        card = bh.device(device)
        args = [shard(card, x, dt, valid) for x, dt in zip(inputs, dtypes, strict=True)]
        # A second check at one step catches mistakes hidden by fixed points.
        check(op(*args, trips=1, **kwargs), expected(1), rtol, atol)
        def enqueue(graph, n, args=args):
          return op.enqueue(graph, *args, trips=n, timed=True, **kwargs)
        target = "baseline"
        if op is overlapped and kwargs.get("negate"):
          target = "issue"
        elif op in (matmul, two_products, stepping, dynamic_k) or (op is overlapped and kwargs["k"] > 1):
          target = "peak"
        elif op in (vector, two_maps) and args[0].face[0] == 16:
          target = "issue"
        self.measure(name, device, enqueue, expected, trips, cycles, target, rtol if accumulated_rtol is None else accumulated_rtol, atol)

  def control(self, name, x, expected, faces, read, bound, dtype=bh.f32):
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device, kernel=name), bh.l1_scope():
        card = bh.device(device)
        src = shard(card, x, dtype if read else bh.f32, None)
        def enqueue(graph, n, card=card, src=src):
          dest = bh.Buffer.l1(bh.Tile[bh.f32 if read else dtype, faces], device=card, cores=(1 << WORKERS) - 1)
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
          x = shard(card, a[:, :max(1, faces)], bh.bf16, None)
          y = shard(card, b[:, :1], bh.bf16, None)
          def enqueue(graph, n, x=x, y=y, card=card, count=count, faces=faces):
            dest = bh.Buffer.l1(bh.Tile[bh.f32, count].replace(face=8), device=card, cores=(1 << WORKERS) - 1)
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
          src = shard(card, x, bh.f32, None)
          def enqueue(graph, n, card=card, src=src, mode=mode):
            dest = bh.Buffer.l1(bh.Tile[bh.f32, 4], device=card, cores=(1 << WORKERS) - 1)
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
            src = shard(card, x, bh.f32, None)
            def enqueue(graph, trips, card=card, src=src, faces=faces, mode=mode):
              dest = bh.Buffer.l1(bh.Tile[bh.f32, faces], device=card, cores=(1 << WORKERS) - 1)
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
      self.profile(f"{m}x{n} {height}r phase {phases}", matmul, bh.bf16, (a[:, :m, :height], b[:, :n]),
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
      self.profile(f"irregular K{k}", irregular, bh.bf16, (a, b), ref, 8191, Steady(32, 66 if k == 5 else 72))

  def test_conversion(self):
    x = np.random.default_rng(19).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32) / 8
    self.profile("single BF16", reload, bh.bf16, (x[:, :1],), x[:, :1], 8192, Steady(512 / L1_RATE, 4.5), fn=bh.unpack.dst)
    for dt in (bh.f16, bh.f32, bh.fp8e4m3):
      data = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) if dt is bh.fp8e4m3 else x
      cost = Bandwidth(4096) if dt is bh.f32 else Steady(32 * 3 + 8, 118)
      self.profile(f"transpose {dt.name}", reload, dt, (data,), x.swapaxes(-2, -1), 8192, cost, fn=lambda v: bh.unpack.dst(v, T=True))
      if dt is bh.f32:
        continue
      # Two eight-row moves per face. Correction uses load, multiply and store per group.
      self.profile(f"single {dt.name}", reload, dt, (data[:, :1],), x[:, :1], 8192, Steady(2 + 8 * 3, 40), fn=bh.unpack.dst)
      self.profile(f"widen MAD {dt.name}", reload, dt, (data,), x * 2 + 1, 8192, Steady(8 + 32 * 4, 150),
                   fn=lambda v: bh.unpack.dst(v) * 2. + 1.)

  def test_l1_rings(self):
    x = np.random.default_rng(52).normal(size=(WORKERS, 4, 16, 16)).astype(np.float32)
    for dtype in (bh.f32, bh.bf16):
      y = x if dtype is bh.f32 else x.astype(ml_dtypes.bfloat16).astype(np.float32)
      # A dependent trip needs the transfer pair and 32 groups of negation.
      # Repeated BF16 rounding consumes three additional issues per group.
      floor = pack_bound(4, dtype=dtype).cycles + 1024 * dtype.itemsize / L1_RATE + 32 * (3 if dtype is bh.f32 else 6)
      for depth in (1, 2, 3):
        # The same BF16 programs have two measured timing plateaus, up to
        # 426.3/431.4/442 cycles respectively. Keep both below the limit.
        limit = ((295, 316, 316) if dtype is bh.f32 else (427, 432, 442))[depth - 1]
        self.profile(f"{dtype.name} ring {depth}", changing_store, bh.f32, (x,), lambda n, y=y: y * (-1) ** n,
                     8193, Steady(floor, limit), stages=depth, dtype=dtype)

  def test_changing_pack(self):
    x = np.random.default_rng(83).integers(-1, 2, (WORKERS, 2, 4, 16, 16)).astype(np.float32)
    for dtype, trips, limit in ((bh.f32, 2047, 125), (bh.f16, 2047, 126), (bh.bf16, 251, 126)):
      self.profile(f"changing {dtype.name}", changing_pack, bh.f32, (x,),
                   lambda n: x[:, 0] * ((n + 1) // 2) + x[:, 1] * (n // 2), trips,
                   Steady(4096 / L1_RATE + pack_bound(4, dtype=dtype).cycles, limit), dtype=dtype)

  def test_nested_and_residual(self):
    rng = np.random.default_rng(201)
    a, b = rng.integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    # Five maps on four faces, with independent constants and an RV loop.
    self.profile("nested maps", nested_maps, bh.f32, (np.concatenate([a, b], axis=1),),
                 lambda n: (1 - a if n % 2 else a, b), 2049, Steady(5 * 32 * 3, 558))
    bias = rng.integers(-1, 2, (WORKERS, 2, 4, 16, 16)).astype(np.float32)
    left = np.stack([a[:, :2], b[:, :2]], axis=1)
    products = np.einsum("wkmij,wnjl->wkmnil", left, b)
    def ref(n):
      return 4 * (products[:, 0] * ((n + 1) // 2) + products[:, 1] * (n // 2)) + n * bias
    # A live residual excludes private half rotation. Matrix work and
    # a two-input SFPU add (two loads, add, store) share Dst.
    self.profile("MVMUL + residual", residual_mma, (bh.f16, bh.f16, bh.f32), (left, b, bias), ref, 513, Steady(4 * 64 + 64 * 4, 654))

  def test_composition(self):
    x = np.random.default_rng(46).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32) / 8
    r = x[:, :, :1]
    axes = (1, 3)
    # Warm data stays in L1. Read every input afresh so convergence cannot mask errors.
    rms = r / np.sqrt(np.mean(r * r, axis=axes, keepdims=True) + 1e-5)
    soft = np.exp(r) / np.sum(np.exp(r), axis=axes, keepdims=True)
    a, b, c, d = np.split(x, 4, axis=1)
    for name, data, fn, expected, limit in (
      ("RMSNorm 64", r, rms_norm, rms, 159),
      ("softmax 64", r, softmax, soft, 384),
      ("SwiGLU", x, lambda v: bh.sfpu.silu_fast(v[:2]) * v[2:], x[:, :2] * sig(x[:, :2]) * x[:, 2:], 208),
      ("live SiLU", x, lambda v: bh.sfpu.silu_fast(v) + v, x * sig(x) + x, 351),
      ("four live faces", x, four_live, (a * b + c * d) * (a * c + b * d) + (a * d + b * c), 396),
    ):
      fast = fn is not four_live
      self.profile(name, reload, bh.f32, (data,), expected, 2048, limit, fn=lambda v, fn=fn: fn(bh.unpack.dst(v)),
                   rtol=0.06 if fast else 0, atol=0.02 if fast else 0)

  def test_matmul(self):
    # Each MVMUL contributes 4096 FLOP per cycle per worker at one phase.
    a, b = np.random.default_rng(41).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    # Six independent Dst addresses at both eight and sixteen rows.
    for height in (8, 16):
      self.profile(f"2x3 six Dst {height}r", matmul, bh.bf16, (a[:, :2, :height], b[:, :3]),
                   lambda n, h=height: product[:, :2, :3, :h] * n, 8192, 6 * (height // 8) * 3)
    self.profile("shared SrcB", two_products, bh.bf16, (a, b), lambda n: (product[:, :, :2] * n, product[:, :, 2:] * n), 4096, 32 * 3)

    self.profile("shared SrcA", two_products, bh.bf16, (a, b), lambda n: (product[:, :2] * n, product[:, 2:] * n), 4096, 32 * 3, share_a=True)
    bits = tuple(v.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) for v in (a, b))
    self.profile("FP8 LoFi", matmul, bh.fp8e4m3, bits, lambda n: product * n, 4096, 32)

    # Reserve one element in each output face for the four mantissa
    # contributions. Ternary data alone cannot detect a wrong phase step.
    a[..., 0, :] = a[..., :, 0] = b[..., 0, :] = b[..., :, 0] = 0
    a[..., 0, 0], b[..., 0, 0] = 1 + 1 / 128, 1 + 1 / 32
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    terms = (1, 1 / 32, 1 / 128, 1 / 4096)
    for dtype, height, fidelity, phases in [(bh.bf16, 16, 1, 1), (bh.bf16, 16, None, 3), (bh.f16, 16, None, 4),
                                             (bh.f32, 16, None, 4), (bh.bf16, 8, 2, 2)]:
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
    self.profile("dynamic K", dynamic_k, bh.bf16, (a, b), lambda n: product * n, 4095, 96)

    for left, right, phases in [(bh.f16, bh.fp8e4m3, 2), (bh.fp8e4m3, bh.f16, 2), (bh.bf16, bh.f32, 4), (bh.f32, bh.bf16, 4)]:
      # SrcA narrow skips phase 1. SrcB narrow skips phase 2.
      x, y = a.copy(), b.copy()
      if left is bh.fp8e4m3:
        x[..., 0, 0] = 1
      if right is bh.fp8e4m3:
        y[..., 0, 0] = 1
      product = np.einsum("wmik,wnkj->wmnij", x, y)
      data = tuple(v.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) if dt is bh.fp8e4m3 else v for dt, v in [(left, x), (right, y)])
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
      self.profile(f"LoFi K {m}x{n}", stepping, bh.bf16, (a, b), ref, 8191, 32, fidelity=1, cyclic=True)

      if m == n:
        self.profile("LoFi linear K", stepping, bh.bf16, (a, b), lambda t, length=n: ref(t * length), 127, n * 32, fidelity=1)
        self.profile("LoFi strided K", stepping, bh.bf16, (a.swapaxes(1, 2), b), ref, 8191, 32, fidelity=1, cyclic=True, strided=True)

    # A header per four faces. Vary the row exponent across K and both banks.
    def encode(x, dtype):
      scale = rng.integers(0, 2, (*x.shape[:-1], 1))
      mantissa = np.where(x < 0, 12, x * 4).astype(np.uint8)
      data = mantissa << 4 if dtype is bh.bfp8 else mantissa[..., ::2] | (mantissa[..., 1::2] << 4)
      return np.concatenate(((scale + 127).astype(np.uint8).reshape(*x.shape[:2], -1),
                             data.reshape(*x.shape[:2], -1)), axis=-1), np.ldexp(x, scale)

    for dt, phases in ((bh.bfp4, 1), (bh.bfp8, 2)):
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
      self.profile(f"MVMUL {m}x4 K{k} + PACR", overlapped, bh.f16, inputs, ref, 513, cycles, k=k)

    # The SFPU and FPU share Dst. Charge both schedules, with pack overlapped.
    self.profile("MVMUL + neg + PACR", overlapped, bh.f16, (np.stack([a, b], axis=1), b),
                 lambda n: -16 * (product * ((n + 1) // 2) + second * (n // 2)), 513, 128 * 16 + 128 * 3, k=16, negate=True)

  def test_two_maps(self):
    x = np.random.default_rng(45).normal(size=(WORKERS, 16, 16, 16)).astype(np.float32)
    self.profile("two maps", two_maps, bh.f32, (x,), lambda n: ((-1) ** n * x[:, :8], abs(x[:, 8:])), TRIPS, 16 * 8 * 3)

  def test_format_switch(self):
    x, y = np.random.default_rng(44).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    self.profile("format switch", format_switch, (bh.bf16, bh.f32), (x, y), lambda n: (x * n, y * n), 2048, 377.5)

  def test_control(self):
    x = np.random.default_rng(27).integers(-8, 9, (WORKERS, 8, 16, 16)).astype(np.float32)
    self.profile("parallel copies", swap, bh.f32, (x,), lambda n: (x[:, 4:], x[:, :4]) if n % 2 else (x[:, :4], x[:, 4:]), 4097, 262)
    # Negate, add one, negate, add one is the identity after four trips.
    self.profile(
      "cond", branch, bh.f32, (x[:, :4],), lambda n: (-x[:, :4], 1 - x[:, :4], x[:, :4] - 1, x[:, :4])[(n - 1) % 4], 4099, 241
    )

  def test_accumulate(self):
    x = np.random.default_rng(53).integers(-1, 2, (WORKERS, 4, 16, 16)).astype(np.float32)
    # Bound the number of updates so +/-1 remains exact in the accumulator.
    for name, dtype, trips, cost, options in [
      ("pack add", bh.f32, 4096, pack_bound(4), {}),
      ("pack add + read", bh.f32, 4096, pack_bound(4), {"reread": True}),
      ("pack add fp16", bh.f16, 2048, pack_bound(4, dtype=bh.f16), {}),
      ("pack reset", bh.f32, 4096, 53, {"reset": True}),
      ("pack reset bf16", bh.bf16, 251, 61.5, {"reset": True}),
    ]:
      self.profile(name, accumulate, bh.f32, (x,), lambda n: x * n, trips, cost, dtype=dtype, **options)

    full = np.random.default_rng(54).integers(-1, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)
    # Repeated one-face updates have a different read-after-write cost
    # from a plain store. Keep a regression budget until it is modeled.
    self.profile("pack add 1f", accumulate, bh.f32, (full[:, :1],), lambda n: full[:, :1] * n, 8192, 10.65, dtype=bh.f32)
    for faces in (2, 3, 8, 16):
      a = full[:, :faces]
      self.profile(f"pack add {faces}f", accumulate, bh.f32, (a,), lambda n, a=a: a * n, 8192, pack_bound(faces), dtype=bh.f32)

    self.profile(
      "reset then store", reset_then_store, bh.f32, (x,), lambda n: (x * max(n - 1, 1), x[:, 2:3] - x[:, :1]), 4096, 53
    )

  def test_pipeline(self):
    x = np.random.default_rng(31).integers(-4, 5, (WORKERS, 8, 16, 16)).astype(np.float32)
    for faces, raw, limit in ((1, 61, 67), (4, 110.5, 117), (8, 178, 186.5)):
      a = x[:, :faces]
      self.profile(f"feedback {faces}f", roundtrip, bh.f32, (a,), a, 4096, Steady(raw, limit))
    blocks = x.reshape(WORKERS, 2, 4, 16, 16)
    self.profile(
      "dynamic L1 + zero", indexed_sum, bh.f32, (blocks,), lambda n: blocks[:, 0] * ((n + 1) // 2) + blocks[:, 1] * (n // 2), 2049, 205
    )

  def test_short_faces(self):
    x = np.random.default_rng(47).normal(size=(WORKERS, FACES, 16, 16)).astype(np.float32)
    for height in (1, 2, 4, 8):
      a = x[:, :, :height]
      self.profile(
        f"short {height}r", vector, bh.f32, (a,), lambda n, a=a: -a if n % 2 else a, TRIPS, 195 if height == 8 else 99, fn=lambda v: v * -1.0
      )
      self.profile(f"pack {height}r", store, bh.f32, (a,), a, 8192, pack_bound(FACES, rows=height))
      # One UNPACR per short face plus a shared Z reset.
      self.profile(f"unpack {height}r", reload, bh.f32, (a,), a, 8192,
                   Bandwidth(FACES * height * 64, 2 * FACES + 1), fn=bh.unpack.dst)

  def test_unpack(self):
    rng = np.random.default_rng(263)
    x = rng.integers(-8, 9, (WORKERS, FACES, 16, 16)).astype(np.float32) / 4
    for n in (1, 2, 3, 4, 8, 16):
      a = x[:, :n]
      self.profile(f"direct {n}f", reload, bh.f32, (a,), a, 8192, Bandwidth(n * 1024), fn=bh.unpack.dst)
    for n in (2, 3, 4):
      a, b = x[:, :n], x[:, n:2 * n]
      self.profile(f"widen {n}f", reload, bh.bf16, (a,), a, 8192, Bandwidth(n * 512), fn=bh.unpack.dst)
      self.profile(f"ELWADD {n}f", reload, bh.bf16, (x[:, :2 * n],), a + b, 8192, Bandwidth(n * 1024, ports=2),
                   fn=lambda v, n=n: bh.fpu.add(bh.unpack.b(v[:n]), bh.unpack.a(v[n:])))
    for dt in (bh.f16, bh.f32, bh.fp8e4m3):
      data = x[:, :8]
      if dt is bh.fp8e4m3:
        data = data.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
      # A raw paired E4M3 MOP takes 17 cycles, even with independent banks.
      bound = Bandwidth(2048 * dt.itemsize, issue=17 if dt is bh.fp8e4m3 else 0, ports=2)
      self.profile(f"ELWADD {dt.name}", reload, dt, (data,), x[:, :4] + x[:, 4:8], 8192, bound,
                   fn=lambda v: bh.fpu.add(bh.unpack.b(v[:4]), bh.unpack.a(v[4:])))
    a = x[:, :4]
    self.profile("half widen", reload, bh.f16, (a,), a, 8192, 118, fn=bh.unpack.dst)
    self.profile("TF32 via A", reload, bh.f32, (a,), a, 8192, Bandwidth(4096), fn=lambda v: bh.unpack.dst(bh.unpack.a(v)))
    self.profile("transpose", reload, bh.bf16, (a,), a.swapaxes(-2, -1), 8192, Bandwidth(2048), fn=lambda v: bh.unpack.dst(v, T=True))
    for pitch in (2, 3, 4):
      a = x[:, :4 * pitch].reshape(WORKERS, 4, pitch, 16, 16)
      self.profile(f"pitch {pitch}", reload, bh.bf16, (a,), a[:, :, -1], 8192, Bandwidth(2048),
                   fn=lambda v, pitch=pitch: bh.unpack.dst(v[:, pitch - 1]))

  def test_integer_io(self):
    bits = np.random.default_rng(415).integers(0, 2**32, (WORKERS, FACES, 16, 16), dtype=np.uint32)
    # Both types use INT32 on silicon. Exercise each API with raw sign bits.
    signed = bits.view(np.int32)
    self.profile("unpack i32", reload, bh.i32, (signed,), signed, 8192, Bandwidth(FACES * 1024), fn=bh.unpack.dst)
    self.profile("pack u32", store, bh.u32, (bits,), bits, 8192, pack_bound(FACES))

  def test_low_precision(self):
    # Exercise partial groups as well as full four-face exponent sections.
    rng = np.random.default_rng(75)
    for nf in (1, 2, 3, 4):
      m = rng.integers(-7, 8, (WORKERS, nf, 16, 16))
      m[..., 0] = 4
      scale = rng.integers(-4, 5, (*m.shape[:-1], 1))
      x = np.ldexp(m.astype(np.float32) / 4, scale)
      mag = np.where(m < 0, 8 - m, m).astype(np.uint8)
      for dtype, data in [(bh.bfp4, mag[..., ::2] | (mag[..., 1::2] << 4)), (bh.bfp8, mag << 4)]:
        bits = np.concatenate(((scale + 127).astype(np.uint8).reshape(WORKERS, -1), data.reshape(WORKERS, -1)), axis=1)
        raw = bits.reshape(WORKERS, nf, -1, 16)
        # Two MOVA2D per face plus release, or four PACRs per face plus Last and exponent output.
        read, write = Bandwidth(bits.shape[1], 2 * nf + 1.5), Bandwidth(bits.shape[1], 8 * nf + 3)
        self.control(f"raw unpack {dtype.name} {nf}f", bits, x, nf, True, read, dtype)
        self.control(f"raw pack {dtype.name} {nf}f", x, raw, nf, False, write, dtype)
        self.profile(f"{dtype.name} {nf}f", reload, dtype, (bits,), x, 8192, read, fn=bh.unpack.dst)
        self.profile(f"pack {dtype.name} {nf}f", store, bh.f32, (x,), raw, 8192, write, dtype=dtype)
    bits = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    self.profile("fp8e4m3", reload, bh.fp8e4m3, (bits,), x, 4096, 118, fn=bh.unpack.dst)
    self.profile("pack fp8e4m3", store, bh.f32, (x,), bits, 8192, pack_bound(4, dtype=bh.fp8e4m3), dtype=bh.fp8e4m3)

  def test_pack(self):
    x = np.random.default_rng(63).uniform(-3, 3, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for n in (1, 2, 3, 4, 8, 16):
      a = x[:, :n]
      self.profile(f"tiled {n}f", store, bh.f32, (a,), a, 8192, pack_bound(n))
    for name, n, options in [
      ("pack_relu", 8, {"relu": True}),
      ("pack_f16", 8, {"dtype": bh.f16}),
      ("pack_bf16", 8, {"dtype": bh.bf16}),
      ("row_major", 16, {"layout": bh.ROW_MAJOR}),
      ("row_major_bf16", 8, {"layout": bh.ROW_MAJOR, "dtype": bh.bf16}),
      ("row_major_tail", 3, {"layout": bh.ROW_MAJOR}),
      *((f"slice {start}", 8, {"start": start}) for start in (1, 2, 3, 4)),
      *((f"row_major_slice {start}", 8, {"layout": bh.ROW_MAJOR, "start": start}) for start in (1, 2, 3, 4)),
    ]:
      start = options.get("start", 0)
      dtype = options.get("dtype", bh.f32)
      cost = pack_bound(n - start, dtype=dtype, row_major=options.get("layout") is bh.ROW_MAJOR, start=start)
      y = x[:, start:n]
      if options.get("relu"):
        y = np.maximum(y, 0)
      if options.get("dtype") is bh.bf16:
        y = y.astype(ml_dtypes.bfloat16).astype(np.float32)
      if options.get("dtype") is bh.f16:
        y = y.astype(np.float16)
      if options.get("layout") is bh.ROW_MAJOR:
        y = y.swapaxes(1, 2).reshape(WORKERS, 16, -1)
      self.profile(name, store, bh.f32, (x[:, :n],), y, 8192, cost, **options)

  def test_sum(self):
    x = np.random.default_rng(77).integers(-4, 5, (WORKERS, 8, 1, 16)).astype(np.float32)
    y = np.broadcast_to(x.sum((1, 3), keepdims=True), (WORKERS, 1, 1, 16))
    self.profile("sum_all", reload, bh.f32, (x,), y, 4096, 99.5, fn=lambda a: bh.sfpu.sum(bh.unpack.dst(a)))

    # Nonzero padding makes a missing final-lane mask observable.
    padded = x.reshape(WORKERS, 1, 8, 1, 16)
    y = np.broadcast_to(x.reshape(WORKERS, -1)[:, :117].sum(1)[:, None, None, None], (WORKERS, 1, 1, 16))
    self.profile("masked sum", reload, bh.f32, (padded,), y, 4096, 115.5, valid=(1, 117), fn=lambda a: bh.sfpu.sum(bh.unpack.dst(a)))

  def test_reduce_axes(self):
    x = np.random.default_rng(32).integers(-18, 15, (WORKERS, 4, 16, 16)).astype(np.float32)
    for n, fn, ref, cost in [
      (16, bh.sfpu.sum, np.sum, 214),
      (16, bh.sfpu.max, np.max, 230),
      (8, bh.sfpu.sum, np.sum, 167),
      (2, bh.sfpu.max, np.max, 101.5),
    ]:
      a = x[:, :, :n]
      self.profile(
        f"{fn.__name__} rows {n}",
        reload,
        bh.f32,
        (a,),
        ref(a, axis=2, keepdims=True),
        4096,
        cost,
        fn=lambda v, fn=fn: fn(bh.unpack.dst(v), over=bh.rows),
      )
    for fn, ref, cost in [(bh.sfpu.sum, np.sum, 254), (bh.sfpu.max, np.max, 274)]:
      y = np.broadcast_to(ref(x, axis=(1, 2, 3), keepdims=True), (WORKERS, 1, 1, 16))
      self.profile(f"{fn.__name__} full", reload, bh.f32, (x,), y, 4096, cost, fn=lambda v, fn=fn: fn(bh.unpack.dst(v)))
    # Zero would be the wrong identity for an all-negative partial max.
    a = -abs(x[:, :1, :8].reshape(WORKERS, 1, 8, 1, 16)) - 1
    a[:, :, -1, :, 5:] = 10
    y = np.broadcast_to(a.reshape(WORKERS, -1)[:, :117].max(1)[:, None, None, None], (WORKERS, 1, 1, 16))
    self.profile("masked max", reload, bh.f32, (a,), y, 4096, 129.5, valid=(1, 117), fn=lambda v: bh.sfpu.max(bh.unpack.dst(v)))

  def test_broadcast(self):
    x = np.random.default_rng(33).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32)
    r = x[:, :, :1]
    for name, data, fn, ref, cost in [
      ("row", x, lambda a: bh.unpack.dst(a).bcast(bh.rows, 15), x[:, :, 15:], 130.5),
      ("expand row", r, lambda a: bh.unpack.dst(a, bcast=bh.Broadcast.ROW), r, 105.5),
      ("column", x, lambda a: bh.unpack.dst(a).bcast(bh.cols), x[..., :1], 461),
      ("scalar", x, lambda a: bh.unpack.dst(a).bcast(bh.Broadcast.SCALAR, 6), x[:, :, 6:7, :1], 209.5),
    ]:
      self.profile(name, reload, bh.f32, (data,), np.broadcast_to(ref, x.shape), 4096, cost, fn=fn)
    y = np.broadcast_to(r[:, :1, :, 11:12], (WORKERS, 1, 1, 16))
    self.profile("elem", reload, bh.f32, (r,), y, 4096, 57.4, fn=lambda a: a[0].elem[11])

    def scale(a):
      v = bh.unpack.dst(a)
      return v * bh.sfpu.sum(v)

    self.profile("scale", reload, bh.f32, (r,), r * r.sum((1, 3), keepdims=True), 4096, 108.5, fn=scale)

  def test_dst(self):
    x = np.random.default_rng(31).integers(-18, 15, (WORKERS, 4, 16, 16)).astype(np.float32) / 4

    def saved(v):
      mask = v < 0.0
      i = v.cast(bh.i32)
      return bh.where(mask, abs(v), i.cast(bh.f32))

    def typed_stack(v):
      i, mask = v.cast(bh.i32), v < 0.
      values = bh.dst.stack((i[2], i[0]))
      return bh.where(bh.dst.stack((mask[0], mask[2])), values.cast(bh.f32), 3.)

    for name, fn, ref, cost in [
      ("typed stack", typed_stack, np.where(x[:, [0, 2]] < 0., np.trunc(x[:, [2, 0]]), 3.), 923),
      ("slice and face", lambda v: v[:1] * v + v[2], x[:, :1] * x + x[:, 2:3], 222.5),
      ("saved mask and i32", saved, np.where(x < 0.0, abs(x), np.trunc(x)), 1140),
      ("face reuse", lambda v: v[0] * v, x[:, :1] * x, 191),
      ("sum faces", sum, x.sum(1, keepdims=True), 126.5),
      ("stack", lambda v: bh.dst.stack(v[i] for i in (2, 0, 1)), x[:, [2, 0, 1]], 110),
    ]:
      self.profile(name, reload, bh.f32, (x,), ref, 4096, cost, fn=lambda a, fn=fn: fn(bh.unpack.dst(a)), rtol=1e-6)

  def issue(self, name, x, fn, ref, cost, **tolerance):
    def reference(n):
      y = x
      for _ in range(n):
        y = ref(y)
      return y

    self.profile(name, vector, bh.f32, (x,), reference, TRIPS, FACES * 8 * cost, fn=fn, **tolerance)

  def test_operators(self):
    x = np.random.default_rng(31).integers(-18, 15, (WORKERS, FACES, 16, 16)).astype(np.float32) / 4
    for name, fn, ref, cost in [
      ("neg", lambda v: -v, np.negative, 3),
      ("reverse sub", lambda v: 1.0 - v, lambda v: 1.0 - v, 3),
      ("min", lambda v: bh.sfpu.minimum(v, 0.0), lambda v: np.minimum(v, 0.0), 4),
      ("div scalar", lambda v: v / 2.0, lambda v: v / 2.0, 3),
      ("div", lambda v: v / (abs(v) + 1.0), lambda v: v / (abs(v) + 1.0), 9),
      ("reverse div", lambda v: 3.0 / (abs(v) + 1.0), lambda v: 3.0 / (abs(v) + 1.0), 9),
      ("cast", lambda v: v.cast(bh.i32).cast(bh.f32), np.trunc, 13),
    ]:
      self.issue(name, x, fn, ref, cost, rtol=1e-5, atol=1e-7)
    for op in (operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne):
      cost = 8 if op in (operator.eq, operator.ne) else 7
      self.issue(f"where {op.__name__}", x, lambda v, op=op: bh.where(op(v, 0.0), 1.0, -1.0), lambda v, op=op: np.where(op(v, 0.0), 1.0, -1.0), cost)

  def test_exponentials(self):
    x = np.random.default_rng(71).uniform(-10, 4, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for fn, ref, cost in [
      (bh.sfpu.exp_fast, np.exp, 491),
      (bh.sfpu.exp2_fast, np.exp2, 491),
      (bh.sfpu.exp, np.exp, 3370),
      (bh.sfpu.exp2, np.exp2, 3113),
      (bh.sfpu.log2, np.log2, 3754),
    ]:
      data = x + 11 if fn is bh.sfpu.log2 else x
      self.profile(
        fn.__name__,
        reload,
        bh.f32,
        (data,),
        ref(data),
        1024,
        cost,
        fn=lambda a, fn=fn: fn(bh.unpack.dst(a)),
        rtol=0.032 if fn.__name__.endswith("_fast") else 1e-5,
        atol=1e-6,
      )

  def test_stochastic_rounding(self):
    # All values are halfway between two representable neighbors. Both
    # answers must occur. Reload to avoid accumulating hardware rounding bias.
    for dt, step in [(bh.bf16, 2.0**-7), (bh.f16, 2.0**-10)]:
      lo = 1 + np.random.default_rng(23).integers(0, 120, (WORKERS, FACES, 16, 16)).astype(np.float32) * step

      def check_neighbors(actual, worker, lo=lo, step=step):
        np.testing.assert_array_equal(np.unique(actual - lo[worker]), [0.0, step])

      self.profile(
        f"stochastic {dt.name}",
        reload,
        bh.f32,
        (lo + step / 2,),
        lambda _, check_neighbors=check_neighbors: check_neighbors,
        2048,
        554,
        fn=lambda v, dt=dt: bh.sfpu.map(lambda a: a.stoch_round(dt).cast(bh.f32), bh.unpack.dst(v)),
      )

  def test_lane(self):
    x = np.random.default_rng(25).uniform(-3, 3, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for name, fn, ref, cost in [
      ("abs", abs, np.abs, 3),
      ("rotate", lr.ror8, lambda v: np.roll(v, 2, axis=-1), 4),
      (
        "transpose max4",
        lambda v: lr.fold_rows(v, "max"),
        lambda v: np.repeat(v.reshape(*v.shape[:-2], 4, 4, 16).max(-2), 4, axis=-2),
        12,
      ),
      ("setexp", lambda v: lr.setexp(v, 127), lambda v: np.frexp(v)[0] * 2, 3),
      ("mantissa", lambda v: lr.exman(v).cast(bh.f32), lambda v: np.abs(np.frexp(v)[0]) * 2.0**24, 5),
      ("maximum", lambda v: lr.maximum(v, 0.0), lambda v: np.maximum(v, 0.0), 4),
      ("lane", lambda v: v + (lr.lane() & 1).cast(bh.f32), lambda v: v + (np.arange(16, dtype=np.int32) & 1).astype(np.float32), 9),
      ("shift", lambda v: ((v.cast(bh.i32) << 1) >> 1).cast(bh.f32), np.trunc, 15),
      ("predicated", lambda v: lr.where(v < 0.0, -v, v), np.abs, 8),
      (
        "bitcast",
        lambda v: ((v.bitcast(bh.i32) ^ 0x800000) & 0x7FFFFFFF).bitcast(bh.f32),
        lambda v: ((v.view(np.int32) ^ 0x800000) & 0x7FFFFFFF).view(np.float32),
        4,
      ),
    ]:
      self.issue(name, x, lambda v, fn=fn: bh.sfpu.map(fn, v), ref, cost)

  def test_sfpu(self):
    # Static budgets per 32 lanes, including loads/stores and dependent MAD latency.
    # Keep the reference independent of the emitted instruction count.
    x = np.random.default_rng(24).uniform(0.5, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)

    for name, fn, ref, cost in [
      ("row_max", bh.sfpu.row_max, lambda v: np.broadcast_to(v.max(-1, keepdims=True), v.shape), 13),
      ("row_mean", lambda v: bh.sfpu.row_sum(v * 0.0625), lambda v: np.broadcast_to(v.mean(-1, keepdims=True), v.shape), 16),
      ("max_abs", lambda v: bh.sfpu.maximum(v, v * -1.0), np.abs, 5),
      ("sub", lambda v: v - v, np.zeros_like, 3),
      ("add", lambda v: v + 1.0, lambda v: v + 1.0, 3),
      ("mul", lambda v: v * -1.0, np.negative, 3),
      ("fused_mad", lambda v: v * -1.0 + 3.0, lambda v: 3.0 - v, 3),
      ("recip", bh.sfpu.recip, np.reciprocal, 6),
      ("sqrt", bh.sfpu.sqrt, np.sqrt, 11),
      ("rsqrt", bh.sfpu.rsqrt, lambda v: 1 / np.sqrt(v), 11),
      ("exp_scale", lambda v: bh.sfpu.exp(v) * -0.25, lambda v: np.exp(v) * -0.25, 28),
      ("exp2_scale", lambda v: bh.sfpu.exp2(v) * -0.25, lambda v: np.exp2(v) * -0.25, 26),
      ("log2_bias", lambda v: bh.sfpu.log2(v) + 3.0, lambda v: np.log2(v) + 3.0, 30),
      ("log_bias", lambda v: bh.log(v) + 3.0, lambda v: np.log(v) + 3.0, 32),
      ("sigmoid", bh.sfpu.sigmoid, sig, 36),
      ("silu", bh.sfpu.silu, lambda v: v * sig(v), 39),
      ("tanh", bh.sfpu.tanh, np.tanh, 48),
      ("gelu", bh.sfpu.gelu, gelu, 51),
      ("rsqrt_fast", bh.sfpu.rsqrt_fast, lambda v: 1 / np.sqrt(v), 7),
      ("recip_fast", bh.sfpu.recip_fast, np.reciprocal, 1),
      ("sigmoid_fast", bh.sfpu.sigmoid_fast, sig, 3),
      ("silu_fast", bh.sfpu.silu_fast, lambda v: v * sig(v), 3),
      ("gelu_fast", bh.sfpu.gelu_fast, gelu, 3),
    ]:
      fast = name.endswith("_fast")
      # Repeated reciprocal and tanh accumulate roundoff over 1001 steps.
      accumulated = {"recip": 1e-4, "tanh": 3e-4}.get(name)
      self.issue(
        name,
        x,
        fn,
        ref,
        cost,
        accumulated_rtol=accumulated,
        rtol=0.06 if fast else 1e-5,
        atol=0.02 if fast else 1e-6,
      )

  def test_fused_fast(self):
    x = np.random.default_rng(24).uniform(0.5, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)
    wide = np.random.default_rng(82).uniform(-10, 4, x.shape).astype(np.float32)
    for name, fn, ref, _, cycles in FUSED_FAST:
      # Both fused exponentials use a polynomial with a tighter error bound.
      exp = name in ("exp", "exp2")
      self.issue(f"fused_{name}_fast", wide if exp else x, fn, ref, cycles,
                 rtol=0.001 if exp else 0.06, atol=1e-7 if exp else 0.02)

  def test_tanh_fast(self):
    # Stay in the first segment of the odd LUT. Its nonzero intercept
    # changes the fixed point, so iterate the quantized line explicitly.
    x = np.random.default_rng(71).uniform(-0.45, 0.45, (WORKERS, FACES, 16, 16)).astype(np.float32)

    def reference(n):
      y = x
      for _ in range(n):
        y = y * 0.92431640625 + np.copysign(np.float32(0.00702667236328125), y)
      return y

    self.profile("tanh_fast", vector, bh.f32, (x,), reference, TRIPS, FACES * 256 // 32, fn=bh.sfpu.tanh_fast, atol=1e-6)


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


class TestRooflineCodegen(unittest.TestCase):
  def test_unpack_and_add(self):
    for dtype in (bh.f32, bh.i32, bh.u32, bh.bf16, bh.f16, bh.fp8e4m3, bh.bfp4, bh.bfp8):
      with self.subTest(dtype=dtype):
        p = reload.lower(bh.L1[bh.Tile[dtype, 4]], trips=8192, fn=bh.unpack.dst)
        direct = dtype in (bh.f32, bh.i32, bh.u32)
        body = tx(inner_loop(p.assembly[UNPACK]))
        self.assertFalse(any(w.writes_cfg for w in body))
        self.assertEqual([w.set_dvalid for w in body if w.op == O.UNPACR], [int(not direct)])
        if direct:
          self.assertFalse(tx(p.assembly[MATH]))
        else:
          code = p.assembly[MATH]
          math = tx(inner_loop(code))
          if dtype in (bh.f16, bh.fp8e4m3):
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
    p = reload.lower(bh.L1[bh.Tile[bh.bf16, 8]], trips=8192, fn=lambda a: bh.fpu.add(bh.unpack.b(a[:4]), bh.unpack.a(a[4:])))
    self.assertEqual(tx(inner_loop(p.assembly[MATH])), [tt.MOP(template=1)])
    self.assertEqual(mop_config(p.assembly[MATH])[2], tt.replay_exec(7))
    self.assertEqual(mop_config(p.assembly[MATH])[5], tt.ELWADD(addr_mod=2, release=3))
    self.assertEqual([w for w in tx(p.assembly[MATH]) if w.op == O.ELWADD][:7], [tt.ELWADD(addr_mod=1)] * 7)
    self.assertFalse(any(w.op == O.SETC16 and w.word == cfg.ADDR_MOD[6].dst_incr.word for w in tx(p.assembly[MATH])))

  def test_matrix_phases(self):
    for m, n, height, phases in itertools.product(range(1, 5), range(1, 5), (1, 2, 8, 16), range(1, 5)):
      with self.subTest(m=m, n=n, height=height, phases=phases):
        p = matmul.lower(bh.L1[bh.Tile[bh.bf16, m]].replace(face=height), bh.L1[bh.Tile[bh.bf16, n]], trips=17, fidelity=phases)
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
    def reuse(a, b):
      def step(_, acc):
        return bh.fpu.mvmul(acc, bh.unpack.b(a), bh.unpack.a(b))

      product = bh.fold(11, bh.dst.zeros((1, 1)), step)
      return bh.pack(bh.fold(11, -product, step))

    # A one-face negate runs inline, leaving the first matrix MOP resident.
    tile = bh.L1[bh.Tile[bh.bf16, 1]]
    words = tx(reuse.lower(tile, tile).assembly[MATH])
    self.assertEqual(sum(w.op == O.REPLAY and w.record for w in words), 1)
    first, second = [i for i, w in enumerate(words) if w.op == O.MOP]
    store = max(i for i, w in enumerate(words) if w.op == O.SFPSTORE)
    self.assertLess(first, store)
    self.assertIn(tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.SFPU), words[store + 1:second])

  def test_long_k_and_stepping(self):
    tile = bh.L1[bh.Tile[bh.bf16, 4]]
    code = dynamic_k.lower(tile, tile, trips=4095).assembly[MATH]
    self.assertEqual(mop_config(code)[:2], [1, 3])
    self.assertEqual(tx(inner_loop(code)), [tt.MOP(template=1)])
    for dtype, left, right, cyclic, strided, steps in [
      (bh.bf16, (64, 4), (64, 4), False, False, [1, 1]),
      (bh.bf16, (64, 4), (64, 4), True, False, [0, 0]),
      (bh.bf16, (4, 64), (64, 4), True, True, [17, 17, 17, 0, 0]),
      (bh.bf16, (2, 4), (8, 4), True, False, []),  # Both UNPACRs use dynamic contexts.
      (bh.bfp8, (128, 4), (128, 4), False, False, [0, 0]),
    ]:
      with self.subTest(dtype=dtype, left=left, cyclic=cyclic):
        p = stepping.lower(bh.L1[bh.Tile[dtype, *left]], bh.L1[bh.Tile[dtype, *right]], trips=8191,
                           fidelity=1, cyclic=cyclic, strided=strided)
        code = inner_loop(p.assembly[UNPACK])
        words = tx(code)
        self.assertFalse(any(w.op == O.WRCFG for w in words))
        self.assertEqual([w.steps for w in words if w.op == O.UNPACR], steps)
        self.assertEqual(sum(w.op == O.CFGSHIFTMASK for w in words), 2 if dtype is bh.bfp8 else 0)
        self.assertEqual(sum(i.op == "push_word" for i in code), 2 if cyclic else 0)
        math = inner_loop(p.assembly[MATH])
        self.assertFalse(any(i.op == "sw" for i in math))
        self.assertEqual(tx(math), [tt.MOP(template=1)])

  def test_fast_macros(self):
    for fn, length, loads in [(bh.sfpu.recip_fast, 1, 1), (bh.sfpu.tanh_fast, 1, 1), (bh.sfpu.sigmoid_fast, 3, 1),
                              (bh.sfpu.silu_fast, 3, 1), (bh.sfpu.gelu_fast, 3, 1), (bh.sfpu.exp_fast, 19, 16), (bh.sfpu.exp2_fast, 19, 16)]:
      with self.subTest(fn=fn.__name__):
        code = vector.lower(bh.L1[bh.Tile[bh.f32, FACES]], trips=TRIPS, fn=fn).assembly[MATH]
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
    @bh.kernel(cores=WORKERS)
    def saved(a, *, fn):
      v = bh.unpack.dst(a)
      y = fn(v)
      return bh.pack(y), bh.pack(v)

    for fn in (bh.sfpu.recip_fast, bh.sfpu.exp_fast, bh.sfpu.exp2_fast, bh.sfpu.silu_fast, bh.sfpu.sigmoid_fast, bh.sfpu.gelu_fast, bh.sfpu.tanh_fast):
      with self.subTest(fn=fn.__name__):
        p = saved.lower(bh.L1[bh.Tile[bh.f32, 8]], fn=fn)
        op, = (o for o in p.ops if o.kind == "MAP")
        self.assertNotEqual(p.placement[op.src[0].id].at, p.placement[op.dst[0].id].at)
        self.assertFalse(any(w.op == O.SFPLOADMACRO for w in tx(p.assembly[MATH])))
        self.assertEqual(tt.decode(mop_config(p.assembly[MATH])[5]).op, O.SFPSTORE)

  def test_fused_replay(self):
    tile = bh.L1[bh.Tile[bh.f32, FACES]]
    for name, fn, _, budget, _ in FUSED_FAST:
      with self.subTest(fn=name):
        p = vector.lower(tile, trips=TRIPS, fn=fn)
        words = tx(p.assembly[MATH])
        (record,) = [w for w in words if w.op == O.REPLAY and w.record]
        self.assertLessEqual(record.length, budget)
        self.assertEqual(sum(w.op == O.MOP for w in words), 1)
        self.assertFalse(any(w.op == O.SFPLOADMACRO for w in words))
        groups = mop_config(p.assembly[MATH])[1]
        for op in (O.SFPLOAD, O.SFPSTORE):
          self.assertEqual(groups * sum(w.op == op for w in words), FACES * 8)
    # Two interleaved groups hide the MAD latency without any bubbles.
    p = vector.lower(tile, trips=TRIPS, fn=lambda v: v * -1.0 + 3.0)
    words = tx(p.assembly[MATH])
    start = words.index(tt.REPLAY(length=6, record=1)) + 1
    self.assertEqual([w.op for w in words[start:start + 6]], [O.SFPLOAD] * 2 + [O.SFPMAD] * 2 + [O.SFPSTORE] * 2)

  def test_peeled_setup(self):
    p = reload.lower(bh.L1[bh.Tile[bh.f32, FACES]], trips=1024, fn=lambda a: bh.sfpu.exp_fast(bh.unpack.dst(a)))
    for role in (UNPACK, MATH):
      body = inner_loop(p.assembly[role])
      self.assertFalse(any(i.op in ("sw", "push_word") for i in body))
      self.assertFalse(any(w.writes_cfg or w.op in (O.SFPCONFIG, O.SFPLOADI, O.REPLAY) for w in tx(body)))
    self.assertIn(tt.MOP(template=1), tx(inner_loop(p.assembly[MATH])))
    self.assertEqual(sum(w.op == O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))), 4)

  def test_dst_allocation(self):
    p = overlapped.lower(bh.L1[bh.Tile[bh.f16, 2, 4]], bh.L1[bh.Tile[bh.f16, 4]], trips=513, k=16)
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
      p = two_products.lower(bh.L1[bh.Tile[bh.bf16, 4]], bh.L1[bh.Tile[bh.bf16, 4]], trips=17, share_a=share_a)
      products = [o for o in p.ops if o.kind == "FPU"]
      self.assertEqual([o.arg.release for o in products], [2 if share_a else 1, 3])
      self.assertEqual({p.placement[o.dst[0].id].at for o in products}, {0, 128})
      self.assertFalse(any(o.kind == "MAP" and o.arg.kind == "copy" for o in p.ops))

  def test_resident_transfers(self):
    for n in (1, 2, 3, 4, 8, 16):
      tile = bh.L1[bh.Tile[bh.f32, n]]
      with self.subTest(faces=n):
        p = reload.lower(tile, trips=8192, fn=bh.unpack.dst)
        body = tx(inner_loop(p.assembly[UNPACK]))
        self.assertEqual([w.op for w in body], [O.UNPACR] if n <= 4 else [O.SETADCZW] + [O.UNPACR] * (n // 4))
        p = store.lower(tile, trips=8192)
        body = tx(inner_loop(p.assembly[PACK]))
        if n == 16:
          self.assertEqual(body, [tt.MOP(template=1)])
        else:
          self.assertEqual(body, [tt.PACR(rows=15)] * (4 * n - 1) + [tt.PACR(rows=15, addr_mod=1, last=1)])
    # A row-major strip has a fixed Z and relocates W at the group boundary.
    p = store.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=8192, start=1, layout=bh.ROW_MAJOR)
    body = tx(inner_loop(p.assembly[PACK]))
    self.assertEqual([w.value for w in body if w.op == O.SETADC], [1, 4] * 16)
    # Last clears Z. An unaligned tiled view still needs to restore it.
    p = store.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=8192, start=2)
    self.assertEqual(tx(inner_loop(p.assembly[PACK]))[0], tt.SETADCZW(counters=tt.Adc.PACK, mask=5, ch0_z=2))
    p = store.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=8192, dtype=bh.bf16)
    self.assertFalse(any(o.kind == "MAP" and o.scope for o in p.ops))
    self.assertTrue(all(w.op == O.PACR for w in tx(inner_loop(p.assembly[PACK]))))

    # A conversion of a fold carry must still execute on every trip.
    @bh.kernel(cores=WORKERS)
    def changing(x, *, trips):
      def step(_, v):
        bh.pack(v, dtype=bh.bf16)
        return -v
      return bh.pack(bh.fold(trips, bh.unpack.dst(x), step))

    p = changing.lower(bh.L1[bh.Tile[bh.f32, 8]], trips=17)
    self.assertTrue(any(o.kind == "MAP" and o.arg.kind == "round_bf16" and o.scope for o in p.ops))

  def test_long_and_competing_replay(self):
    tile = bh.L1[bh.Tile[bh.f32, 16]]
    for fn, tail in ((bh.sfpu.tanh, 4), (bh.sfpu.gelu, 8)):
      code = vector.lower(tile, trips=TRIPS, fn=fn).assembly[MATH]
      self.assertEqual([w.length for w in tx(code) if w.op == O.REPLAY and w.record], [32])
      words = tx(inner_loop(code))
      self.assertEqual(words[0], tt.replay_exec(32))
      self.assertEqual(len(words), 1 + tail)
      self.assertEqual(words[-1].addr_mod, 7)
    code = two_maps.lower(tile, trips=TRIPS).assembly[MATH]
    self.assertEqual(mop_config(code)[:2], [TRIPS, 32])
    self.assertEqual([w.length for w in tx(code) if w.op == O.REPLAY and w.record], [12])
    self.assertEqual([w.addr_mod for w in tx(code) if w.op == O.SFPSTORE], [0, 0, 0, 7])

    # Alternating short branches should not reprogram MOP_CFG or the
    # replay buffer each time the other arm executes.
    code = branch.lower(bh.L1[bh.Tile[bh.f32, 4]], trips=4099).assembly[MATH]
    self.assertFalse(any(i.op == "sw" for i in inner_loop(code)))
    self.assertFalse(any(w.op == O.REPLAY for w in tx(inner_loop(code))))

  def test_feedback_and_accumulation(self):
    for faces in (1, 4, 8):
      p = roundtrip.lower(bh.L1[bh.Tile[bh.f32, faces]], trips=4096)
      self.assertFalse(tx(p.assembly[MATH]))
      loop_links = [o.arg for o in p.ops if o.kind == "SYNC" and o.scope]
      self.assertEqual([(s.src, s.dst, s.credits) for s in loop_links], [(PACK, UNPACK, 0), (UNPACK, PACK, 0)])
      self.assertTrue(any(w.op == O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))))
      self.assertTrue(any(w.op in (O.PACR, O.MOP) for w in tx(inner_loop(p.assembly[PACK]))))
    p = changing_store.lower(bh.L1[bh.Tile[bh.f32, 4]], trips=4097, stages=2, dtype=bh.bf16)
    self.assertTrue(any(o.kind == "MAP" and o.scope and o.arg.kind == "round_bf16" for o in p.ops))

  def test_local_composition(self):
    p = residual_mma.lower(bh.L1[bh.Tile[bh.f16, 2, 2]], bh.L1[bh.Tile[bh.f16, 4]], bh.L1[bh.Tile[bh.f32, 2, 4]], trips=513)
    mma = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual(p.placement[mma.dst[0].id].depth, 1)
    for fn in (rms_norm, softmax, four_live):
      rows = 16 if fn is four_live else 1
      p = reload.lower(bh.L1[bh.Tile[bh.f32, 4]].replace(face=rows), trips=2048, fn=lambda x, fn=fn: fn(bh.unpack.dst(x)))
      self.assertFalse(any(o.kind == "PACK" and o.scope for o in p.ops))
      self.assertEqual(sum(o.kind == "PACK" for o in p.ops), 1)
      self.assertTrue(any(w.op == O.SFPSTORE for w in tx(p.assembly[MATH])))

  def test_partial_rotation(self):
    tile = bh.L1[bh.Tile[bh.f16, 4]]
    p = overlapped.lower(bh.L1[bh.Tile[bh.f16, 2, 2]], tile, trips=513, k=16)
    mma = next(o for o in p.ops if o.kind == "FPU")
    slot = p.placement[mma.dst[0].id]
    self.assertEqual((slot.at, slot.size, slot.depth), (0, 256, 2))
    self.assertEqual([o.arg.credits for o in p.ops if o.kind == "SYNC" and o.arg.src == PACK], [1])

    p = overlapped.lower(bh.L1[bh.Tile[bh.f16, 2, 4]], tile, trips=513, k=16, negate=True)
    epilogue = next(o for o in p.ops if o.kind == "MAP" and o.arg.uses_sfpu)
    self.assertEqual(p.placement[epilogue.dst[0].id].depth, 2)
    body = inner_loop(p.assembly[MATH])
    self.assertFalse(any(i.op == "sw" for i in body))
    self.assertEqual(sum(w.op == O.SFPSTORE for w in tx(body)), 128)

    @bh.kernel(cores=WORKERS)
    def live(a, b):
      keep = bh.unpack.dst(a)
      for _ in bh.loop(17):
        bh.pack(bh.fpu.mvmul(bh.dst.zeros((2, 4)), bh.unpack.b(a[:2]), bh.unpack.a(b)))
      return bh.pack(keep)

    p = live.lower(tile, tile)
    mma = next(o for o in p.ops if o.kind == "FPU")
    self.assertEqual(p.placement[mma.dst[0].id].depth, 1)

  def test_l1_acc(self):
    p = accumulate.lower(bh.L1[bh.Tile[bh.f32, FACES]], trips=4096, dtype=bh.f32)
    code = p.assembly[PACK]
    self.assertFalse(any(w.writes_cfg for w in tx(inner_loop(code))))
    self.assertIn(tt.MOP(template=1), tx(inner_loop(code)))
    config = mop_config(code)
    self.assertEqual(config[:2], [1, 64])
    self.assertEqual((tt.decode(config[5]).last, tt.decode(config[7]).last), (0, 1))
    field = cfg.PACK.ctx[0].l1_acc
    bit = 1 << (field.shift % 8)
    self.assertEqual([w.data & bit for w in tx(code) if w.op == O.RMWCIB2 and w.word == field.word and w.mask & bit], [0, bit])
