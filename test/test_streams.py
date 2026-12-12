"""The firmware DMA engine (fw/engine.c) on card 1: BRISC reads a walk of a DRAM buffer into a CB, NCRISC writes the
same CB out along another walk, no TRISCs. Every core of the grid takes a contiguous run of slots; the output is checked
byte for byte and the copy rate printed.

  python -m unittest test.test_streams
  BENCH=1 also times polled copies. STREAM_STRESS sets the random launch count and STREAM_SEED selects the seed."""
import os, struct, sys, time, unittest
import numpy as np
sys.argv = sys.argv[:1]

from tinybh import fw  # noqa: E402  (the firmware's constants only; the card opens in setUpClass)
CB, COUNTER = fw.KERNEL_DATA_BASE, fw.CTRL_BASE   # kernel data starts after the control region the firmware zeroes


@unittest.skipUnless(os.path.exists("/dev/tenstorrent/0"), "no card")
class TestStreams(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    global bh, fw, streams
    import tinybh as bh
    from tinybh import fw, streams
    cls.dev = bh.Device(int(os.getenv("CARD", "1")))   # CARD=0: the first card
    cls.grid = cls.dev.launch_grid(None)
    cls.cores = cls.grid[2]

  def _err(self, clear=False):
    errs = {}
    for core in self.dev.grid_workers(self.grid):
      if (e := self.dev.card.read32(core, fw.DM_ERR)) and not clear: errs[core] = hex(e)
      if clear: self.dev.card.write32(core, fw.DM_ERR, 0)
    return errs

  def _copy(self, name, n_chunks, chunk, per_slot, rd_walk, rd_off, wr_walk, wr_off, expect, fifo=True, reps=3):
    """Read chunk g of the source at rd_walk(g), write it to the destination at wr_walk(g); `expect(src)` is the
    destination as chunks. Returns bytes per second."""
    total = n_chunks // per_slot
    nbytes = n_chunks * chunk
    src_np = np.random.default_rng(n_chunks + chunk).integers(0, 1 << 32, nbytes // 4, dtype=np.uint32)
    src, dst = bh.array(src_np, device=self.dev), bh.zeros((nbytes // 4,), np.uint32, device=self.dev)
    slot = chunk * per_slot
    common = dict(cb=CB, slot_bytes=slot, depth=3, ctrl=COUNTER, chunk=chunk, per_slot=per_slot, total=total,
                  cores=self.cores)
    imgs = streams.images([streams.Stream(write=False, arg=0, off=rd_off, walk=rd_walk, **common),
                           streams.Stream(write=True, arg=1, off=wr_off, walk=wr_walk, **common)], fifo=fifo)
    addr, size = self.dev.load_code(imgs, ctrl_bytes=fw.DM_CTRL_BYTES)
    args = struct.pack("<16Q", src.addr, dst.addr, *[0] * 14)
    self._err(clear=True)
    self.dev._launch_exec(addr, size, args, self.grid).wait(30)
    self.assertEqual(self._err(), {}, f"{name}: DM_ERR")
    got = dst.numpy().view(np.uint32).reshape(n_chunks, chunk // 4)
    want = expect(src_np.reshape(n_chunks, chunk // 4))
    bad = int((got != want).any(1).sum())
    self.assertEqual(bad, 0, f"{name}: {bad} of {n_chunks} chunks wrong")
    t = time.perf_counter()
    for _ in range(reps): ev = self.dev._launch_exec(addr, size, args, self.grid)
    ev.wait(30)
    dt = (time.perf_counter() - t) / reps
    print(f"  {name:44s} {'fifo' if fifo else 'poll'}  {nbytes / dt / 1e9:6.1f} GB/s copied ({nbytes >> 20} MiB, {dt * 1e6:.0f} us)")
    return nbytes / dt

  def _cases(self):
    MB = 1 << 20
    ident = lambda s: s
    yield "contiguous 4 KiB chunks", 64 * MB // 4096, 4096, 1, ((0, 4096),), 0, ((0, 4096),), 0, ident
    yield "1 KiB chunks merged 4 per slot", 64 * MB // 1024, 1024, 4, ((0, 1024),), 0, ((0, 1024),), 0, ident
    n = 64 * MB // 2048
    yield "2 KiB chunks reversed", n, 2048, 2, ((0, -2048),), (n - 1) * 2048, ((0, 2048),), 0, lambda s: s[::-1]
    R, C = 128, 256   # tile-transposed order: R x C tiles of 2 KiB, read column by column
    yield "2 KiB tiles, transposed tile order", R * C, 2048, 2, ((R, C * 2048), (0, 2048)), 0, ((0, 2048),), 0, \
        lambda s: s.reshape(R, C, -1).transpose(1, 0, 2).reshape(R * C, -1)

  def test_streams(self):
    bench = os.environ.get("BENCH")
    for name, n, chunk, per, rw, ro, ww, wo, exp in self._cases():
      self._copy(name, n, chunk, per, rw, ro, ww, wo, exp)
      if bench: self._copy(name, n, chunk, per, rw, ro, ww, wo, exp, fifo=False)

  def test_fifo_mode_across_launches(self):
    # Both roles release the NIU to the next kernel, including across changes of issuance mode.
    for fifo in (True,False,True):
      self._copy("alternating NIU mode", 1024, 512, 1, ((0,512),), 0, ((0,512),), 0, lambda s:s, fifo=fifo, reps=1)

  def test_packed_scalar_writes(self):
    src_np = np.arange(64*16, dtype=np.uint32)
    src = bh.array(src_np, device=self.dev)
    initial = np.full(66, 0x12345678, dtype=np.uint32)
    dst = bh.array(initial, device=self.dev)
    geom = dict(cb=CB, slot_bytes=64, depth=3, ctrl=COUNTER, chunk=4, per_slot=1, total=64)
    read = streams.Stream(False, 0, walk=((0,64),), **geom)
    write = streams.Stream(True, 1, off=4, walk=((0,4),), **geom)
    self.assertEqual(self._execute(streams.images([read,write]), [src.addr,dst.addr], self.dev.launch_grid((1,))), [0])
    initial[1:-1] = src_np[::16]
    np.testing.assert_array_equal(dst.numpy(), initial)

  def test_gather_scatter(self):
    """Small runs `pitch` apart: request-bound, where issuing through the NIU FIFO should pay."""
    bench = os.environ.get("BENCH")
    for chunk, pitch in ((64, 512), (128, 1024), (256, 1024), (512, 2048)):
      n, per = (32 << 20) // pitch, 2048 // chunk
      for fifo in (True, False) if bench else (True,):
        self._strided(f"gather {chunk} B every {pitch} B", n, chunk, per, fifo, ((0, pitch),), ((0, chunk),), pitch, chunk)
        self._strided(f"scatter {chunk} B to every {pitch} B", n, chunk, per, fifo, ((0, chunk),), ((0, pitch),), chunk, pitch)

  def _strided(self, name, n, chunk, per, fifo, rd_walk, wr_walk, rd_pitch, wr_pitch):
    """n chunks at a pitch of rd_pitch in the source to a pitch of wr_pitch in the destination (the rest stays 0)."""
    total = n // per
    src_bytes, dst_bytes = n * rd_pitch, n * wr_pitch
    src_np = np.random.default_rng(n).integers(0, 1 << 32, src_bytes // 4, dtype=np.uint32)
    src, dst = bh.array(src_np, device=self.dev), bh.zeros((dst_bytes // 4,), np.uint32, device=self.dev)
    common = dict(cb=CB, slot_bytes=chunk * per, depth=3, ctrl=COUNTER, chunk=chunk, per_slot=per, total=total,
                  cores=self.cores)
    imgs = streams.images([streams.Stream(write=False, arg=0, walk=rd_walk, **common),
                           streams.Stream(write=True, arg=1, walk=wr_walk, **common)], fifo=fifo)
    addr, size = self.dev.load_code(imgs, ctrl_bytes=fw.DM_CTRL_BYTES)
    args = struct.pack("<16Q", src.addr, dst.addr, *[0] * 14)
    self._err(clear=True)
    self.dev._launch_exec(addr, size, args, self.grid).wait(30)
    self.assertEqual(self._err(), {}, f"{name}: DM_ERR")
    got = dst.numpy().view(np.uint32).reshape(n, wr_pitch // 4)[:, :chunk // 4]
    want = src_np.reshape(n, rd_pitch // 4)[:, :chunk // 4]
    bad = int((got != want).any(1).sum())
    self.assertEqual(bad, 0, f"{name}: {bad} of {n} chunks wrong")
    reps, t = 3, time.perf_counter()
    for _ in range(reps): ev = self.dev._launch_exec(addr, size, args, self.grid)
    ev.wait(30)
    dt = (time.perf_counter() - t) / reps
    print(f"  {name:44s} {'fifo' if fifo else 'poll'}  {n * chunk / dt / 1e9:6.1f} GB/s moved ({n} x {chunk} B, "
          f"{dt * 1e6:.0f} us, {n / dt / 1e9 * 1e3:.0f} M req/s)")

  def test_block_format_faces(self):
    """One 16x16 bfp8 (272 B) or bfp4 (144 B) face per request, faces packed back to back: each lands at its buffer
    offset's 64-byte phase in its slot (fw/engine.c), which keeps the NoC's read rule."""
    g = self.dev.launch_grid((1,))
    core = self.dev.grid_workers(g)[0]
    for face in (272, 144):
      for first in (0, 1, 2, 3, 5):
        n = 4
        data = np.random.default_rng(face + first).integers(0, 256, (first + n) * face, dtype=np.uint8)
        src = bh.array(data, device=self.dev)
        slot = face + 48
        c = dict(cb=CB, slot_bytes=slot, depth=n, ctrl=COUNTER, chunk=face, per_slot=1, total=n, cores=1)
        imgs = streams.images([streams.Stream(write=False, arg=0, off=first * face, walk=((0, face),), **c)])   # n slots: no consumer
        addr, size = self.dev.load_code(imgs, ctrl_bytes=fw.DM_CTRL_BYTES)
        self.dev.card.write(core, CB, bytes(n * slot))
        self._err(clear=True)
        self.dev._launch_exec(addr, size, struct.pack("<16Q", src.addr, *[0] * 15), g).wait(30)
        self.assertEqual(self._err(), {}, f"face {face}: DM_ERR")
        l1 = self.dev.card.read(core, CB, n * slot)
        for i in range(n):
          off = (first + i) * face
          got = l1[i * slot + (off & 63):][:face]
          self.assertEqual(got, data[off:off + face].tobytes(), f"face {face} B, tile {first + i}: wrong data at phase {off & 63}")
      print(f"  {face} B faces: every tile at its 64-byte phase, exact")

  def _mcast(self, gx, gy, axis, k_slabs, slab, depth, bench=True, fifo=True):
    """A [rows][K slabs] shared along the grid's x (axis 0: one row of A per grid row) or y (axis 1); every core writes
    its CB's slabs out to its own region of the output, which must equal its row of A."""
    g = self.dev.launch_grid((gx, gy))
    lines, members = (gy, gx) if axis == 0 else (gx, gy)
    a = np.random.default_rng(gx * 7 + gy + axis).integers(0, 1 << 32, lines * k_slabs * slab // 4, dtype=np.uint32)
    src = bh.array(a, device=self.dev)
    out = bh.zeros((gx * gy * k_slabs * slab // 4,), np.uint32, device=self.dev)
    line_bytes = k_slabs * slab
    common = dict(cb=CB, slot_bytes=slab, depth=depth, ctrl=COUNTER, chunk=slab, per_slot=1, total=k_slabs)
    rd = streams.Stream(write=False, arg=0, walk=((0, slab),), share=("row", "col")[axis],
                        ystride=line_bytes if axis == 0 else 0, xstride=line_bytes if axis == 1 else 0, **common)
    wr = streams.Stream(write=True, arg=1, walk=((0, slab),), xstride=line_bytes, ystride=gx * line_bytes, **common)
    addr, size = self.dev.load_code(streams.images([rd, wr], fifo=fifo), ctrl_bytes=streams.ctrl_bytes([rd]))
    self._err(clear=True)
    args = struct.pack("<16Q", src.addr, out.addr, *[0] * 14)
    self.dev._launch_exec(addr, size, args, g).wait(30)
    self.assertEqual(self._err(), {}, "multicast: DM_ERR")
    got = out.numpy().view(np.uint32).reshape(gy, gx, -1)
    want = a.reshape(lines, -1)
    for y in range(gy):
      for x in range(gx):
        line = y if axis == 0 else x
        self.assertTrue((got[y, x] == want[line]).all(), f"core ({x},{y}) axis {axis}: wrong data")
    if not bench: return
    reps, t = 3, time.perf_counter()
    for _ in range(reps): ev = self.dev._launch_exec(addr, size, args, g)
    ev.wait(30)
    dt = (time.perf_counter() - t) / reps
    print(f"  multicast {'row (NoC0)' if axis == 0 else 'column (NoC1)'} {gx}x{gy}, {k_slabs} x {slab} B slabs, depth {depth}: "
          f"exact, {gx * gy * line_bytes / dt / 1e9:.1f} GB/s delivered to L1 ({lines * line_bytes / dt / 1e9:.1f} GB/s from DRAM)")

  def _execute(self, imgs, args, grid, ctrl=fw.DM_CTRL_BYTES):
    workers = self.dev.grid_workers(grid)
    for core in workers: self.dev.card.write32(core, fw.DM_ERR, 0)
    addr, size = self.dev.load_code(imgs, ctrl_bytes=ctrl)
    self.dev._launch_exec(addr, size, struct.pack("<16Q", *args, *[0] * (16 - len(args))), grid).wait(10)
    return [self.dev.card.read32(core, fw.DM_ERR) for core in workers]

  def test_deep_write_ring(self):
    # A completed accumulator window can be larger than the multicast credit table.
    grid = self.dev.launch_grid((1,))
    core, = self.dev.grid_workers(grid)
    for depth in (fw.DM_MAX_DEPTH+1, 255):
      data = np.random.default_rng(depth).integers(0, 256, depth*64, dtype=np.uint8)
      dst = bh.zeros(data.shape, np.uint8, device=self.dev)
      wr = streams.Stream(True, 0, CB, 64, depth, COUNTER, 64, 1, depth, walk=((0,64),))
      self.dev.card.write(core, CB, data.tobytes())
      self.dev.card.write32(core, COUNTER, depth)
      self.assertEqual(self._execute(streams.images([wr]), [dst.addr], grid), [0])
      np.testing.assert_array_equal(dst.numpy(), data)

  def test_errors(self):
    from dataclasses import replace
    src = bh.zeros(4096, np.uint8, device=self.dev)
    g = self.dev.launch_grid((1,))
    rd = streams.Stream(False, 0, CB, 64, 2, COUNTER, 64, 1, 1)
    # Include an inactive descriptor so the error index differs from the local stream number.
    inactive = replace(rd, write=True, total=0)
    cases = [([replace(rd, off=16)], 1, 9),
             ([replace(rd, depth=fw.DM_MAX_DEPTH+1)], 1, 6),
             ([replace(rd, cb=CB + 16)], 1, 3),
             ([replace(rd, ctrl=COUNTER + 4)], 1, 6),
             ([replace(rd, depth=1, total=0)] * (fw.DM_MAX_CBS + 1), fw.DM_MAX_CBS + 1, 2),
             ([replace(rd, total=3)], 1, 13)]
    for desc, index, code in cases:
      with self.subTest(code=code):
        imgs = {"brisc": streams.mover(0, [inactive, *desc])}
        self.assertEqual(self._execute(imgs, [src.addr], g), [1 << 24 | index << 16 | code])
    # DM_MAX_CBS depth-4 readers may use all their CB space. One more fails in setup, on either RISC.
    data = np.arange(64, dtype=np.uint8)
    payload = bh.array(data, device=self.dev)
    n = fw.DM_MAX_CBS
    group = [replace(rd, depth=4, cb=CB + k*768, ctrl=COUNTER + k*fw.DM_CTRL_BYTES) for k in range(n)]
    self.assertEqual(self._execute(streams.images(group), [payload.addr], g, streams.ctrl_bytes(group)), [0])
    for r in group:
      self.assertEqual(self.dev.card.read(self.dev.grid_workers(g)[0], r.cb, 64), data.tobytes())
    self.assertEqual(self._execute(streams.images([*group, group[0]]), [payload.addr], g, streams.ctrl_bytes(group)),
                     [1 << 24 | n << 16 | 2])
    writers = [replace(r, write=True, total=0) for r in group]
    self.assertEqual(self._execute(streams.images([*writers, writers[0]]), [payload.addr], g, streams.ctrl_bytes(group)),
                     [2 << 24 | n << 16 | 2])
    for raw, code in [(0, 5), (1 << 63 | 2 << 48, 4)]:   # not a DRAM address; 192-byte (non-power-of-two) pages
      self.assertEqual(self._execute(streams.images([rd]), [raw], g), [1 << 24 | code])
    # A contiguous writer also has to return when the producer is absent.
    wr = replace(rd, write=True, walk=((0, 64),))
    self.assertEqual(self._execute(streams.images([wr]), [src.addr], g), [2 << 24 | 13])

  def test_trisc2_producer(self):
    from bench.stream_tiles import peer
    grid = self.dev.launch_grid((5,))
    for n in (3, 39):
      chunk, depth = 576, 4
      dst = bh.zeros((n, chunk // 4), np.uint32, device=self.dev)
      wr = streams.Stream(True, 0, CB, chunk, depth, COUNTER, chunk, 1, n, grid[2], walk=((0, chunk),))
      imgs = streams.images([wr])
      imgs["trisc2"] = peer(n, grid[2], depth, True, chunk)
      self.assertEqual(self._execute(imgs, [dst.addr], grid), [0] * grid[2])
      q, r = divmod(n, grid[2])
      expected = np.concatenate([np.arange(1, 1 + q + (i < r)) for i in range(grid[2])])
      np.testing.assert_array_equal(dst.numpy()[:, 0], expected)

  def test_packed_face_reuse(self):
    # Inspect every byte in the final generation of the ring, including padding
    # preserved from previous generations. Vary total to cover each wrap position.
    from bench.stream_tiles import PROFILE, peer
    rng = np.random.default_rng(64)
    grid = self.dev.launch_grid((1,))
    core, = self.dev.grid_workers(grid)
    for size in (144, 272):
      slot, depth = size + 48, 4
      for n in range(253, 258):
        data = rng.integers(0, 256, n * size, dtype=np.uint8)
        src = bh.array(data, device=self.dev)
        rd = streams.Stream(False, 0, CB, slot, depth, COUNTER, size, 1, n, walk=((0, size),))
        imgs = streams.images([rd])
        imgs["trisc0"] = peer(n, 1, depth, False, slot, 64)
        expected = bytearray(slot * depth)
        self.dev.card.write(core, CB, bytes(expected))
        self.assertEqual(self._execute(imgs, [src.addr], grid), [0])
        checksum = 0
        for i in range(n):
          word = i * size + 64 - (i * size & 63)
          checksum += int.from_bytes(data[word:word + 4].tobytes(), "little")
          start = i % depth * slot + (i * size & 63)
          expected[start:start + size] = data[i * size:(i + 1) * size].tobytes()
        self.assertEqual(self.dev.card.read32(core, PROFILE + 8), checksum & 0xffffffff)
        self.assertEqual(self.dev.card.read(core, CB, len(expected)), expected)

  def test_mixed_streams(self):
    from dataclasses import replace
    data = np.random.default_rng(131).integers(0, 256, 8192, dtype=np.uint8)
    src = bh.array(data, device=self.dev)
    desc = []
    for i, depth in enumerate((2, 4)):
      r = streams.Stream(False, 0, CB + 4096 * i, 64, depth, COUNTER + fw.DM_CTRL_BYTES * i, 64, 1, 64,
                         off=4096 * i, walk=((0, 64),))
      desc.extend([r, replace(r, write=True, arg=1)])
    dst = bh.zeros(data.size, np.uint8, device=self.dev)
    self.assertEqual(self._execute(streams.images(desc), [src.addr, dst.addr], self.dev.launch_grid((1,)),
                                   streams.ctrl_bytes(desc)), [0])
    np.testing.assert_array_equal(dst.numpy(), data)

  def test_many_requests_one_slot(self):
    from dataclasses import replace
    n, per = 7, 301
    data = np.random.default_rng(256).integers(0, 256, (n * per, 128), dtype=np.uint8)
    src = bh.array(data, device=self.dev)
    rd = streams.Stream(False, 0, CB, per * 64, 4, COUNTER, 64, per, n, walk=((0, 128),))
    for fifo in (True, False):
      dst = bh.zeros(data.shape, np.uint8, device=self.dev)
      wr = replace(rd, write=True, arg=1)
      self.assertEqual(self._execute(streams.images([rd, wr], fifo=fifo), [src.addr, dst.addr], self.dev.launch_grid((1,))), [0])
      expected = np.zeros_like(data)
      expected[:, :64] = data[:, :64]
      np.testing.assert_array_equal(dst.numpy(), expected)

  def test_page_local_affine_batches(self):
    # A ring slot contains 31 chunks. Test both directions across 4 KiB boundaries,
    # an exact page-end request, and repeated reads of the same address.
    grid = self.dev.launch_grid((1,))
    n, per, chunk = 19, 31, 64
    src_data = np.random.default_rng(257).integers(0, 256, (n*per*2, chunk), dtype=np.uint8)
    src = bh.array(src_data, device=self.dev)
    for pitch, first in ((128, 64), (-128, (2*n*per-1)*chunk), (0, 4032)):
      rd = streams.Stream(False, 0, CB, per*chunk, 4, COUNTER, chunk, per, n, off=first, walk=((0, pitch),))
      wr = streams.Stream(True, 1, CB, per*chunk, 4, COUNTER, per*chunk, 1, n, walk=((0, per*chunk),))
      expected = src_data[first//chunk + np.arange(n*per)*(pitch//chunk)]
      for fifo in (False, True):
        dst = bh.zeros((n*per, chunk), np.uint8, device=self.dev)
        self.assertEqual(self._execute(streams.images([rd, wr], fifo=fifo), [src.addr, dst.addr], grid), [0])
        np.testing.assert_array_equal(dst.numpy(), expected)

  def test_clamped_core_offsets(self):
    # S_XMAX / S_YMAX clamp a core's offset along each grid axis: on a 3x3 grid reading lines at xstride and ystride, with the
    # clamps one line short, the last column and row read the line before theirs (a matmul's last windows shifted back)
    gx, gy, n, chunk = 3, 3, 5, 256
    line = n * chunk
    data = np.random.default_rng(22).integers(0, 1 << 32, (gy * gx * line) // 4, dtype=np.uint32)
    src = bh.array(data, device=self.dev)
    grid = self.dev.launch_grid((gx, gy))
    rd = streams.Stream(False, 0, CB, chunk, 3, COUNTER, chunk, 1, n, walk=((0, chunk),), xstride=line, ystride=gx * line,
                        xmax=(gx - 2) * line, ymax=(gy - 2) * gx * line)
    wr = streams.Stream(True, 1, CB, chunk, 3, COUNTER, chunk, 1, n, walk=((0, chunk),), xstride=line, ystride=gx * line)
    dst = bh.zeros((gy, gx, line // 4), np.uint32, device=self.dev)
    self.assertEqual(self._execute(streams.images([rd, wr]), [src.addr, dst.addr], grid), [0] * (gx * gy))
    lines = data.reshape(gy, gx, -1)
    for y in range(gy):
      for x in range(gx): np.testing.assert_array_equal(dst.numpy()[y, x], lines[min(y, gy - 2), min(x, gx - 2)], f"core ({x},{y})")

  def test_column_multicast_gather(self):
    # More than 256 reads per slot (they span batches) and a payload larger than a multicast burst.
    # Every column member leads, sends credits and repeatedly reuses its L1 ring.
    n, per, members = 73, 259, 4
    slot = per * 64
    data = np.random.default_rng(259).integers(0, 256, (n * per, 128), dtype=np.uint8)
    src = bh.array(data, device=self.dev)
    grid = self.dev.launch_grid((1, members))
    rd = streams.Stream(False, 0, CB, slot, 4, COUNTER, 64, per, n, walk=((0, 128),), share="col")
    wr = streams.Stream(True, 1, CB, slot, 4, COUNTER, slot, 1, n, walk=((0, slot),), ystride=n * slot)
    for fifo in (True, False):
      dst = bh.zeros((members, n * per, 64), np.uint8, device=self.dev)
      self.assertEqual(self._execute(streams.images([rd, wr], fifo=fifo), [src.addr, dst.addr], grid), [0] * members)
      for got in dst.numpy(): np.testing.assert_array_equal(got, data[:, :64])

  def _both_multicasts(self, rng, fifo):
    from dataclasses import replace
    gx, gy = map(int, rng.integers(2, 5, 2))
    grid = self.dev.launch_grid((gx, gy))
    n, size, depth = int(rng.integers(33, 81)), int(rng.choice([64, 576, 2048])), int(rng.integers(1, 5))
    rows, cols = [rng.integers(0, 256, (groups, n, size), dtype=np.uint8) for groups in (gy, gx)]
    inputs = [bh.array(x, device=self.dev) for x in (rows, cols)]
    outputs = [bh.zeros((gy, gx, n, size), np.uint8, device=self.dev) for _ in inputs]
    desc = []
    for axis, members in enumerate((gx, gy)):
      rd = streams.Stream(False, axis, CB + axis*depth*size, size, depth, COUNTER + axis*fw.DM_CTRL_BYTES, size, 1, n,
                          walk=((0, size),), share=("row", "col")[axis], xstride=axis*n*size, ystride=(1-axis)*n*size)
      desc += [rd, replace(rd, write=True, arg=axis+2, share="", xstride=n*size, ystride=gx*n*size)]
    self.assertEqual(self._execute(streams.images(desc, fifo=fifo), [b.addr for b in inputs+outputs], grid,
                                   streams.ctrl_bytes(desc)),
                     [0] * grid[2])
    for output, want in zip(outputs, (rows[:, None], cols[None, :])):
      np.testing.assert_array_equal(output.numpy(), np.broadcast_to(want, (gy, gx, n, size)))

  def test_random_walks(self):
    from dataclasses import replace
    seed = int(os.getenv("STREAM_SEED", "45484"))
    rng = np.random.default_rng(seed)
    launches = int(os.getenv("STREAM_STRESS", "24"))
    for iteration in range(launches):
      with self.subTest(iteration=iteration):
        if iteration % 8 == 6:
          self._both_multicasts(rng, bool(iteration & 8))
          continue
        if iteration % 4 == 3:
          gx, gy = (int(i) for i in rng.integers(2, 5, 2))
          axis = (iteration // 4) & 1
          self._mcast(gx, gy, axis, int(rng.integers(33, 147)), int(rng.choice([64, 512, 1088, 4160])),
                      int(rng.integers(1, 5)), bench=False, fifo=bool(iteration & 8))
          continue
        dims = tuple(map(int, rng.integers(1, 5, 4)))
        chunk = int(rng.choice([64, 128, 192, 576, 1088, 2048]))
        n = int(np.prod(dims))
        per = int(rng.choice([i for i in range(1, min(n, 12) + 1) if n % i == 0]))
        cores, depth = int(rng.integers(2, 9)), int(rng.integers(1, 5))
        # A permutation and independent flips produce signed four-dimensional strides.
        perm = rng.permutation(4)
        order = np.arange(n).reshape(dims).transpose(perm)
        order = order[tuple(slice(None, None, int(rng.choice([-1, 1]))) for _ in dims)]
        walk = tuple((d, stride * chunk // order.itemsize) for d, stride in zip(order.shape[::-1], order.strides[::-1]))
        data = rng.integers(0, 256, (n, chunk), dtype=np.uint8)
        bank = int(rng.integers(8)) if iteration % 3 == 0 else None
        src = bh.array(data, device=self.dev, bank=bank)
        rd = streams.Stream(False, 0, CB, per * chunk, depth, COUNTER, chunk, per, n // per, cores,
                            off=int(order.flat[0]) * chunk, walk=walk)
        pairs = int(rng.integers(1, min(3, (fw.L1_SIZE - CB)//(depth*per*chunk)) + 1))
        outputs, desc = [], []
        for k in range(pairs):
          outputs.append(bh.zeros(data.shape, np.uint8, device=self.dev, bank=bank))
          r = replace(rd, cb=CB + k*depth*per*chunk, ctrl=COUNTER + k*fw.DM_CTRL_BYTES)
          desc += [r, replace(r, write=True, arg=k+1, off=0, walk=((0, chunk),))]
        self.assertEqual(self._execute(streams.images(desc, fifo=bool(iteration & 2)), [src.addr, *(b.addr for b in outputs)],
                                       self.dev.launch_grid((cores,)), streams.ctrl_bytes(desc)), [0] * cores)
        for dst in outputs: np.testing.assert_array_equal(dst.numpy(), data[order.ravel()])

    print(f"  byte-checked {launches} random launches, seed {seed}")

  def test_multicast_all(self):
    """A read shared by every worker of the launch: core 0 reads each slot and one multicast reaches the rest (a short last
    column is excluded with the broadcast's exclude quadrant: the CP and DMA cores on the full grid)."""
    for shape, k, slab, depth in ((None, 48, 4096, 4), ((25,), 40, 2048, 3), ((3, 4), 33, 1088, 2), ((1,), 9, 576, 2)):
      g = self.dev.launch_grid(shape)
      gx, gy, cores = g
      a = np.random.default_rng(cores).integers(0, 1 << 32, k * slab // 4, dtype=np.uint32)
      src = bh.array(a, device=self.dev)
      line = k * slab
      out = bh.zeros((gx * gy * line // 4,), np.uint32, device=self.dev)
      common = dict(cb=CB, slot_bytes=slab, depth=depth, ctrl=COUNTER, chunk=slab, per_slot=1, total=k)
      rd = streams.Stream(write=False, arg=0, walk=((0, slab),), share="all", **common)
      wr = streams.Stream(write=True, arg=1, walk=((0, slab),), xstride=gy * line, ystride=line, **common)
      self.assertEqual(self._execute(streams.images([rd, wr]), [src.addr, out.addr], g), [0] * cores)
      got = out.numpy().view(np.uint32).reshape(gx * gy, -1)[:cores]
      bad = [i for i in range(cores) if not (got[i] == a).all()]
      self.assertEqual(bad, [], f"grid {g}: cores with wrong data")
      print(f"  multicast to all {cores} workers ({gx}x{gy}), {k} x {slab} B: exact")

  def test_multicast(self):
    for gx, gy, axis, k, slab, depth in ((4, 2, 0, 40, 2048, 3), (12, 10, 0, 64, 4096, 3), (4, 3, 1, 40, 2048, 3),
                                         (12, 10, 1, 64, 4096, 4), (7, 1, 0, 9, 1088, 2)):
      self._mcast(gx, gy, axis, k, slab, depth)


if __name__ == "__main__": unittest.main()
