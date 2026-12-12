"""Address programs (fw/mover.h dm_slot) on card 1: a C program (test/fetch_movers.c) computes each slot's addresses
the way generated code would and queues them; the engine issues every request. Each test copies through a CB (the
other side a walk stream) and checks the output byte for byte.

  python -m unittest test.test_fetch"""
import os, struct, sys, unittest
from pathlib import Path
import numpy as np
sys.argv = sys.argv[:1]

from tinybh import fw  # noqa: E402
CB, COUNTER = fw.KERNEL_DATA_BASE, fw.CTRL_BASE
MOVERS = Path(__file__).with_name("fetch_movers.c")


@unittest.skipUnless(os.path.exists("/dev/tenstorrent/0"), "no card")
class TestFetch(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    global bh, streams
    import tinybh as bh
    from tinybh import streams
    cls.dev = bh.Device(int(os.getenv("CARD", "1")))

  def run_kernel(self, imgs, args, grid, ctrl=2 * fw.DM_CTRL_BYTES):
    workers = self.dev.grid_workers(grid)
    for core in workers: self.dev.card.write32(core, fw.DM_ERR, 0)
    addr, size = self.dev.load_code(imgs, ctrl_bytes=ctrl)
    self.dev._launch_exec(addr, size, struct.pack("<16Q", *args, *[0] * (16 - len(args))), grid).wait(30)
    errs = {c: hex(e) for c in workers if (e := self.dev.card.read32(c, fw.DM_ERR))}
    self.assertEqual(errs, {}, "DM_ERR")

  def mover(self, role, desc, **defs):
    tbl = desc
    imgs = {("ncrisc" if role else "brisc"): streams.program(MOVERS, tbl, ROLE=role, **defs)}
    if 1 - role in streams.roles(desc): imgs["brisc" if role else "ncrisc"] = streams.mover(1 - role, tbl)
    return imgs

  def test_boxes(self):
    """Pool / conv / pad footprints: boxes of 2 x 3 tiles at floor(7k / 16) rows and a clamped column edge."""
    R, C, TB, BR, BC, steps = 12, 10, 1024, 2, 3, 8
    for cores in (1, 138):
      grid = self.dev.launch_grid((cores,))
      src_np = np.random.default_rng(cores).integers(0, 1 << 32, R * C * TB // 4, dtype=np.uint32)
      src = bh.array(src_np, device=self.dev)
      out = bh.zeros((cores * steps * BR * BC * TB // 4,), np.uint32, device=self.dev)
      slot = BR * BC * TB
      rd = streams.Stream(False, 0, CB, slot, 4, COUNTER, slot, 1, 0, cores, queue=True)
      wr = streams.Stream(True, 1, CB, slot, 4, COUNTER, slot, 1, cores * steps, cores, walk=((0, slot),))
      self.run_kernel(self.mover(0, [rd, wr], MODE=1, Q=0, STEPS=steps, R=R, C=C, TB=TB, BR=BR, BC=BC), [src.addr, out.addr], grid)
      tiles = src_np.reshape(R, C, TB // 4)
      want = []
      for k in range(cores * steps):
        r0, c0 = (7 * k // 16) % (R - BR + 1), min(max(3 * (k % C) - 1, 0), C - BC)
        want.append(tiles[r0:r0 + BR, c0:c0 + BC].ravel())
      np.testing.assert_array_equal(out.numpy().view(np.uint32), np.concatenate(want))

  def test_chained_boxes(self):
    """3-D boxes (conv / pool windows over channels): one slot from a 2-D box per plane, the entries chained, the planes
    alternating between two buffers."""
    P, R, C, TB, BP, BR, BC, steps = 6, 8, 9, 1024, 3, 2, 3, 6
    for cores in (1, 138):
      grid = self.dev.launch_grid((cores,))
      src_np = np.random.default_rng(cores + 9).integers(0, 1 << 32, P * R * C * TB // 4, dtype=np.uint32)
      a, b = bh.array(src_np, device=self.dev), bh.array(src_np, device=self.dev)
      slot = BP * BR * BC * TB
      out = bh.zeros((cores * steps * slot // 4,), np.uint32, device=self.dev)
      rd = streams.Stream(False, 0, CB, slot, 3, COUNTER, slot, 1, 0, cores, queue=True)
      wr = streams.Stream(True, 2, CB, slot, 3, COUNTER, slot, 1, cores * steps, cores, walk=((0, slot),))
      self.run_kernel(self.mover(0, [rd, wr], MODE=6, Q=0, STEPS=steps, P=P, R=R, C=C, TB=TB, BP=BP, BR=BR, BC=BC),
                      [a.addr, b.addr, out.addr], grid)
      tiles = src_np.reshape(P, R, C, TB // 4)
      want = []
      for k in range(cores * steps):
        p0, r0, c0 = (3 * k // 5) % (P - BP + 1), (7 * k // 16) % (R - BR + 1), (k * 5) % (C - BC + 1)
        want.append(tiles[p0:p0 + BP, r0:r0 + BR, c0:c0 + BC].ravel())
      np.testing.assert_array_equal(out.numpy().view(np.uint32), np.concatenate(want))

  def test_index_gather(self):
    """X[samples]: the row ids come through an index CB (a walk stream on the same engine), the program waits for it
    (keeping the engine running) and queues the rows they name."""
    ROW, V, steps, cores = 512, 1000, 8, 138
    grid = self.dev.launch_grid((cores,))
    rng = np.random.default_rng(3)
    ids = rng.integers(0, V, cores * steps, dtype=np.uint32)
    rows_np = rng.integers(0, 1 << 32, V * ROW // 4, dtype=np.uint32)
    idx, rows = bh.array(ids, device=self.dev), bh.array(rows_np, device=self.dev)
    out = bh.zeros((cores * steps * ROW // 4,), np.uint32, device=self.dev)
    ib = (ids.nbytes + 63) & ~63
    icb, icnt, cb = CB, COUNTER + fw.DM_CTRL_BYTES, CB + ib
    ird = streams.Stream(False, 0, icb, ib, 1, icnt, ids.nbytes, 1, 1, walk=((0, ids.nbytes),))
    rd = streams.Stream(False, 1, cb, ROW, 4, COUNTER, ROW, 1, 0, cores, queue=True)
    wr = streams.Stream(True, 2, cb, ROW, 4, COUNTER, ROW, 1, cores * steps, cores, walk=((0, ROW),))
    self.run_kernel(self.mover(0, [ird, rd, wr], MODE=2, Q=1, STEPS=steps, ROW=ROW, ICB=icb, ICNT=icnt),
                    [idx.addr, rows.addr, out.addr], grid)
    np.testing.assert_array_equal(out.numpy().view(np.uint32).reshape(-1, ROW // 4), rows_np.reshape(V, -1)[ids])

  def test_row_gather(self):
    """Per-row gather (BRISC) and scatter (NCRISC): every run of a slot at an offset from an int32 index table in L1, clamped
    to [0, N): rows of row-major storage (HI = 16 LO) and rows of tiled faces (LO a face row, HI a tile)."""
    cores, steps, runs = 138, 4, 16
    n_ids = cores * steps * runs
    for write in (False, True):
      for name, BYTES, LO, HI in (("rows", 128, 512, 16 * 512), ("faces", 64, 64, 4096)):
        with self.subTest(write=write, layout=name):
          grid = self.dev.launch_grid((cores,))
          rng = np.random.default_rng(7 + write)
          if not write:
            N = 1000
            ids = rng.integers(-40, N + 40, n_ids).astype(np.int32)   # out of range ids clamp
          else:   # every row written once: unique ids, one past each end clamping onto the unused first and last rows
            N = n_ids + 2
            ids = (rng.permutation(n_ids) + 1).astype(np.int32)
            ids[5], ids[9] = N + 77, -5
          clamp = np.clip(ids, 0, N - 1)
          span = (N - 1 >> 4) * HI + 15 * LO + 64 * 3 + BYTES
          span = (span + 4095) & ~4095
          base = 64 * 3
          ib = (ids.nbytes + 63) & ~63
          idx = bh.array(ids.view(np.uint32), device=self.dev)
          icb, icnt, cb = CB, COUNTER + fw.DM_CTRL_BYTES, CB + ib
          slot = runs * BYTES
          def at(i): return base + (i >> 4) * HI + (i & 15) * LO
          ird = streams.Stream(False, 0, icb, ib, 1, icnt, ids.nbytes, 1, 1, walk=((0, ids.nbytes),))
          if not write:
            src_np = rng.integers(0, 1 << 32, span // 4, dtype=np.uint32)
            src, out = bh.array(src_np, device=self.dev), bh.zeros((cores * steps * slot // 4,), np.uint32, device=self.dev)
            rd = streams.Stream(False, 1, cb, slot, 4, COUNTER, slot, 1, 0, cores, queue=True)
            wr = streams.Stream(True, 2, cb, slot, 4, COUNTER, slot, 1, cores * steps, cores, walk=((0, slot),))
            self.run_kernel(self.mover(0, [ird, rd, wr], MODE=8, Q=1, ARG=1, STEPS=steps, RUNS=runs, N=N, BASE=base, BYTES=BYTES,
                                       LO=LO, HI=HI, ICB=icb, ICNT=icnt), [idx.addr, src.addr, out.addr], grid)
            b = src_np.view(np.uint8)
            want = np.concatenate([b[at(i):at(i) + BYTES] for i in clamp.tolist()])
            np.testing.assert_array_equal(out.numpy().view(np.uint8), want)
          else:
            src_np = rng.integers(0, 1 << 32, cores * steps * slot // 4, dtype=np.uint32)
            src, out = bh.array(src_np, device=self.dev), bh.zeros((span // 4,), np.uint32, device=self.dev)
            rd = streams.Stream(False, 1, cb, slot, 4, COUNTER, slot, 1, cores * steps, cores, walk=((0, slot),))
            wr = streams.Stream(True, 2, cb, slot, 4, COUNTER, slot, 1, 0, cores, queue=True)
            self.run_kernel(self.mover(1, [ird, rd, wr], MODE=8, Q=0, ARG=2, STEPS=steps, RUNS=runs, N=N, BASE=base, BYTES=BYTES,
                                       LO=LO, HI=HI, ICB=icb, ICNT=icnt), [idx.addr, src.addr, out.addr], grid)
            want = np.zeros(span, np.uint8)
            for r, i in enumerate(clamp.tolist()): want[at(i):at(i) + BYTES] = src_np.view(np.uint8)[r * BYTES:(r + 1) * BYTES]
            np.testing.assert_array_equal(out.numpy().view(np.uint8), want)

  def test_cat(self):
    """Slots from two buffers (per-entry kernel argument)."""
    TB, steps, cores = 2048, 6, 138
    grid = self.dev.launch_grid((cores,))
    split = 301
    rng = np.random.default_rng(4)
    a_np = rng.integers(0, 1 << 32, split * TB // 4, dtype=np.uint32)
    b_np = rng.integers(0, 1 << 32, (cores * steps - split) * TB // 4, dtype=np.uint32)
    a, b = bh.array(a_np, device=self.dev), bh.array(b_np, device=self.dev)
    out = bh.zeros((cores * steps * TB // 4,), np.uint32, device=self.dev)
    rd = streams.Stream(False, 0, CB, TB, 3, COUNTER, TB, 1, 0, cores, queue=True)
    wr = streams.Stream(True, 2, CB, TB, 3, COUNTER, TB, 1, cores * steps, cores, walk=((0, TB),))
    self.run_kernel(self.mover(0, [rd, wr], MODE=3, Q=0, STEPS=steps, TB=TB, SPLIT=split), [a.addr, b.addr, out.addr], grid)
    np.testing.assert_array_equal(out.numpy().view(np.uint32), np.concatenate([a_np, b_np]))

  def test_scatter(self):
    """A write queue on NCRISC: slot k to tile (7k) mod N of the output."""
    TB, steps, cores = 1024, 8, 138
    n = cores * steps
    grid = self.dev.launch_grid((cores,))
    src_np = np.random.default_rng(5).integers(0, 1 << 32, n * TB // 4, dtype=np.uint32)
    src = bh.array(src_np, device=self.dev)
    out = bh.zeros((n * TB // 4,), np.uint32, device=self.dev)
    rd = streams.Stream(False, 0, CB, TB, 4, COUNTER, TB, 1, n, cores, walk=((0, TB),))
    wr = streams.Stream(True, 1, CB, TB, 4, COUNTER, TB, 1, 0, cores, queue=True)
    self.run_kernel(self.mover(1, [rd, wr], MODE=4, Q=0, STEPS=steps, TB=TB, N=n), [src.addr, out.addr], grid)
    want = np.zeros((n, TB // 4), np.uint32)
    want[np.arange(n) * 7 % n] = src_np.reshape(n, -1)
    np.testing.assert_array_equal(out.numpy().view(np.uint32).reshape(n, -1), want)

  def test_multicast_queue(self):
    """A queue shared by a whole row (NoC0) or column (NoC1, the last column 8 deep) of the 138-core grid, or groups of
    them: every member queues the same slots, each slot's leader reads it and multicasts it."""
    SIZE, steps = 2048, 16
    grid = self.dev.launch_grid(None)
    gx, gy, cores = grid
    for axis, group in ((0, 0), (1, 0), (1, 3), (0, 4)):
      with self.subTest(axis=axis, group=group):
        lines = gx if axis else gy
        src_np = np.random.default_rng(6 + axis).integers(0, 1 << 32, lines * steps * SIZE // 4, dtype=np.uint32)
        src = bh.array(src_np, device=self.dev)
        line = steps * SIZE
        out = bh.zeros((gx * gy * line // 4,), np.uint32, device=self.dev)
        rd = streams.Stream(False, 0, CB, SIZE, 4, COUNTER, SIZE, 1, 0, cores, queue=True, share=("row", "col")[axis], group=group)
        wr = streams.Stream(True, 1, CB, SIZE, 4, COUNTER, SIZE, 1, steps, walk=((0, SIZE),), xstride=gy * line,
                            ystride=line)
        self.run_kernel(self.mover(0, [rd, wr], MODE=5, Q=0, ARG=0, PERM=5, STEPS=steps, SIZE=SIZE, AXIS=axis), [src.addr, out.addr],
                        grid)
        got = out.numpy().view(np.uint32).reshape(gx, gy, steps, -1)
        want = src_np.reshape(lines, steps, -1)[:, np.arange(steps) * 5 % steps]
        for x in range(gx):
          for y in range(gy):
            if x * gy + y >= cores: continue
            np.testing.assert_array_equal(got[x, y], want[x if axis else y], f"core ({x},{y})")


if __name__ == "__main__": unittest.main()
