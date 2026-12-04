"""Multi-core data movement patterns built from Kernel ops: prefetch rings, column/grid broadcasts, a multicast ring and a
2D all-reduce. Each takes the Kernel first. They hardcode the p150 worker grid (10 rows, the DRAM-column gap after x=6)."""
from __future__ import annotations
import tinybh as bh
import builtins
from typing import Any, Callable
from tinybh import fw
from tinybh.compiler import ir
from tinybh.compiler.ir import Kernel, L1Buf, Rect, Scalar, SFlag, SVal
from tinybh.dtype import dtypes

class PrefetchRing:
  """Compiler-managed async DMA prefetch ring with automatic TID allocation and BRISC<->TRISC0 sync."""
  @bh.func
  def __init__(self, k: Kernel, slot_bytes: int, total: Scalar, issue: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
               depth: int = 4, noc: int = 0):
    self.k = k
    if depth < 2: raise ValueError(f"prefetch_ring requires depth >= 2, got {depth}")
    self.slot_bytes, self.total, self.issue, self.depth, self.noc = slot_bytes, total, issue, depth, noc
    self.ahead = depth - 1
    self.role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    self.tid_base = k.alloc_tids(depth, noc=noc)
    self.buf = k.l1(depth * slot_bytes, grid=True)
    self.sf_in = k.sflag(grid=True)
    self.sf_done = k.sflag(grid=True)
    for i in k.range(0, self.ahead):
      if i < total:
        issue(i, self.buf, i * slot_bytes, self.tid_base + i)

  @bh.func
  def step(self, idx: Scalar):
    """Consume global step `idx` (0..total-1); yields byte offset in `self.buf` and pipelines prefetch of `idx + ahead`."""
    k = self.k
    slot = idx % self.depth
    k.dma_wait(self.tid_base + slot, noc=self.noc)
    k.sync_set(self.sf_in, idx + 1, role=self.role)
    nxt = idx + self.ahead
    if nxt < self.total:
      if nxt >= self.depth:
        k.wait(self.sf_done, nxt + 1 - self.depth, role=self.role)
      self.issue(nxt, self.buf, (nxt % self.depth) * self.slot_bytes, self.tid_base + nxt % self.depth)
    k.wait(self.sf_in, idx + 1, role="trisc0")
    try:
      yield slot * self.slot_bytes
    finally:
      k.sync_set(self.sf_done, idx + 1, role="trisc0")

prefetch_ring = PrefetchRing

class ColumnBcast:
  """Column-leader streamed DRAM->L1 broadcast with automatic TID allocation and guaranteed end-of-kernel drain.
  Supports irregular last column (e.g. 138 workers = 13x10 + 1x8) when `workers` is provided."""
  @bh.func
  def __init__(self, k: Kernel, buf: L1Buf, count: int, nbytes: int,
               read_chunk: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
               rows: int = 10, depth: int = 6, noc: int = 0, workers: int | None = None):
    self.k = k
    if not buf.grid: raise ValueError("column_bcast requires a grid=True L1 buffer")
    if count < 1: raise ValueError(f"column_bcast requires count >= 1, got {count}")
    self.buf, self.count, self.nbytes = buf, count, nbytes
    self.sf = k.sflag(count, grid=True)
    xd = builtins.min(depth, count)
    tid_base = k.alloc_tids(xd, noc=noc)
    last_rows = workers % rows if (workers is not None and workers % rows) else rows
    last_x = workers // rows if workers is not None else -1
    y_end: Scalar = (rows - 1) if last_rows == rows else ((rows - 1) - (rows - last_rows) * k.core_x.eq(last_x))
    if k.core_y == 0:
      col = Rect(k.core_x, 0, k.core_x, y_end)
      for g in k.range(0, xd):
        read_chunk(g, buf, g * nbytes, tid_base + g)
      for h in k.range(0, count):
        slot = h % xd
        k.dma_wait(tid_base + slot, noc=noc)
        k.dma_mcast(buf, buf, col, nbytes, self.sf, 1, noc=noc, off=h * nbytes, idx=h)
        nxt = h + xd
        if nxt < count:
          read_chunk(nxt, buf, nxt * nbytes, tid_base + slot)
    drain_role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    def _drain():
      for h in k.range(0, count):
        k.wait(self.sf, 1, idx=h, role=drain_role)
    k.on_exit(_drain)

  def wait(self, idx: Scalar, *, role: ir.Role = "trisc0"):
    self.k.wait(self.sf, 1, idx=idx, role=role)

column_bcast = ColumnBcast

def _grid_rects(x0: int, x1: int, rows: int, last_x: int, last_rows: int) -> list[Rect]:
  if x1 < last_x or last_rows == rows: return [Rect(x0, 0, x1, rows - 1)]
  if x0 == last_x: return [Rect(last_x, 0, last_x, last_rows - 1)]
  return [Rect(x0, 0, last_x - 1, rows - 1), Rect(last_x, 0, last_x, last_rows - 1)]

@bh.func
def mcast_all(k: Kernel, buf: L1Buf, nbytes: int, *, workers: int, rows: int = 10, noc: int = 0,
              wait_roles: tuple[ir.Role | None, ...] | None = None) -> SFlag | None:
  """One-shot 2D multicast from core 0 to all `workers` cores (handles irregular last column, DRAM gap, and >16 KiB).
  By default every role waits on the flag so scalar loads (`sld`) and unpacks (`load`) on any RISC see the broadcast."""
  if not buf.grid: raise ValueError("mcast_all requires a grid=True L1 buffer")
  if workers <= 1: return None
  role: ir.Role = "brisc" if noc == 0 else "ncrisc"
  sf = k.sflag(grid=True)
  n_cols = (workers + rows - 1) // rows
  last_rows = workers % rows or rows
  rects = _grid_rects(0, n_cols - 1, rows, n_cols - 1, last_rows)
  full, tail = divmod(nbytes, 16384)
  nch = full + bool(tail)
  def chunk(ci: Scalar, sz: int):
    for r in rects: k.dma_mcast(buf, buf, r, sz, sf, ci + 1, noc=noc, off=ci * 16384, include_self=False)
  if k.core_id == 0:
    if full == 1: chunk(0, 16384)
    elif full:
      for ci in k.range(full): chunk(ci, 16384)
    if tail: chunk(full, tail)
    k.sync_set(sf, nch, role=role)
  for wr in (wait_roles if wait_roles is not None else (None,)):
    k.wait(sf, nch, role=wr)
  return sf

class GridBcast:
  """Streamed DRAM->L1 broadcast across all `workers` from 1+ leaders (default: split at `split_x`, avoiding DRAM-gap
  overhead and cutting redundant DRAM activation reads from 14x to 2x; or one leader per worker-ID range in `starts`).
  All leaders run one copy of the leader loop; each picks its rectangles at runtime from core_id. With no reader,
  chunks already reside on the leaders."""
  @bh.func
  def __init__(self, k: Kernel, buf: L1Buf, count: int, nbytes: int,
               read_chunk: Callable[[Scalar, L1Buf, Scalar, Scalar], Any] | None, *,
               workers: int, rows: int = 10, depth: int = 5, noc: int = 0, split_x: int = 7, starts: tuple[int, ...] | None = None):
    self.k = k
    if not buf.grid: raise ValueError("grid_bcast requires a grid=True L1 buffer")
    if count < 1: raise ValueError(f"grid_bcast requires count >= 1, got {count}")
    self.buf, self.count, self.nbytes = buf, count, nbytes
    self.sf = k.sflag(count, grid=True)
    xd = builtins.min(depth, count)
    tid_base = k.alloc_tids(xd, noc=noc) if read_chunk is not None else 0
    role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    n_cols = (workers + rows - 1) // rows
    last_rows = workers % rows or rows
    last_x = n_cols - 1

    # (leader core_id, its destination rects); every rect stays on one side of the DRAM-column gap after x=6
    groups: list[tuple[int, list[Rect]]] = []
    if starts is not None:
      if not starts or starts[0] != 0 or tuple(sorted(set(starts))) != starts or starts[-1] >= workers:
        raise ValueError("grid broadcast group starts must increase from zero within the grid")
      for begin, end in zip(starts, (*starts[1:], workers)):
        # Cover a contiguous range of worker IDs. Its two edge columns can be partial.
        rects = []
        first, last = begin // rows, (end - 1) // rows
        if first == last:
          rects.append(Rect(first, begin % rows, last, (end - 1) % rows))
        else:
          if begin % rows:
            rects.append(Rect(first, begin % rows, first, rows - 1))
            first += 1
          full_end = end // rows
          if first < full_end: rects.append(Rect(first, 0, full_end - 1, rows - 1))
          if end % rows: rects.append(Rect(last, 0, last, end % rows - 1))
        # A one-worker edge containing only the sender has no multicast destinations.
        sx, sy = divmod(begin, rows)
        groups.append((begin, [r for r in rects if (r.x0, r.y0, r.x1, r.y1) != (sx, sy, sx, sy)]))
    elif n_cols <= split_x:
      groups.append((0, _grid_rects(0, last_x, rows, last_x, last_rows)))
    else:
      groups.append((0, _grid_rects(0, split_x - 1, rows, last_x, last_rows)))
      groups.append((split_x * rows, _grid_rects(split_x, last_x, rows, last_x, last_rows)))
    groups = [(b, [h for r in rects for h in _gap_split(r)]) for b, rects in groups]

    is_leader = k.core_id.eq(groups[0][0])
    for b, _ in groups[1:]: is_leader = is_leader | k.core_id.eq(b)
    if is_leader:
      sel = [k.core_id.eq(b) for b, _ in groups[1:]]   # leader i > 0
      def pick(vals: list[int]) -> Scalar:
        out: Scalar = vals[0]
        for s, v in zip(sel, vals[1:]):
          if v != vals[0]: out = out + s * (v - vals[0])
        return out
      # Rect slot j, with the leaders that have one (None: every leader)
      slots: list[tuple[Rect, Scalar | None]] = []
      for j in bh.unroll(builtins.max(len(rs) for _, rs in groups)):
        have = [i for i, (_, rs) in enumerate(groups) if j < len(rs)]
        rs = [groups[i][1][j] if i in have else groups[have[0]][1][j] for i in range(len(groups))]
        rect = Rect(*(pick([getattr(r, f) for r in rs]) for f in ("x0", "y0", "x1", "y1")))
        guard: Scalar | None = None
        if len(have) < len(groups):
          guard = k.core_id.eq(groups[have[0]][0])
          for i in have[1:]: guard = guard | k.core_id.eq(groups[i][0])
        slots.append((rect, guard))
      if read_chunk is not None:
        for g in k.range(xd): read_chunk(g, buf, g * nbytes, tid_base + g)
      for h in k.range(0, count):
        slot = h % xd
        if read_chunk is not None: k.dma_wait(tid_base + slot, noc=noc)
        for rect, guard in slots:
          if guard is None: k.dma_mcast(buf, buf, rect, nbytes, self.sf, 1, noc=noc, off=h * nbytes, idx=h, include_self=False)
          else:
            if guard: k.dma_mcast(buf, buf, rect, nbytes, self.sf, 1, noc=noc, off=h * nbytes, idx=h, include_self=False)
        k.sync_set(self.sf, 1, idx=h, role=role)
        if read_chunk is not None:
          nxt = h + xd
          if nxt < count: read_chunk(nxt, buf, nxt * nbytes, tid_base + slot)

    def _drain():
      for h in k.range(0, count):
        k.wait(self.sf, 1, idx=h, role=role)
    k.on_exit(_drain)

  def wait(self, idx: Scalar, *, role: ir.Role = "trisc0"):
    self.k.wait(self.sf, 1, idx=idx, role=role)

def _gap_split(r: Rect) -> list[Rect]:
  """Split a static rect at the DRAM-column gap (logical x 6 | 7), as the NoC lowering does for static rects."""
  if r.x0 <= 6 < r.x1: return [Rect(r.x0, r.y0, 6, r.y1), Rect(7, r.y0, r.x1, r.y1)]   # type: ignore[operator]
  return [r]

grid_bcast = GridBcast

class McastRing:
  """Column-leader streaming multicast ring with per-row follower credits and guaranteed end-of-kernel drain.
  Supports irregular last column (e.g. 138 workers = 13x10 + 1x8) when `workers` is provided."""
  @bh.func
  def __init__(self, k: Kernel, slot_bytes: int, total: Scalar, issue: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
               rows: int = 10, depth: int = 8, ahead: int = 4, noc: int = 0, workers: int | None = None):
    self.k = k
    if depth < 2 * ahead: raise ValueError(f"mcast_ring requires depth ({depth}) >= 2 * ahead ({ahead})")
    self.slot_bytes, self.total, self.issue = slot_bytes, total, issue
    self.rows, self.depth, self.ahead, self.noc = rows, depth, ahead, noc
    self.last_rows = workers % rows if (workers is not None and workers % rows) else rows
    self.last_x = workers // rows if workers is not None else -1
    self.role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    self.tid_base = k.alloc_tids(ahead, noc=noc)
    self.buf = k.l1(depth * slot_bytes, grid=True)
    self.sf_a = k.sflag(grid=True)
    self.sf_done = k.sflag(grid=True)
    self.sf_cred = k.sflag(rows, grid=True)
    self.lead = k.core_y.eq(0)
    y_end: Scalar = (rows - 1) if self.last_rows == rows else ((rows - 1) - (rows - self.last_rows) * k.core_x.eq(self.last_x))
    self.rect = Rect(k.core_x, 1, k.core_x, y_end)
    if self.lead:
      for s0 in k.range(0, ahead):
        if isinstance(total, SVal):
          if s0 < total:
            self._issue_checked(s0)
        elif ahead <= total:
          self._issue_checked(s0)
        elif s0 < total:
          self._issue_checked(s0)
    def _drain():
      if self.lead:
        self._wait_credits(total)
      elif isinstance(total, SVal):
        if total > 0:
          k.wait(self.sf_done, total, role=self.role)
          k.sync_add(self.sf_cred, 1, idx=k.core_y, remote=(k.core_x, 0), noc=noc)
      elif total > 0:
        k.wait(self.sf_done, total, role=self.role)
        k.sync_add(self.sf_cred, 1, idx=k.core_y, remote=(k.core_x, 0), noc=noc)
      k.wait(self.sf_a, total, role=self.role)
    k.on_exit(_drain)

  @bh.func
  def _wait_credits(self, target: Scalar):
    k = self.k
    for y in bh.unroll(1, self.last_rows):
      k.wait(self.sf_cred, target, idx=y, role=self.role)
    if self.last_rows < self.rows:
      if k.core_x < self.last_x:
        for y in bh.unroll(self.last_rows, self.rows):
          k.wait(self.sf_cred, target, idx=y, role=self.role)

  @bh.func
  def _issue_checked(self, t: Scalar):
    k = self.k
    if t >= self.depth:
      self._wait_credits(t - self.depth + 1)
      k.wait(self.sf_done, t - self.depth + 1, role=self.role)
    self.issue(t, self.buf, (t % self.depth) * self.slot_bytes, self.tid_base + t % self.ahead)

  @bh.func
  def step(self, s: Scalar):
    """Consume global step `s` (0..total-1); yields byte offset in `self.buf`."""
    k = self.k
    if self.lead:
      k.dma_wait(self.tid_base + s % self.ahead, noc=self.noc)
      for offset in bh.unroll(0, self.slot_bytes, fw.NOC_MAX_BURST):
        size = builtins.min(fw.NOC_MAX_BURST, self.slot_bytes - offset)
        # Publish the slot only after the final packet.
        k.dma_mcast(self.buf, self.buf, self.rect, size, self.sf_a, s + int(offset + size == self.slot_bytes),
                  noc=self.noc, off=(s % self.depth) * self.slot_bytes + offset, include_self=False)
      k.sync_set(self.sf_a, s + 1, role=self.role)
      if (s + self.ahead).lt(self.total):
        self._issue_checked(s + self.ahead)
    elif s > 0:
      k.wait(self.sf_done, s, role=self.role)
      k.sync_add(self.sf_cred, 1, idx=k.core_y, remote=(k.core_x, 0), noc=self.noc)
    k.wait(self.sf_a, s + 1, role="trisc0")
    try:
      yield (s % self.depth) * self.slot_bytes
    finally:
      k.sync_set(self.sf_done, s + 1, role="trisc0")

mcast_ring = McastRing

@bh.func
def grid_sum(k, value, *, epoch=1):
  """Sum one FP32 tile across a rectangular grid and return it on every worker.
  For a repeated reduction at this call site, pass successive epochs starting at one."""
  if k.grid is None or len(k.grid) != 2: raise ValueError("grid_sum needs a rectangular launch")
  gx, gy = k.grid
  if gx * gy != k.worker_count: raise ValueError("grid_sum needs a full rectangular launch")
  tile = k.tiles(dtypes.fp32, grid=True)
  released = k.sflag()
  if epoch > 1: k.wait(released, epoch - 1, role="trisc2")
  k.store(tile, value)
  all_reduce_sum(k, tile, 1, gx=gx, gy=gy, epoch=epoch)
  result = k.load(tile)
  k.sync_set(released, epoch, role="trisc0")
  return result

@bh.func
def all_reduce_sum(k: Kernel, buf: L1Buf, ntiles: int, *, gx: int, gy: int, noc: int = 0, epoch: Scalar = 1,
                   broadcast: bool = True) -> None:
  """In-place 2D FP32 tile all-reduce (sum) across a gx x gy rectangular worker grid.
  `buf` must be a `grid=True` L1Buf of at least `ntiles * 4096` bytes already packed by TRISC2 on each worker.
  Pass monotonically increasing `epoch = p + 1` (1, 2, ...) when invoking inside a runtime loop.
  With `broadcast=True` (default), every worker's `buf[0 : ntiles*4096]` holds the global sum; with
  `broadcast=False`, only core (0, 0) holds the global sum (skips the final multicast)."""
  if not buf.grid: raise ValueError("all_reduce_sum requires a grid=True L1 buffer")
  if ntiles < 1 or buf.nbytes < ntiles * 4096: raise ValueError(f"all_reduce_sum buf too small for {ntiles} FP32 tiles")
  if gx < 1 or gy < 1: raise ValueError(f"invalid all_reduce_sum grid ({gx}, {gy})")
  role: ir.Role = "brisc" if noc == 0 else "ncrisc"
  sf_init = k.sflag(grid=True)
  k.sync_set(sf_init, epoch, role="trisc2")
  k.wait(sf_init, epoch, role="trisc0")
  if gx == 1 and gy == 1: return
  k.wait(sf_init, epoch, role=role)

  nbytes = ntiles * 4096
  # In a half tile the last live row ends in the second horizontal face.
  # Keep normal tile strides for every unpack and send through the last live word.
  rows = k.tile_rows
  transfer_bytes = nbytes - 4096 + 1024 + rows * 64 if rows <= 16 else nbytes
  use_fanin = (broadcast or not isinstance(epoch, SVal)) and (gx + gy - 2) * nbytes <= 384 * 1024
  if use_fanin:
    # 2-level direct fan-in: all y>0 -> (x, 0) in parallel, then all x>0 -> (0, 0) in parallel (2 hops vs 7 tree levels).
    if gy > 1:
      peer_y = k.l1((gy - 1) * nbytes, grid=True)
      sf_rx_y, sf_step_y = k.sflag(grid=True), k.sflag(grid=True)
      if k.core_y > 0:
        k.dma_put(peer_y, buf, (k.core_x, 0), transfer_bytes, flag=sf_rx_y, dst_off=(k.core_y - 1) * nbytes, noc=noc)
      if k.core_y == 0:
        k.wait(sf_rx_y, epoch * (gy - 1), role="trisc0")
        for t in k.range(0, ntiles):
          off = t * 4096
          acc = k.load(buf, dtypes.fp32, faces=8, off=off)
          for j in k.range(0, gy - 1):
            acc += k.load(peer_y, dtypes.fp32, faces=8, off=j * nbytes + off)
          k.store(buf, acc, dtypes.fp32, off=off)
        k.sync_set(sf_step_y, epoch, role="trisc2")
        k.wait(sf_step_y, epoch, role=role)
        k.wait(sf_step_y, epoch, role="trisc0")
    if gx > 1:
      peer_x = k.l1((gx - 1) * nbytes, grid=True)
      sf_rx_x, sf_step_x = k.sflag(grid=True), k.sflag(grid=True)
      if k.core_y == 0 and k.core_x > 0:
        k.dma_put(peer_x, buf, (0, 0), transfer_bytes, flag=sf_rx_x, dst_off=(k.core_x - 1) * nbytes, noc=noc)
      if k.core_y == 0 and k.core_x == 0:
        k.wait(sf_rx_x, epoch * (gx - 1), role="trisc0")
        for t in k.range(0, ntiles):
          off = t * 4096
          acc = k.load(buf, dtypes.fp32, faces=8, off=off)
          for j in k.range(0, gx - 1):
            acc += k.load(peer_x, dtypes.fp32, faces=8, off=j * nbytes + off)
          k.store(buf, acc, dtypes.fp32, off=off)
        k.sync_set(sf_step_x, epoch, role="trisc2")
        k.wait(sf_step_x, epoch, role=role)
        k.wait(sf_step_x, epoch, role="trisc0")
  else:
    y_steps, x_steps = (gy - 1).bit_length(), (gx - 1).bit_length()
    nsteps = y_steps + x_steps
    peer = k.l1(nbytes, grid=True)
    sf_rx = k.sflag(nsteps, grid=True)
    sf_rdy = k.sflag(nsteps, grid=True)
    sf_step = k.sflag(nsteps, grid=True)

    def reduce_axis(extent: int, steps: int, along_y: bool):
      if not steps: return
      coord = k.core_y if along_y else k.core_x
      for i in k.range(0, steps):
        stride = k.imm(1) << i
        step = i if along_y else y_steps + i
        active = (coord & (stride - 1)).eq(0)
        if not along_y: active = active & k.core_y.eq(0)
        if active and (coord & stride) != 0:
          k.wait(sf_rdy, epoch, idx=step, role=role)
          parent = (k.core_x, coord - stride) if along_y else (coord - stride, 0)
          k.dma_put(peer, buf, parent, transfer_bytes, flag=sf_rx, idx=step, noc=noc)
        if active and (coord & stride) == 0 and coord + stride < extent:
          child = (k.core_x, coord + stride) if along_y else (coord + stride, 0)
          k.sync_add(sf_rdy, 1, idx=step, remote=child, noc=noc)
          k.wait(sf_rx, epoch, idx=step, role="trisc0")
          for t in k.range(0, ntiles):
            off = t * 4096
            k.store(buf, k.load(buf, dtypes.fp32, faces=8, off=off) + k.load(peer, dtypes.fp32, faces=8, off=off), dtypes.fp32, off=off)
          k.sync_set(sf_step, epoch, idx=step, role="trisc2")
          k.wait(sf_step, epoch, idx=step, role=role)
          k.wait(sf_step, epoch, idx=step, role="trisc0")

    reduce_axis(gy, y_steps, True)
    reduce_axis(gx, x_steps, False)

  if not broadcast: return

  # Broadcast global sum from (0, 0) to all gx x gy workers (split across physical DRAM columns between x=6 and x=7)
  sf_bc = k.sflag(grid=True)
  full_chunks, tail = divmod(transfer_bytes, 16384)
  nch = full_chunks + bool(tail)
  rects = [Rect(0, 0, builtins.min(gx - 1, 6), gy - 1)]
  if gx > 7: rects.append(Rect(7, 0, gx - 1, gy - 1))
  def broadcast_chunk(chunk, size):
    for rect in rects:
      k.dma_mcast(buf, buf, rect, size, sf_bc, (epoch - 1) * nch + chunk + 1, noc=noc, include_self=False, off=chunk * 16384)
  if k.core_x == 0 and k.core_y == 0:
    if full_chunks:
      for ci in k.range(full_chunks): broadcast_chunk(ci, 16384)
    if tail: broadcast_chunk(full_chunks, tail)
    k.sync_set(sf_bc, epoch * nch, role=role)
  k.wait(sf_bc, epoch * nch, role=role)
  k.wait(sf_bc, epoch * nch, role="trisc0")
