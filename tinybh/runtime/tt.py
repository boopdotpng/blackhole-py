"""Thin Compiled/Allocator adapter over the standalone tinybh.card.Card layer."""
from __future__ import annotations
import collections, contextlib, decimal, statistics, struct
from dataclasses import replace
from tinybh.card import (ARG_BYTES, CP_PMC_ABI, Card, ETH_X, EthLink, LINK_ASYNC, MAX_COPY, PKT_COPY, PKT_EXEC, PKT_LINK,
                         PKT_SIGNAL, PKT_SIZE, PKT_TIMESTAMP, PKT_WAIT, RING_DEPTH, RingQueue, STAGE_CHUNK, STAGE_SLOTS,
                         TT_TIMEOUT_MS, WALL_CLOCK_HZ, tile)
from tinybh.helpers import PMC, TT_LINK, perf_counter_us, round_up
from tinybh.hw import pmc
from tinybh.hw.program import L1_END, L1Overflow
from tinybh.runtime.device import Allocator, Buffer, BufferSpec, BufferStorage, Compiled, Device, ProfileDeviceEvent, ProfileGraphEvent
from tinybh.runtime.sys.memory import TLSFAllocator

TTQueue = RingQueue

class TTAllocator(Allocator['TTDevice']):
  """Delegates DRAM, persistent L1, and pinned host allocations directly to Card's heaps."""
  def __init__(self, dev:TTDevice):
    super().__init__(dev)
    self.card = dev.iface
    self.deferred:collections.deque[tuple[int, BufferStorage]] = collections.deque()

  @property
  def l1_floor(self) -> int: return self.card.l1_floor

  def check_l1(self, l1_end:int, name:str):
    if l1_end <= self.l1_floor: return
    self._reap()
    if l1_end > self.l1_floor and self.deferred:
      self.dev.synchronize()
      self._reap()
    if l1_end > self.l1_floor and self.dev._l1_scratch is not None and not self.dev._l1_scratch_pinned:
      self.dev.release_l1_scratch()
      self.dev.synchronize()
      self._reap()
    if l1_end > self.l1_floor:
      raise L1Overflow(f"TT L1: {name} scratch ends at {l1_end:#x}, overlapping persistent L1 tensors down to {self.l1_floor:#x} "
                       f"({(L1_END - self.l1_floor)/1024:.1f} KiB resident)")

  def _reap(self):
    done = self.card.tl[0]
    while self.deferred and self.deferred[0][0] <= done:
      _, storage = self.deferred.popleft()
      heap = storage.meta
      if heap is self.card.l1_heap:
        off, _ = self.card.l1_allocs.pop(storage.buf)
        heap.free(off)
      else:
        heap.free(storage.buf)
        if heap in self.card.host_arenas and len(heap.blocks) == 1:
          va, sz, _, _ = self.card.host_arenas.pop(heap)
          self.card.unpin(va, sz)
          from tinybh.runtime.sys.system import FileIOInterface
          FileIOInterface.munmap(va, sz)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    self._reap()
    if options.external_ptr is not None: return BufferStorage(options.external_ptr)
    try: return self._alloc_now(size, options)
    except MemoryError:
      if options.l1 and self.dev._l1_scratch is not None and not self.dev._l1_scratch_pinned:
        self.dev.release_l1_scratch()
      if not self.deferred: raise
      self.dev.synchronize()
      self._reap()
      return self._alloc_now(size, options)

  def _alloc_now(self, size:int, options:BufferSpec) -> BufferStorage:
    if options.l1:
      m = self.card.alloc_l1(size)
      return BufferStorage(m.addr, self.card.l1_heap)
    if not (options.host or options.cpu_access):
      m = self.card.alloc_dram(size)
      return BufferStorage(m.addr, self.card.dram_heap)
    m = self.card.alloc_host(size)
    return BufferStorage(m.addr, m._heap, m.host)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.deferred.append((int(self.card.tl[1]), storage))
    self._reap()

class TTDevice(Compiled):
  peer:TTDevice|None = None
  link:int = 0
  wait_timeout_ms = float(TT_TIMEOUT_MS)
  timestamp_divider = WALL_CLOCK_HZ

  def __init__(self, device:str="TT"):
    dev_id = int(device.partition(":")[2] or 0)
    self.iface = Card(dev_id)
    try:
      self.inline_args = self.iface.inline_args
      self.profile_slots = 0
      self.pmc_names:tuple[str, ...] = ()
      if PMC:
        if self.iface.read32(self.iface.cp, CP_PMC_ABI) != (1 << 16 | pmc.MAX_BYTES):
          raise RuntimeError("PMC needs newer firmware: run make")
        self.pmc_names = pmc.configure(self.iface)
        self.profile_slots = pmc.row_bytes(self.pmc_names) * len(self.iface.workers) // 16
      super().__init__(device, TTAllocator(self))
      # Share Card's timeline, stage, and stagectl pinned buffers directly (zero duplication).
      def _wrap(m): return Buffer(device, m.nbytes, opaque=BufferStorage(m.addr, None, m.host), options=BufferSpec(host=True, external_ptr=m.addr))
      self.timeline = _wrap(self.iface.timeline)
      self.stage, self.stagectl = _wrap(self.iface.stage), _wrap(self.iface.stagectl)
      self.compute, self.copy = self.iface.compute, self.iface.copy_q
      self.compute._owner = self.copy._owner = self
      self._l1_scratch, self._l1_scratch_pinned = None, False
      self.links:list[int] = []
      self._link_chs:list[int] = []
      if TT_LINK >= 0 and device in ("TT", "TT:1"):
        if not TT_LINK.auto:
          chs = TT_LINK.channels
          for ch in chs:
            if not 0 <= ch < len(ETH_X): raise ValueError(f"invalid TT_LINK channel {ch}")
          self.links = [64 + ETH_X[ch] for ch in chs]
          self.link = self.links[0]
        if (peer := Device._opened_devices.get("TT:1" if device == "TT" else "TT")) is not None:
          self.connect(peer)
          self.peer, peer.peer = peer, self
    except BaseException:
      self.iface.close()
      raise

  def connect(self, peer:TTDevice):
    info_a, info_b = self.iface.trained_eth(), peer.iface.trained_eth()
    matched:list[EthLink] = []
    if TT_LINK.auto:
      for ch_a, (loc_a, rem_a) in info_a.items():
        for ch_b, (loc_b, rem_b) in info_b.items():
          if rem_a == loc_b and rem_b == loc_a:
            matched.append(EthLink(self.iface, peer.iface, ch_a, ch_b))
            break
      if not matched: raise RuntimeError(f"no trained Ethernet links found between {self.device} and {peer.device}")
    else:
      for ch in TT_LINK.channels:
        if ch not in info_a or ch not in info_b: raise RuntimeError(f"TT-link channel {ch} is down or harvested")
        (loc_a, rem_a), (loc_b, rem_b) = info_a[ch], info_b[ch]
        if rem_a[:3] != loc_b[:3] or rem_b[:3] != loc_a[:3]:
          raise RuntimeError(f"TT-link channel {ch} does not connect {self.device} and {peer.device}")
        matched.append(EthLink(self.iface, peer.iface, ch, ch))
    try:
      for l in matched:
        self.iface.start_eth(l.src_ch)
        peer.iface.start_eth(l.dst_ch)
      self.iface.configure_exchange([l.src_ch for l in matched])
      peer.iface.configure_exchange([l.dst_ch for l in matched])
    except BaseException:
      self.iface.stop_eth(); peer.iface.stop_eth()
      raise
    self._link_chs, peer._link_chs = [l.src_ch for l in matched], [l.dst_ch for l in matched]
    self.links, peer.links = [l.src_coord for l in matched], [l.dst_coord for l in matched]
    self.link, peer.link = self.links[0], peer.links[0]

  def finalize(self):
    if self.iface._closed: return
    if self.peer is not None and not self.peer.iface._closed and self.peer.iface.eriscs:
      with contextlib.suppress(RuntimeError): self.peer.synchronize()
    try: self.synchronize()
    except RuntimeError as e: print(f"{self.device} synchronization failed before finalizing: {e}")
    self.iface.close()

  def _at_profile_finalize(self):
    samples:list[decimal.Decimal] = []
    clock = self.iface.at(self.iface.cp, 0xffb121f0, 'I')
    while len(samples) < 9:
      hi, start = clock[1], perf_counter_us()
      low = clock[0]
      end = perf_counter_us()
      if hi == clock[1]: samples.append((start + end) / 2 - decimal.Decimal(hi << 32 | low) / decimal.Decimal(self.timestamp_divider))
    Compiled.profile_events.append(ProfileDeviceEvent(self.device, statistics.median(samples), self.iface.card))

  def collect_prof(self):
    if not self.pmc_names: return super().collect_prof()
    for (buf, _), e in self.prof_ents.items():
      q = buf.host.view(fmt='Q')
      ticks = [decimal.Decimal(q[i]) / decimal.Decimal(self.timestamp_divider) for i in (e.st_id, e.en_id)]
      Compiled.profile_events.append(ProfileGraphEvent([replace(e, st_id=0, en_id=1)], ticks))
      if e.profile_key is None: continue
      off, stride = (e.en_id + 1) * 8, pmc.row_bytes(self.pmc_names)
      active = struct.unpack("<I", buf.host[off + stride - 4:off + stride])[0]
      if not 1 <= active <= len(self.iface.workers): raise RuntimeError(f"TT PMC invalid active worker count {active}")
      rows = bytes(buf.host[off:off + active * stride])
      if any(struct.unpack_from("<I", rows, i - 4)[0] != active for i in range(stride, len(rows) + 1, stride)):
        raise RuntimeError(f"TT PMC incomplete counter sample for {e.name}")
      Compiled.profile_events.append(pmc.ProfileTTCounters(self.device, str(e.name), e.profile_key, self.pmc_names, rows))
    self.prof_ents.clear()

  def l1_scratch(self, size:int):
    """Shared transient L1 scratch arena reused across serialized TinyJit replays on this device."""
    from tinybh.ir.ops import UOp
    from tinybh.dtype import AddrSpace, dtypes
    if self._l1_scratch is None or self._l1_scratch.buffer.nbytes < size:
      if self._l1_scratch is not None:
        self._l1_scratch = None
        if self.allocator.deferred:
          self.synchronize()
          self.allocator._reap()
      buf = UOp.new_buffer(self.device, round_up(size, 64), dtypes.int8, addrspace=AddrSpace.LOCAL)
      buf.buffer.ensure_allocated()
      self._l1_scratch = buf
    return self._l1_scratch

  def release_l1_scratch(self):
    if not self._l1_scratch_pinned: self._l1_scratch = None

  def reset_stage(self): self.iface.reset_stage()

  def on_device_hang(self):
    from tinybh.hw.debug import collect_hang_report
    msg = f"{self.device} hang detected: a queue did not finish in {self.wait_timeout_ms:.0f} ms"
    devices = (self, self.peer) if self.peer is not None else (self,)
    for dev in devices:
      try: msg += f"\n{dev.device}: {collect_hang_report(dev.iface)}"
      except Exception as e: msg += f"\n{dev.device} hang snapshot failed: {e!r}"
    try:
      for dev in devices: dev.iface.stop_eth()
      for dev in devices:
        dev.iface._boot()
        if dev.pmc_names: pmc.configure(dev.iface)
        dev.copy.put = dev.compute.put = 0
        dev.reset_stage()
      if self.peer is not None: self.connect(self.peer)
      for tl in (x.iface.tl for x in devices): tl[0] = tl[1]
    except Exception as e: msg += f"\nrecovery failed: {e!r}"
    raise RuntimeError(msg)
